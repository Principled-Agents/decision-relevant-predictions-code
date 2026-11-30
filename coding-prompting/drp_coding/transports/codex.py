"""ChatGPT models through the Codex CLI: one ephemeral `codex exec` per request, signed in
with the CLI's own login (a ChatGPT subscription), not an API key. ChatGPT Sol 6 and
ChatGPT Luna 6 (Figure 4) ran this way.

The CLI's built-in instructions are replaced by the experiment's system prompt (a file
passed as model_instructions_file), its tools, web search, project documents and user
configuration are switched off, and the user message goes in on stdin; a JSON schema (the
judge's answer) goes out as --output-schema, with every object closed as OpenAI's strict
structured outputs require. OPENAI_API_KEY, CODEX_API_KEY and ANTHROPIC_API_KEY are
removed from the subprocess's environment.

The CLI has no setting for the maximum number of output tokens: an answer longer than
max_tokens is not cut off; it is recorded as stop reason max_tokens after the fact.

A process that does not finish within the time limit is run once more; an answer that
completed before the CLI hung is accepted. Any other failure is not retried and ends the
run (raised as a TransportError that is not retryable).
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from .base import Result, TransportError, user_text

VERSION = "codex-cli-v2"  # part of the request's cache key
DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "apps", "plugins", "remote_plugin",
    "multi_agent", "goals", "hooks", "memories", "browser_use",
    "computer_use", "image_generation", "view_image", "sleep_tool",
    "workspace_dependencies", "skill_search",
)


def _fail(message: str) -> TransportError:
    return TransportError(message, "CodexError", retryable=False)


def strict_schema(value):
    """The schema with every object closed; an object with optional fields is refused."""
    if isinstance(value, list):
        return [strict_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {key: strict_schema(item) for key, item in value.items()}
    if result.get("type") == "object":
        if set(result.get("required", [])) != set(result.get("properties", {})):
            raise _fail("a strict schema needs every named field required")
        result["additionalProperties"] = False
    return result


def command(binary: str, params: dict, folder: Path):
    system_path = folder / "system.txt"
    system_path.write_text(params["system"], encoding="utf-8")
    args = [binary, "--no-daemon", "exec", "--ignore-user-config",
            "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
            "--json", "--color", "never", "--model", params["model"],
            "-c", "approval_policy=\"never\"",
            "-c", "model_reasoning_effort=" + json.dumps(params["output_config"]["effort"]),
            "-c", "model_instructions_file=" + json.dumps(system_path.as_posix()),
            "-c", "project_doc_max_bytes=0", "-c", "web_search=\"disabled\"",
            "-c", "suppress_unstable_features_warning=true",
            "-c", "features.skip_host_skill_discovery=true"]
    for feature in DISABLED_FEATURES:
        args += ["--disable", feature]
    schema = ((params.get("output_config") or {}).get("format") or {}).get("schema")
    if schema:
        path = folder / "schema.json"
        path.write_text(json.dumps(strict_schema(schema)), encoding="utf-8")
        args += ["--output-schema", str(path)]
    return args + ["-"]


def parse_stream(lines, model: str, max_tokens: int) -> Result:
    messages, usage, thread_id, completed, diagnostics = [], {}, None, False, []
    for line in lines:
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            continue
        kind = event.get("type")
        if kind == "thread.started":
            thread_id = event.get("thread_id")
        elif kind == "turn.failed":
            raise _fail(str(event.get("error") or event.get("message") or kind))
        elif kind == "error":
            # the CLI reports reconnects as error events even when the turn then completes
            diagnostics.append(str(event.get("error") or event.get("message") or kind))
        elif kind == "item.completed":
            item = event.get("item", {})
            if item.get("type") == "agent_message":
                if item.get("phase") not in ("commentary", "analysis"):  # commentary is not the answer
                    messages.append(item.get("text", ""))
            elif item.get("type") == "error":
                diagnostics.append(str(item.get("message") or item))
            elif item.get("type") not in ("reasoning",):
                raise _fail("unexpected tool or activity item in a sample without tools: " + str(item.get("type")))
        elif kind == "turn.completed":
            usage = event.get("usage") or {}
            completed = True
    if not completed or not messages:
        raise _fail("Codex returned no completed answer" + (": " + diagnostics[-1] if diagnostics else ""))
    cached = usage.get("cached_input_tokens") or 0
    output = usage.get("output_tokens") or 0
    return Result(
        text=messages[-1],
        stop_reason="max_tokens" if output > max_tokens else "end_turn",
        usage={"input_tokens": max(0, (usage.get("input_tokens") or 0) - cached), "output_tokens": output,
               "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0},
        model=model, request_id=thread_id,
        info={"transport_version": VERSION, "parser_version": 2, "raw_usage": usage, "diagnostics": diagnostics,
              "max_output_tokens_enforced": False, "output_cap_exceeded": output > max_tokens,
              "authentication": "ChatGPT subscription"})


def _decode(value) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value or ""


def call(cfg, params: dict) -> Result:
    env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "CODEX_API_KEY", "ANTHROPIC_API_KEY")}
    model, max_tokens = params["model"], params["max_tokens"]
    with tempfile.TemporaryDirectory(prefix="drp-codex-") as directory:
        argv = command(cfg.codex_bin, params, Path(directory))
        attempts = []
        for attempt in range(2):  # one more try, the same request, after a process timeout
            try:
                proc = subprocess.run(argv, input=user_text(params), capture_output=True, text=True, encoding="utf-8",
                                      timeout=cfg.timeout_s, cwd=directory, env=env)
                break
            except subprocess.TimeoutExpired as error:
                stdout = _decode(error.stdout)
                attempts.append({"attempt": attempt + 1, "timeout_s": cfg.timeout_s, "stdout": stdout,
                                 "stderr": _decode(error.stderr)})
                terminal = False
                for line in stdout.splitlines():
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    kind = event.get("type")
                    terminal |= kind in ("turn.completed", "turn.failed")
                    if kind == "item.completed" and event.get("item", {}).get("type") not in (
                            "agent_message", "reasoning", "error"):
                        terminal = True
                if terminal:  # a completed answer may precede a hung shutdown: accept it, with every usual check
                    result = parse_stream(stdout.splitlines(), model, max_tokens)
                    result.info.update(timeout_attempts=attempts, process_timeout_after_completed_turn=True)
                    return result
                if attempt == 1:
                    raise _fail("Codex timed out twice without a completed answer") from error
            except OSError as error:
                raise _fail(str(error)) from error
        if proc.returncode:
            try:
                parse_stream(proc.stdout.splitlines(), model, max_tokens)
            except TransportError as error:
                raise _fail(f"Codex exited {proc.returncode}: {error}; " + proc.stderr[-1000:]) from error
            raise _fail(f"Codex exited {proc.returncode}: " + proc.stderr[-2000:])
        result = parse_stream(proc.stdout.splitlines(), model, max_tokens)
        result.info.update(timeout_attempts=attempts, timeout_recovery_version=1)
        return result
