"""Claude through the Claude Code CLI in headless mode: one `claude -p` subprocess per
request, signed in with the CLI's own login (a Claude subscription), not an API key.
Claude Opus 5 and Claude Sonnet 5 (Figure 2, Table 3) and Fable 5.1 (the labels) ran
this way.

- The system prompt goes out as --system-prompt and the user message on stdin.
  --tools "" --strict-mcp-config --setting-sources "" drop the built-in tools, every
  MCP server and the settings files, and the subprocess runs in an empty directory, so
  no CLAUDE.md or project settings are picked up. Claude Code still puts its own
  environment preamble ahead of the prompt (platform, working directory, date). That
  preamble names a shell, and with the tools off a model would sometimes answer with a
  shell command written out as text, so NO_TOOLS_NOTE ends every system prompt. It is
  added here, after the request's parameters are built, so it is not part of the
  request's cache key.
- The model and the effort as configured; max_tokens goes out as
  CLAUDE_CODE_MAX_OUTPUT_TOKENS.
- The reasoning text does not come back in print mode (the thinking blocks are
  empty); its token count does (usage.thinking_tokens).
- A JSON schema (the judge's answer) goes out as --json-schema, which the CLI
  implements as a tool call the model makes and a further turn completes; a model that
  writes text first needs a turn or two more, so five turns are allowed then.
- ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN are removed from the subprocess's
  environment, so the CLI never bills an API key by accident.
"""

import json
import os
import subprocess
import tempfile
from typing import List, Optional

from .base import Result, TransportError, user_text

CREDENTIAL_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
NO_TOOLS_NOTE = ("You have no tools in this session and cannot run commands or read files, whatever the environment "
                 "description above says: reply with your final answer in the requested format.")

_workdir: Optional[str] = None


def _empty_dir() -> str:
    global _workdir
    if _workdir is None or not os.path.isdir(_workdir):
        _workdir = tempfile.mkdtemp(prefix="drp-claude-code-")
    return _workdir


def argv(binary: str, params: dict) -> List[str]:
    schema = ((params.get("output_config") or {}).get("format") or {}).get("schema")
    return [
        binary, "-p",
        "--output-format", "stream-json", "--verbose",
        "--tools", "", "--strict-mcp-config", "--setting-sources", "",
        "--no-session-persistence", "--max-turns", "5" if schema else "1",
        "--model", params["model"],
        "--effort", params["output_config"]["effort"],
        "--system-prompt", params["system"].rstrip() + "\n\n" + NO_TOOLS_NOTE,
        *(["--json-schema", json.dumps(schema)] if schema else []),
    ]


def parse_stream(lines) -> Result:
    """The CLI's stream-json events as a Result; TransportError on an error result or none."""
    init = result = rate = None
    thinking = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = d.get("type")
        if t == "system" and d.get("subtype") == "init":
            init = d
        elif t == "assistant":  # thinking blocks come back empty in print mode
            thinking += [b["thinking"] for b in (d.get("message") or {}).get("content") or []
                         if b.get("type") == "thinking" and b.get("thinking")]
        elif t == "rate_limit_event":
            rate = d.get("rate_limit_info")
        elif t == "result":
            result = d
    limited = bool(rate) and rate.get("status") not in (None, "allowed")
    if result is None:
        raise TransportError("no result event from the CLI" + (" (rate limited)" if limited else ""), "ClaudeCodeError")
    if result.get("is_error"):
        reason = result.get("result") or result.get("terminal_reason") or "error"
        when = f" (resets at {rate.get('resetsAt')})" if limited and rate.get("resetsAt") else ""
        raise TransportError(f"{reason}{when}", "ClaudeCodeError")
    u = result.get("usage") or {}
    models = list((result.get("modelUsage") or {}).keys())
    return Result(
        text=result.get("result") or "",
        stop_reason=result.get("stop_reason"),
        usage={"input_tokens": u.get("input_tokens") or 0, "output_tokens": u.get("output_tokens") or 0,
               "cache_read_input_tokens": u.get("cache_read_input_tokens") or 0,
               "cache_creation_input_tokens": u.get("cache_creation_input_tokens") or 0,
               "thinking_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0},
        model=models[0] if models else (init or {}).get("model"),
        request_id=result.get("session_id"),
        thinking="".join(thinking))


def call(cfg, params: dict) -> Result:
    env = {k: v for k, v in os.environ.items() if k not in CREDENTIAL_VARS}
    env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(params["max_tokens"])
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    try:
        proc = subprocess.run(argv(cfg.claude_code_bin, params), input=user_text(params), capture_output=True,
                              text=True, encoding="utf-8", timeout=cfg.timeout_s, env=env, cwd=_empty_dir())
    except subprocess.TimeoutExpired as e:
        raise TransportError(f"the CLI did not answer within {cfg.timeout_s:g} s", "ClaudeCodeError") from e
    except OSError as e:
        raise TransportError(f"cannot run {cfg.claude_code_bin!r}: {e}", "ClaudeCodeError") from e
    try:
        return parse_stream(proc.stdout.splitlines())
    except TransportError as e:
        if proc.returncode and "no result event" in str(e):
            tail = (proc.stderr or "").strip().splitlines()[-3:]
            raise TransportError(f"the CLI exited with {proc.returncode}: {' | '.join(tail) or 'no output'}",
                                 "ClaudeCodeError") from e
        raise
