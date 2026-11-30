"""Models served by OpenRouter (https://openrouter.ai), through its chat completions API.
GLM 5.3 and GLM 5.3 Flash (Figure 5) ran this way.

What goes out: the system prompt and the user message as two chat messages,
max_tokens, the effort as OpenRouter's `reasoning.effort` (low, medium or high; xhigh
and max go out as high), and for the judge's JSON answer the schema as a strict
`response_format` (every object closed). No sampling parameters. `provider.order`
names the hosts that may serve the model (an open-weight model has many, with different
quantizations, and not all honour a JSON schema), `allow_fallbacks` whether others may,
and `require_parameters` keeps OpenRouter from routing to a host that would ignore the
reasoning or JSON settings.

What comes back: the answer; the reasoning text where the host returns it, except under
a JSON schema, where the answer must stay one JSON object (its size is kept either way,
as usage.reasoning_tokens); the token counts; the host; and the cost OpenRouter billed
(usage.cost_usd). A JSON answer a host wrapped in a code fence is unwrapped.

Errors: a refused key, exhausted credits, a forbidden request, or OpenRouter's own 4xx
end the run; rate limits, server errors, timeouts, a host's own 404, and errors a host
reports inside a 200 response are retried.

The key: OPENROUTER_API_KEY, or else the file ~/.openrouter_key. It goes out in the
Authorization header only and is never logged or recorded.
"""

import os
from pathlib import Path
from typing import Optional, Tuple

from .base import Result, TransportError, user_text

VERSION = "openrouter-v1"  # part of the request's cache key
URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_FILE = Path.home() / ".openrouter_key"
EFFORTS = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}
STOP_REASONS = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}
FATAL_STATUS = {401: "unauthorized", 402: "insufficient_credits", 403: "forbidden"}


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key and KEY_FILE.exists():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise TransportError(f"no OpenRouter key: set OPENROUTER_API_KEY or write it to {KEY_FILE}", "no_key", False)
    return key


def strict_schema(value):
    """The schema with every object closed; an object with optional fields is refused."""
    if isinstance(value, list):
        return [strict_schema(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: strict_schema(v) for k, v in value.items()}
    if out.get("type") == "object":
        if set(out.get("required", [])) != set(out.get("properties", {})):
            raise ValueError("a strict JSON schema needs every property required")
        out["additionalProperties"] = False
    return out


def schema_of(params: dict) -> Optional[dict]:
    return ((params.get("output_config") or {}).get("format") or {}).get("schema")


def body(params: dict) -> dict:
    """The chat completions request for the request's parameters."""
    req = {
        "model": params["model"],
        "messages": [{"role": "system", "content": params.get("system") or ""},
                     {"role": "user", "content": user_text(params)}],
        "max_tokens": params["max_tokens"],
        "reasoning": {"effort": EFFORTS.get(params["output_config"]["effort"], "medium")},
        "usage": {"include": True},
        "provider": {"require_parameters": True,
                     **({"order": list(params["_provider"]), "allow_fallbacks": bool(params["_allow_fallbacks"])}
                        if params["_provider"] else {})},
    }
    schema = schema_of(params)
    if schema:
        req["response_format"] = {"type": "json_schema",
                                  "json_schema": {"name": "answer", "strict": True, "schema": strict_schema(schema)}}
    return req


def _text_of(content) -> str:
    if isinstance(content, list):  # content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _unfence(text: str) -> Tuple[str, bool]:
    s = text.strip()
    if s.startswith("```") and s.endswith("```"):
        inner = s[3:-3]
        return inner.split("\n", 1)[1] if "\n" in inner else inner, True
    return text, False


def parse(data: dict, model: str, json_answer: bool) -> Result:
    if data.get("error"):
        err = data["error"]
        code = err.get("code") if isinstance(err, dict) else None
        msg = err.get("message") if isinstance(err, dict) else str(err)
        raise TransportError(f"OpenRouter error in the response ({code}): {msg}", f"response_error_{code}")
    choices = data.get("choices") or []
    if not choices:
        raise TransportError("OpenRouter returned no choices", "no_choices")
    choice = choices[0]
    if choice.get("error"):  # a host's error, reported in the choice
        raise TransportError(f"host error: {choice['error'].get('message', choice['error'])}", "host_error")
    msg = choice.get("message") or {}
    text = _text_of(msg.get("content"))
    fenced = False
    if json_answer:
        text, fenced = _unfence(text)
    reasoning = msg.get("reasoning") if isinstance(msg.get("reasoning"), str) else ""
    finish = choice.get("finish_reason")
    u = data.get("usage") or {}
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return Result(
        text=text,
        stop_reason="refusal" if msg.get("refusal") else STOP_REASONS.get(finish, finish),
        usage={"input_tokens": max(0, (u.get("prompt_tokens") or 0) - cached),
               "output_tokens": u.get("completion_tokens") or 0, "cache_read_input_tokens": cached,
               "cache_creation_input_tokens": 0, "cost_usd": u.get("cost") or 0.0,
               "reasoning_tokens": ((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0},
        model=data.get("model") or model, request_id=data.get("id"),
        thinking=reasoning if (reasoning.strip() and not json_answer) else "",
        info={"transport_version": VERSION, "provider": data.get("provider"), "finish_reason": finish,
              "native_finish_reason": choice.get("native_finish_reason"),
              "reasoning_returned": bool(reasoning.strip()), "json_unfenced": fenced})


def call(cfg, params: dict) -> Result:
    import httpx

    headers = {"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json", "X-Title": "drp-coding"}
    try:
        with httpx.Client(timeout=cfg.timeout_s) as client:
            resp = client.post(URL, headers=headers, json=body(params))
    except httpx.TimeoutException as e:
        raise TransportError(f"no answer within {cfg.timeout_s:g} s", "timeout") from e
    except httpx.HTTPError as e:
        raise TransportError(f"transport error: {type(e).__name__}", "transport") from e
    if resp.status_code != 200:
        try:
            err = resp.json().get("error") or {}
        except ValueError:
            err = {"message": resp.text[:300]}
        detail = err.get("message", "") if isinstance(err, dict) else str(err)
        # a host's own error, relayed with its name and raw answer (a listed host may say it does not serve the model)
        upstream = ((err.get("metadata") or {}).get("provider_name")) if isinstance(err, dict) else None
        if upstream:
            detail += f" [{upstream}: {str((err.get('metadata') or {}).get('raw') or '')[:300]}]"
        if resp.status_code in FATAL_STATUS:
            raise TransportError(f"HTTP {resp.status_code} ({FATAL_STATUS[resp.status_code]}): {detail}",
                                 FATAL_STATUS[resp.status_code], False)
        retryable = (resp.status_code in (408, 409, 425, 429) or resp.status_code >= 500
                     or (bool(upstream) and resp.status_code == 404))
        raise TransportError(f"HTTP {resp.status_code}: {detail}", f"http_{resp.status_code}", retryable)
    try:
        data = resp.json()
    except ValueError as e:
        raise TransportError("the response is not JSON", "bad_json") from e
    return parse(data, params["model"], json_answer=bool(schema_of(params)))
