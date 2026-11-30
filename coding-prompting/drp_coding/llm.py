"""Requests to a model, with an on-disk response cache.

A request is a dict of Messages API parameters (the model, the system prompt, the user
message, max_tokens, the reasoning settings, and for the judge the answer's JSON schema)
plus a sample id. Its cache key is a hash of the parameters and the sample id, so the
same prompt in two games, or the two votes of one judgment, are distinct requests, while
running a run again into the same folder replays every answered request from the cache
and sends only the rest. A transport (transports/) carries the request: the Claude Code
CLI, the Codex CLI, or OpenRouter.

The parameters are built the same way whatever the transport, in the shape of the
Claude Messages API; the user message is cut into segments with a prompt-cache
breakpoint after each shared one (the rules ahead of the case in the agent's prompt, the
task ahead of the evidence in the judge's). The CLIs take no breakpoints and send the
segments joined; the segments are part of the cache key all the same.
"""

import hashlib
import json
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .transports import claude_code, codex, openrouter
from .transports.base import TransportError

TRANSPORTS = {"claude_code": claude_code, "codex": codex, "openrouter": openrouter}
THINKING = {"type": "adaptive", "display": "summarized"}  # sent as part of every request (and its key)
CACHE_CONTROL = {"type": "ephemeral"}  # a 5-minute prompt-cache breakpoint
SEGMENT_MARKERS = ("\n## The case\n", "\n## Assertions and outcomes\n")  # a breakpoint goes before each


@dataclass(frozen=True)
class ModelConfig:
    model: str
    transport: str  # claude_code | codex | openrouter
    effort: str = "medium"
    max_tokens: int = 16000
    concurrency: int = 10  # requests at a time
    max_retries: int = 3  # further attempts at a request that failed
    timeout_s: float = 600.0  # per attempt
    claude_code_bin: str = "claude"
    codex_bin: str = "codex"
    openrouter_provider: Tuple[str, ...] = ()  # the hosts allowed to serve the model, in order of preference
    openrouter_allow_fallbacks: bool = False

    def __post_init__(self):
        if self.transport not in TRANSPORTS:
            raise ValueError(f"unknown transport {self.transport!r}; expected one of {sorted(TRANSPORTS)}")
        object.__setattr__(self, "openrouter_provider", tuple(self.openrouter_provider))


def segments(user: str) -> List[str]:
    """The user message cut before each marker it holds (they concatenate to the message)."""
    cuts, after = [], 0
    for marker in SEGMENT_MARKERS:
        pos = user.find(marker, after)
        if pos >= 0:
            cuts.append(pos + 1)
            after = pos + 1
    out, start = [], 0
    for c in cuts:
        out.append(user[start:c])
        start = c
    out.append(user[start:])
    return [x for x in out if x]


def params(cfg: ModelConfig, system: str, user: str, schema: Optional[dict] = None) -> dict:
    """The request's parameters (what the cache key hashes)."""
    parts = segments(user)
    shared, rest = (parts[:-1], parts[-1]) if len(parts) > 1 else (parts, "")
    content = [{"type": "text", "text": seg, "cache_control": CACHE_CONTROL} for seg in shared]
    if rest:
        content.append({"type": "text", "text": rest})
    p = {
        "model": cfg.model, "max_tokens": cfg.max_tokens, "system": system,
        "messages": [{"role": "user", "content": content}],
        "thinking": THINKING,
        "output_config": {"effort": cfg.effort, **({"format": {"type": "json_schema", "schema": schema}} if schema else {})},
    }
    if cfg.transport == "codex":
        p.update(_transport="codex", _transport_version=codex.VERSION)
    elif cfg.transport == "openrouter":
        p.update(_transport="openrouter", _transport_version=openrouter.VERSION,
                 _provider=list(cfg.openrouter_provider), _allow_fallbacks=cfg.openrouter_allow_fallbacks)
    return p


def request_key(p: dict, sample: str) -> str:
    """The cache key of one request: a hash of its parameters, and the sample id."""
    return hashlib.sha1(json.dumps(p, sort_keys=True).encode()).hexdigest()[:24] + "-" + sample


@dataclass
class Response:
    """What is kept of a request: the answer (with the reasoning, where it came back, ahead
    of it in <think> tags), and `error`: None for an answer, 'refusal' when the model
    declined (cached: an answer of sorts), 'api:<kind>' when every attempt failed (not
    cached, so a rerun sends the request again)."""

    key: str
    text: str = ""
    stop_reason: Optional[str] = None
    usage: dict = field(default_factory=dict)
    model: Optional[str] = None
    request_id: Optional[str] = None
    error: Optional[str] = None
    cached: bool = False
    elapsed_s: float = 0.0
    transport_info: Optional[dict] = None

    @property
    def truncated(self) -> bool:
        return self.stop_reason == "max_tokens"

    @property
    def answered(self) -> bool:
        return self.error is None or self.error.startswith("refusal")

    def to_record(self) -> dict:
        return {"key": self.key, "stop_reason": self.stop_reason, "usage": dict(self.usage), "model": self.model,
                "request_id": self.request_id, "error": self.error, "cached": self.cached,
                "elapsed_s": round(self.elapsed_s, 2),
                **({"transport_info": self.transport_info} if self.transport_info is not None else {})}

    @classmethod
    def from_cache_record(cls, rec: dict) -> "Response":
        return cls(rec["key"], rec.get("text", ""), rec.get("stop_reason"), rec.get("usage") or {}, rec.get("model"),
                   rec.get("request_id"), rec.get("error"), cached=True, elapsed_s=rec.get("elapsed_s") or 0.0,
                   transport_info=rec.get("transport_info"))


class Requester:
    """Completes requests: from the cache when answered before, else through the transport,
    `concurrency` at a time, each answer appended to the cache file as it arrives."""

    def __init__(self, cfg: ModelConfig, cache_path: Optional[Path] = None, log=print):
        self.cfg = cfg
        self.transport = TRANSPORTS[cfg.transport]
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.log = log
        self._cache: Dict[str, dict] = {}
        if self.cache_path is not None and self.cache_path.exists():
            with self.cache_path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self._cache[rec["key"]] = rec
        self._lock = threading.Lock()
        self.stats: Counter = Counter()

    def _store(self, r: Response) -> None:
        rec = {**r.to_record(), "text": r.text}
        with self._lock:
            self._cache[r.key] = rec
            if self.cache_path is not None:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

    def _call(self, key: str, p: dict) -> Response:
        """One request, with up to max_retries further attempts at a retryable failure."""
        err = "api:unknown"
        for attempt in range(self.cfg.max_retries + 1):
            started = time.monotonic()
            try:
                result = self.transport.call(self.cfg, p)
            except TransportError as e:
                if not e.retryable:
                    raise
                err = f"api:{e.kind}"
                self.log(f"{self.cfg.model}: request {key} failed ({e}), attempt {attempt + 1} / {self.cfg.max_retries + 1}")
                if attempt < self.cfg.max_retries:
                    time.sleep(min(60.0, 2.0 ** (attempt + 1)))
                continue
            text = result.text
            if result.thinking.strip():
                text = f"<think>\n{result.thinking.strip()}\n</think>\n" + text
            return Response(key, text, result.stop_reason, result.usage, result.model, result.request_id,
                            "refusal" if result.stop_reason == "refusal" else None,
                            elapsed_s=time.monotonic() - started, transport_info=result.info)
        return Response(key, "", None, {}, self.cfg.model, None, err)

    def complete(self, requests: Sequence[Tuple[dict, str]]) -> List[Response]:
        """One Response per (parameters, sample id), in order."""
        keys = [request_key(p, sample) for p, sample in requests]
        todo: Dict[str, dict] = {}
        for key, (p, _) in zip(keys, requests):
            if key in self._cache:
                self.stats["cache_hits"] += 1
            else:
                todo.setdefault(key, p)
        fresh: Dict[str, Response] = {}
        if todo:
            self.log(f"{self.cfg.model}: sending {len(todo)} request(s) through {self.cfg.transport}, "
                     f"{self.cfg.concurrency} at a time")
            queue, failure = iter(todo.items()), None
            with ThreadPoolExecutor(max_workers=max(1, self.cfg.concurrency)) as pool:
                pending = {}

                def submit():
                    item = next(queue, None)
                    if item is not None:
                        pending[pool.submit(self._call, *item)] = item[0]

                for _ in range(max(1, self.cfg.concurrency)):
                    submit()
                while pending:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        pending.pop(future)
                        try:
                            r = future.result()
                        except TransportError as e:  # not retryable: let the requests in flight finish, then stop
                            failure = failure or e
                            continue
                        self._account(r)
                        if r.answered:
                            self._store(r)
                        fresh[r.key] = r
                        if failure is None:
                            submit()
                    if len(fresh) % 20 == 0 and fresh:
                        self.log(f"{self.cfg.model}: {len(fresh)} / {len(todo)} answered")
            if failure is not None:
                raise failure
        return [fresh[k] if k in fresh else Response.from_cache_record(self._cache[k]) for k in keys]

    def _account(self, r: Response) -> None:
        with self._lock:
            s = self.stats
            s["requests"] += 1
            if r.answered:
                for k, v in r.usage.items():
                    s[k] += v or 0
            if r.error is None:
                s["truncated"] += int(r.truncated)
            elif r.error.startswith("refusal"):
                s["refusals"] += 1
            else:
                s["failed_requests"] += 1
            s["elapsed_s"] += r.elapsed_s

    def snapshot(self) -> dict:
        with self._lock:
            out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.stats.items()}
        return {**out, "model": self.cfg.model, "effort": self.cfg.effort, "transport": self.cfg.transport}
