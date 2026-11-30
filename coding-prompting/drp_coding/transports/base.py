"""What a transport returns, and how it fails."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Result:
    """One answered request: the answer, the reasoning text where the transport returns
    it, the stop reason (end_turn, max_tokens, refusal, ...), the token counts, the model
    that answered, and what else the transport reports."""

    text: str
    stop_reason: Optional[str] = None
    usage: dict = field(default_factory=dict)
    model: Optional[str] = None
    request_id: Optional[str] = None
    thinking: str = ""
    info: Optional[dict] = None


class TransportError(RuntimeError):
    """A request that was not answered. `retryable` False ends the run, since every further
    request would fail the same way (a refused key, exhausted credits, a broken CLI)."""

    def __init__(self, message: str, kind: str, retryable: bool = True):
        super().__init__(message)
        self.kind, self.retryable = kind, retryable


def user_text(params: dict) -> str:
    """The user message as one string (the prompt-cache segments joined)."""
    (message,) = params["messages"]
    content = message["content"]
    return content if isinstance(content, str) else "".join(b["text"] for b in content)
