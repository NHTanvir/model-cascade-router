"""Plain data: what a tier returns, what each attempt did, and the final result."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Reply:
    text: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] | None = None
    raw: Any = None

    @staticmethod
    def of(value: Any) -> Reply:
        """A tier may return a Reply, a plain string, or a dict with text / tool_calls / usage."""
        if isinstance(value, Reply):
            return value
        if isinstance(value, str):
            return Reply(text=value)
        if isinstance(value, dict):
            return Reply(value.get("text"), list(value.get("tool_calls") or []), value.get("usage"), value)
        raise TypeError(f"a tier must return a Reply, a str or a dict, got {type(value).__name__}")

    @property
    def tokens(self) -> tuple[int | None, int | None]:
        u = self.usage or {}
        return u.get("input"), u.get("output")


@dataclass
class Attempt:
    tier: str
    gates: dict[str, Any] = field(default_factory=dict)
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    ms: int = 0
    error: str | None = None


@dataclass
class Result:
    text: str | None
    tool_calls: list[dict[str, Any]]
    tier: str
    accepted: bool
    cost_usd: float | None
    ms: int
    attempts: list[Attempt]
    failed_gates: list[str] = field(default_factory=list)
    stopped: str | None = None


class CascadeRejected(Exception):
    def __init__(self, result: Result) -> None:
        super().__init__(
            f"no tier passed the gates; the last tier ({result.tier}) failed: {', '.join(result.failed_gates)}"
        )
        self.result = result
