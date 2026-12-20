"""Turn a client you already have into a tier. No SDK is imported here: you pass the client, so versions never clash."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from .types import Reply


def _g(o: Any, key: str, default: Any = None) -> Any:
    return o.get(key, default) if isinstance(o, dict) else getattr(o, key, default)


def _args(v: Any) -> Any:
    if isinstance(v, str):
        try:
            return json.loads(v or "{}")
        except json.JSONDecodeError:
            return v
    return v


def from_openai_response(resp: Any) -> Reply:
    choice = (_g(resp, "choices") or [None])[0]
    msg = _g(choice, "message") or {}
    calls = [
        {
            "id": _g(c, "id"),
            "name": _g(_g(c, "function"), "name"),
            "arguments": _args(_g(_g(c, "function"), "arguments")),
        }
        for c in (_g(msg, "tool_calls") or [])
    ]
    u = _g(resp, "usage")
    usage = (
        {"input": int(_g(u, "prompt_tokens", 0) or 0), "output": int(_g(u, "completion_tokens", 0) or 0)} if u else None
    )
    return Reply(_g(msg, "content"), calls, usage, resp)


def from_anthropic_response(resp: Any) -> Reply:
    blocks = _g(resp, "content") or []
    text = "".join(str(_g(b, "text", "")) for b in blocks if _g(b, "type") == "text")
    calls = [
        {"id": _g(b, "id"), "name": _g(b, "name"), "arguments": _g(b, "input") or {}}
        for b in blocks
        if _g(b, "type") == "tool_use"
    ]
    u = _g(resp, "usage")
    usage = {"input": int(_g(u, "input_tokens", 0) or 0), "output": int(_g(u, "output_tokens", 0) or 0)} if u else None
    return Reply(text or None, calls, usage, resp)


def openai(client: Any, model: str, **fixed: Any) -> Callable[..., Reply]:
    """`fixed` goes to every call; the caller's kwargs are added on top, and nothing else is ever set."""

    def call(messages: list[dict[str, Any]], **kw: Any) -> Reply:
        return from_openai_response(client.chat.completions.create(model=model, messages=messages, **{**fixed, **kw}))

    return call


def anthropic(client: Any, model: str, **fixed: Any) -> Callable[..., Reply]:
    def call(messages: list[dict[str, Any]], **kw: Any) -> Reply:
        return from_anthropic_response(client.messages.create(model=model, messages=messages, **{**fixed, **kw}))

    return call


def http_openai(
    base_url: str,
    model: str,
    api_key_env: str | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    **fixed: Any,
) -> Callable[..., Reply]:
    """Any OpenAI-compatible endpoint (a local Ollama, vLLM, a gateway) with only the standard library."""

    def call(messages: list[dict[str, Any]], **kw: Any) -> Reply:
        h = {"content-type": "application/json", **(headers or {})}
        if api_key_env and os.environ.get(api_key_env):
            h["authorization"] = f"Bearer {os.environ[api_key_env]}"
        body = json.dumps({"model": model, "messages": messages, **fixed, **kw}).encode()
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                return from_openai_response(json.loads(r.read()))
        except urllib.error.HTTPError as error:
            raise RuntimeError(
                f"HTTP {error.code} from {base_url}: {error.read()[:200].decode('utf-8', 'replace')}"
            ) from error

    return call
