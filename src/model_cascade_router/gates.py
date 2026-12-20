"""Checks on a tier's answer. Hard gates must all pass and a soft score can never rescue a failed one."""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import schema as schema_mod
from .types import Reply


@dataclass
class Context:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Outcome:
    """A hard gate sets `passed`; a soft gate sets `score` (0 to 1). A judge also reports its own tokens and cost."""

    passed: bool = True
    score: float | None = None
    detail: str = ""
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None


@dataclass
class Gate:
    name: str
    hard: bool
    check: Callable[[Reply, Context], Any]


REFUSAL = (
    r"^\s*(i'?m sorry|i am sorry|sorry,|i can(?:no|')t (?:help|assist|comply|do)|i cannot (?:help|assist|comply|do|provide)|i'?m unable|i am unable|as an ai)",
)


def non_empty() -> Gate:
    def check(r: Reply, c: Context) -> Outcome:
        ok = bool((r.text or "").strip()) or bool(r.tool_calls)
        return Outcome(ok, detail="" if ok else "the reply has no text and no tool call")

    return Gate("non_empty", True, check)


def no_refusal(patterns: tuple[str, ...] = REFUSAL) -> Gate:
    compiled = [re.compile(p, re.I) for p in patterns]

    def check(r: Reply, c: Context) -> Outcome:
        hit = next((p.pattern for p in compiled if p.search(r.text or "")), None)
        return Outcome(hit is None, detail=f"looks like a refusal ({hit})" if hit else "")

    return Gate("no_refusal", True, check)


def regex(pattern: str, must_match: bool = True) -> Gate:
    rx = re.compile(pattern)

    def check(r: Reply, c: Context) -> Outcome:
        found = bool(rx.search(r.text or ""))
        return Outcome(
            found == must_match,
            detail="" if found == must_match else f"pattern {pattern!r} {'did not match' if must_match else 'matched'}",
        )

    return Gate("regex", True, check)


def _parse_json(text: str) -> Any:
    t = (text or "").strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    return json.loads(m.group(1) if m else t)


def json_schema(schema: dict[str, Any], backend: str = "builtin") -> Gate:
    def check(r: Reply, c: Context) -> Outcome:
        try:
            value = _parse_json(r.text or "")
        except json.JSONDecodeError as error:
            return Outcome(False, detail=f"not valid JSON ({error.msg})")
        if backend == "jsonschema":
            jsonschema: Any = importlib.import_module("jsonschema")

            try:
                jsonschema.validate(value, schema)
            except jsonschema.ValidationError as error:
                return Outcome(False, detail=error.message)
            return Outcome(True)
        errors = schema_mod.validate(value, schema)
        return Outcome(not errors, detail="; ".join(errors[:3]))

    return Gate("json_schema", True, check)


def _tool_name(t: dict[str, Any]) -> str | None:
    return (t.get("function") or {}).get("name") or t.get("name")


def _tool_schema(t: dict[str, Any]) -> dict[str, Any]:
    return (t.get("function") or {}).get("parameters") or t.get("input_schema") or t.get("parameters") or {}


def tool_exists(required: bool = False) -> Gate:
    def check(r: Reply, c: Context) -> Outcome:
        names = {_tool_name(t) for t in c.tools or []}
        bad = [tc.get("name") for tc in r.tool_calls if tc.get("name") not in names]
        if bad:
            return Outcome(False, detail=f"tool(s) not offered: {bad}")
        if required and not r.tool_calls:
            return Outcome(False, detail="a tool call was required and none was made")
        return Outcome(True)

    return Gate("tool_exists", True, check)


def tool_args() -> Gate:
    def check(r: Reply, c: Context) -> Outcome:
        by_name = {_tool_name(t): _tool_schema(t) for t in c.tools or []}
        problems: list[str] = []
        for tc in r.tool_calls:
            args = tc.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args or "{}")
                except json.JSONDecodeError:
                    problems.append(f"{tc.get('name')}: arguments are not valid JSON")
                    continue
            sch = by_name.get(tc.get("name"))
            if sch is None:
                problems.append(f"{tc.get('name')}: no such tool")
                continue
            problems.extend(f"{tc.get('name')}: {e}" for e in schema_mod.validate(args, sch))
        return Outcome(not problems, detail="; ".join(problems[:3]))

    return Gate("tool_args", True, check)


def min_length(n: int) -> Gate:
    def check(r: Reply, c: Context) -> Outcome:
        ln = len((r.text or "").strip())
        return Outcome(score=min(1.0, ln / n) if n else 1.0)

    return Gate("min_length", False, check)


def judge(
    call: Callable[[str], Any], rubric: str, price_in_per_m: float | None = None, price_out_per_m: float | None = None
) -> Gate:
    """A soft gate: another model scores the answer 0 to 10 against your rubric. Its own tokens and cost are added to the run."""
    from .cost import cost

    def check(r: Reply, c: Context) -> Outcome:
        prompt = f"Rubric: {rubric}\n\nQuestion:\n{(c.messages[-1].get('content') if c.messages else '')}\n\nAnswer:\n{r.text}\n\nScore the answer from 0 to 10. Reply with the number only."
        jr = Reply.of(call(prompt))
        m = re.search(r"\d+(?:\.\d+)?", jr.text or "")
        ti, to = jr.tokens
        score = min(10.0, float(m.group())) / 10 if m else 0.0
        return Outcome(
            score=score,
            detail="" if m else "the judge gave no number",
            tokens_in=ti,
            tokens_out=to,
            cost_usd=cost(ti, to, price_in_per_m, price_out_per_m),
        )

    return Gate("judge", False, check)
