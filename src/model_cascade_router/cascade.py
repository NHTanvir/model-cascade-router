"""Tiers in order: the first whose hard gates all pass (and whose soft mean clears the threshold) answers."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from . import cost as cost_mod
from .gates import Context, Gate, Outcome
from .trace import Trace
from .types import Attempt, CascadeRejected, Reply, Result


@dataclass
class Tier:
    name: str
    call: Callable[..., Any]
    price_in_per_m: float | None = None
    price_out_per_m: float | None = None


class Cascade:
    def __init__(
        self,
        tiers: Sequence[Tier],
        gates: Sequence[Gate] = (),
        threshold: float = 0.5,
        start_at: Sequence[tuple[Callable[[list[dict[str, Any]]], bool], str]] = (),
        max_cost_usd: float | None = None,
        strict: bool = False,
        trace: Trace | None = None,
    ) -> None:
        if not tiers:
            raise ValueError("a cascade needs at least one tier")
        names = [t.name for t in tiers]
        if len(set(names)) != len(names):
            raise ValueError(f"tier names must be unique, got {names}")
        for _, target in start_at:
            if target not in names:
                raise ValueError(f"start_at names unknown tier {target!r}; tiers are {names}")
        self.tiers = list(tiers)
        self.gates = list(gates)
        self.threshold = threshold
        self.start_at = list(start_at)
        self.max_cost_usd = max_cost_usd
        self.strict = strict
        self.trace = trace

    def _start(self, messages: list[dict[str, Any]]) -> int:
        for predicate, name in self.start_at:
            if predicate(messages):
                return next(i for i, t in enumerate(self.tiers) if t.name == name)
        return 0

    def _evaluate(
        self, reply: Reply, ctx: Context, outcomes: list[tuple[Gate, Outcome]], attempt: Attempt
    ) -> list[str]:
        failed: list[str] = []
        scores: list[float] = []
        judge_cost: list[float | None] = []
        for gate, o in outcomes:
            if gate.hard:
                attempt.gates[gate.name] = "pass" if o.passed else "fail"
                if not o.passed:
                    failed.append(f"{gate.name}: {o.detail}" if o.detail else gate.name)
            else:
                s = o.score if o.score is not None else 0.0
                attempt.gates[gate.name] = round(s, 3)
                scores.append(s)
            judge_cost.append(o.cost_usd)
        if scores and sum(scores) / len(scores) < self.threshold:
            failed.append(f"soft score {sum(scores) / len(scores):.2f} is below the threshold {self.threshold}")
        extra = cost_mod.total(judge_cost)
        if extra is not None:
            attempt.cost_usd = (attempt.cost_usd or 0.0) + extra
        return failed

    def _record(self, tier: Tier, reply: Reply, ms: int) -> Attempt:
        ti, to = reply.tokens
        return Attempt(tier.name, {}, ti, to, cost_mod.cost(ti, to, tier.price_in_per_m, tier.price_out_per_m), ms)

    def _final(
        self,
        tier: Tier,
        reply: Reply | None,
        attempts: list[Attempt],
        accepted: bool,
        failed: list[str],
        started: float,
        stopped: str | None,
        messages: list[dict[str, Any]],
        run_id: str | None,
    ) -> Result:
        res = Result(
            reply.text if reply else None,
            reply.tool_calls if reply else [],
            tier.name,
            accepted,
            cost_mod.total([a.cost_usd for a in attempts]),
            int((time.perf_counter() - started) * 1000),
            attempts,
            failed,
            stopped,
        )
        if self.trace:
            self.trace.write(res, run_id)
        if not accepted and self.strict:
            raise CascadeRejected(res)
        return res

    def run(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> Result:
        """Caller kwargs (and tools, when given) are passed to every tier unchanged; this library adds nothing."""
        started = time.perf_counter()
        fwd = {**kwargs, **({"tools": tools} if tools is not None else {})}
        ctx = Context(messages, tools, kwargs)
        attempts: list[Attempt] = []
        reply: Reply | None = None
        failed: list[str] = []
        last_error: Exception | None = None
        i0 = self._start(messages)
        for idx in range(i0, len(self.tiers)):
            tier = self.tiers[idx]
            if (
                idx > i0
                and self.max_cost_usd is not None
                and (cost_mod.total([a.cost_usd for a in attempts]) or 0.0) >= self.max_cost_usd
            ):
                return self._final(
                    self.tiers[idx - 1], reply, attempts, False, failed, started, "max_cost", messages, run_id
                )
            t0 = time.perf_counter()
            try:
                out = tier.call(messages, **fwd)
                if inspect.isawaitable(out):
                    raise TypeError(f"tier {tier.name!r} is async; use arun")
                r = Reply.of(out)
            except TypeError as error:
                if "use arun" in str(error):
                    raise
                last_error = error
                attempts.append(
                    Attempt(
                        tier.name,
                        {},
                        error=f"{type(error).__name__}: {error}",
                        ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
                failed = [f"call: {error}"]
                continue
            except Exception as error:
                last_error = error
                attempts.append(
                    Attempt(
                        tier.name,
                        {},
                        error=f"{type(error).__name__}: {error}",
                        ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
                failed = [f"call: {error}"]
                continue
            a = self._record(tier, r, int((time.perf_counter() - t0) * 1000))
            attempts.append(a)
            reply = r
            outs: list[tuple[Gate, Outcome]] = []
            for g in self.gates:
                o = g.check(r, ctx)
                if inspect.isawaitable(o):
                    raise TypeError(f"gate {g.name!r} is async; use arun")
                outs.append((g, o))
            failed = self._evaluate(r, ctx, outs, a)
            if not failed:
                return self._final(tier, r, attempts, True, [], started, None, messages, run_id)
        if reply is None and last_error is not None:
            raise last_error
        return self._final(
            self.tiers[-1] if reply is not None and attempts[-1].error is None else self.tiers[len(self.tiers) - 1],
            reply,
            attempts,
            False,
            failed,
            started,
            None,
            messages,
            run_id,
        )

    async def arun(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        run_id: str | None = None,
        **kwargs: Any,
    ) -> Result:
        """Same decisions as run; tiers and gates may be async or plain functions (plain ones run in a thread)."""
        started = time.perf_counter()
        fwd = {**kwargs, **({"tools": tools} if tools is not None else {})}
        ctx = Context(messages, tools, kwargs)
        attempts: list[Attempt] = []
        reply: Reply | None = None
        failed: list[str] = []
        last_error: Exception | None = None
        i0 = self._start(messages)
        for idx in range(i0, len(self.tiers)):
            tier = self.tiers[idx]
            if (
                idx > i0
                and self.max_cost_usd is not None
                and (cost_mod.total([a.cost_usd for a in attempts]) or 0.0) >= self.max_cost_usd
            ):
                return self._final(
                    self.tiers[idx - 1], reply, attempts, False, failed, started, "max_cost", messages, run_id
                )
            t0 = time.perf_counter()
            try:
                out = (
                    tier.call(messages, **fwd)
                    if inspect.iscoroutinefunction(tier.call)
                    else await asyncio.to_thread(tier.call, messages, **fwd)
                )
                if inspect.isawaitable(out):
                    out = await out
                r = Reply.of(out)
            except Exception as error:
                last_error = error
                attempts.append(
                    Attempt(
                        tier.name,
                        {},
                        error=f"{type(error).__name__}: {error}",
                        ms=int((time.perf_counter() - t0) * 1000),
                    )
                )
                failed = [f"call: {error}"]
                continue
            a = self._record(tier, r, int((time.perf_counter() - t0) * 1000))
            attempts.append(a)
            reply = r
            outs: list[tuple[Gate, Outcome]] = []
            for g in self.gates:
                o = (
                    await g.check(r, ctx)
                    if inspect.iscoroutinefunction(g.check)
                    else await asyncio.to_thread(g.check, r, ctx)
                )
                if inspect.isawaitable(o):
                    o = await o
                outs.append((g, o))
            failed = self._evaluate(r, ctx, outs, a)
            if not failed:
                return self._final(tier, r, attempts, True, [], started, None, messages, run_id)
        if reply is None and last_error is not None:
            raise last_error
        return self._final(self.tiers[-1], reply, attempts, False, failed, started, None, messages, run_id)
