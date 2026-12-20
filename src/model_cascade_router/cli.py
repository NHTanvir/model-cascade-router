"""model-cascade eval module:attr prompts.jsonl --baseline TIER: replay your prompts through the cascade and an always-big baseline."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .cascade import Cascade
from .cost import cost, savings, total
from .trace import Trace
from .types import Reply

EXIT_OK, EXIT_USAGE, EXIT_IMPORT, EXIT_LOW = 0, 2, 3, 4


def load_cascade(ref: str) -> Cascade:
    mod, _, attr = ref.partition(":")
    if not attr:
        raise ValueError("expected module:attr, for example my_app.llm:cascade")
    sys.path.insert(0, ".")
    obj = getattr(importlib.import_module(mod), attr)
    if callable(obj) and not isinstance(obj, Cascade):
        obj = obj()
    if not isinstance(obj, Cascade):
        raise ValueError(f"{ref} is a {type(obj).__name__}, not a Cascade")
    return obj


def matches(text: str | None, expected: str, mode: str) -> bool:
    t = (text or "").strip()
    return expected.strip() in t if mode == "contains" else t == expected.strip()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="model-cascade", description="Measure cascade savings on your own prompts.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("target", help="module:attr of a Cascade (or a function returning one)")
    e.add_argument("prompts", type=Path, help='JSONL: {"id", "messages", "tools"?, "expected"?}')
    e.add_argument("--baseline", required=True, help="the tier name to compare against, called alone on every prompt")
    e.add_argument("--match", choices=["exact", "contains"], default="exact")
    e.add_argument("--min-accept", type=float, default=0.0, help="exit 4 when the fraction accepted is below this")
    e.add_argument("--trace", type=Path)
    a = p.parse_args(argv)
    try:
        cascade = load_cascade(a.target)
    except (ImportError, AttributeError, ValueError) as error:
        print(f"error: cannot load {a.target}: {error}", file=sys.stderr)
        return EXIT_IMPORT
    base = next((t for t in cascade.tiers if t.name == a.baseline), None)
    if base is None:
        print(f"error: no tier named {a.baseline!r}; tiers are {[t.name for t in cascade.tiers]}", file=sys.stderr)
        return EXIT_USAGE
    if not a.prompts.exists():
        print(f"error: {a.prompts} not found", file=sys.stderr)
        return EXIT_USAGE
    if a.trace:
        cascade.trace = Trace(a.trace)
    cascade.strict = False
    per_tier: dict[str, int] = {}
    accepted = n = 0
    cc: list[float | None] = []
    bc: list[float | None] = []
    differ: list[str] = []
    exp_n = exp_cascade = exp_base = 0
    for line in a.prompts.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row: dict[str, Any] = json.loads(line)
        n += 1
        pid = str(row.get("id", n))
        tools = row.get("tools")
        res = cascade.run(row["messages"], tools=tools, run_id=pid)
        br = Reply.of(base.call(row["messages"], **({"tools": tools} if tools is not None else {})))
        per_tier[res.tier] = per_tier.get(res.tier, 0) + 1
        accepted += res.accepted
        cc.append(res.cost_usd)
        bc.append(cost(*br.tokens, base.price_in_per_m, base.price_out_per_m))
        if (res.text or "").strip() != (br.text or "").strip():
            differ.append(pid)
        if "expected" in row:
            exp_n += 1
            exp_cascade += matches(res.text, str(row["expected"]), a.match)
            exp_base += matches(br.text, str(row["expected"]), a.match)
    if n == 0:
        print("error: the prompts file is empty", file=sys.stderr)
        return EXIT_USAGE
    c_tot, b_tot = total(cc), total(bc)
    sv = savings(c_tot, b_tot)
    print(f"prompts: {n}   accepted by the gates: {accepted} ({100 * accepted / n:.0f}%)")
    for t in cascade.tiers:
        print(f"  answered by {t.name:<14} {per_tier.get(t.name, 0):>5}")
    print(
        f"cost: cascade {'n/a' if c_tot is None else f'${c_tot:.4f}'}   always-{base.name} {'n/a' if b_tot is None else f'${b_tot:.4f}'}   saved {'n/a (set tier prices)' if sv is None else f'{100 * sv:.0f}%'}"
    )
    if exp_n:
        print(f"matches expected ({a.match}): cascade {exp_cascade}/{exp_n}   always-{base.name} {exp_base}/{exp_n}")
    print(
        f"cascade answer differed from always-{base.name} on {len(differ)} prompt(s)"
        + (f": {', '.join(differ[:20])}" if differ else "")
    )
    return EXIT_LOW if accepted / n < a.min_accept else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
