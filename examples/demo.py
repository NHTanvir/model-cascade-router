"""A runnable cascade with two fake tiers: `model-cascade eval examples.demo:cascade examples/prompts.jsonl --baseline big`."""

import json

from model_cascade_router import Cascade, Gate, Outcome, Tier, gates


def small(messages, **kw):
    q = messages[-1]["content"]
    if "json" in q:
        return {"text": "not json", "usage": {"input": 20, "output": 5}}
    return {"text": f"small:{q}", "usage": {"input": 20, "output": 5}}


def big(messages, **kw):
    q = messages[-1]["content"]
    if "json" in q:
        return {"text": json.dumps({"answer": q}), "usage": {"input": 20, "output": 12}}
    return {"text": f"big:{q}", "usage": {"input": 20, "output": 12}}


def json_when_asked(reply, ctx):
    if "json" not in ctx.messages[-1]["content"]:
        return Outcome(True)
    try:
        json.loads(reply.text or "")
        return Outcome(True)
    except json.JSONDecodeError:
        return Outcome(False, detail="the prompt asked for JSON")


cascade = Cascade(
    [Tier("small", small, 0.1, 0.4), Tier("big", big, 2.0, 8.0)],
    gates=[gates.non_empty(), gates.no_refusal(), Gate("json_when_asked", True, json_when_asked)],
)
