import asyncio
import json
import pathlib

import pytest

from model_cascade_router import Cascade, CascadeRejected, Gate, Outcome, Tier, Trace, gates
from model_cascade_router.schema import UnsupportedSchema, validate

SCHEMA = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}, "additionalProperties": False}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get",
            "parameters": {"type": "object", "required": ["q"], "properties": {"q": {"type": "string"}}},
        },
    }
]
MSG = [{"role": "user", "content": "go"}]


def tier(name, reply, calls=None):
    def call(messages, **kw):
        if calls is not None:
            calls.append((name, kw))
        return reply

    return Tier(name, call, 1.0, 2.0)


def test_first_tier_accepted_when_hard_gates_pass():
    c = Cascade([tier("s", {"text": '{"a": 1}'}), tier("b", {"text": '{"a": 2}'})], gates=[gates.json_schema(SCHEMA)])
    r = c.run(MSG)
    assert (r.tier, r.accepted, len(r.attempts)) == ("s", True, 1)


def test_invalid_schema_escalates_even_with_high_soft_score():
    c = Cascade(
        [tier("s", {"text": '{"a": "x" , "pad": "' + "x" * 500 + '"}'}), tier("b", {"text": '{"a": 2}'})],
        gates=[gates.json_schema(SCHEMA), gates.min_length(5)],
    )
    r = c.run(MSG)
    assert r.tier == "b" and r.attempts[0].gates["json_schema"] == "fail" and r.attempts[0].gates["min_length"] == 1.0


def test_nonexistent_tool_escalates_even_with_high_soft_score():
    bad = {"text": "x" * 100, "tool_calls": [{"name": "nope", "arguments": {}}]}
    good = {"text": "ok", "tool_calls": [{"name": "get", "arguments": {"q": "z"}}]}
    c = Cascade([tier("s", bad), tier("b", good)], gates=[gates.tool_exists(), gates.tool_args(), gates.min_length(5)])
    assert c.run(MSG, tools=TOOLS).tier == "b"


def test_bad_tool_args_escalate():
    bad = {"tool_calls": [{"name": "get", "arguments": {"q": 5}}]}
    good = {"tool_calls": [{"name": "get", "arguments": '{"q": "z"}'}]}
    assert Cascade([tier("s", bad), tier("b", good)], gates=[gates.tool_args()]).run(MSG, tools=TOOLS).tier == "b"


def test_last_tier_returned_with_failed_gates_marked_and_strict_raises():
    c = Cascade([tier("s", {"text": ""}), tier("b", {"text": ""})], gates=[gates.non_empty()])
    r = c.run(MSG)
    assert r.tier == "b" and not r.accepted and r.failed_gates
    with pytest.raises(CascadeRejected):
        Cascade([tier("s", {"text": ""})], gates=[gates.non_empty()], strict=True).run(MSG)


def test_caller_kwargs_forwarded_unchanged_and_nothing_added():
    calls = []
    Cascade([tier("s", {"text": ""}, calls), tier("b", {"text": "fine"}, calls)], gates=[gates.non_empty()]).run(
        MSG, max_tokens=7
    )
    assert all(kw == {"max_tokens": 7} for _, kw in calls) and len(calls) == 2


def test_package_contains_no_model_ids():
    src = "\n".join(p.read_text() for p in pathlib.Path(gates.__file__).parent.glob("*.py")).lower()
    for needle in (
        "gpt-4",
        "gpt-5",
        "claude-3",
        "claude-opus",
        "claude-sonnet",
        "gemini-",
        "llama-3",
        "o1-",
        "temperature",
    ):
        assert needle not in src, needle


def test_max_cost_stops_escalation():
    cheap = Tier("s", lambda m, **k: {"text": "", "usage": {"input": 1_000_000, "output": 0}}, 10.0, 10.0)
    c = Cascade([cheap, tier("b", {"text": "fine"})], gates=[gates.non_empty()], max_cost_usd=1.0)
    r = c.run(MSG)
    assert r.stopped == "max_cost" and r.tier == "s" and not r.accepted


def test_trace_lists_every_attempt_with_cost_and_no_text(tmp_path):
    c = Cascade(
        [
            Tier("s", lambda m, **k: {"text": "", "usage": {"input": 10, "output": 5}}, 1, 2),
            Tier("b", lambda m, **k: {"text": "SECRET-ANSWER", "usage": {"input": 10, "output": 5}}, 1, 2),
        ],
        gates=[gates.non_empty()],
        trace=Trace(tmp_path / "t.jsonl"),
    )
    c.run(MSG, run_id="r1")
    raw = (tmp_path / "t.jsonl").read_text()
    row = json.loads(raw)
    assert len(row["attempts"]) == 2 and row["attempts"][0]["cost_usd"] is not None and "SECRET-ANSWER" not in raw


def test_same_inputs_same_decision_and_arun_matches_run():
    def make():
        return Cascade(
            [tier("s", {"text": "not json"}), tier("b", {"text": '{"a": 1}'})], gates=[gates.json_schema(SCHEMA)]
        )

    a, b = make().run(MSG), make().run(MSG)
    assert (a.tier, a.accepted, a.failed_gates) == (b.tier, b.accepted, b.failed_gates)
    r = asyncio.run(make().arun(MSG))
    assert (r.tier, r.accepted) == (a.tier, a.accepted)


def test_tier_exception_escalates_and_start_at_skips_cheap():
    def boom(m, **k):
        raise RuntimeError("down")

    c = Cascade(
        [Tier("s", boom), tier("b", {"text": "ok"})],
        gates=[gates.non_empty()],
        start_at=[(lambda m: "hard" in m[-1]["content"], "b")],
    )
    assert c.run(MSG).tier == "b" and c.run(MSG).attempts[0].error
    assert len(c.run([{"role": "user", "content": "hard one"}]).attempts) == 1


def test_judge_cost_added_and_hard_failure_not_rescued_by_judge():
    j = gates.judge(lambda p: {"text": "10", "usage": {"input": 100, "output": 1}}, "be right", 1.0, 1.0)
    c = Cascade(
        [tier("s", {"text": "not json"}), tier("b", {"text": '{"a": 1}'})], gates=[gates.json_schema(SCHEMA), j]
    )
    r = c.run(MSG)
    assert r.tier == "b" and r.cost_usd is not None and r.cost_usd > 0


def test_unsupported_schema_keyword_raises_instead_of_passing():
    with pytest.raises(UnsupportedSchema):
        validate("x", {"type": "string", "pattern": "^a"})
    assert validate(True, {"type": "integer"}) and validate(3, {"type": "integer"}) == []


def test_custom_gate_shape():
    g = Gate("c", True, lambda r, c: Outcome(False, detail="no"))
    assert not Cascade([tier("s", {"text": "x"})], gates=[g]).run(MSG).accepted
