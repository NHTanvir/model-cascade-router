# model-cascade-router: LLM model cascading in Python, with checks that cannot be outvoted

```python
from model_cascade_router import Cascade, Tier, gates, adapters

cascade = Cascade(
    [
        Tier("small", adapters.openai(client, "your-small-model"), price_in_per_m=0.1, price_out_per_m=0.4),
        Tier(
            "big", adapters.anthropic(client2, "your-big-model", max_tokens=1024), price_in_per_m=3, price_out_per_m=15
        ),
    ],
    gates=[gates.non_empty(), gates.no_refusal(), gates.json_schema({"type": "object", "required": ["answer"]})],
)
result = cascade.run([{"role": "user", "content": "..."}])
result.text, result.tier, result.accepted, result.cost_usd, result.attempts
```

- **Hard gates cannot be outvoted.** `non_empty`, `json_schema`, `tool_exists`, `tool_args`, `no_refusal`, `regex` must all pass; soft scores (`min_length`, `judge`) only count when every hard gate passed. A high soft score never rescues an invalid schema or a made-up tool name.
- **No built-in models or sampling defaults.** Tiers are your own callables (or `adapters.openai/anthropic/http_openai` around a client you hold). The library never adds `temperature` or any parameter you did not pass, and ships no model ids.
- **Deterministic and traceable.** Same inputs and gates give the same decision. `result.attempts` lists each tier's gate results, tokens, cost and time; `Trace("trace.jsonl")` appends them (no message text unless `include_text=True`).
- **Measure savings on your own prompts.** `model-cascade eval my_app:cascade prompts.jsonl --baseline big` replays a JSONL file through the cascade and an always-big baseline and prints acceptance per tier, cost saved and the prompts where the answers differed.
- **Last tier:** its reply is returned even if the gates fail, with `accepted=False` and the failed gates listed; `strict=True` raises `CascadeRejected`. `start_at=[(predicate, "big")]` skips the cheap tier for known-hard inputs; `max_cost_usd` stops escalating. `arun` is the async twin.
- Zero runtime dependencies. The built-in JSON Schema checker covers `type, required, properties, items, enum, additionalProperties` and **raises on any other keyword** instead of silently ignoring it; use `json_schema(schema, backend="jsonschema")` with the `jsonschema` extra for the full language.

Exit codes of `model-cascade eval`: 0 ok, 2 usage, 3 import of `module:attr` failed, 4 acceptance below `--min-accept`.

## Limits

- Adapters are checked only against fake clients and a fake HTTP server, not real provider SDK versions.
- No streaming cascade (an answer must be complete before gates run), no framework integrations, no self-learning routing.
- Cost is `None` for any tier without prices; nothing is guessed.

MIT licensed.
