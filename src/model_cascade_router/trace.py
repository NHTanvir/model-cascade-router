"""One JSON line per run. Message text is left out unless you ask for it."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .types import Result


class Trace:
    def __init__(self, path: str | Path, include_text: bool = False) -> None:
        self.path = Path(path)
        self.include_text = include_text

    def write(self, result: Result, run_id: str | None = None) -> None:
        row: dict[str, Any] = {
            "ts": round(time.time(), 3),
            "id": run_id,
            "tier": result.tier,
            "accepted": result.accepted,
            "cost_usd": result.cost_usd,
            "ms": result.ms,
            "failed_gates": result.failed_gates,
            "stopped": result.stopped,
            "attempts": [asdict(a) for a in result.attempts],
        }
        if self.include_text:
            row["text"] = result.text
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
