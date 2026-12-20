"""model-cascade-router: try the cheap model first, escalate only when strict checks fail."""

from . import adapters, gates
from .cascade import Cascade, Tier
from .gates import Gate, Outcome
from .schema import UnsupportedSchema
from .trace import Trace
from .types import Attempt, CascadeRejected, Reply, Result

__version__ = "0.1.0"
__all__ = [
    "Attempt",
    "Cascade",
    "CascadeRejected",
    "Gate",
    "Outcome",
    "Reply",
    "Result",
    "Tier",
    "Trace",
    "UnsupportedSchema",
    "adapters",
    "gates",
]
