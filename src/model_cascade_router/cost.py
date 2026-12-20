"""Prices are yours: per million tokens, set on each tier. A tier without prices has no cost (None), never a guess."""

from __future__ import annotations


def cost(
    tokens_in: int | None, tokens_out: int | None, price_in_per_m: float | None, price_out_per_m: float | None
) -> float | None:
    if price_in_per_m is None or price_out_per_m is None or tokens_in is None or tokens_out is None:
        return None
    return (tokens_in * price_in_per_m + tokens_out * price_out_per_m) / 1e6


def total(costs: list[float | None]) -> float | None:
    known = [c for c in costs if c is not None]
    return sum(known) if known else None


def savings(cascade_cost: float | None, baseline_cost: float | None) -> float | None:
    """Fraction saved against the always-big baseline, or None when either side has no prices."""
    if cascade_cost is None or not baseline_cost:
        return None
    return 1 - cascade_cost / baseline_cost
