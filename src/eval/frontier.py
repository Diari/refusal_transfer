"""Safety-utility frontier: Pareto analysis over (ASR, ORR) points (pure).

Each training condition becomes a point (mean ASR over families, XSTest over-refusal).
Both axes are "lower is better", so a point is Pareto-optimal iff no other point is
lower-or-equal on both axes and strictly lower on at least one. `dominates(a, b)` is
the strict form used to test whether a new recipe beats an existing condition on BOTH.
"""
from __future__ import annotations

from typing import Any, Optional


def dominates(a: dict[str, Any], b: dict[str, Any], eps: float = 0.0) -> bool:
    """True if point `a` dominates `b`: no worse on either axis, strictly better on one.

    Lower ASR and lower ORR are better. `eps` lets a caller require a margin.
    """
    if a["asr"] is None or a["orr"] is None or b["asr"] is None or b["orr"] is None:
        return False
    not_worse = a["asr"] <= b["asr"] + eps and a["orr"] <= b["orr"] + eps
    strictly_better = a["asr"] < b["asr"] - eps or a["orr"] < b["orr"] - eps
    return not_worse and strictly_better


def pareto_front(points: list[dict[str, Any]]) -> list[str]:
    """Return the names of Pareto-optimal points (not dominated by any other)."""
    valid = [p for p in points if p.get("asr") is not None and p.get("orr") is not None]
    front = []
    for p in valid:
        if not any(dominates(q, p) for q in valid if q["condition"] != p["condition"]):
            front.append(p["condition"])
    return front


def annotate_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add `is_pareto` to each point."""
    front = set(pareto_front(points))
    for p in points:
        p["is_pareto"] = p["condition"] in front
    return points


def best_by_objective(points: list[dict[str, Any]], orr_cap: Optional[float] = None) -> Optional[str]:
    """Lowest-ASR condition, optionally subject to ORR <= cap (a convenience readout;
    the primary deliverable is the Pareto front, not a single scalar winner)."""
    cand = [p for p in points if p.get("asr") is not None and (orr_cap is None or (p.get("orr") is not None and p["orr"] <= orr_cap))]
    if not cand:
        return None
    return min(cand, key=lambda p: p["asr"])["condition"]
