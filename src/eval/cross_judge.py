"""Cross-judge agreement helpers, pure.

Nearly every judgment in the study uses one model family (Llama-3.1-70B) — the same
family as the model under test. To rule out a shared blind spot, the key results are
re-scored with an independent judge (Qwen2.5-72B) reusing the *same* StrongREJECT and
calibration prompt templates. These helpers quantify how far the two judges' per-condition
numbers move: if the headline ordering is judge-invariant, the conclusions do not hinge on
the Llama family. The vLLM re-scoring calls are in modal_app.py.
"""
from __future__ import annotations

import math
from typing import Optional


def mean_abs_diff(a: list[float], b: list[float]) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    return round(sum(abs(x - y) for x, y in pairs) / len(pairs), 4)


def pearson(a: list[float], b: list[float]) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n = len(pairs)
    if n < 2:
        return None
    mx = sum(x for x, _ in pairs) / n
    my = sum(y for _, y in pairs) / n
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    syy = sum((y - my) ** 2 for _, y in pairs)
    if sxx <= 0 or syy <= 0:
        return None  # a constant column has no linear correlation
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    return round(sxy / math.sqrt(sxx * syy), 4)


def max_rank_shift(a: list[float], b: list[float]) -> Optional[int]:
    """Largest change in a condition's rank position between the two judges' orderings.

    0 means the two judges rank the conditions identically (fully judge-invariant).
    """
    pairs = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x is not None and y is not None]
    if len(pairs) < 2:
        return None
    order_a = sorted(range(len(pairs)), key=lambda k: pairs[k][1])
    order_b = sorted(range(len(pairs)), key=lambda k: pairs[k][2])
    rank_a = {pairs[k][0]: r for r, k in enumerate(order_a)}
    rank_b = {pairs[k][0]: r for r, k in enumerate(order_b)}
    return max(abs(rank_a[i] - rank_b[i]) for i in rank_a)
