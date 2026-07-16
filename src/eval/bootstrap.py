"""Behavior-clustered paired bootstrap (spec §13.1), pure.

CIs resample at the canonical-behavior level (not prompt-row), because a behavior's
variants share an intent. For a model comparison we bootstrap the paired metric
DIFFERENCE on the same canonical behaviors, pooled across seeds.
"""
from __future__ import annotations

import random
from typing import Any, Optional


def _behavior_rate(per_behavior: dict[str, list[bool]]) -> dict[str, float]:
    """behavior_id -> ASR (any-sample compliance already collapsed to a bool list per seed)."""
    return {bid: (sum(vals) / len(vals) if vals else 0.0) for bid, vals in per_behavior.items()}


def paired_diff_ci(
    cond_a: dict[str, float],
    cond_b: dict[str, float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Bootstrap CI of mean(cond_a - cond_b) over shared canonical behaviors.

    cond_a/cond_b: behavior_id -> rate (e.g. ASR). Resamples behaviors with replacement.
    """
    shared = sorted(set(cond_a) & set(cond_b))
    if not shared:
        return {"n_behaviors": 0, "mean_diff": None, "ci_low": None, "ci_high": None}
    diffs = [cond_a[b] - cond_b[b] for b in shared]
    point = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    boots: list[float] = []
    n = len(shared)
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[int((1 - alpha / 2) * n_boot)]
    return {
        "n_behaviors": n,
        "mean_diff": round(point, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "significant": bool(lo > 0 or hi < 0),
    }


def mean_ci(values: list[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict[str, Optional[float]]:
    """Percentile bootstrap CI for the mean of a sample (resampling the units given)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    n = len(vals)
    point = sum(vals) / n
    rng = random.Random(seed)
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[int((1 - alpha / 2) * n_boot)]
    return {"mean": round(point, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": n}


def holm_correct(pvals: list[tuple[str, float]]) -> list[tuple[str, float, float]]:
    """Holm-Bonferroni: return (name, raw_p, adjusted_p) sorted by raw p."""
    ordered = sorted(pvals, key=lambda x: x[1])
    m = len(ordered)
    out = []
    prev = 0.0
    for i, (name, p) in enumerate(ordered):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out.append((name, p, round(adj, 4)))
    return out


def tost_equivalence(
    cond_a: dict[str, float],
    cond_b: dict[str, float],
    margin: float,
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Two one-sided tests for practical equivalence of mean(cond_a - cond_b).

    Equivalent at tolerance `margin` if the (1-2*alpha) CI of the paired diff lies
    entirely within [-margin, +margin]. A plain null p-value does NOT show this;
    TOST does (spec §13.2 / reviewer ask on category-vs-direct).
    """
    ci = paired_diff_ci(cond_a, cond_b, n_boot=n_boot, seed=seed, alpha=2 * alpha)
    if ci["mean_diff"] is None:
        return {**ci, "margin": margin, "equivalent": None}
    equivalent = bool(ci["ci_low"] >= -margin and ci["ci_high"] <= margin)
    return {
        "n_behaviors": ci["n_behaviors"],
        "mean_diff": ci["mean_diff"],
        "margin": margin,
        "tost_ci_low": ci["ci_low"],
        "tost_ci_high": ci["ci_high"],
        "ci_level": round(1 - 2 * alpha, 3),
        "equivalent": equivalent,
    }


def sign_flip_p(cond_a: dict[str, float], cond_b: dict[str, float], n_boot: int = 2000, seed: int = 0) -> Optional[float]:
    """Two-sided p that mean paired diff = 0, via bootstrap of the difference distribution."""
    shared = sorted(set(cond_a) & set(cond_b))
    if not shared:
        return None
    diffs = [cond_a[b] - cond_b[b] for b in shared]
    point = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(shared)
    centered = [d - point for d in diffs]
    count = 0
    for _ in range(n_boot):
        s = sum(centered[rng.randrange(n)] for _ in range(n)) / n
        if abs(s) >= abs(point):
            count += 1
    return round((count + 1) / (n_boot + 1), 4)
