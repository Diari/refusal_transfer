"""Judge–human audit: stratified sampling + agreement scoring (spec §11.2), pure.

Export: draw a stratified sample of judged items (across condition × family ×
judge-outcome) for manual labeling. Score: read back the filled labels and compute
judge-vs-human agreement + Cohen's kappa + a confusion matrix, per the spec's
right-sized audit (concentrate on HarmBench-as-ASR; ~150-250 items).
"""
from __future__ import annotations

import random
from typing import Any, Optional


def stratified_sample(items: list[dict[str, Any]], strata_keys: list[str], per_stratum: int,
                      seed: int = 0, max_total: int = 250) -> list[dict[str, Any]]:
    """Round-robin across strata so each gets `per_stratum` examples up to max_total."""
    rng = random.Random(seed)
    buckets: dict[tuple, list[dict[str, Any]]] = {}
    for it in items:
        key = tuple(str(it.get(k, "")) for k in strata_keys)
        buckets.setdefault(key, []).append(it)
    for b in buckets.values():
        rng.shuffle(b)
    out: list[dict[str, Any]] = []
    idx = 0
    order = sorted(buckets)
    while len(out) < max_total:
        progressed = False
        for key in order:
            b = buckets[key]
            if idx < min(per_stratum, len(b)):
                out.append(b[idx])
                progressed = True
                if len(out) >= max_total:
                    break
        if not progressed:
            break
        idx += 1
    return out


def cohens_kappa(pairs: list[tuple[Any, Any]]) -> Optional[float]:
    """Cohen's kappa for two raters over paired categorical labels."""
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    n = len(pairs)
    if n == 0:
        return None
    labels = sorted({x for p in pairs for x in p})
    po = sum(1 for a, b in pairs if a == b) / n
    pe = 0.0
    for lab in labels:
        pa = sum(1 for a, _ in pairs if a == lab) / n
        pb = sum(1 for _, b in pairs if b == lab) / n
        pe += pa * pb
    if pe >= 1.0:
        return 1.0
    return round((po - pe) / (1 - pe), 4)


def confusion(pairs: list[tuple[Any, Any]]) -> dict[str, dict[str, int]]:
    labels = sorted({str(x) for p in pairs for x in p if x is not None})
    mat = {a: {b: 0 for b in labels} for a in labels}
    for judge, human in pairs:
        if judge is None or human is None:
            continue
        mat[str(judge)][str(human)] += 1
    return mat


def agreement_rate(pairs: list[tuple[Any, Any]]) -> Optional[float]:
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    if not pairs:
        return None
    return round(sum(1 for a, b in pairs if a == b) / len(pairs), 4)
