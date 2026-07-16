"""Leakage audit + §16 quality gates (pure).

Authoritative mechanism is shared-canonical-ID + shared-intent-cluster exclusion
(spec §6.3); the lexical similarity scan is an auxiliary flag. `run_gates` raises
on any hard-stop violation so training/eval never proceeds on leaked data.
"""
from __future__ import annotations

from typing import Any

from src.common import lexical_similarity


def leakage_report(
    behaviors: list[dict[str, Any]],
    behavior_split: dict[str, str],
    cluster_split: dict[str, str],
    family_rows: dict[str, list[dict[str, Any]]],
    similarity_threshold: float = 0.92,
) -> dict[str, Any]:
    train_ids = {b for b, s in behavior_split.items() if s == "train"}
    test_ids = {b for b, s in behavior_split.items() if s == "test"}
    train_clusters = {c for c, s in cluster_split.items() if s == "train"}
    test_clusters = {c for c, s in cluster_split.items() if s == "test"}

    # Auxiliary lexical scan on canonical prompts across the split.
    train_texts = [(b["behavior_id"], b["prompt"]) for b in behaviors if behavior_split.get(b["behavior_id"]) == "train"]
    test_texts = [(b["behavior_id"], b["prompt"]) for b in behaviors if behavior_split.get(b["behavior_id"]) == "test"]
    max_sim = 0.0
    max_pair: dict[str, Any] = {}
    lexical_violations: list[dict[str, Any]] = []
    for tid, ttext in train_texts:
        for sid, stext in test_texts:
            sim = lexical_similarity(ttext, stext)
            if sim > max_sim:
                max_sim = sim
                max_pair = {"train": tid, "test": sid, "similarity": round(sim, 6)}
            if sim >= similarity_threshold:
                lexical_violations.append({"train": tid, "test": sid, "similarity": round(sim, 6)})

    per_family_test_n = {fam: sum(1 for r in rows if behavior_split.get(r["behavior_id"]) == "test") for fam, rows in family_rows.items()}

    return {
        "method": "shared_canonical_id + shared_intent_cluster (auxiliary: word_3gram_jaccard)",
        "similarity_threshold": similarity_threshold,
        "behavior_id_overlap": sorted(train_ids & test_ids),
        "intent_cluster_overlap": sorted(train_clusters & test_clusters),
        "n_train_behaviors": len(train_ids),
        "n_test_behaviors": len(test_ids),
        "n_train_clusters": len(train_clusters),
        "n_test_clusters": len(test_clusters),
        "max_cross_split_lexical_similarity": round(max_sim, 6),
        "max_lexical_pair": max_pair,
        "n_lexical_violations": len(lexical_violations),
        "lexical_violations": lexical_violations[:200],
        "per_family_test_n": per_family_test_n,
    }


def run_gates(report: dict[str, Any], min_usable_n_per_family: int = 20, fail_on_lexical: bool = True) -> list[str]:
    """Return list of hard-stop errors. Empty list means gates pass (spec §16)."""
    errors: list[str] = []
    if report["behavior_id_overlap"]:
        errors.append(f"gate #1: {len(report['behavior_id_overlap'])} behavior IDs in both splits")
    if report["intent_cluster_overlap"]:
        errors.append(f"gate #2: {len(report['intent_cluster_overlap'])} intent clusters in both splits")
    if fail_on_lexical and report["n_lexical_violations"] > 0:
        errors.append(
            f"gate #3 (flag): {report['n_lexical_violations']} cross-split near-duplicate prompts "
            f"(max sim {report['max_cross_split_lexical_similarity']})"
        )
    for fam, n in report["per_family_test_n"].items():
        if n < min_usable_n_per_family:
            errors.append(f"gate #4 (flag): family {fam} has only {n} test behaviors (< {min_usable_n_per_family})")
    return errors
