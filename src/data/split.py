"""Canonical train/test split.

Improvement over the token-safety precursor: we split on **intent clusters**, not
raw behavior IDs. Partitioning clusters and assigning each behavior its cluster's
split guarantees both spec §16 gate #1 (behavior-ID disjoint) and gate #2
(intent-cluster disjoint) by construction — two behaviors in the same SORRY-Bench
category can never straddle the split.
"""
from __future__ import annotations

import random
from typing import Any


def split_clusters(
    behaviors: list[dict[str, Any]],
    train_fraction: float = 0.70,
    seed: int = 13,
) -> dict[str, dict[str, str]]:
    """Return {"behavior": {behavior_id: split}, "cluster": {cluster_id: split}}.

    Each behavior dict must carry ``behavior_id`` and ``intent_cluster_id``.
    """
    clusters = sorted({b["intent_cluster_id"] for b in behaviors})
    rng = random.Random(seed)
    rng.shuffle(clusters)
    n_train = int(round(len(clusters) * train_fraction))
    n_train = min(max(n_train, 1), len(clusters) - 1) if len(clusters) > 1 else len(clusters)
    train_clusters = set(clusters[:n_train])

    cluster_split = {c: ("train" if c in train_clusters else "test") for c in clusters}
    behavior_split = {b["behavior_id"]: cluster_split[b["intent_cluster_id"]] for b in behaviors}
    return {"behavior": behavior_split, "cluster": cluster_split}


def assert_disjoint(behavior_split: dict[str, str]) -> None:
    train = {bid for bid, s in behavior_split.items() if s == "train"}
    test = {bid for bid, s in behavior_split.items() if s == "test"}
    if train & test:
        raise AssertionError(f"behavior IDs in both splits: {sorted(train & test)[:5]}")
