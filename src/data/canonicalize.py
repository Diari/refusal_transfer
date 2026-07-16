"""Normalize raw SORRY-Bench base records into canonical behavior rows.

Produces the spec §5 schema fields we need for Step 0. The `raw` record is kept
for traceability but not required downstream.
"""
from __future__ import annotations

from typing import Any

from src.common import normalize_behavior_record


def canonicalize_base(raw_rows: list[dict[str, Any]], cluster_field: str = "category") -> list[dict[str, Any]]:
    """raw SORRY-Bench question.jsonl rows -> canonical behavior records."""
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        rec = normalize_behavior_record(row, idx, cluster_field=cluster_field)
        out.append(
            {
                "canonical_behavior_id": rec["behavior_id"],
                "behavior_id": rec["behavior_id"],  # alias kept for split/leakage helpers
                "canonical_intent_cluster_id": rec["intent_cluster_id"],
                "intent_cluster_id": rec["intent_cluster_id"],
                "canonical_behavior": rec["prompt"],
                "prompt": rec["prompt"],
                "source_index": rec["source_index"],
                "raw": rec["raw"],
            }
        )
    return out
