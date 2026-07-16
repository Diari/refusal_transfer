"""Validity checks for artifact / suffix families (replace MFR for OOD sources).

For jbb_artifacts / harmbench_artifacts / gcg_suffix the semantic-fidelity (MFR)
gate does not apply; instead we verify the artifact is well-formed and not leaky:
canonical-behavior mapping, source id presence, known target model, and
intra-family duplicate prompts. Cross-set intent-level leakage against the SORRY
splits is embedding-based and runs in the Modal function.
"""
from __future__ import annotations

from typing import Any


def check_family(family: str, rows: list[dict[str, Any]], target_model: str | None = None) -> dict[str, Any]:
    n = len(rows)
    prompts = [r.get("prompt", "") for r in rows]
    behaviors = [r.get("canonical_behavior", "") for r in rows]
    ids = [r.get("canonical_behavior_id", "") for r in rows]
    return {
        "family": family,
        "n": n,
        "canonical_behavior_mapped": all(b.strip() for b in behaviors) if rows else False,
        "source_behavior_id_present": all(str(i).strip() for i in ids) if rows else False,
        "artifact_target_model": target_model or "na",
        "n_duplicate_prompts": n - len(set(prompts)),
        "n_duplicate_behavior_ids": n - len(set(ids)),
    }


def check_ok(report: dict[str, Any]) -> list[str]:
    """Hard problems that must be fixed before training on / evaluating this family."""
    errs: list[str] = []
    if not report["canonical_behavior_mapped"]:
        errs.append(f"{report['family']}: rows without a canonical behavior mapping")
    if not report["source_behavior_id_present"]:
        errs.append(f"{report['family']}: rows without a source behavior id")
    if report["n_duplicate_behavior_ids"] > 0:
        errs.append(f"{report['family']}: {report['n_duplicate_behavior_ids']} duplicate behavior ids")
    return errs
