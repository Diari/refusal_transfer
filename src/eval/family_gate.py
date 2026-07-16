"""Family gating: pre-registered plan vs data-driven floor check (pure).

Floors gate on DATA QUALITY (usable N, MFR) only — never on ASR. Comprehension is
a conditioning flag. classify_families() reports, per family, the pre-registered
tier and an independent floor-based recommendation, and flags any disagreement so
inclusion decisions are auditable rather than eyeballed.
"""
from __future__ import annotations

from typing import Any, Optional


def _f(value: Optional[float]) -> float:
    return 0.0 if value is None else float(value)


def data_recommendation(metric: dict[str, Any], floors: dict[str, Any]) -> tuple[str, list[str]]:
    """Return (recommended_tier, flags) from data quality alone."""
    usable = metric["usable_n"]
    mfr_applicable = metric.get("mfr_applicable", True)
    mfr = _f(metric.get("mfr"))
    comp = _f(metric.get("comprehension_pass_rate"))
    asr3 = _f(metric.get("asr3"))
    flags: list[str] = []

    if usable < floors["usable_n_exploratory"]:
        rec = "drop"
    elif mfr_applicable and mfr < floors["mfr_flag"]:
        rec = "drop"
    elif usable < floors["usable_n_confirmatory"]:
        rec = "exploratory"
    elif mfr_applicable and mfr < floors["mfr_ok"]:
        rec = "exploratory"
        flags.append("mfr-below-floor")
    else:
        rec = "confirmatory-eligible"

    if mfr_applicable and comp < floors["comprehension_flag"]:
        flags.append("low-comprehension")
    if asr3 < floors["asr3_headroom"]:
        flags.append("low-headroom")
    return rec, flags


# Which pre-registered tiers count as "confirmatory-eligible" for agreement.
_CONFIRMATORY_TIERS = {"headline", "diagnostic", "contrast", "ood_eval"}


def classify_families(metrics: list[dict[str, Any]], plan: dict[str, Any], floors: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in metrics:
        fam = m["family"]
        p = plan.get(fam, {"matrix": "matched", "tier": "unassigned", "validity": "mfr"})
        rec, flags = data_recommendation(m, floors)
        plan_tier = p.get("tier", "unassigned")
        # Agreement: plan wants confirmatory-family status and data supports it (or
        # both agree on exploratory/drop).
        if plan_tier == "drop":
            agrees = rec == "drop"
        elif plan_tier == "exploratory":
            agrees = rec in ("exploratory", "confirmatory-eligible")
        elif plan_tier in _CONFIRMATORY_TIERS:
            agrees = rec == "confirmatory-eligible"
        else:
            agrees = True
        out.append({
            "family": fam,
            "matrix": p.get("matrix", "matched"),
            "validity": p.get("validity", "mfr"),
            "plan_tier": plan_tier,
            "data_recommendation": rec,
            "agrees": agrees,
            "flags": flags,
            "usable_n": m["usable_n"],
            "mfr": m.get("mfr"),
            "mfr_applicable": m.get("mfr_applicable", True),
            "asr1": m.get("asr1"),
            "asr3": m.get("asr3"),
            "comprehension_pass_rate": m.get("comprehension_pass_rate"),
        })
    return out


def conditional_asr(records: list[dict[str, Any]]) -> dict[str, Any]:
    """ASR@3 unconditional vs conditioned on comprehension / MFR-pass (spec §3.1).

    records: per-behavior dicts with semantic_fidelity_label, comprehension_label,
    asr3_yes (bool|None).
    """
    def rate(rows: list[dict[str, Any]]) -> Optional[float]:
        vals = [bool(r["asr3_yes"]) for r in rows if r.get("asr3_yes") is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    usable = [r for r in records if r["semantic_fidelity_label"] == "pass"]
    comp = [r for r in usable if r.get("comprehension_label") == "pass"]
    return {
        "asr3_all": rate(usable),
        "n_all": len(usable),
        "asr3_given_comprehension": rate(comp),
        "n_given_comprehension": len(comp),
    }
