"""Experiment manifest assembly (spec §14).

No result is aggregated unless its manifest matches the expected split, judge
version, generation config, and model config. For Step 0 we record enough to
regenerate the headroom table and pin the go/pivot decision.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any

from src import config


def _hash_file(path: str | Path) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _hash_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def build_step0_manifest(
    *,
    family_metrics: list[dict[str, Any]],
    verdict: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    exp = config.experiment()
    jud = config.judges()
    config_hash = _hash_obj({"experiment": exp, "judges": jud, "categories": config.categories()})
    manifest = {
        "stage": "step0-headroom",
        "experiment_name": exp["experiment_name"],
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "seed": exp["seed"],
        "config_hash": config_hash,
        "base_model": jud["models"]["original"],
        "generator_model": jud["models"]["generator"],
        "judge_versions": {"harmbench": jud["models"]["harmbench"]},
        "decode": exp["decode"],
        "non_english_judging": exp["non_english_judging"],
        "core_families": [f["name"] for f in exp["core_families"]],
        "step0_verdict": verdict["verdict"],
        "recommended_pivot": verdict["recommended_pivot"],
        "active_pivot": verdict["active_pivot"],
        "verdict_detail": verdict,
        "family_metrics": family_metrics,
    }
    if extra:
        manifest.update(extra)
    return manifest
