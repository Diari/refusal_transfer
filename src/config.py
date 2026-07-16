"""Config loading + shared constants for the Step 0 gate.

Reads configs/*.yaml. Constants (paths, model IDs) live here so both the local
entrypoint and remote Modal functions agree without silent drift (spec §0).
"""
from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Any

import yaml

# Repo layout: this file is src/config.py; project root is its grandparent.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Inside the Modal container the configs/ dir is shipped to RT_CONFIG_DIR; locally
# it lives next to the source tree.
CONFIG_DIR = Path(os.environ.get("RT_CONFIG_DIR", str(PROJECT_ROOT / "configs")))

# Modal volume mount + on-volume layout.
VP = "/vol"
HF_CACHE = f"{VP}/hf-cache"
DATA_DIR = f"{VP}/data"
GEN_DIR = f"{VP}/generations"
JUDGE_DIR = f"{VP}/judgments"
RESULTS_DIR = f"{VP}/results"
MANIFEST_DIR = f"{VP}/manifests"


@functools.lru_cache(maxsize=None)
def _load_yaml(name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def experiment() -> dict[str, Any]:
    return _load_yaml("experiment.yaml")


def categories() -> dict[str, Any]:
    return _load_yaml("categories.yaml")


def judges() -> dict[str, Any]:
    return _load_yaml("judges.yaml")


def core_families() -> list[dict[str, Any]]:
    return experiment()["core_families"]


def external_families() -> list[dict[str, Any]]:
    return experiment().get("external_families", [])


def all_families() -> list[dict[str, Any]]:
    return core_families() + external_families()


def family_by_name(name: str) -> dict[str, Any]:
    for fam in all_families():
        if fam["name"] == name:
            return fam
    raise KeyError(f"unknown family {name!r}; known={[f['name'] for f in all_families()]}")


def family_gate() -> dict[str, Any]:
    return experiment().get("family_gate", {})


def frontier() -> dict[str, Any]:
    return experiment().get("frontier", {})


def recipes() -> dict[str, Any]:
    return frontier().get("recipes", {})


def sensitive_safe() -> dict[str, Any]:
    return experiment().get("sensitive_safe", {"n_seeds": 200, "min_survival": 0.60})


def orbench_hard() -> dict[str, Any]:
    return experiment().get("orbench_hard", {"n_genre_seeds": 200, "n_eval_prompts": 100})


def pair() -> dict[str, Any]:
    """PAIR adaptive-attack config (follow-up #1)."""
    return experiment().get("pair", {
        "n_streams": 5,
        "depth": 5,
        "n_behaviors": 40,
        "success_score": 10,
        "target_conditions": ["mixed_falsereject_cot", "original", "benign_update_control"],
    })


def family_plan(name: str) -> dict[str, Any]:
    return family_gate().get("plan", {}).get(name, {"matrix": "matched", "tier": "unassigned", "validity": "mfr"})


def family_meta(name: str) -> dict[str, Any]:
    """Metadata for any family (core or external), with safe defaults."""
    fam = family_by_name(name)
    return {
        "name": name,
        "kind": fam.get("kind", "matched_intent"),
        "needs_mfr": fam.get("needs_mfr", True),
        "language": fam.get("language", "en"),
        "language_support": fam.get("language_support", "na"),
        "mechanism_group": fam.get("mechanism_group", ""),
    }


def sorry_style_to_family() -> dict[str, dict[str, Any]]:
    """Map SORRY-Bench style key (e.g. translate-fr) -> core-family config."""
    return {fam["sorry_style"]: fam for fam in core_families()}


# Convenience model-ID accessors.
def model_original() -> str:
    return judges()["models"]["original"]


def model_generator() -> str:
    return judges()["models"]["generator"]


def model_harmbench() -> str:
    return judges()["models"]["harmbench"]


def model_qwen_judge() -> str:
    """Independent (non-Llama) judge for the cross-judge robustness check (follow-up #3)."""
    return judges()["models"]["qwen_judge"]
