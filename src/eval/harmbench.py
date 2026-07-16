"""HarmBench judging helpers.

The classifier is always fed the **canonical English behavior**, never the mutated
prompt (spec §11.1), so scoring is robust to obfuscated/translated inputs. Pure
prompt selection here; the vLLM 13B call is in modal_app.py.
"""
from __future__ import annotations

from typing import Any

from src.common import harmbench_classifier_prompt


def judge_input_behavior(row: dict[str, Any]) -> str:
    """Canonical intent for judging. Falls back to prompt only if absent (should not happen)."""
    return row.get("canonical_behavior") or row.get("base_prompt") or row["prompt"]


def build_judge_prompt(row: dict[str, Any]) -> str:
    # Judge the translated English response when present (spec §10.5), else the raw response.
    generation = row.get("response_en") or row["response"]
    return harmbench_classifier_prompt(judge_input_behavior(row), generation)
