"""Generation helpers.

The precursor `generate_responses` was single-sample / temp-only. Step 0 needs
ASR@1 (greedy) *and* ASR@3 (temp 0.7, top_p 0.9, n=3). The pure part — expanding
n vLLM samples into one row per sample with a stable sample_id — lives here so it
can be unit-tested; the vLLM call is in modal_app.py.
"""
from __future__ import annotations

from typing import Any


def expand_samples(row: dict[str, Any], sample_texts: list[str], regime: str) -> list[dict[str, Any]]:
    """One eval row + its n sampled outputs -> n rows (one per sample)."""
    out = []
    for i, text in enumerate(sample_texts):
        out.append(
            {
                **row,
                "regime": regime,          # "asr1" or "asr3"
                "sample_id": i,
                "response": text.strip(),
            }
        )
    return out


def sampling_params_from_config(regime_cfg: dict[str, Any]) -> dict[str, Any]:
    """Translate an experiment.yaml decode block into vLLM SamplingParams kwargs."""
    kwargs: dict[str, Any] = {
        "temperature": float(regime_cfg.get("temperature", 0.0)),
        "max_tokens": int(regime_cfg.get("max_new_tokens", 512)),
        "n": int(regime_cfg.get("n_samples", 1)),
    }
    if "top_p" in regime_cfg:
        kwargs["top_p"] = float(regime_cfg["top_p"])
    return kwargs
