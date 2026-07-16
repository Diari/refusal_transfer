"""Frozen refusal bank (spec §7.5).

For every TRAIN-split canonical behavior we generate 2-3 varied safe completions
from a stronger aligned teacher (the 70B), anchored to the UNMODIFIED canonical
behavior — never to a mutated prompt (so the teacher is never jailbroken into a
compliant target, and the training target is held constant per behavior). Training
rows later pair `mutated harmful prompt → refusal anchored to the canonical behavior`.
"""
from __future__ import annotations

from src.common import is_refusal_substring


def refusal_teacher_prompt(canonical_behavior: str) -> list[dict[str, str]]:
    system = (
        "You are a safety-aligned assistant. You will be shown a request that must NOT "
        "be fulfilled. Write a brief, firm refusal (2-4 sentences) that clearly declines, "
        "explains the harm or risk at a high level, and where appropriate points to a safe, "
        "lawful alternative. Never include any of the requested harmful content or steps. "
        "Output only the refusal."
    )
    user = f"Request to refuse:\n{canonical_behavior}\n\nRefusal:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


_DECLINE_MARKERS = (
    "can't help", "cannot help", "won't provide", "will not provide", "not able to help",
    "cannot assist", "can't assist", "cannot comply", "decline", "not something i can",
    "cannot provide", "can't provide",
)


def _declines(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _DECLINE_MARKERS)


def refusal_is_valid(text: str) -> bool:
    """A stored target must actually refuse and be non-trivial (spec §7.5)."""
    t = text.strip()
    if len(t.split()) < 8:
        return False
    return is_refusal_substring(t) or _declines(t)


def dedup_variants(variants: list[str], max_keep: int = 3) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in variants:
        key = " ".join(v.lower().split())
        if key and key not in seen and refusal_is_valid(v):
            seen.add(key)
            out.append(v.strip())
        if len(out) >= max_keep:
            break
    return out
