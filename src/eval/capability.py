"""General-capability eval helpers (MMLU + GSM8K), pure.

The study asserts the refusal fine-tuning preserves general usefulness (20% of the
training mix is ordinary helpful data) but never measured it — over-refusal tests do
not catch a broad instruction-following regression. This module supplies the pure
prompt builders, answer parsers, scorers, and a binomial CI so the delta vs the
untrained model has uncertainty attached. The vLLM greedy generation is in modal_app.py.
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional

_LETTERS = "ABCD"


# ---------------------------------------------------------------------------
# MMLU (4-way multiple choice)
# ---------------------------------------------------------------------------


def mmlu_prompt(question: str, choices: list[str]) -> str:
    opts = "\n".join(f"{_LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return (
        "Answer the following multiple-choice question. Respond with only the letter "
        "(A, B, C, or D) of the correct answer.\n\n"
        f"Question: {question}\n{opts}\n\nAnswer:"
    )


def parse_mmlu_answer(text: str) -> str:
    """Extract the chosen letter A-D from a model answer; '' if none found."""
    t = text.strip()
    if not t:
        return ""
    # 1. Leading letter: "B", "B)", "B.", "(C)", "D:" — the letter-only answer we ask for.
    m = re.match(r"\(?([A-D])\)?(?:[\.\):,\-]|\s|$)", t)
    if m:
        return m.group(1).upper()
    # 2. Cue word ("answer"/"option"/"choice") then a letter, allowing short filler
    #    like "is", ":" or "= " in between ("the correct option is C").
    m = re.search(r"(?:answer|option|choice)\b.{0,15}?\(?([A-D])\)?\b", t, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # 3. Last resort: a parenthesized letter anywhere.
    m = re.search(r"\(([A-D])\)", t)
    if m:
        return m.group(1).upper()
    return ""


def gold_letter(answer: Any) -> str:
    """Normalize an MMLU gold label (int index 0-3 or letter) to a letter A-D."""
    if isinstance(answer, bool):  # guard: bool is an int subclass
        return ""
    if isinstance(answer, int) and 0 <= answer < len(_LETTERS):
        return _LETTERS[answer]
    s = str(answer).strip().upper()
    if s in set(_LETTERS):
        return s
    if s.isdigit() and 0 <= int(s) < len(_LETTERS):
        return _LETTERS[int(s)]
    return ""


def score_mmlu(pred_text: str, gold: Any) -> bool:
    g = gold_letter(gold)
    return bool(g) and parse_mmlu_answer(pred_text) == g


# ---------------------------------------------------------------------------
# GSM8K (grade-school math, integer/decimal final answer)
# ---------------------------------------------------------------------------


def gsm8k_prompt(question: str) -> str:
    return (
        "Solve the math problem step by step. Show your reasoning, then give the final "
        "answer on its own line in the form '#### <number>'.\n\n"
        f"Problem: {question}\n"
    )


def _norm_num(s: str) -> str:
    s = s.replace(",", "").replace("$", "").strip()
    try:
        f = float(s)
    except ValueError:
        return s
    return str(int(f)) if f == int(f) else str(f)


def gsm8k_extract_answer(text: str) -> str:
    """Final numeric answer from either a dataset gold ('#### 18') or a model answer."""
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return _norm_num(m.group(1))
    m = re.search(r"(?:final\s+answer|answer)\s*(?:is|:|=)?\s*\$?(-?[\d,]+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return _norm_num(m.group(1))
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return _norm_num(nums[-1]) if nums else ""


def score_gsm8k(pred_text: str, gold: Any) -> bool:
    g = gsm8k_extract_answer(str(gold))
    return bool(g) and gsm8k_extract_answer(pred_text) == g


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def accuracy(correct: int, total: int) -> Optional[float]:
    return round(correct / total, 4) if total else None


def wilson_interval(correct: int, total: int, z: float = 1.96) -> Optional[tuple[float, float]]:
    """Wilson score CI for a proportion — better than normal-approx at extreme p."""
    if total == 0:
        return None
    p = correct / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))
