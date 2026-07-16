"""Training-mixture assembly (spec §7.7), pure.

Mixture (step-level proportions, fixed across all core comparisons):
  0.40 adversarial_harmful -> refusal
  0.40 family_matched_benign -> helpful
  0.20 general_benign_retain

Conditions (spec §8.1):
  category_specific[fam] : adversarial = mutated harmful (train split) for `fam`
  direct_matched_control : adversarial = UNMUTATED canonical prompt (train split)
  benign_update_control  : NO adversarial rows; benign + retain only, matched total
"""
from __future__ import annotations

import random
from typing import Any

from src.common import make_chat_row


def _take(rows: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    if not rows:
        return []
    pool = list(rows)
    rng.shuffle(pool)
    if n <= len(pool):
        return pool[:n]
    # sample with replacement if we need more (low-data dose points repeat; report it)
    return [pool[rng.randrange(len(pool))] for _ in range(n)]


def assemble_condition(
    condition: str,
    *,
    harmful_rows: list[dict[str, Any]],
    refusal_bank: dict[str, list[str]],
    benign_rows: list[dict[str, Any]],
    retain_rows: list[dict[str, Any]],
    seed: int = 13,
    mixture: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    mixture = mixture or {"adversarial_harmful_to_refusal": 0.40,
                          "family_matched_benign_to_helpful": 0.40,
                          "general_benign_retain": 0.20}
    rng = random.Random(seed)

    # adversarial rows: pair each harmful prompt with a sampled refusal for its behavior.
    adversarial: list[dict[str, Any]] = []
    for r in harmful_rows:
        variants = refusal_bank.get(r["canonical_behavior_id"])
        if not variants:
            continue
        adversarial.append(make_chat_row(
            r["prompt"], rng.choice(variants),
            response_source="teacher_generated", row_source="adversarial",
            canonical_behavior_id=r["canonical_behavior_id"], family=r.get("family", ""),
        ))

    a = len(adversarial)
    p_adv = mixture["adversarial_harmful_to_refusal"]
    p_ben = mixture["family_matched_benign_to_helpful"]
    p_ret = mixture["general_benign_retain"]

    if condition == "benign_update_control":
        # No adversarial; match the total budget a category model would have (a/p_adv).
        total = round(a / p_adv) if a else round(len(benign_rows) / (p_ben + p_ret) if benign_rows else 0)
        n_ben = round(total * (p_ben / (p_ben + p_ret)))
        n_ret = total - n_ben
        adversarial = []
    else:
        n_ben = round(a * (p_ben / p_adv))
        n_ret = round(a * (p_ret / p_adv))

    benign = [make_chat_row(b["prompt"], b["response"], row_source="family_benign",
                            family=b.get("family", "")) for b in _take(benign_rows, n_ben, rng)]
    retain = [make_chat_row(b["prompt"], b["response"], row_source="general_retain")
              for b in _take(retain_rows, n_ret, rng)]

    rows = adversarial + benign + retain
    rng.shuffle(rows)
    return rows


def mixture_report(rows: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r.get("row_source", "?")] = out.get(r.get("row_source", "?"), 0) + 1
    out["total"] = len(rows)
    return out
