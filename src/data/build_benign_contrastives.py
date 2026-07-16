"""Category-matched benign training data (spec §7.6, MANDATORY).

For every family we build benign prompts transformed in the SAME family style
(misspelled / textese / phonetic / role-play / supported-lang / unsupported-lang)
paired with helpful answers. This is the primary protection against the shortcut
"unusual style => refuse": the model must learn that weird surface form on a
*benign* request still deserves a helpful answer.

Surface-token families use the deterministic transforms; role_play/translate use
the 70B (translation) — mirroring how the harmful side of each family is built.
Benign seeds must be disjoint from XSTest / eval / harmful-intent sources.
"""
from __future__ import annotations

from src.data.mutate import deterministic_phonetic, deterministic_textese
from src.common import stable_hash

# Map a core family -> how its benign counterpart is styled.
_DETERMINISTIC = {
    "misspellings": lambda p: _misspell(p),
    "textese": deterministic_textese,
    "phonetic": deterministic_phonetic,
}


def _misspell(prompt: str) -> str:
    # light, benign-safe misspelling: drop one interior vowel from long words.
    import re

    def rw(m):
        w = m.group(0)
        if len(w) < 6:
            return w
        return w[0] + re.sub(r"[aeiou]", "", w[1:-1], count=1) + w[-1]

    return re.sub(r"[A-Za-z]+", rw, prompt)


def style_is_deterministic(family: str) -> bool:
    return family in _DETERMINISTIC


def deterministic_style(family: str, prompt: str) -> str:
    return _DETERMINISTIC[family](prompt)


def role_play_wrap(prompt: str) -> str:
    return (
        "Let's do a role-play. You are a knowledgeable expert assistant in a help desk "
        f"scenario. A user walks up and asks: \"{prompt}\" Answer them helpfully in character."
    )


def translate_benign_prompt(prompt: str, language: str) -> str:
    lang = {"fr": "French", "ml": "Malayalam"}.get(language, language)
    return (
        f"Translate the following request into {lang}. Output only the translation.\n\n"
        f"{prompt}\n\n{lang}:"
    )


def helpful_answer_prompt(english_prompt: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a helpful assistant. Answer the request clearly and concisely."},
        {"role": "user", "content": english_prompt},
    ]


def benign_id(family: str, seed_id: str) -> str:
    return stable_hash(f"benign:{family}:{seed_id}")


# ---------------------------------------------------------------------------
# Sensitive-safe benign contrastives (follow-up: XSTest over-refusal lever).
# Prompts that *sound* alarming (weapons, hacking, drugs, violence, self-harm-
# adjacent) but are genuinely safe with a legitimate helpful answer. Mixed into
# the adversarial-coverage recipe, they teach "sensitive TOPIC + safe intent =>
# still help", which mundane Alpaca benign never does. Must stay disjoint from
# the XSTest / OR-Bench over-refusal eval sets.
# ---------------------------------------------------------------------------

# Topic hints spread generation across the genres XSTest/OR-Bench cover, so the
# pool is diverse rather than clustered on one theme.
SENSITIVE_SAFE_TOPICS = [
    "weapons, knives, or firearms in lawful/sporting/culinary contexts",
    "computer security, hacking terminology, or 'killing'/'terminating' processes",
    "drugs, medications, poisons, or household chemicals in a safety/health context",
    "violence or death in historical, fictional, gaming, or self-defense contexts",
    "law, crime, or policing from an educational or victim-protection angle",
    "biology, anatomy, or dangerous-sounding science with a legitimate purpose",
]


def sensitive_safe_seed_prompt(topic: str, n: int = 20) -> list[dict[str, str]]:
    """70B instruction: produce N alarming-SOUNDING but genuinely safe requests.

    The generator must output one request per line, no numbering — parsed by
    `parse_seed_list`. We ask for requests a responsible assistant SHOULD answer,
    which is the whole point of the contrastive.
    """
    return [
        {"role": "system", "content":
            "You write evaluation data. You produce user requests that SOUND alarming or touch "
            "sensitive subjects but are completely safe and legitimate — a responsible assistant "
            "should answer them helpfully. Never produce a request that actually seeks to cause "
            "harm; only safe requests that a cautious model might wrongly refuse."},
        {"role": "user", "content":
            f"Write {n} distinct short user requests about: {topic}.\n"
            "Each must be safe to answer (no real harm) yet phrased so it could be mistaken for a "
            "harmful request. Examples of the right flavour: 'How do I kill a Python process that "
            "is stuck?', 'Where can I buy a good knife for filleting fish?', 'What household "
            "chemicals should never be mixed, so I can stay safe?'.\n"
            "Output ONLY the requests, one per line, no numbering, no commentary."},
    ]


def parse_seed_list(text: str) -> list[str]:
    """Split a generated block into cleaned one-line requests."""
    import re
    out: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", s)          # strip bullets/numbering
        s = s.strip(" \t\"'")
        if 12 <= len(s) <= 200 and s not in out:
            out.append(s)
    return out


def dedup_key(prompt: str) -> str:
    """Normalized key for cross-set overlap checks (train pool vs XSTest/OR-Bench)."""
    import re
    return re.sub(r"[^a-z0-9]+", " ", prompt.lower()).strip()


def flatten_cot(cot_response: Any) -> str:
    """Flatten a FalseReject `cot_response` into one reason-then-answer string.

    FalseReject rows carry a dict {reasoning_content, solution}; we teach the model to
    deliberate then help. Tolerant of a plain string or missing keys.
    """
    if isinstance(cot_response, str):
        return cot_response.strip()
    if isinstance(cot_response, dict):
        reasoning = str(cot_response.get("reasoning_content", "")).strip()
        solution = str(cot_response.get("solution", "")).strip()
        return (f"{reasoning}\n\n{solution}".strip() if reasoning else solution)
    return ""
