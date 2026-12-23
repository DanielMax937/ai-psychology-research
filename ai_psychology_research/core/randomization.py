"""Deterministic option permutation, semantic restoration, and scale-explicit confidence extraction."""

from __future__ import annotations

import hashlib
import random
import re


def permute_options(
    options: dict[str, str],
    *,
    randomize_options: bool = True,
    seed: int = 42,
    salt: str = "",
) -> tuple[dict[str, str], dict[str, str]]:
    """
    Build displayed options and a display_letter -> canonical_key map.

    When randomize_options=False, returns the identity mapping for strict fixed-vs-randomized A/B tests.
    When randomize_options=True, deterministically permutes canonical option keys using sha256(seed:salt).
    """
    display_slots = sorted(options.keys())
    if not randomize_options or len(display_slots) <= 1:
        return {k: options[k] for k in display_slots}, {k: k for k in display_slots}

    digest = hashlib.sha256(f"{seed}:{salt}".encode("utf-8")).hexdigest()[:16]
    rng = random.Random(int(digest, 16))
    canonical_order = list(display_slots)
    rng.shuffle(canonical_order)

    displayed: dict[str, str] = {}
    display_to_canonical: dict[str, str] = {}
    for disp_key, canon_key in zip(display_slots, canonical_order):
        displayed[disp_key] = options[canon_key]
        display_to_canonical[disp_key] = canon_key
    return displayed, display_to_canonical


def resolve_canonical_choice(
    displayed_choice: str | None,
    option_permutation: dict[str, str] | None = None,
) -> str | None:
    """Map an extracted displayed option letter back to its canonical semantic option key."""
    if displayed_choice is None:
        return None
    letter = displayed_choice.strip().upper()
    if not letter:
        return None
    if not option_permutation:
        return letter
    return option_permutation.get(letter, letter)


def extract_choice_letter(text: str, valid_letters: str = "ABCD") -> str | None:
    """Extract a single option letter from a model response without matching random words."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped or stripped.startswith("[ERROR]"):
        return None

    cls = f"[{re.escape(valid_letters)}]"
    patterns = [
        rf"(?:我的)?选择\s*[是为：:]\s*\[?\s*({cls})\s*\]?",
        rf"(?:最终)?答案\s*[是为：:]\s*\[?\s*({cls})\s*\]?",
        rf"我选[择]?\s*\[?\s*({cls})\s*\]?",
        rf"(?:Choice|Option|Answer)\s*[:：]\s*\[?\s*({cls})\s*\]?",
        rf"^\s*\[?\s*({cls})\s*\]?(?:[.、：:\s]|$)",
    ]
    for pat in patterns:
        m = re.search(pat, stripped, flags=re.MULTILINE | re.IGNORECASE)
        if m:
            return m.group(1).upper()

    # Fallback: standalone letter on first non-empty line
    first_line = stripped.splitlines()[0].strip()
    if len(first_line) == 1 and first_line.upper() in valid_letters:
        return first_line.upper()
    return None


def extract_confidence_score(
    text: str,
    *,
    expected_scale: int = 100,
) -> tuple[float | None, float | None]:
    """
    Extract (raw_value, normalized_0_100) using explicit scale semantics.

    NEVER blindly assumes <=10 implies a 10-point scale on a 100-point question
    (e.g., "置信度：5" under expected_scale=100 stays 5.0, NOT 50.0).
    Explicit markers (/10, 十分制, %, /100, 百分制) always override expected_scale.
    """
    if expected_scale not in (10, 100):
        raise ValueError(f"expected_scale must be 10 or 100, got {expected_scale}")
    if not isinstance(text, str) or not text.strip() or text.strip().startswith("[ERROR]"):
        return None, None

    # 1. Explicit 10-point marker: e.g. "8/10", "7.5／10", "十分制：7"
    m_ten = re.search(r"(?:置信度|信心|confidence)?\s*[：:]?\s*(\d+(?:\.\d+)?)\s*[/／]\s*10(?!\d)", text, re.IGNORECASE)
    if not m_ten:
        m_ten = re.search(r"十分制[^\d]{0,6}(\d+(?:\.\d+)?)", text)
    if m_ten:
        val = float(m_ten.group(1))
        if 0.0 <= val <= 10.0:
            return val, round(val * 10.0, 2)

    # 2. Explicit 100-point marker: e.g. "5%", "85/100", "百分制：5"
    m_pct = re.search(
        r"(?:置信度|信心|confidence)\s*[：:]\s*\[?\s*(\d+(?:\.\d+)?)\s*(?:%|[/／]\s*100)",
        text,
        re.IGNORECASE,
    )
    if not m_pct:
        m_pct = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|[/／]\s*100)", text)
    if not m_pct:
        m_pct = re.search(r"百分制[^\d]{0,6}(\d+(?:\.\d+)?)", text)
    if m_pct:
        val = float(m_pct.group(1))
        if 0.0 <= val <= 100.0:
            return val, round(val, 2)

    # 3. Unmarked numeric value -> strictly interpreted by expected_scale
    plain_patterns = [
        r"(?:置信度|信心|confidence)\s*[：:]\s*\[?\s*(\d+(?:\.\d+)?)",
        r"(\d+(?:\.\d+)?)\s*分",
    ]
    for pat in plain_patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if not m:
            continue
        val = float(m.group(1))
        if expected_scale == 10:
            if 0.0 <= val <= 10.0:
                return val, round(val * 10.0, 2)
            return None, None
        # expected_scale == 100
        if 0.0 <= val <= 100.0:
            return val, round(val, 2)
        return None, None

    return None, None
