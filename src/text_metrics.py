"""Text comparison helpers (numpy-free, dependency-free): normalisation and WER."""
from __future__ import annotations

import re
import unicodedata

_PUNCT = re.compile(r"[^\w\s']")


def normalize_words(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = t.replace("’", "'")
    t = _PUNCT.sub(" ", t)
    return [w.strip("'") for w in t.split() if w.strip("'")]


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_words(reference), normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)
