"""Baholash metrikalari (sof Python): matnni solishtirishga tayyorlash, CER, WER."""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uztts.text.normalize import normalize_text  # noqa: E402


def score_text(text: str) -> str:
    """Solishtirish uchun: kirill->lotin, sonlar so'zga, kichik harf, apostrof va tinish belgilarisiz."""
    t = normalize_text(text, apostrophe="ascii", lowercase=True, keep_punctuation=False)
    t = t.replace("'", "")
    return re.sub(r"\s+", " ", t).strip()


def levenshtein(a, b) -> int:
    """Ro'yxat yoki satrlar orasidagi tahrir masofasi."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_counts(ref: str, hyp: str) -> dict:
    r, h = score_text(ref), score_text(hyp)
    return {
        "char_err": levenshtein(r.replace(" ", ""), h.replace(" ", "")),
        "char_len": len(r.replace(" ", "")),
        "word_err": levenshtein(r.split(), h.split()),
        "word_len": len(r.split()),
    }


def corpus_rates(rows: list[dict]) -> tuple[float, float]:
    """Korpus darajasidagi CER va WER (%), xatolar yig'indisi / uzunliklar yig'indisi."""
    ce = sum(r["char_err"] for r in rows)
    cl = sum(r["char_len"] for r in rows) or 1
    we = sum(r["word_err"] for r in rows)
    wl = sum(r["word_len"] for r in rows) or 1
    return 100.0 * ce / cl, 100.0 * we / wl
