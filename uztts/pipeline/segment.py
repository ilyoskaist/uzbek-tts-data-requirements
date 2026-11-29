"""Tekislangan so'zlardan TTS kliplarini kesish."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..audio.align import AlignedWord


@dataclass
class Segment:
    start: float
    end: float
    text: str
    score: float
    n_words: int
    words: list[AlignedWord] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


_END = re.compile(r"[.!?…]+[»\")]*$")


def _is_sentence_end(tok: str) -> bool:
    return bool(_END.search(tok))


def segment_by_sentences(words: list[AlignedWord], *, min_dur: float = 1.5, max_dur: float = 12.0,
                         target_dur: float = 7.0, pad: float = 0.12, max_gap: float = 1.5,
                         min_score: float = 0.0) -> list[Segment]:
    """Gap chegaralarida kesadi; qisqa gaplarni target_dur gacha birlashtiradi.

    - so'zlar orasidagi juda katta pauza (> max_gap) — noto'g'ri tekislash belgisi, segment uziladi
    - natijaviy start/end qo'shni so'zlar oralig'ida pad bilan kengaytiriladi
    """
    sentences: list[list[AlignedWord]] = []
    cur: list[AlignedWord] = []
    for i, w in enumerate(words):
        if cur and w.start - cur[-1].end > max_gap:
            sentences.append(cur)
            cur = []
        cur.append(w)
        if _is_sentence_end(w.text):
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)

    segments: list[Segment] = []
    buf: list[AlignedWord] = []

    def flush():
        nonlocal buf
        if not buf:
            return
        s, e = buf[0].start, buf[-1].end
        if e - s >= min_dur:
            segments.append(Segment(s, e, " ".join(w.text for w in buf),
                                    sum(w.score for w in buf) / len(buf), len(buf), list(buf)))
        buf = []

    for sent in sentences:
        s_dur = sent[-1].end - sent[0].start
        if s_dur > max_dur:
            flush()
            # Juda uzun gap: vergul/pauzalarda bo'lamiz
            for part in _split_long(sent, max_dur):
                buf = part
                flush()
            continue
        if buf:
            combined = sent[-1].end - buf[0].start
            gap = sent[0].start - buf[-1].end
            if combined > target_dur or gap > max_gap:
                flush()
        buf.extend(sent)
        if buf[-1].end - buf[0].start >= target_dur:
            flush()
    flush()

    # Padding (qo'shni so'zlar bilan to'qnashmasdan)
    out: list[Segment] = []
    for i, seg in enumerate(segments):
        prev_end = segments[i - 1].end if i > 0 else 0.0
        next_start = segments[i + 1].start if i + 1 < len(segments) else seg.end + 10
        seg.start = max(prev_end, seg.start - pad)
        seg.end = min(next_start, seg.end + pad)
        if seg.score >= min_score:
            out.append(seg)
    return out


def _split_long(sent: list[AlignedWord], max_dur: float) -> list[list[AlignedWord]]:
    parts: list[list[AlignedWord]] = []
    cur: list[AlignedWord] = []
    for w in sent:
        cur.append(w)
        too_long = cur[-1].end - cur[0].start >= max_dur * 0.8
        if too_long and (w.text.endswith((",", ";", ":", "—")) or cur[-1].end - cur[0].start >= max_dur):
            parts.append(cur)
            cur = []
    if cur:
        if parts and cur[-1].end - cur[0].start < 1.0:
            parts[-1].extend(cur)
        else:
            parts.append(cur)
    return parts
