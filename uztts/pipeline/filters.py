"""Klip filtrlash qoidalari (konfiguratsiya orqali boshqariladi)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FilterConfig:
    min_dur: float = 1.0
    max_dur: float = 15.0
    min_snr_db: float = 20.0
    max_clipping: float = 0.001
    min_speech_ratio: float = 0.35
    min_align_score: float = 0.35       # MMS: kadr bo'yicha o'rtacha ehtimollik (0..1)
    max_asr_cer: float = 0.25           # klip ASR matni vs maqsad matni (ixtiyoriy tekshiruv)
    min_speaker_sim: float = 0.75
    min_chars: int = 5
    max_chars: int = 300
    max_chars_per_sec: float = 30.0     # juda tez o'qish / xato tekislash
    min_chars_per_sec: float = 4.0
    banned_substrings: list[str] = field(default_factory=lambda: ["[", "]", "http", "www.", "@", "#"])


def reasons(clip: dict, cfg: FilterConfig) -> list[str]:
    r: list[str] = []
    d = clip["duration_s"]
    txt = clip["text"]
    if d < cfg.min_dur: r.append("too_short")
    if d > cfg.max_dur: r.append("too_long")
    q = clip.get("quality") or {}
    if q.get("snr_db", 99) < cfg.min_snr_db: r.append("low_snr")
    if q.get("clipping_ratio", 0) > cfg.max_clipping: r.append("clipping")
    if q.get("speech_ratio", 1) < cfg.min_speech_ratio: r.append("too_much_silence")
    if clip.get("align_score", 1) < cfg.min_align_score: r.append("bad_alignment")
    if clip.get("asr_cer") is not None and clip["asr_cer"] > cfg.max_asr_cer: r.append("asr_mismatch")
    if clip.get("speaker_sim") is not None and clip["speaker_sim"] < cfg.min_speaker_sim: r.append("other_speaker")
    n = len(txt)
    if n < cfg.min_chars: r.append("text_too_short")
    if n > cfg.max_chars: r.append("text_too_long")
    cps = n / max(d, 0.1)
    if cps > cfg.max_chars_per_sec: r.append("too_fast")
    if cps < cfg.min_chars_per_sec: r.append("too_slow")
    if any(b in txt for b in cfg.banned_substrings): r.append("banned_chars")
    return r


def cer(ref: str, hyp: str) -> float:
    """Belgi darajasidagi xato (Levenshtein / len(ref))."""
    ref, hyp = ref.strip(), hyp.strip()
    if not ref:
        return 0.0 if not hyp else 1.0
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(ref, hyp) / len(ref)
    except ImportError:
        prev = list(range(len(hyp) + 1))
        for i, rc in enumerate(ref, 1):
            cur = [i]
            for j, hc in enumerate(hyp, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
            prev = cur
        return prev[-1] / len(ref)
