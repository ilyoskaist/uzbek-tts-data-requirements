"""Matn <-> audio tekislash (forced alignment).

1. `anchor_text` — kitobning qaysi qismi shu audioda o'qilganini ASR transkript orqali topadi
   (diktor muqaddimani tashlab ketishi, bob tartibi va h.k. uchun).
2. `forced_align` — MMS (ctc-forced-aligner) bilan har bir so'zga vaqt beradi.
3. Zaxira: Whisper so'z vaqtlari + fuzzy moslashtirish.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from ..text.normalize import words as norm_words
from .asr import Transcript, Word


@dataclass
class AlignedWord:
    text: str          # asl (normallashtirilgan, punktuatsiyali) so'z
    start: float
    end: float
    score: float


# ---------- 1. Matnni anchor qilish ----------
def anchor_text(book_text: str, asr: Transcript, n: int = 4, min_votes: int = 5) -> tuple[int, int, float]:
    """Audioda o'qilgan matn oralig'ini [so'z indeks boshi, oxiri) va ishonchni qaytaradi.

    n-gram ovoz berish: ASR n-gramlari kitobda qayerda uchrashini sanab,
    zich joylashgan oraliqni olamiz. Kitob 10^5 so'z bo'lsa ham tez ishlaydi.
    """
    bw = norm_words(book_text)
    aw = norm_words(asr.text)
    if len(bw) < n or len(aw) < n:
        return 0, len(bw), 0.0
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i in range(len(bw) - n + 1):
        index[tuple(bw[i:i + n])].append(i)
    hits: list[tuple[int, int]] = []  # (asr_pos, book_pos)
    for j in range(len(aw) - n + 1):
        key = tuple(aw[j:j + n])
        pos = index.get(key)
        if pos and len(pos) <= 8:  # juda keng tarqalgan n-gramlarni tashlaymiz
            for p in pos:
                hits.append((j, p))
    if len(hits) < min_votes:
        return 0, len(bw), 0.0
    # Offset (book_pos - asr_pos) bo'yicha eng ko'p ovoz olgan "diagonal"
    offsets = Counter((p - j) // 50 for j, p in hits)
    best_bucket, votes = offsets.most_common(1)[0]
    good = [(j, p) for j, p in hits if abs((p - j) // 50 - best_bucket) <= 1]
    if len(good) < min_votes:
        return 0, len(bw), 0.0
    start = max(0, min(p for _, p in good) - 20)
    end = min(len(bw), max(p for _, p in good) + n + 20)
    confidence = min(1.0, len(good) / max(1, len(aw) - n + 1) * 3)
    return start, end, round(confidence, 3)


def slice_text_by_words(text: str, start_w: int, end_w: int) -> str:
    """Asl matnni (punktuatsiya bilan) so'z indekslari bo'yicha kesadi."""
    import re
    tokens = re.findall(r"\S+", text)
    # norm_words ba'zi tokenlarni (faqat belgilar) tashlaydi — shuning uchun moslaymiz
    keep: list[str] = []
    wi = 0
    for tok in tokens:
        has_letters = bool(re.search(r"[A-Za-zЀ-ӿ\d]", tok))
        if has_letters:
            if start_w <= wi < end_w:
                keep.append(tok)
            wi += 1
        elif keep and wi <= end_w:
            keep.append(tok)
    return " ".join(keep)


# ---------- 2. MMS forced alignment ----------
_aligner_cache: dict = {}


def _load_aligner(device: str | None = None):
    if "m" not in _aligner_cache:
        from ctc_forced_aligner import load_alignment_model  # lazy
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device == "cuda" else torch.float32
        _aligner_cache["m"] = load_alignment_model(device, dtype=dtype)
    return _aligner_cache["m"]


def prepare_align_text(text: str) -> str:
    """MMS uchun matn: sonlar so'zga (uroman raqamlarni tashlab yuboradi), faqat belgidan iborat
    tokenlar (—, …, ") oldingi so'zga yopishtiriladi — aks holda bo'sh token tekislashni buzadi."""
    import re
    from ..text.normalize import normalize_text
    text = normalize_text(text)
    out: list[str] = []
    for tok in text.split():
        if not re.search(r"[A-Za-z]", tok) and out:
            out[-1] += tok
        elif not re.search(r"[A-Za-z]", tok):
            continue
        else:
            out.append(tok)
    return " ".join(out)


def forced_align(wav_path: str, text: str, language: str = "uzb", batch_size: int = 16) -> list[AlignedWord]:
    """MMS-300m CTC modeli bilan so'z darajasida tekislash. `pip install ctc-forced-aligner`.

    Qaytgan `score` = so'z oralig'idagi kadrlar bo'yicha o'rtacha ehtimollik (0..1).
    (kutubxona kadr log-ehtimollarining YIG'INDISINI beradi — uzun so'zlarda juda manfiy bo'ladi.)
    """
    import math

    from ctc_forced_aligner import (generate_emissions, get_alignments, get_spans, load_audio,
                                    postprocess_results, preprocess_text)
    model, tokenizer = _load_aligner()
    audio = load_audio(wav_path, model.dtype, model.device)
    emissions, stride = generate_emissions(model, audio, batch_size=batch_size)
    tokens_starred, text_starred = preprocess_text(prepare_align_text(text), romanize=True, language=language)
    segments, scores, blank = get_alignments(emissions, tokens_starred, tokenizer)
    spans = get_spans(tokens_starred, segments, blank)
    results = postprocess_results(text_starred, spans, stride, scores)
    out = []
    for r in results:
        start, end = float(r["start"]), float(r["end"])
        frames = max(1.0, (end - start) * 1000.0 / stride)
        score = math.exp(min(0.0, float(r.get("score", 0.0)) / frames))
        out.append(AlignedWord(r["text"], start, end, score))
    return out


# ---------- 3. Zaxira: Whisper so'zlari bilan fuzzy tekislash ----------
def align_with_asr_words(text: str, asr_words: list[Word]) -> list[AlignedWord]:
    """Kitob so'zlari <-> Whisper so'zlari (difflib). Natija MMSdan dag'alroq, lekin GPU/modelga bog'liq emas."""
    import difflib
    import re
    toks = re.findall(r"\S+", text)
    tnorm = [("".join(norm_words(t)) or "") for t in toks]
    anorm = ["".join(norm_words(w.text)) for w in asr_words]
    sm = difflib.SequenceMatcher(None, tnorm, anorm, autojunk=False)
    out: list[AlignedWord | None] = [None] * len(toks)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            w = asr_words[b + k]
            out[a + k] = AlignedWord(toks[a + k], w.start, w.end, w.score)
    # Mos kelmagan so'zlarga qo'shnilaridan vaqt beramiz (interpolatsiya), score=0.3
    res: list[AlignedWord] = []
    last_end = 0.0
    for i, aw in enumerate(out):
        if aw is None:
            nxt = next((x for x in out[i + 1:] if x), None)
            start = last_end
            end = nxt.start if nxt else last_end + 0.3
            aw = AlignedWord(toks[i], start, max(start, end), 0.3)
        res.append(aw)
        last_end = aw.end
    return res
