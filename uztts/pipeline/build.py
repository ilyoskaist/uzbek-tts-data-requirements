"""items -> tekislash -> kliplar -> sifat -> diktor -> filtr -> dataset."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..audio import io as aio
from ..audio import quality as aq
from ..audio.align import align_with_asr_words, anchor_text, forced_align, slice_text_by_words
from ..text.normalize import normalize_text
from .filters import FilterConfig, cer, reasons
from .package import build_ljspeech
from .segment import segment_by_sentences
from .state import Workspace


@dataclass
class BuildConfig:
    sample_rate: int = 24000
    aligner: str = "auto"          # auto | mms | whisper
    whisper_model: str = "large-v3"
    verify_asr: bool = False       # har bir klipni ASR bilan qayta tekshirish (sekin, lekin aniq)
    speaker_check: bool = True
    speaker_threshold: float = 0.75
    min_dur: float = 1.5
    max_dur: float = 12.0
    target_dur: float = 7.0
    apostrophe: str = "modifier"
    skip_long: bool = False        # uzun (tekislash talab qiladigan) itemlarni o'tkazib yuborish
    filters: FilterConfig | None = None


def _norm_score(s: float) -> float:
    """MMS score (log-ehtimol, odatda -3..0) -> 0..1."""
    if s > 0:  # whisper probability bo'lsa
        return min(1.0, s)
    return float(np.exp(max(s, -10)))


def process_item(item: dict[str, Any], ws: Workspace, cfg: BuildConfig, log=print) -> list[dict[str, Any]]:
    """Bitta item -> klip yozuvlari (hali speaker/keep belgilanmagan)."""
    clips: list[dict[str, Any]] = []
    sid = item["source_id"]
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", item["id"].split(":", 1)[-1])
    clip_dir = ws.path("clips", sid)
    os.makedirs(clip_dir, exist_ok=True)

    exact = item.get("text_kind") == "sidecar" and bool(item.get("text"))
    short_enough = (item.get("duration_s") or 1e9) <= cfg.max_dur
    if item["kind"] == "clip" or (exact and short_enough):
        audio, sr = aio.read(item["wav"])
        audio = aq.trim_silence(audio, sr)
        q = aq.measure(audio, sr)
        wav = os.path.join(clip_dir, safe + ".wav")
        aio.write(wav, aio.peak_normalize(audio), sr)
        clips.append({"id": f"{sid}_{safe}", "item_id": item["id"], "source_id": sid, "wav": wav,
                      "text": item["text"], "duration_s": q.duration_s, "quality": q.to_dict(),
                      "align_score": 1.0, "text_kind": item.get("text_kind") or "given",
                      "speaker_hint": item.get("speaker")})
        return clips

    asr = None
    if exact:
        # Aniq transkript bor (uzun klip): Whisper kerak emas, faqat bo'lish uchun tekislaymiz
        text, text_kind = item["text"], "sidecar"
    else:
        text = item.get("text")
        if not text:
            log(f"[build] {item['id']}: matn yo'q — ASR transkripti ishlatiladi (sifat pastroq, 'asr' deb belgilanadi)")
        from ..audio.asr import transcribe
        asr = transcribe(item["wav"], cfg.whisper_model)
        if asr.language != "uz" or asr.language_prob < 0.5:
            log(f"[build] {item['id']}: til uz emas ({asr.language}:{asr.language_prob:.2f}) — tashlab ketildi")
            return clips
        text_kind = item.get("text_kind") or "asr"
        if text:
            if item.get("text_kind") == "book":
                s, e, conf = anchor_text(text, asr)
                log(f"[build] {item['id']}: kitobda so'z {s}-{e} oralig'i topildi (ishonch {conf})")
                if conf < 0.2:
                    log(f"[build] {item['id']}: matn audioga mos kelmadi — ASR matni ishlatiladi")
                    text, text_kind = asr.text, "asr"
                else:
                    text = slice_text_by_words(text, s, e)
        else:
            text, text_kind = asr.text, "asr"

    # ---- tekislash ----
    words = None
    if cfg.aligner in ("auto", "mms"):
        try:
            words = forced_align(item["wav"], text)
        except ImportError:
            if cfg.aligner == "mms":
                raise
            log("[build] ctc-forced-aligner topilmadi — Whisper so'z vaqtlari ishlatiladi")
        except Exception as e:  # juda uzun audio / xotira
            log(f"[build] MMS xato ({e}) — Whisper so'z vaqtlari ishlatiladi")
    if words is None:
        if asr is None:
            from ..audio.asr import transcribe
            asr = transcribe(item["wav"], cfg.whisper_model)
        words = align_with_asr_words(text, asr.words)
    for w in words:
        w.score = _norm_score(w.score)

    segs = segment_by_sentences(words, min_dur=cfg.min_dur, max_dur=cfg.max_dur, target_dur=cfg.target_dur)
    log(f"[build] {item['id']}: {len(words)} so'z -> {len(segs)} segment ({text_kind})")
    for k, sg in enumerate(segs):
        audio, sr = aio.read(item["wav"], sg.start, sg.end)
        if audio.size == 0:
            continue
        q = aq.measure(audio, sr)
        wav = os.path.join(clip_dir, f"{safe}_{k:05d}.wav")
        aio.write(wav, aio.peak_normalize(audio), sr)
        rec = {"id": f"{sid}_{safe}_{k:05d}", "item_id": item["id"], "source_id": sid, "wav": wav,
               "text": sg.text, "start": round(sg.start, 3), "end": round(sg.end, 3),
               "duration_s": q.duration_s, "quality": q.to_dict(), "align_score": round(sg.score, 3),
               "text_kind": text_kind, "speaker_hint": item.get("speaker")}
        if cfg.verify_asr:
            hyp = transcribe(wav, cfg.whisper_model, word_timestamps=False).text
            ref_n = normalize_text(sg.text, apostrophe="ascii", lowercase=True, keep_punctuation=False)
            hyp_n = normalize_text(hyp, apostrophe="ascii", lowercase=True, keep_punctuation=False)
            rec["asr_cer"] = round(cer(ref_n, hyp_n), 3)
        clips.append(rec)
    return clips


def speaker_pass(clips: list[dict[str, Any]], cfg: BuildConfig, log=print, max_embed: int = 4000) -> None:
    """Dominant diktorni topib har klipga speaker_sim va speaker yorlig'ini yozadi (in-place)."""
    try:
        from ..audio.speaker import dominant_cluster, embed, similarity_to
    except ImportError:
        log("[speaker] resemblyzer yo'q — speaker tekshiruvi o'tkazib yuborildi")
        return
    cand = [c for c in clips if c["duration_s"] >= 1.5]
    if not cand:
        return
    rng = np.random.default_rng(0)
    sample = cand if len(cand) <= max_embed else [cand[i] for i in rng.choice(len(cand), max_embed, replace=False)]
    embs = []
    for c in sample:
        try:
            embs.append(embed(c["wav"]))
        except Exception:
            embs.append(np.zeros(256))
    ref, members = dominant_cluster(embs, cfg.speaker_threshold)
    log(f"[speaker] dominant klaster: {len(members)}/{len(sample)} klip")
    sample_emb = {c["id"]: e for c, e in zip(sample, embs)}
    for c in clips:
        try:
            e = sample_emb[c["id"]] if c["id"] in sample_emb else embed(c["wav"])
        except Exception:
            c["speaker_sim"] = 0.0
            continue
        c["speaker_sim"] = round(similarity_to(ref, [e])[0], 3)
        c["speaker"] = "spk0" if c["speaker_sim"] >= cfg.speaker_threshold else "other"


def build(ws: Workspace, cfg: BuildConfig, *, out_dir: str | None = None, target_hours: float | None = None,
          log=print) -> dict[str, Any]:
    fcfg = cfg.filters or FilterConfig(min_dur=cfg.min_dur, max_dur=cfg.max_dur + 0.5)
    done_items = {c["item_id"] for c in ws.clips()}
    new_clips: list[dict[str, Any]] = []
    for item in ws.items():
        if item["id"] in done_items or item.get("status") == "failed":
            continue
        if cfg.skip_long and item.get("kind") == "long" and \
                not (item.get("text_kind") == "sidecar" and (item.get("duration_s") or 1e9) <= cfg.max_dur):
            continue
        try:
            cl = process_item(item, ws, cfg, log)
        except Exception as e:
            log(f"[build] {item['id']} xato: {e}")
            ws.add_item({"id": item["id"], "status": "failed", "error": str(e)})
            continue
        ws.add_item({"id": item["id"], "status": "processed", "n_clips": len(cl)})
        new_clips.extend(cl)
        if target_hours and (sum(c["duration_s"] for c in new_clips) / 3600 + ws.stats()["hours_kept"]) >= target_hours * 1.3:
            log("[build] maqsad soat (zaxira bilan) yig'ildi — qolgan itemlar keyinga")
            break

    all_clips = ws.clips() + new_clips
    if cfg.speaker_check:
        speaker_pass(all_clips, cfg, log)
    for c in all_clips:
        c.setdefault("speaker", c.get("speaker_hint") or "spk0")
        c["reject_reasons"] = reasons(c, fcfg)
        c["keep"] = not c["reject_reasons"]
    # clips.jsonl ni qayta yozamiz (speaker/keep yangilangan)
    open(ws.clips_path, "w").close()
    ws.add_clips(all_clips)

    kept = [c for c in all_clips if c["keep"]]
    if target_hours:
        # eng yaxshi (speaker_sim, align_score, snr) kliplardan maqsad soatgacha
        kept.sort(key=lambda c: (-(c.get("speaker_sim") or 0), -c.get("align_score", 0), -c["quality"].get("snr_db", 0)))
        acc, sel = 0.0, []
        for c in kept:
            if acc >= target_hours * 3600:
                break
            sel.append(c)
            acc += c["duration_s"]
        kept = sel
    out_dir = out_dir or ws.path("dataset")
    stats = build_ljspeech(kept, out_dir, sample_rate=cfg.sample_rate, apostrophe=cfg.apostrophe)  # type: ignore[arg-type]
    rej: dict[str, int] = {}
    for c in all_clips:
        for r in c["reject_reasons"]:
            rej[r] = rej.get(r, 0) + 1
    stats["rejected_by_reason"] = dict(sorted(rej.items(), key=lambda x: -x[1]))
    stats["out_dir"] = out_dir
    log(f"[build] tayyor: {stats['n_clips']} klip, {stats['hours']} soat -> {out_dir}")
    return stats
