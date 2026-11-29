"""Manba -> xom audio + matn (items). Har bir item: {id, source_id, kind, wav, text, speaker, ...}

kind:
  "long"  — uzun yozuv (audiokitob bobi), matn bilan tekislash kerak
  "clip"  — allaqachon qisqa klip + transkript (HF/Common Voice), faqat sifat/speaker filtri kerak
"""
from __future__ import annotations

import csv
import glob
import os
import re
import urllib.request
from collections import Counter
from typing import Any, Iterator

from ..audio.io import duration, to_wav
from ..sources.registry import Source, SourceType
from ..sources.web_text import biggest_text_block, fetch_text
from .state import Workspace

AUDIO_EXT = (".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".mp4", ".webm", ".aac")


def vtt_to_text(path: str) -> str:
    lines = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.strip()
        if not line or line.startswith(("WEBVTT", "NOTE", "Kind:", "Language:")) or "-->" in line or line.isdigit():
            continue
        lines.append(re.sub(r"<[^>]+>", "", line))
    # ketma-ket takrorlar (auto-sub uslubi) olib tashlanadi
    out: list[str] = []
    for l in lines:
        if not out or out[-1] != l:
            out.append(l)
    return " ".join(out)


def ingest(source: Source, ws: Workspace, *, sample_rate: int = 24000, limit: int | None = None,
           speakers: list[str] | None = None, log=print) -> list[dict[str, Any]]:
    fn = {
        SourceType.YOUTUBE: _ingest_youtube,
        SourceType.HF_DATASET: _ingest_hf,
        SourceType.COMMON_VOICE: _ingest_common_voice,
        SourceType.AUDIO_URL: _ingest_audio_url,
        SourceType.LOCAL: _ingest_local,
        SourceType.GDRIVE: _ingest_gdrive,
        SourceType.TEXT_URL: _ingest_text_only,
    }[source.type]
    done = {i["id"] for i in ws.items()}
    new: list[dict[str, Any]] = []
    for item in fn(source, ws, sample_rate=sample_rate, limit=limit, speakers=speakers, log=log):
        if item["id"] in done:
            continue
        item.setdefault("source_id", source.id)
        item.setdefault("status", "ingested")
        ws.add_item(item)
        new.append(item)
        if limit and len(new) >= limit:
            break
    log(f"[ingest] {source.id}: {len(new)} yangi item")
    return new


def _source_text(source: Source, ws: Workspace, log) -> str | None:
    if not source.text_url:
        return None
    cache = ws.path("text", source.id + ".txt")
    if os.path.exists(cache):
        return open(cache, encoding="utf-8").read()
    if os.path.exists(source.text_url):
        text = open(source.text_url, encoding="utf-8", errors="ignore").read()
    else:
        log(f"[ingest] matn yuklanmoqda: {source.text_url}")
        text = biggest_text_block(fetch_text(source.text_url))
    open(cache, "w", encoding="utf-8").write(text)
    return text


# ---------------- YouTube ----------------
def _ingest_youtube(source: Source, ws: Workspace, *, sample_rate, limit, speakers, log) -> Iterator[dict]:
    raise NotImplementedError("YouTube ingestion is not part of this release (voice licensing); use local or licensed corpora")


# ---------------- HuggingFace ----------------
_TEXT_COLS = ("text", "sentence", "transcription", "transcript", "normalized_text", "raw_text", "latin",
              "text_latin", "latin_text", "transcript_latin", "transcription_latin", "uz_latin")


def _guess_text_col(row: dict) -> str | None:
    col = next((c for c in _TEXT_COLS if c in row and row[c]), None)
    if col:
        return col
    # Zaxira: nomida text/transcri/sentence bo'lgan, kirill bo'lmagan satr ustun
    for c, v in row.items():
        if isinstance(v, str) and v.strip() and re.search(r"text|transcri|sentence|matn", c, re.I) \
                and not re.search(r"cyr|kiril", c, re.I):
            return c
    return None
_SPK_COLS = ("speaker_id", "speaker", "client_id", "spk_id", "narrator")


def _ingest_hf(source: Source, ws: Workspace, *, sample_rate, limit, speakers, log) -> Iterator[dict]:
    from datasets import Audio, load_dataset  # lazy
    import soundfile as sf
    repo = source.url.split("huggingface.co/datasets/")[-1].strip("/")
    cfg = source.extra.get("config")
    split = source.extra.get("split", "train")
    log(f"[ingest] HF yuklanmoqda: {repo} ({cfg or 'default'}/{split}) — streaming")
    ds = load_dataset(repo, cfg, split=split, streaming=True)
    audio_col = source.extra.get("audio_column") or next(
        (c for c in (ds.features or {}) if c in ("audio", "path", "file", "wav")), "audio")
    ds = ds.cast_column(audio_col, Audio(sampling_rate=sample_rate))
    out_dir = ws.path("raw", source.id)
    os.makedirs(out_dir, exist_ok=True)
    for i, row in enumerate(ds):
        text_col = source.extra.get("text_column") or _guess_text_col(row)
        if not text_col:
            continue
        spk_col = next((c for c in _SPK_COLS if c in row and row[c] is not None), None)
        spk = str(row[spk_col]) if spk_col else None
        if speakers and spk not in speakers:
            continue
        a = row[audio_col]
        cid = f"{source.id}:{i:07d}"
        wav = os.path.join(out_dir, f"{i:07d}.wav")
        sf.write(wav, a["array"], a["sampling_rate"], subtype="PCM_16")
        yield {"id": cid, "kind": "clip", "wav": wav, "text": str(row[text_col]).strip(), "speaker": spk,
               "duration_s": len(a["array"]) / a["sampling_rate"]}
        if limit and i + 1 >= limit:
            break


# ---------------- Common Voice ----------------
def cv_speaker_stats(tsv_path: str, top: int = 20) -> list[dict[str, Any]]:
    """validated.tsv bo'yicha client_id -> klip soni (taxminiy soat: 4.5 s/klip)."""
    cnt: Counter = Counter()
    with open(tsv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            cnt[row["client_id"]] += 1
    return [{"client_id": k, "n_clips": v, "est_hours": round(v * 4.5 / 3600, 2)} for k, v in cnt.most_common(top)]


def _ingest_common_voice(source: Source, ws: Workspace, *, sample_rate, limit, speakers, log) -> Iterator[dict]:
    root = source.extra.get("local_dir") or source.url
    if not os.path.isdir(root):
        raise RuntimeError("Common Voice: datasetni qo'lda yuklab (litsenziya shartlariga rozilik kerak), "
                           "`extra.local_dir` ga ochilgan papkani ko'rsating (ichida validated.tsv va clips/).")
    tsv = os.path.join(root, "validated.tsv")
    if not speakers:
        speakers = [s["client_id"] for s in cv_speaker_stats(tsv, top=int(source.extra.get("top_speakers", 3)))]
        log(f"[ingest] CV: eng ko'p yozgan {len(speakers)} kishi tanlandi")
    out_dir = ws.path("raw", source.id)
    n = 0
    with open(tsv, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if row["client_id"] not in speakers:
                continue
            src = os.path.join(root, "clips", row["path"])
            if not os.path.exists(src):
                continue
            stem = os.path.splitext(row["path"])[0]
            wav = to_wav(src, os.path.join(out_dir, stem + ".wav"), sample_rate)
            n += 1
            yield {"id": f"{source.id}:{stem}", "kind": "clip", "wav": wav, "text": row["sentence"].strip(),
                   "speaker": row["client_id"][:12], "duration_s": duration(wav)}
            if limit and n >= limit:
                break


# ---------------- To'g'ridan-to'g'ri audio / lokal / gdrive ----------------
def _ingest_audio_url(source: Source, ws: Workspace, *, sample_rate, limit, speakers, log) -> Iterator[dict]:
    out_dir = ws.path("raw", source.id)
    os.makedirs(out_dir, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]", "_", source.url.split("/")[-1]) or "audio"
    tmp = os.path.join(out_dir, name)
    if not os.path.exists(tmp):
        urllib.request.urlretrieve(source.url, tmp)
    wav = to_wav(tmp, os.path.splitext(tmp)[0] + ".wav", sample_rate)
    yield {"id": f"{source.id}:{name}", "kind": "long", "wav": wav, "duration_s": duration(wav),
           "text": _source_text(source, ws, log), "text_kind": "book" if source.text_url else None}


def _ingest_local(source: Source, ws: Workspace, *, sample_rate, limit, speakers, log) -> Iterator[dict]:
    root = source.url
    files = sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True) if p.lower().endswith(AUDIO_EXT))
    book_text = _source_text(source, ws, log)
    out_dir = ws.path("raw", source.id)
    max_clip_s = float(source.extra.get("max_clip_s", 15))
    for p in files:
        # Nisbiy yo'ldan nom: train/a/01.wav va train/b/01.wav to'qnashmasin
        rel = os.path.splitext(os.path.relpath(p, root))[0]
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", rel).strip("_")
        out_wav = os.path.join(out_dir, stem + ".wav")
        wav = out_wav if os.path.exists(out_wav) else to_wav(p, out_wav, sample_rate)
        side = os.path.splitext(p)[0] + ".txt"
        text = open(side, encoding="utf-8", errors="ignore").read().strip() if os.path.exists(side) else book_text
        dur = duration(wav)
        yield {"id": f"{source.id}:{stem}", "kind": "clip" if dur <= max_clip_s and os.path.exists(side) else "long",
               "wav": wav, "duration_s": dur, "text": text,
               "text_kind": "sidecar" if os.path.exists(side) else ("book" if book_text else None)}


def _ingest_gdrive(source: Source, ws: Workspace, *, sample_rate, limit, speakers, log) -> Iterator[dict]:
    local = source.extra.get("local_dir")
    if not local:
        try:
            import gdown  # lazy
        except ImportError as e:
            raise RuntimeError("Google Drive uchun `pip install gdown` yoki papkani qo'lda yuklab extra.local_dir bering") from e
        local = ws.path("raw", source.id + "_gdrive")
        gdown.download_folder(source.url, output=local, quiet=True, use_cookies=False)
    fake = Source(id=source.id, type=SourceType.LOCAL, url=local, text_url=source.text_url)
    yield from _ingest_local(fake, ws, sample_rate=sample_rate, limit=limit, speakers=speakers, log=log)


def _ingest_text_only(source: Source, ws: Workspace, **kw) -> Iterator[dict]:
    kw["log"](f"[ingest] {source.id} faqat matn manbai — audio manbaning text_url maydonida ishlating")
    return iter(())
