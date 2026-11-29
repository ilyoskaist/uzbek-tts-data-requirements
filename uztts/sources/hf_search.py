"""HuggingFace Hub'dan o'zbek nutq datasetlarini qidirish va ko'rib chiqish."""
from __future__ import annotations

import re
from typing import Any

from .registry import HF_QUERIES, Source, SourceType

_TTS_HINTS = re.compile(r"\b(tts|text.to.speech|single.?speaker|narrator|diktor|ljspeech|audiobook)\b", re.I)
_HOURS_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:hours?|soat|h\b)", re.I)


def _api():
    from huggingface_hub import HfApi  # lazy: tarmoq yopiq bo'lsa ham modul import bo'ladi
    return HfApi()


def search_datasets(queries: list[str] | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """`language:uz` filtri va kalit so'zlar bo'yicha datasetlar ro'yxati."""
    api = _api()
    seen: dict[str, dict[str, Any]] = {}
    for q in queries or HF_QUERIES:
        for filt in ("language:uz", None):
            kwargs = {"search": q, "limit": limit, "sort": "downloads", "direction": -1}
            if filt:
                kwargs["filter"] = filt
            try:
                for ds in api.list_datasets(**kwargs):
                    if ds.id in seen:
                        continue
                    tags = list(getattr(ds, "tags", []) or [])
                    if "task_categories:text-to-speech" not in tags and "task_categories:automatic-speech-recognition" not in tags \
                            and not any(t.startswith("modality:audio") for t in tags) and "audio" not in ds.id.lower() \
                            and "speech" not in ds.id.lower() and "voice" not in ds.id.lower() and "tts" not in ds.id.lower():
                        continue
                    seen[ds.id] = {
                        "repo_id": ds.id,
                        "downloads": getattr(ds, "downloads", 0),
                        "likes": getattr(ds, "likes", 0),
                        "tags": tags,
                        "url": f"https://huggingface.co/datasets/{ds.id}",
                    }
            except Exception as e:  # tarmoq xatosi — davom etamiz
                seen.setdefault("__errors__", {"errors": []})["errors"].append(f"{q}/{filt}: {e}")
    errors = seen.pop("__errors__", None)
    out = sorted(seen.values(), key=lambda d: -d["downloads"])
    if errors:
        out.append(errors)
    return out


def inspect_dataset(repo_id: str) -> dict[str, Any]:
    """Dataset kartasini o'qib TTS uchun muhim belgilarni chiqaradi."""
    api = _api()
    info = api.dataset_info(repo_id, files_metadata=True)
    card = ""
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id, "README.md", repo_type="dataset")
        card = open(p, encoding="utf-8", errors="ignore").read()
    except Exception:
        pass
    size_bytes = sum((s.size or 0) for s in (info.siblings or []))
    audio_files = [s.rfilename for s in (info.siblings or [])
                   if re.search(r"\.(wav|mp3|flac|ogg|opus|m4a|parquet|tar(\.gz)?|zip)$", s.rfilename, re.I)]
    hours = [float(h.replace(",", ".")) for h in _HOURS_RE.findall(card)]
    meta = info.card_data.to_dict() if getattr(info, "card_data", None) else {}
    return {
        "repo_id": repo_id,
        "license": meta.get("license", "unknown"),
        "languages": meta.get("language"),
        "tasks": meta.get("task_categories"),
        "gated": getattr(info, "gated", False),
        "size_gb": round(size_bytes / 1e9, 2),
        "n_files": len(info.siblings or []),
        "audio_like_files": audio_files[:20],
        "tts_hints": bool(_TTS_HINTS.search(card)),
        "hours_mentioned": hours[:5],
        "single_speaker_hint": bool(re.search(r"single.?speaker|one speaker|bitta diktor|narrator", card, re.I)),
        "card_excerpt": re.sub(r"\s+", " ", card)[:2500],
    }


def to_source(repo_id: str, info: dict[str, Any] | None = None) -> Source:
    info = info or {}
    return Source(
        id="hf_" + re.sub(r"[^a-z0-9]+", "_", repo_id.lower()),
        type=SourceType.HF_DATASET,
        url=f"https://huggingface.co/datasets/{repo_id}",
        title=repo_id,
        license=str(info.get("license", "unknown")),
        single_speaker=info.get("single_speaker_hint") or None,
        est_hours=(info.get("hours_mentioned") or [None])[0],
        has_transcript=True,
        verify=True,
    )


def download_dataset(repo_id: str, dest: str, config: str | None = None, split: str | None = None):
    """`datasets` kutubxonasi orqali yuklab, parquet/arrow ko'rinishida saqlaydi."""
    from datasets import load_dataset  # lazy
    ds = load_dataset(repo_id, config, split=split, trust_remote_code=False)
    ds.save_to_disk(dest)
    return dest
