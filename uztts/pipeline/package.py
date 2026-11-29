"""Yakuniy datasetni yig'ish: LJSpeech formati + HF `datasets` + hisobot."""
from __future__ import annotations

import json
import os
import random
import shutil
from typing import Any

from ..text.normalize import normalize_text


def build_ljspeech(clips: list[dict[str, Any]], out_dir: str, *, sample_rate: int, apostrophe: str = "modifier",
                   val_ratio: float = 0.02, copy: bool = True, seed: int = 0) -> dict[str, Any]:
    """clips: keep=True bo'lgan yozuvlar (wav, text, duration_s, speaker...).

    out_dir/wavs/<id>.wav, metadata.csv (id|text|normalized_text), train.txt, val.txt, stats.json
    """
    wav_dir = os.path.join(out_dir, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    rows = []
    for c in clips:
        cid = c["id"]
        dst = os.path.join(wav_dir, f"{cid}.wav")
        if copy and os.path.abspath(c["wav"]) != os.path.abspath(dst):
            shutil.copy2(c["wav"], dst)
        norm = normalize_text(c["text"], apostrophe=apostrophe)  # type: ignore[arg-type]
        rows.append({"id": cid, "text": c["text"], "normalized_text": norm, "duration_s": c["duration_s"],
                     "speaker": c.get("speaker", "spk0"), "source_id": c.get("source_id")})
    rows.sort(key=lambda r: r["id"])
    def _clean(t: str) -> str:
        return " ".join(t.replace("|", "/").split())  # qator ichida | va yangi qator bo'lmasin

    # LJSpeech: oddiy "id|matn|normallashgan matn" — qo'shtirnoqlar escape qilinmaydi
    with open(os.path.join(out_dir, "metadata.csv"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(f"{r['id']}|{_clean(r['text'])}|{_clean(r['normalized_text'])}\n")
    with open(os.path.join(out_dir, "metadata_full.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rnd = random.Random(seed)
    ids = [r["id"] for r in rows]
    rnd.shuffle(ids)
    n_val = max(1, int(len(ids) * val_ratio)) if ids else 0
    val, train = set(ids[:n_val]), set(ids[n_val:])
    for name, chosen in (("train", train), ("val", val)):
        with open(os.path.join(out_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
            for r in rows:
                if r["id"] in chosen:
                    f.write(f"wavs/{r['id']}.wav|{r['normalized_text']}|{r['speaker']}\n")
    stats = summarize(rows, sample_rate)
    with open(os.path.join(out_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    write_report(stats, os.path.join(out_dir, "REPORT.md"))
    return stats


def summarize(rows: list[dict[str, Any]], sample_rate: int) -> dict[str, Any]:
    durs = [r["duration_s"] for r in rows]
    chars = [len(r["normalized_text"]) for r in rows]
    spk: dict[str, float] = {}
    for r in rows:
        spk[r["speaker"]] = spk.get(r["speaker"], 0) + r["duration_s"]
    vocab = set()
    for r in rows:
        vocab.update(r["normalized_text"].lower().split())
    charset = sorted({ch for r in rows for ch in r["normalized_text"]})
    return {
        "n_clips": len(rows),
        "hours": round(sum(durs) / 3600, 3),
        "sample_rate": sample_rate,
        "duration_min_s": round(min(durs), 2) if durs else 0,
        "duration_max_s": round(max(durs), 2) if durs else 0,
        "duration_mean_s": round(sum(durs) / len(durs), 2) if durs else 0,
        "chars_mean": round(sum(chars) / len(chars), 1) if chars else 0,
        "unique_words": len(vocab),
        "charset": "".join(charset),
        "hours_by_speaker": {k: round(v / 3600, 3) for k, v in sorted(spk.items(), key=lambda x: -x[1])},
    }


def write_report(stats: dict[str, Any], path: str) -> None:
    lines = ["# Dataset hisoboti", ""]
    for k, v in stats.items():
        if isinstance(v, dict):
            lines.append(f"- **{k}**:")
            lines += [f"  - {kk}: {vv}" for kk, vv in v.items()]
        else:
            lines.append(f"- **{k}**: {v}")
    lines += ["", "## Tavsiya", "", "- 30 soat / bitta diktor maqsadiga nisbatan `hours_by_speaker` ni tekshiring.",
              "- `charset` ichida kutilmagan belgilar bo'lsa `normalize_text` ni sozlang.",
              "- O'rtacha davomiylik 5–8 s, maksimum 12–15 s TTS uchun qulay."]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def to_hf_dataset(out_dir: str, push_to: str | None = None):
    """LJSpeech papkasini HF `datasets.Dataset` ga aylantiradi (Audio ustuni bilan)."""
    from datasets import Audio, Dataset  # lazy
    rows = [json.loads(l) for l in open(os.path.join(out_dir, "metadata_full.jsonl"), encoding="utf-8")]
    for r in rows:
        r["audio"] = os.path.join(out_dir, "wavs", f"{r['id']}.wav")
    ds = Dataset.from_list(rows).cast_column("audio", Audio())
    if push_to:
        ds.push_to_hub(push_to)
    return ds
