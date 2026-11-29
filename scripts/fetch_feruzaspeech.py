"""FeruzaSpeech'ni HuggingFace'dan yuklab, har bir audio yoniga matnini (.txt) yozadi.

Natija papkasi `uztts` pipeline'ida `--type local` manba sifatida ishlatiladi.
Qayta ishga tushirsangiz, yuklangan fayllar qaytadan yuklanmaydi.

  huggingface-cli login                       # token buyruq qatorida yozilmaydi
  python scripts/fetch_feruzaspeech.py --out data/feruzaspeech --limit 50      # sinov
  python scripts/fetch_feruzaspeech.py --out data/feruzaspeech                 # hammasi (train)
  python scripts/fetch_feruzaspeech.py --out data/feruzaspeech --split train,dev,test
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def _download_with_retry(download, repo, rel, out, tries=6):
    for attempt in range(tries):
        try:
            return download(repo, rel, repo_type="dataset", local_dir=out)
        except Exception as e:  # 429 / tarmoq uzilishi
            if attempt == tries - 1:
                raise
            name = type(e).__name__
            if "NotFound" in name or "GatedRepo" in name or "RepositoryNotFound" in name:
                raise
            time.sleep(min(60, 2 ** attempt * 2))


def fetch_split(repo, split, out, *, text_col, audio_col, limit=None, workers=8, download=None, log=print):
    import pandas as pd
    import soundfile as sf
    if download is None:
        from huggingface_hub import hf_hub_download as download

    try:
        tsv = _download_with_retry(download, repo, f"{split}.tsv", out)
    except Exception as e:
        log(f"[xato] {split}.tsv topilmadi yoki ruxsat yo'q: {type(e).__name__}: {e}")
        try:
            from huggingface_hub import list_repo_files
            tsvs = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith((".tsv", ".csv"))]
            log(f"        repodagi jadval fayllari: {tsvs}")
        except Exception:
            pass
        return None

    df = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
    for col in (text_col, audio_col):
        if col not in df.columns:
            log(f"[xato] '{col}' ustuni yo'q. Mavjud ustunlar: {list(df.columns)}")
            return None
    if limit:
        df = df.head(limit)
    log(f"[{split}] {len(df)} qator. Yuklash boshlandi ({workers} oqim)...")

    def one(row):
        rel = row[audio_col].strip()
        text = row[text_col].strip()
        if not rel:
            return ("bad_row", rel, None, None)
        dst = os.path.join(out, rel)
        if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
            try:
                _download_with_retry(download, repo, rel, out)
            except Exception as e:
                return ("fail", rel, f"{type(e).__name__}: {e}", None)
        if not text:
            return ("no_text", rel, None, None)
        with open(os.path.splitext(dst)[0] + ".txt", "w", encoding="utf-8") as f:
            f.write(text)
        try:
            info = sf.info(dst)
            return ("ok", rel, info.samplerate, info.frames / info.samplerate)
        except Exception as e:
            return ("bad_audio", rel, str(e), None)

    results = []
    rows = df.to_dict("records")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, r) for r in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 200 == 0 or i == len(futs):
                ok = sum(1 for r in results if r[0] == "ok")
                log(f"[{split}] {i}/{len(futs)}  (ok: {ok})")

    manifest = os.path.join(out, f"{split}_manifest.tsv")
    with open(manifest, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["status", "audio", "sample_rate_or_error", "duration_s"])
        for r in sorted(results, key=lambda r: r[1]):
            w.writerow(r)

    ok = [r for r in results if r[0] == "ok"]
    durs = [r[3] for r in ok]
    status = collections.Counter(r[0] for r in results)
    srs = collections.Counter(r[2] for r in ok)
    summary = {
        "split": split,
        "status": dict(status),
        "hours": round(sum(durs) / 3600, 2),
        "original_sample_rates": dict(srs),
        "duration_mean_s": round(sum(durs) / len(durs), 2) if durs else 0,
        "duration_max_s": round(max(durs), 2) if durs else 0,
        "share_over_15s": round(sum(d > 15 for d in durs) / len(durs), 3) if durs else 0,
        "hours_over_15s": round(sum(d for d in durs if d > 15) / 3600, 2),
        "manifest": manifest,
    }
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="k2speech/FeruzaSpeech")
    ap.add_argument("--split", default="train", help="vergul bilan: train,dev,test")
    ap.add_argument("--out", default="data/feruzaspeech")
    ap.add_argument("--text-column", default="text_latin")
    ap.add_argument("--audio-column", default="audio")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    all_ok = True
    for split in [s.strip() for s in a.split.split(",") if s.strip()]:
        s = fetch_split(a.repo, split, a.out, text_col=a.text_column, audio_col=a.audio_column,
                        limit=a.limit, workers=a.workers)
        if s is None:
            all_ok = False
            continue
        print("\n=== Xulosa ===")
        for k, v in s.items():
            print(f"  {k}: {v}")
        if s["original_sample_rates"] and max(s["original_sample_rates"]) < 22050:
            print("  DIQQAT: asl audio 22 kHz dan past. TTS uchun 44.1 kHz versiyasini ham tekshiring.")
        if s["status"].get("fail"):
            print("  Ba'zi fayllar yuklanmadi. Skriptni qayta ishga tushiring: faqat yetishmaganlari yuklanadi.")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
