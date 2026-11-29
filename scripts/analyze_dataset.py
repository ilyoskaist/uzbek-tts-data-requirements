"""Yangi TTS korpusini tahlil qilish (audio + transkript) va tahlil uchun kichik namuna to'plamini tayyorlash.

  python scripts/analyze_dataset.py --data /yo'l/korpus --out ~/korpus_tahlil [--sample 30] [--jobs 8]

Transkript avtomatik topiladi (birinchi topilgani ishlatiladi):
  a) <data>/metadata.csv yoki *.csv / *.tsv / *.txt ro'yxat: "fayl|matn" yoki "fayl<TAB>matn" (LJSpeech/Tacotron2);
  b) har bir audio yonida bir xil nomli .txt yoki .lab fayl.
Audio: .wav, .flac (boshqa formatlar uchun avval wav ga o'tkazing).

Natija (<out>/):
  report.txt        o'qish uchun hisobot: soat, davomiylik, diskretlash chastotasi, kanal, clipping, sukunat,
                    matndagi belgilar (eski/yangi lotin, kirill, raqam, tinish belgilari), gap ichidagi pauzalar
  stats.json        xuddi shu raqamlar
  per_file.csv      har bir fayl: davomiylik, sr, kanal, pik, clipping ulushi, bosh/oxir sukunat, pauzalar, matn
  sample.tar.gz     tahlil uchun yuboriladigan to'plam: barcha transkriptlar + <sample> ta tasodifiy audio (seed 0)
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os
import random
import re
import statistics
import sys
import tarfile
from concurrent.futures import ProcessPoolExecutor

AUDIO_EXT = (".wav", ".flac")
OLD_LATIN = ["oʻ", "gʻ", "o'", "g'", "o‘", "g‘", "o`", "g`", "o’", "g’", "sh", "ch"]
NEW_LATIN = ["ö", "ğ", "ş", "ç"]
PUNCT = ".,!?;:—–-«»\"()…"


def find_audio(root):
    files = []
    for d, _, fs in os.walk(root):
        files += [os.path.join(d, f) for f in fs if f.lower().endswith(AUDIO_EXT)]
    return sorted(files)


def read_list(path):
    """fayl|matn yoki fayl<TAB>matn ro'yxati -> {asosiy nom: matn}."""
    out = {}
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n\r")
            sep = "|" if "|" in line else "\t" if "\t" in line else None
            if not sep:
                continue
            parts = line.split(sep)
            key = os.path.splitext(os.path.basename(parts[0].strip()))[0]
            if key.lower() in ("audio_file", "file", "path", "filename", "wav"):
                continue
            out[key] = parts[1].strip() if len(parts) > 1 else ""
    return out


def find_texts(root, audio):
    keys = {os.path.splitext(os.path.basename(a))[0] for a in audio}
    # ro'yxat fayllari istalgan chuqurlikda (audio nomi bilan bir xil .txt lar bundan mustasno)
    cands = []
    for d, _, fs in os.walk(root):
        for f in fs:
            stem, ext = os.path.splitext(f)
            if ext.lower() in (".csv", ".tsv", ".txt") and stem not in keys:
                cands.append(os.path.join(d, f))
    cands.sort(key=lambda c: (os.path.basename(c).lower() != "metadata.csv", c.count(os.sep), c))
    best, best_hit = None, 0
    for c in cands:
        if os.path.getsize(c) > 200e6:
            continue
        m = read_list(c)
        hit = len(keys & set(m))
        if hit > best_hit:
            best, best_hit, best_m = c, hit, m
        if hit >= 0.9 * len(keys):
            break
    if best and best_hit >= 0.5 * len(keys):
        return best_m, f"ro'yxat fayli: {best} ({best_hit}/{len(keys)} audio uchun matn bor)"
    m = {}
    for a in audio:
        for ext in (".txt", ".lab"):
            p = os.path.splitext(a)[0] + ext
            if os.path.exists(p):
                m[os.path.splitext(os.path.basename(a))[0]] = open(p, encoding="utf-8-sig", errors="replace").read().strip()
                break
    found = [c for c in cands][:10]
    return m, (f"har bir audio yonidagi .txt/.lab ({len(m)}/{len(keys)} audio uchun matn bor); "
               f"tekshirilgan ro'yxat fayllari: {found or 'yo`q'}")


def analyse(path):
    import numpy as np
    import soundfile as sf
    try:
        info = sf.info(path)
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        return {"path": path, "error": str(e)}
    x = x.mean(1)
    n = len(x)
    peak = float(np.abs(x).max()) if n else 0.0
    # clipping: tekis cho'qqilar (pikdan 2 kvant ichida ketma-ket >= 3 namuna)
    flat = 0
    if peak > 0:
        near = np.abs(x) >= peak - 2.0 / 32768
        runs = np.diff(np.flatnonzero(np.diff(np.r_[0, near.astype(np.int8), 0]) != 0).reshape(-1, 2), axis=1)
        flat = int(runs[runs >= 3].sum())
    # energiya bo'yicha sukunat va gap ichidagi pauzalar (25 ms oyna, 10 ms qadam, pikdan 40 dB past)
    w, h = int(0.025 * sr), int(0.010 * sr)
    lead = trail = 0.0
    pauses = []
    if n > w:
        k = 1 + (n - w) // h
        idx = np.arange(w)[None, :] + h * np.arange(k)[:, None]
        e = 10 * np.log10(np.mean(x[idx] ** 2, axis=1) + 1e-12)
        v = e > e.max() - 40
        on = np.flatnonzero(v)
        if len(on):
            lead, trail = on[0] * h / sr, (k - 1 - on[-1]) * h / sr
            run = 0
            for f in v[on[0]: on[-1] + 1]:
                if f:
                    if run * h / sr >= 0.15:
                        pauses.append(round(run * h / sr, 2))
                    run = 0
                else:
                    run += 1
    return {"path": path, "dur": n / sr if sr else 0.0, "sr": sr, "ch": info.channels, "subtype": info.subtype,
            "peak": peak, "flat_ratio": flat / n if n else 0.0, "lead": lead, "trail": trail, "pauses": pauses}


def pct(vals, q):
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * len(s)))] if s else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="~/korpus_tahlil")
    ap.add_argument("--sample", type=int, default=30)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args(argv)
    root, out = os.path.expanduser(a.data), os.path.expanduser(a.out)
    os.makedirs(out, exist_ok=True)

    audio = find_audio(root)
    if not audio:
        sys.exit(f"{root} da .wav/.flac topilmadi")
    texts, how = find_texts(root, audio)
    print(f"{len(audio)} audio; matn manbai: {how}")
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(analyse, audio, chunksize=32))
    bad = [r for r in res if "error" in r]
    ok = [r for r in res if "error" not in r]
    for r in ok:
        r["key"] = os.path.splitext(os.path.basename(r["path"]))[0]
        r["text"] = texts.get(r["key"], "")

    dur = [r["dur"] for r in ok]
    allp = [p for r in ok for p in r["pauses"]]
    with_text = [r for r in ok if r["text"]]
    alltext = " ".join(r["text"] for r in with_text)
    low = alltext.lower()
    chars = collections.Counter(alltext)
    rate = [len(r["text"]) / r["dur"] for r in with_text if r["dur"] > 0]
    st = {
        "files": len(audio), "read_errors": len(bad), "hours": round(sum(dur) / 3600, 2),
        "text_source": how, "with_text": len(with_text), "without_text": len(ok) - len(with_text),
        "duration_s": {"min": round(min(dur), 2), "p05": round(pct(dur, .05), 2), "median": round(pct(dur, .5), 2),
                       "p95": round(pct(dur, .95), 2), "max": round(max(dur), 2),
                       "over_20s": sum(d > 20 for d in dur), "under_1s": sum(d < 1 for d in dur)},
        "sample_rates": dict(collections.Counter(r["sr"] for r in ok)),
        "channels": dict(collections.Counter(r["ch"] for r in ok)),
        "subtypes": dict(collections.Counter(r["subtype"] for r in ok)),
        "peak_ge_0.99": sum(r["peak"] >= 0.99 for r in ok),
        "flat_top_clipping_gt_0.1pct": sum(r["flat_ratio"] > 1e-3 for r in ok),
        "leading_silence_s_median": round(pct([r["lead"] for r in ok], .5), 2),
        "trailing_silence_s_median": round(pct([r["trail"] for r in ok], .5), 2),
        "internal_pauses": {"per_file_median": pct([len(r["pauses"]) for r in ok], .5),
                            "count_0.15-0.3s": sum(.15 <= p < .3 for p in allp),
                            "count_0.3-0.6s": sum(.3 <= p < .6 for p in allp),
                            "count_0.6s+": sum(p >= .6 for p in allp)},
        "text": {"chars_per_second_median": round(pct(rate, .5), 1) if rate else None,
                 "punctuation": {p: chars[p] for p in PUNCT if chars[p]},
                 "digits": sum(c.isdigit() for c in alltext),
                 "cyrillic_chars": sum("Ѐ" <= c <= "ӿ" for c in alltext),
                 "old_latin_digraphs": {d: low.count(d) for d in OLD_LATIN if low.count(d)},
                 "new_latin_letters": {d: low.count(d) for d in NEW_LATIN if low.count(d)},
                 "apostrophe_variants": {c: chars[c] for c in "'ʻʼ‘’`" if chars[c]},
                 "uppercase_share": round(sum(c.isupper() for c in alltext) / max(1, sum(c.isalpha() for c in alltext)), 3),
                 "charset": "".join(sorted(chars))},
    }
    json.dump(st, open(os.path.join(out, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(out, "per_file.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "dur_s", "sr", "ch", "peak", "flat_ratio", "lead_s", "trail_s", "n_pauses", "pauses_s", "text"])
        for r in ok:
            w.writerow([os.path.relpath(r["path"], root), f"{r['dur']:.2f}", r["sr"], r["ch"], f"{r['peak']:.3f}",
                        f"{r['flat_ratio']:.5f}", f"{r['lead']:.2f}", f"{r['trail']:.2f}", len(r["pauses"]),
                        " ".join(map(str, r["pauses"])), r["text"]])
    lines = [f"KORPUS: {root}", json.dumps(st, ensure_ascii=False, indent=1)]
    if bad:
        lines.append("O'qib bo'lmagan fayllar (birinchi 20): " + ", ".join(r["path"] for r in bad[:20]))
    open(os.path.join(out, "report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    pick = random.Random(0).sample(with_text or ok, min(a.sample, len(with_text or ok)))
    with tarfile.open(os.path.join(out, "sample.tar.gz"), "w:gz") as t:
        for name in ("report.txt", "stats.json", "per_file.csv"):
            t.add(os.path.join(out, name), arcname=name)
        for r in pick:
            t.add(r["path"], arcname=os.path.join("audio", os.path.relpath(r["path"], root)))
    print("\n".join(lines[:2])[:3000])
    print(f"\nTayyor: {out}/sample.tar.gz ({os.path.getsize(os.path.join(out, 'sample.tar.gz')) / 1e6:.1f} MB) — shuni yuboring")


if __name__ == "__main__":
    main()
