"""F5 uchun tayyorlangan o'qitish to'plamini (work/f5/metadata.csv) VITS (coqui-tts) formatiga o'tkazadi.

  python scripts/export_vits.py --f5 work/f5 --out work/vits [--sr 22050] [--jobs 8]

F5 bilan aynan bir xil gaplar va matn ishlatiladi, shuning uchun ikki model adolatli taqqoslanadi.
Natija (work/vits/):
  wavs/<id>.wav       22.05 kHz, mono, 16-bit (standart VITS konfiguratsiyasi uchun)
  metadata.csv        LJSpeech formati: "id|matn|matn" (sarlavhasiz)
  metadata_val.csv    work/f5/test.csv dagi 20 ta klip: o'qitish paytidagi eval uchun, o'qitishga kirmaydi
  characters.json     o'qitish matnlaridagi harflar va tinish belgilari (model lug'ati)
Matn kichik harfga o'tkaziladi (VITS'da basic_cleaners baribir shunday qiladi).
"""
from __future__ import annotations

import argparse
import json
import os
import string
import sys
from concurrent.futures import ProcessPoolExecutor

PUNCT = "!,.?:;-… "


def vits_text(text: str) -> str:
    return " ".join(text.lower().split())


def read_csv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f, None)
        for line in f:
            line = line.rstrip("\n")
            if "|" in line:
                audio, text = line.split("|", 1)
                rows.append((audio, text))
    return rows


def convert(job):
    src, dst, sr = job
    if os.path.exists(dst):
        import soundfile as sf
        return sf.info(dst).duration
    import librosa
    import numpy as np
    import soundfile as sf
    y, _ = librosa.load(src, sr=sr, mono=True)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.999:   # resampling'dan keyingi kichik oshib ketishlar: VITS [-1, 1] dan tashqarini qabul qilmaydi
        y = y * (0.999 / peak)
    sf.write(dst, y, sr, subtype="PCM_16")
    return len(y) / sr


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f5", default="work/f5", help="export_f5.py natijasi (metadata.csv va test.csv)")
    ap.add_argument("--out", default="work/vits")
    ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    a = ap.parse_args(argv)

    base = os.path.dirname(os.path.abspath(os.path.join(a.f5, "metadata.csv")))
    splits = {}
    for name, fn in (("train", "metadata.csv"), ("val", "test.csv")):
        p = os.path.join(a.f5, fn)
        if not os.path.exists(p):
            sys.exit(f"{p} topilmadi — avval scripts/export_f5.py ni ishga tushiring")
        splits[name] = [(src if os.path.isabs(src) else os.path.join(base, src), vits_text(t))
                        for src, t in read_csv(p)]

    wav_dir = os.path.join(a.out, "wavs")
    os.makedirs(wav_dir, exist_ok=True)
    jobs, missing = [], []
    for name in splits:
        for src, _ in splits[name]:
            if not os.path.exists(src):
                missing.append(src)
            uid = os.path.splitext(os.path.basename(src))[0]
            jobs.append((src, os.path.join(wav_dir, uid + ".wav"), a.sr))
    if missing:
        sys.exit(f"{len(missing)} ta audio topilmadi, masalan: {missing[0]}")
    ids = [os.path.splitext(os.path.basename(s))[0] for s, _, _ in jobs]
    if len(set(ids)) != len(ids):
        sys.exit("Fayl nomlari takrorlanadi — id lar noyob bo'lishi kerak")

    print(f"{len(jobs)} ta faylni {a.sr} Hz ga o'tkazish ({a.jobs} jarayon)...")
    with ProcessPoolExecutor(a.jobs) as ex:
        durs = list(ex.map(convert, jobs, chunksize=32))
    dur = dict(zip(ids, durs))

    for name, fn in (("train", "metadata.csv"), ("val", "metadata_val.csv")):
        with open(os.path.join(a.out, fn), "w", encoding="utf-8", newline="\n") as f:
            for src, t in splits[name]:
                uid = os.path.splitext(os.path.basename(src))[0]
                f.write(f"{uid}|{t}|{t}\n")

    train_chars = {c for _, t in splits["train"] for c in t}
    punct = "".join(c for c in PUNCT if c in train_chars or c == " ")
    # butun lotin alifbosi doim lug'atda: sintezda o'qitishda uchramagan harf tashlab yuborilmaydi
    letters = "".join(sorted(set(string.ascii_lowercase + "'") | {c for c in train_chars if c not in PUNCT}))
    with open(os.path.join(a.out, "characters.json"), "w", encoding="utf-8") as f:
        json.dump({"characters": letters, "punctuations": punct}, f, ensure_ascii=False, indent=1)
    val_extra = sorted({c for _, t in splits["val"] for c in t} - train_chars)

    hours = sum(dur[os.path.splitext(os.path.basename(s))[0]] for s, _ in splits["train"]) / 3600
    longest = max(dur.values())
    print(f"O'qitish: {len(splits['train'])} klip, {hours:.2f} soat  ->  {os.path.join(a.out, 'metadata.csv')}")
    print(f"Eval:     {len(splits['val'])} klip  ->  {os.path.join(a.out, 'metadata_val.csv')}")
    print(f"Eng uzun klip: {longest:.1f} s")
    print(f"Harflar: {letters}")
    print(f"Tinish belgilari: {punct!r}")
    if val_extra:
        print(f"DIQQAT: eval matnida o'qitishda yo'q belgilar bor: {val_extra}")


if __name__ == "__main__":
    main()
