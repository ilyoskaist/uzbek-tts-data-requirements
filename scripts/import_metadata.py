"""Tayyor `metadata.csv` (fayl|matn) ni pipeline formatiga o'tkazadi va audio tahlilini chiqaradi.

  python scripts/import_metadata.py work/raw/feruzaspeech/metadata.csv

Nima qiladi:
  1. Har bir qatordagi wav yoniga shu nomdagi .txt faylga matnni yozadi (pipeline `local` manbasi shuni o'qiydi).
  2. Haqiqiy davomiyliklarni hisoblaydi: jami soat, 12/15/20 s dan uzunlar ulushi.
  3. Audio asli past chastotali (16 kHz) bo'lganmi — spektr bo'yicha tekshiradi.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys

import numpy as np
import soundfile as sf


def read_metadata(path: str) -> list[tuple[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        head = f.readline()
        f.seek(0)
        delim = "|" if "|" in head else ("\t" if "\t" in head else ",")
        reader = csv.reader(f, delimiter=delim)
        rows = list(reader)
    if not rows:
        return []
    first = [c.lower() for c in rows[0]]
    has_header = not first[0].endswith((".wav", ".flac", ".mp3", ".ogg"))
    if has_header:
        a_idx = next((i for i, c in enumerate(first) if c in ("audio_file", "audio", "file", "path", "wav", "id")), 0)
        t_idx = next((i for i, c in enumerate(first) if c in ("text", "text_latin", "sentence", "transcript")), 1)
        rows = rows[1:]
    else:
        a_idx, t_idx = 0, 1
    return [(r[a_idx].strip(), r[t_idx].strip()) for r in rows if len(r) > max(a_idx, t_idx)]


def band_energy_ratio_db(paths: list[str], low=(1000, 4000), high=(9500, 11500)) -> float | None:
    """Yuqori polosa (9.5–11.5 kHz) energiyasining nutq polosasiga (1–4 kHz) nisbati, dB.
    Asli 44.1/48 kHz nutqda odatda -25..-50 dB; 16 kHz dan ko'tarilgan audioda -55 dB dan past."""
    acc = None
    sr0 = None
    for p in paths:
        try:
            audio, sr = sf.read(p, frames=sf.info(p).samplerate * 10, dtype="float32", always_2d=False)
        except Exception:
            continue
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr < 2 * high[1] or len(audio) < 2048:
            return None
        n = 2048
        frames = audio[: len(audio) // n * n].reshape(-1, n) * np.hanning(n)
        psd = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)
        acc = psd if acc is None else acc + psd
        sr0 = sr
    if acc is None:
        return None
    freqs = np.fft.rfftfreq(2048, 1 / sr0)
    lo = acc[(freqs >= low[0]) & (freqs < low[1])].mean()
    hi = acc[(freqs >= high[0]) & (freqs < high[1])].mean()
    return float(10 * np.log10(hi / max(lo, 1e-20) + 1e-20))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metadata")
    ap.add_argument("--audio-dir", help="wav fayllar papkasi (standart: metadata.csv turgan papka)")
    ap.add_argument("--overwrite", action="store_true", help="mavjud .txt fayllarni qayta yozish")
    a = ap.parse_args(argv)

    audio_dir = a.audio_dir or os.path.dirname(os.path.abspath(a.metadata))
    rows = read_metadata(a.metadata)
    if not rows:
        sys.exit("metadata bo'sh yoki o'qib bo'lmadi")
    written = missing = empty = 0
    durs: list[float] = []
    srs: dict[int, int] = {}
    present: list[str] = []
    for fname, text in rows:
        wav = os.path.join(audio_dir, fname)
        if not os.path.exists(wav):
            missing += 1
            continue
        if not text:
            empty += 1
            continue
        txt = os.path.splitext(wav)[0] + ".txt"
        if a.overwrite or not os.path.exists(txt):
            with open(txt, "w", encoding="utf-8") as f:
                f.write(text)
        written += 1
        info = sf.info(wav)
        durs.append(info.frames / info.samplerate)
        srs[info.samplerate] = srs.get(info.samplerate, 0) + 1
        present.append(wav)

    print(f"Qatorlar: {len(rows)} | matn yozildi: {written} | wav topilmadi: {missing} | bo'sh matn: {empty}")
    if not durs:
        return
    d = np.array(durs)
    print(f"Sample rate: {srs}")
    print(f"Jami: {d.sum() / 3600:.2f} soat | o'rtacha {d.mean():.1f} s | median {np.median(d):.1f} s | max {d.max():.1f} s")
    print("Davomiylik bo'yicha:")
    for th in (12, 15, 20, 25):
        print(f"  <= {th:>2} s: {(d <= th).mean():6.1%} klip, {d[d <= th].sum() / 3600:6.2f} soat")
    sample = random.Random(0).sample(present, min(40, len(present)))
    r = band_energy_ratio_db(sample)
    if r is None:
        print("Spektr tekshiruvi: o'tkazilmadi (sample rate 22 kHz dan past)")
    else:
        verdict = ("asli 16 kHz (yoki undan past) bo'lgan ko'rinadi: 8 kHz dan yuqori tovush yo'q"
                   if r < -55 else "keng polosali: yuqori chastotalar mavjud")
        print(f"Spektr: 9.5–11.5 kHz / 1–4 kHz = {r:.1f} dB  ->  {verdict}")


if __name__ == "__main__":
    main()
