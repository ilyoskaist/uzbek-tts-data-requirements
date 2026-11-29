"""Papkadagi wav fayllarda clipping (cho'qqi kesilishi) bormi — tez tekshiruv.

  python scripts/check_clipping.py work/raw/feruzaspeech --n 300

"eski" = |x| >= 0.99 namunalar ulushi (baland yozuvni ham sanaydi),
"haqiqiy" = cho'qqida tekis kesilgan namunalar ulushi (pipeline endi shuni ishlatadi).
"""
from __future__ import annotations

import argparse
import glob
import os
import random
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uztts.audio.quality import clipping_ratio  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--threshold", type=float, default=0.001)
    a = ap.parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.folder, "**", "*.wav"), recursive=True))
    if not files:
        sys.exit("wav topilmadi")
    files = random.Random(0).sample(files, min(a.n, len(files)))
    peaks, old, new = [], [], []
    for p in files:
        x, _ = sf.read(p, dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(axis=1)
        peaks.append(float(np.abs(x).max()))
        old.append(float((np.abs(x) >= 0.99).mean()))
        new.append(clipping_ratio(x))
    peaks, old, new = map(np.array, (peaks, old, new))
    t = a.threshold
    print(f"Tekshirildi: {len(files)} fayl")
    print(f"Cho'qqi (peak): median {np.median(peaks):.3f}, 0.99 dan baland: {(peaks >= 0.99).mean():.1%}")
    print(f"Eski usul bo'yicha rad etiladi:    {(old > t).mean():.1%}")
    print(f"Haqiqiy clipping bo'yicha rad etiladi: {(new > t).mean():.1%}")
    worst = sorted(zip(new, files), reverse=True)[:5]
    print("Eng ko'p kesilgan 5 fayl (tinglab ko'ring):")
    for r, p in worst:
        print(f"  {r:.4f}  {p}")


if __name__ == "__main__":
    main()
