"""Kattaroq sinov to'plami: sifat filtridan o'tgan, lekin 30 soatlik o'qitish to'plamiga KIRMAGAN kliplardan.

Eski kompyuterda (work/clips.jsonl va work/clips/ shu yerda) ishga tushiring:

  python paper/make_testset.py --work work --n 200 --out testset_200

Natija: testset_200/wavs/*.wav va testset_200/test.csv (nisbiy yo'llar).
Papkani yangi kompyuterga ko'chirib, evaluate.py ga --test testset_200/test.csv deb bering.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.export_f5 import f5_text  # noqa: E402
from uztts.text.normalize import normalize_text  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-dur", type=float, default=3.0)
    ap.add_argument("--max-dur", type=float, default=12.0)
    ap.add_argument("--out", default="testset_200")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    def jl(p):
        return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if os.path.exists(p) else []
    clips = jl(os.path.join(a.work, "clips.jsonl"))
    used = {r["id"] for r in jl(os.path.join(a.work, "dataset", "metadata_full.jsonl"))}
    if not clips or not used:
        sys.exit("work/clips.jsonl yoki work/dataset/metadata_full.jsonl topilmadi")
    pool = [c for c in clips if c.get("keep") and c["id"] not in used and a.min_dur <= c["duration_s"] <= a.max_dur
            and os.path.exists(c["wav"])]
    print(f"O'qitishda ishlatilmagan, filtrdan o'tgan kliplar: {len(pool)}")
    pick = random.Random(a.seed).sample(pool, min(a.n, len(pool)))
    os.makedirs(os.path.join(a.out, "wavs"), exist_ok=True)
    with open(os.path.join(a.out, "test.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("audio_file|text\n")
        for c in sorted(pick, key=lambda c: c["id"]):
            dst = os.path.join("wavs", c["id"] + ".wav")
            shutil.copy2(c["wav"], os.path.join(a.out, dst))
            f.write(f"{dst}|{f5_text(normalize_text(c['text']))}\n")
    hours = sum(c["duration_s"] for c in pick) / 3600
    print(f"Tayyor: {len(pick)} klip, {hours * 60:.1f} daqiqa -> {a.out}/test.csv")


if __name__ == "__main__":
    main()
