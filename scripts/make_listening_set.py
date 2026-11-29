"""Subyektiv tinglash testi (MOS) uchun audio to'plam: tizim nomlari yashirilgan, ovoz balandligi tenglashtirilgan.

  python scripts/make_listening_set.py --test testset_200/test.csv --n 30 --out listening_set \
      --system f5=paper/eval_kotib/wavs/model_last \
      --system vits=paper/eval_vits_notrim_dp0/wavs/vits_800000_dp0 \
      --system mms=paper/eval_mms_kotib/wavs/mms_uzb
  # asl yozuv (gt) avtomatik qo'shiladi: test.csv dagi fayllar

Har bir tizimdan bir xil N ta gap (tasodifiy, seed 7) olinadi; har bir klip ffmpeg bilan:
  -23 LUFS ga keltiriladi (loudnorm), mono 24 kHz, MP3 96 kbit/s; nomi tasodifiy: c0001.mp3, c0002.mp3, ...
Natija:
  listening_set/audio/*.mp3        — sahifaga joylanadi
  listening_set/manifest.json      — sahifa uchun: klip -> gap raqami va matni (tizim nomi YO'Q)
  listening_set/key_private.csv    — klip -> tizim (faqat tahlil uchun, sahifaga qo'yilmaydi!)
Keyingi qadam: python scripts/build_listening_test.py --set listening_set --out listening_test
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.evaluate import read_test  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", default="testset_200/test.csv")
    ap.add_argument("--system", action="append", default=[], help="nom=papka (papkada <utt_id>.wav)")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--min-dur", type=float, default=3.0)
    ap.add_argument("--max-dur", type=float, default=9.0, help="tinglovchini charchatmaslik uchun qisqaroq gaplar")
    ap.add_argument("--exclude-text", default="work/f5/ref.txt", help="namuna gap tanlanmasin")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="listening_set")
    a = ap.parse_args(argv)
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg topilmadi: sudo apt install ffmpeg")
    import soundfile as sf

    systems = {"gt": None}
    for spec in a.system:
        name, path = spec.split("=", 1)
        systems[name] = os.path.expanduser(path)
        if not os.path.isdir(systems[name]):
            sys.exit(f"{name}: {systems[name]} papkasi yo'q")
    ref = open(a.exclude_text, encoding="utf-8").read().strip() if os.path.exists(a.exclude_text) else ""
    test = [r for r in read_test(a.test) if r["text"].strip() != ref]

    def src(sys_name, r):
        return r["gt_path"] if sys_name == "gt" else os.path.join(systems[sys_name], r["utt_id"] + ".wav")

    pool = [r for r in test if a.min_dur <= sf.info(r["gt_path"]).duration <= a.max_dur
            and all(os.path.exists(src(s, r)) for s in systems)]
    if len(pool) < a.n:
        sys.exit(f"barcha tizimlarda mavjud, {a.min_dur}–{a.max_dur} s lik gaplar faqat {len(pool)} ta")
    pick = random.Random(a.seed).sample(pool, a.n)

    os.makedirs(os.path.join(a.out, "audio"), exist_ok=True)
    clips = [(s, i, r) for i, r in enumerate(pick) for s in systems]
    random.Random(a.seed + 1).shuffle(clips)
    manifest, key = [], []
    for k, (s, i, r) in enumerate(clips, 1):
        cid = f"c{k:04d}"
        dst = os.path.join(a.out, "audio", cid + ".mp3")
        if not os.path.exists(dst):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src(s, r), "-af", "loudnorm=I=-23:TP=-2:LRA=11",
                            "-ac", "1", "-ar", "24000", "-b:a", "96k", dst], check=True)
        manifest.append({"clip": cid, "sentence": i, "text": r["text"]})
        key.append({"clip": cid, "system": s, "sentence": i, "utt_id": r["utt_id"]})
    manifest.sort(key=lambda m: m["clip"])
    json.dump({"systems": len(systems), "sentences": a.n, "clips": manifest},
              open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "key_private.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "system", "sentence", "utt_id"])
        w.writeheader()
        w.writerows(sorted(key, key=lambda x: x["clip"]))
    print(f"Tayyor: {len(clips)} klip ({len(systems)} tizim × {a.n} gap) -> {a.out}/audio, manifest.json")
    print("key_private.csv ni tinglovchilarga bermang — u faqat tahlil uchun.")


if __name__ == "__main__":
    main()
