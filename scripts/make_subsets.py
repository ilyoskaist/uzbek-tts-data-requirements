"""Maʼlumot hajmi tajribasi uchun ichma-ich (nested) qism to'plamlar: 1 ⊂ 2.5 ⊂ 5 ⊂ 10 ⊂ 20 soat.

  python scripts/make_subsets.py --f5 work/f5 --vits work/vits --hours 1,2.5,5,10,20

Hammasi to'liq 30 soatlik o'qitish to'plamidan (work/f5/metadata.csv, 7787 gap) tasodifiy (seed 0) olinadi:
gaplar bir marta aralashtiriladi va har bir qism shu tartibning boshidan maqsad hajmga yetguncha olinadi,
shuning uchun kichik qism har doim kattasining ichida bo'ladi. Test to'plami (testset_200) o'zgarmaydi.

Natija:
  work/f5/subsets/metadata_<teg>.csv   F5 formati (audio_file|text), masalan metadata_2p5h.csv
  work/vits/metadata_<teg>.csv         VITS (LJSpeech) formati, o'sha gaplar
  work/f5/subsets/subsets.json         har bir qismning gaplar soni va soati

Takroriy tajriba (boshqa tasodifiy to'plam): --seed 1 --suffix _s1 --hours 1
  -> metadata_1h_s1.csv, subsets_s1.json (asosiy seed 0 fayllari o'zgarmaydi)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys


def tag(h: float) -> str:
    return f"{h:g}".replace(".", "p") + "h"


def read_f5(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f, None)
        for line in f:
            line = line.rstrip("\n")
            if "|" in line:
                rows.append(tuple(line.split("|", 1)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f5", default="work/f5")
    ap.add_argument("--vits", default="work/vits")
    ap.add_argument("--hours", default="1,2.5,5,10,20")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suffix", default="", help="teg oxiriga qo'shimcha, masalan _s1 (takroriy tajribalar uchun)")
    a = ap.parse_args(argv)
    if a.seed != 0 and not a.suffix:
        sys.exit("seed 0 dan boshqa bo'lsa --suffix bering (masalan --suffix _s1), aks holda asosiy to'plamlar ustiga yoziladi")

    import soundfile as sf
    rows = read_f5(os.path.join(a.f5, "metadata.csv"))
    vits_meta = {}
    vp = os.path.join(a.vits, "metadata.csv")
    if os.path.exists(vp):
        for line in open(vp, encoding="utf-8"):
            uid, rest = line.rstrip("\n").split("|", 1)
            vits_meta[uid] = rest
    print(f"To'liq to'plam: {len(rows)} gap; davomiyliklar o'qilmoqda...")
    dur = [sf.info(p).duration for p, _ in rows]
    total_h = sum(dur) / 3600
    order = list(range(len(rows)))
    random.Random(a.seed).shuffle(order)

    out_dir = os.path.join(a.f5, "subsets")
    os.makedirs(out_dir, exist_ok=True)
    info = {"seed": a.seed, "full": {"n": len(rows), "hours": round(total_h, 3)}}
    for h in sorted(float(x) for x in a.hours.split(",")):
        if h >= total_h:
            sys.exit(f"{h} soat to'liq to'plamdan ({total_h:.2f} soat) katta")
        acc, pick = 0.0, []
        for i in order:
            if acc >= h * 3600:
                break
            pick.append(i)
            acc += dur[i]
        t = tag(h) + a.suffix
        with open(os.path.join(out_dir, f"metadata_{t}.csv"), "w", encoding="utf-8", newline="\n") as f:
            f.write("audio_file|text\n")
            for i in pick:
                f.write(f"{rows[i][0]}|{rows[i][1]}\n")
        if vits_meta:
            missing = 0
            with open(os.path.join(a.vits, f"metadata_{t}.csv"), "w", encoding="utf-8", newline="\n") as f:
                for i in pick:
                    uid = os.path.splitext(os.path.basename(rows[i][0]))[0]
                    if uid in vits_meta:
                        f.write(f"{uid}|{vits_meta[uid]}\n")
                    else:
                        missing += 1
            if missing:
                print(f"DIQQAT: {t}: {missing} ta gap work/vits/metadata.csv da topilmadi")
        info[t] = {"n": len(pick), "hours": round(acc / 3600, 3)}
        print(f"{t:>6}: {len(pick):5d} gap, {acc / 3600:6.2f} soat")
    json.dump(info, open(os.path.join(out_dir, f"subsets{a.suffix}.json"), "w", encoding="utf-8"), indent=1)
    print(f"Tayyor: {out_dir}/, {a.vits}/metadata_<teg>.csv")


if __name__ == "__main__":
    main()
