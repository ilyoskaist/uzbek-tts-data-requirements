"""Takroriy tajriba natijalari: bir xil hajmdagi turli tasodifiy to'plamlarda (seed 0, 1, 2, ...) xatolik darajasi.

  python paper/seed_repeats.py --hours 1 [--step 200000] [--out paper/figures_size_v2/tables]

Kirish: paper/eval_size/f5_<teg>[_s<seed>]/per_utt.csv, paper/eval_size_notrim/vits_<teg>[_s<seed>]/per_utt.csv
        (seed 0 — asosiy tajriba, qo'shimchasiz papka).
Natija: har bir seed uchun CER/WER (95% bootstrap CI), seedlar bo'yicha o'rtacha, standart og'ish va oraliq;
        table_seed_repeats.csv. Maqolada: "n ta mustaqil tasodifiy to'plam bo'yicha o'rtacha ± SD".
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.combine_eval import boot_ci, rate  # noqa: E402


def load(path, step):
    """per_utt.csv dan berilgan qadamdagi checkpoint qatorlari: utt_id -> qator."""
    p = os.path.join(path, "per_utt.csv")
    if not os.path.exists(p):
        return None
    d = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        if r["checkpoint"] != "ground_truth" and r["update"] and int(float(r["update"])) == step:
            d[r["utt_id"]] = r
    return d or None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", default="1")
    ap.add_argument("--step", type=int, default=200000)
    ap.add_argument("--f5-dir", default="paper/eval_size")
    ap.add_argument("--vits-dir", default="paper/eval_size_notrim")
    ap.add_argument("--out", default="paper/figures_size_v2/tables")
    a = ap.parse_args(argv)
    t = a.hours.replace(".", "p") + "h"
    rows = []
    for model, base in (("F5-TTS", os.path.join(a.f5_dir, f"f5_{t}")), ("VITS", os.path.join(a.vits_dir, f"vits_{t}"))):
        runs = [(0, base)] + sorted(
            (int(re.search(r"_s(\d+)$", d).group(1)), d) for d in glob.glob(base + "_s*") if re.search(r"_s\d+$", d))
        vals = []
        for seed, d in runs:
            per = load(d, a.step)
            if not per:
                continue
            utts = sorted(per)
            c, w = rate([per[u] for u in utts], "char"), rate([per[u] for u in utts], "word")
            # har bir oraliq o'z generatori bilan (seed 0), maqoladagi boshqa oraliqlar kabi
            (cl, ch), (wl, wh) = boot_ci(per, utts, "char", random.Random(0)), boot_ci(per, utts, "word", random.Random(0))
            vals.append((c, w))
            rows.append([model, seed, len(utts), f"{c:.2f} [{cl:.2f}, {ch:.2f}]", f"{w:.2f} [{wl:.2f}, {wh:.2f}]"])
        if len(vals) >= 2:
            cs, ws = [v[0] for v in vals], [v[1] for v in vals]
            rows.append([model, f"mean ± SD (n={len(vals)})", "",
                         f"{statistics.mean(cs):.2f} ± {statistics.stdev(cs):.2f} ({min(cs):.2f}–{max(cs):.2f})",
                         f"{statistics.mean(ws):.2f} ± {statistics.stdev(ws):.2f} ({min(ws):.2f}–{max(ws):.2f})"])
    if not rows:
        sys.exit(f"{a.f5_dir}/f5_{t}* yoki {a.vits_dir}/vits_{t}* da {a.step} qadamdagi natija topilmadi")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"table_seed_repeats_{t}.csv")
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Subset seed", "Utterances", "CER (%)", "WER (%)"])
        w.writerows(rows)
    print(f"{a.hours} soat, {a.step:,} qadam:")
    for r in rows:
        print("  " + " | ".join(map(str, r)))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
