"""Tinglash testi statistikasi anonim CSV fayllardan (results/listening_test/), maqoladagi 8-jadvalni takrorlaydi.

  python paper/mos_stats.py --dir results/listening_test

Chiqarish qoidalari: ona tili o'zbek emas, 18 yoshdan kichik, yoki takroriy klipga berilgan baholar 2 balldan ko'p farq
qiladi. MOS — tinglovchilar bo'yicha bootstrap (2000) 95% oraliq bilan; juftlik farqlari — tinglovchi o'rtachalari
bo'yicha Wilcoxon testi, Bonferroni (6 juftlik).
"""
from __future__ import annotations

import argparse
import collections
import csv
import itertools
import os
import random
import statistics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/listening_test")
    ap.add_argument("--max-rep-diff", type=int, default=2)
    ap.add_argument("--min-age", type=int, default=18)
    a = ap.parse_args(argv)
    from scipy.stats import wilcoxon

    lis = {r["listener"]: r for r in csv.DictReader(open(os.path.join(a.dir, "listeners.csv"), encoding="utf-8"))}
    rat = list(csv.DictReader(open(os.path.join(a.dir, "ratings.csv"), encoding="utf-8")))
    first, rep = collections.defaultdict(dict), collections.defaultdict(dict)
    for r in rat:
        (rep if r["repeat"] == "1" else first)[r["listener"]][r["clip"]] = (r["system"], int(r["score"]))
    keep = []
    for lid, info in lis.items():
        if info["native"] != "ha" or int(info["age"]) < a.min_age:
            continue
        if any(abs(s - first[lid][c][1]) > a.max_rep_diff for c, (_, s) in rep[lid].items()):
            continue
        keep.append(lid)
    systems = ["gt", "f5", "vits", "mms"]
    by = {s: {lid: [v for (sy, v) in first[lid].values() if sy == s] for lid in keep} for s in systems}
    rnd = random.Random(0)
    print(f"tinglovchilar: {len(lis)}, hisobga olingan: {len(keep)}")
    for s in systems:
        allv = [x for v in by[s].values() for x in v]
        boots = []
        for _ in range(2000):
            smp = [x for lid in (rnd.choice(keep) for _ in keep) for x in by[s][lid]]
            boots.append(sum(smp) / len(smp))
        boots.sort()
        print(f"  {s:5s} {len(allv):4d} baho  MOS {sum(allv) / len(allv):.2f} [{boots[50]:.2f}, {boots[1949]:.2f}]")
    means = {s: [statistics.mean(by[s][lid]) for lid in keep] for s in systems}
    for x, y in itertools.combinations(systems, 2):
        p = wilcoxon(means[x], means[y]).pvalue
        print(f"  {x} - {y}: {statistics.mean(means[x]) - statistics.mean(means[y]):+.2f}  "
              f"p = {p:.4f}  p_Bonf = {min(1.0, 6 * p):.4f}")


if __name__ == "__main__":
    main()
