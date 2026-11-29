"""Sintez qilingan nutqdagi g'ayritabiiy uzun pauzalar statistikasi (VITS davomiylik xatolari uchun).

  python paper/pause_stats.py paper/eval_size_notrim/vits_* paper/eval_vits_notrim_dp* paper/eval_size/f5_* \
      --out paper/figures_size/tables/pause_stats.csv

Har bir <dir>/per_utt.csv dagi har bir yozuv (asl yozuv ham) uchun:
  ichki pauza  — birinchi va oxirgi ovozli kadr orasidagi eng uzun sukunat (kadr: 25 ms oyna, 10 ms qadam;
                 sukunat = energiya gapning eng baland kadridan 40 dB past);
  bosh sukunat — boshidagi sukunat;  davomiylik nisbati — sintez / asl yozuv.
Natija: tizim × checkpoint bo'yicha: pauza > 0,8 s va > 1,5 s bo'lgan gaplar ulushi, o'rtacha eng uzun pauza,
davomiylik nisbati. Asl yozuv qatori — tabiiy pauzalar uchun solishtirish asosi.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np


def pauses(path, thr_db=40.0, win=0.025, hop=0.010):
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    w, h = int(win * sr), int(hop * sr)
    if len(x) < w:
        return dict(dur=len(x) / sr, lead=len(x) / sr, maxpause=0.0)
    n = 1 + (len(x) - w) // h
    idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
    e = 10 * np.log10(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    voiced = e > e.max() - thr_db
    v = np.flatnonzero(voiced)
    if len(v) == 0:
        return dict(dur=len(x) / sr, lead=len(x) / sr, maxpause=0.0)
    best = run = 0
    for f in voiced[v[0]: v[-1] + 1]:
        run = 0 if f else run + 1
        best = max(best, run)
    return dict(dur=len(x) / sr, lead=v[0] * hop, maxpause=best * hop)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", default="paper/figures_size/tables/pause_stats.csv")
    ap.add_argument("--thr-db", type=float, default=40.0)
    a = ap.parse_args(argv)

    rows, gt_done, gt = [], False, {}
    for d in a.dirs:
        p = os.path.join(d, "per_utt.csv")
        if not os.path.exists(p):
            print(f"  {p} yo'q — o'tkazildi", file=sys.stderr)
            continue
        by = {}
        for r in csv.DictReader(open(p, encoding="utf-8")):
            by.setdefault(r["checkpoint"], []).append(r)
        for ck, rr in by.items():
            if ck == "ground_truth":
                if gt_done:
                    continue
                gt_done = True
            stats = []
            for r in rr:
                path = r["gen_path"] if os.path.exists(r["gen_path"]) else os.path.join(
                    d, "wavs", ck, r["utt_id"] + ".wav")
                if not os.path.exists(path):
                    continue
                s = pauses(path, a.thr_db)
                if ck == "ground_truth":
                    gt[r["utt_id"]] = s["dur"]
                s["ratio"] = s["dur"] / gt[r["utt_id"]] if r["utt_id"] in gt else float("nan")
                stats.append(s)
            if not stats:
                continue
            mp = np.array([s["maxpause"] for s in stats])
            ratio = np.array([s["ratio"] for s in stats])
            rows.append([os.path.basename(os.path.normpath(d)), ck, len(stats), f"{100 * np.mean(mp > 0.8):.1f}",
                         f"{100 * np.mean(mp > 1.5):.1f}", f"{mp.mean():.2f}", f"{mp.max():.2f}",
                         f"{np.mean([s['lead'] for s in stats]):.2f}", f"{np.nanmean(ratio):.3f}"])
            print("  " + " | ".join(map(str, rows[-1])))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "checkpoint", "n", "pause>0.8s (%)", "pause>1.5s (%)", "mean max pause (s)",
                    "max pause (s)", "mean leading silence (s)", "duration ratio (gen/gt)"])
        w.writerows(rows)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
