"""Maʼlumot hajmi tajribasining jadvali va grafigi (eval_data_size.sh natijalaridan).

  python paper/data_size_results.py --out paper/figures_size [--lang en|ru] [--step 200000]

Kirish:  paper/eval_size/f5_<teg>, paper/eval_size/vits_<teg> (1h ... 20h, vits_30h),
         F5 30 soat — paper/eval_kotib (asosiy baholash), hajmlar — work/f5/subsets/subsets.json
Natija:  table_data_size.csv/.tex  — har bir hajm: F5 va VITS (σ_dp = 0) CER/WER [95% CI], SIM, UTMOS,
                                     VITS − F5 farqi (juftlashgan bootstrap)
         table_data_size_steps.csv — barcha checkpoint'lar (50k ... 200k)
         fig5_data_size.(eps|png)  — CER va WER maʼlumot hajmiga qarab (log o'q), 95% CI bilan
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.combine_eval import boot_ci, boot_diff, rate  # noqa: E402
from paper.make_figures import write_table  # noqa: E402

TAGS = ["1h", "2p5h", "5h", "10h", "20h", "30h"]
TXT = {"en": {"hours": "Training data, hours", "rec": "Recordings", "f5": "F5-TTS (fine-tuned)",
              "vits": "VITS (from scratch)"},
       "ru": {"hours": "Объём обучающих данных, ч", "rec": "Записи", "f5": "F5-TTS (дообучение)",
              "vits": "VITS (с нуля)"}}


def load(path):
    p = os.path.join(path, "per_utt.csv")
    if not os.path.exists(p):
        return None
    per = {}
    for r in csv.DictReader(open(p, encoding="utf-8")):
        per.setdefault(r["checkpoint"], {})[r["utt_id"]] = r
    return per


def ck_at(per, step):
    """Berilgan qadamdagi checkpoint nomi (model_200000, vits_200000_dp0 ...)."""
    for name, rows in per.items():
        r = next(iter(rows.values()))
        if name != "ground_truth" and r["update"] not in ("", None) and int(float(r["update"])) == step:
            return name
    return None


def mean(rows, key):
    v = [float(r[key]) for r in rows if r.get(key) not in ("", None, "nan")]
    return float(np.mean(v)) if v else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", default="paper/eval_size")
    ap.add_argument("--f5-30h", default="paper/eval_kotib")
    ap.add_argument("--vits-eval-dir", help="VITS natijalari boshqa papkada bo'lsa (masalan paper/eval_size_notrim)")
    ap.add_argument("--subsets", default="work/f5/subsets/subsets.json")
    ap.add_argument("--step", type=int, default=200000, help="asosiy taqqoslash qadami")
    ap.add_argument("--out", default="paper/figures_size")
    ap.add_argument("--lang", choices=["en", "ru"], default="en")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rnd = random.Random(a.seed)
    T = TXT[a.lang]

    hours = {"30h": 29.95}
    if os.path.exists(a.subsets):
        hours.update({k: v["hours"] for k, v in json.load(open(a.subsets, encoding="utf-8")).items()
                      if k not in ("seed", "full")})
    data = {}
    for t in TAGS:
        f5 = load(a.f5_30h if t == "30h" else os.path.join(a.eval_dir, f"f5_{t}"))
        vi = load(os.path.join(a.vits_eval_dir or a.eval_dir, f"vits_{t}"))
        if f5 or vi:
            data[t] = {"f5": f5, "vits": vi}
    if not data:
        sys.exit(f"{a.eval_dir} da natija topilmadi — avval scripts/eval_data_size.sh")
    gt = next(d[m]["ground_truth"] for d in data.values() for m in ("f5", "vits") if d[m] and "ground_truth" in d[m])
    utts = sorted(gt)

    rows, steps_rows, plot = [], [], {"f5": [], "vits": []}
    for t, d in data.items():
        line = {"tag": t, "hours": hours.get(t, float(t[:-1].replace("p", ".")))}
        sel = {}
        for m in ("f5", "vits"):
            per = d[m]
            if not per:
                continue
            for name, pr in sorted(per.items(), key=lambda kv: float(next(iter(kv[1].values()))["update"] or 0)):
                if name == "ground_truth":
                    continue
                rr = [pr[u] for u in utts if u in pr]
                steps_rows.append([t, m, int(float(rr[0]["update"])), f"{rate(rr, 'char'):.2f}",
                                   f"{rate(rr, 'word'):.2f}", f"{mean(rr, 'sim'):.3f}", f"{mean(rr, 'utmos'):.2f}"])
            name = ck_at(per, a.step)
            if not name:
                print(f"DIQQAT: {m} {t}: {a.step} qadamdagi checkpoint yo'q")
                continue
            pr = per[name]
            sel[m] = pr
            rr = [pr[u] for u in utts]
            c, w = rate(rr, "char"), rate(rr, "word")
            (cl, ch), (wl, wh) = boot_ci(pr, utts, "char", rnd), boot_ci(pr, utts, "word", rnd)
            line[m] = dict(cer=c, cer_ci=(cl, ch), wer=w, wer_ci=(wl, wh), sim=mean(rr, "sim"), utmos=mean(rr, "utmos"))
            plot[m].append((line["hours"], c, cl, ch, w, wl, wh))
        if "f5" in sel and "vits" in sel:
            line["dwer"] = boot_diff(sel["vits"], sel["f5"], utts, "word", rnd)
            line["dcer"] = boot_diff(sel["vits"], sel["f5"], utts, "char", rnd)
        rows.append(line)

    def fmt(m, line):
        if m not in line:
            return ["–"] * 4
        x = line[m]
        return [f"{x['cer']:.2f} [{x['cer_ci'][0]:.2f}–{x['cer_ci'][1]:.2f}]",
                f"{x['wer']:.2f} [{x['wer_ci'][0]:.2f}–{x['wer_ci'][1]:.2f}]", f"{x['sim']:.3f}", f"{x['utmos']:.2f}"]

    table = []
    for line in rows:
        d = line.get("dwer")
        table.append([f"{line['hours']:g}"] + fmt("f5", line) + fmt("vits", line) +
                     ([f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]"] if d else ["–"]))
    header = ["Hours", "F5 CER", "F5 WER", "F5 SIM", "F5 UTMOS", "VITS CER", "VITS WER", "VITS SIM", "VITS UTMOS",
              "ΔWER (VITS−F5)"]
    os.makedirs(a.out, exist_ok=True)
    write_table(table, header, os.path.join(a.out, "tables"), "table_data_size",
                f"Error rates (%) versus training data at {a.step // 1000}k steps; brackets: 95% bootstrap CI")
    with open(os.path.join(a.out, "tables", "table_data_size_steps.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tag", "model", "step", "cer", "wer", "sim", "utmos"])
        w.writerows(steps_rows)
    for r in table:
        print(" | ".join(r))

    # --- grafik
    import paper.pvpm.make_pvpm_figures as pf
    pf.T, pf.DEC = pf.TXTS[a.lang], ("," if a.lang == "ru" else ".")
    pf.FORMATS = ("eps", "png")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter
    pf.journal_style()
    fig, axs = plt.subplots(1, 2, layout="constrained", figsize=(pf.W, 2.7))
    gt_rows = [gt[u] for u in utts]
    for ax, (k, lo, hi, kind) in zip(axs, ((1, 2, 3, "char"), (4, 5, 6, "word"))):
        for m, color, marker in (("f5", pf.C["blue"], "o"), ("vits", pf.C["orange"], "s")):
            pts = sorted(plot[m])
            if not pts:
                continue
            x = np.array([p[0] for p in pts])
            y = np.array([p[k] for p in pts])
            err = np.array([[p[k] - p[lo] for p in pts], [p[hi] - p[k] for p in pts]])
            ax.errorbar(x, y, yerr=err, marker=marker, ms=4.5, capsize=2.5, color=color, label=T[m])
        ax.axhline(rate(gt_rows, kind), color=pf.C["gray"], linestyle="--", linewidth=1.0, label=T["rec"])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = sorted({p[0] for m in plot for p in plot[m]})
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{round(v, 1):g}".replace(".", pf.DEC)))
        # log o'qda yarim qiymatlar ham: 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20 ...; "4×10⁰" ko'rinishidagi yozuvlarsiz
        ys = [y for p in plot.values() for q in p for y in (q[lo], q[hi])] + [rate(gt_rows, kind)]
        nice = [v * 10 ** e for e in (-1, 0, 1, 2) for v in (1, 1.5, 2, 3, 4, 6, 8)]
        ax.yaxis.set_major_locator(FixedLocator([v for v in nice if min(ys) * 0.85 <= v <= max(ys) * 1.15]))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", pf.DEC)))
        ax.set_xlabel(T["hours"])
        ax.set_ylabel(("CER" if kind == "char" else "WER") + ", %")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=3, fontsize=8)
    for ax, t in zip(axs, pf.T["panels"]):
        ax.set_title(f"{t})", loc="left", fontweight="bold")
    pf.save(fig, a.out, "fig5_data_size")


if __name__ == "__main__":
    main()
