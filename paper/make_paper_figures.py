"""Figures of the TALLIP paper (data size, learning curves, study design).

  python paper/make_paper_figures.py
  FIG_W=5.5 FIG_FS=1.3 FIG_HS=1.25 python paper/make_paper_figures.py     # TALLIP (acmsmall) format
Input: results/data_size/table_data_size.csv, table_data_size_steps.csv, table_seed_repeats_1h.csv
       (output of paper/data_size_results.py and paper/seed_repeats.py; VITS re-evaluated without silence trimming).
Output: paper/figures/*.pdf, *.png
"""
from __future__ import annotations

import csv
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "results", "data_size")
OUT = os.path.join(HERE, "figures")
# boshqa jurnal formati uchun (masalan TALLIP): FIG_W — kenglik (dyuym), FIG_FS — shrift ko'paytuvchisi,
# FIG_HS — balandlik ko'paytuvchisi, FIG_OUT — natija papkasi
W = float(os.environ.get("FIG_W", "7.16"))
FS = float(os.environ.get("FIG_FS", "1.0"))
HS = float(os.environ.get("FIG_HS", "1.0"))
OUT = os.environ.get("FIG_OUT", OUT)
C = {"f5": "#0072B2", "vits": "#E69F00", "gt": "#7F7F7F", "mms": "#009E73"}
SIZES = ["1h", "2p5h", "5h", "10h", "20h", "30h"]
HOURS = {"1h": 1, "2p5h": 2.5, "5h": 5, "10h": 10, "20h": 20, "30h": 30}
GT = {"cer": 1.05, "wer": 6.76}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5 * FS, "axes.labelsize": 7.5 * FS, "axes.titlesize": 7.5 * FS,
        "xtick.labelsize": 6.8 * FS, "ytick.labelsize": 6.8 * FS, "legend.fontsize": 6.6 * FS, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6, "axes.grid": True, "grid.color": "#E6E6E6",
        "grid.linewidth": 0.45, "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
        "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "lines.linewidth": 1.2,
    })


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=600 if ext == "png" else None)
    plt.close(fig)
    print(f"  {name}.pdf/.png")


def ci(cell):
    m = re.match(r"([\d.]+) \[([\d.]+)–([\d.]+)\]", cell)
    return tuple(float(x) for x in m.groups())


def log_axis(ax, vals):
    nice = [v * 10 ** e for e in (0, 1) for v in (1, 1.5, 2, 3, 4, 6, 8)]
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([v for v in nice if min(vals) * 0.85 <= v <= max(vals) * 1.15]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def fig_data_size():
    rows = list(csv.DictReader(open(os.path.join(DATA, "table_data_size.csv"), encoding="utf-8")))
    x = [1, 2.5, 5, 10, 20, 30]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.25 * HS), layout="constrained")
    for ax, k, lab in ((axs[0], "CER", "CER (%)"), (axs[1], "WER", "WER (%)")):
        allv = []
        for m, name, mk in (("F5", "F5-TTS (fine-tuned)", "o"), ("VITS", "VITS (from scratch)", "s")):
            v = [ci(r[f"{m} {k}"]) for r in rows]
            y = [a for a, _, _ in v]
            err = [[a - lo for a, lo, _ in v], [hi - a for a, _, hi in v]]
            allv += [lo for _, lo, _ in v] + [hi for _, _, hi in v]
            ax.errorbar(x, y, yerr=err, marker=mk, ms=3.8, capsize=2, elinewidth=0.8, color=C[m.lower()], label=name)
        seeds = os.path.join(DATA, "table_seed_repeats_1h.csv")
        if os.path.exists(seeds):                     # 1 soat: qo'shimcha tasodifiy to'plamlar (seed 1, 2)
            extra = [float(r[f"{k} (%)"].split()[0]) for r in csv.DictReader(open(seeds, encoding="utf-8"))
                     if r["Model"] == "F5-TTS" and r["Subset seed"] in ("1", "2")]
            if extra:
                ax.plot([1.0] * len(extra), extra, ls="none", marker="o", ms=4.2, mfc="white", mec=C["f5"],
                        mew=0.9, label="F5-TTS, other 1-h subsets")
                allv += extra
        g = GT[k.lower()]
        ax.axhline(g, color=C["gt"], ls="--", lw=0.9, label="Recordings")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(x))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        log_axis(ax, allv + [g])
        ax.set_xlabel("Training data (hours)")
        ax.set_ylabel(lab)
    for ax, t in zip(axs, "ab"):
        ax.set_title(f"({t})", loc="left", fontweight="bold")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4)
    save(fig, "fig_data_size")


def fig_learning_curves():
    rows = list(csv.DictReader(open(os.path.join(DATA, "table_data_size_steps.csv"), encoding="utf-8")))
    cmap = plt.get_cmap("viridis")
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.25 * HS), layout="constrained", sharey=True)
    allv = []
    for ax, m, title in ((axs[0], "f5", "F5-TTS (fine-tuned)"), (axs[1], "vits", r"VITS (from scratch, $\sigma_\mathrm{dp}=0$)")):
        for i, t in enumerate(SIZES):
            pts = sorted((int(r["step"]), float(r["cer"])) for r in rows
                         if r["tag"] == t and r["model"] == m and 50000 <= int(r["step"]) <= 200000)
            if not pts:
                continue
            allv += [y for _, y in pts]
            ax.plot([p[0] / 1000 for p in pts], [p[1] for p in pts], marker="o", ms=3, color=cmap(i / (len(SIZES) - 0.5)),
                    label=f"{HOURS[t]:g} h")
        ax.axhline(GT["cer"], color=C["gt"], ls="--", lw=0.9)
        ax.set_xticks([50, 100, 150, 200])
        ax.set_xlabel("Training steps (thousands)")
        ax.set_title(title, loc="left")
    log_axis(axs[0], allv + [GT["cer"]])
    for ax in axs:                      # TALLIP tuzatishi: ikkala panelda ham vertikal o'q yorlig'i va qiymatlari
        ax.set_ylabel("CER (%)")
        ax.tick_params(labelleft=True)
    axs[1].text(200, GT["cer"] * 1.05, "recordings", color=C["gt"], fontsize=6.3 * FS, va="bottom", ha="right")
    h, lab = axs[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside right center", title="Data", title_fontsize=6.8 * FS)
    save(fig, "fig_learning_curves")


def fig_design():
    # sxema o'z masshtabida qoladi (matn qutilarga sig'ishi uchun); FIG_W/FIG_FS faqat grafiklarga ta'sir qiladi
    """Tajriba sxemasi: korpus -> ichma-ich to'plamlar -> ikki tizim -> bir xil baholash."""
    fig, ax = plt.subplots(figsize=(7.16, 1.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 27)
    ax.axis("off")

    def box(x, y, w, h, title, lines, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.9", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=7.4, fontweight="bold")
        ax.text(x + w / 2, y + h - 5.0, "\n".join(lines), ha="center", va="top", fontsize=5.9, color="#333", linespacing=1.35)

    def arrow(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.9, color="#555"))

    box(0.5, 6, 19, 17, "FeruzaSpeech", ["one female speaker", "52 h read speech", "normalisation +", "quality filtering"],
        "#EEF1F4", "#68707A")
    box(23, 6, 19.5, 17, "TTS corpus", ["29.95 h, 7,787 utt.", "nested subsets (seed 0):", "1 ⊂ 2.5 ⊂ 5 ⊂ 10", "⊂ 20 ⊂ 30 h"],
        "#EEF1F4", "#68707A")
    box(45.5, 14.5, 22, 10.5, "F5-TTS v1 Base", ["fine-tuned, 227.2k updates", "same LR schedule for all sizes"],
        "#E3EEF9", "#0072B2")
    box(45.5, 1.5, 22, 10.5, "VITS", ["from scratch, 200k steps", "(main run: 800k steps)"], "#FDF1DC", "#C98600")
    box(71, 6, 28.5, 17, "Identical evaluation",
        ["200 held-out sentences", "Uzbek ASR → CER / WER", "SIM, UTMOS, RTF; paired bootstrap", "MOS listening test (4 systems)",
         "+ MMS-TTS (zero-shot) baseline"], "#E8F4EE", "#009E73")
    arrow((19.9, 14.5), (22.7, 14.5))
    arrow((42.9, 17), (45.2, 19.5))
    arrow((42.9, 12), (45.2, 7))
    arrow((67.9, 19.5), (70.7, 16.5))
    arrow((67.9, 7), (70.7, 12))
    save(fig, "fig_design")


def main():
    style()
    fig_design()
    fig_data_size()
    fig_learning_curves()


if __name__ == "__main__":
    main()
