"""Maqola uchun barcha grafik va jadvallarni yaratadi.

  # Eski kompyuterda (ma'lumot qismi: items.jsonl, clips.jsonl, raw/, dataset/ shu yerda)
  python paper/make_figures.py --part data --work work --out paper/figures

  # Yangi kompyuterda (o'qitish va baholash qismi)
  python paper/make_figures.py --part train,eval --work work \
      --tb ~/F5-TTS/runs/F5TTS_v1_Base --eval paper/eval --out paper/figures

  --lang uz   -> o'q va izohlar o'zbekcha (standart: en)
Topilmagan kirish ma'lumotlari uchun grafik o'tkazib yuboriladi va sababi yoziladi.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper import diagrams  # noqa: E402
from paper.figstyle import C, DOUBLE, LABELS, SINGLE, save, setup  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

L = LABELS["en"]
MAX_DUR = 20.0
KFMT = FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x >= 1000 else f"{x:g}")


# ------------------------------------------------------------------ yordamchilar
def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def merged_items(path):
    latest = {}
    for r in read_jsonl(path):
        latest[r["id"]] = {**latest.get(r["id"], {}), **r}
    return list(latest.values())


def write_table(rows, header, out_dir, name, caption=""):
    """CSV va LaTeX (booktabs) jadval."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    def esc(x):
        return (str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
                .replace("±", r"$\pm$").replace("≥", r"$\geq$").replace("×", r"$\times$"))
    with open(os.path.join(out_dir, f"{name}.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        if caption:
            f.write(f"\\caption{{{esc(caption)}}}\n")
        f.write("\\begin{tabular}{l" + "r" * (len(header) - 1) + "}\n\\toprule\n")
        f.write(" & ".join(esc(h) for h in header) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(esc(x) for x in r) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n" + f"\\label{{tab:{name}}}\n\\end{{table}}\n")


def ema_smooth(y, weight=0.99):
    """TensorBoard uslubidagi (debias qilingan) eksponensial silliqlash."""
    out, last, num = [], 0.0, 0
    for v in y:
        num += 1
        last = last * weight + (1 - weight) * v
        out.append(last / (1 - weight ** num))
    return np.array(out)


# ------------------------------------------------------------------ MA'LUMOT QISMI
def _plot_reasons(reasons, out, tab):
    setup()
    fig, ax = plt.subplots(layout="constrained", figsize=(SINGLE, 0.32 * len(reasons) + 0.45))
    ys = np.arange(len(reasons))[::-1]
    ax.barh(ys, [v for _, v in reasons], color=C["red"], height=0.6)
    ax.set_xscale("log")
    for y, (_, v) in zip(ys, reasons):
        ax.text(v * 1.12, y, f"{v:,}".replace(",", "\u2009"), va="center", fontsize=6.8)
    ax.set_yticks(ys, [k for k, _ in reasons])
    ax.set_xlabel(f"{L['clips']} (log)")
    ax.set_xlim(0.8, max(v for _, v in reasons) * 4)
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig04_rejection_reasons")
    write_table([[k, v] for k, v in reasons], ["Reason", "Clips"], tab, "table_rejections",
                "Clips removed at each filtering rule")


def data_part(a, out, tab, log):
    items = merged_items(os.path.join(a.work, "items.jsonl"))
    clips = read_jsonl(os.path.join(a.work, "clips.jsonl"))
    sel = read_jsonl(os.path.join(a.work, "dataset", "metadata_full.jsonl"))
    if not sel:
        log("[data] work/dataset/metadata_full.jsonl yo'q — ma'lumot grafiklari o'tkazildi")
        return {}
    sel_ids = {r["id"] for r in sel}
    sel_d = np.array([r["duration_s"] for r in sel])
    st = {"n_selected": len(sel), "h_selected": round(sel_d.sum() / 3600, 2)}

    # --- voronka (funnel) va rad etish sabablari
    if items and clips:
        src_d = np.array([i.get("duration_s") or 0 for i in items])
        short = src_d <= MAX_DUR
        kept = [c for c in clips if c.get("keep")]
        stages = [
            (L["f_all"], len(items), src_d.sum() / 3600),
            (L["f_short"], int(short.sum()), src_d[short].sum() / 3600),
            (L["f_pass"], len(kept), sum(c["duration_s"] for c in kept) / 3600),
            (L["f_sel"], len(sel), sel_d.sum() / 3600),
        ]
        st.update(n_source=len(items), h_source=round(src_d.sum() / 3600, 2))
        setup()
        fig, ax = plt.subplots(layout="constrained", figsize=(SINGLE, 1.9))
        ys = np.arange(len(stages))[::-1]
        cols = [C["gray"], C["sky"], C["blue"], C["green"]]
        ax.barh(ys, [s[2] for s in stages], color=cols, height=0.62)
        for y, (_, n, h) in zip(ys, stages):
            ax.text(h + stages[0][2] * 0.015, y, f"{h:.1f} h · {n:,}".replace(",", "\u2009"),
                    va="center", fontsize=6.8)
        ax.set_yticks(ys, [s[0] for s in stages])
        ax.set_xlabel(L["hours"])
        ax.set_xlim(0, stages[0][2] * 1.32)
        ax.grid(axis="y", visible=False)
        save(fig, out, "fig03_data_funnel")

        reasons = collections.Counter()
        reasons[f"duration > {MAX_DUR:g} s"] = int((~short).sum())
        for c in clips:
            for r in c.get("reject_reasons") or []:
                reasons[r.replace("_", " ")] += 1
        reasons = [(k, v) for k, v in reasons.most_common() if v > 0]
        if not reasons:
            log("[data] rad etilgan klip yo'q — fig04 o'tkazildi")
        else:
            _plot_reasons(reasons, out, tab)

        # --- davomiylik taqsimoti
        setup()
        fig, ax = plt.subplots(layout="constrained", figsize=(SINGLE, 1.9))
        bins = np.arange(0, max(30, math.ceil(src_d.max())) + 1, 1.0)
        ax.hist(src_d, bins=bins, histtype="stepfilled", color=C["light"], label=L["source"])
        ax.hist(sel_d, bins=bins, histtype="step", color=C["blue"], linewidth=1.1, label=L["selected"])
        ax.axvline(MAX_DUR, color=C["red"], linestyle="--", linewidth=0.8, label=L["cutoff"])
        ax.set_xlabel(L["duration_s"])
        ax.set_ylabel(L["clips"])
        ax.set_xlim(0, min(bins[-1], 45))
        ax.legend(loc="upper right")
        save(fig, out, "fig05_duration_distribution")
    else:
        log("[data] items.jsonl yoki clips.jsonl yo'q — fig03, fig04, fig05 o'tkazildi (eski kompyuterda ishga tushiring)")

    # --- matn: uzunlik va nutq tezligi
    chars = np.array([len(r["normalized_text"]) for r in sel])
    rate = chars / np.maximum(sel_d, 0.1)
    setup()
    fig, axs = plt.subplots(1, 2, layout="constrained", figsize=(DOUBLE, 1.8))
    axs[0].hist(chars, bins=40, color=C["blue"])
    axs[0].set_xlabel(L["chars"])
    axs[0].set_ylabel(L["clips"])
    axs[1].hist(rate, bins=40, color=C["green"])
    axs[1].axvline(np.median(rate), color=C["black"], linewidth=0.8, linestyle=":")
    axs[1].text(np.median(rate), axs[1].get_ylim()[1] * 0.95, f" {L['median']} {np.median(rate):.1f}", fontsize=6.5, va="top")
    axs[1].set_xlabel(L["rate"])
    for ax, t in zip(axs, "ab"):
        ax.set_title(f"({t})", loc="left", fontweight="bold")
    save(fig, out, "fig06_text_length_rate")

    # --- grafema chastotasi (oʻ gʻ sh ch ng — alohida harf)
    tok = re.compile(r"oʻ|gʻ|sh|ch|ng|[a-z]|ʼ")
    cnt = collections.Counter()
    for r in sel:
        cnt.update(tok.findall(r["normalized_text"].lower()))
    tot = sum(cnt.values())
    items_g = cnt.most_common()
    setup()
    fig, ax = plt.subplots(layout="constrained", figsize=(DOUBLE, 1.7))
    x = np.arange(len(items_g))
    ax.bar(x, [100 * v / tot for _, v in items_g], color=C["blue"], width=0.75)
    ax.set_xticks(x, [g for g, _ in items_g])
    ax.set_xlim(-0.6, len(items_g) - 0.4)
    ax.set_ylabel(L["freq"])
    ax.set_xlabel(L["grapheme"])
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig07_grapheme_frequency")

    # --- clipping: eski va yangi mezon (asl fayllar bo'yicha)
    raw_files = sorted(glob.glob(os.path.join(a.raw, "*.wav")))
    if raw_files:
        import soundfile as sf
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from uztts.audio.quality import clipping_ratio
        rnd = random.Random(0)
        files = raw_files if len(raw_files) <= a.clip_sample else rnd.sample(raw_files, a.clip_sample)
        peaks, old, new = [], [], []
        for p in files:
            xw, _ = sf.read(p, dtype="float32", always_2d=False)
            if xw.ndim > 1:
                xw = xw.mean(axis=1)
            ab = np.abs(xw)
            peaks.append(float(ab.max()))
            old.append(float((ab >= 0.99).mean()))
            new.append(clipping_ratio(xw))
        peaks, old, new = map(np.array, (peaks, old, new))
        thr = 1e-3
        setup()
        fig, axs = plt.subplots(1, 2, layout="constrained", figsize=(DOUBLE, 2.0))
        axs[0].hist(peaks, bins=np.linspace(0, 1.0, 41), color=C["gray"])
        axs[0].set_xlabel(L["peak"])
        axs[0].set_ylabel(L["clips"])
        eps = 1e-6
        axs[1].scatter(old + eps, new + eps, s=3, alpha=0.4, color=C["blue"], linewidths=0, rasterized=True)
        axs[1].set_xscale("log")
        axs[1].set_yscale("log")
        axs[1].axvline(thr, color=C["red"], linestyle="--", linewidth=0.8)
        axs[1].axhline(thr, color=C["red"], linestyle="--", linewidth=0.8)
        axs[1].set_xlabel(L["old_metric"])
        axs[1].set_ylabel(L["new_metric"])
        po, pn = 100 * (old > thr).mean(), 100 * (new > thr).mean()
        axs[1].text(0.97, 0.05, f"|x| ≥ 0.99: {po:.1f}% {L['files_rejected']}\nflat-top: {pn:.1f}% {L['files_rejected']}",
                    transform=axs[1].transAxes, va="bottom", ha="right", fontsize=6.5,
                    bbox=dict(facecolor="white", edgecolor="#CCCCCC", linewidth=0.5, pad=2))
        for ax, t in zip(axs, "ab"):
            ax.set_title(f"({t})", loc="left", fontweight="bold")
        save(fig, out, "fig08_clipping_detection")
        st.update(clip_old_pct=round(po, 1), clip_new_pct=round(pn, 1), clip_n=len(files))
    else:
        log(f"[data] {a.raw} da wav yo'q — fig08 (clipping) o'tkazildi")

    # --- SNR
    if clips:
        snr_sel = [c["quality"]["snr_db"] for c in clips if c["id"] in sel_ids and c.get("quality")]
        snr_rest = [c["quality"]["snr_db"] for c in clips if c["id"] not in sel_ids and c.get("quality")]
        setup()
        fig, ax = plt.subplots(layout="constrained", figsize=(SINGLE, 1.8))
        lo = min(snr_sel + snr_rest)
        hi = np.percentile(snr_sel + snr_rest, 99.5)
        bins = np.linspace(lo, hi, 40)
        ax.hist(np.clip(snr_rest, lo, hi), bins=bins, histtype="stepfilled", color=C["light"], label=L["not_selected"])
        ax.hist(np.clip(snr_sel, lo, hi), bins=bins, histtype="step", color=C["blue"], linewidth=1.1, label=L["selected"])
        ax.axvline(20, color=C["red"], linestyle="--", linewidth=0.8)
        ax.set_xlabel(L["snr"])
        ax.set_ylabel(L["clips"])
        ax.legend(loc="upper right")
        save(fig, out, "fig09_snr_distribution")

    # --- jadval: dataset statistikasi
    words = collections.Counter(w for r in sel for w in r["normalized_text"].lower().split())
    rows = []
    if "n_source" in st:
        rows.append(["Source utterances / hours", f"{st['n_source']:,} / {st['h_source']:.2f}"])
    rows += [
        ["Selected utterances / hours", f"{len(sel):,} / {sel_d.sum() / 3600:.2f}"],
        ["Duration mean / median (s)", f"{sel_d.mean():.2f} / {np.median(sel_d):.2f}"],
        ["Duration min / max (s)", f"{sel_d.min():.2f} / {sel_d.max():.2f}"],
        ["Characters per utterance (mean)", f"{chars.mean():.1f}"],
        ["Speaking rate, chars/s (median)", f"{np.median(rate):.1f}"],
        ["Running words / unique words", f"{sum(words.values()):,} / {len(words):,}"],
        ["Character inventory", f"{len(set(''.join(r['normalized_text'] for r in sel)))}"],
        ["Sample rate", "24 kHz, 16-bit, mono"],
    ]
    if "clip_old_pct" in st:
        rows.append(["Clipping false positives (|x|≥0.99 vs flat-top)",
                     f"{st['clip_old_pct']}% vs {st['clip_new_pct']}% (n={st['clip_n']})"])
    write_table(rows, ["Property", "Value"], tab, "table_dataset", "Statistics of the Uzbek single-speaker TTS set")
    return st


# ------------------------------------------------------------------ O'QITISH QISMI
def load_tb(tb_dir):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        return None
    files = sorted(glob.glob(os.path.join(tb_dir, "**", "events.out.tfevents.*"), recursive=True))
    series = {"loss": {}, "lr": {}}
    walls = []
    for f in files:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        for tag in series:
            if tag in ea.Tags().get("scalars", []):
                for e in ea.Scalars(tag):
                    series[tag][e.step] = e.value      # qayta ishga tushirishda oxirgi qiymat qoladi
                    if tag == "loss":
                        walls.append(e.wall_time)
    if not series["loss"]:
        return None
    walls.sort()
    gaps = np.diff(walls) if len(walls) > 1 else np.array([0.0])
    train_hours = float(gaps[gaps < 600].sum() / 3600)      # 10 daqiqadan uzun to'xtashlar hisobga olinmaydi
    return series, train_hours


def train_part(a, out, tab, log, eval_updates=()):
    res = load_tb(os.path.expanduser(a.tb)) if a.tb else None
    if res is None:
        log(f"[train] TensorBoard loglari topilmadi ({a.tb}) — fig10 o'tkazildi")
        return {}
    series, train_hours = res
    steps = np.array(sorted(series["loss"]))
    loss = np.array([series["loss"][s] for s in steps])
    sm = ema_smooth(loss, a.smooth)
    setup()
    fig, axs = plt.subplots(1, 2, layout="constrained", figsize=(DOUBLE, 2.0), gridspec_kw={"width_ratios": [2.2, 1]})
    k = max(1, len(steps) // 20000)
    axs[0].plot(steps[::k], loss[::k], color=C["light"], linewidth=0.4, label=L["raw"], rasterized=True)
    axs[0].plot(steps, sm, color=C["blue"], linewidth=1.2, label=f"{L['smoothed']} ({a.smooth})")
    lo, hi = np.percentile(loss, 1), np.percentile(loss, 99)
    axs[0].set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    for u in eval_updates:
        if u and steps[0] <= u <= steps[-1]:
            axs[0].axvline(u, color=C["gray"], linewidth=0.5, linestyle=":")
    axs[0].set_xlabel(L["updates"])
    axs[0].set_ylabel(L["loss"])
    axs[0].xaxis.set_major_formatter(KFMT)
    axs[0].legend(loc="upper right")
    if series["lr"]:
        ls = np.array(sorted(series["lr"]))
        lrv = np.array([series["lr"][s] for s in ls])
        expo = int(math.floor(math.log10(lrv.max()))) if lrv.max() > 0 else 0
        axs[1].plot(ls, lrv / 10 ** expo, color=C["orange"], linewidth=1.2)
        axs[1].set_ylabel(f"{L['lr']} (×10$^{{{expo}}}$)")
    axs[1].set_xlabel(L["updates"])
    axs[1].xaxis.set_major_formatter(KFMT)
    for ax, t in zip(axs, "ab"):
        ax.set_title(f"({t})", loc="left", fontweight="bold")
    save(fig, out, "fig10_training_curves")

    cfg = {}
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path, encoding="utf-8"))
    rows = [[k2, v] for k2, v in cfg.items()]
    rows += [["Total updates", f"{int(steps[-1]):,}"],
             ["Training time (GPU wall-clock, h)", f"{train_hours:.1f}"],
             ["Final loss (smoothed)", f"{sm[-1]:.3f}"]]
    write_table(rows, ["Setting", "Value"], tab, "table_training", "Fine-tuning configuration")
    return {"updates": int(steps[-1]), "train_hours": round(train_hours, 1)}


# ------------------------------------------------------------------ BAHOLASH QISMI
def eval_part(a, out, tab, log):
    summ_path = os.path.join(a.eval, "summary.csv")
    if not os.path.exists(summ_path):
        log(f"[eval] {summ_path} yo'q — avval paper/evaluate.py ni ishga tushiring; fig11–12 o'tkazildi")
        return {}
    rows = list(csv.DictReader(open(summ_path, encoding="utf-8")))

    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float("nan")
    gt = next((r for r in rows if r["checkpoint"] == "ground_truth"), None)
    ck = sorted([r for r in rows if r["checkpoint"] != "ground_truth"], key=lambda r: f(r["update"]))
    # Kategorik o'q: asos model alohida nuqta, fine-tuning checkpoint'lari chiziq bilan.
    # (0 va 200k orasida checkpoint yo'q — ularni chiziq bilan ulash yolg'on trend ko'rsatardi.)
    xs = np.arange(len(ck))
    labels = [("PT" if r["checkpoint"] == "pretrained" else f"{f(r['update']) / 1000:g}k") for r in ck]
    ft = np.array([r["checkpoint"] != "pretrained" for r in ck])

    def series(ax, key, color, marker, label=None):
        y = np.array([f(r[key]) for r in ck])
        ax.plot(xs[ft], y[ft], marker=marker, ms=3.5, color=color, label=label)
        ax.plot(xs[~ft], y[~ft], marker=marker, ms=4, color=color, linestyle="none", markerfacecolor="white")

    setup()
    fig, axs = plt.subplots(1, 3, layout="constrained", figsize=(DOUBLE, 1.95))
    series(axs[0], "cer", C["blue"], "o", "CER")
    series(axs[0], "wer", C["orange"], "s", "WER")
    if gt:
        axs[0].axhline(f(gt["cer"]), color=C["blue"], linestyle="--", linewidth=0.8)
        axs[0].axhline(f(gt["wer"]), color=C["orange"], linestyle="--", linewidth=0.8)
        axs[0].plot([], [], color=C["gray"], linestyle="--", linewidth=0.8, label=L["gt"])
    axs[0].set_ylabel("%")
    axs[0].set_yscale("log")
    axs[0].legend(loc="upper right")
    series(axs[1], "sim_mean", C["green"], "o")
    if gt and not math.isnan(f(gt["sim_mean"])):
        axs[1].axhline(f(gt["sim_mean"]), color=C["green"], linestyle="--", linewidth=0.8)
    axs[1].set_ylabel(L["sim"])
    have_mos = any(not math.isnan(f(r.get("utmos_mean"))) for r in ck)
    if have_mos:
        series(axs[2], "utmos_mean", C["purple"], "o")
        if gt and not math.isnan(f(gt.get("utmos_mean"))):
            axs[2].axhline(f(gt["utmos_mean"]), color=C["purple"], linestyle="--", linewidth=0.8)
        axs[2].set_ylabel(L["utmos"])
    else:
        axs[2].axis("off")
    for ax, t in zip(axs, "abc"):
        if ax.axison:
            ax.set_xticks(xs, labels)
            ax.set_xlim(-0.5, len(xs) - 0.5)
            ax.set_xlabel(L["updates"])
            ax.set_title(f"({t})", loc="left", fontweight="bold")
    save(fig, out, "fig11_eval_vs_updates")

    trow = []
    for r in ([gt] if gt else []) + ck:
        name = L["gt"] if r["checkpoint"] == "ground_truth" else (
            L["baseline"] if r["checkpoint"] == "pretrained" else f"{int(f(r['update'])):,} upd.")
        trow.append([name, f"{f(r['cer']):.2f}", f"{f(r['wer']):.2f}",
                     f"{f(r['sim_mean']):.3f} ± {f(r['sim_std']):.3f}",
                     "–" if math.isnan(f(r.get("utmos_mean"))) else f"{f(r['utmos_mean']):.2f} ± {f(r['utmos_std']):.2f}",
                     "–" if math.isnan(f(r.get("rtf"))) else f"{f(r['rtf']):.3f}"])
    write_table(trow, ["System", "CER (%)", "WER (%)", "SIM", "UTMOS", "RTF"], tab, "table_eval",
                f"Objective evaluation on {ck[0]['n'] if ck else '?'} held-out utterances")

    # --- mel-spektrogramma: asl yozuv, asos model, yakuniy model
    per = list(csv.DictReader(open(os.path.join(a.eval, "per_utt.csv"), encoding="utf-8"))) \
        if os.path.exists(os.path.join(a.eval, "per_utt.csv")) else []
    final = ck[-1]["checkpoint"] if ck else None
    fin_rows = [r for r in per if r["checkpoint"] == final and os.path.exists(r.get("gen_path", ""))]
    if fin_rows:
        try:
            import librosa
        except ImportError:
            log("[eval] librosa yo'q — fig12 o'tkazildi")
            return {}
        fin_rows.sort(key=lambda r: f(r["cer"]))
        pick = fin_rows[len(fin_rows) // 2]                  # mediana CER — "o'rtacha" misol
        base = next((r for r in per if r["checkpoint"] == "pretrained" and r["utt_id"] == pick["utt_id"]), None)
        panels = [(L["rec"], pick["gt_path"])]
        if base and os.path.exists(base.get("gen_path", "")):
            panels.append((L["baseline"], base["gen_path"]))
        panels.append((f"{L['synth']} ({int(f(ck[-1]['update'])):,} upd.)", pick["gen_path"]))
        setup()
        fig, axs = plt.subplots(len(panels), 1, layout="constrained", figsize=(DOUBLE, 1.15 * len(panels) + 0.3), sharex=True)
        axs = np.atleast_1d(axs)
        tmax = 0
        for ax, (title, path) in zip(axs, panels):
            y, sr = librosa.load(path, sr=24000)
            m = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=100, fmax=12000)
            db = librosa.power_to_db(m, ref=np.max, top_db=80)
            t = len(y) / sr
            tmax = max(tmax, t)
            im = ax.imshow(db, origin="lower", aspect="auto", extent=[0, t, 0, 100], cmap="magma", vmin=-80, vmax=0)
            ax.set_ylabel("Mel bin")
            ax.text(0.005, 0.96, title, transform=ax.transAxes, ha="left", va="top", fontsize=6.8, color="white",
                    bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=1.5))
            ax.grid(False)
        axs[-1].set_xlabel(L["time_s"])
        axs[-1].set_xlim(0, tmax)
        fig.colorbar(im, ax=axs, fraction=0.025, pad=0.01, label="dB", aspect=40)
        save(fig, out, "fig12_mel_comparison")
        with open(os.path.join(tab, "fig12_text.txt"), "w", encoding="utf-8") as fh:
            fh.write(pick["text"] + "\n")
    return {}


# ------------------------------------------------------------------ main
def main(argv=None):
    global L
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all", help="data,train,eval,diagrams yoki all")
    ap.add_argument("--work", default="work")
    ap.add_argument("--raw", default=None, help="asl wav papkasi (standart: <work>/raw/feruzaspeech)")
    ap.add_argument("--tb", default="~/F5-TTS/runs/F5TTS_v1_Base")
    ap.add_argument("--eval", default="paper/eval")
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--lang", choices=["en", "uz"], default="en")
    ap.add_argument("--smooth", type=float, default=0.995)
    ap.add_argument("--clip-sample", type=int, default=3000, help="clipping tahlili uchun nechta fayl")
    a = ap.parse_args(argv)
    L = LABELS[a.lang]
    a.raw = a.raw or os.path.join(a.work, "raw", "feruzaspeech")
    parts = {"data", "train", "eval", "diagrams"} if a.part == "all" else set(a.part.split(","))
    tab = os.path.join(a.out, "tables")
    os.makedirs(tab, exist_ok=True)
    log = print
    st = {}
    if "data" in parts:
        st.update(data_part(a, a.out, tab, log))
    eval_updates = []
    sp = os.path.join(a.eval, "summary.csv")
    if os.path.exists(sp):
        eval_updates = [float(r["update"]) for r in csv.DictReader(open(sp, encoding="utf-8"))
                        if r["checkpoint"] not in ("ground_truth",) and r["update"] not in ("", "nan")]
    if "train" in parts:
        st.update(train_part(a, a.out, tab, log, eval_updates))
    if "eval" in parts:
        eval_part(a, a.out, tab, log)
    if "diagrams" in parts or "data" in parts or "train" in parts:
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_config.json")
        cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
        diagrams.data_pipeline(a.out, st)
        diagrams.training_inference(a.out, {"updates": st.get("updates"), "hours": st.get("h_selected", 30),
                                            "gpu": cfg.get("GPU", "1 GPU"),
                                            "batch_frames": cfg.get("Batch size (mel frames)", 13800),
                                            "lr": cfg.get("Learning rate", "1e-5")})
    json.dump(st, open(os.path.join(a.out, "summary_stats.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Tayyor: {a.out}/ (PDF + PNG), jadvallar: {tab}/ (CSV + LaTeX)")


if __name__ == "__main__":
    main()
