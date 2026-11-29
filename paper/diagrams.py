"""Maqola uchun sxemalar: ma'lumot tayyorlash pipeline'i va F5-TTS fine-tuning/inference."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .figstyle import DOUBLE, save, setup

FILL = {"data": "#E3F0FA", "proc": "#F2F2F2", "out": "#E2F3EC", "model": "#FBEEDD", "eval": "#F6E6F0"}
EDGE = {"data": "#0072B2", "proc": "#7F7F7F", "out": "#009E73", "model": "#E69F00", "eval": "#CC79A7"}


def _box(ax, x, y, w, h, title, lines=(), kind="proc", title_size=6.8, line_size=5.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                linewidth=0.8, facecolor=FILL[kind], edgecolor=EDGE[kind]))
    ax.text(x + w / 2, y + h - 2.0, title, ha="center", va="top", fontsize=title_size, fontweight="bold")
    for i, line in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.4 - i * 3.4, line, ha="center", va="top", fontsize=line_size, color="#333333")
    return (x, y, w, h)


def _arrow(ax, p, q, rad=0.0, color="#555555"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=1.5, shrinkB=1.5))


def _r(b):  # o'ng o'rta
    return (b[0] + b[2] + 0.4, b[1] + b[3] / 2)


def _l(b):  # chap o'rta
    return (b[0] - 0.4, b[1] + b[3] / 2)


def _t(b):
    return (b[0] + b[2] / 2, b[1] + b[3] + 0.4)


def _b(b):
    return (b[0] + b[2] / 2, b[1] - 0.4)


def _fmt_int(n):
    return f"{n:,}".replace(",", " ") if n is not None else "?"


def data_pipeline(out_dir: str, s: dict | None = None, name="fig01_data_pipeline"):
    """s: n_source, h_source, n_selected, h_selected, n_rejected, max_dur, sr (ixtiyoriy)."""
    s = s or {}
    setup()
    fig, ax = plt.subplots(figsize=(DOUBLE, 1.75))
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 50)
    ax.axis("off")
    W, H = 44, 19
    xs = [1, 52, 103, 154]
    y1, y2 = 29, 2
    src = f"{_fmt_int(s.get('n_source'))} utt. · {s.get('h_source', '?')} h" if s.get("n_source") else "single speaker"
    b1 = _box(ax, xs[0], y1, W, H, "1. Source corpus", ["FeruzaSpeech, read speech", src,
                                                         "audio + Latin transcripts"], "data")
    b2 = _box(ax, xs[1], y1, W, H, "2. Audio processing",
              [f"resample → {s.get('sr', 24000) // 1000} kHz, mono, 16-bit", "peak normalisation (−3 dBFS)",
               "edge silence trimming"])
    b3 = _box(ax, xs[2], y1, W, H, "3. Text normalisation",
              ["Cyrillic → Latin script", "unified apostrophes (oʻ gʻ ʼ)",
               "numbers, dates, %, $ → words"])
    b4 = _box(ax, xs[3], y1, W, H, "4. Segmentation",
              [f"keep clips ≤ {s.get('max_dur', 20):g} s", "longer: MMS alignment",
               "→ sentence split (optional)"])
    b5 = _box(ax, xs[3], y2, W, H, "5. Quality filtering",
              ["SNR ≥ 20 dB, speech ≥ 35 %", "flat-top clipping ≤ 0.1 %",
               "4–30 chars/s, 5–300 chars"])
    b6 = _box(ax, xs[2], y2, W, H, "6. Selection",
              ["speaker check (optional)", "rank by SNR, alignment",
               f"select best {s.get('h_selected', 30)} h"])
    sel = f"{_fmt_int(s.get('n_selected'))} clips · {s.get('h_selected', '?')} h" if s.get("n_selected") else "LJSpeech layout"
    b7 = _box(ax, xs[1], y2, W, H, "7. TTS dataset", [sel, "wavs/ + metadata.csv", "train / validation split"], "out")
    b8 = _box(ax, xs[0], y2, W, H, "8. F5-TTS export", ["apostrophes → ', vocab check",
                                                        "held-out test + reference",
                                                        "Arrow dataset + durations"], "out")
    for a, b in ((b1, b2), (b2, b3), (b3, b4)):
        _arrow(ax, _r(a), _l(b))
    _arrow(ax, _b(b4), _t(b5))
    for a, b in ((b5, b6), (b6, b7), (b7, b8)):
        _arrow(ax, _l(a), _r(b))
    return save(fig, out_dir, name)


def training_inference(out_dir: str, s: dict | None = None, name="fig02_f5tts_finetuning"):
    """s: updates, batch_frames, lr, gpu, hours (ixtiyoriy)."""
    s = s or {}
    setup()
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.55))
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 72)
    ax.axis("off")
    ax.text(1, 71.5, "(a) Fine-tuning", fontsize=7, fontweight="bold", color="#333333", va="top")
    ax.text(1, 34.5, "(b) Inference and evaluation", fontsize=7, fontweight="bold", color="#333333", va="top")
    # (a)
    p = _box(ax, 1, 52, 46, 13, "Pre-trained model", ["F5TTS_v1_Base · Emilia ZH/EN"], "model")
    d = _box(ax, 1, 37.5, 46, 13, "Uzbek TTS set", [f"{s.get('hours', 30)} h, one speaker, 24 kHz"], "data")
    upd = f"{_fmt_int(s['updates'])} updates" if s.get("updates") else "updates: see training curve"
    ft = _box(ax, 60, 38, 76, 27, "Fine-tuning (flow matching)",
              ["DiT: 22 layers, 1024 dim, ≈336 M params",
               f"init. 1.25 M updates; vocab 2545; lr {s.get('lr', '1e-5')}",
               f"batch {_fmt_int(s.get('batch_frames', 13800))} mel frames, bf16, {s.get('gpu', '1 GPU')}",
               upd])
    m = _box(ax, 149, 43, 49, 17, "Fine-tuned model", ["EMA weights (≈1.3 GB)", "Uzbek, target voice"], "model")
    _arrow(ax, _r(p), (ft[0] - 0.4, ft[1] + ft[3] * 0.72))
    _arrow(ax, _r(d), (ft[0] - 0.4, ft[1] + ft[3] * 0.28))
    _arrow(ax, _r(ft), _l(m))
    # (b)
    r = _box(ax, 1, 14.5, 46, 13, "Reference prompt", ["6–9 s recording + transcript"], "data")
    t = _box(ax, 1, 0.5, 46, 13, "Target text", ["normalised, numbers → words"], "data")
    g = _box(ax, 60, 4, 40, 19, "F5-TTS sampling", ["Euler ODE, NFE 32", "CFG 2.0, sway −1"])
    v = _box(ax, 108, 4, 30, 19, "Vocoder", ["Vocos, 100-bin mel", "→ 24 kHz audio"])
    e = _box(ax, 149, 0.5, 49, 27, "Objective evaluation",
             ["Whisper-large-v3 → CER, WER", "WavLM-SV → speaker similarity", "UTMOS → naturalness proxy",
              "real-time factor (GPU)"], "eval")
    _arrow(ax, _r(r), (g[0] - 0.4, g[1] + g[3] * 0.72))
    _arrow(ax, _r(t), (g[0] - 0.4, g[1] + g[3] * 0.28))
    _arrow(ax, _r(g), _l(v))
    _arrow(ax, _r(v), _l(e))
    _arrow(ax, (m[0] + m[2] * 0.25, m[1] - 0.4), (g[0] + g[2] * 0.75, g[1] + g[3] + 0.4), rad=-0.12)
    return save(fig, out_dir, name)
