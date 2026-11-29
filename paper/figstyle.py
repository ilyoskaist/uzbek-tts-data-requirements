"""Maqola uchun yagona grafik uslubi: o'lchamlar, ranglar, shriftlar, saqlash."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe–Ito: rang ko'rmaslikka chidamli palitra
C = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
    "sky": "#56B4E9", "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000",
    "gray": "#7F7F7F", "light": "#D9D9D9",
}
SINGLE = 3.5      # dyuym — bir ustunli maqola kengligi (IEEE/Interspeech)
DOUBLE = 7.16     # dyuym — ikki ustunli kenglik


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",   # kirill va ʻ ʼ belgilarni ham qo'llaydi
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.grid": True,
        "grid.color": "#E5E5E5",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,              # konferensiyalar talab qiladigan TrueType shrift
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save(fig, out_dir: str, name: str, formats=("pdf", "png")) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for ext in formats:
        p = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(p, dpi=300 if ext == "png" else None)
        paths.append(p)
    plt.close(fig)
    return paths


# Matnlar: ingliz (standart) va o'zbek
LABELS = {
    "en": {
        "hours": "Hours", "clips": "Clips", "count": "Count", "duration_s": "Duration (s)",
        "chars": "Characters per utterance", "rate": "Speaking rate (characters/s)",
        "source": "Source corpus", "selected": "Selected (TTS set)", "cutoff": "20 s limit",
        "funnel_title": "Data selection funnel", "reasons": "Rejection reason",
        "freq": "Relative frequency (%)", "grapheme": "Grapheme",
        "peak": "Peak amplitude |x|max", "old_metric": "Share of samples with |x| ≥ 0.99",
        "new_metric": "Flat-top clipping ratio", "threshold": "Threshold 0.1%",
        "snr": "Estimated SNR (dB)", "updates": "Training updates", "loss": "Training loss",
        "lr": "Learning rate", "smoothed": "EMA-smoothed", "raw": "Per-update",
        "cer": "CER (%)", "wer": "WER (%)", "sim": "Speaker similarity (cosine)",
        "gt": "Ground truth", "baseline": "Pre-trained (no fine-tuning)", "utmos": "UTMOS",
        "time_s": "Time (s)", "freq_hz": "Frequency (Hz)", "rec": "Recording", "synth": "Synthesized",
        "files_rejected": "would be rejected", "stage": "Stage",
        "f_all": "All source\nutterances", "f_short": "≤ 20 s", "f_pass": "Passed\nquality filters",
        "f_sel": "Selected\nTTS set", "median": "median", "not_selected": "Not selected",
    },
    "uz": {
        "hours": "Soat", "clips": "Kliplar", "count": "Soni", "duration_s": "Davomiylik (s)",
        "chars": "Gapdagi belgilar soni", "rate": "Nutq tezligi (belgi/s)",
        "source": "Manba korpus", "selected": "Tanlangan (TTS to'plami)", "cutoff": "20 s chegara",
        "funnel_title": "Ma'lumot tanlash bosqichlari", "reasons": "Rad etish sababi",
        "freq": "Nisbiy chastota (%)", "grapheme": "Grafema",
        "peak": "Cho'qqi amplituda |x|max", "old_metric": "|x| ≥ 0.99 namunalar ulushi",
        "new_metric": "Tekis cho'qqi (clipping) ulushi", "threshold": "Chegara 0,1%",
        "snr": "Taxminiy SNR (dB)", "updates": "O'qitish qadamlari", "loss": "O'qitish xatoligi (loss)",
        "lr": "O'rganish tezligi", "smoothed": "Silliqlangan (EMA)", "raw": "Har qadam",
        "cer": "CER (%)", "wer": "WER (%)", "sim": "Diktor o'xshashligi (kosinus)",
        "gt": "Asl yozuv", "baseline": "Asos model (fine-tuningsiz)", "utmos": "UTMOS",
        "time_s": "Vaqt (s)", "freq_hz": "Chastota (Hz)", "rec": "Asl yozuv", "synth": "Sintez",
        "files_rejected": "rad etilardi", "stage": "Bosqich",
        "f_all": "Barcha manba\nkliplari", "f_short": "≤ 20 s", "f_pass": "Sifat filtridan\no'tgan",
        "f_sel": "Tanlangan\nTTS to'plami", "median": "mediana", "not_selected": "Tanlanmagan",
    },
}
