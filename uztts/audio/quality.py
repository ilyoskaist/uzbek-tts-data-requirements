"""Klip sifat ko'rsatkichlari: SNR, klipping, sukut ulushi, davomiylik."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .vad import energy_vad


@dataclass
class Quality:
    duration_s: float
    snr_db: float
    clipping_ratio: float
    speech_ratio: float
    rms_db: float
    leading_silence_s: float
    trailing_silence_s: float

    def to_dict(self):
        return asdict(self)


def clipping_ratio(audio: np.ndarray, min_run: int = 3) -> float:
    """Haqiqiy clipping ulushi: cho'qqi qiymatida >= min_run ketma-ket "tekis" namunalar.

    Baland, lekin buzilmagan (limiter/normalizatsiya qilingan) yozuvda cho'qqilar yakka bo'ladi
    va bu ko'rsatkich ~0. Oddiy |x| >= 0.99 sanash bunday yozuvlarni noto'g'ri rad etardi.
    """
    if audio.size < min_run:
        return 0.0
    a = np.abs(audio)
    peak = float(a.max())
    if peak < 0.95:
        return 0.0
    near = a >= peak - 2.0 / 32768
    run = near[: len(near) - min_run + 1].copy()
    for k in range(1, min_run):
        run &= near[k: len(near) - min_run + 1 + k]
    flat = np.zeros_like(near)
    for k in range(min_run):
        flat[k: len(near) - min_run + 1 + k] |= run
    return float(flat.mean())


def measure(audio: np.ndarray, sr: int) -> Quality:
    dur = len(audio) / sr
    if dur == 0:
        return Quality(0, -99, 1, 0, -99, 0, 0)
    segs = energy_vad(audio, sr)
    mask = np.zeros(len(audio), dtype=bool)
    for s, e in segs:
        mask[int(s * sr):int(e * sr)] = True
    speech = audio[mask]
    noise = audio[~mask]
    p_speech = float((speech ** 2).mean()) if speech.size else 1e-12
    p_noise = float((noise ** 2).mean()) if noise.size > sr * 0.1 else 1e-7  # sukut yo'q bo'lsa taxminiy
    snr = 10 * np.log10(p_speech / max(p_noise, 1e-12))
    clipping = clipping_ratio(audio)
    rms_db = 10 * np.log10(float((audio ** 2).mean()) + 1e-12)
    lead = segs[0][0] if segs else dur
    trail = dur - segs[-1][1] if segs else dur
    return Quality(round(dur, 3), round(float(snr), 2), round(clipping, 5), round(float(mask.mean()), 3),
                   round(float(rms_db), 2), round(lead, 3), round(trail, 3))


def trim_silence(audio: np.ndarray, sr: int, pad_s: float = 0.15) -> np.ndarray:
    segs = energy_vad(audio, sr)
    if not segs:
        return audio
    s = max(0, int((segs[0][0] - pad_s) * sr))
    e = min(len(audio), int((segs[-1][1] + pad_s) * sr))
    return audio[s:e]
