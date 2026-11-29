"""Nutq/sukunat aniqlash. Silero VAD bo'lsa undan, bo'lmasa energiya asosida."""
from __future__ import annotations

import numpy as np


def energy_vad(audio: np.ndarray, sr: int, frame_ms: int = 30, thresh_db: float = -40.0,
               min_speech_ms: int = 200, min_silence_ms: int = 300) -> list[tuple[float, float]]:
    """Oddiy energiya-VAD: [(start_s, end_s), ...]."""
    n = int(sr * frame_ms / 1000)
    if audio.size < n:
        return []
    frames = audio[: len(audio) // n * n].reshape(-1, n)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-12)
    ref = np.percentile(db, 95)
    speech = db > max(ref + thresh_db, -60)
    segs: list[tuple[float, float]] = []
    i = 0
    while i < len(speech):
        if speech[i]:
            j = i
            while j < len(speech) and (speech[j] or (j + 1 < len(speech) and speech[j + 1])):
                j += 1
            segs.append((i * frame_ms / 1000, j * frame_ms / 1000))
            i = j
        i += 1
    # qisqa sukutlarni birlashtirish, qisqa nutqni tashlash
    merged: list[list[float]] = []
    for s, e in segs:
        if merged and s - merged[-1][1] < min_silence_ms / 1000:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged if (e - s) * 1000 >= min_speech_ms]


def silero_vad(path: str, sr: int = 16000) -> list[tuple[float, float]] | None:
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad, read_audio
    except ImportError:
        return None
    model = load_silero_vad()
    wav = read_audio(path, sampling_rate=sr)
    ts = get_speech_timestamps(wav, model, sampling_rate=sr, return_seconds=True)
    return [(t["start"], t["end"]) for t in ts]


def speech_segments(path: str) -> list[tuple[float, float]]:
    segs = silero_vad(path)
    if segs is not None:
        return segs
    from .io import read
    audio, sr = read(path)
    return energy_vad(audio, sr)


def speech_ratio(audio: np.ndarray, sr: int) -> float:
    segs = energy_vad(audio, sr)
    total = len(audio) / sr
    return sum(e - s for s, e in segs) / total if total > 0 else 0.0
