"""Audio o'qish/yozish/resample (ffmpeg + soundfile)."""
from __future__ import annotations

import os
import subprocess

import numpy as np
import soundfile as sf


def to_wav(src: str, dst: str, sample_rate: int = 24000, loudnorm: bool = False) -> str:
    """Har qanday audio/video -> mono 16-bit WAV. ffmpeg kerak."""
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    af = ["-af", "loudnorm=I=-23:TP=-2:LRA=11"] if loudnorm else []
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-vn", "-ac", "1", "-ar", str(sample_rate),
           *af, "-sample_fmt", "s16", dst]
    subprocess.run(cmd, check=True)
    return dst


def read(path: str, start_s: float | None = None, end_s: float | None = None) -> tuple[np.ndarray, int]:
    info = sf.info(path)
    sr = info.samplerate
    start = int((start_s or 0) * sr)
    stop = int(end_s * sr) if end_s is not None else None
    audio, _ = sf.read(path, start=start, stop=stop, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def write(path: str, audio: np.ndarray, sr: int) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    audio = np.clip(audio, -1.0, 1.0)
    sf.write(path, audio, sr, subtype="PCM_16")


def duration(path: str) -> float:
    i = sf.info(path)
    return i.frames / i.samplerate


def peak_normalize(audio: np.ndarray, peak_db: float = -3.0) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak <= 1e-6:
        return audio
    target = 10 ** (peak_db / 20)
    return audio * (target / peak)
