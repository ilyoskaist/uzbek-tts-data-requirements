"""Avtomatik transkripsiya (faster-whisper, o'zbek tili)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_model_cache: dict[str, Any] = {}


@dataclass
class Word:
    text: str
    start: float
    end: float
    score: float = 1.0


@dataclass
class Transcript:
    text: str
    words: list[Word] = field(default_factory=list)
    language: str = "uz"
    language_prob: float = 1.0


def load_model(size: str = "large-v3", device: str = "auto", compute_type: str = "auto"):
    key = f"{size}:{device}:{compute_type}"
    if key not in _model_cache:
        from faster_whisper import WhisperModel  # lazy
        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        _model_cache[key] = WhisperModel(size, device=device, compute_type=compute_type)
    return _model_cache[key]


def transcribe(path: str, model_size: str = "large-v3", word_timestamps: bool = True,
               start_s: float | None = None, end_s: float | None = None) -> Transcript:
    model = load_model(model_size)
    audio_arg: Any = path
    if start_s is not None or end_s is not None:
        from .io import read
        audio, sr = read(path, start_s, end_s)
        if sr != 16000:
            import numpy as np
            idx = np.linspace(0, len(audio) - 1, int(len(audio) * 16000 / sr)).astype(int)
            audio = audio[idx]
        audio_arg = audio
    segments, info = model.transcribe(audio_arg, language="uz", beam_size=5, vad_filter=True,
                                      word_timestamps=word_timestamps, condition_on_previous_text=False)
    words: list[Word] = []
    texts: list[str] = []
    offset = start_s or 0.0
    for seg in segments:
        texts.append(seg.text.strip())
        for w in (seg.words or []):
            words.append(Word(w.word.strip(), w.start + offset, w.end + offset, w.probability))
    return Transcript(" ".join(texts), words, info.language, info.language_probability)
