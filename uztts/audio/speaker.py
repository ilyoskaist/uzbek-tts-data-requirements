"""Diktor (speaker) tekshiruvi: bitta ovozni ajratib olish."""
from __future__ import annotations

import numpy as np

_enc = None


def embed(path: str) -> np.ndarray:
    """Resemblyzer d-vector (256). `pip install resemblyzer`."""
    global _enc
    from resemblyzer import VoiceEncoder, preprocess_wav  # lazy
    if _enc is None:
        _enc = VoiceEncoder(verbose=False)
    wav = preprocess_wav(path)
    return _enc.embed_utterance(wav)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def centroid(embs: list[np.ndarray]) -> np.ndarray:
    m = np.median(np.stack(embs), axis=0)
    return m / (np.linalg.norm(m) + 1e-9)


def dominant_cluster(embs: list[np.ndarray], threshold: float = 0.75) -> tuple[np.ndarray, list[int]]:
    """Eng ko'p kliplarni o'z ichiga olgan ovoz klasteri markazini va a'zolar indeksini qaytaradi.

    Oddiy iterativ usul: tasodifiy markazdan boshlab, o'xshashlari bilan markazni yangilaymiz;
    bir nechta boshlang'ich nuqta sinab, eng katta klaster olinadi. sklearn talab qilmaydi.
    """
    X = np.stack(embs)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    best_members: list[int] = []
    best_c = X[0]
    rng = np.random.default_rng(0)
    starts = rng.choice(len(X), size=min(10, len(X)), replace=False)
    for s in starts:
        c = X[s]
        for _ in range(5):
            sims = X @ c
            members = np.where(sims >= threshold)[0]
            if len(members) == 0:
                break
            c = X[members].mean(axis=0)
            c /= np.linalg.norm(c) + 1e-9
        sims = X @ c
        members = list(np.where(sims >= threshold)[0])
        if len(members) > len(best_members):
            best_members, best_c = members, c
    return best_c, [int(i) for i in best_members]


def similarity_to(ref: np.ndarray, embs: list[np.ndarray]) -> list[float]:
    return [cosine(ref, e) for e in embs]
