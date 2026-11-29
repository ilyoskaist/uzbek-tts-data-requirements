"""Oflayn end-to-end: sintetik audio + sidecar matn -> LJSpeech; uzun audio yo'li ASR mock bilan."""
import os

import numpy as np
import soundfile as sf

from uztts.audio.align import AlignedWord
from uztts.audio.asr import Transcript, Word
from uztts.pipeline.build import BuildConfig, build, process_item
from uztts.pipeline.ingest import ingest
from uztts.pipeline.segment import segment_by_sentences
from uztts.pipeline.state import Workspace
from uztts.sources.registry import Source, SourceType


def _tone(dur, sr=24000, f=200.0, seed=0):
    t = np.arange(int(dur * sr)) / sr
    rng = np.random.default_rng(seed)
    sig = 0.3 * np.sin(2 * np.pi * f * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))
    return (sig + rng.normal(0, 0.001, len(t))).astype("float32")


def test_segmenter():
    words = []
    t = 0.0
    sent = "Bu birinchi gap. Bu esa ikkinchi gap bo'ladi. Uchinchi gap ham bor! To'rtinchi."
    for w in sent.split():
        words.append(AlignedWord(w, t, t + 0.4, 0.9))
        t += 0.5
    segs = segment_by_sentences(words, min_dur=0.5, max_dur=4.0, target_dur=2.5)
    assert all(s.duration <= 4.5 for s in segs)
    assert " ".join(s.text for s in segs) == sent


def test_clip_source_end_to_end(tmp_path):
    src_dir = tmp_path / "clips"
    src_dir.mkdir()
    sents = ["Salom dunyo, bu sinov.", "Ikkinchi klip matni 2024-yil.", "Uchinchi klip juda yaxshi."]
    for i, s in enumerate(sents):
        sf.write(str(src_dir / f"c{i}.wav"), _tone(3.0 + i, seed=i), 24000)
        (src_dir / f"c{i}.txt").write_text(s, encoding="utf-8")
    ws = Workspace(str(tmp_path / "work"))
    src = Source(id="loc", type=SourceType.LOCAL, url=str(src_dir))
    ws.add_source(src)
    items = ingest(src, ws, log=lambda *_: None)
    assert len(items) == 3 and all(i["kind"] == "clip" for i in items)
    stats = build(ws, BuildConfig(speaker_check=False), log=lambda *_: None)
    assert stats["n_clips"] == 3
    meta = (tmp_path / "work/dataset/metadata.csv").read_text(encoding="utf-8").splitlines()
    assert len(meta) == 3 and "ikki ming yigirma toʻrtinchi" in meta[1]
    assert os.path.exists(tmp_path / "work/dataset/wavs/loc_c0.wav")
    assert ws.stats()["n_clips_kept"] == 3


def test_long_item_with_mocked_asr(tmp_path, monkeypatch):
    import uztts.audio.asr as asr_mod
    text = "Otabek bu kecha uxlamadi. U uzoq o'yladi va tong otguncha deraza oldida turdi. Kumush esa uyda edi."
    toks = text.split()
    words = [Word(w, i * 0.5, i * 0.5 + 0.4, 0.95) for i, w in enumerate(toks)]
    monkeypatch.setattr(asr_mod, "transcribe", lambda *a, **k: Transcript(text, words, "uz", 0.99))
    wav = tmp_path / "long.wav"
    sf.write(str(wav), _tone(len(toks) * 0.5 + 1), 24000)
    ws = Workspace(str(tmp_path / "work"))
    item = {"id": "s:long", "source_id": "s", "kind": "long", "wav": str(wav), "text": text, "text_kind": "book"}
    clips = process_item(item, ws, BuildConfig(aligner="whisper"), log=lambda *_: None)
    assert len(clips) >= 2
    assert " ".join(c["text"] for c in clips) == text
    assert all(c["align_score"] > 0.9 for c in clips)


def test_long_sidecar_uses_mms_without_whisper(tmp_path, monkeypatch):
    """Aniq matnli uzun klip: Whisper chaqirilmaydi, MMS so'zlari bo'yicha bo'linadi."""
    import uztts.audio.asr as asr_mod
    import uztts.pipeline.build as build_mod
    from uztts.audio.align import prepare_align_text

    def no_whisper(*a, **k):
        raise AssertionError("Whisper chaqirilmasligi kerak")
    monkeypatch.setattr(asr_mod, "transcribe", no_whisper)
    text = "Birinchi gap shu yerda tugaydi. Ikkinchi gap 20 iyul kuni boshlandi. Uchinchi gap ham bor."

    def fake_mms(wav, txt, **k):
        toks = prepare_align_text(txt).split()
        return [AlignedWord(w, i * 0.6, i * 0.6 + 0.5, 0.8) for i, w in enumerate(toks)]
    monkeypatch.setattr(build_mod, "forced_align", fake_mms)
    wav = tmp_path / "long.wav"
    sf.write(str(wav), _tone(14.0), 24000)
    ws = Workspace(str(tmp_path / "work"))
    item = {"id": "f:long", "source_id": "f", "kind": "long", "wav": str(wav), "text": text,
            "text_kind": "sidecar", "duration_s": 14.0}
    clips = process_item(item, ws, BuildConfig(max_dur=5.0, min_dur=1.0, target_dur=3.0), log=lambda *_: None)
    assert len(clips) >= 2
    joined = " ".join(c["text"] for c in clips)
    assert "yigirmanchi iyul" in joined and all(c["duration_s"] <= 6 for c in clips)
    # max_dur katta bo'lsa — butun klip bo'linmasdan olinadi
    clips2 = process_item({**item, "id": "f:long2"}, ws, BuildConfig(max_dur=20.0), log=lambda *_: None)
    assert len(clips2) == 1 and clips2[0]["text"] == text


def test_clipping_metric_separates_loud_from_clipped():
    from uztts.audio.quality import clipping_ratio
    sr = 24000
    t = np.arange(sr * 3) / sr
    f0 = 120 + 30 * np.sin(2 * np.pi * 0.5 * t)
    ph = 2 * np.cumsum(np.pi * f0 / sr)
    x = sum(np.sin(k * ph) / k for k in range(1, 25)) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 2 * t)))
    x = x / np.abs(x).max()                                                  # nutqqa o'xshash garmonikalar
    loud = (np.tanh(3 * x) / np.tanh(3) * 0.995).astype("float32")      # baland, buzilmagan
    clipped = np.clip(3 * x, -1, 1).astype("float32")                       # tekis kesilgan
    assert (np.abs(loud) >= 0.99).mean() > 0.001                            # eski usul adashardi
    assert clipping_ratio(loud) < 0.001
    assert clipping_ratio(clipped) > 0.1
