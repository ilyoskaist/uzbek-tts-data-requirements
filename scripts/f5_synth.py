"""O'qitilgan o'zbek F5-TTS modeli bilan sintez (torchcodec bo'lmasa ham ishlaydi).

  python scripts/f5_synth.py --ckpt model.safetensors --vocab vocab.txt \
      --ref-wav ref.wav --ref-text ref.txt --text "2025-yil 5-mart kuni yig'ilish bo'ladi." --out test.wav
  python scripts/f5_synth.py ... --file matn.txt --out uzun.wav

Matn avtomatik tayyorlanadi: sonlar so'zga, oʻ/gʻ -> o'/g'.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.export_f5 import f5_text  # noqa: E402
from scripts.f5_compat import ensure_audio_loading  # noqa: E402
from uztts.text.normalize import normalize_text  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="model.safetensors yoki model_last.pt")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--ref-wav", required=True)
    ap.add_argument("--ref-text", required=True, help="fayl yoki matnning o'zi")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--file")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args(argv)

    ensure_audio_loading()
    from f5_tts.api import F5TTS  # torchaudio.load almashtirilgandan keyin import qilinadi

    raw = open(a.file, encoding="utf-8").read() if a.file else a.text
    gen = f5_text(normalize_text(raw))
    ref = open(a.ref_text, encoding="utf-8").read().strip() if os.path.exists(a.ref_text) else a.ref_text
    print(f"[synth] matn: {gen[:200]}")
    tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=a.ckpt, vocab_file=a.vocab)
    tts.infer(a.ref_wav, ref, gen, file_wave=a.out, nfe_step=a.nfe, speed=a.speed, seed=a.seed)
    print(f"[synth] saqlandi: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
