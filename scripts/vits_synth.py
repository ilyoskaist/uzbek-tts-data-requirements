"""O'qitilgan VITS modeli bilan sintez (vitsenv muhitida).

  python scripts/vits_synth.py --run-dir ~/vits_runs/vits_uzbek_feruza-<sana> \
      --text "2025-yil 5-mart kuni soat 9 da yig'ilish bo'ladi." --out test.wav
  python scripts/vits_synth.py --run-dir ... --file matn.txt --out uzun.wav
  python scripts/vits_synth.py --run-dir ... --demo --out demo/        # 6 ta sinov gapi, alohida fayllar

  --checkpoint last        oxirgi checkpoint_N.pth (standart); yoki 200000, yoki best_model.pth yo'li
  --speed 0.9              sekinroq (1.0 dan kichik) yoki tezroq (1.0 dan katta)
  --pause 0.35             gaplar orasidagi sukut, soniya (yangi alifboli modelda: vergul ~0.2, nuqta ~0.4 shu nisbatda)
  --lexicon lug'at.tsv     qo'shimcha talaffuzlar (brendlar, xorijiy so'zlar): so'z<TAB>talaffuz

Matn avtomatik tayyorlanadi: sonlar so'zga, oʻ/gʻ -> o'/g', kichik harf.
Uzun matn gaplarga bo'linib, har biri alohida sintez qilinadi va oralariga sukut qo'yiladi.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.export_f5 import TEST_SENTENCES, f5_text  # noqa: E402
from scripts.export_vits import vits_text  # noqa: E402
from uztts.text.normalize import normalize_text, split_sentences  # noqa: E402

DEMO = TEST_SENTENCES + ["Har bir inson o'z ona tilini bilishi va uni asrab-avaylashi kerak."]


def find_checkpoint(run_dir, which):
    if os.path.isfile(os.path.expanduser(which)):
        return os.path.expanduser(which)
    found = {}
    for p in glob.glob(os.path.join(run_dir, "checkpoint_*.pth")):
        m = re.match(r"checkpoint_(\d+)\.pth$", os.path.basename(p))
        if m:
            found[int(m.group(1))] = p
    if not found:
        sys.exit(f"{run_dir} da checkpoint_*.pth topilmadi")
    if which == "last":
        return found[max(found)]
    if which.isdigit() and int(which) in found:
        return found[int(which)]
    sys.exit(f"checkpoint {which} topilmadi; bor qadamlar: {sorted(found)}")


VOCAB = None   # modelning belgilar lug'ati (main() da config'dan o'qiladi)


LEXICON = None   # --lexicon: qo'shimcha talaffuz lug'ati


def prepare(raw, pause=0.35):
    """Matn -> [(model kirishi, keyingi pauza)].

    Lug'atda yangi alifbo harflari (ö ğ ş ç) bo'lsa: og'zaki normalizator (uztts.text.spoken) — telefon, pul, sana,
    vaqt, qisqartmalar; matn tinish belgilaridagi iboralarga bo'linadi va pauza belgiga qarab qo'yiladi.
    Aks holda (eski alifboli modellar): eski normallashtirish, gaplar orasida --pause."""
    if VOCAB and any(c in VOCAB for c in "öğşç"):
        try:
            from uztts.text.spoken import to_spoken
        except ImportError:
            to_spoken = None
        if to_spoken is not None:
            out = []
            for p in to_spoken(raw, LEXICON):
                t = " ".join("".join(c for c in p.text if c in VOCAB or c == " ").split())
                if t:
                    out.append((t, p.pause * pause / 0.35))
            return out
        import re
        from uztts.text.alphabet import to_new_latin
        out = []
        for t in (vits_text(f5_text(s)) for s in split_sentences(normalize_text(raw))):
            t = re.sub(r"[-–—]", " ", to_new_latin(t).lower())
            t = " ".join("".join(c for c in t if c in VOCAB or c == " ").split())
            if t:
                out.append((t, pause))
        return out
    return [(vits_text(f5_text(s)), pause) for s in split_sentences(normalize_text(raw))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="train_vits.py yaratgan papka")
    ap.add_argument("--checkpoint", default="last")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--file")
    g.add_argument("--demo", action="store_true", help="sinov gaplarini alohida fayllarga yozadi (--out papka)")
    ap.add_argument("--out", default="out.wav")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--pause", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--lexicon", help="talaffuz lug'ati: har qatorda so'z<TAB>talaffuz (yangi alifboli modellar)")
    ap.add_argument("--noise-scale-dp", type=float, default=0.0,
                    help="davomiylik shovqini σdp (0 — barqaror, maqoladagi asosiy sozlama; 0.8 — o'qitish config'idagi)")
    a = ap.parse_args(argv)

    import numpy as np
    import torch
    from TTS.utils.synthesizer import Synthesizer

    run_dir = os.path.expanduser(a.run_dir)
    ckpt = find_checkpoint(run_dir, a.checkpoint)
    print(f"[synth] checkpoint: {ckpt}")
    syn = Synthesizer(tts_checkpoint=ckpt, tts_config_path=os.path.join(run_dir, "config.json"),
                      use_cuda=torch.cuda.is_available())
    syn.tts_model.length_scale = 1.0 / a.speed
    syn.tts_model.inference_noise_scale_dp = a.noise_scale_dp
    # coqui to'lqinni birinchi >= 0,8 s pauzada kesadi (do_trim_silence) — gapning qolgan qismi yo'qolardi
    try:
        syn.tts_config.audio.do_trim_silence = False
    except AttributeError:
        syn.tts_config.audio["do_trim_silence"] = False
    sr = syn.output_sample_rate
    global VOCAB, LEXICON
    if a.lexicon:
        from uztts.text.spoken import load_lexicon
        LEXICON = load_lexicon(a.lexicon)
    ch = syn.tts_config.characters
    VOCAB = set(ch.characters or "") | set(ch.punctuations or "")
    print(f"[synth] lug'at: {''.join(sorted(VOCAB))!r}")

    def say(phrases):
        parts = []
        for i, (s, pause) in enumerate(phrases):
            torch.manual_seed(a.seed + i)
            w = np.asarray(syn.tts(s, split_sentences=False), dtype=np.float32)
            parts.append(w[:-10000] if len(w) > 10000 else w)      # coqui qo'shgan 10 000 namunali sukunat
            parts.append(np.zeros(int(pause * sr), dtype=np.float32))
        return np.concatenate(parts[:-1]) if parts else np.zeros(0, dtype=np.float32)

    if a.demo:
        os.makedirs(a.out, exist_ok=True)
        for i, raw in enumerate(DEMO, 1):
            path = os.path.join(a.out, f"{i:02d}.wav")
            syn.save_wav(say(prepare(raw, a.pause)), path)
            print(f"[synth] {path}: {raw}")
        return
    raw = open(a.file, encoding="utf-8").read() if a.file else a.text
    sentences = prepare(raw, a.pause)
    print(f"[synth] {len(sentences)} ibora: {' | '.join(s for s, _ in sentences)[:400]}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    syn.save_wav(say(sentences), a.out)
    print(f"[synth] saqlandi: {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
