"""Meta MMS-TTS (o'zbekcha, kirill, 16 kHz) — mavjud yagona ochiq o'zbekcha TTS — ni F5/VITS bilan bir xil
test to'plamida baholash (tayyor holida, fine-tuning'siz).

vitsenv muhitida (transformers bor), serverda:

  python paper/evaluate_mms.py --test testset_200/test.csv --ref-wav work/f5/ref.wav \
      --asr Kotib/uzbek_stt_v1 --out paper/eval_mms_kotib [--device cpu] [--noise-scale-duration 0]

Matn: uztts normallashtiruvchisi (sonlar so'zda) -> lotin->kirill (uztts.text.cyrillic) -> kichik harf.
Model lug'atida yo'q belgilar birinchi ishga tushishda sanab chiqiladi va tashlab yuboriladi.
SIM asl yozuv bilan hisoblanadi, lekin MMS boshqa diktor ovozida gapiradi — bu ko'rsatkich faqat maʼlumot uchun.
Natija formati evaluate.py / evaluate_vits.py bilan bir xil (summary.csv, per_utt.csv, wavs/mms_uzb/).
"""
from __future__ import annotations

import argparse
import collections
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.evaluate import (Scorers, load_16k, read_test, score_generated, score_ground_truth,  # noqa: E402
                            summarize, write_results)
from uztts.text.cyrillic import latin_to_cyrillic  # noqa: E402
from uztts.text.normalize import normalize_text  # noqa: E402

MODEL_ID = "facebook/mms-tts-uzb-script_cyrillic"


def mms_text(text: str) -> str:
    return latin_to_cyrillic(normalize_text(text)).lower()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True)
    ap.add_argument("--ref-wav", required=True)
    ap.add_argument("--out", default="paper/eval_mms_kotib")
    ap.add_argument("--model", default=MODEL_ID, help="HF modeli yoki fine-tuning qilingan papka")
    ap.add_argument("--name", default="mms_uzb", help="natijadagi tizim nomi")
    ap.add_argument("--asr", default="Kotib/uzbek_stt_v1")
    ap.add_argument("--device", default=None, help="cuda yoki cpu (standart: bor bo'lsa cuda)")
    ap.add_argument("--noise-scale-duration", type=float, help="davomiylik shovqini (VITS σ_dp); standart: model sozlamasi")
    ap.add_argument("--max-utts", type=int)
    ap.add_argument("--synth-test", help="sintez kirishi boshqa faylda (alifbo varianti), audio_file|text")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-utmos", action="store_true")
    a = ap.parse_args(argv)

    import numpy as np
    import soundfile as sf
    import torch
    from transformers import VitsModel, VitsTokenizer, set_seed

    device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = VitsTokenizer.from_pretrained(a.model)
    model = VitsModel.from_pretrained(a.model).to(device).eval()
    if a.noise_scale_duration is not None:
        model.noise_scale_duration = a.noise_scale_duration
    sr = model.config.sampling_rate
    vocab = set(tok.get_vocab())

    test = read_test(a.test)
    if a.max_utts:
        test = test[: a.max_utts]
    synth = {r["utt_id"]: r["text"] for r in test}
    if a.synth_test:
        alt = {r["utt_id"]: r["text"] for r in read_test(a.synth_test)}
        synth = {u: alt[u] for u in synth}
    unknown = collections.Counter(c for r in test for c in mms_text(r["text"]) if c not in vocab and c != " ")
    print(f"[mms] {a.model}: {sr} Hz, lug'at {len(vocab)} belgi; misol: {mms_text(test[0]['text'])[:80]}")
    if unknown:
        print(f"[mms] DIQQAT: lug'atda yo'q belgilar (tashlanadi): {dict(unknown.most_common(20))}")

    os.makedirs(a.out, exist_ok=True)
    sc = Scorers(device, a.asr, not a.no_utmos)
    gt_rows = score_ground_truth(sc, test, sc.embed(load_16k(a.ref_wav)))
    per, summary = list(gt_rows), [summarize("ground_truth", "", gt_rows)]
    print(f"[mms] asl yozuv: CER {summary[-1]['cer']:.2f}%  WER {summary[-1]['wer']:.2f}%")

    wdir = os.path.join(a.out, "wavs", a.name)
    os.makedirs(wdir, exist_ok=True)
    with torch.no_grad():                                   # qizdirish: RTF'ga kirmaydi
        model(**tok(mms_text(test[0]["text"]), return_tensors="pt").to(device))
    rows = []
    for r in test:
        gen = os.path.join(wdir, r["utt_id"] + ".wav")
        synth_s = float("nan")
        if not os.path.exists(gen):
            inputs = tok(mms_text(synth[r["utt_id"]]), return_tensors="pt").to(device)
            set_seed(a.seed)
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                wav = model(**inputs).waveform[0].float().cpu().numpy()
            if device == "cuda":
                torch.cuda.synchronize()
            synth_s = time.time() - t0
            sf.write(gen, np.clip(wav, -1, 1), sr)
        rows.append(score_generated(sc, a.name, 0, r, gen, synth_s))
    per += rows
    summary.append(summarize(a.name, 0, rows))
    s = summary[-1]
    print(f"[mms] {a.name}: CER {s['cer']:.2f}%  WER {s['wer']:.2f}%  SIM {s['sim_mean']:.3f}  UTMOS {s['utmos_mean']}  "
          f"RTF {s['rtf']} ({device})")
    write_results(a.out, per, summary)


if __name__ == "__main__":
    main()
