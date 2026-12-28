"""Mavjud baholash papkasidagi audiolarni qayta sintez qilmasdan boshqa ASR bilan baholash va SIM ni yagona usulda
hisoblash (TALLIP tuzatishi: 4-e'tiroz va SIM haqidagi kichik e'tiroz).

  python paper/rescore.py --eval-dir paper/eval_kotib --out paper/eval_rev/asr_mms1b/eval_kotib \
      --sim-ref work/f5/ref.wav [--checkpoints ground_truth,model_last]

ASR: standart facebook/mms-1b-all, adapter uzb-script_latin (CTC, ochko'z dekodlash). Bu model 2023 yil iyunida
e'lon qilingan — FeruzaSpeech (2024 yil mart) dan oldin, shuning uchun uni o'z ichiga olmaydi; o'qitish ma'lumotlari
MMS maqolasida hujjatlashtirilgan. Whisper modelini ham berish mumkin (--asr Kotib/uzbek_stt_v1).
SIM: barcha shartlar (asl yozuvlar ham) uchun bitta mos yozuv bilan — --sim-ref (F5 prompti, diktorning boshqa gapi).
Avvalgi "shu gapning asl yozuvi bilan" SIM `sim_sentence` ustunida saqlanadi. UTMOS, audio_s, synth_s ko'chiriladi.
Kirish per_utt.csv dagi gen_path/gt_path yo'llari PROJ ga nisbatan — skriptni PROJ dan ishga tushiring.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.evaluate import load_16k, summarize  # noqa: E402
from paper.metrics import error_counts  # noqa: E402

KEYS = ["checkpoint", "update", "utt_id", "text", "hyp", "cer", "wer", "sim", "sim_sentence", "utmos", "audio_s",
        "synth_s", "char_err", "char_len", "word_err", "word_len", "gt_path", "gen_path"]


class ASR:
    def __init__(self, model, lang, device):
        import torch
        self.torch, self.device = torch, device
        self.ctc = "mms-1b" in model or "wav2vec2" in model
        if self.ctc:
            from transformers import AutoProcessor, Wav2Vec2ForCTC
            self.proc = AutoProcessor.from_pretrained(model, target_lang=lang)
            self.model = Wav2Vec2ForCTC.from_pretrained(model, target_lang=lang, ignore_mismatched_sizes=True)
            self.proc.tokenizer.set_target_lang(lang)
            self.model.load_adapter(lang)
            self.model.to(device).eval()
        else:
            from transformers import pipeline
            self.pipe = pipeline("automatic-speech-recognition", model=model, torch_dtype=torch.float16, device=device)

    def __call__(self, y16):
        if not self.ctc:
            return self.pipe({"raw": y16, "sampling_rate": 16000},
                             generate_kwargs={"language": "uzbek", "task": "transcribe"})["text"].strip()
        with self.torch.no_grad():
            inp = self.proc(y16, sampling_rate=16000, return_tensors="pt").to(self.device)
            ids = self.model(**inp).logits.argmax(-1)[0]
        return self.proc.decode(ids).strip()


class SV:
    def __init__(self, device):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector
        self.torch, self.device = torch, device
        self.fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        self.sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()

    def __call__(self, y16):
        with self.torch.no_grad():
            inp = self.fe([y16], sampling_rate=16000, return_tensors="pt", padding=True).to(self.device)
            e = self.sv(**inp).embeddings
            return self.torch.nn.functional.normalize(e, dim=-1)[0].cpu().numpy()


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", required=True, help="per_utt.csv bor papka")
    ap.add_argument("--out", required=True)
    ap.add_argument("--asr", default="facebook/mms-1b-all")
    ap.add_argument("--lang", default="uzb-script_latin", help="MMS adapteri")
    ap.add_argument("--sim-ref", required=True, help="barcha shartlar uchun SIM mos yozuvi (F5 prompti)")
    ap.add_argument("--checkpoints", help="vergul bilan; standart: hammasi. Papkada yo'qlari e'tiborsiz qoldiriladi")
    a = ap.parse_args(argv)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(open(os.path.join(a.eval_dir, "per_utt.csv"), encoding="utf-8")))
    if a.checkpoints:
        want = {c.strip() for c in a.checkpoints.split(",")}
        rows = [r for r in rows if r["checkpoint"] in want]
    if not rows:
        sys.exit(f"{a.eval_dir}: tanlangan checkpoint yo'q")
    asr, sv = ASR(a.asr, a.lang, device), SV(device)
    ref_emb = sv(load_16k(a.sim_ref))
    os.makedirs(a.out, exist_ok=True)

    per, order = [], []
    for r in rows:
        y = load_16k(r["gen_path"])
        hyp = asr(y)
        e = error_counts(r["text"], hyp)
        per.append({**{k: r.get(k, "") for k in KEYS}, "hyp": hyp, **e,
                    "cer": 100 * e["char_err"] / max(1, e["char_len"]),
                    "wer": 100 * e["word_err"] / max(1, e["word_len"]),
                    "sim": float(np.dot(sv(y), ref_emb)), "sim_sentence": fnum(r.get("sim")),
                    "utmos": fnum(r.get("utmos")), "audio_s": fnum(r.get("audio_s")), "synth_s": fnum(r.get("synth_s"))})
        if r["checkpoint"] not in order:
            order.append(r["checkpoint"])
    summary = []
    for ck in order:
        rr = [p for p in per if p["checkpoint"] == ck]
        s = summarize(ck, rr[0]["update"], rr)
        s["sim_sentence_mean"] = round(float(np.nanmean([p["sim_sentence"] for p in rr])), 4)
        summary.append(s)
        print(f"[rescore] {ck}: CER {s['cer']:.2f}%  WER {s['wer']:.2f}%  SIM(prompt) {s['sim_mean']:.3f}")
    with open(os.path.join(a.out, "per_utt.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=KEYS, extrasaction="ignore")
        w.writeheader()
        w.writerows(per)
    with open(os.path.join(a.out, "summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(a.out, "SOURCE.txt"), "w", encoding="utf-8") as f:
        f.write(f"eval_dir={a.eval_dir}\nasr={a.asr} lang={a.lang}\nsim_ref={a.sim_ref}\n")
    print(f"[rescore] tayyor: {a.out}/summary.csv")


if __name__ == "__main__":
    main()
