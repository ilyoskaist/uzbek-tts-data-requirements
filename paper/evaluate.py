"""F5-TTS checkpoint'larini obyektiv baholash: CER/WER (Whisper), diktor o'xshashligi (WavLM-SV), UTMOS, RTF.

F5 muhitida (f5env), yangi kompyuterda ishga tushiring:

  python paper/evaluate.py \
      --ckpt-dir ~/F5-TTS/ckpts/uzbek_feruza \
      --vocab ~/F5-TTS/data/uzbek_feruza_pinyin/vocab.txt \
      --test work/f5/test.csv --ref-wav work/f5/ref.wav --ref-text work/f5/ref.txt \
      --out paper/eval

  --checkpoints all            pretrained + barcha model_N.pt + model_last.pt (standart)
  --checkpoints pretrained,last
  --max-utts 5                 tez sinov uchun
  --synth-test test_cyr_frontend.csv   sintez matni boshqa faylda (alifbo varianti); baholash --test matni bilan

Natija: paper/eval/summary.csv, per_utt.csv, wavs/<checkpoint>/<utt>.wav
Qayta ishga tushirilsa, sintez qilingan fayllar qayta ishlatiladi.
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.metrics import corpus_rates, error_counts  # noqa: E402


def read_test(path):
    base = os.path.dirname(os.path.abspath(path))
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f, None)
        for line in f:
            line = line.rstrip("\n")
            if "|" not in line:
                continue
            audio, text = line.split("|", 1)
            if not os.path.isabs(audio):
                audio = os.path.join(base, audio)
            rows.append({"utt_id": os.path.splitext(os.path.basename(audio))[0], "gt_path": audio, "text": text})
    return rows


def list_checkpoints(ckpt_dir, which):
    import torch
    found = []
    pre = sorted(glob.glob(os.path.join(ckpt_dir, "pretrained_*")))
    if pre:
        found.append(("pretrained", 0, pre[0]))
    seen_upd = set()
    # .pt (to'liq) yoki f5_prune.py dan keyingi .safetensors (faqat EMA) — ikkalasi ham qabul qilinadi
    for p in sorted(glob.glob(os.path.join(ckpt_dir, "model_*.pt")) + glob.glob(os.path.join(ckpt_dir, "model_*.safetensors"))):
        m = re.match(r"model_(\d+)\.(pt|safetensors)$", os.path.basename(p))
        if m and int(m.group(1)) not in seen_upd:
            seen_upd.add(int(m.group(1)))
            found.append((f"model_{m.group(1)}", int(m.group(1)), p))
    last = os.path.join(ckpt_dir, "model_last.pt")
    if os.path.exists(last):
        try:
            upd = int(torch.load(last, map_location="cpu", weights_only=True, mmap=True)["update"])
        except Exception:
            upd = -1
        if upd not in {u for _, u, _ in found}:
            found.append(("model_last", upd, last))
    found.sort(key=lambda x: x[1])
    if which == "all":
        return found
    want = [w.strip() for w in which.split(",")]
    out = []
    for w in want:
        if w == "pretrained":
            out += [c for c in found if c[0] == "pretrained"]
        elif w == "last":
            out += [found[-1]] if found else []
        else:
            out += [c for c in found if str(c[1]) == w or c[0] == w]
    seen, res = set(), []
    for c in out:
        if c[2] not in seen:
            seen.add(c[2])
            res.append(c)
    return res


def load_16k(path):
    import librosa
    y, _ = librosa.load(path, sr=16000)
    return y.astype(np.float32)


class Scorers:
    def __init__(self, device, asr_model, use_utmos):
        import torch
        from transformers import AutoFeatureExtractor, WavLMForXVector, pipeline
        self.torch = torch
        self.device = device
        try:
            self.asr = pipeline("automatic-speech-recognition", model=asr_model, dtype=torch.float16, device=device)
        except TypeError:
            self.asr = pipeline("automatic-speech-recognition", model=asr_model, torch_dtype=torch.float16, device=device)
        self.fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
        self.sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()
        self.utmos = None
        if use_utmos:
            try:
                self.utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
            except Exception as e:  # tarmoq yoki versiya muammosi — UTMOS'siz davom etamiz
                print(f"[eval] UTMOS yuklanmadi ({e}) — UTMOS'siz davom etiladi")

    def transcribe(self, y16):
        out = self.asr({"raw": y16, "sampling_rate": 16000},
                       generate_kwargs={"language": "uzbek", "task": "transcribe"})
        return out["text"].strip()

    def embed(self, y16):
        with self.torch.no_grad():
            inp = self.fe([y16], sampling_rate=16000, return_tensors="pt", padding=True).to(self.device)
            e = self.sv(**inp).embeddings
            return self.torch.nn.functional.normalize(e, dim=-1)[0].cpu().numpy()

    def mos(self, y16):
        if self.utmos is None:
            return float("nan")
        with self.torch.no_grad():
            return float(self.utmos(self.torch.from_numpy(y16).unsqueeze(0).to(self.device), 16000).item())


def mean_std(v):
    v = [x for x in v if not (isinstance(x, float) and math.isnan(x))]
    return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"), float("nan"))


def summarize(name, update, rows):
    cer, wer = corpus_rates(rows)
    sm, ss = mean_std([r["sim"] for r in rows])
    um, us = mean_std([r["utmos"] for r in rows])
    synth = [r["synth_s"] for r in rows if not math.isnan(r["synth_s"])]
    rtf = sum(synth) / sum(r["audio_s"] for r in rows) if synth and len(synth) == len(rows) else float("nan")
    return {"checkpoint": name, "update": update, "n": len(rows), "cer": round(cer, 3), "wer": round(wer, 3),
            "sim_mean": round(sm, 4), "sim_std": round(ss, 4), "utmos_mean": round(um, 3),
            "utmos_std": round(us, 3), "rtf": round(rtf, 4) if not math.isnan(rtf) else ""}


def score_ground_truth(sc, test, ref_emb):
    rows = []
    for r in test:
        y = load_16k(r["gt_path"])
        hyp = sc.transcribe(y)
        e = error_counts(r["text"], hyp)
        rows.append({"checkpoint": "ground_truth", "update": "", **r, "gen_path": r["gt_path"], "hyp": hyp, **e,
                     "cer": 100 * e["char_err"] / max(1, e["char_len"]),
                     "wer": 100 * e["word_err"] / max(1, e["word_len"]),
                     "sim": float(np.dot(sc.embed(y), ref_emb)), "utmos": sc.mos(y), "audio_s": len(y) / 16000,
                     "synth_s": float("nan")})
    return rows


def score_generated(sc, name, update, r, gen, synth_s):
    """Sintez qilingan bitta faylni baholaydi; SIM shu gapning asl yozuvi bilan solishtiriladi."""
    import soundfile as sf
    y = load_16k(gen)
    gt_emb = sc.embed(load_16k(r["gt_path"]))
    hyp = sc.transcribe(y)
    e = error_counts(r["text"], hyp)
    return {"checkpoint": name, "update": update, **r, "gen_path": gen, "hyp": hyp, **e,
            "cer": 100 * e["char_err"] / max(1, e["char_len"]),
            "wer": 100 * e["word_err"] / max(1, e["word_len"]),
            "sim": float(np.dot(sc.embed(y), gt_emb)), "utmos": sc.mos(y),
            "audio_s": sf.info(gen).duration, "synth_s": synth_s}


def write_results(out, per, summary):
    keys = ["checkpoint", "update", "utt_id", "text", "hyp", "cer", "wer", "sim", "utmos", "audio_s", "synth_s",
            "char_err", "char_len", "word_err", "word_len", "gt_path", "gen_path"]
    with open(os.path.join(out, "per_utt.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(per)
    with open(os.path.join(out, "summary.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"[eval] tayyor: {os.path.join(out, 'summary.csv')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--test", required=True, help="audio_file|text CSV (F5 export'idagi test.csv)")
    ap.add_argument("--ref-wav", required=True)
    ap.add_argument("--ref-text", required=True, help="fayl yoki matn")
    ap.add_argument("--out", default="paper/eval")
    ap.add_argument("--checkpoints", default="all")
    ap.add_argument("--max-utts", type=int)
    ap.add_argument("--synth-test", help="sintez kirishi boshqa faylda (xuddi shu gaplar, audio_file|text)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--asr", default="openai/whisper-large-v3")
    ap.add_argument("--no-utmos", action="store_true")
    a = ap.parse_args(argv)

    import torch
    from scripts.f5_compat import ensure_audio_loading
    ensure_audio_loading()
    from f5_tts.api import F5TTS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref_text = open(a.ref_text, encoding="utf-8").read().strip() if os.path.exists(a.ref_text) else a.ref_text
    test = [r for r in read_test(a.test) if r["text"].strip() != ref_text]   # namuna gapning o'zi baholanmaydi
    if a.max_utts:
        test = test[: a.max_utts]
    synth_text = {r["utt_id"]: r["text"] for r in test}
    if a.synth_test:
        alt = {r["utt_id"]: r["text"] for r in read_test(a.synth_test)}
        missing = [u for u in synth_text if u not in alt]
        if missing:
            sys.exit(f"--synth-test da {len(missing)} gap yo'q, masalan {missing[0]}")
        synth_text = {u: alt[u] for u in synth_text}
    cks = list_checkpoints(os.path.expanduser(a.ckpt_dir), a.checkpoints)
    print(f"[eval] {len(test)} gap, {len(cks)} checkpoint: {[c[0] for c in cks]}")
    os.makedirs(a.out, exist_ok=True)

    sc = Scorers(device, a.asr, not a.no_utmos)
    ref_emb = sc.embed(load_16k(a.ref_wav))
    per, summary = [], []

    # Asl yozuvlar (yuqori chegara)
    gt_rows = score_ground_truth(sc, test, ref_emb)
    per += gt_rows

    summary.append(summarize("ground_truth", "", gt_rows))
    print(f"[eval] asl yozuv: CER {summary[-1]['cer']:.2f}%  WER {summary[-1]['wer']:.2f}%")

    for name, update, path in cks:
        tts = F5TTS(model="F5TTS_v1_Base", ckpt_file=path, vocab_file=os.path.expanduser(a.vocab), device=device)
        wdir = os.path.join(a.out, "wavs", name)
        os.makedirs(wdir, exist_ok=True)
        rows = []
        for r in test:
            gen = os.path.join(wdir, r["utt_id"] + ".wav")
            synth_s = float("nan")
            if not os.path.exists(gen):
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                tts.infer(a.ref_wav, ref_text, synth_text[r["utt_id"]], file_wave=gen, seed=a.seed, nfe_step=a.nfe,
                          show_info=lambda *x, **k: None)
                if device == "cuda":
                    torch.cuda.synchronize()
                synth_s = time.time() - t0
            rows.append(score_generated(sc, name, update, r, gen, synth_s))
        per += rows
        summary.append(summarize(name, update, rows))
        s = summary[-1]
        print(f"[eval] {name} ({update}): CER {s['cer']:.2f}%  WER {s['wer']:.2f}%  SIM {s['sim_mean']:.3f}  "
              f"UTMOS {s['utmos_mean']}  RTF {s['rtf']}")
        del tts
        if device == "cuda":
            torch.cuda.empty_cache()

    write_results(a.out, per, summary)


if __name__ == "__main__":
    main()
