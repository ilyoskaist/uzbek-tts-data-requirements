"""VITS checkpoint'larini F5 bilan aynan bir xil usulda baholash: CER/WER, SIM (WavLM-SV), UTMOS, RTF.

vitsenv muhitida, yangi kompyuterda ishga tushiring:

  python paper/evaluate_vits.py \
      --run-dir ~/vits_runs/vits_uzbek_feruza-<sana> \
      --test testset_200/test.csv --ref-wav work/f5/ref.wav \
      --asr Kotib/uzbek_stt_v1 --out paper/eval_vits_kotib

  --checkpoints all            barcha checkpoint_N.pth (standart)
  --checkpoints last           faqat oxirgisi
  --checkpoints 200000,400000  tanlanganlari
  --max-utts 5                 tez sinov uchun
  --noise-scale-dp 0.0         davomiylik bashoratidagi tasodifiylik (o'qitishda 0.8); natija nomiga _dp0.0 qo'shiladi
  --synth-test test_new.csv    sintez matni boshqa faylda (yangi alifboli model); baholash --test matni bilan
  --coqui-trim                 coqui Synthesizer'ning "do_trim_silence" kesishini yoqish (eski natijalarni takrorlash uchun)

MUHIM: coqui Synthesizer (do_trim_silence=True) to'lqinni BIRINCHI >= 0,8 s lik pauzada kesib tashlaydi
(AudioProcessor.find_endpoint). VITS gap ichida uzun pauza qilsa, qolgan nutq yo'qoladi va ASR bunga
"halokatli xato" deb baho beradi. Shu sababli standart holatda kesish o'chirilgan va oxiridagi 10 000 namunali
sukunat ham olib tashlanadi: baholanadigan audio — modelning to'liq chiqishi.

Natija: <out>/summary.csv, per_utt.csv, wavs/vits_<qadam>/<utt>.wav (22.05 kHz).
Natijalarni F5 bilan bitta jadvalga qo'shish: combine_eval.py --vits-uz <out> [--vits <whisper out>].
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.evaluate import (Scorers, load_16k, read_test, score_generated, score_ground_truth,  # noqa: E402
                            summarize, write_results)
from scripts.export_vits import vits_text  # noqa: E402


def list_checkpoints(run_dir, which):
    found = []
    for p in glob.glob(os.path.join(run_dir, "checkpoint_*.pth")):
        m = re.match(r"checkpoint_(\d+)\.pth$", os.path.basename(p))
        if m:
            found.append((f"vits_{m.group(1)}", int(m.group(1)), p))
    found.sort(key=lambda x: x[1])
    if which == "all":
        return found
    if which == "last":
        return found[-1:]
    want = {w.strip() for w in which.split(",")}
    return [c for c in found if str(c[1]) in want or c[0] in want]


PAD_SILENCE_SAMPLES = 10000   # coqui Synthesizer har gapdan keyin qo'shadigan sukunat


def disable_trim(syn):
    """coqui Synthesizer.tts: `if tts_config.audio.get("do_trim_silence"): wav = wav[:find_endpoint(wav)]`."""
    au = syn.tts_config.audio
    try:
        au.do_trim_silence = False
    except AttributeError:
        au["do_trim_silence"] = False


def strip_pad(wav):
    wav = list(wav)
    return wav[:-PAD_SILENCE_SAMPLES] if len(wav) > PAD_SILENCE_SAMPLES else wav


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="train_vits.py yaratgan papka (config.json va checkpoint_*.pth)")
    ap.add_argument("--test", required=True, help="audio_file|text CSV (F5 baholashidagi bilan bir xil)")
    ap.add_argument("--synth-test", help="sintez kirishi boshqa yozuvda bo'lsa (masalan, yangi lotin): xuddi shu gaplar, "
                    "audio_file|text; --test dagi matn esa ASR bilan solishtirish uchun qoladi")
    ap.add_argument("--ref-wav", required=True, help="asl yozuv qatoridagi SIM uchun (F5 dagi bilan bir xil)")
    ap.add_argument("--out", default="paper/eval_vits")
    ap.add_argument("--checkpoints", default="all")
    ap.add_argument("--max-utts", type=int)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--asr", default="openai/whisper-large-v3")
    ap.add_argument("--no-utmos", action="store_true")
    ap.add_argument("--noise-scale-dp", type=float, help="standart: config.json dagi qiymat (0.8)")
    ap.add_argument("--coqui-trim", action="store_true", help="coqui'ning 0,8 s pauzada kesishini qoldirish (eski usul)")
    a = ap.parse_args(argv)

    import torch
    from TTS.utils.synthesizer import Synthesizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.expanduser(a.run_dir)
    test = read_test(a.test)
    if a.max_utts:
        test = test[: a.max_utts]
    synth_text = {r["utt_id"]: r["text"] for r in test}
    if a.synth_test:
        alt = {r["utt_id"]: r["text"] for r in read_test(a.synth_test)}
        missing = [r["utt_id"] for r in test if r["utt_id"] not in alt]
        if missing:
            sys.exit(f"--synth-test da {len(missing)} gap yo'q, masalan {missing[0]}")
        synth_text = {k: alt[k] for k in synth_text}
    cks = list_checkpoints(run_dir, a.checkpoints)
    if not cks:
        sys.exit(f"{run_dir} da checkpoint_*.pth topilmadi")
    print(f"[eval] {len(test)} gap, {len(cks)} checkpoint: {[c[0] for c in cks]}")
    os.makedirs(a.out, exist_ok=True)

    sc = Scorers(device, a.asr, not a.no_utmos)
    gt_rows = score_ground_truth(sc, test, sc.embed(load_16k(a.ref_wav)))
    per, summary = list(gt_rows), [summarize("ground_truth", "", gt_rows)]
    print(f"[eval] asl yozuv: CER {summary[-1]['cer']:.2f}%  WER {summary[-1]['wer']:.2f}%")

    for name, step, path in cks:
        syn = Synthesizer(tts_checkpoint=path, tts_config_path=os.path.join(run_dir, "config.json"),
                          use_cuda=device == "cuda")
        if not a.coqui_trim:
            disable_trim(syn)
        if a.noise_scale_dp is not None:
            syn.tts_model.inference_noise_scale_dp = a.noise_scale_dp
            name = f"{name}_dp{a.noise_scale_dp:g}"
        syn.tts(vits_text(synth_text[test[0]["utt_id"]]), split_sentences=False)   # GPU'ni qizdirish: RTF'ga kirmaydi
        wdir = os.path.join(a.out, "wavs", name)
        os.makedirs(wdir, exist_ok=True)
        rows = []
        for r in test:
            gen = os.path.join(wdir, r["utt_id"] + ".wav")
            synth_s = float("nan")
            if not os.path.exists(gen):
                torch.manual_seed(a.seed)
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                wav = syn.tts(vits_text(synth_text[r["utt_id"]]), split_sentences=False)
                if not a.coqui_trim:
                    wav = strip_pad(wav)
                if device == "cuda":
                    torch.cuda.synchronize()
                synth_s = time.time() - t0
                syn.save_wav(wav, gen)
            rows.append(score_generated(sc, name, step, r, gen, synth_s))
        per += rows
        summary.append(summarize(name, step, rows))
        s = summary[-1]
        print(f"[eval] {name} ({step}): CER {s['cer']:.2f}%  WER {s['wer']:.2f}%  SIM {s['sim_mean']:.3f}  "
              f"UTMOS {s['utmos_mean']}  RTF {s['rtf']}")
        del syn
        if device == "cuda":
            torch.cuda.empty_cache()

    write_results(a.out, per, summary)


if __name__ == "__main__":
    main()
