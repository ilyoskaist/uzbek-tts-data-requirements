# Data Requirements for Low-Resource Uzbek Speech Synthesis

Code and results for the paper *Data Requirements for Low-Resource Uzbek Speech Synthesis: Transfer Learning From a
Pre-Trained Flow-Matching Model Versus End-to-End Training From Scratch* (I. Sh. Khujayarov, under review).

We fine-tune the flow-matching model [F5-TTS](https://github.com/SWivid/F5-TTS) and train
[VITS](https://github.com/idiap/coqui-ai-TTS) from scratch on nested subsets of 1–30 hours of single-speaker Uzbek
speech, compare both with the public MMS-TTS model, and evaluate them with an Uzbek speech recognizer and a listening
test with 19 native speakers.

> **No audio, voices or trained models are included.** The speaker's voice is licensed and may not be redistributed.
> See [DATA_AND_VOICE_NOTICE.md](DATA_AND_VOICE_NOTICE.md).

## Main results

| System (200 test sentences) | CER, % | WER, % | MOS (19 listeners) |
|---|---|---|---|
| Recordings | 1.05 | 6.76 | 4.08 |
| F5-TTS, fine-tuned, 30 h | 1.44 | 7.22 | 3.62 |
| VITS, from scratch, 30 h, σ<sub>dp</sub> = 0 | 1.83 | 8.70 | 3.65 |
| MMS-TTS (public, zero-shot) | 2.12 | 11.05 | 3.78 |

* With **one hour** of speech, fine-tuned F5-TTS reaches CER 1.96 ± 0.48 % and WER 8.24 ± 0.76 % (three random subsets).
  VITS needs at least 2.5 hours and is significantly less intelligible than F5-TTS at every data size.
* The three systems do not differ significantly in naturalness; all are rated below the recordings.
* **Evaluation pitfall:** the default `do_trim_silence` post-processing of Coqui TTS `Synthesizer.tts` cuts the
  waveform at the first pause longer than ~0.8 s. It truncated 1.3 % of our VITS outputs and inflated one model's CER
  from 2.40 % to 28.62 %. `paper/evaluate_vits.py` disables it (see `--coqui-trim`).

## Repository layout

| Path | Contents |
|---|---|
| `uztts/text/` | Uzbek text normalization (numbers, dates, currency), Latin↔Cyrillic transliteration, converter to the **2026 Latin alphabet** (oʻ gʻ sh ch → ö ğ ş ç) |
| `uztts/audio`, `uztts/pipeline` | corpus construction: VAD, alignment, quality filters (SNR, flat-top clipping), packaging |
| `scripts/` | corpus export, nested subsets, F5-TTS fine-tuning and VITS training, synthesis, listening-test builder and analysis |
| `paper/` | evaluation (CER/WER with an Uzbek ASR model, speaker similarity, UTMOS, RTF), bootstrap statistics, figures, error analysis |
| `results/` | summary tables, per-utterance metrics (numbers only, no text), anonymized listening-test ratings |
| `data/test_ids.txt` | IDs of the 200 FeruzaSpeech test utterances |
| `tests/` | unit tests |

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests

# 1) download FeruzaSpeech yourself (accept its licence on Hugging Face) and build the 30-hour corpus
python scripts/fetch_feruzaspeech.py --out work/raw/feruzaspeech
python scripts/import_metadata.py work/raw/feruzaspeech/metadata.csv
python -m uztts.cli add --work-dir work --id feruzaspeech --type local --url work/raw/feruzaspeech --single-speaker
python -m uztts.cli ingest --work-dir work --source feruzaspeech
python -m uztts.cli build --work-dir work --target-hours 30
python scripts/export_f5.py --dataset work/dataset --out work/f5      # F5-TTS format
python paper/make_testset.py --work work --n 200 --out testset_200    # compare with data/test_ids.txt
python scripts/export_vits.py --f5 work/f5 --out work/vits            # VITS (LJSpeech) format

# 2) data-size experiment (F5-TTS and VITS, 1–20 h subsets) and evaluation
python scripts/make_subsets.py --f5 work/f5 --vits work/vits --hours 1,2.5,5,10,20
bash scripts/run_data_size.sh && bash scripts/eval_data_size.sh && bash scripts/eval_vits_notrim.sh
python paper/data_size_results.py --vits-eval-dir paper/eval_size_notrim

# 3) statistics from the released per-utterance results
python paper/seed_repeats.py --hours 1
```

The nested subsets are deterministic: `make_subsets.py` with seed 0 reproduces the 1–20 h subsets of the paper, and seeds 1 and 2 (`--seed 1 --suffix _s1`) the two additional one-hour subsets. Exact commands for each step are given in the docstring at the top of every script. Training used one NVIDIA RTX
5090 (32 GB); F5-TTS fine-tuning takes about 13 h and VITS about 19 h per 200k steps.

## Listening test

`scripts/make_listening_set.py` and `scripts/build_listening_test.py` create a self-contained web page per listener
group (Latin-square design, MOS and transcription). `scripts/analyze_listening.py` computes MOS with bootstrap
intervals, applies the exclusion rules (non-native, under 18, inconsistent repeated ratings) and tests differences.
The anonymized ratings are in `results/listening_test/`; the audio clips are not distributed.

## Citation

See [CITATION.cff](CITATION.cff). Please also cite FeruzaSpeech, F5-TTS, VITS and MMS.

## Licence

Code: see [LICENSE](LICENSE). The licence covers the code only, not any speech data, voice or model.
