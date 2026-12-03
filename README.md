# How Much Data Does Uzbek Speech Synthesis Need?

Code and results for the paper *How Much Data Does Uzbek Speech Synthesis Need? Fine-Tuning F5-TTS Versus Training VITS* (I. Khujayarov and M. Ochilov, submitted to *ACM TALLIP*).

We fine-tune the flow-matching model [F5-TTS](https://github.com/SWivid/F5-TTS) and train
[VITS](https://github.com/idiap/coqui-ai-TTS) from scratch on nested subsets of 1–30 hours of single-speaker Uzbek
speech, compare both with the public MMS-TTS model, and evaluate them with an Uzbek speech recognizer and a listening
test with 19 native speakers.

> **No audio, transcripts or trained models are included.** FeruzaSpeech is used under its terms of use, which do not
> permit redistribution of the recordings or transcripts. See [DATA_AND_VOICE_NOTICE.md](DATA_AND_VOICE_NOTICE.md).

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
* **Equal updates are not equal compute** (see [Computational cost](#computational-cost)): with the same update budget,
  fine-tuning F5-TTS takes 1.5× less GPU time than training VITS but 1.8× more FLOPs, and it relies on a pre-training
  run of roughly 190 fine-tuning runs. At inference VITS is 19× faster.
* **Evaluation pitfall:** the default `do_trim_silence` post-processing of Coqui TTS `Synthesizer.tts` cuts the
  waveform at the first pause longer than ~0.8 s. It truncated 1.3 % of our VITS outputs and inflated one model's CER
  from 2.40 % to 28.62 %. `paper/evaluate_vits.py` disables it (see `--coqui-trim`).

## Computational cost

Measured on one NVIDIA RTX 5090 (bf16). GPU time comes from the TensorBoard logs (interruptions > 10 min excluded,
periodic evaluation included); peak memory and FLOPs from short runs of the real training code with PyTorch memory
statistics and `FlopCounterMode` (forward + backward, VITS including the discriminator update).

| Stage | Updates | GPU time, h | s/update | Peak memory, GB (allocated / reserved) | Training FLOPs | Synthesis, ms per 1 s audio / per sentence |
|---|---|---|---|---|---|---|
| F5-TTS fine-tuning (per subset, 1–30 h) | 227,200 | 12.6 (12.5–12.8) | 0.20 | 16.6 / 17.8 | 3.5 × 10¹⁸ | 50.9 / 539 |
| VITS from scratch (per subset, to 200k) | 200,000 | 18.7 (17.8–19.8) | 0.34 | 11.6 / 27.9 | 1.9 × 10¹⁸ | 2.7 / 26 |
| VITS from scratch, main 30 h model | 804,189 | 74.9 | 0.34 | 11.6 / 27.9 | 7.7 × 10¹⁸ | 2.7 / 26 |
| F5-TTS pre-training (by its authors, estimate) | 1,250,000 | – | – | – | ≈ 6.6 × 10²⁰ | – |
| MMS-TTS (public model) | – | – | – | – | – | 4.0 / 24 |

The pre-training estimate multiplies the measured FLOPs per mel frame by the published F5-TTS v1 configuration
(8 GPUs × 38,400 frames, 1.25 M updates). Training all models of the study took about 274 GPU-hours. Per-run times
and the raw measurements are in `results/compute_cost/`.

## Uzbek-specific analysis

The ASR transcripts were converted to the 2026 Latin alphabet, so that each Uzbek letter is a single character and its
errors can be counted (`paper/error_analysis.py`).

Error rate on Uzbek letters, % of occurrences:

| System | ö | ğ | ş | ç | q | x | h |
|---|---|---|---|---|---|---|---|
| Recordings | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| F5-TTS | 0.4 | 0.0 | 0.0 | 1.3 | 0.0 | 1.2 | 0.0 |
| VITS | 1.6 | 0.0 | 0.0 | 0.7 | 0.9 | 0.0 | 1.2 |
| MMS-TTS | 1.2 | 7.7 | 0.4 | 1.3 | 1.8 | 2.3 | 3.0 |

Word accuracy by word type, % (number of words):

| System | with ö/ğ | with ş/ç | proper nouns | other |
|---|---|---|---|---|
| Recordings | 99.6 (246) | 98.0 (303) | 71.3 (195) | 94.8 (1210) |
| F5-TTS | 99.6 (246) | 97.7 (303) | 72.3 (195) | 94.9 (1210) |
| VITS | 98.0 (246) | 96.0 (303) | 69.2 (195) | 93.1 (1210) |
| MMS-TTS | 95.5 (246) | 96.4 (303) | 64.1 (195) | 91.3 (1210) |

F5-TTS reproduces the Uzbek letters almost without errors. MMS-TTS confuses the uvular and glottal fricatives (ğ, x, h).
Proper nouns are the hardest word class for all systems, including the recordings, which points to the recogniser and to
spelling variants rather than to synthesis. The full confusion table is `results/char_confusions.csv`. Re-running the
analysis needs the ASR transcripts, which are not released because they contain corpus text.

**2026 alphabet converter.** The text front-end maps the old Latin, the new Latin and the Cyrillic script to one
representation (Law O'RQ-1184; in force from April 2027):

```python
from uztts.text.alphabet import to_new_latin, new_to_old_latin
to_new_latin("O'zbekiston, g'alaba, shahar, choy, Is'hoq, ma'no")  # "Özbekiston, ğalaba, şahar, çoy, Ishoq, ma'no"
to_new_latin("Ўзбекистон, ғалаба, шаҳар")                          # "Özbekiston, ğalaba, şahar"
new_to_old_latin("Özbekiston, ğalaba, şahar, çoy")                  # "Oʻzbekiston, gʻalaba, shahar, choy"
```

## Repository layout

| Path | Contents |
|---|---|
| `uztts/text/` | Uzbek text normalization (numbers, dates, currency), Latin↔Cyrillic transliteration, converter to the **2026 Latin alphabet** (oʻ gʻ sh ch → ö ğ ş ç) |
| `uztts/audio`, `uztts/pipeline` | corpus construction: VAD, alignment, quality filters (SNR, flat-top clipping), packaging |
| `scripts/` | corpus export, nested subsets, F5-TTS fine-tuning and VITS training, synthesis, listening-test builder and analysis |
| `paper/` | evaluation (CER/WER with an Uzbek ASR model, speaker similarity, UTMOS, RTF), bootstrap statistics, figures, error analysis |
| `results/` | summary tables, per-utterance metrics (numbers only, no text), anonymized listening-test ratings, compute measurements, data-size tables (`results/data_size/`) |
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
python paper/make_paper_figures.py      # figures of the paper from results/data_size/

# 3) statistics from the released per-utterance results
python paper/seed_repeats.py --hours 1
python paper/mos_stats.py --dir results/listening_test

# 4) computational cost: GPU time from the training logs, then memory and FLOPs (GPU must be idle, ~15 min)
bash scripts/measure_compute.sh time && bash scripts/measure_compute.sh probe && bash scripts/measure_compute.sh table
```

The nested subsets are deterministic: `make_subsets.py` with seed 0 reproduces the 1–20 h subsets of the paper, and seeds 1 and 2 (`--seed 1 --suffix _s1`) the two additional one-hour subsets. Exact commands for each step are given in the docstring at the top of every script. Training used one NVIDIA RTX
5090 (32 GB); F5-TTS fine-tuning takes about 12.6 GPU-hours per run and VITS about 18.7 GPU-hours per 200k steps.

## Listening test

`scripts/make_listening_set.py` and `scripts/build_listening_test.py` create a self-contained web page per listener
group (Latin-square design, MOS and transcription). `scripts/analyze_listening.py` computes MOS with bootstrap
intervals, applies the exclusion rules (non-native, under 18, inconsistent repeated ratings) and tests differences.
The anonymized ratings are in `results/listening_test/`; the audio clips are not distributed.

## Citation

The paper is under review at *ACM Transactions on Asian and Low-Resource Language Information Processing*. Until it is
published, please cite it as below (see also [CITATION.cff](CITATION.cff)), and cite FeruzaSpeech, F5-TTS, VITS and MMS.

```bibtex
@unpublished{khujayarov2026datarequirements,
  title  = {How Much Data Does {Uzbek} Speech Synthesis Need? Fine-Tuning {F5-TTS} Versus Training {VITS}},
  author = {Khujayarov, Ilyos and Ochilov, Mannon},
  note   = {Submitted to ACM Transactions on Asian and Low-Resource Language Information Processing},
  year   = {2026}
}
```

## Licence

Code: see [LICENSE](LICENSE). The licence covers the code only, not any speech data, voice or model.
