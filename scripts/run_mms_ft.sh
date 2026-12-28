#!/usr/bin/env bash
# TALLIP tuzatishi (2-e'tiroz): VITS'ni noldan emas, ochiq MMS-TTS (o'zbek, kirill) checkpoint'idan fine-tuning qilish,
# xuddi shu ichma-ich qism to'plamlarda. To'xtab qolsa, qayta ishga tushiring: tugaganlari o'tkaziladi.
#
#   bash scripts/run_mms_ft.sh setup                    # bir marta: muhit, finetune-hf-vits, diskriminator konvertatsiyasi
#   bash scripts/run_mms_ft.sh                          # 1h 2p5h 5h 10h 20h 30h: o'qitish + eksport + baholash
#   TAGS="1h_s1 1h_s2" bash scripts/run_mms_ft.sh       # takroriy to'plamlar (run_seed_repeats.sh yaratgan metadata)
#
# Sozlamalar (o'zgartirish mumkin): MAX_STEPS=100000, SAVE=25000, BATCH=16, LR=2e-5 (doimiy, 1% warm-up).
# Natija: ~/mmsft_runs/<teg>/ (o'qitish), paper/eval_rev/mmsft/<teg>/ (summary.csv, per_utt.csv, wavs/)
set -eo pipefail

PROJ=${PROJ:-$HOME/uz-tts-dataset-agent}
VITSENV=${VITSENV:-$HOME/vitsenv}          # baholash (evaluate_mms.py) uchun
MMSENV=${MMSENV:-$HOME/mmsftenv}           # o'qitish uchun alohida muhit
FTVITS=${FTVITS:-$HOME/finetune-hf-vits}
BASE=${BASE:-$HOME/mms_uzb_train}
DATA=${DATA:-$HOME/mmsft_data}
RUNS=${RUNS:-$HOME/mmsft_runs}
TAGS=${TAGS:-"1h 2p5h 5h 10h 20h 30h"}
MAX_STEPS=${MAX_STEPS:-100000}
SAVE=${SAVE:-25000}
BATCH=${BATCH:-16}
LR=${LR:-2e-5}
LOGS=$HOME/data_size_logs
mkdir -p "$LOGS"
export FTVITS

if [ "${1:-}" = setup ]; then
  [ -d "$FTVITS" ] || git clone https://github.com/ylacombe/finetune-hf-vits "$FTVITS"
  if [ ! -f "$MMSENV/.setup_ok" ]; then
    # Eski paketlar (transformers 4.46, tokenizers <0.21) Python 3.14 uchun tayyor wheel'ga ega emas:
    # vitsenv'dagi (ishlayotgan) Python versiyasidan foydalanamiz.
    PYBIN=${PYBIN:-$("$VITSENV/bin/python" -c 'import sys; print(sys._base_executable)')}
    echo "MMS muhiti uchun Python: $PYBIN ($("$PYBIN" -V))"
    rm -rf "$MMSENV"
    "$PYBIN" -m venv "$MMSENV"
    # shellcheck disable=SC1091
    source "$MMSENV/bin/activate"
    pip install -U pip
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128     # RTX 50xx uchun CUDA 12.8
    pip install "transformers==4.46.3" "datasets[audio]==2.21.0" "accelerate==1.1.1" Cython numpy setuptools matplotlib tensorboard \
                safetensors soundfile librosa
    (cd "$FTVITS/monotonic_align" && mkdir -p monotonic_align && python setup.py build_ext --inplace)
    touch "$MMSENV/.setup_ok"
    deactivate
  fi
  # shellcheck disable=SC1091
  source "$MMSENV/bin/activate"
  if [ ! -f "$BASE/config.json" ]; then
    (cd "$FTVITS" && python convert_original_discriminator_checkpoint.py --language_code uzb-script_cyrillic \
        --pytorch_dump_folder_path "$BASE")
  fi
  python -c "import sys; sys.path.insert(0, '$FTVITS'); from utils import VitsModelForPreTraining as M; \
m = M.from_pretrained('$BASE'); print('diskriminator bilan yuklandi:', sum(p.numel() for p in m.parameters()) / 1e6, 'M parametr')"
  echo "setup tayyor"
  exit 0
fi

cd "$PROJ"
for t in $TAGS; do
  run="$RUNS/$t"; out="paper/eval_rev/mmsft/$t"
  # 1) ma'lumot
  if [ ! -f "$DATA/$t/metadata.csv" ]; then
    # shellcheck disable=SC1091
    source "$VITSENV/bin/activate"
    python scripts/mms_ft_prepare.py --vits work/vits --tag "$t" --out "$DATA/$t"
    deactivate
  fi
  # 2) o'qitish
  # shellcheck disable=SC1091
  source "$MMSENV/bin/activate"
  if [ ! -d "$run/checkpoint-$MAX_STEPS" ]; then
    mkdir -p "$run"
    resume=""
    last=$(ls -d "$run"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
    [ -n "$last" ] && resume="\"resume_from_checkpoint\": \"$last\","
    cat > "$run/config.train.json" <<JSON
{
  "project_name": "mmsft_$t", "push_to_hub": false, "report_to": ["tensorboard"],
  "overwrite_output_dir": $( [ -n "$resume" ] && echo false || echo true ), $resume
  "output_dir": "$run",
  "dataset_name": "$DATA/$t", "audio_column_name": "audio", "text_column_name": "text",
  "train_split_name": "train", "eval_split_name": "train",
  "full_generation_sample_text": "бугун ҳаво жуда яхши, қуёш чарақлаб турибди.",
  "max_duration_in_seconds": 20, "min_duration_in_seconds": 1.0, "max_tokens_length": 500,
  "model_name_or_path": "$BASE",
  "preprocessing_num_workers": 4,
  "do_train": true, "max_steps": $MAX_STEPS, "save_steps": $SAVE, "logging_steps": 100,
  "gradient_accumulation_steps": 1, "gradient_checkpointing": false,
  "per_device_train_batch_size": $BATCH, "learning_rate": $LR, "adam_beta1": 0.8, "adam_beta2": 0.99,
  "warmup_ratio": 0.01, "do_step_schedule_per_epoch": false, "lr_scheduler_type": "constant_with_warmup",
  "group_by_length": false, "do_eval": false,
  "weight_disc": 3, "weight_fmaps": 1, "weight_gen": 1, "weight_kl": 1.5, "weight_duration": 1, "weight_mel": 35,
  "bf16": true, "seed": 456
}
JSON
    echo "[mmsft $t] o'qitish (log: $LOGS/mmsft_$t.log)"
    (cd "$FTVITS" && accelerate launch --num_processes 1 --mixed_precision bf16 run_vits_finetuning.py "$run/config.train.json" \
        2>&1 | tee -a "$LOGS/mmsft_$t.log")
  else
    echo "[mmsft $t] o'qitish tayyor — o'tkazildi"
  fi
  # 3) eksport
  for ck in "$run"/checkpoint-*; do
    s=${ck##*-}
    [ -f "$run/export-$s/config.json" ] || python scripts/mms_ft_export.py --run "$run" --step "$s" --base "$BASE"
  done
  deactivate
  # 4) baholash (MMS-TTS baholashi bilan bir xil: Kotib ASR, σ_dp model sozlamasidagidek)
  # shellcheck disable=SC1091
  source "$VITSENV/bin/activate"
  for ex in "$run"/export-*; do
    s=${ex##*-}
    if [ ! -f "$out/$s/summary.csv" ]; then
      python paper/evaluate_mms.py --model "$ex" --name "mmsft_$s" --test testset_200/test.csv \
        --ref-wav work/f5/ref.wav --asr Kotib/uzbek_stt_v1 --out "$out/$s"
    fi
  done
  deactivate
done
echo "Hammasi tugadi: paper/eval_rev/mmsft/<teg>/<qadam>/summary.csv"
