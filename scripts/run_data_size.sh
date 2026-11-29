#!/usr/bin/env bash
# Maʼlumot hajmi tajribasi: F5-TTS (fine-tuning) va VITS (noldan) ni 1, 2.5, 5, 10, 20 soatlik
# ichma-ich qism to'plamlarda o'qitadi. Har bir o'qitish to'xtab qolsa, skriptni qayta ishga tushiring:
# tugaganlari o'tkazib yuboriladi, chala qolganlari davom ettiriladi.
#
#   bash scripts/run_data_size.sh                 # hammasi (standart: 1 2.5 5 10 20)
#   bash scripts/run_data_size.sh 1 2.5 5 10      # faqat shu hajmlar
#   MODELS=vits bash scripts/run_data_size.sh     # faqat VITS (yoki MODELS=f5)
#
# Sozlamalar 30 soatlik asosiy o'qitish bilan bir xil; farqi faqat maʼlumot hajmida:
#   F5:   227 200 qadam (LR jadvali asosiy o'qitishdagidek), checkpoint 50k, 100k, 150k, 200k
#   VITS: 200 000 qadam, LR har qadamda asosiy o'qitishdagidek kamayadi, checkpoint 50k ... 200k
set -eo pipefail   # -u emas: venv activate skriptlari belgilanmagan o'zgaruvchilar bilan ishlaydi

PROJ=${PROJ:-$HOME/uz-tts-dataset-agent}
F5=${F5:-$HOME/F5-TTS}
F5ENV=${F5ENV:-$HOME/f5env}
VITSENV=${VITSENV:-$HOME/vitsenv}
VITS_OUT=${VITS_OUT:-$HOME/vits_runs}
MODELS=${MODELS:-"f5 vits"}
LOGS=$HOME/data_size_logs
mkdir -p "$LOGS"
SIZES=("$@")
[ ${#SIZES[@]} -eq 0 ] && SIZES=(1 2.5 5 10 20)

tag() { echo "${1//./p}h"; }

run_f5() {
  local t=$1 data="$F5/data/uzbek_feruza_${1}_pinyin" ck="$F5/ckpts/uzbek_feruza_${1}"
  # shellcheck disable=SC1091
  source "$F5ENV/bin/activate"
  if ls "$ck"/model_200000.* >/dev/null 2>&1; then
    echo "[f5 $t] tayyor — o'tkazildi"; deactivate; return
  fi
  if [ ! -f "$data/raw.arrow" ]; then
    echo "[f5 $t] dataset tayyorlanmoqda"
    (cd "$F5" && python src/f5_tts/train/datasets/prepare_csv_wavs.py \
        "$PROJ/work/f5/subsets/metadata_${t}.csv" "data/uzbek_feruza_${t}_pinyin")
  fi
  local ep
  ep=$(python "$PROJ/scripts/f5_epochs.py" "$data" --updates 227200 | tee /dev/stderr | tail -1)
  echo "[f5 $t] $ep epoch bilan o'qitish (log: $LOGS/f5_$t.log)"
  (cd "$F5" && accelerate launch --mixed_precision=bf16 src/f5_tts/train/finetune_cli.py \
      --exp_name F5TTS_v1_Base --dataset_name "uzbek_feruza_${t}" --finetune --tokenizer pinyin \
      --learning_rate 1e-5 --batch_size_per_gpu 9600 --batch_size_type frame --max_samples 64 \
      --grad_accumulation_steps 1 --max_grad_norm 1.0 --epochs "$ep" --num_warmup_updates 1000 \
      --save_per_updates 50000 --last_per_updates 5000 --keep_last_n_checkpoints -1 \
      --logger tensorboard 2>&1 | tee -a "$LOGS/f5_$t.log")
  # diskni tejash: 5,4 GB lik .pt o'rniga 1,3 GB lik EMA .safetensors (baholash uchun yetarli)
  if [ -f "$ck/model_200000.pt" ]; then
    for u in 50000 100000 150000 200000; do
      [ -f "$ck/model_$u.pt" ] && python "$PROJ/scripts/f5_prune.py" "$ck/model_$u.pt" "$ck/model_$u.safetensors" \
        && rm -f "$ck/model_$u.pt"
    done
    rm -f "$ck/model_last.pt"
  fi
  deactivate
}

run_vits() {
  local t=$1
  # shellcheck disable=SC1091
  source "$VITSENV/bin/activate"
  local run
  run=$(ls -d "$VITS_OUT/vits_${t}-"* 2>/dev/null | tail -1 || true)
  if [ -n "$run" ] && [ -f "$run/checkpoint_200000.pth" ]; then
    echo "[vits $t] tayyor — o'tkazildi"; deactivate; return
  fi
  local resume=()
  [ -n "$run" ] && ls "$run"/checkpoint_*.pth >/dev/null 2>&1 && resume=(--resume)
  echo "[vits $t] o'qitish ${resume[*]:-} (log: $LOGS/vits_$t.log)"
  (cd "$PROJ" && python scripts/train_vits.py --data work/vits --out "$VITS_OUT" --run-name "vits_${t}" \
      --meta-train "metadata_${t}.csv" --light-eval --step-lr-ref 243 \
      --max-steps 200000 --save-step 50000 --keep 4 --backup-step 5000 "${resume[@]}" \
      2>&1 | tee -a "$LOGS/vits_$t.log")
  deactivate
}

for h in "${SIZES[@]}"; do
  t=$(tag "$h")
  [ -f "$PROJ/work/f5/subsets/metadata_${t}.csv" ] || { echo "metadata_${t}.csv yo'q — avval make_subsets.py"; exit 1; }
  for m in $MODELS; do
    "run_$m" "$t"
  done
done
echo "Hammasi tugadi. Endi: bash scripts/eval_data_size.sh"
