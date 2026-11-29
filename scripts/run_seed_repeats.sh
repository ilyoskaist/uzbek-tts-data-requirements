#!/usr/bin/env bash
# Takroriy tajriba: kichik to'plam natijasi tasodifiy tanlovga bog'liq emasligini tekshirish.
# Boshqa tasodifiy (seed 1, 2, ...) to'plamlarda aynan bir xil sozlamalar bilan o'qitadi va baholaydi.
# Asosiy tajriba (seed 0) fayllariga tegmaydi. To'xtab qolsa, qayta ishga tushiring: tugaganlari o'tkaziladi.
#
#   bash scripts/run_seed_repeats.sh                      # F5, 1 soat, seed 1 va 2 (~13 soat × 2 + baholash)
#   MODELS="f5 vits" bash scripts/run_seed_repeats.sh     # VITS ham (+ ~17 soat × 2)
#   HOURS=2.5 SEEDS="1" bash scripts/run_seed_repeats.sh  # boshqa hajm / seedlar
#
# Natija: paper/eval_size/f5_<teg>_s<seed>, paper/eval_size_notrim/vits_<teg>_s<seed>
# Yakuniy jadval: python paper/seed_repeats.py
set -eo pipefail

PROJ=${PROJ:-$HOME/uz-tts-dataset-agent}
F5=${F5:-$HOME/F5-TTS}
F5ENV=${F5ENV:-$HOME/f5env}
VITSENV=${VITSENV:-$HOME/vitsenv}
VITS_OUT=${VITS_OUT:-$HOME/vits_runs}
MODELS=${MODELS:-"f5"}
HOURS=${HOURS:-1}
SEEDS=${SEEDS:-"1 2"}
CKS=50000,100000,150000,200000
LOGS=$HOME/data_size_logs
mkdir -p "$LOGS"
cd "$PROJ"

for seed in $SEEDS; do
  t="${HOURS//./p}h_s${seed}"

  # 1) to'plam (bir marta)
  if [ ! -f "work/f5/subsets/metadata_${t}.csv" ]; then
    # shellcheck disable=SC1091
    source "$VITSENV/bin/activate"
    python scripts/make_subsets.py --f5 work/f5 --vits work/vits --hours "$HOURS" --seed "$seed" --suffix "_s${seed}"
    deactivate
  fi

  for m in $MODELS; do
    if [ "$m" = f5 ]; then
      data="$F5/data/uzbek_feruza_${t}_pinyin"; ck="$F5/ckpts/uzbek_feruza_${t}"; out="paper/eval_size/f5_$t"
      # shellcheck disable=SC1091
      source "$F5ENV/bin/activate"
      if ! ls "$ck"/model_200000.* >/dev/null 2>&1; then
        if [ ! -f "$data/raw.arrow" ]; then
          (cd "$F5" && python src/f5_tts/train/datasets/prepare_csv_wavs.py \
              "$PROJ/work/f5/subsets/metadata_${t}.csv" "data/uzbek_feruza_${t}_pinyin")
        fi
        ep=$(python scripts/f5_epochs.py "$data" --updates 227200 | tee /dev/stderr | tail -1)
        echo "[f5 $t] $ep epoch bilan o'qitish (log: $LOGS/f5_$t.log)"
        (cd "$F5" && accelerate launch --mixed_precision=bf16 src/f5_tts/train/finetune_cli.py \
            --exp_name F5TTS_v1_Base --dataset_name "uzbek_feruza_${t}" --finetune --tokenizer pinyin \
            --learning_rate 1e-5 --batch_size_per_gpu 9600 --batch_size_type frame --max_samples 64 \
            --grad_accumulation_steps 1 --max_grad_norm 1.0 --epochs "$ep" --num_warmup_updates 1000 \
            --save_per_updates 50000 --last_per_updates 5000 --keep_last_n_checkpoints -1 \
            --logger tensorboard 2>&1 | tee -a "$LOGS/f5_$t.log")
        if [ -f "$ck/model_200000.pt" ]; then
          for u in 50000 100000 150000 200000; do
            [ -f "$ck/model_$u.pt" ] && python scripts/f5_prune.py "$ck/model_$u.pt" "$ck/model_$u.safetensors" \
              && rm -f "$ck/model_$u.pt"
          done
          rm -f "$ck/model_last.pt"
        fi
      else
        echo "[f5 $t] o'qitish tayyor — o'tkazildi"
      fi
      if [ ! -f "$out/summary.csv" ]; then
        python paper/evaluate.py --ckpt-dir "$ck" --vocab "$data/vocab.txt" \
          --test testset_200/test.csv --ref-wav work/f5/ref.wav --ref-text work/f5/ref.txt \
          --checkpoints $CKS --asr Kotib/uzbek_stt_v1 --out "$out"
      fi
      deactivate
    else
      out="paper/eval_size_notrim/vits_$t"
      # shellcheck disable=SC1091
      source "$VITSENV/bin/activate"
      run=$(ls -d "$VITS_OUT/vits_${t}-"* 2>/dev/null | tail -1 || true)
      if [ -z "$run" ] || [ ! -f "$run/checkpoint_200000.pth" ]; then
        resume=()
        [ -n "$run" ] && ls "$run"/checkpoint_*.pth >/dev/null 2>&1 && resume=(--resume)
        echo "[vits $t] o'qitish ${resume[*]:-} (log: $LOGS/vits_$t.log)"
        python scripts/train_vits.py --data work/vits --out "$VITS_OUT" --run-name "vits_${t}" \
            --meta-train "metadata_${t}.csv" --light-eval --step-lr-ref 243 \
            --max-steps 200000 --save-step 50000 --keep 4 --backup-step 5000 "${resume[@]}" \
            2>&1 | tee -a "$LOGS/vits_$t.log"
        run=$(ls -d "$VITS_OUT/vits_${t}-"* | tail -1)
      else
        echo "[vits $t] o'qitish tayyor — o'tkazildi"
      fi
      if [ ! -f "$out/summary.csv" ]; then
        python paper/evaluate_vits.py --run-dir "$run" --test testset_200/test.csv --ref-wav work/f5/ref.wav \
          --checkpoints $CKS --noise-scale-dp 0 --asr Kotib/uzbek_stt_v1 --out "$out"
      fi
      deactivate
    fi
  done
done
echo "Hammasi tugadi. Endi: python paper/seed_repeats.py --hours $HOURS"
