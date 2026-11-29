#!/usr/bin/env bash
# Maʼlumot hajmi tajribasini baholash: har bir hajm va model uchun 50k, 100k, 150k, 200k checkpoint'lar,
# o'sha 200 ta test gapi, Kotib ASR. VITS — σ_dp = 0 (maqoladagi asosiy sozlama).
# Natija: paper/eval_size/<model>_<teg>/summary.csv, per_utt.csv. Qayta ishga tushirilsa, tugaganlari o'tkaziladi.
#
#   bash scripts/eval_data_size.sh            # 1 2.5 5 10 20 + 30 soat (VITS 30h ham σ_dp = 0 da qayta baholanadi)
set -eo pipefail   # -u emas: venv activate skriptlari belgilanmagan o'zgaruvchilar bilan ishlaydi

PROJ=${PROJ:-$HOME/uz-tts-dataset-agent}
F5=${F5:-$HOME/F5-TTS}
F5ENV=${F5ENV:-$HOME/f5env}
VITSENV=${VITSENV:-$HOME/vitsenv}
VITS_OUT=${VITS_OUT:-$HOME/vits_runs}
MAIN_VITS=${MAIN_VITS:-$(ls -d "$VITS_OUT"/vits_uzbek_feruza-* | tail -1)}
SIZES=("$@")
[ ${#SIZES[@]} -eq 0 ] && SIZES=(1 2.5 5 10 20)
CKS=50000,100000,150000,200000
cd "$PROJ"
mkdir -p paper/eval_size

for h in "${SIZES[@]}"; do
  t="${h//./p}h"
  out=paper/eval_size/f5_$t
  if [ ! -f "$out/summary.csv" ]; then
    # shellcheck disable=SC1091
    source "$F5ENV/bin/activate"
    python paper/evaluate.py --ckpt-dir "$F5/ckpts/uzbek_feruza_$t" --vocab "$F5/data/uzbek_feruza_${t}_pinyin/vocab.txt" \
      --test testset_200/test.csv --ref-wav work/f5/ref.wav --ref-text work/f5/ref.txt \
      --checkpoints $CKS --asr Kotib/uzbek_stt_v1 --out "$out"
    deactivate
  fi
  out=paper/eval_size/vits_$t
  if [ ! -f "$out/summary.csv" ]; then
    # shellcheck disable=SC1091
    source "$VITSENV/bin/activate"
    python paper/evaluate_vits.py --run-dir "$(ls -d "$VITS_OUT/vits_${t}-"* | tail -1)" \
      --test testset_200/test.csv --ref-wav work/f5/ref.wav --checkpoints $CKS --noise-scale-dp 0 \
      --asr Kotib/uzbek_stt_v1 --out "$out"
    deactivate
  fi
done

# 30 soat: F5 — mavjud baholash (paper/eval_kotib), VITS — σ_dp = 0 da 50k..200k qayta baholanadi
if [ ! -f paper/eval_size/vits_30h/summary.csv ]; then
  # shellcheck disable=SC1091
  source "$VITSENV/bin/activate"
  python paper/evaluate_vits.py --run-dir "$MAIN_VITS" --test testset_200/test.csv --ref-wav work/f5/ref.wav \
    --checkpoints $CKS --noise-scale-dp 0 --asr Kotib/uzbek_stt_v1 --out paper/eval_size/vits_30h
  deactivate
fi
echo "Tayyor. Jadval va grafik: python paper/data_size_results.py"
