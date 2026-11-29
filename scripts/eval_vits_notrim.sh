#!/usr/bin/env bash
# VITS'ni coqui'ning 0,8 s pauzada kesishisiz QAYTA baholash (paper/evaluate_vits.py endi standart holatda kesmaydi).
# Avvalgi natijalar o'zgarmaydi: yangilari alohida papkalarga yoziladi.
#   1) maʼlumot hajmi tajribasi: 1, 2.5, 5, 10, 20, 30 soat × 50k..200k, σ_dp = 0  -> paper/eval_size_notrim/vits_<teg>
#   2) asosiy VITS (30 soat): 200k, 400k, 650k, 800k × σ_dp = 0.8, 0.4, 0       -> paper/eval_vits_notrim_dp<σ>
# Qayta ishga tushirilsa, tugaganlari o'tkaziladi. Taxminan 2–3 soat (GPU).
#   bash scripts/eval_vits_notrim.sh
set -eo pipefail
PROJ=${PROJ:-$HOME/uz-tts-dataset-agent}
VITSENV=${VITSENV:-$HOME/vitsenv}
VITS_OUT=${VITS_OUT:-$HOME/vits_runs}
MAIN_VITS=${MAIN_VITS:-$(ls -d "$VITS_OUT"/vits_uzbek_feruza-* | tail -1)}
cd "$PROJ"
# shellcheck disable=SC1091
source "$VITSENV/bin/activate"
common=(--test testset_200/test.csv --ref-wav work/f5/ref.wav --asr Kotib/uzbek_stt_v1)

for t in 1h 2p5h 5h 10h 20h 30h; do
  out=paper/eval_size_notrim/vits_$t
  [ -f "$out/summary.csv" ] && { echo "[$t] tayyor — o'tkazildi"; continue; }
  run=$MAIN_VITS
  [ "$t" != 30h ] && run=$(ls -d "$VITS_OUT/vits_${t}-"* | tail -1)
  python paper/evaluate_vits.py --run-dir "$run" --checkpoints 50000,100000,150000,200000 --noise-scale-dp 0 \
    "${common[@]}" --out "$out"
done

for dp in 0.8 0.4 0; do
  out=paper/eval_vits_notrim_dp$dp
  [ -f "$out/summary.csv" ] && { echo "[asosiy σ_dp=$dp] tayyor — o'tkazildi"; continue; }
  python paper/evaluate_vits.py --run-dir "$MAIN_VITS" --checkpoints 200000,400000,650000,800000 \
    --noise-scale-dp "$dp" "${common[@]}" --out "$out"
done
echo "Tayyor. Keyin: python paper/pause_stats.py va python paper/data_size_results.py --vits-eval-dir paper/eval_size_notrim"
