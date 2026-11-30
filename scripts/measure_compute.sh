#!/usr/bin/env bash
# Maqola uchun hisoblash xarajati: o'qitish GPU vaqti, GPU xotirasi, FLOPs va sintez tezligi.
#
#   bash scripts/measure_compute.sh time     # o'qitish vaqti loglardan — GPU kerak emas, hozir ishlatsa bo'ladi
#   bash scripts/measure_compute.sh probe    # xotira + FLOPs: GPU BO'SH bo'lishi kerak (~15 daqiqa)
#   bash scripts/measure_compute.sh table    # jadval
#   bash scripts/measure_compute.sh all
#
# Natija: paper/compute_cost/ (shu papkani arxivlab yuboring).
set -eo pipefail
PROJ=${PROJ:-$HOME/uz-tts-dataset-agent}
F5=${F5:-$HOME/F5-TTS}
F5ENV=${F5ENV:-$HOME/f5env}
VITSENV=${VITSENV:-$HOME/vitsenv}
F5_DATASET=${F5_DATASET:-uzbek_feruza}      # 30 soatlik F5 maʼlumoti: $F5/data/${F5_DATASET}_pinyin
OUT=$PROJ/paper/compute_cost
mkdir -p "$OUT"
cd "$PROJ"
what=${1:-all}

if [[ $what == time || $what == all ]]; then
  # shellcheck disable=SC1091
  source "$VITSENV/bin/activate"
  python paper/compute_cost.py train-time --vits "$HOME/vits_runs/vits_*" --f5-runs "$F5/runs" --f5-ckpts "$F5/ckpts" \
    --out "$OUT/train_time.json" | tee "$OUT/train_time.log"
  python paper/compute_cost.py synth --out "$OUT/synth.json" \
    --csv "F5-TTS=paper/eval_f5_rtf/per_utt.csv:model_last" \
    --csv "VITS=paper/eval_vits_notrim_dp0/per_utt.csv:vits_800000_dp0" \
    --csv "MMS-TTS=paper/eval_mms_kotib/per_utt.csv" || echo "(sintez: per_utt.csv topilmadi — o'tkazildi)"
  deactivate
fi

if [[ $what == probe || $what == all ]]; then
  busy=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
  if [[ -n $busy && -z $FORCE ]]; then
    echo "GPU band:"; echo "$busy"
    echo "Boshqa o'qitish tugaguncha kuting (yoki uni to'xtatib, keyin --resume bilan davom ettiring)."
    exit 1
  fi
  # shellcheck disable=SC1091
  source "$VITSENV/bin/activate"
  python paper/cost_probe.py vits --data work/vits --out-json "$OUT/probe_vits.json" 2>&1 | tee "$OUT/probe_vits.log"
  deactivate
  # shellcheck disable=SC1091
  source "$F5ENV/bin/activate"
  python paper/cost_probe.py f5 --dataset "$F5_DATASET" --out-json "$OUT/probe_f5.json" 2>&1 | tee "$OUT/probe_f5.log"
  deactivate
fi

if [[ $what == table || $what == all ]]; then
  # shellcheck disable=SC1091
  source "$VITSENV/bin/activate"
  python paper/compute_cost.py table --dir "$OUT"
  deactivate
fi
echo "Tayyor. Yuboring: tar czf ~/compute_cost.tar.gz -C $PROJ/paper compute_cost"
