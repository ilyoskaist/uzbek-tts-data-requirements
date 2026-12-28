#!/usr/bin/env bash
# TALLIP tuzatishi: qayta o'qitish talab qilmaydigan barcha baholashlar. Har bir bosqich takroriy ishga tushirishga
# chidamli: tayyor natijalar (summary.csv) qayta hisoblanmaydi.
#
#   bash scripts/run_revision_eval.sh                       # barcha bosqichlar
#   STAGES="testsets prompt" bash scripts/run_revision_eval.sh
#
# Bosqichlar:
#   testsets  FLEURS'dan FeruzaSpeech'dan tashqari 200 gap (testset_ood/), boshqa diktor promptlari (prompts_other/),
#             alifbo variantlari (testset_200/test_{new,cyr}*.csv)                                     [4, alifbo]
#   prompt    F5-TTS (1, 2.5, 5, 30 soat; 200k) boshqa diktor prompti bilan                           [2-e'tiroz]
#   ood       barcha tizimlar testset_ood da                                                          [4-e'tiroz]
#   alphabet  F5 30 h, VITS 800k, MMS-TTS: kirish yangi lotin va kirillda                              [alifbo]
#   rescore   barcha baholashlar MMS-1B-all bilan qayta + SIM yagona usulda                            [4, SIM]
#   letters   harf xatolari sonlari bilan (results_rev/)                                               [Table 8]
#   pack      natijalarni matnsiz arxivlash: ~/tallip_rev_results.tar.gz (menga yuborish uchun)
set -eo pipefail

PROJ=${PROJ:-$HOME/uz-tts-dataset-agent}
F5=${F5:-$HOME/F5-TTS}
F5ENV=${F5ENV:-$HOME/f5env}
VITSENV=${VITSENV:-$HOME/vitsenv}
VITS_OUT=${VITS_OUT:-$HOME/vits_runs}
VITS_MAIN=${VITS_MAIN:-$(ls -d "$VITS_OUT"/vits_uzbek_feruza-* 2>/dev/null | tail -1)}
STAGES=${STAGES:-"testsets prompt ood alphabet rescore letters pack"}
SIZES="1h 2p5h 5h 10h 20h"
R=paper/eval_rev
cd "$PROJ"
has() { [[ " $STAGES " == *" $1 "* ]]; }
f5ck() { [ "$1" = 30h ] && echo "$F5/ckpts/uzbek_feruza" || echo "$F5/ckpts/uzbek_feruza_$1"; }
f5voc() { [ "$1" = 30h ] && echo "$F5/data/uzbek_feruza_pinyin/vocab.txt" || echo "$F5/data/uzbek_feruza_$1_pinyin/vocab.txt"; }
vitsrun() { [ "$1" = 30h ] && echo "$VITS_MAIN" || ls -d "$VITS_OUT/vits_$1-"* | tail -1; }
act() { deactivate 2>/dev/null || true; source "$1/bin/activate"; }   # shellcheck disable=SC1091
[ -n "$VITS_MAIN" ] || { echo "VITS asosiy run topilmadi: VITS_MAIN=... bering"; exit 1; }
echo "VITS asosiy run: $VITS_MAIN"

if has testsets; then
  act "$VITSENV"
  [ -f testset_ood/test.csv ] || python paper/make_ood_testset.py --n 200 --out testset_ood
  [ -f prompts_other/other2.wav ] || python paper/make_ood_testset.py --prompts --out prompts_other
  [ -f testset_200/test_cyr_frontend.csv ] || python paper/make_script_variants.py --test testset_200/test.csv
fi

if has prompt; then
  act "$F5ENV"
  for p in other1 other2; do
    for t in 1h 2p5h 5h 30h; do
      out=$R/prompt_$p/f5_$t
      [ -f "$out/summary.csv" ] || python paper/evaluate.py --ckpt-dir "$(f5ck $t)" --vocab "$(f5voc $t)" \
        --test testset_200/test.csv --ref-wav prompts_other/$p.wav --ref-text prompts_other/$p.txt \
        --checkpoints 200000 --asr Kotib/uzbek_stt_v1 --out "$out"
    done
  done
fi

if has ood; then
  act "$F5ENV"
  for t in $SIZES 30h; do
    cks=200000; [ "$t" = 30h ] && cks=200000,last
    out=$R/ood/f5_$t
    [ -f "$out/summary.csv" ] || python paper/evaluate.py --ckpt-dir "$(f5ck $t)" --vocab "$(f5voc $t)" \
      --test testset_ood/test.csv --ref-wav work/f5/ref.wav --ref-text work/f5/ref.txt \
      --checkpoints $cks --asr Kotib/uzbek_stt_v1 --out "$out"
  done
  act "$VITSENV"
  for t in $SIZES 30h; do
    cks=200000; [ "$t" = 30h ] && cks=200000,800000
    out=$R/ood/vits_$t
    [ -f "$out/summary.csv" ] || python paper/evaluate_vits.py --run-dir "$(vitsrun $t)" --test testset_ood/test.csv \
      --ref-wav work/f5/ref.wav --checkpoints $cks --noise-scale-dp 0 --asr Kotib/uzbek_stt_v1 --out "$out"
  done
  [ -f $R/ood/mms/summary.csv ] || python paper/evaluate_mms.py --test testset_ood/test.csv --ref-wav work/f5/ref.wav \
    --asr Kotib/uzbek_stt_v1 --out $R/ood/mms
fi

if has alphabet; then
  for v in new cyr; do
    act "$F5ENV"
    [ -f $R/script_$v/f5/summary.csv ] || python paper/evaluate.py --ckpt-dir "$(f5ck 30h)" --vocab "$(f5voc 30h)" \
      --test testset_200/test.csv --synth-test testset_200/test_${v}_frontend.csv --ref-wav work/f5/ref.wav \
      --ref-text work/f5/ref.txt --checkpoints last --asr Kotib/uzbek_stt_v1 --out $R/script_$v/f5
    act "$VITSENV"
    [ -f $R/script_$v/vits/summary.csv ] || python paper/evaluate_vits.py --run-dir "$VITS_MAIN" \
      --test testset_200/test.csv --synth-test testset_200/test_${v}_frontend.csv --ref-wav work/f5/ref.wav \
      --checkpoints 800000 --noise-scale-dp 0 --asr Kotib/uzbek_stt_v1 --out $R/script_$v/vits
    [ -f $R/script_$v/mms/summary.csv ] || python paper/evaluate_mms.py --test testset_200/test.csv \
      --synth-test testset_200/test_${v}_frontend.csv --ref-wav work/f5/ref.wav --asr Kotib/uzbek_stt_v1 \
      --out $R/script_$v/mms
  done
fi

if has rescore; then
  act "$VITSENV"
  KEEP="ground_truth,model_200000,model_last,vits_200000_dp0,vits_800000_dp0,vits_800000_dp0.8,mms_uzb"
  dirs=$(ls -d paper/eval_kotib paper/eval_vits_notrim_dp0 paper/eval_vits_notrim_dp0.8 paper/eval_mms_kotib \
         paper/eval_size/f5_* paper/eval_size_notrim/vits_* $R/ood/* $R/prompt_*/* $R/mmsft/*/* 2>/dev/null || true)
  for d in $dirs; do
    [ -f "$d/per_utt.csv" ] || continue
    out=$R/asr_mms1b/${d#paper/}
    keep=$KEEP; [[ "$d" == *mmsft* ]] && keep="ground_truth,$(basename "$d" | sed 's/^/mmsft_/')"
    [ -f "$out/summary.csv" ] || python paper/rescore.py --eval-dir "$d" --out "$out" --sim-ref work/f5/ref.wav \
      --checkpoints "$keep" || echo "DIQQAT: $d qayta baholanmadi"
  done
fi

if has letters; then
  act "$VITSENV"
  python paper/error_analysis.py --out results_rev
fi

if has pack; then
  act "$VITSENV"
  python - <<'PY'
import csv, glob, os, tarfile, io
out = os.path.expanduser("~/tallip_rev_results.tar.gz")
drop = {"text", "hyp", "gt_path", "gen_path"}            # FeruzaSpeech matnlari va yo'llar arxivga kirmaydi
files = sorted(glob.glob("paper/eval_rev/**/summary.csv", recursive=True)
               + glob.glob("paper/eval_rev/**/per_utt.csv", recursive=True)
               + glob.glob("paper/eval_size*/**/summary.csv", recursive=True)
               + glob.glob("paper/eval_size*/*_s[0-9]/per_utt.csv")
               + glob.glob("results_rev/*.csv") + glob.glob("testset_*/script_variants_report.csv"))
with tarfile.open(out, "w:gz") as tf:
    for f in files:
        if f.endswith("per_utt.csv"):
            rows = list(csv.DictReader(open(f, encoding="utf-8")))
            keys = [k for k in (rows[0].keys() if rows else []) if k not in drop]
            buf = io.StringIO(); w = csv.DictWriter(buf, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
            data = buf.getvalue().encode()
        elif f.endswith("script_variants_report.csv"):
            rows = list(csv.DictReader(open(f, encoding="utf-8")))
            buf = io.StringIO(); w = csv.writer(buf); w.writerow(["variant", "utt_id", "char_diff_scored"])
            w.writerows([[r["variant"], r["utt_id"], r["char_diff_scored"]] for r in rows]); data = buf.getvalue().encode()
        else:
            data = open(f, "rb").read()
        ti = tarfile.TarInfo(f); ti.size = len(data); tf.addfile(ti, io.BytesIO(data))
print(f"{len(files)} fayl -> {out}")
PY
fi
echo "Tayyor: $STAGES"
