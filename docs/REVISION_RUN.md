# Taqrizdan keyingi tajribalar: GPU mashinasida ishga tushirish

Bu papkadagi fayllar loyiha papkasi (`~/uz-tts-dataset-agent`, quyida PROJ) tuzilishida joylashgan.
Yangi fayllar: `paper/rescore.py`, `paper/make_ood_testset.py`, `paper/make_script_variants.py`,
`scripts/mms_ft_prepare.py`, `scripts/mms_ft_export.py`, `scripts/run_mms_ft.sh`, `scripts/run_revision_eval.sh`.
O'zgartirilgan (orqaga mos): `paper/evaluate.py` va `paper/evaluate_mms.py` (`--synth-test`),
`paper/error_analysis.py` (harf xatolari sonlari bilan), `paper/make_paper_figures.py` (3-rasm yorliqlari).

## 0. Kodni olish (bir marta)
Loyiha papkasi git klon emas, shuning uchun faqat shu yangi/o'zgargan fayllar ko'chiriladi:
```bash
cd ~ && (git -C uzbek-tts-data-requirements pull || git clone https://github.com/ilyoskaist/uzbek-tts-data-requirements)
cd ~/uz-tts-dataset-agent && tar czf ~/proj_paper_backup_$(date +%F).tgz paper/*.py scripts   # zaxira
R=~/uzbek-tts-data-requirements
for f in paper/rescore.py paper/make_ood_testset.py paper/make_script_variants.py paper/evaluate.py \
         paper/evaluate_mms.py paper/error_analysis.py paper/make_paper_figures.py \
         scripts/mms_ft_prepare.py scripts/mms_ft_export.py scripts/run_mms_ft.sh scripts/run_revision_eval.sh; do
  cp -v "$R/$f" "$f"
done
```

## 1. Takroriy o'qitishlar (GPU, ~6–7 kun) — avval berilgan buyruq
`run_seed_repeats.sh` bilan: VITS 1 h; F5+VITS 2.5 h va 5 h; seed 1, 2.

## 2. GPU band paytida qilsa bo'ladigan ishlar (GPU deyarli kerak emas)
```bash
cd ~/uz-tts-dataset-agent
bash scripts/run_mms_ft.sh setup                       # muhit, finetune-hf-vits, MMS diskriminatori (~1 GB yuklab olinadi)
STAGES="testsets" bash scripts/run_revision_eval.sh    # FLEURS test to'plami, promptlar, alifbo variantlari
```

## 3. Takrorlar tugagach (GPU)
```bash
cd ~/uz-tts-dataset-agent
nohup bash -c 'bash scripts/run_mms_ft.sh && bash scripts/run_revision_eval.sh' > ~/data_size_logs/rev_eval.log 2>&1 &
tail -f ~/data_size_logs/rev_eval.log
```
Taxminiy vaqt: MMS fine-tuning 6 ta hajm × 100k qadam (har biri ~5–8 soat, birinchi ishga tushirishda aniq tezlik
logda ko'rinadi), baholashlar ~1 kun. Keyin takroriy to'plamlar uchun MMS fine-tuning:
`TAGS="1h_s1 1h_s2 2p5h_s1 2p5h_s2 5h_s1 5h_s2" bash scripts/run_mms_ft.sh`.

## 4. Natijani menga yuborish
`run_revision_eval.sh` ning oxirgi bosqichi `~/tallip_rev_results.tar.gz` ni yaratadi (FeruzaSpeech matnlari va
audio yo'q, faqat raqamlar). Shu faylni yuklang. Takroriy o'qitish natijalari ham shu arxivga kiradi
(`paper/eval_size*/..._s1`, `_s2`).

## Muammo bo'lsa
* `run_mms_ft.sh setup` da `convert_original_discriminator_checkpoint.py` xatosi: logni yuboring.
* `mms_ft_export.py` "Kalitlar mos emas" desa: o'qitishning o'zi to'g'ri, faqat eksport tuzatilishi kerak — logni yuboring.
* VITS asosiy run papkasi topilmasa: `VITS_MAIN=~/vits_runs/<papka> bash scripts/run_revision_eval.sh`.
* Har bir bosqich qayta ishga tushirilsa, tugaganlarini o'tkazib yuboradi.
