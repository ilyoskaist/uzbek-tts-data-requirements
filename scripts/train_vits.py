"""VITS modelini o'zbek datasetida noldan o'qitish (coqui-tts, Idiap fork).

vitsenv muhitida, yangi kompyuterda ishga tushiring:

  python scripts/train_vits.py --data work/vits --out ~/vits_runs
  python scripts/train_vits.py --continue-path ~/vits_runs/vits_uzbek_feruza-<sana>   # to'xtagan joydan davom
  python scripts/train_vits.py --out ~/vits_runs --resume      # tok o'chgandan keyin: oxirgi papkadan davom

  --batch 32           GPU xotirasiga qarab (32 GB uchun 32; OOM bo'lsa 24 yoki 16)
  --precision bf16     RTX 30/40/50 uchun bf16, eski kartalarda fp16, muammo bo'lsa fp32
  --max-steps 800000   taxminiy qadamlar soni (epoch soni shundan hisoblanadi)
  --dry-run            16 ta klipda 1 epoch o'qitib chiqadi (o'rnatishni tez tekshirish)
  --backup-step 5000   har shu qadamda zaxira checkpoint (tok o'chsa yo'qotish shundan oshmaydi);
                       --save-step qadamdagi checkpoint'lar doimiy saqlanadi, zaxiralardan faqat oxirgi 2 tasi

Matn harflar bo'yicha kiradi (fonemasiz): o'zbek lotin yozuvi deyarli fonetik va F5 ham shunday o'qitilgan.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

TEST_SENTENCES = [
    "assalomu alaykum! bugun havo juda yaxshi, quyosh charaqlab turibdi.",
    "kitob o'qish insonning fikrlash doirasini kengaytiradi va so'z boyligini oshiradi.",
    "ertaga soat to'qqizda yig'ilish boshlanadi, iltimos, kechikmang.",
    "g'alaba qozongan jamoa a'zolari muxlislarga minnatdorchilik bildirdi.",
]


def test_sentences(chars):
    """Lug'atda yangi alifbo harflari (ö ğ ş ç) bo'lsa, sinov gaplari ham yangi lotinga o'tkaziladi."""
    if any(c in chars.get("characters", "") for c in "öğşç"):
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from uztts.text.alphabet import to_new_latin
        keep = set(chars["characters"]) | set(chars.get("punctuations", "")) | {" "}
        return ["".join(c for c in to_new_latin(t) if c in keep) for t in TEST_SENTENCES]
    return TEST_SENTENCES


def patch_audio_loading():
    """torch>=2.9 da torchaudio.load torchcodec talab qiladi; audio soundfile bilan o'qiladi."""
    import soundfile as sf
    import torch
    import TTS.tts.models.vits as vits_mod

    def load_audio(path):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(x.T.copy()).clamp_(-1.0, 1.0), sr

    vits_mod.load_audio = load_audio


def build_config(a, chars):
    from TTS.config.shared_configs import BaseAudioConfig
    from TTS.tts.configs.shared_configs import BaseDatasetConfig, CharactersConfig
    from TTS.tts.configs.vits_config import VitsConfig

    data = os.path.abspath(os.path.expanduser(a.data))
    dataset = BaseDatasetConfig(formatter="ljspeech", meta_file_train=a.meta_train,
                                meta_file_val="metadata_val.csv", path=data, language="uz")
    audio = BaseAudioConfig(sample_rate=a.sr, win_length=1024, hop_length=256, fft_size=1024,
                            num_mels=80, mel_fmin=0, mel_fmax=None)
    characters = CharactersConfig(characters_class="TTS.tts.models.vits.VitsCharacters", pad="<PAD>", eos="<EOS>",
                                  bos="<BOS>", blank="<BLNK>", characters=chars["characters"],
                                  punctuations=chars["punctuations"], phonemes=None, is_unique=True,
                                  is_sorted=True)
    from TTS.tts.configs.vits_config import VitsArgs
    # sintez shovqini asl VITS maqolasidagidek (coqui standarti noise_scale_dp=1.0)
    model_args = VitsArgs(inference_noise_scale=0.667, inference_noise_scale_dp=0.8, length_scale=1.0)
    return VitsConfig(
        model_args=model_args,
        audio=audio,
        run_name=a.run_name,
        batch_size=a.batch,
        eval_batch_size=8,
        batch_group_size=5,
        num_loader_workers=a.workers,
        num_eval_loader_workers=2,
        run_eval=True,
        test_delay_epochs=-1,
        epochs=1,
        text_cleaner="basic_cleaners",
        use_phonemes=False,
        characters=characters,
        add_blank=True,
        compute_input_seq_cache=True,
        min_audio_len=int(0.5 * a.sr),
        max_audio_len=int(a.max_dur * a.sr),
        print_step=50,
        plot_step=100,
        print_eval=False,
        save_step=a.save_step,
        save_n_checkpoints=a.keep,
        save_best_after=a.save_step,
        mixed_precision=a.precision != "fp32",
        precision=a.precision if a.precision != "fp32" else "fp16",
        output_path=os.path.abspath(os.path.expanduser(a.out)),
        datasets=[dataset],
        test_sentences=[[s] for s in test_sentences(chars)],
        cudnn_benchmark=False,
        dashboard_logger="tensorboard",
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="work/vits", help="export_vits.py natijasi")
    ap.add_argument("--out", default="~/vits_runs")
    ap.add_argument("--run-name", default="vits_uzbek_feruza")
    ap.add_argument("--continue-path", help="to'xtagan o'qitish papkasi (davom ettirish uchun)")
    ap.add_argument("--resume", action="store_true", help="--out dagi eng oxirgi papkadan davom ettirish")
    ap.add_argument("--backup-step", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=800000)
    ap.add_argument("--save-step", type=int, default=50000)
    ap.add_argument("--keep", type=int, default=16, help="saqlanadigan checkpoint'lar soni (har biri ~1 GB)")
    ap.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--max-dur", type=float, default=20.5)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--meta-train", default="metadata.csv",
                    help="o'qitish ro'yxati (maʼlumot hajmi tajribasi: metadata_1h.csv va h.k.)")
    ap.add_argument("--light-eval", action="store_true",
                    help="har epochdagi eval, test sintezi va best_model saqlashni o'chiradi (kichik to'plamlar uchun)")
    ap.add_argument("--step-lr-ref", type=int, default=0,
                    help="LR'ni har epoch emas, har qadamda kamaytirish; qiymat — asosiy o'qitishdagi qadam/epoch "
                         "(243). Shunda kichik to'plamda ham LR qadamlar bo'yicha 30 soatlik o'qitishdagidek kamayadi")
    a = ap.parse_args(argv)

    patch_audio_loading()
    from trainer import Trainer, TrainerArgs
    from TTS.tts.configs.vits_config import VitsConfig
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.models.vits import Vits

    if a.resume and not a.continue_path:
        a.continue_path = latest_run(os.path.expanduser(a.out), a.run_name)
    if a.continue_path:
        drop_broken_checkpoints(os.path.expanduser(a.continue_path))
        config = VitsConfig()
        config.load_json(os.path.join(os.path.expanduser(a.continue_path), "config.json"))
        targs = TrainerArgs(continue_path=os.path.expanduser(a.continue_path))
    else:
        chars_path = os.path.join(os.path.expanduser(a.data), "characters.json")
        if not os.path.exists(chars_path):
            sys.exit(f"{chars_path} topilmadi — avval scripts/export_vits.py ni ishga tushiring")
        chars = json.load(open(chars_path, encoding="utf-8"))
        config = build_config(a, chars)
        targs = TrainerArgs()
    train_samples, eval_samples = load_tts_samples(config, eval_split=True)
    if a.dry_run:
        train_samples, eval_samples = train_samples[:16], eval_samples[:4]
        config.test_sentences = config.test_sentences[:1]
        config.print_step = 1
        config.epochs = 1
        config.run_name += "_sinov"
    else:
        # Trainer epoch bo'yicha ishlaydi: kerakli qadamlar sonini epoch'ga aylantiramiz
        steps_per_epoch = max(1, len(train_samples) // config.batch_size)
        # +1 epoch: max_steps qadamdagi checkpoint ham albatta saqlansin (saqlash qadam tugashidan oldin tekshiriladi)
        config.epochs = math.ceil(a.max_steps / steps_per_epoch) + 1
        print(f"[vits] {steps_per_epoch} qadam/epoch, {config.epochs} epoch ≈ {a.max_steps} qadam")
        # zaxira har backup_step da; o'chirishni Trainer emas, keep_milestones boshqaradi
        config.save_step = min(a.backup_step, a.save_step)
        config.save_n_checkpoints = 10 ** 6
        if a.light_eval:
            config.run_eval = False
            config.test_delay_epochs = 10 ** 9
            config.save_best_after = 10 ** 12
        if a.step_lr_ref:
            # 30 soatlik o'qitishda: har epochda ×0.999875, epochda 243 qadam -> har qadamda ×0.999875^(1/243)
            gamma = 0.999875 ** (1.0 / a.step_lr_ref)
            config.scheduler_after_epoch = False
            config.lr_scheduler_gen_params = {"gamma": gamma, "last_epoch": -1}
            config.lr_scheduler_disc_params = {"gamma": gamma, "last_epoch": -1}
            print(f"[vits] LR har qadamda ×{gamma:.10f} (asosiy o'qitishdagi {a.step_lr_ref} qadam/epoch ga teng)")
    model = Vits.init_from_config(config)
    n_params = sum(p.numel() for p in model.parameters())
    gen_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("disc."))
    print(f"[vits] o'qitish: {len(train_samples)} klip, eval: {len(eval_samples)} klip, "
          f"lug'at: {model.tokenizer.characters.num_chars} belgi, parametrlar: {gen_params / 1e6:.1f}M "
          f"(generator), {n_params / 1e6:.1f}M (diskriminator bilan)")

    trainer = Trainer(targs, config, config.output_path, model=model, train_samples=train_samples,
                      eval_samples=eval_samples)
    if not a.dry_run:
        # epoch sonini haqiqiy DataLoader bo'yicha qayta hisoblaymiz: u drop_last=False va uzunlik filtri bilan
        # ishlaydi, shuning uchun len(train_samples) // batch_size qadam/epochni kam ko'rsatib, o'qitish
        # max_steps dan ancha oshib ketardi (1 soatlik to'plamda 6 o'rniga 7 qadam/epoch -> ~233k qadam)
        try:
            spe = len(trainer.get_train_dataloader(trainer.train_samples, verbose=False))
            trainer.config.epochs = math.ceil(a.max_steps / spe) + 1
            print(f"[vits] haqiqiy {spe} qadam/epoch -> {trainer.config.epochs} epoch ≈ {trainer.config.epochs * spe} qadam")
        except Exception as e:  # hisoblab bo'lmasa — eski (ortiqcha, lekin xavfsiz) epoch soni qoladi
            print(f"[vits] qadam/epochni aniqlab bo'lmadi ({e}); {trainer.config.epochs} epoch qoldi")
        keep_milestones(trainer, a.save_step, a.keep)
    trainer.fit()


def checkpoints(run_dir):
    out = {}
    for p in glob.glob(os.path.join(run_dir, "checkpoint_*.pth")):
        m = re.match(r"checkpoint_(\d+)\.pth$", os.path.basename(p))
        if m:
            out[int(m.group(1))] = p
    return out


def latest_run(out_dir, run_name):
    runs = [d for d in glob.glob(os.path.join(out_dir, run_name + "-*")) if checkpoints(d)]
    if not runs:
        sys.exit(f"{out_dir} da checkpoint'i bor {run_name}-* papka topilmadi")
    run = max(runs, key=lambda d: max(checkpoints(d)))
    print(f"[vits] davom ettiriladi: {run}")
    return run


def drop_broken_checkpoints(run_dir):
    """Tok o'chganda oxirgi fayl chala yozilgan bo'lishi mumkin: o'qib bo'lmasa, chetga olinadi."""
    import torch
    for step in sorted(checkpoints(run_dir), reverse=True):
        path = checkpoints(run_dir)[step]
        try:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if "model" in ck and "optimizer" in ck:
                print(f"[vits] oxirgi butun checkpoint: {os.path.basename(path)}")
                return
        except Exception as e:  # chala yoki buzilgan fayl
            print(f"[vits] {os.path.basename(path)} buzilgan ({type(e).__name__}) -> .broken")
        os.replace(path, path + ".broken")
    sys.exit("Butun checkpoint qolmadi — o'qitishni boshidan boshlang")


def keep_milestones(trainer, every, keep):
    """Har saqlashdan keyin: every ga karrali checkpoint'lardan oxirgi keep tasi + eng yangi 2 ta zaxira qoladi."""
    orig = trainer.save_checkpoint

    def save_checkpoint():
        orig()
        found = checkpoints(trainer.output_path)
        steps = sorted(found)
        milestones = [s for s in steps if s % every == 0][-keep:]
        for s in steps:
            if s not in milestones and s not in steps[-2:]:
                os.remove(found[s])

    trainer.save_checkpoint = save_checkpoint


if __name__ == "__main__":
    main()
