"""finetune-hf-vits oraliq checkpoint'ini (accelerate save_state) inferens uchun VitsModel papkasiga o'tkazish.

  python scripts/mms_ft_export.py --run ~/mmsft_runs/1h --step 25000 [--out ~/mmsft_runs/1h/export-25000]

run_vits_finetuning.py oraliq checkpoint'larni (checkpoint-<qadam>/) faqat o'qitish holati sifatida saqlaydi:
model.safetensors — weight norm qo'yilgan generator (diskriminatorsiz). Bu skript o'qitish skripti oxiridagi
amallarni takrorlaydi: model -> weight norm -> holatni yuklash -> weight norm'ni olib tashlash -> save_pretrained.
Tokenizer va feature extractor <run> papkasidan (o'qitish boshida saqlangan) nusxalanadi.
Tekshiruv: generator kalitlari to'liq mos kelishi shart (diskriminator kalitlaridan boshqa hech narsa yetishmasligi kerak).
FTVITS — finetune-hf-vits klon papkasi (standart ~/finetune-hf-vits).
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="o'qitish output_dir")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--base", default=os.path.expanduser("~/mms_uzb_train"), help="o'qitish boshlangan model")
    ap.add_argument("--out")
    ap.add_argument("--ftvits", default=os.environ.get("FTVITS", os.path.expanduser("~/finetune-hf-vits")))
    a = ap.parse_args(argv)

    sys.path.insert(0, a.ftvits)
    import torch
    from safetensors.torch import load_file
    from utils import VitsModelForPreTraining

    run = os.path.expanduser(a.run)
    ck = os.path.join(run, f"checkpoint-{a.step}")
    out = os.path.expanduser(a.out or os.path.join(run, f"export-{a.step}"))
    st = os.path.join(ck, "model.safetensors")
    if not os.path.exists(st):
        sys.exit(f"{st} topilmadi")

    model = VitsModelForPreTraining.from_pretrained(os.path.expanduser(a.base))
    model.decoder.apply_weight_norm()
    for flow in model.flow.flows:
        torch.nn.utils.weight_norm(flow.conv_pre)
        torch.nn.utils.weight_norm(flow.conv_post)
    disc = model.discriminator
    del model.discriminator
    state = load_file(st)
    res = model.load_state_dict(state, strict=False)
    if res.missing_keys or res.unexpected_keys:
        sys.exit(f"Kalitlar mos emas: yetishmaydi {res.missing_keys[:5]}..., ortiqcha {res.unexpected_keys[:5]}...")
    model.decoder.remove_weight_norm()
    for flow in model.flow.flows:
        torch.nn.utils.remove_weight_norm(flow.conv_pre)
        torch.nn.utils.remove_weight_norm(flow.conv_post)
    model.discriminator = disc          # save_pretrained uchun (VitsModel yuklaganda e'tiborga olinmaydi)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    for f in glob.glob(os.path.join(run, "*.json")) + glob.glob(os.path.join(run, "*.txt")):
        if os.path.basename(f) not in ("config.json",):
            shutil.copy2(f, out)
    from transformers import VitsModel
    VitsModel.from_pretrained(out)      # yuklanishini tekshirish
    print(f"Tayyor: {out}")


if __name__ == "__main__":
    main()
