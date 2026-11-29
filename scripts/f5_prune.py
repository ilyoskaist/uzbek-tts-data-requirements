"""F5 checkpoint'idan faqat EMA og'irliklarini ajratib, ~1.3 GB .safetensors qiladi (inference uchun).

  python ~/uz-tts-dataset-agent/scripts/f5_prune.py ckpts/uzbek_feruza/model_last.pt ckpts/uzbek_feruza/uzbek_feruza.safetensors

F5 muhitida ishga tushiring (torch va safetensors kerak). Natijani f5-tts_infer-cli --ckpt_file ga bering.
"""
import sys

import torch
from safetensors.torch import save_file


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    ck = torch.load(src, map_location="cpu", weights_only=True)
    ema = ck.get("ema_model_state_dict")
    if ema is None:
        sys.exit("checkpoint ichida ema_model_state_dict yo'q")
    save_file({k: v.contiguous() for k, v in ema.items()}, dst)
    print(f"saqlandi: {dst} (update {ck.get('update')})")


if __name__ == "__main__":
    main()
