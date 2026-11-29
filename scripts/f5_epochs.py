"""F5 fine-tuning'da kerakli qadamlar soniga yetish uchun nechta epoch kerakligini hisoblaydi.

  python scripts/f5_epochs.py ~/F5-TTS/data/uzbek_feruza_1h_pinyin --updates 227200

F5 trainer qadamlarni epoch orqali beradi va learning rate'ni (epoch × epochdagi batch'lar) qadam davomida
chiziqli kamaytiradi. Bu skript F5'ning DynamicBatchSampler mantiqini aynan takrorlaydi (duration.json,
24 kHz, hop 256, batch 9600 kadr, max 64 gap) va epochdagi batch'lar sonini topadi.
Natija: epochlar soni (stdout'ning oxirgi satri) — run_data_size.sh shundan foydalanadi.
"""
from __future__ import annotations

import argparse
import json
import math
import os


def batches_per_epoch(durations, frames_threshold=9600, max_samples=64, sr=24000, hop=256):
    frames = sorted(d * sr / hop for d in durations)
    n, batch, acc = 0, 0, 0.0
    for fl in frames:
        if acc + fl <= frames_threshold and (max_samples == 0 or batch < max_samples):
            batch += 1
            acc += fl
        else:
            if batch:
                n += 1
            batch, acc = (1, fl) if fl <= frames_threshold else (0, 0.0)
    return n + (1 if batch else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", help="F5 dataset papkasi (duration.json bor)")
    ap.add_argument("--updates", type=int, default=227200)
    ap.add_argument("--batch", type=int, default=9600)
    ap.add_argument("--max-samples", type=int, default=64)
    a = ap.parse_args()
    durs = json.load(open(os.path.join(os.path.expanduser(a.data_dir), "duration.json"), encoding="utf-8"))["duration"]
    b = batches_per_epoch(durs, a.batch, a.max_samples)
    ep = math.ceil(a.updates / b)
    print(f"{len(durs)} gap, {sum(durs) / 3600:.2f} soat, {b} batch/epoch -> {ep} epoch = {ep * b} qadam")
    print(ep)


if __name__ == "__main__":
    main()
