"""MMS-TTS (o'zbek, kirill) ni fine-tuning qilish uchun ma'lumot: VITS qism to'plamidan audiofolder papkasi.

  python scripts/mms_ft_prepare.py --vits work/vits --tag 1h --out ~/mmsft_data/1h
  python scripts/mms_ft_prepare.py --vits work/vits --tag 30h --out ~/mmsft_data/30h    # to'liq to'plam (metadata.csv)

Kirish:  work/vits/metadata_<tag>.csv (LJSpeech: id|matn|matn), wavlar work/vits/wavs/<id>.wav (22.05 kHz).
Chiqish: <out>/metadata.csv (file_name,text) va <out>/wavs/<id>.wav (asl faylga symlink).
Matn: paper/evaluate_mms.mms_text — aynan MMS-TTS baholashidagi kabi: normallashtirish -> lotin->kirill -> kichik harf.
Audio 16 kHz ga o'qitish skriptining o'zida o'tkaziladi (feature extractor).
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.evaluate_mms import MODEL_ID, mms_text  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vits", default="work/vits")
    ap.add_argument("--tag", required=True, help="1h, 2p5h, 5h, 10h, 20h, 1h_s1, ... yoki 30h (to'liq to'plam)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=MODEL_ID, help="lug'atni tekshirish uchun")
    a = ap.parse_args(argv)

    meta = os.path.join(a.vits, "metadata.csv" if a.tag == "30h" else f"metadata_{a.tag}.csv")
    if not os.path.exists(meta):
        sys.exit(f"{meta} topilmadi")
    out = os.path.expanduser(a.out)
    os.makedirs(os.path.join(out, "wavs"), exist_ok=True)
    rows, missing = [], 0
    for line in open(meta, encoding="utf-8"):
        parts = line.rstrip("\n").split("|")
        if len(parts) < 2:
            continue
        uid, text = parts[0], parts[1]
        src = os.path.abspath(os.path.join(a.vits, "wavs", uid + ".wav"))
        if not os.path.exists(src):
            missing += 1
            continue
        dst = os.path.join(out, "wavs", uid + ".wav")
        if not os.path.lexists(dst):
            os.symlink(src, dst)
        rows.append((f"wavs/{uid}.wav", mms_text(text)))
    if missing:
        print(f"DIQQAT: {missing} ta wav topilmadi")
    with open(os.path.join(out, "metadata.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "text"])
        w.writerows(rows)

    try:
        from transformers import VitsTokenizer
        vocab = set(VitsTokenizer.from_pretrained(a.tokenizer).get_vocab())
        unk = collections.Counter(c for _, t in rows for c in t if c not in vocab and c != " ")
        print(f"Lug'atda yo'q belgilar: {dict(unk.most_common(20)) or 'yo`q'}")
    except Exception as e:  # transformers yo'q yoki tarmoq — tekshiruvsiz davom
        print(f"(lug'at tekshirilmadi: {e})")
    print(f"Tayyor: {len(rows)} gap -> {out}/metadata.csv; misol: {rows[0][1][:80]}")


if __name__ == "__main__":
    main()
