"""uztts datasetini F5-TTS fine-tuning formatiga o'tkazadi.

  python scripts/export_f5.py --dataset work/dataset --out work/f5 \
      [--vocab ~/F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt] [--holdout 20]

Natija (work/f5/):
  metadata.csv        F5 formati: "audio_file|text", mutlaq yo'llar (prepare_csv_wavs.py kutgandek)
  test.csv            o'qitishga kirmagan sinov kliplari
  ref.wav, ref.txt    sintez uchun namuna ovoz (6–9 s) va uning matni
  test_sentences.txt  sinov uchun yangi gaplar
Matn: sonlar so'zda (normalized_text), oʻ/gʻ va tutuq belgisi oddiy ' ga, qo'shtirnoqlar olib tashlanadi.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import shutil
import sys

TEST_SENTENCES = [
    "Assalomu alaykum! Bugun havo juda yaxshi, quyosh charaqlab turibdi.",
    "Oʻzbekiston poytaxti Toshkent shahri boʻlib, unda uch milliondan ortiq aholi yashaydi.",
    "Kitob oʻqish insonning fikrlash doirasini kengaytiradi va soʻz boyligini oshiradi.",
    "Ertaga soat toʻqqizda yigʻilish boshlanadi, iltimos, kechikmang.",
    "Gʻalaba qozongan jamoa a'zolari muxlislarga minnatdorchilik bildirdi.",
]


def f5_text(text: str) -> str:
    text = re.sub("[ʻʼ‘’`´]", "'", text)   # oʻ gʻ ʼ -> '
    text = re.sub('["“”«»]', "", text)            # qo'shtirnoqlar talaffuz qilinmaydi
    text = text.replace(";", ",").replace("|", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,!?:…])", r"\1", text)
    return text


def load_vocab(path: str | None) -> set[str] | None:
    if not path:
        return None
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        return {line[:-1] if line.endswith("\n") else line for line in f}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="work/dataset")
    ap.add_argument("--out", default="work/f5")
    ap.add_argument("--vocab", help="F5 pretrained vocab.txt (lug'atda yo'q belgilarni tekshirish uchun)")
    ap.add_argument("--holdout", type=int, default=20, help="o'qitishdan chetda qoladigan sinov kliplari soni")
    ap.add_argument("--max-dur", type=float, default=29.0, help="F5 30 s dan uzun kliplarni tashlaydi")
    a = ap.parse_args(argv)

    meta = os.path.join(a.dataset, "metadata_full.jsonl")
    if not os.path.exists(meta):
        sys.exit(f"{meta} topilmadi — avval `python -m uztts.cli build ...` ni ishga tushiring")
    rows = [json.loads(line) for line in open(meta, encoding="utf-8") if line.strip()]
    wav_dir = os.path.abspath(os.path.join(a.dataset, "wavs"))
    vocab = load_vocab(a.vocab)

    items, unknown = [], collections.Counter()
    for r in rows:
        if r["duration_s"] > a.max_dur or r["duration_s"] < 0.5:
            continue
        wav = os.path.join(wav_dir, f"{r['id']}.wav")
        if not os.path.exists(wav):
            continue
        t = f5_text(r["normalized_text"])
        if vocab is not None:
            bad = [c for c in t if c not in vocab]
            if bad:
                unknown.update(bad)
                t = "".join(c if c in vocab else " " for c in t)
                t = re.sub(r"\s+", " ", t).strip()
        if t:
            items.append({"wav": wav, "text": t, "dur": r["duration_s"]})

    # Sinov to'plami: 4–10 s kliplardan tasodifiy (takrorlanuvchan) tanlov
    rnd = random.Random(0)
    cand = [i for i, it in enumerate(items) if 4 <= it["dur"] <= 10]
    hold = set(rnd.sample(cand, min(a.holdout, len(cand))))
    train = [it for i, it in enumerate(items) if i not in hold]
    test = [items[i] for i in sorted(hold)]

    os.makedirs(a.out, exist_ok=True)
    for name, data in (("metadata.csv", train), ("test.csv", test)):
        with open(os.path.join(a.out, name), "w", encoding="utf-8", newline="\n") as f:
            f.write("audio_file|text\n")
            for it in data:
                f.write(f"{it['wav']}|{it['text']}\n")

    # Namuna ovoz: sinov to'plamidan 6–9 s, o'rtacha uzunlikdagi klip
    refs = sorted([it for it in test if 6 <= it["dur"] <= 9], key=lambda x: abs(x["dur"] - 7.5)) or test
    if refs:
        shutil.copy2(refs[0]["wav"], os.path.join(a.out, "ref.wav"))
        with open(os.path.join(a.out, "ref.txt"), "w", encoding="utf-8") as f:
            f.write(refs[0]["text"])
    with open(os.path.join(a.out, "test_sentences.txt"), "w", encoding="utf-8") as f:
        f.write(" ".join(f5_text(s) for s in TEST_SENTENCES) + "\n")

    hours = sum(it["dur"] for it in train) / 3600
    chars = sorted({c for it in train for c in it["text"]})
    print(f"O'qitish: {len(train)} klip, {hours:.2f} soat  ->  {os.path.join(a.out, 'metadata.csv')}")
    print(f"Sinov:    {len(test)} klip  ->  {os.path.join(a.out, 'test.csv')}")
    print(f"Namuna:   {os.path.join(a.out, 'ref.wav')} ({refs[0]['dur']:.1f} s)" if refs else "Namuna: topilmadi")
    print(f"Belgilar: {''.join(chars)}")
    if vocab is None:
        print("Eslatma: --vocab berilmadi, lug'at tekshiruvi o'tkazilmadi")
    elif unknown:
        print(f"DIQQAT: lug'atda yo'q belgilar bo'sh joyga almashtirildi: {dict(unknown)}")
    else:
        print("Lug'at tekshiruvi: barcha belgilar F5 lug'atida bor")


if __name__ == "__main__":
    main()
