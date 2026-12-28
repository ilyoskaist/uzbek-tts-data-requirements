"""FeruzaSpeech'dan tashqari test to'plami (TALLIP tuzatishi, 4-e'tiroz) va boshqa diktor promptlari (2-e'tiroz).

  python paper/make_ood_testset.py --n 200 --out testset_ood        # FLEURS uz_uz test: 200 ta noyob gap
  python paper/make_ood_testset.py --prompts --out prompts_other    # FLEURS uz_uz dev: boshqa diktorlarning 2 ta yozuvi, 6–9 s

Manba: google/fleurs (uz_uz), CC BY 4.0. Gaplar FLoRes-200 dan (Wikinews, Wikivoyage, Wikibooks tarjimalari) —
FeruzaSpeech (kitob va yangiliklar) dan boshqa manba. Har bir gap uchun FLEURS yozuvlaridan bittasi (boshqa diktorlar)
"asl yozuv" qatori sifatida olinadi; uning SIM qiymati ma'nosiz, CER/WER esa ASR ning shu matnlardagi tayanch darajasi.
O'qitish matnlari bilan ustma-ust tushish tekshiriladi (--train work/f5/metadata.csv): bir xil normallashtirilgan
gaplar chiqarib tashlanadi.
Natija: <out>/test.csv (audio_file|text, evaluate*.py bilan bir xil format) va <out>/wavs/.
Promptlar: <out>/{other1,other2}.wav va .txt (F5 uchun --ref-wav/--ref-text).
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import re
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.metrics import score_text  # noqa: E402
from scripts.export_f5 import f5_text  # noqa: E402
from uztts.text.normalize import normalize_text  # noqa: E402

REPO = "google/fleurs"


def fetch(path):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(REPO, f"data/uz_uz/{path}", repo_type="dataset")


def read_tsv(path):
    # id, fayl, xom matn, normallashtirilgan matn, belgilar, namunalar soni, jins
    out = []
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 7:
            out.append({"id": p[0], "file": p[1], "raw": p[2], "n": int(p[5]), "gender": p[6].strip().upper()})
    return out


def extract(tar_path, names, out_dir):
    import soundfile as sf
    names = set(names)
    os.makedirs(out_dir, exist_ok=True)
    got = {}
    with tarfile.open(tar_path) as tf:
        for m in tf:
            b = os.path.basename(m.name)
            if b in names and m.isfile():
                data, sr = sf.read(io.BytesIO(tf.extractfile(m).read()))
                dst = os.path.join(out_dir, b)
                sf.write(dst, data, sr)
                got[b] = dst
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--min-words", type=int, default=5)
    ap.add_argument("--max-words", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", default="work/f5/metadata.csv", help="ustma-ust tushishni tekshirish uchun")
    ap.add_argument("--prompts", action="store_true", help="test to'plami o'rniga boshqa diktor promptlari")
    a = ap.parse_args(argv)

    if a.prompts:
        rows = read_tsv(fetch("dev.tsv"))
        rnd = random.Random(a.seed)
        rnd.shuffle(rows)
        # O'zbek FLEURS'da faqat ayol diktorlar (test, dev): ikki xil gapdan ikkita yozuv; erkak bo'lsa, ikkinchisi erkak.
        ok = [r for r in rows if 6.0 <= r["n"] / 16000 <= 9.0]
        male = [r for r in ok if r["gender"] == "MALE"]
        first = next(r for r in ok if r["gender"] == "FEMALE")
        second = male[0] if male else next(r for r in ok if r["gender"] == "FEMALE" and r["id"] != first["id"])
        pick = {"other1": first, "other2": second}
        got = extract(fetch("audio/dev.tar.gz"), [r["file"] for r in pick.values()], os.path.join(a.out, "_raw"))
        for name, r in pick.items():
            os.replace(got[r["file"]], os.path.join(a.out, name + ".wav"))
            open(os.path.join(a.out, name + ".txt"), "w", encoding="utf-8").write(f5_text(normalize_text(r["raw"])) + "\n")
            print(f"{name}: {r['file']} ({r['n'] / 16000:.1f} s): {r['raw']}")
        os.rmdir(os.path.join(a.out, "_raw"))
        return

    rows = read_tsv(fetch("test.tsv"))
    train = set()
    if os.path.exists(a.train):
        for line in open(a.train, encoding="utf-8"):
            if "|" in line:
                train.add(score_text(line.split("|", 1)[1]))
    by_id = {}
    for r in sorted(rows, key=lambda r: (r["id"], r["file"])):
        by_id.setdefault(r["id"], r)            # har gap uchun bitta yozuv (birinchisi)
    pool, dup = [], 0
    for r in by_id.values():
        text = f5_text(normalize_text(r["raw"]))
        nw = len(text.split())
        if not (a.min_words <= nw <= a.max_words):
            continue
        if score_text(text) in train:
            dup += 1
            continue
        pool.append((r, text))
    print(f"FLEURS uz_uz test: {len(by_id)} noyob gap; {len(pool)} tasi mos; o'qitishda bor: {dup}")
    pick = sorted(random.Random(a.seed).sample(pool, min(a.n, len(pool))), key=lambda x: x[0]["id"])
    got = extract(fetch("audio/test.tar.gz"), [r["file"] for r, _ in pick], os.path.join(a.out, "wavs"))
    with open(os.path.join(a.out, "test.csv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("audio_file|text\n")
        for r, text in pick:
            if r["file"] in got:
                uid = f"fleurs_{int(r['id']):04d}"
                dst = os.path.join("wavs", uid + ".wav")
                os.replace(got[r["file"]], os.path.join(a.out, dst))
                f.write(f"{dst}|{text}\n")
    print(f"Tayyor: {len(pick)} gap -> {a.out}/test.csv")


if __name__ == "__main__":
    main()
