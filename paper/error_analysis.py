"""TALLIP versiyasi uchun tilga xos xatolar tahlili (ASR transkriptlari bo'yicha).

  python paper/error_analysis.py --out results

Asosiy baholashda (paper/metrics.score_text) apostroflar olib tashlanadi, shuning uchun o'/o, g'/g chalkashliklari
CER'da ko'rinmaydi. Bu yerda matn va gipoteza YANGI lotinga o'tkaziladi (o' -> ö, g' -> ğ, sh -> ş, ch -> ç),
shunda har bir o'zbek harfi bitta belgi bo'ladi va uning xatolari alohida sanaladi.
Natija:
  word_categories.csv  so'z turlari bo'yicha so'z aniqligi: ö/ğ li so'zlar, ş/ç li so'zlar, atoqli otlar
                       (gap boshida bo'lmagan bosh harfli so'zlar), qolgan so'zlar
  char_confusions.csv  eng ko'p uchraydigan belgilar almashinuvi (har bir tizim, asl yozuv bilan solishtirib)
  letter_errors.csv    o'zbek harflari (ö ğ ş ç q x h) bo'yicha xatolik ulushi, qavsda xatolar/uchrashlar soni
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # PROJ (paper/ ning ota papkasi)
sys.path.insert(0, ROOT)
from uztts.text.alphabet import to_new_latin  # noqa: E402
from uztts.text.normalize import normalize_text  # noqa: E402

SYSTEMS = [("Recordings", "paper/eval_kotib/per_utt.csv", "ground_truth"),
           ("F5-TTS", "paper/eval_kotib/per_utt.csv", "model_last"),
           ("VITS", "paper/eval_vits_notrim_dp0/per_utt.csv", "vits_800000_dp0"),
           ("MMS-TTS", "paper/eval_mms_kotib/per_utt.csv", "mms_uzb")]
LETTERS = "öğşçqxh"


def norm(t: str) -> str:
    t = normalize_text(t, apostrophe="ascii", lowercase=True, keep_punctuation=False)
    t = to_new_latin(t).lower().replace("'", "")
    t = re.sub(r"[^a-zöğşç ]", " ", t)
    return " ".join(t.split())


def align(a, b):
    """Levenshtein tekislash: (a_el yoki None, b_el yoki None) juftlar ro'yxati."""
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            out.append((a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((a[i - 1], None))
            i -= 1
        else:
            out.append((None, b[j - 1]))
            j -= 1
    return out[::-1]


def proper_nouns(text: str) -> set[str]:
    """Gap boshida bo'lmagan bosh harfli so'zlar (normallashtirilgan ko'rinishda)."""
    words = re.findall(r"[^\s]+", text)
    out = set()
    for k, w in enumerate(words):
        clean = re.sub(r"[^\wʻʼ'‘’-]", "", w)
        if k and clean[:1].isupper() and not re.search(r"[.!?:]$", words[k - 1]):
            out |= set(norm(clean).split())
    return out


def category(w: str, names: set[str]) -> str:
    if w in names:
        return "proper noun"
    if re.search("[öğ]", w):
        return "with ö/ğ"
    if re.search("[şç]", w):
        return "with ş/ç"
    return "other"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="paper/tallip/data")
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    os.makedirs(a.out, exist_ok=True)
    cats = ["with ö/ğ", "with ş/ç", "proper noun", "other"]
    wc_rows, conf_rows, let_rows = [], [], []
    for name, path, ck in SYSTEMS:
        rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["checkpoint"] == ck]
        wstat = collections.defaultdict(lambda: [0, 0])
        conf = collections.Counter()
        lstat = collections.defaultdict(lambda: [0, 0])
        for r in rows:
            ref, hyp = norm(r["text"]), norm(r["hyp"])
            names = proper_nouns(r["text"])
            for rw, hw in align(ref.split(), hyp.split()):
                if rw is None:
                    continue
                c = category(rw, names)
                wstat[c][0] += rw == hw
                wstat[c][1] += 1
            for rc, hc in align(list(ref.replace(" ", "")), list(hyp.replace(" ", ""))):
                if rc is not None and rc in LETTERS:
                    lstat[rc][0] += rc != hc
                    lstat[rc][1] += 1
                if rc != hc:
                    conf[(rc or "∅", hc or "∅")] += 1
        wc_rows.append([name] + [f"{100 * wstat[c][0] / max(1, wstat[c][1]):.1f} ({wstat[c][1]})" for c in cats])
        for (rc, hc), n in conf.most_common(8):
            conf_rows.append([name, f"{rc}→{hc}", n])
        let_rows.append([name] + [f"{100 * lstat[c][0] / max(1, lstat[c][1]):.1f} ({lstat[c][0]}/{lstat[c][1]})"
                                  for c in LETTERS])
        print(f"{name:11s} so'z aniqligi: " + "  ".join(f"{c}: {x}" for c, x in zip(cats, wc_rows[-1][1:])))
        print(f"{'':11s} almashinuvlar: " + ", ".join(f"{p[1]}×{p[2]}" for p in conf_rows[-8:]))
        print(f"{'':11s} harf xatoligi %: " + "  ".join(f"{c}:{x}" for c, x in zip(LETTERS, let_rows[-1][1:])))
    for fname, header, rows in (("word_categories.csv", ["System"] + cats, wc_rows),
                                ("char_confusions.csv", ["System", "Confusion", "Count"], conf_rows),
                                ("letter_errors.csv", ["System"] + list(LETTERS), let_rows)):
        with open(os.path.join(a.out, fname), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
