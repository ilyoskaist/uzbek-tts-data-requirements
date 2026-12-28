"""2026 alifbo islohoti: modellar yangi lotin yoki kirill matnni old-end konvertori orqali qabul qila oladimi
(TALLIP tuzatishi, kichik e'tiroz "the converter is not evaluated").

  python paper/make_script_variants.py --test testset_200/test.csv

Har bir test gapi (eski lotin) uchun ikki kirish varianti yaratiladi: yangi lotin (to_new_latin) va kirill
(latin_to_cyrillic). Model ularni old-end orqali oladi: frontend(x) = f5_text(normalize_text(new_to_old_latin(
to_new_latin(x)))) — modellar eski lotinda o'qitilgan. frontend(variant) asl kirish bilan solishtiriladi.
Natija (test.csv yonida):
  test_new.csv, test_cyr.csv                  — foydalanuvchi beradigan matn (yangi lotin / kirill)
  test_new_frontend.csv, test_cyr_frontend.csv — model oladigan matn (evaluate*.py --synth-test uchun)
  script_variants_report.csv                  — farq qilgan gaplar (asl, variant, old-end natijasi)
F5/VITS sintezi deterministik (qayd etilgan seed), shuning uchun old-end natijasi aslidan farq qilmagan gaplar uchun
sintez aynan bir xil; faqat farq qilgan gaplarni qayta sintez qilish yetarli (run_revision_eval.sh shunday qiladi).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.evaluate import read_test  # noqa: E402
from paper.metrics import levenshtein, score_text  # noqa: E402
from scripts.export_f5 import f5_text  # noqa: E402
from uztts.text.alphabet import new_to_old_latin, to_new_latin  # noqa: E402
from uztts.text.cyrillic import latin_to_cyrillic  # noqa: E402
from uztts.text.normalize import normalize_text  # noqa: E402


def frontend(text: str) -> str:
    return f5_text(normalize_text(new_to_old_latin(to_new_latin(text))))


VARIANTS = {"new": to_new_latin, "cyr": latin_to_cyrillic}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True)
    a = ap.parse_args(argv)
    test = read_test(a.test)
    base = os.path.dirname(os.path.abspath(a.test))
    stem = os.path.splitext(os.path.basename(a.test))[0]
    report = []
    for v, conv in VARIANTS.items():
        same = same_scored = 0
        ce = cl = 0
        with open(os.path.join(base, f"{stem}_{v}.csv"), "w", encoding="utf-8", newline="\n") as f1, \
             open(os.path.join(base, f"{stem}_{v}_frontend.csv"), "w", encoding="utf-8", newline="\n") as f2:
            f1.write("audio_file|text\n")
            f2.write("audio_file|text\n")
            for r in test:
                rel = os.path.relpath(r["gt_path"], base)
                x = conv(r["text"])
                y = frontend(x)
                f1.write(f"{rel}|{x}\n")
                f2.write(f"{rel}|{y}\n")
                same += y == r["text"]
                s0, s1 = score_text(r["text"]).replace(" ", ""), score_text(y).replace(" ", "")
                same_scored += s0 == s1
                ce += levenshtein(s0, s1)
                cl += len(s0)
                if y != r["text"]:
                    report.append([v, r["utt_id"], r["text"], x, y, levenshtein(s0, s1)])
        print(f"{v}: {same}/{len(test)} gap old-end'dan keyin aynan asl matn; {same_scored}/{len(test)} baholash "
              f"normallashtirishidan keyin bir xil; belgilar farqi {100 * ce / max(1, cl):.3f}%")
    with open(os.path.join(base, "script_variants_report.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "utt_id", "original", "input", "frontend", "char_diff_scored"])
        w.writerows(report)
    print(f"Farqlar: {os.path.join(base, 'script_variants_report.csv')} ({len(report)} qator)")


if __name__ == "__main__":
    main()
