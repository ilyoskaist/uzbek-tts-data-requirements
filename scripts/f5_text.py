"""Sintez uchun matnni o'qitishdagi bilan bir xil formatga keltiradi (sonlar so'zda, ' apostrof).

  python3 scripts/f5_text.py "2024-yil 15-mart kuni soat 9 da yig'ilish bo'ladi."
  python3 scripts/f5_text.py --file matn.txt > matn_f5.txt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.export_f5 import f5_text  # noqa: E402
from uztts.text.normalize import normalize_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="*")
    ap.add_argument("--file")
    a = ap.parse_args()
    raw = open(a.file, encoding="utf-8").read() if a.file else " ".join(a.text)
    print(f5_text(normalize_text(raw)))


if __name__ == "__main__":
    main()
