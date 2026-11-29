"""O'zbek tilida sonlarni so'zga aylantirish (TTS matn normalizatsiyasi uchun).

Faqat lotin yozuvi. Apostrof sifatida U+02BB (ʻ) ishlatiladi; normalize.py
oxirida foydalanuvchi tanlagan uslubga keltiriladi.
"""
from __future__ import annotations

ONES = ["nol", "bir", "ikki", "uch", "toʻrt", "besh", "olti", "yetti", "sakkiz", "toʻqqiz"]
TENS = {10: "oʻn", 20: "yigirma", 30: "oʻttiz", 40: "qirq", 50: "ellik",
        60: "oltmish", 70: "yetmish", 80: "sakson", 90: "toʻqson"}
SCALES = [(10**12, "trillion"), (10**9, "milliard"), (10**6, "million"), (10**3, "ming")]
VOWELS = set("aeiouoʻ")


def _below_thousand(n: int) -> list[str]:
    words: list[str] = []
    if n >= 100:
        h = n // 100
        if h > 1:
            words.append(ONES[h])
        words.append("yuz")
        n %= 100
    if n >= 10:
        t = (n // 10) * 10
        words.append(TENS[t])
        n %= 10
    if n > 0:
        words.append(ONES[n])
    return words


def number_to_words(n: int) -> str:
    """Butun sonni o'zbekcha so'zlarga aylantiradi: 2024 -> 'ikki ming yigirma toʻrt'."""
    if n < 0:
        return "minus " + number_to_words(-n)
    if n == 0:
        return ONES[0]
    if n >= 10**15:
        # Juda katta sonlar: raqamma-raqam o'qiladi
        return " ".join(ONES[int(d)] for d in str(n))
    words: list[str] = []
    for value, name in SCALES:
        if n >= value:
            count = n // value
            if not (value == 1000 and count == 1):  # "ming", "bir ming" emas
                words.extend(_below_thousand(count))
            words.append(name)
            n %= value
    words.extend(_below_thousand(n))
    return " ".join(words)


def ordinal_to_words(n: int) -> str:
    """Tartib son: 1 -> 'birinchi', 2 -> 'ikkinchi', 20 -> 'yigirmanchi'."""
    base = number_to_words(n)
    last = base.split()[-1]
    suffix = "nchi" if last[-1] in VOWELS else "inchi"
    return base + suffix


def decimal_to_words(int_part: str, frac_part: str) -> str:
    """3,5 -> 'uch butun oʻndan besh'."""
    denominators = {1: "oʻndan", 2: "yuzdan", 3: "mingdan", 4: "oʻn mingdan",
                    5: "yuz mingdan", 6: "milliondan"}
    frac_part = frac_part[:6]
    denom = denominators[len(frac_part)]
    return f"{number_to_words(int(int_part))} butun {denom} {number_to_words(int(frac_part))}"
