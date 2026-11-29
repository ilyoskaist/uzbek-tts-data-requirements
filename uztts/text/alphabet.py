"""O'zbek matnini yagona ichki yozuvga — 2026-yilgi yangi lotin alifbosiga (O'RQ-1184) — keltirish.

Kirish: eski lotin (oʻ gʻ sh ch, apostrof variantlari bilan), yangi lotin (ö ğ ş ç), kirill yoki aralash matn.
Chiqish: yangi lotin: o' -> ö, g' -> ğ, sh -> ş, ch -> ç; s'h (alohida tovushlar, masalan Is'hoq) -> sh;
         tutuq belgisi -> ASCII ' ; ng — ikki harf (o'zgarmaydi). Harf katta-kichikligi saqlanadi.
Qo'shimcha: cp1251 orqali buzilgan UTF-8 ("soвЂ™z" -> "so'z") va lotin so'z ichidagi kirill harflar ("аynan")
tuzatiladi.

  >>> to_new_latin("O'zbekiston, g'alaba, shahar, choy, Is'hoq, ma'no")
  "Özbekiston, ğalaba, şahar, çoy, Ishoq, ma'no"
  >>> to_new_latin("Ўзбекистон ғалаба шаҳар чой маъно ёз юлдуз")
  "Özbekiston ğalaba şahar çoy ma'no yoz yulduz"
"""
from __future__ import annotations

import re

APOS = "'ʻʼ‘’`´"
NEW_LETTERS = "öğşç"

MOJIBAKE = {"вЂ™": "'", "вЂ˜": "'", "вЂњ": '"', "вЂќ": '"', "вЂ“": "-", "вЂ”": "-", "Вґ": "'", "В«": '"', "В»": '"',
            " ": " ", "В ": " "}

CYR = {
    "а": "a", "б": "b", "в": "v", "г": "g", "ғ": "ğ", "д": "d", "ё": "yo", "ж": "j", "з": "z", "и": "i", "й": "y",
    "к": "k", "қ": "q", "л": "l", "м": "m", "н": "n", "о": "o", "ў": "ö", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "x", "ҳ": "h", "ч": "ç", "ш": "ş", "щ": "şç", "ъ": "'", "ы": "i", "ь": "", "э": "e",
    "ю": "yu", "я": "ya",
}
CYR_VOWELS = set("аеёиоуўэюяaeiouö")


def fix_mojibake(text: str) -> str:
    for bad, good in MOJIBAKE.items():
        text = text.replace(bad, good)
    # cp1251 dagi buzilgan bo'sh joy: lotin harfidan keyingi "В" (haqiqiy kirill so'zlarga tegilmaydi)
    return re.sub(r"(?<=[A-Za-z'])В(?=[\sA-Za-z]|$)", "", text)


def _cyr_char(text: str, i: int) -> str:
    c = text[i]
    low = c.lower()
    if low == "е":                      # so'z boshida va unlidan keyin "ye", aks holda "e"
        prev = text[i - 1].lower() if i else " "
        out = "ye" if (not prev.isalpha() or prev in CYR_VOWELS or prev in "ъь") else "e"
    elif low == "ц":                    # so'z boshida "s", ichida "ts" (sirk, aksent -> aktsent)
        prev = text[i - 1] if i else " "
        out = "s" if not prev.isalpha() else "ts"
    else:
        out = CYR.get(low)
        if out is None:
            return c
    if c.isupper():
        nxt = text[i + 1] if i + 1 < len(text) else ""
        return out.upper() if (nxt.isupper() and len(out) > 1) else out[:1].upper() + out[1:]
    return out


def cyr_to_latin_new(text: str) -> str:
    return "".join(_cyr_char(text, i) if "Ѐ" <= ch <= "ӿ" else ch for i, ch in enumerate(text))


def old_to_new_latin(text: str) -> str:
    a = "[" + re.escape(APOS) + "]"
    text = re.sub(r"([Ss])" + a + r"([Hh])", "\\1\ue000\\2", text)          # Is'hoq: s va h alohida tovush (ş emas)
    text = re.sub(r"([Oo])" + a, lambda m: "Ö" if m.group(1).isupper() else "ö", text)
    text = re.sub(r"([Gg])" + a, lambda m: "Ğ" if m.group(1).isupper() else "ğ", text)
    out, i = [], 0
    while i < len(text):
        pair = text[i:i + 2]
        low = pair.lower()
        if low in ("sh", "ch"):
            ch = "ş" if low == "sh" else "ç"
            out.append(ch.upper() if pair[0].isupper() else ch)
            i += 2
            continue
        out.append(text[i])
        i += 1
    text = "".join(out).replace("\ue000", "")
    return re.sub(a, "'", text)                                           # qolgan apostroflar = tutuq belgisi


def to_new_latin(text: str) -> str:
    """Istalgan yozuvdagi o'zbekcha matn -> yangi lotin (ö ğ ş ç, tutuq = ')."""
    text = fix_mojibake(text)
    text = cyr_to_latin_new(text)
    # yangi harflar kirill/aralash matndan kelgan bo'lsa ham, eski digraflar keyin bir xil o'tkaziladi
    return old_to_new_latin(text)


def new_to_old_latin(text: str) -> str:
    """Teskari yo'nalish (ko'rsatish yoki eski tizimlar uchun): ö -> oʻ, ğ -> gʻ, ş -> sh, ç -> ch."""
    m = {"ö": "oʻ", "Ö": "Oʻ", "ğ": "gʻ", "Ğ": "Gʻ", "ş": "sh", "Ş": "Sh", "ç": "ch", "Ç": "Ch"}
    return "".join(m.get(c, c) for c in text)
