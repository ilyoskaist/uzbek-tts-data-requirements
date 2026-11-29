"""O'zbek lotin yozuvidan kirill yozuviga transliteratsiya (MMS-TTS kirill modeli va kirill matnlar uchun).

Qoidalar (1995-yilgi lotin alifbosi -> kirill):
  o' -> ў, g' -> ғ, sh -> ш, ch -> ч, yo' -> йў, yo -> ё, yu -> ю, ya -> я, ye -> е,
  e -> э (so'z boshida), aks holda е;  tutuq belgisi (', ’, ʼ, `) -> ъ;  h -> ҳ, x -> х, q -> қ, j -> ж, y -> й.
Harf katta-kichikligi saqlanadi ("Sh" -> "Ш", "SH" -> "Ш"). Lotin bo'lmagan belgilar o'zgarmaydi.
"""
from __future__ import annotations

APOS = "'’ʼ‘`ʻ"
SINGLE = {
    "a": "а", "b": "б", "c": "с", "d": "д", "f": "ф", "g": "г", "h": "ҳ", "i": "и", "j": "ж", "k": "к",
    "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "х", "y": "й", "z": "з",
}
# uzunroq birikmalar oldin tekshiriladi
MULTI = [("yo" + a, "йў") for a in APOS] + [("o" + a, "ў") for a in APOS] + [("g" + a, "ғ") for a in APOS] + [
    ("sh", "ш"), ("ch", "ч"), ("yo", "ё"), ("yu", "ю"), ("ya", "я"), ("ye", "е")]
MULTI.sort(key=lambda kv: -len(kv[0]))


def _case(src: str, out: str) -> str:
    if src.isupper() and (len(src) > 1 or len(out) == 1):
        return out.upper()
    if src[0].isupper():
        return out[0].upper() + out[1:]
    return out


def latin_to_cyrillic(text: str) -> str:
    out, i, n = [], 0, len(text)
    while i < n:
        low = text[i:i + 3].lower()
        for lat, cyr in MULTI:
            if low.startswith(lat):
                src = text[i:i + len(lat)]
                letters = "".join(c for c in src if c.isalpha())
                out.append(_case(letters or src, cyr))
                i += len(lat)
                break
        else:
            c = text[i]
            lc = c.lower()
            if lc == "e":
                prev = text[i - 1] if i else " "
                cyr = "э" if not prev.isalpha() and prev not in APOS else "е"
                out.append(cyr.upper() if c.isupper() else cyr)
            elif c in APOS:
                prev = text[i - 1] if i else " "
                out.append("ъ" if prev.isalpha() else c)     # so'z ichidagi tutuq belgisi; qo'shtirnoq emas
            elif lc in SINGLE:
                out.append(SINGLE[lc].upper() if c.isupper() else SINGLE[lc])
            else:
                out.append(c)
            i += 1
    return "".join(out)
