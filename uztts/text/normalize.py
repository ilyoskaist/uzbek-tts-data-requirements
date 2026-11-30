"""O'zbek matnini TTS uchun normallashtirish.

Vazifalar:
  * kirill -> lotin transliteratsiya (ixtiyoriy)
  * apostrof variantlarini birxillashtirish (oʻ/gʻ va tutuq belgisi)
  * sonlar, foiz, sana, qisqartmalarni so'zga aylantirish
  * ortiqcha bo'shliq/belgilarni tozalash
  * gaplarga ajratish
"""
from __future__ import annotations

import re
from typing import Literal

from .numbers import decimal_to_words, number_to_words, ordinal_to_words

ApostropheStyle = Literal["modifier", "ascii"]

# Barcha apostrof-ga o'xshash belgilar
_APOS = "'\u2019\u2018\u02bb\u02bc\u0060\u00b4\u2032\u02b9\u2035"
_APOS_RE = re.compile(f"[{re.escape(_APOS)}]")

# ---------- Kirill -> Lotin ----------
_CYR_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p",
    "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ч": "ch", "ш": "sh",
    "ъ": "ʼ", "ь": "", "э": "e", "ю": "yu", "я": "ya", "ў": "oʻ", "қ": "q", "ғ": "gʻ",
    "ҳ": "h", "ц": "ts", "щ": "sh", "ӯ": "oʻ", "ӽ": "h", "ы": "i",
}
_CYR_VOWELS = set("аеёиоуэюяў")
_CYR_RE = re.compile("[\u0400-\u04FF]")


# Lotin matnga adashib tushgan harflar (tojik/rus klaviaturasi, OCR)
_LATIN_FIX = {"ӯ": "oʻ", "Ӯ": "Oʻ", "ӽ": "h", "Ӽ": "H", "ы": "i", "Ы": "I", "ë": "yo", "Ë": "Yo",
              "é": "e", "è": "e", "ü": "u", "ö": "o", "`": "ʼ"}


def fix_latin_artifacts(text: str) -> str:
    return "".join(_LATIN_FIX.get(c, c) for c in text)


def is_cyrillic(text: str) -> bool:
    cyr = len(_CYR_RE.findall(text))
    lat = len(re.findall("[A-Za-z]", text))
    return cyr > lat


def cyrillic_to_latin(text: str) -> str:
    out: list[str] = []
    for i, ch in enumerate(text):
        low = ch.lower()
        if low not in _CYR_MAP:
            out.append(ch)
            continue
        if low == "е":
            # So'z boshida yoki unlidan keyin "ye", aks holda "e"
            prev = text[i - 1].lower() if i > 0 else " "
            lat = "ye" if (not prev.isalpha() or prev in _CYR_VOWELS or prev in "ъь") else "e"
        elif low == "ц":
            prev = text[i - 1].lower() if i > 0 else " "
            lat = "s" if not prev.isalpha() else "ts"
        else:
            lat = _CYR_MAP[low]
        if ch.isupper() and lat:
            # "Ё" -> "Yo", "Ў" -> "Oʻ"
            lat = lat[0].upper() + lat[1:]
        out.append(lat)
    return "".join(out)


# ---------- Apostrof ----------
def unify_apostrophes(text: str) -> str:
    """o'/g' dagi apostrofni U+02BB ga, qolganlarini (tutuq) U+02BC ga keltiradi."""
    text = _APOS_RE.sub("\u02bc", text)
    text = re.sub("([oOgG])\u02bc", "\\1\u02bb", text)
    return text


def apply_apostrophe_style(text: str, style: ApostropheStyle) -> str:
    if style == "ascii":
        return text.replace("\u02bb", "'").replace("\u02bc", "'")
    return text


# ---------- Qisqartmalar va belgilar ----------
_ABBREVIATIONS = {
    r"\bva h\.k\.": "va hokazo",
    r"\bva b\.": "va boshqalar",
    r"\bsh\.": "shahar",
    r"\bt\.": "tuman",
    r"\bvil\.": "viloyat",
    r"\bkm\b": "kilometr",
    r"\bkg\b": "kilogramm",
    r"\bsm\b": "santimetr",
    r"\bmln\b": "million",
    r"\bmlrd\b": "milliard",
    r"\bso[ʻ']m\b": "soʻm",
    r"\bAQSh\b": "A Q Sh",
}
_MONTHS = {
    1: "yanvar", 2: "fevral", 3: "mart", 4: "aprel", 5: "may", 6: "iyun",
    7: "iyul", 8: "avgust", 9: "sentabr", 10: "oktabr", 11: "noyabr", 12: "dekabr",
}


_MONTH_RE = "yanvar|fevral|mart|aprel|may|iyun|iyul|avgust|sentabr|sentyabr|oktabr|oktyabr|noyabr|dekabr"


def _expand_numbers(text: str) -> str:
    # Sana: 12.03.2024 yoki 12/03/2024
    def date_repl(m):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{number_to_words(y)} yil {d}-{_MONTHS[mo]}"
        return m.group(0)
    text = re.sub(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b", date_repl, text)

    # Tartib son: "1900. yil", "5. sinf" (nuqtadan keyin kichik harf)
    text = re.sub(r"\b(\d+)\.\s+(?=[a-zʻʼ])", lambda m: ordinal_to_words(int(m.group(1))) + " ", text)
    # Sana: "20 iyul" -> "yigirmanchi iyul"
    text = re.sub(rf"\b(\d{{1,2}})\s+(?=(?:{_MONTH_RE})\b)", lambda m: ordinal_to_words(int(m.group(1))) + " ",
                  text, flags=re.I)
    # Valyuta: $410 ming -> 410 ming dollar
    text = re.sub(r"\$\s?(\d[\d.,\u00a0 ]*\d|\d)(\s*(?:ming|million|milliard|mln|mlrd)\b)?"
                  r"(?=(\s+(?:A\s?Q\s?Sh\s+)?dollar)?)",
                  lambda m: f"{m.group(1)}{m.group(2) or ''}" + ("" if m.group(3) else " dollar"), text)
    text = re.sub(r"€\s?(\d[\d.,]*)", r"\1 yevro", text)

    # Foiz: 25% / 25 %
    text = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"\1 foiz", text)

    # Ming ajratgichlari: 1 000 000 yoki 1.000.000 -> 1000000
    text = re.sub(r"(?<=\d)[ \u00a0](?=\d{3}\b)", "", text)

    # O'nli kasr: 3,5 yoki 3.5
    text = re.sub(r"\b(\d+)[.,](\d+)\b", lambda m: decimal_to_words(m.group(1), m.group(2)), text)

    # Tartib son: 5-sinf, 1-o'rin, 2024-yil  (raqam - harf)
    text = re.sub(r"\b(\d+)-(?=[A-Za-zʻʼ])", lambda m: ordinal_to_words(int(m.group(1))) + " ", text)

    # Diapazon: 10-15 -> "10 dan 15 gacha" emas; oddiy "10 15" qilib qoldiramiz
    text = re.sub(r"\b(\d+)-(\d+)\b", r"\1 \2", text)

    # Qolgan butun sonlar
    text = re.sub(r"\d+", lambda m: number_to_words(int(m.group(0))), text)
    return text


_KEEP_PUNCT = set(".,!?;:-—…()\"")


def normalize_text(
    text: str,
    *,
    transliterate: bool = True,
    apostrophe: ApostropheStyle = "modifier",
    lowercase: bool = False,
    expand_numbers: bool = True,
    keep_punctuation: bool = True,
) -> str:
    """TTS uchun yakuniy matn. Natija barqaror va takrorlanuvchan bo'lishi kerak."""
    if transliterate and is_cyrillic(text):
        text = cyrillic_to_latin(text)
    else:
        text = fix_latin_artifacts(text)
        if transliterate and _CYR_RE.search(text):
            # aralash matn: lotin matn ichidagi kirill so'zlar ham o'giriladi (avval ular tashlab yuborilardi)
            text = re.sub(r"[\w\u0400-\u04ff]*[\u0400-\u04ff][\w\u0400-\u04ff]*",
                          lambda m: cyrillic_to_latin(m.group(0)), text)
    text = text.replace("\u00a0", " ").replace("\t", " ")
    # Qo'shtirnoqlarni bitta turga keltirish (“ ” „ « » -> ")
    text = re.sub("[\u201c\u201d\u201e\u00ab\u00bb]", '"', text)
    text = re.sub('"{2,}', '"', text)
    text = text.replace("&", " va ").replace("+", " plus ")
    text = re.sub(r"\s-\s", " — ", text)
    text = unify_apostrophes(text)
    for pat, rep in _ABBREVIATIONS.items():
        text = re.sub(pat, rep, text)
    if expand_numbers:
        text = _expand_numbers(text)
    # Tire variantlari
    text = re.sub(r"\s*[–—]\s*", " — ", text)
    text = text.replace("...", "…")
    if keep_punctuation:
        allowed = "".join(re.escape(c) for c in _KEEP_PUNCT)
        text = re.sub(f"[^A-Za-z\u02bb\u02bc\\s{allowed}]", " ", text)
    else:
        text = re.sub("[^A-Za-z\u02bb\u02bc\\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,!?;:…])", r"\1", text)
    text = re.sub(r"\.{2,}", "…", text)
    if lowercase:
        text = text.lower()
    return apply_apostrophe_style(text, apostrophe)


_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[«\"A-Z\u02bb])|(?<=[.!?…])\s*\n+")


def split_sentences(text: str, min_chars: int = 8) -> list[str]:
    """Matnni gaplarga ajratadi. Juda qisqa parchalar oldingisiga qo'shiladi."""
    text = re.sub(r"[ \t]+", " ", text)
    raw = [s.strip() for s in _SENT_SPLIT.split(text) if s and s.strip()]
    out: list[str] = []
    for s in raw:
        if out and len(s) < min_chars:
            out[-1] = out[-1] + " " + s
        else:
            out.append(s)
    return out


def words(text: str) -> list[str]:
    """Taqqoslash uchun faqat harflardan iborat kichik so'zlar ro'yxati."""
    t = normalize_text(text, apostrophe="ascii", lowercase=True, keep_punctuation=False)
    return t.replace("'", "").split()
