from uztts.text.cyrillic import latin_to_cyrillic


def test_basic_words():
    cases = {"Yo'q, O'zbekiston": "Йўқ, Ўзбекистон", "shahar": "шаҳар", "ma'no": "маъно", "ekan": "экан",
             "yangi": "янги", "g'oya": "ғоя", "yer": "ер", "ming": "минг", "SHAHAR": "ШАҲАР", "yo'l": "йўл",
             "Yoshlar": "Ёшлар", "bo‘ladi": "бўлади", "ta’lim": "таълим", "Mixail Gorbachyov": "Михаил Горбачёв"}
    for lat, cyr in cases.items():
        assert latin_to_cyrillic(lat) == cyr


def test_quotes_and_digits_kept():
    assert latin_to_cyrillic('"Salom" 2026') == '"Салом" 2026'
