from uztts.text import normalize_text, cyrillic_to_latin, split_sentences, number_to_words, ordinal_to_words


def test_numbers():
    assert number_to_words(0) == "nol"
    assert number_to_words(1000) == "ming"
    assert number_to_words(2024) == "ikki ming yigirma toʻrt"
    assert number_to_words(1500000) == "bir million besh yuz ming"
    assert ordinal_to_words(1) == "birinchi"
    assert ordinal_to_words(20) == "yigirmanchi"


def test_cyrillic():
    assert cyrillic_to_latin("Ўзбекистон") == "Oʻzbekiston"
    assert cyrillic_to_latin("Ер") == "Yer"
    assert cyrillic_to_latin("объект") == "obʼyekt"


def test_normalize_apostrophes_and_numbers():
    out = normalize_text("O'zbekiston 2024-yilda 25% o‘sdi.", apostrophe="ascii")
    assert out == "O'zbekiston ikki ming yigirma to'rtinchi yilda yigirma besh foiz o'sdi."
    assert "ʻ" in normalize_text("g‘oz")


def test_split():
    s = split_sentences("Bu birinchi gap. Bu ikkinchi gap! Uchinchi? Ha.")
    assert s[0] == "Bu birinchi gap." and len(s) == 3


def test_feruza_style_text():
    assert normalize_text("20 iyul kuni 562 holat.") == "yigirmanchi iyul kuni besh yuz oltmish ikki holat."
    assert normalize_text("Birinchi qism, 1900. yil, sentyabr.") == "Birinchi qism, ming toʻqqiz yuzinchi yil, sentyabr."
    assert normalize_text("shӯrva, Muӽammad, Navalnыy") == "shoʻrva, Muhammad, Navalniy"
    assert normalize_text("“Salom”, — dedi. «Ha» \"\"yiqitdi\"\"") == '"Salom", — dedi. "Ha" "yiqitdi"'
    assert normalize_text("$410 ming AQSh dollari, $5") == "toʻrt yuz oʻn ming A Q Sh dollari, besh dollar"
    assert normalize_text("edi..") == "edi…"


def test_mixed_script_text_keeps_cyrillic_words():
    from uztts.text.normalize import normalize_text
    out = normalize_text("Bugun bayram bo'ladi. Ўзбекистон чой.")
    assert "zbekiston" in out and "choy" in out
