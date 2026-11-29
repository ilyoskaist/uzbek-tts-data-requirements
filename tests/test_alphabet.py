from uztts.text.alphabet import fix_mojibake, new_to_old_latin, to_new_latin


def test_old_latin():
    assert to_new_latin("O'zbekiston, g'alaba, shahar, choy, Is'hoq, ma'no") == "Özbekiston, ğalaba, şahar, çoy, Ishoq, ma'no"
    assert to_new_latin("oʻzbek gʻoya bo‘ladi to’g’ri") == "özbek ğoya böladi töğri"
    assert to_new_latin("SHAHAR Chorshanba ming") == "ŞAHAR Çorşanba ming"


def test_new_latin_unchanged():
    t = "Özbekiston ğalaba şahar çoy ma'no"
    assert to_new_latin(t) == t


def test_cyrillic():
    assert to_new_latin("Ўзбекистон ғалаба шаҳар чой маъно ёз юлдуз") == "Özbekiston ğalaba şahar çoy ma'no yoz yulduz"
    assert to_new_latin("ер елка поезд эшик") == "yer yelka poyezd eşik"
    assert to_new_latin("цирк акцент") == "sirk aktsent"


def test_mojibake_and_homoglyphs():
    assert fix_mojibake("soвЂ™z") == "so'z"
    assert to_new_latin("soвЂ™z boshdan") == "söz boşdan"
    assert to_new_latin("o'tkazish iшiВ") == "ötkaziş işi"
    assert to_new_latin("аynan o'sha") == "aynan öşa"
    assert to_new_latin("Ватан") == "Vatan"


def test_roundtrip():
    assert new_to_old_latin("Özbekiston şahar çoy") == "Oʻzbekiston shahar choy"
