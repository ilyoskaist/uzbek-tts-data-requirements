# Taqrizdan keyingi statistik tahlillar

Repo ildizidan ishga tushiriladi, faqat `results/` dagi ochiq jadvallardan foydalanadi:

| Skript | Nima hisoblaydi |
|---|---|
| `rq1.py` | Har bir hajm va 30 soat o'rtasidagi juftlangan CER/WER farqi, 95% bootstrap oralig'i (yetarlilik mezoni) |
| `tost.py` | MOS bo'yicha ekvivalentlik testi (TOST, ±0.3) va Mann–Whitney z |
| `ci_main.py`, `ci_unified.py` | Asosiy jadvallar oraliqlari: har bir oraliq uchun alohida `random.Random(0)` |

```bash
python paper/revision/rq1.py
python paper/revision/tost.py
```
