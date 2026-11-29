"""Tinglash testi natijalarini tahlil qilish: MOS (95% CI), juftlik taqqoslash, inson WER.

  python scripts/analyze_listening.py --set listening_set --results natijalar/ --out paper/figures/tables

Kirish: tinglovchilardan kelgan natija_*.json fayllar (bitta papkada) va listening_set/key_private.csv.
Chiqarib tashlash qoidalari (maqolada ko'rsating):
  - ona tili o'zbek bo'lmaganlar (--include-non-native bilan qoldirish mumkin);
  - izchil bo'lmaganlar: takroriy klipga berilgan baholar 2 balldan ko'p farq qilsa.
Natija: table_mos.csv/.tex — tizim, baholar soni, MOS ± 95% CI (tinglovchilar bo'yicha bootstrap), inson CER/WER;
        table_mos_pairs.csv — Mann–Whitney U, Bonferroni tuzatishi bilan.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper.make_figures import write_table  # noqa: E402
from paper.metrics import error_counts, levenshtein, score_text  # noqa: E402


def _cer(a: str, b: str) -> float:
    a, b = a.replace(" ", ""), b.replace(" ", "")
    return levenshtein(a, b) / max(1, len(b))


def strip_check_sentence(hyp: str, ref: str, check_texts: list[str]):
    """Tinglovchi ovoz sozlash yozuvini ham yozib qo'ygan bo'lsa, transkripsiya boshidagi o'sha gapni olib tashlaydi.

    Qaytaradi: (tozalangan matn, o'zgardimi). Bo'sh matn — transkripsiyada maqsad gap yo'q (bandni chiqarish kerak).
    Faqat shu tinglovchi baholamagan asl yozuvlar (ovoz sozlash yozuvi shular orasidan tanlanadi) hisobga olinadi va
    boshlanish maqsad gapning o'ziga emas, boshqa gapga yaqinroq bo'lgandagina kesiladi.
    """
    hw, rw = score_text(hyp).split(), score_text(ref).split()
    best = 0
    for txt in check_texts:
        sw = score_text(txt).split()
        for k in range(3, min(len(hw), len(sw) + 2) + 1):
            pre = " ".join(hw[:k])
            if _cer(pre, " ".join(sw[:k])) < 0.35 and _cer(pre, " ".join(rw[:k])) > 0.5:
                best = max(best, k)
    if not best:
        return hyp, False
    return " ".join(hw[best:]), True


def boot_mean_ci(by_listener: dict[str, list[float]], b=2000, seed=0):
    rnd = random.Random(seed)
    ids = list(by_listener)
    vals = []
    for _ in range(b):
        smp = [x for i in (rnd.choice(ids) for _ in ids) for x in by_listener[i]]
        vals.append(sum(smp) / len(smp))
    vals.sort()
    return vals[int(0.025 * b)], vals[int(0.975 * b) - 1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="listening_set")
    ap.add_argument("--results", required=True, help="natija_*.json fayllar papkasi")
    ap.add_argument("--out", default="paper/figures/tables")
    ap.add_argument("--include-non-native", action="store_true")
    ap.add_argument("--max-rep-diff", type=int, default=2)
    ap.add_argument("--max-trans-cer", type=float, default=60.0,
                    help="tinglovchining transkripsiyalari bo'yicha CER shundan yuqori bo'lsa (masalan, eshitganini "
                         "emas, izoh yozgan), uning transkripsiyalari chiqariladi; MOS baholari qoladi")
    ap.add_argument("--exclude-trans", action="append", default=[],
                    help="transkripsiyasi chiqariladigan fayl nomidagi qism (qo'lda), masalan --exclude-trans natija_guruh2_L05")
    ap.add_argument("--min-age", type=int, default=18, help="bundan yosh tinglovchilar chiqariladi (etika)")
    ap.add_argument("--fix-age", action="append", default=[],
                    help="tinglovchi o'zi tasdiqlagan yosh tuzatishi: fayl nomidagi qism=yosh, masalan natija_guruh3_L12=21")
    ap.add_argument("--headphones", choices=["all", "ha", "yo'q"], default="all",
                    help="faqat quloqchin bilan (ha) yoki quloqchinsiz (yo'q) tinglaganlar")
    a = ap.parse_args(argv)

    key = {k["clip"]: k for k in csv.DictReader(open(os.path.join(a.set, "key_private.csv"), encoding="utf-8"))}
    text = {m["clip"]: m["text"] for m in json.load(open(os.path.join(a.set, "manifest.json"), encoding="utf-8"))["clips"]}
    files = sorted(glob.glob(os.path.join(a.results, "*.json")))
    if not files:
        sys.exit(f"{a.results} da natija fayllari yo'q")

    ratings, trans, kept, dropped, trans_dropped, check_fixed = {}, {}, [], [], [], []
    for i, f in enumerate(files):
        r = json.load(open(f, encoding="utf-8"))
        lid = f"L{i + 1:02d}"
        info = r.get("info", {})
        for fx in a.fix_age:
            who, age = fx.split("=", 1)
            if who in os.path.basename(f):
                info["age"] = int(age)
        reason = None
        if info.get("native") != "ha" and not a.include_non_native:
            reason = "ona tili o'zbek emas"
        if isinstance(info.get("age"), (int, float)) and info["age"] < a.min_age:
            reason = reason or f"yoshi {info['age']} < {a.min_age}"
        if a.headphones != "all" and info.get("headphones") != a.headphones:
            continue
        first, rep = {}, {}
        for m in r["mos"]:
            (rep if str(m.get("key", "")).endswith("_rep") else first).setdefault(m["clip"], m["score"])
        if not rep:   # eski formatda key yo'q: bir xil klipning ikkinchi bahosi takroriy
            seen = {}
            for m in r["mos"]:
                if m["clip"] in seen:
                    rep[m["clip"]] = m["score"]
                seen.setdefault(m["clip"], m["score"])
            first = seen
        for c, s in rep.items():
            if abs(s - first.get(c, s)) > a.max_rep_diff:
                reason = reason or f"izchil emas (takroriy klip: {first[c]} va {s})"
        if reason:
            dropped.append((os.path.basename(f), reason))
            continue
        kept.append(lid)
        for c, s in first.items():
            ratings.setdefault(key[c]["system"], {}).setdefault(lid, []).append(s)
        rated = {m["clip"] for m in r["mos"]}
        check_texts = list({text[c] for c, k in key.items() if k["system"] == "gt" and c not in rated})
        errs = []
        for t in r.get("trans", []):
            hyp, changed = strip_check_sentence(t["text"], text[t["clip"]], check_texts)
            if changed:
                check_fixed.append((os.path.basename(f), t["clip"], "band chiqarildi" if not hyp.strip() else "boshi kesildi"))
            if hyp.strip():
                errs.append((key[t["clip"]]["system"], error_counts(text[t["clip"]], hyp)))
        if errs:
            cer_l = 100 * sum(e["char_err"] for _, e in errs) / max(1, sum(e["char_len"] for _, e in errs))
            manual = any(x in os.path.basename(f) for x in a.exclude_trans)
            if manual or cer_l > a.max_trans_cer:
                trans_dropped.append((os.path.basename(f), f"CER {cer_l:.0f}%" + (" (qo'lda)" if manual else "")))
                errs = []
        for sname, e in errs:
            trans.setdefault(sname, []).append(e)

    systems = sorted(ratings, key=lambda s: (s != "gt", s))
    rows = []
    for s in systems:
        allv = [x for v in ratings[s].values() for x in v]
        lo, hi = boot_mean_ci(ratings[s])
        tr = trans.get(s, [])
        cer = 100 * sum(e["char_err"] for e in tr) / max(1, sum(e["char_len"] for e in tr)) if tr else float("nan")
        wer = 100 * sum(e["word_err"] for e in tr) / max(1, sum(e["word_len"] for e in tr)) if tr else float("nan")
        rows.append([s, len(allv), f"{sum(allv) / len(allv):.2f} [{lo:.2f}–{hi:.2f}]", len(tr), f"{cer:.2f}", f"{wer:.2f}"])
    os.makedirs(a.out, exist_ok=True)
    write_table(rows, ["System", "Ratings", "MOS [95% CI]", "Transcribed", "Human CER (%)", "Human WER (%)"], a.out,
                "table_mos", f"Subjective evaluation: {len(kept)} native listeners; MOS of naturalness (1–5) and "
                "intelligibility from listener transcriptions")
    try:
        from scipy.stats import mannwhitneyu
        pairs = list(combinations(systems, 2))
        prs = []
        for x, y in pairs:
            vx = [v for vv in ratings[x].values() for v in vv]
            vy = [v for vv in ratings[y].values() for v in vv]
            p = mannwhitneyu(vx, vy, alternative="two-sided").pvalue
            prs.append([f"{x} vs {y}", f"{sum(vx) / len(vx) - sum(vy) / len(vy):+.2f}", f"{p:.4f}",
                        f"{min(1.0, p * len(pairs)):.4f}", "yes" if p * len(pairs) < 0.05 else "no"])
        with open(os.path.join(a.out, "table_mos_pairs.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Comparison", "ΔMOS", "p (Mann–Whitney)", "p (Bonferroni)", "Sig."])
            w.writerows(prs)
    except ImportError:
        prs = []
        print("scipy yo'q — juftlik testlari o'tkazib yuborildi")

    print(f"Tinglovchilar: {len(files)}, hisobga olingan: {len(kept)}")
    for f, why in dropped:
        print(f"  chiqarildi: {f} — {why}")
    for f, c, why in check_fixed:
        print(f"  ovoz sozlash gapi yozilgan: {f} {c} — {why}")
    for f, why in trans_dropped:
        print(f"  transkripsiyasi chiqarildi (MOS qoldi): {f} — {why}")
    for r in rows:
        print("  " + " | ".join(map(str, r)))
    for r in prs:
        print("  " + " | ".join(r))


if __name__ == "__main__":
    main()
