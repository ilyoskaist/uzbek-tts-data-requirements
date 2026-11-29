"""Ikki ASR (Whisper-large-v3 va o'zbek ASR) natijalarini bitta jadvalga birlashtiradi va
bootstrap 95% ishonch oraliqlarini hisoblaydi.

  python paper/combine_eval.py --eval paper/eval --eval-uz paper/eval_kotib --out paper/figures/tables
  # VITS natijalari bilan birga (evaluate_vits.py chiqishi):
  python paper/combine_eval.py --eval paper/eval --eval-uz paper/eval_kotib \
      --vits paper/eval_vits_whisper --vits-uz paper/eval_vits_kotib --out paper/figures/tables

Natija: table_eval_combined.csv/.tex, table_significance.csv/.tex
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import random

B = 2000  # bootstrap takrorlari


def load(path):
    per = collections.defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(path, "per_utt.csv"), encoding="utf-8")):
        per[r["checkpoint"]][r["utt_id"]] = r
    summ = {r["checkpoint"]: r for r in csv.DictReader(open(os.path.join(path, "summary.csv"), encoding="utf-8"))}
    return per, summ


def rate(rows, kind):
    e = sum(float(r[f"{kind}_err"]) for r in rows)
    n = sum(float(r[f"{kind}_len"]) for r in rows) or 1.0
    return 100.0 * e / n


def boot_ci(d, utts, kind, rnd):
    vals = []
    for _ in range(B):
        s = [d[u] for u in (rnd.choice(utts) for _ in utts)]
        vals.append(rate(s, kind))
    vals.sort()
    return vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def boot_diff(a, b, utts, kind, rnd):
    """Juftlashgan bootstrap: rate(a) - rate(b), 95% oraliq."""
    vals = []
    for _ in range(B):
        idx = [rnd.choice(utts) for _ in utts]
        vals.append(rate([a[u] for u in idx], kind) - rate([b[u] for u in idx], kind))
    vals.sort()
    return rate([a[u] for u in utts], kind) - rate([b[u] for u in utts], kind), vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


def name_of(ck, summ):
    if ck == "ground_truth":
        return "Ground truth"
    if ck == "pretrained":
        return "Pre-trained (no fine-tuning)"
    if ck.startswith("vits_"):
        dp = f", σ_dp={ck.split('_dp')[1]}" if "_dp" in ck else ""
        return f"VITS (from scratch), {int(float(summ[ck]['update'])):,} steps{dp}"
    return f"Fine-tuned, {int(float(summ[ck]['update'])):,} upd."


def tex(rows, header, path, caption, label):
    def esc(x):
        return (str(x).replace("%", r"\%").replace("_", r"\_").replace("±", r"$\pm$").replace("–", "--"))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\\begin{table*}[t]\n\\centering\n" + f"\\caption{{{esc(caption)}}}\n")
        f.write("\\begin{tabular}{l" + "c" * (len(header) - 1) + "}\n\\toprule\n")
        f.write(" & ".join(esc(h) for h in header) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(esc(x) for x in r) + " \\\\\n")
        f.write(f"\\bottomrule\n\\end{{tabular}}\n\\label{{tab:{label}}}\n\\end{{table*}}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, help="Whisper-large-v3 natijalari papkasi")
    ap.add_argument("--eval-uz", required=True, help="o'zbek ASR natijalari papkasi")
    ap.add_argument("--uz-name", default="Kotib/uzbek_stt_v1")
    ap.add_argument("--vits", help="VITS: Whisper-large-v3 natijalari papkasi (ixtiyoriy)")
    ap.add_argument("--vits-uz", help="VITS: o'zbek ASR natijalari papkasi")
    ap.add_argument("--rtf-from", action="append", default=[],
                    help="RTF shu papkalarning summary.csv sidan olinadi (masalan F5 qayta sintezi: paper/eval_f5_rtf)")
    ap.add_argument("--vits-steps", help="jadvalga kiradigan VITS qadamlari, masalan 400000,800000 (standart: hammasi)")
    ap.add_argument("--out", default="paper/figures/tables")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rnd = random.Random(a.seed)
    pw, sw = load(a.eval)
    pu, su = load(a.eval_uz)
    order = ["ground_truth", "pretrained"] + sorted(
        [c for c in su if c not in ("ground_truth", "pretrained")], key=lambda c: float(su[c]["update"]))
    f5_last = order[-1]
    vits = []
    for path, per, summ in ((a.vits_uz, pu, su), (a.vits, pw, sw)):
        if path:   # asl yozuv qatori F5 baholashidan olinadi; VITS papkasidan faqat vits_* qatorlari
            pv, sv = load(path)
            per.update({c: v for c, v in pv.items() if c.startswith("vits_")})
            summ.update({c: v for c, v in sv.items() if c.startswith("vits_")})
    for path in a.rtf_from:   # sintez qayta ishlatilgan baholashlarda RTF yo'q — alohida o'lchanganidan olinadi
        for r in csv.DictReader(open(os.path.join(path, "summary.csv"), encoding="utf-8")):
            for summ in (su, sw):
                if r["checkpoint"] in summ and r.get("rtf"):
                    summ[r["checkpoint"]]["rtf"] = r["rtf"]
    if a.vits_uz:
        vits = sorted([c for c in su if c.startswith("vits_")], key=lambda c: float(su[c]["update"]))
        if a.vits_steps:
            want = {int(x) for x in a.vits_steps.split(",")}
            vits = [c for c in vits if int(float(su[c]["update"])) in want]
        order += vits
    utts = sorted(set.intersection(*[set(pu[c]) for c in order], *[set(pw[c]) for c in order if c in pw]))
    print(f"Umumiy gaplar: {len(utts)}")

    header = ["System", "CER (uz-ASR)", "WER (uz-ASR)", "CER (Whisper-v3)", "WER (Whisper-v3)", "SIM", "UTMOS", "RTF"]
    rows = []
    for ck in order:
        cer_u = rate([pu[ck][u] for u in utts], "char")
        wer_u = rate([pu[ck][u] for u in utts], "word")
        lo_c, hi_c = boot_ci(pu[ck], utts, "char", rnd)
        lo_w, hi_w = boot_ci(pu[ck], utts, "word", rnd)
        cer_w = rate([pw[ck][u] for u in utts], "char") if ck in pw else float("nan")
        wer_w = rate([pw[ck][u] for u in utts], "word") if ck in pw else float("nan")
        s = sw.get(ck, su[ck])
        rtf = s.get("rtf") or ""
        rows.append([name_of(ck, su),
                     f"{cer_u:.2f} [{lo_c:.2f}–{hi_c:.2f}]", f"{wer_u:.2f} [{lo_w:.2f}–{hi_w:.2f}]",
                     f"{cer_w:.2f}", f"{wer_w:.2f}",
                     f"{float(s['sim_mean']):.3f} ± {float(s['sim_std']):.3f}",
                     f"{float(s['utmos_mean']):.2f} ± {float(s['utmos_std']):.2f}",
                     f"{float(rtf):.4f}" if rtf not in ("", "nan") else "–"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "table_eval_combined.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    tex(rows, header, os.path.join(a.out, "table_eval_combined.tex"),
        f"Objective evaluation on {len(utts)} held-out utterances. uz-ASR: {a.uz_name}; Whisper-v3: "
        "openai/whisper-large-v3. Brackets: 95% bootstrap confidence interval.", "eval_combined")

    sig_header = ["Comparison", "ΔCER (pp)", "95% CI", "Sig.", "ΔWER (pp)", "95% CI", "Sig."]
    sig = []
    pairs = [(c, "ground_truth") for c in order if c not in ("ground_truth",)] + \
            [(c, "pretrained") for c in order if c not in ("ground_truth", "pretrained") and c not in vits] + \
            [(c, f5_last) for c in vits]
    for x, y in pairs:
        dc, lc, hc = boot_diff(pu[x], pu[y], utts, "char", rnd)
        dw, lw, hw = boot_diff(pu[x], pu[y], utts, "word", rnd)
        yes = lambda lo, hi: "yes" if (lo > 0 or hi < 0) else "no"  # noqa: E731
        sig.append([f"{name_of(x, su)} vs {name_of(y, su)}", f"{dc:+.2f}", f"[{lc:+.2f}, {hc:+.2f}]", yes(lc, hc),
                    f"{dw:+.2f}", f"[{lw:+.2f}, {hw:+.2f}]", yes(lw, hw)])
    with open(os.path.join(a.out, "table_significance.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(sig_header)
        w.writerows(sig)
    tex(sig, [h.replace("Δ", "$\\Delta$") for h in sig_header], os.path.join(a.out, "table_significance.tex"),
        f"Paired bootstrap ({B} resamples) differences in uz-ASR error rates. "
        "Sig.: the 95% CI excludes zero.", "significance")
    for r in rows:
        print(" | ".join(r))
    print()
    for r in sig:
        print(" | ".join(r))
    print(f"\nTayyor: {a.out}/table_eval_combined.(csv|tex), table_significance.(csv|tex)")


if __name__ == "__main__":
    main()
