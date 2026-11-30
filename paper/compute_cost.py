"""Hisoblash xarajati: o'qitish GPU vaqti, sintez tezligi va umumiy jadval (maqoladagi "Computational cost" jadvali).

  # 1) o'qitish vaqti — TensorBoard loglaridan (GPU kerak emas, o'qitish ketayotganda ham ishlatsa bo'ladi)
  python paper/compute_cost.py train-time --vits "~/vits_runs/vits_*" --f5-runs ~/F5-TTS/runs \
      --f5-ckpts ~/F5-TTS/ckpts --out paper/compute_cost/train_time.json

  # 2) sintez vaqti — baholash natijalaridan (per_utt.csv: synth_s, audio_s)
  python paper/compute_cost.py synth --out paper/compute_cost/synth.json \
      --csv "F5-TTS=paper/eval_f5_rtf/per_utt.csv:model_last" \
      --csv "VITS=paper/eval_vits_notrim_dp0/per_utt.csv:vits_800000_dp0" \
      --csv "MMS-TTS=paper/eval_mms_kotib/per_utt.csv"

  # 3) GPU xotirasi va FLOPs — paper/cost_probe.py (GPU bo'sh bo'lishi kerak), keyin jadval:
  python paper/compute_cost.py table --dir paper/compute_cost

O'qitish vaqti: TensorBoard event fayllaridagi yozuvlar vaqti (wall_time) bo'yicha. Ikki yozuv orasidagi farq --gap
daqiqadan katta bo'lsa (tok o'chishi, to'xtatib qo'yish), u oraliq hisobga olinmaydi: natija — GPU haqiqatan band
bo'lgan vaqt (har epochdagi eval ham kiradi). Event fayllar protobuf'siz, faqat yozuv sarlavhasidan o'qiladi (tez).
F5-TTS barcha run'larni bitta runs/<exp_name> papkasiga yozadi: fayllar run'larga qadam raqami bo'yicha ajratiladi
(yangi run qadam ~0 dan boshlanadi) va checkpoint fayllarining vaqti bo'yicha ckpts/<dataset> papkalariga bog'lanadi.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import statistics as st
import struct

# maqolaga kirmaydigan run'lar: sinov run'lari va UZTTS_EXCLUDE_RUNS (vergul bilan) dagi nomlar
PRIVATE = ("_sinov", "cost_probe") + tuple(x.strip().lower() for x in os.environ.get("UZTTS_EXCLUDE_RUNS", "").split(",")
                                          if x.strip())


# ---------------------------------------------------------------- event fayllar
def _varint(b, i):
    x = s = 0
    while i < len(b):
        c = b[i]
        i += 1
        x |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            break
    return x, i


def read_events(path):
    """[(wall_time, step)] — faqat summary (skalyar/audio) yozuvlari; oxirgi chala yozuv tashlanadi."""
    out = []
    with open(path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12:
                break
            n = struct.unpack("<Q", h[:8])[0]
            head = f.read(min(n, 32))
            if len(head) < min(n, 32):
                break
            f.seek(n - len(head) + 4, 1)
            i, wt, step, field = 0, None, 0, None
            while i < len(head):
                tag = head[i]
                i += 1
                if tag == 0x09:
                    wt = struct.unpack("<d", head[i:i + 8])[0]
                    i += 8
                elif tag == 0x10:
                    step, i = _varint(head, i)
                else:
                    field = tag >> 3
                    break
            if wt is not None and field == 5:
                out.append((wt, step))
    return out


def active_stats(events, gap_s, at_steps=()):
    events = sorted(events)
    active, gaps, reached = 0.0, 0, {}
    for (t0, _), (t1, s1) in zip(events, events[1:]):
        d = t1 - t0
        if d < gap_s:
            active += d
        else:
            gaps += 1
        for s in at_steps:
            if s not in reached and s1 >= s:
                reached[s] = active
    upd = max(s for _, s in events)
    return {"updates": upd, "active_h": round(active / 3600, 2), "wall_h": round((events[-1][0] - events[0][0]) / 3600, 2),
            "interruptions": gaps, "s_per_update": round(active / max(1, upd), 4),
            "h_at_step": {str(s): round(v / 3600, 2) for s, v in reached.items()}}


def f5_runs(runs_dir, ckpts_dir):
    files = sorted(glob.glob(os.path.join(os.path.expanduser(runs_dir), "**", "events.out.tfevents.*"), recursive=True))
    segs = []
    for p in files:
        ev = read_events(p)
        if ev:
            segs.append({"file": p, "ev": ev, "t0": min(t for t, _ in ev), "t1": max(t for t, _ in ev),
                         "first": min(s for _, s in ev)})
    segs.sort(key=lambda s: s["t0"])
    runs = []
    for s in segs:   # resume qilingan run qadam > 0 dan davom etadi
        if runs and s["first"] > 1000:
            runs[-1].append(s)
        else:
            runs.append([s])
    ck_times = {}
    for d in glob.glob(os.path.join(os.path.expanduser(ckpts_dir), "*")):
        ts = [os.path.getmtime(p) for p in glob.glob(os.path.join(d, "model_*")) if os.path.isfile(p)]
        if ts:
            ck_times[os.path.basename(d)] = ts
    out = {}
    for k, r in enumerate(runs):
        t0, t1 = r[0]["t0"], r[-1]["t1"]
        score = {d: sum(t0 - 60 <= t <= t1 + 3 * 3600 for t in ts) for d, ts in ck_times.items()}
        best = max(score, key=score.get) if score and max(score.values()) > 0 else f"f5_run{k + 1}"
        label = best if best not in out else f"{best}#{k + 1}"
        ev = [e for s in r for e in s["ev"]]
        out[label] = {"kind": "f5", "files": [os.path.basename(s["file"]) for s in r],
                      **active_stats(ev, GAP, (50000, 100000, 200000, 227200))}
    return out


def cmd_train_time(a):
    global GAP
    GAP = a.gap * 60
    res = {}
    for pat in a.vits:
        for d in sorted(glob.glob(os.path.expanduser(pat))):
            name = re.sub(r"-[A-Z][a-z]+-\d+-\d{4}_.*$", "", os.path.basename(d))
            if any(x in d.lower() for x in PRIVATE) and not a.include_private:
                continue
            ev = [e for p in glob.glob(os.path.join(d, "events.out.tfevents.*")) for e in read_events(p)]
            if not ev:
                print(f"[train-time] {d}: event fayl yo'q")
                continue
            key = name if name not in res else os.path.basename(d)
            res[key] = {"kind": "vits", "dir": os.path.basename(d),
                        **active_stats(ev, GAP, (50000, 100000, 200000, 400000, 800000))}
    if a.f5_runs:
        res.update(f5_runs(a.f5_runs, a.f5_ckpts or os.path.join(os.path.dirname(a.f5_runs.rstrip("/")), "ckpts")))
    for k, v in res.items():
        print(f"{k:28s} {v['kind']:4s} {v['updates']:>7d} qadam  GPU {v['active_h']:6.2f} soat  "
              f"(devor {v['wall_h']:6.2f}, {v['interruptions']} uzilish)  {v['s_per_update']:.3f} s/qadam  {v['h_at_step']}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"-> {a.out}  (F5 run nomlarini tekshiring: noto'g'ri bog'langan bo'lsa, ayting)")


# ---------------------------------------------------------------- sintez
def cmd_synth(a):
    res = {}
    for spec in a.csv:
        label, rest = spec.split("=", 1)
        path, _, ck = rest.partition(":")
        rows = [r for r in csv.DictReader(open(path, encoding="utf-8"))
                if r["checkpoint"] != "ground_truth" and (not ck or r["checkpoint"] == ck)]
        s = [float(r["synth_s"]) for r in rows]
        au = [float(r["audio_s"]) for r in rows]
        res[label] = {"n": len(rows), "rtf": round(sum(s) / sum(au), 4), "ms_per_audio_s": round(1000 * sum(s) / sum(au), 1),
                      "latency_median_ms": round(1000 * st.median(s)), "latency_p95_ms": round(1000 * sorted(s)[int(0.95 * len(s))]),
                      "audio_mean_s": round(st.mean(au), 2)}
        print(label, res[label])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)


# ---------------------------------------------------------------- jadval
def _hours_of(label):
    m = re.search(r"(\d+)(p\d+)?h", label)
    return float(m.group(1) + (("." + m.group(2)[1:]) if m.group(2) else "")) if m else 30.0


def cmd_table(a):
    d = a.dir
    tt = json.load(open(os.path.join(d, "train_time.json"), encoding="utf-8"))
    syn = json.load(open(os.path.join(d, "synth.json"), encoding="utf-8"))
    pv = json.load(open(os.path.join(d, "probe_vits.json"))) if os.path.exists(os.path.join(d, "probe_vits.json")) else {}
    pf = json.load(open(os.path.join(d, "probe_f5.json"))) if os.path.exists(os.path.join(d, "probe_f5.json")) else {}

    # har bir run: maʼlumot hajmi tajribasi (F5 227.2k, VITS 200k) va asosiy VITS
    per = []
    for k, v in tt.items():
        seed = re.search(r"_s(\d)$", k)
        h = _hours_of(k)
        if seed and not a.with_seeds:
            continue
        if v["kind"] == "f5":
            per.append(["F5-TTS", h, seed.group(1) if seed else "0", v["updates"], v["active_h"], v["s_per_update"]])
        else:
            h200 = v["h_at_step"].get("200000", v["active_h"])
            per.append(["VITS", h, "0", min(v["updates"], 200000), h200, round(3600 * h200 / max(1, min(v["updates"], 200000)), 4)])
            if not re.search(r"\d+(p\d+)?h", k) and v["updates"] > 210000:   # asosiy run (nomida hajm yo'q)
                per.append(["VITS (main)", h, "0", v["updates"], v["active_h"], v["s_per_update"]])
    per.sort(key=lambda r: (r[0], r[1], r[2]))
    with open(os.path.join(d, "table_train_time_runs.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["system", "hours_data", "subset_seed", "updates", "gpu_hours", "s_per_update"])
        w.writerows(per)

    def agg(sys_name):
        r = [x for x in per if x[0] == sys_name]
        return (st.mean(x[4] for x in r), min(x[4] for x in r), max(x[4] for x in r), len(r),
                st.mean(x[5] for x in r)) if r else None

    def fl(x):
        if not x:
            return "--"
        e = int(math.floor(math.log10(x)))
        return f"{x / 10 ** e:.1f}e{e}"

    rows = []
    f5a, va, vm = agg("F5-TTS"), agg("VITS"), [x for x in per if x[0] == "VITS (main)"]
    f5_upd = 227200
    rows.append(["F5-TTS fine-tuning", f"{f5_upd:,}", f"{f5a[0]:.1f} ({f5a[1]:.1f}–{f5a[2]:.1f}), n={f5a[3]}" if f5a else "--",
                 f"{f5a[4]:.3f}" if f5a else "--", f"{pf.get('mem_alloc_gb', float('nan')):.1f}",
                 fl(pf.get("flops_per_update", 0) * f5_upd), f"{syn.get('F5-TTS', {}).get('ms_per_audio_s', '--')}"])
    rows.append(["VITS from scratch (subsets)", "200,000", f"{va[0]:.1f} ({va[1]:.1f}–{va[2]:.1f}), n={va[3]}" if va else "--",
                 f"{va[4]:.3f}" if va else "--", f"{pv.get('mem_alloc_gb', float('nan')):.1f}",
                 fl(pv.get("flops_per_update", 0) * 200000), f"{syn.get('VITS', {}).get('ms_per_audio_s', '--')}"])
    if vm:
        rows.append(["VITS from scratch (30 h, main)", f"{vm[0][3]:,}", f"{vm[0][4]:.1f}", f"{vm[0][5]:.3f}",
                     f"{pv.get('mem_alloc_gb', float('nan')):.1f}", fl(pv.get("flops_per_update", 0) * vm[0][3]),
                     f"{syn.get('VITS', {}).get('ms_per_audio_s', '--')}"])
    if pf.get("flops_per_padded_frame"):
        rows.append(["F5-TTS pre-training (published config, estimate)", "1,250,000", "--", "--", "--",
                     fl(pf["flops_per_padded_frame"] * 307200 * 1_250_000), "--"])
    hdr = ["Stage", "Updates", "GPU time, h", "s/update (logs)", "Peak memory allocated, GB", "Training FLOPs", "ms per 1 s of audio"]
    with open(os.path.join(d, "table_compute.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)
    for r in [hdr] + rows:
        print(" | ".join(map(str, r)))
    print(f"-> {d}/table_compute.csv, {d}/table_train_time_runs.csv")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train-time")
    p.add_argument("--vits", action="append", default=[], help="VITS run papkalari (glob)")
    p.add_argument("--f5-runs", help="F5-TTS runs/ papkasi (TensorBoard)")
    p.add_argument("--f5-ckpts", help="F5-TTS ckpts/ papkasi (run nomlarini aniqlash uchun)")
    p.add_argument("--gap", type=float, default=10.0, help="daqiqa: bundan uzun tanaffus hisobga olinmaydi")
    p.add_argument("--include-private", action="store_true")
    p.add_argument("--out", default="paper/compute_cost/train_time.json")
    p = sub.add_parser("synth")
    p.add_argument("--csv", action="append", required=True, help="NOM=per_utt.csv[:checkpoint]")
    p.add_argument("--out", default="paper/compute_cost/synth.json")
    p = sub.add_parser("table")
    p.add_argument("--dir", default="paper/compute_cost")
    p.add_argument("--with-seeds", action="store_true", help="takroriy 1 soatlik to'plamlarni ham o'rtachaga qo'shish")
    a = ap.parse_args(argv)
    {"train-time": cmd_train_time, "synth": cmd_synth, "table": cmd_table}[a.cmd](a)


GAP = 600.0

if __name__ == "__main__":
    main()
