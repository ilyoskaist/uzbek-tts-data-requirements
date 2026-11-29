"""Buyruq qatori interfeysi.

  python -m uztts.cli discover   --work-dir work            # manbalarni qidirish (HF + YouTube)
  python -m uztts.cli add        --work-dir work --id yt_x --type youtube --url ... --text-url ...
  python -m uztts.cli ingest     --work-dir work --source feruzaspeech --limit 500
  python -m uztts.cli build      --work-dir work --target-hours 30
  python -m uztts.cli cv-speakers --tsv cv/uz/validated.tsv
  python -m uztts.cli status     --work-dir work
  python -m uztts.cli normalize  "Matn 2024-yil 25%"                     # matn normalizatsiyasini sinash
"""
from __future__ import annotations

import argparse
import json
import sys

from .pipeline.state import Workspace


def _print(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def main(argv=None):
    p = argparse.ArgumentParser(prog="uztts", description="O'zbek TTS dataset agenti")
    sub = p.add_subparsers(dest="cmd", required=True)

    def wd(sp):
        sp.add_argument("--work-dir", default="work")

    s = sub.add_parser("discover", help="HF va YouTube'dan nomzod manbalarni topish"); wd(s)
    s.add_argument("--no-hf", action="store_true"); s.add_argument("--no-youtube", action="store_true")
    s.add_argument("--query", action="append", default=[])

    s = sub.add_parser("add", help="Manba qo'shish"); wd(s)
    for a in ("--id", "--type", "--url"):
        s.add_argument(a, required=True)
    s.add_argument("--title", default=""); s.add_argument("--license", default="unknown")
    s.add_argument("--text-url"); s.add_argument("--extra", default="{}", help="JSON")
    s.add_argument("--single-speaker", action="store_true")

    s = sub.add_parser("ingest", help="Manbani yuklab olish"); wd(s)
    s.add_argument("--source", required=True); s.add_argument("--limit", type=int)
    s.add_argument("--speakers", default="", help="vergul bilan speaker idlar")
    s.add_argument("--sample-rate", type=int, default=24000)

    s = sub.add_parser("build", help="Tekislash, kesish, filtrlash, yig'ish"); wd(s)
    s.add_argument("--target-hours", type=float); s.add_argument("--out-dir")
    s.add_argument("--sample-rate", type=int, default=24000)
    s.add_argument("--aligner", choices=["auto", "mms", "whisper"], default="auto")
    s.add_argument("--whisper-model", default="large-v3")
    s.add_argument("--verify-asr", action="store_true"); s.add_argument("--no-speaker-check", action="store_true")
    s.add_argument("--apostrophe", choices=["modifier", "ascii"], default="modifier")
    s.add_argument("--max-dur", type=float, default=12.0)
    s.add_argument("--skip-long", action="store_true", help="tekislash kerak bo'lgan uzun audiolarni o'tkazish (GPU yo'q bo'lsa)")
    s.add_argument("--config", help="config.example.yaml kabi YAML (CLI bayroqlari ustun)")

    s = sub.add_parser("cv-speakers", help="Common Voice validated.tsv bo'yicha eng faol diktorlar")
    s.add_argument("--tsv", required=True); s.add_argument("--top", type=int, default=10)


    s = sub.add_parser("status"); wd(s)
    s = sub.add_parser("normalize"); s.add_argument("text", nargs="+")
    s.add_argument("--ascii", action="store_true")

    a = p.parse_args(argv)

    if a.cmd == "normalize":
        from .text import normalize_text
        print(normalize_text(" ".join(a.text), apostrophe="ascii" if a.ascii else "modifier"))
        return
    if a.cmd == "cv-speakers":
        from .pipeline.ingest import cv_speaker_stats
        _print(cv_speaker_stats(a.tsv, a.top)); return

    ws = Workspace(a.work_dir)
    if a.cmd == "status":
        _print(ws.stats()); return
    if a.cmd == "discover":
        out = {}
        if not a.no_hf:
            from .sources import hf_search
            out["huggingface"] = hf_search.search_datasets(a.query or None)
        path = ws.path("logs", "candidates.json")
        json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2, default=str)
        _print({"saved": path, "n_hf": len(out.get("huggingface", [])),
                "n_youtube": sum(len(v) for v in out.get("youtube", {}).values())}); return
    if a.cmd == "add":
        from .sources.registry import Source, SourceType
        src = Source(id=a.id, type=SourceType(a.type), url=a.url, title=a.title, license=a.license,
                     text_url=a.text_url, single_speaker=a.single_speaker or None, extra=json.loads(a.extra))
        ws.add_source(src); _print(src.to_dict()); return
    if a.cmd == "ingest":
        from .pipeline.ingest import ingest
        src = ws.get_source(a.source)
        if not src:
            sys.exit(f"manba topilmadi: {a.source}")
        spk = [x.strip() for x in a.speakers.split(",") if x.strip()] or None
        items = ingest(src, ws, sample_rate=a.sample_rate, limit=a.limit, speakers=spk)
        _print({"new_items": len(items)}); return
    if a.cmd == "build":
        from .pipeline.build import BuildConfig, build
        cfg = BuildConfig(sample_rate=a.sample_rate, aligner=a.aligner, whisper_model=a.whisper_model,
                          verify_asr=a.verify_asr, speaker_check=not a.no_speaker_check,
                          apostrophe=a.apostrophe, max_dur=a.max_dur, skip_long=a.skip_long)
        if a.config:
            import yaml
            from .pipeline.filters import FilterConfig
            y = yaml.safe_load(open(a.config, encoding="utf-8")) or {}
            filt = y.pop("filters", None)
            for k, v in y.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
            if filt:
                cfg.filters = FilterConfig(**filt)
        _print(build(ws, cfg, out_dir=a.out_dir, target_hours=a.target_hours)); return


if __name__ == "__main__":
    main()
