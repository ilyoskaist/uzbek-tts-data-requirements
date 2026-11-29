import importlib.util
import os
import shutil

import numpy as np
import soundfile as sf

from uztts.pipeline.ingest import ingest
from uztts.pipeline.state import Workspace
from uztts.sources.registry import Source, SourceType

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("fetch", os.path.join(ROOT, "scripts", "fetch_feruzaspeech.py"))
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def _fake_repo(tmp_path):
    repo = tmp_path / "repo"
    rows = [("train/a/01.wav", "Birinchi gap.", 3.0), ("train/b/01.wav", "Ikkinchi \"qo'shtirnoq\" gap.", 4.0),
            ("train/c/02.wav", "Uzun gap.", 18.0)]
    lines = ["id\taudio\ttext_latin\ttext_cyrillic"]
    for i, (rel, txt, dur) in enumerate(rows):
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(int(dur * 16000)) / 16000
        sf.write(str(p), (0.3 * np.sin(2 * np.pi * 200 * t)).astype("float32"), 16000)
        lines.append(f"{i}\t{rel}\t{txt}\tкирилл")
    (repo / "train.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def download(repo_id, filename, repo_type=None, local_dir=None):
        dst = os.path.join(local_dir, filename)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(repo / filename, dst)
        return dst
    return download


def test_fetch_then_local_ingest(tmp_path):
    out = tmp_path / "data"
    s = fetch.fetch_split("x/y", "train", str(out), text_col="text_latin", audio_col="audio",
                          download=_fake_repo(tmp_path), log=lambda *_: None)
    assert s["status"] == {"ok": 3}
    assert s["original_sample_rates"] == {16000: 3}
    assert s["hours_over_15s"] > 0
    assert (out / "train/b/01.txt").read_text(encoding="utf-8") == "Ikkinchi \"qo'shtirnoq\" gap."

    ws = Workspace(str(tmp_path / "work"))
    src = Source(id="feruza", type=SourceType.LOCAL, url=str(out))
    items = ingest(src, ws, log=lambda *_: None)
    assert len(items) == 3                       # bir xil "01" nomli fayllar to'qnashmadi
    kinds = sorted(i["kind"] for i in items)
    assert kinds == ["clip", "clip", "long"]     # 18 s > 15 s -> tekislash kerak
    assert all(not i["text"].endswith("\n") for i in items)
    again = ingest(src, ws, log=lambda *_: None)
    assert again == []                           # qayta ishga tushirish xavfsiz
