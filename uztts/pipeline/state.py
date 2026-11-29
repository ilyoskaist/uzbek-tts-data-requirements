"""Ish holati (resumable): manbalar, yuklangan fayllar, kliplar — JSON fayllarda."""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Iterable

from ..sources.registry import SEED_SOURCES, Source


class Workspace:
    """work_dir/
         sources.json      — barcha manbalar (seed + agent topganlari)
         items.jsonl       — yuklangan audio birliklari (video/fayl) va ularning holati
         clips.jsonl       — kesilgan kliplar (segment + sifat + speaker ball)
         raw/  aligned/  clips/  dataset/
    """

    def __init__(self, work_dir: str):
        self.dir = work_dir
        for sub in ("raw", "text", "aligned", "clips", "dataset", "logs"):
            os.makedirs(os.path.join(work_dir, sub), exist_ok=True)
        self._lock = threading.Lock()
        self.sources_path = os.path.join(work_dir, "sources.json")
        self.items_path = os.path.join(work_dir, "items.jsonl")
        self.clips_path = os.path.join(work_dir, "clips.jsonl")
        if not os.path.exists(self.sources_path):
            self.save_sources(SEED_SOURCES)

    def path(self, *parts: str) -> str:
        return os.path.join(self.dir, *parts)

    # ---- sources ----
    def load_sources(self) -> list[Source]:
        with open(self.sources_path, encoding="utf-8") as f:
            return [Source.from_dict(d) for d in json.load(f)]

    def save_sources(self, sources: Iterable[Source]) -> None:
        with self._lock, open(self.sources_path, "w", encoding="utf-8") as f:
            json.dump([s.to_dict() for s in sources], f, ensure_ascii=False, indent=2)

    def add_source(self, src: Source) -> Source:
        sources = self.load_sources()
        sources = [s for s in sources if s.id != src.id] + [src]
        self.save_sources(sources)
        return src

    def get_source(self, source_id: str) -> Source | None:
        return next((s for s in self.load_sources() if s.id == source_id), None)

    # ---- jsonl helpers ----
    def _append(self, path: str, rec: dict[str, Any]) -> None:
        rec.setdefault("ts", time.time())
        with self._lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _read(self, path: str) -> list[dict[str, Any]]:
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def add_item(self, rec: dict[str, Any]) -> None:
        self._append(self.items_path, rec)

    def items(self) -> list[dict[str, Any]]:
        """Bir xil id bo'yicha oxirgi yozuv g'olib (holat yangilanishi)."""
        latest: dict[str, dict[str, Any]] = {}
        for r in self._read(self.items_path):
            latest[r["id"]] = {**latest.get(r["id"], {}), **r}
        return list(latest.values())

    def add_clips(self, recs: Iterable[dict[str, Any]]) -> None:
        with self._lock, open(self.clips_path, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def clips(self) -> list[dict[str, Any]]:
        return self._read(self.clips_path)

    # ---- stats ----
    def stats(self) -> dict[str, Any]:
        clips = self.clips()
        kept = [c for c in clips if c.get("keep")]
        hours = lambda cs: round(sum(c["duration_s"] for c in cs) / 3600, 2)  # noqa: E731
        by_src: dict[str, float] = {}
        by_spk: dict[str, float] = {}
        for c in kept:
            by_src[c["source_id"]] = by_src.get(c["source_id"], 0) + c["duration_s"] / 3600
            by_spk[str(c.get("speaker", "?"))] = by_spk.get(str(c.get("speaker", "?")), 0) + c["duration_s"] / 3600
        return {
            "n_sources": len(self.load_sources()),
            "n_items": len(self.items()),
            "n_clips_total": len(clips),
            "n_clips_kept": len(kept),
            "hours_total": hours(clips),
            "hours_kept": hours(kept),
            "hours_by_source": {k: round(v, 2) for k, v in sorted(by_src.items(), key=lambda x: -x[1])},
            "hours_by_speaker": {k: round(v, 2) for k, v in sorted(by_spk.items(), key=lambda x: -x[1])[:10]},
        }
