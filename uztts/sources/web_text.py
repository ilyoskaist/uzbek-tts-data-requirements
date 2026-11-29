"""Veb-sahifadan kitob matnini olish (audiokitob uchun mos matn)."""
from __future__ import annotations

import re
import urllib.request
from html import unescape

_UA = "Mozilla/5.0 (compatible; uztts-dataset-agent/0.1; +https://github.com/)"


def fetch_url(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|nav|header|footer|aside|form).*?</\1>", " ", html)
    html = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</h\d>|</li>", "\n", html)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    text = unescape(text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def fetch_text(url: str) -> str:
    """HTML, TXT yoki EPUB (zip) havolasidan toza matn qaytaradi."""
    data = fetch_url(url)
    low = url.lower()
    if low.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    if low.endswith(".epub"):
        import io
        import zipfile
        parts = []
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in sorted(z.namelist()):
                if n.lower().endswith((".xhtml", ".html", ".htm")):
                    parts.append(html_to_text(z.read(n).decode("utf-8", errors="ignore")))
        return "\n\n".join(parts)
    if low.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            import io
            r = PdfReader(io.BytesIO(data))
            return "\n".join((p.extract_text() or "") for p in r.pages)
        except ImportError as e:
            raise RuntimeError("PDF uchun `pip install pypdf`") from e
    return html_to_text(data.decode("utf-8", errors="ignore"))


def biggest_text_block(text: str, min_chars: int = 2000) -> str:
    """Sahifadagi eng uzun matn bloki (menyu/izohlardan tozalash uchun oddiy evristika)."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text)]
    blocks = [b for b in blocks if len(b) >= 200]
    if not blocks:
        return text
    # Ketma-ket uzun bloklarni birlashtiramiz
    merged, cur = [], []
    for b in blocks:
        cur.append(b)
    merged.append("\n\n".join(cur))
    best = max(merged, key=len)
    return best if len(best) >= min_chars else text
