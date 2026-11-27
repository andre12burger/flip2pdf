"""Adapter for DevTools HAR (HTTP Archive) captures."""

import json
import re
from pathlib import Path
from urllib.parse import urlparse
from flip2pdf.adapters.base import SourceAdapter
from flip2pdf.models import PageAsset, SourceSpec

_IMAGE_EXTS = {".webp", ".jpg", ".jpeg", ".png"}
_PAGE_NUM_RE = re.compile(r"(\d+)(?=\.[a-zA-Z]+$)")


def _natural_page_key(url: str) -> tuple[int, str]:
    path = urlparse(url).path
    m = _PAGE_NUM_RE.search(path)
    return (int(m.group(1)) if m else 10**9, path)


class HarAdapter(SourceAdapter):
    """Extracts ordered high-resolution page image URLs from a browser .har file."""

    name = "har"

    def can_handle(self, source: str) -> bool:
        p = Path(source)
        return p.is_file() and p.suffix.lower() == ".har"

    def resolve(self, source: str) -> SourceSpec:
        har_path = Path(source)
        data = json.loads(har_path.read_text(encoding="utf-8"))
        entries = (data.get("log") or {}).get("entries") or []

        seen_urls: set[str] = set()
        candidates: list[tuple[str, int, dict[str, str]]] = []
        for entry in entries:
            req = entry.get("request") or {}
            resp = entry.get("response") or {}
            url = req.get("url") or ""
            if not url or url in seen_urls:
                continue

            status = int(resp.get("status") or 0)
            if status and status >= 400:
                continue

            content = resp.get("content") or {}
            mime = (content.get("mimeType") or "").lower()
            ext = Path(urlparse(url).path).suffix.lower()
            if not (mime.startswith("image/") or ext in _IMAGE_EXTS):
                continue

            # Skip tiny icons/thumbnails/avatars (< 15 KB when size is known)
            size = int(content.get("size") or resp.get("bodySize") or 0)
            if 0 < size < 15_000:
                continue

            seen_urls.add(url)
            headers = {
                h["name"]: h["value"]
                for h in (req.get("headers") or [])
                if h.get("name", "").lower() in {"referer", "cookie", "user-agent"}
            }
            candidates.append((url, size, headers))

        candidates.sort(key=lambda item: _natural_page_key(item[0]))
        pages = [
            PageAsset(index=idx, url=url, headers=headers)
            for idx, (url, _size, headers) in enumerate(candidates, start=1)
        ]
        if not pages:
            raise ValueError(f"No page images (>15 KB) found in HAR file: {har_path}")

        return SourceSpec(adapter_name=self.name, title=har_path.stem, pages=pages)
