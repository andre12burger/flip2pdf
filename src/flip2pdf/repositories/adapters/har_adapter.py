"""Streaming DevTools HAR adapter filtering by MIME + pixel dims (no byte-size cutoff)."""

from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

from PIL import Image

from flip2pdf.domain.exceptions import SourceAdapterError
from flip2pdf.repositories.adapters.http_fetcher import ResilientHttpFetcher
from flip2pdf.repositories.interfaces import StreamPageAsset

_IMAGE_EXTS = frozenset({".webp", ".jpg", ".jpeg", ".png"})
_DEFAULT_PAGE_NUM_RE = re.compile(r"(\d+)(?=\.[a-zA-Z0-9]+$)")


def _decode_har_response_body(content: dict[str, Any]) -> bytes | None:
    text = content.get("text")
    if not isinstance(text, str) or not text:
        return None
    if content.get("encoding") == "base64":
        return base64.b64decode(text)
    return text.encode("latin-1", errors="ignore")


def _extract_sort_key(
    url: str,
    har_order: int,
    sort_mode: Literal["auto", "chronological"],
    page_num_pattern: re.Pattern[str],
) -> tuple[int, int, str]:
    if sort_mode == "chronological":
        return (har_order, 0, url)

    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    for key in ("page", "p", "pg", "num"):
        if key in qs and qs[key]:
            m_q = re.search(r"\d+", qs[key][0])
            if m_q:
                return (int(m_q.group(0)), har_order, parsed.path)

    m_path = page_num_pattern.search(parsed.path)
    if m_path:
        return (int(m_path.group(1)), har_order, parsed.path)

    return (10**9 + har_order, har_order, parsed.path)


class HarStreamAdapter:
    """Extracts ordered page images from a browser .har capture without size-kb truncation."""

    def __init__(
        self,
        fetcher: ResilientHttpFetcher | None = None,
        min_width_px: int = 200,
        min_height_px: int = 200,
        sort_mode: Literal["auto", "chronological"] = "auto",
        page_num_pattern: str | None = None,
    ) -> None:
        self._fetcher = fetcher or ResilientHttpFetcher()
        self._min_width_px = min_width_px
        self._min_height_px = min_height_px
        self._sort_mode = sort_mode
        self._page_re = re.compile(page_num_pattern) if page_num_pattern else _DEFAULT_PAGE_NUM_RE

    async def stream_pages(self, source: str) -> AsyncIterator[StreamPageAsset]:
        """Parse HAR entries, filter by pixel dimensions & MIME, sort cleanly, and yield lazily."""
        har_path = Path(source)
        if not har_path.is_file():
            raise SourceAdapterError(f"HAR file not found: {source}")

        data = json.loads(har_path.read_text(encoding="utf-8"))
        entries = (data.get("log") or {}).get("entries") or []

        seen_urls: set[str] = set()
        candidates: list[tuple[tuple[int, int, str], str, dict[str, str], bytes | None]] = []

        for har_idx, entry in enumerate(entries):
            req = entry.get("request") or {}
            resp = entry.get("response") or {}
            url = str(req.get("url") or "")
            if not url or url in seen_urls:
                continue

            status = int(resp.get("status") or 0)
            if status and status >= 400:
                continue

            content = resp.get("content") or {}
            mime = str(content.get("mimeType") or "").lower()
            ext = Path(urlparse(url).path).suffix.lower()
            if not (mime.startswith("image/") or ext in _IMAGE_EXTS):
                continue

            inline_bytes = _decode_har_response_body(content)
            # Check pixel dimensions if explicitly annotated or available from inline body
            decl_w = content.get("width")
            decl_h = content.get("height")
            if (
                decl_w is not None
                and decl_h is not None
                and (int(decl_w) < self._min_width_px or int(decl_h) < self._min_height_px)
            ):
                continue

            if inline_bytes is not None:
                try:
                    with Image.open(io.BytesIO(inline_bytes)) as im:
                        w_px, h_px = im.size
                    if w_px < self._min_width_px or h_px < self._min_height_px:
                        continue
                except Exception:
                    continue

            seen_urls.add(url)
            headers = {
                str(h["name"]): str(h["value"])
                for h in (req.get("headers") or [])
                if str(h.get("name", "")).lower() in {"referer", "cookie", "user-agent"}
            }
            sort_key = _extract_sort_key(url, har_idx, self._sort_mode, self._page_re)
            candidates.append((sort_key, url, headers, inline_bytes))

        candidates.sort(key=lambda item: item[0])
        if not candidates:
            raise SourceAdapterError(f"No valid page images found in HAR file: {source}")

        page_num = 0
        for _key, url, headers, inline_bytes in candidates:
            raw = (
                inline_bytes
                if inline_bytes is not None
                else await self._fetcher.get_bytes(url, headers=headers)
            )
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    w_px, h_px = im.size
                if w_px < self._min_width_px or h_px < self._min_height_px:
                    continue
            except Exception:
                continue
            page_num += 1
            yield StreamPageAsset(page_number=page_num, image_bytes=raw, source_url=url)
