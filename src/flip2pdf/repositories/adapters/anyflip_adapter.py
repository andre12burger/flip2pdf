"""Streaming AnyFlip CDN adapter extracting metadata, TOC, and per-page fallbacks."""

from __future__ import annotations

import contextlib
import gzip
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import AsyncIterator
from typing import Any

from pydantic import BaseModel, ConfigDict

from flip2pdf.domain.exceptions import SourceAdapterError
from flip2pdf.repositories.adapters.http_fetcher import ResilientHttpFetcher
from flip2pdf.repositories.interfaces import StreamPageAsset

_ANYFLIP_RE = re.compile(r"https?://(?:online\.)?anyflip\.com/([a-zA-Z0-9_-]+)/([a-zA-Z0-9_-]+)")


class FlipbookMetadata(BaseModel):
    """Structured metadata and table-of-contents parsed from flipbook config.js."""

    model_config = ConfigDict(frozen=True)

    title: str = "Untitled Flipbook"
    author: str = ""
    page_count: int = 0
    toc: tuple[tuple[int, str, int], ...] = ()
    page_width: float | None = None
    page_height: float | None = None


def _extract_toc_entries(raw_toc: Any, level: int = 1) -> list[tuple[int, str, int]]:
    entries: list[tuple[int, str, int]] = []
    if not isinstance(raw_toc, list):
        return entries
    for item in raw_toc:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or item.get("text") or "").strip()
        page_raw = item.get("page") or item.get("pageNum") or item.get("index") or 1
        try:
            page_num = max(1, int(page_raw))
        except (TypeError, ValueError):
            page_num = 1
        if title:
            entries.append((level, title, page_num))
        children = item.get("children") or item.get("items") or []
        if children:
            entries.extend(_extract_toc_entries(children, level=level + 1))
    return entries


def parse_flipbook_config(
    js_text: str,
    base_cdn_url: str,
) -> tuple[FlipbookMetadata, list[tuple[int, str, str | None]]]:
    """Parse htmlConfig JS payload into FlipbookMetadata and (page_num, large_url, mobile_url)."""
    match = re.search(r"var\s+htmlConfig\s*=\s*(\{.*\})\s*;?\s*$", js_text, re.DOTALL)
    if not match:
        raise SourceAdapterError("Could not locate htmlConfig JSON in config.js")

    cfg = json.loads(match.group(1))
    meta = cfg.get("meta") or {}
    title = str(meta.get("title") or "Untitled Flipbook")
    author = str(meta.get("author") or "")
    pages_raw = cfg.get("fliphtml5_pages") or []
    page_count = int(meta.get("pageCount") or len(pages_raw) or 0)
    toc = tuple(_extract_toc_entries(cfg.get("tableOfContents") or meta.get("toc") or []))

    w_raw = meta.get("pageWidth") or cfg.get("pageWidth")
    h_raw = meta.get("pageHeight") or cfg.get("pageHeight")
    page_w = float(w_raw) if w_raw else None
    page_h = float(h_raw) if h_raw else None

    base = base_cdn_url.rstrip("/")
    page_urls: list[tuple[int, str, str | None]] = []
    if pages_raw:
        for idx, entry in enumerate(pages_raw, start=1):
            rel = str((entry.get("n") or [""])[0]).replace("\\/", "/").lstrip("./")
            if not rel.startswith("files/"):
                rel = f"files/large/{idx}.webp"
            large_rel = rel.replace("files/mobile/", "files/large/")
            mobile_rel = rel.replace("files/large/", "files/mobile/")
            large_url = f"{base}/{large_rel}"
            mobile_url = f"{base}/{mobile_rel}" if mobile_rel != large_rel else None
            page_urls.append((idx, large_url, mobile_url))
    elif page_count > 0:
        for idx in range(1, page_count + 1):
            page_urls.append(
                (idx, f"{base}/files/large/{idx}.webp", f"{base}/files/mobile/{idx}.webp")
            )

    metadata = FlipbookMetadata(
        title=title,
        author=author,
        page_count=len(page_urls),
        toc=toc,
        page_width=page_w,
        page_height=page_h,
    )
    return metadata, page_urls


def parse_book_text_xml(raw_bytes: bytes) -> dict[int, str]:
    """Parse optional gzipped or plain XML bookText.xml into {page_num: text}."""
    try:
        with contextlib.suppress(OSError):
            raw_bytes = gzip.decompress(raw_bytes)
        root = ET.fromstring(raw_bytes.decode("utf-8", errors="replace"))
        pages_el = root.find("pages") if root.tag != "pages" else root
        if pages_el is None:
            return {}
        return {int(p.attrib["Index"]): (p.text or "") for p in pages_el if "Index" in p.attrib}
    except (ET.ParseError, ValueError):
        return {}


class AnyFlipStreamAdapter:
    """Async streaming AnyFlip adapter with per-page large->mobile fallback."""

    def __init__(self, fetcher: ResilientHttpFetcher | None = None) -> None:
        self._fetcher = fetcher or ResilientHttpFetcher()
        self.last_metadata: FlipbookMetadata | None = None

    @staticmethod
    def resolve_base_cdn(source: str) -> str:
        """Resolve canonical AnyFlip CDN base URL from a public URL."""
        m = _ANYFLIP_RE.match(source.strip())
        if not m:
            raise SourceAdapterError(f"Invalid AnyFlip URL: {source}")
        return f"https://online.anyflip.com/{m.group(1)}/{m.group(2)}"

    async def stream_from_base_cdn(self, base_cdn: str) -> AsyncIterator[StreamPageAsset]:
        """Fetch config.js + optional bookText.xml and yield per-page StreamPageAssets."""
        js_bytes = await self._fetcher.get_bytes(
            f"{base_cdn.rstrip('/')}/mobile/javascript/config.js"
        )
        meta, page_urls = parse_flipbook_config(
            js_bytes.decode("utf-8", errors="replace"), base_cdn
        )
        self.last_metadata = meta

        page_texts: dict[int, str] = {}
        try:
            xml_bytes = await self._fetcher.get_bytes(
                f"{base_cdn.rstrip('/')}/files/search/bookText.xml"
            )
            page_texts = parse_book_text_xml(xml_bytes)
        except Exception:
            page_texts = {}

        for page_num, large_url, mobile_url in page_urls:
            img_bytes = await self._fetcher.fetch_with_fallback(large_url, fallback_url=mobile_url)
            yield StreamPageAsset(
                page_number=page_num,
                image_bytes=img_bytes,
                source_url=large_url,
                reference_text=page_texts.get(page_num),
            )

    async def stream_pages(self, source: str) -> AsyncIterator[StreamPageAsset]:
        """Yield StreamPageAsset items lazily from an AnyFlip flipbook URL."""
        base_cdn = self.resolve_base_cdn(source)
        async for asset in self.stream_from_base_cdn(base_cdn):
            yield asset
