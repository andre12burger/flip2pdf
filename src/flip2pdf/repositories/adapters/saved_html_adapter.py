"""Dynamic Saved HTML streaming adapter with zero hardcoded CDN host."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from pathlib import Path

from flip2pdf.domain.exceptions import SourceAdapterError
from flip2pdf.repositories.adapters.anyflip_adapter import (
    FlipbookMetadata,
    parse_book_text_xml,
    parse_flipbook_config,
)
from flip2pdf.repositories.adapters.http_fetcher import ResilientHttpFetcher
from flip2pdf.repositories.interfaces import StreamPageAsset

# Matches arbitrary flipbook CDN origins in saved HTML or config.js (never hardcoded to one host)
_DYNAMIC_CDN_RE = re.compile(
    r"(https?://[^\"'\s<>]+?)(?=/(?:mobile/javascript/config\.js|files/(?:large|mobile|page)/))"
)
_GENERIC_ORIGIN_RE = re.compile(
    r"https?://(?:online\.)?(?:anyflip|fliphtml5|pubhtml5|heyzine)\.[a-z.]+/[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+"
)


class SavedHtmlStreamAdapter:
    """Resolves a saved flipbook HTML page + sibling _files folder dynamically."""

    def __init__(self, fetcher: ResilientHttpFetcher | None = None) -> None:
        self._fetcher = fetcher or ResilientHttpFetcher()
        self.last_metadata: FlipbookMetadata | None = None

    @staticmethod
    def _discover_base_cdn(html_text: str, js_text: str) -> str | None:
        combined = html_text + "\n" + js_text.replace("\\/", "/")
        m_dyn = _DYNAMIC_CDN_RE.search(combined)
        if m_dyn:
            return m_dyn.group(1).rstrip("/")
        m_gen = _GENERIC_ORIGIN_RE.search(combined)
        if m_gen:
            return m_gen.group(0).rstrip("/")
        return None

    async def stream_pages(self, source: str) -> AsyncIterator[StreamPageAsset]:
        """Discover CDN origin dynamically from saved HTML/config.js and stream pages."""
        html_path = Path(source)
        if not html_path.is_file():
            raise SourceAdapterError(f"Saved HTML file not found: {source}")

        html_text = html_path.read_text(encoding="utf-8", errors="ignore")
        files_dir = html_path.parent / f"{html_path.stem}_files"
        config_candidates = [
            files_dir / "config.js.download",
            files_dir / "config.js",
            html_path.parent / "config.js",
        ]
        config_path = next((c for c in config_candidates if c.is_file()), None)
        if config_path is None:
            raise SourceAdapterError(f"Could not find flipbook config.js for saved HTML: {source}")

        js_text = config_path.read_text(encoding="utf-8", errors="ignore")
        base_cdn = self._discover_base_cdn(html_text, js_text)
        if not base_cdn:
            raise SourceAdapterError(
                f"Could not dynamically discover flipbook CDN URL from saved HTML: {source}"
            )

        meta, page_urls = parse_flipbook_config(js_text, base_cdn)
        self.last_metadata = meta

        page_texts: dict[int, str] = {}
        try:
            xml_bytes = await self._fetcher.get_bytes(f"{base_cdn}/files/search/bookText.xml")
            page_texts = parse_book_text_xml(xml_bytes)
        except Exception:
            page_texts = {}

        for page_num, large_url, mobile_url in page_urls:
            # Prefer locally saved page files if sibling _files already contains them
            local_name = Path(large_url).name
            local_candidate = files_dir / local_name
            if local_candidate.is_file():
                raw = local_candidate.read_bytes()
            else:
                raw = await self._fetcher.fetch_with_fallback(large_url, fallback_url=mobile_url)
            yield StreamPageAsset(
                page_number=page_num,
                image_bytes=raw,
                source_url=large_url,
                reference_text=page_texts.get(page_num),
            )
