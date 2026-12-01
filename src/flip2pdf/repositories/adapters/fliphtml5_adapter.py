"""Streaming FlipHTML5 CDN adapter sharing htmlConfig manifest & per-page fallback."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator

from flip2pdf.domain.exceptions import SourceAdapterError
from flip2pdf.repositories.adapters.anyflip_adapter import AnyFlipStreamAdapter, FlipbookMetadata
from flip2pdf.repositories.adapters.http_fetcher import ResilientHttpFetcher
from flip2pdf.repositories.interfaces import StreamPageAsset

_FLIPHTML5_RE = re.compile(
    r"https?://(?:online\.)?fliphtml5\.com/([a-zA-Z0-9_-]+)/([a-zA-Z0-9_-]+)"
)


class FlipHtml5StreamAdapter:
    """Async streaming FlipHTML5 adapter with TOC metadata & per-page fallback."""

    def __init__(self, fetcher: ResilientHttpFetcher | None = None) -> None:
        self._inner = AnyFlipStreamAdapter(fetcher=fetcher)

    @property
    def last_metadata(self) -> FlipbookMetadata | None:
        """Return metadata parsed during the latest resolve/stream run."""
        return self._inner.last_metadata

    @staticmethod
    def resolve_base_cdn(source: str) -> str:
        """Resolve canonical FlipHTML5 CDN base URL."""
        m = _FLIPHTML5_RE.match(source.strip())
        if not m:
            raise SourceAdapterError(f"Invalid FlipHTML5 URL: {source}")
        return f"https://online.fliphtml5.com/{m.group(1)}/{m.group(2)}"

    async def stream_pages(self, source: str) -> AsyncIterator[StreamPageAsset]:
        """Yield StreamPageAsset items lazily from a FlipHTML5 flipbook URL."""
        base_cdn = self.resolve_base_cdn(source)
        async for asset in self._inner.stream_from_base_cdn(base_cdn):
            yield asset
