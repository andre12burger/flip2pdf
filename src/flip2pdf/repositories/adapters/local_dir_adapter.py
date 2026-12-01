"""Lazy local image folder streaming adapter with natural page ordering."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from pathlib import Path

from flip2pdf.domain.exceptions import SourceAdapterError
from flip2pdf.repositories.interfaces import StreamPageAsset

_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


def _natural_key(path: Path) -> list[int | str]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


class LocalDirStreamAdapter:
    """Streams image paths from a local directory in natural numeric order."""

    async def stream_pages(self, source: str) -> AsyncIterator[StreamPageAsset]:
        """Yield one StreamPageAsset per image file in source directory."""
        folder = Path(source)
        if not folder.is_dir():
            raise SourceAdapterError(f"Image directory not found: {source}")

        files = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS),
            key=_natural_key,
        )
        if not files:
            raise SourceAdapterError(f"No image files found in directory: {source}")

        for idx, img_path in enumerate(files, start=1):
            yield StreamPageAsset(page_number=idx, local_path=img_path)
