"""Adapter for local image folders."""

import re
from pathlib import Path
from flip2pdf.adapters.base import SourceAdapter
from flip2pdf.models import PageAsset, SourceSpec

_IMAGE_EXTS = {".webp", ".jpg", ".jpeg", ".png"}


def _natural_sort_key(path: Path) -> list[object]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


class FolderAdapter(SourceAdapter):
    """Resolves a local folder of page images in natural filename order."""

    name = "folder"

    def can_handle(self, source: str) -> bool:
        return Path(source).is_dir()

    def resolve(self, source: str) -> SourceSpec:
        folder = Path(source)
        files = sorted(
            (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS),
            key=_natural_sort_key,
        )
        if not files:
            raise ValueError(f"No image files ({', '.join(sorted(_IMAGE_EXTS))}) found in {folder}")

        pages = [PageAsset(index=idx, local_path=p) for idx, p in enumerate(files, start=1)]
        return SourceSpec(adapter_name=self.name, title=folder.name, pages=pages)
