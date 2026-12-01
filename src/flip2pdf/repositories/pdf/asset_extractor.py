"""Safe visual asset extractor cropping FIGURE regions from PDFs into PNGs."""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import pymupdf

from flip2pdf.domain.exceptions import ExportError
from flip2pdf.domain.ir import DocumentIR, LayoutRegion, RegionKind

_SAFE_SEG_RE = re.compile(r"[^A-Za-z0-9._-]")
_PM: Any = pymupdf


def sanitize_filename_segment(value: str) -> str:
    """Sanitize a filename segment removing path separators and unsafe characters."""
    cleaned = _SAFE_SEG_RE.sub("_", value.strip())
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.strip("._-")
    return cleaned or "document"


def validate_safe_output_path(base_dir: Path, target_path: Path) -> Path:
    """Validate target_path stays strictly inside base_dir to prevent path traversal."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise ExportError(
            f"Unsafe output path '{target_path}' escapes base directory '{base_dir}'."
        )
    return resolved_target


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".asset_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class AssetExtractor:
    """Extracts RegionKind.FIGURE crops from a source PDF into <output_dir>/assets/."""

    def extract_sync(
        self,
        src_pdf: Path,
        document: DocumentIR,
        output_dir: Path,
        dpi: int = 180,
    ) -> DocumentIR:
        """Synchronously crop all FIGURE regions into sanitized PNG files."""
        assets_dir = validate_safe_output_path(output_dir, output_dir / "assets")
        doc = _PM.open(src_pdf)
        try:
            new_pages = []
            for pg_doc in document.pages:
                idx = pg_doc.page_number - 1
                if idx < 0 or idx >= int(doc.page_count):
                    new_pages.append(pg_doc)
                    continue

                page = doc[idx]
                sx = float(page.rect.width) / pg_doc.width_pt
                sy = float(page.rect.height) / pg_doc.height_pt
                max_dim = max(1.0, float(page.rect.width), float(page.rect.height))
                zoom = min(float(dpi) / 72.0, 2200.0 / max_dim)
                mat = _PM.Matrix(zoom, zoom)

                fig_counter = 0
                new_regions: list[LayoutRegion] = []
                for reg in pg_doc.regions:
                    if reg.kind != RegionKind.FIGURE:
                        new_regions.append(reg)
                        continue
                    clip = _PM.Rect(
                        max(0.0, reg.bbox.x0 * sx),
                        max(0.0, reg.bbox.y0 * sy),
                        min(float(page.rect.width), reg.bbox.x1 * sx),
                        min(float(page.rect.height), reg.bbox.y1 * sy),
                    )
                    if clip.width < 4.0 or clip.height < 4.0:
                        new_regions.append(reg)
                        continue

                    fig_counter += 1
                    fname = f"page_{pg_doc.page_number:04d}_fig_{fig_counter:02d}.png"
                    target = validate_safe_output_path(assets_dir, assets_dir / fname)
                    pix = page.get_pixmap(matrix=mat, clip=clip, alpha=False)
                    _atomic_write_bytes(target, bytes(pix.tobytes("png")))
                    new_regions.append(reg.model_copy(update={"asset_path": f"assets/{fname}"}))

                new_pages.append(pg_doc.model_copy(update={"regions": tuple(new_regions)}))
        finally:
            doc.close()

        return document.model_copy(update={"pages": tuple(new_pages)})

    async def extract(
        self,
        src_pdf: Path,
        document: DocumentIR,
        output_dir: Path,
        dpi: int = 180,
    ) -> DocumentIR:
        """Asynchronously crop FIGURE assets without blocking the event loop."""
        return await asyncio.to_thread(self.extract_sync, src_pdf, document, output_dir, dpi)
