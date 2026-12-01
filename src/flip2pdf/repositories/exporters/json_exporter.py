"""Semantic UTF-8 JSON exporter over DocumentIR."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from flip2pdf.domain.ir import DocumentIR, RegionKind
from flip2pdf.services.table_reconstructor import reconstruct_table_cells
from flip2pdf.services.text_flow import reflow_region_paragraphs


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".exp_", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_semantic_json_payload(document: DocumentIR, reflow: bool = True) -> dict[str, Any]:
    """Convert DocumentIR into a clean semantic JSON structure with reflow & table grids."""
    toc: list[dict[str, Any]] = []
    pages_payload: list[dict[str, Any]] = []

    for pg in document.pages:
        blocks: list[dict[str, Any]] = []
        for reg in sorted(pg.regions, key=lambda r: r.reading_order):
            paragraphs = list(
                reflow_region_paragraphs(reg, language=document.language, enable_reflow=reflow)
            )
            table_cells = (
                [list(row) for row in reconstruct_table_cells(reg)]
                if reg.kind == RegionKind.TABLE
                else None
            )
            if reg.kind in {RegionKind.TITLE, RegionKind.SECTION_HEADING} and paragraphs:
                toc.append(
                    {
                        "page_number": pg.page_number,
                        "kind": reg.kind.value,
                        "text": " ".join(paragraphs),
                    }
                )
            blocks.append(
                {
                    "region_id": reg.region_id,
                    "kind": reg.kind.value,
                    "reading_order": reg.reading_order,
                    "paragraphs": paragraphs,
                    "table_cells": table_cells,
                    "asset_path": reg.asset_path,
                }
            )
        pages_payload.append(
            {
                "page_number": pg.page_number,
                "classification": pg.classification.value,
                "metrics": pg.metrics.model_dump(),
                "blocks": blocks,
            }
        )

    return {
        "schema_version": document.schema_version,
        "metadata": {
            "source_id": document.source_id,
            "title": document.title,
            "language": document.language,
            "page_count": len(document.pages),
        },
        "toc": toc,
        "pages": pages_payload,
    }


class JsonDocumentExporter:
    """Exports DocumentIR to clean semantic JSON with reflowed paragraphs and tables."""

    def __init__(self, reflow: bool = True) -> None:
        self._reflow = reflow

    def export_sync(self, document: DocumentIR, output_path: Path) -> Path:
        """Synchronously render and atomically write JSON output."""
        payload = build_semantic_json_payload(document, reflow=self._reflow)
        _atomic_write_text(output_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        return output_path

    async def export(self, document: DocumentIR, output_path: Path) -> Path:
        """Asynchronously export DocumentIR as semantic JSON."""
        return await asyncio.to_thread(self.export_sync, document, output_path)
