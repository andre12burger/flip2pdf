"""Export orchestrator producing JSON, Markdown, HTML5, and XML from DocumentIR."""

from __future__ import annotations

import asyncio
import tempfile
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from flip2pdf.domain.exceptions import ExportError
from flip2pdf.domain.ir import DocumentIR, RegionKind, load_document_ir
from flip2pdf.repositories.exporters import (
    HtmlDocumentExporter,
    JsonDocumentExporter,
    MarkdownDocumentExporter,
    XmlDocumentExporter,
)
from flip2pdf.repositories.interfaces import DocumentExporter
from flip2pdf.repositories.pdf.asset_extractor import (
    AssetExtractor,
    sanitize_filename_segment,
    validate_safe_output_path,
)
from flip2pdf.services.pdf_repair_service import PdfRepairService
from flip2pdf.services.table_reconstructor import enrich_document_tables


class ExportFormat(StrEnum):
    """Supported structured document export formats."""

    JSON = "json"
    MARKDOWN = "markdown"
    HTML = "html"
    XML = "xml"


_FORMAT_EXT: dict[ExportFormat, str] = {
    ExportFormat.JSON: ".json",
    ExportFormat.MARKDOWN: ".md",
    ExportFormat.HTML: ".html",
    ExportFormat.XML: ".xml",
}


class ExportReport(BaseModel):
    """Summary returned after exporting DocumentIR to one or more formats."""

    model_config = ConfigDict(frozen=True)

    source_id: str
    outputs: dict[str, str]
    assets_extracted: int = Field(..., ge=0)
    tables_reconstructed: int = Field(..., ge=0)


def normalize_formats(formats: Sequence[ExportFormat | str]) -> tuple[ExportFormat, ...]:
    """Normalize format names (supporting aliases like 'md') and deduplicate preserving order."""
    seen: list[ExportFormat] = []
    for raw in formats:
        val = str(raw).strip().lower()
        if val == "md":
            val = "markdown"
        try:
            fmt = ExportFormat(val)
        except ValueError as exc:
            raise ExportError(f"Unsupported export format: '{raw}'") from exc
        if fmt not in seen:
            seen.append(fmt)
    if not seen:
        raise ExportError("At least one export format must be specified.")
    return tuple(seen)


class ExportService:
    """Enriches DocumentIR with tables & figure PNGs and emits structured outputs."""

    def __init__(
        self,
        asset_extractor: AssetExtractor | None = None,
        repair_service: PdfRepairService | None = None,
    ) -> None:
        self._asset_extractor = asset_extractor or AssetExtractor()
        self._repair_service = repair_service

    @staticmethod
    def _build_exporter(fmt: ExportFormat, reflow: bool) -> DocumentExporter:
        if fmt == ExportFormat.JSON:
            return JsonDocumentExporter(reflow=reflow)
        if fmt == ExportFormat.MARKDOWN:
            return MarkdownDocumentExporter(reflow=reflow)
        if fmt == ExportFormat.HTML:
            return HtmlDocumentExporter(reflow=reflow)
        return XmlDocumentExporter(reflow=reflow)

    async def export_document(
        self,
        document: DocumentIR,
        output_dir: Path,
        formats: Sequence[ExportFormat | str] = (ExportFormat.JSON, ExportFormat.MARKDOWN),
        extract_assets: bool = False,
        pdf_source: Path | None = None,
        reflow: bool = True,
    ) -> ExportReport:
        """Enrich DocumentIR and write requested output formats atomically into output_dir."""
        norm_formats = normalize_formats(formats)
        output_dir.mkdir(parents=True, exist_ok=True)

        enriched = enrich_document_tables(document)
        tables_count = sum(
            1
            for pg in enriched.pages
            for reg in pg.regions
            if reg.kind == RegionKind.TABLE and reg.table_cells
        )

        if extract_assets and pdf_source is not None and pdf_source.is_file():
            enriched = await self._asset_extractor.extract(pdf_source, enriched, output_dir)

        assets_count = sum(
            1
            for pg in enriched.pages
            for reg in pg.regions
            if reg.kind == RegionKind.FIGURE and reg.asset_path is not None
        )

        safe_stem = sanitize_filename_segment(enriched.source_id or enriched.title)
        outputs: dict[str, str] = {}

        for fmt in norm_formats:
            target = validate_safe_output_path(
                output_dir,
                output_dir / f"{safe_stem}{_FORMAT_EXT[fmt]}",
            )
            exporter = self._build_exporter(fmt, reflow=reflow)
            written = await exporter.export(enriched, target)
            outputs[fmt.value] = str(written.resolve())

        return ExportReport(
            source_id=enriched.source_id,
            outputs=outputs,
            assets_extracted=assets_count,
            tables_reconstructed=tables_count,
        )

    async def export_from_path(
        self,
        input_path: Path,
        output_dir: Path,
        formats: Sequence[ExportFormat | str] = (ExportFormat.JSON, ExportFormat.MARKDOWN),
        extract_assets: bool = False,
        pdf_source: Path | None = None,
        reflow: bool = True,
        language: str = "en",
    ) -> ExportReport:
        """Export directly from a saved .ir.json file or a source PDF."""
        if not input_path.is_file():
            raise ExportError(f"Input file not found: {input_path}")

        suffix = input_path.suffix.lower()
        if suffix == ".json":
            doc_ir = await asyncio.to_thread(load_document_ir, input_path)
            resolved_pdf = pdf_source
        elif suffix == ".pdf":
            if self._repair_service is None:
                raise ExportError("PdfRepairService is required to export directly from a PDF.")
            with tempfile.TemporaryDirectory(prefix="flip2pdf_export_") as td:
                tmp_pdf = Path(td) / "analyzed.pdf"
                tmp_ir = Path(td) / "analyzed.ir.json"
                await self._repair_service.repair_pdf(
                    src_pdf=input_path,
                    dst_pdf=tmp_pdf,
                    language=language,
                    deep_check=True,
                    optimize=False,
                    save_ir_path=tmp_ir,
                )
                doc_ir = await asyncio.to_thread(load_document_ir, tmp_ir)
            resolved_pdf = pdf_source or input_path
        else:
            raise ExportError(
                f"Expected a .ir.json or .pdf file for export, got: {input_path.name}"
            )

        return await self.export_document(
            document=doc_ir,
            output_dir=output_dir,
            formats=formats,
            extract_assets=extract_assets,
            pdf_source=resolved_pdf,
            reflow=reflow,
        )
