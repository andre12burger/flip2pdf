"""Pure domain services for page classification, IoS spatial merging, cascade OCR, and QA."""

from flip2pdf.services.batch_worker import (
    BatchOptions,
    BatchWorkerService,
    PdfRepairProtocol,
)
from flip2pdf.services.cascade_ocr import CascadeOcrResult, CascadeOcrService
from flip2pdf.services.export_service import ExportFormat, ExportReport, ExportService
from flip2pdf.services.layout_ordering import order_lines_xy_cut, order_regions_and_lines
from flip2pdf.services.page_classifier import PageTextSignals, classify_page
from flip2pdf.services.pdf_repair_service import (
    PageRepairSummary,
    PdfRepairService,
    RepairReport,
    estimate_corrupted_glyph_ratio,
)
from flip2pdf.services.pipeline_orchestrator import (
    PipelineResult,
    StreamingPipelineOrchestrator,
)
from flip2pdf.services.qa_inspector import (
    compute_clean_word_ratio,
    evaluate_page_metrics,
    generate_provenance_qa_overlay,
)
from flip2pdf.services.spatial_merger import (
    compute_dbnet_box_recall,
    compute_ios_matrix,
    merge_words_by_provenance,
)
from flip2pdf.services.table_reconstructor import enrich_document_tables, reconstruct_table_cells
from flip2pdf.services.text_flow import reflow_region_paragraphs
from flip2pdf.services.text_postprocessor import (
    align_region_with_reference,
    load_glossary,
    postprocess_spelling,
)

__all__ = [
    "BatchOptions",
    "BatchWorkerService",
    "CascadeOcrResult",
    "CascadeOcrService",
    "ExportFormat",
    "ExportReport",
    "ExportService",
    "PageRepairSummary",
    "PageTextSignals",
    "PdfRepairProtocol",
    "PdfRepairService",
    "PipelineResult",
    "RepairReport",
    "StreamingPipelineOrchestrator",
    "align_region_with_reference",
    "classify_page",
    "compute_clean_word_ratio",
    "compute_dbnet_box_recall",
    "compute_ios_matrix",
    "enrich_document_tables",
    "estimate_corrupted_glyph_ratio",
    "evaluate_page_metrics",
    "generate_provenance_qa_overlay",
    "load_glossary",
    "merge_words_by_provenance",
    "order_lines_xy_cut",
    "order_regions_and_lines",
    "postprocess_spelling",
    "reconstruct_table_cells",
    "reflow_region_paragraphs",
]
