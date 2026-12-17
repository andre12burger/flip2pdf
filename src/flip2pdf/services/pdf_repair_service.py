"""Surgical page-by-page PDF repair service unifying lossless OCR and repair."""

from __future__ import annotations

import asyncio
import hashlib
import io
import re
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pikepdf
import pymupdf
import structlog
from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from flip2pdf.config.settings import Flip2PdfSettings
from flip2pdf.domain.ir import (
    BBox,
    DocumentIR,
    PageClass,
    PageDocument,
    StripMode,
    TextProvenance,
    WordNode,
    save_document_ir,
)
from flip2pdf.repositories.interfaces import TextDetector
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions, OptimizeReport, PdfOptimizer
from flip2pdf.repositories.pdf.surgical_emitter import SurgicalPdfEmitter
from flip2pdf.repositories.pdf.text_stripper import collect_image_hashes, inspect_page_tr_modes
from flip2pdf.services.cascade_ocr import CascadeOcrService
from flip2pdf.services.page_classifier import PageTextSignals, classify_page
from flip2pdf.services.qa_inspector import compute_clean_word_ratio
from flip2pdf.services.spatial_merger import compute_dbnet_box_recall
from flip2pdf.services.text_postprocessor import postprocess_spelling

# Matches replacement chars, non-Latin CMap-leak scripts (e.g. Bengali/Gujarati), or control codes
_CORRUPT_CHAR_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\u0900-\u0dff]")
_PM: Any = pymupdf
logger = structlog.get_logger(__name__)


class PageRepairSummary(BaseModel):
    """Per-page repair classification and word delta."""

    model_config = ConfigDict(frozen=True)

    page_number: int = Field(..., ge=1)
    classification: PageClass
    strip_mode: StripMode
    words_before: int = Field(..., ge=0)
    words_after: int = Field(..., ge=0)
    rescue_words_added: int = Field(..., ge=0)


class RepairReport(BaseModel):
    """Full audit & execution summary returned by PdfRepairService."""

    model_config = ConfigDict(frozen=True)

    source_pdf: str
    output_pdf: str
    ir_path: str | None = None
    total_pages: int = Field(..., ge=0)
    class_counts: dict[str, int]
    pages_repaired: int = Field(..., ge=0)
    pages_passed_through: int = Field(..., ge=0)
    question_marks_after: int = Field(..., ge=0)
    images_lossless: bool
    optimize_report: OptimizeReport | None = None
    pages: tuple[PageRepairSummary, ...] = ()


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def estimate_corrupted_glyph_ratio(text: str) -> float:
    """Estimate % of glyphs indicating a broken PDF ToUnicode CMap or shifted encoding."""
    non_ws = re.sub(r"\s+", "", text)
    if not non_ws:
        return 0.0
    bad_hits = len(_CORRUPT_CHAR_RE.findall(non_ws))
    # Also detect shifted-ASCII prose soup like "9l )kl d]n]d$ qgmj [`YjY[l]j"
    bracket_soup = sum(1 for ch in non_ws if ch in "[]$`^\\|<>~")
    return round(((bad_hits + bracket_soup) / float(len(non_ws))) * 100.0, 2)


def _render_page_rgb(page: Any, dpi: int = 180) -> NDArray[np.uint8]:
    max_dim = max(1.0, float(page.rect.width), float(page.rect.height))
    zoom = min(float(dpi) / 72.0, 1800.0 / max_dim)
    pix = page.get_pixmap(matrix=_PM.Matrix(zoom, zoom), alpha=False)
    with Image.open(io.BytesIO(pix.tobytes("png"))) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


def _page_has_full_scan_image(page: Any, width_pt: float, height_pt: float) -> bool:
    """Return True when a real XObject raster image (xref > 0) covers >= 40% of the page."""
    page_area = max(1.0, width_pt * height_pt)
    for info in page.get_image_info(xrefs=True):
        if int(info.get("xref", 0) or 0) <= 0:
            continue
        bbox = info.get("bbox")
        if not bbox or len(bbox) < 4:
            continue
        iw = max(0.0, float(bbox[2]) - float(bbox[0]))
        ih = max(0.0, float(bbox[3]) - float(bbox[1]))
        if (iw * ih) / page_area >= 0.40:
            return True
    return False


def _extract_word_render_modes(
    page: Any,
    raw_words: Sequence[tuple[Any, ...]],
) -> list[int | None]:
    """Infer per-word PDF Tr render mode (0=visible, 3=invisible) via get_texttrace()."""
    if not raw_words:
        return []
    try:
        traces = page.get_texttrace()
    except Exception:
        return [None] * len(raw_words)

    inv_boxes: list[tuple[float, float, float, float]] = []
    vis_boxes: list[tuple[float, float, float, float]] = []
    for tr in traces:
        bb = tr.get("bbox")
        if not bb or len(bb) < 4:
            continue
        t_type = int(tr.get("type", 0))
        rect = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        if t_type == 3:
            inv_boxes.append(rect)
        else:
            vis_boxes.append(rect)

    if not inv_boxes and not vis_boxes:
        return [None] * len(raw_words)

    modes: list[int | None] = []
    for w in raw_words:
        wx0, wy0, wx1, wy1 = float(w[0]), float(w[1]), float(w[2]), float(w[3])
        cx = (wx0 + wx1) * 0.5
        cy = (wy0 + wy1) * 0.5
        if any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in inv_boxes):
            modes.append(3)
        elif any(bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in vis_boxes):
            modes.append(0)
        else:
            modes.append(None)
    return modes


def _raw_words_to_nodes(
    raw_words: Sequence[tuple[Any, ...]],
    provenance: TextProvenance,
    render_modes: Sequence[int | None] | None = None,
) -> tuple[WordNode, ...]:
    """Convert PyMuPDF word tuples (x0, y0, x1, y1, text, ...) into WordNodes."""
    nodes: list[WordNode] = []
    for idx, w in enumerate(raw_words):
        txt = str(w[4]).strip()
        if not txt:
            continue
        rm = render_modes[idx] if render_modes and idx < len(render_modes) else None
        nodes.append(
            WordNode(
                text=txt,
                bbox=BBox(
                    x0=float(w[0]),
                    y0=float(w[1]),
                    x1=float(w[2]),
                    y1=float(w[3]),
                ),
                provenance=provenance,
                render_mode=rm,
            )
        )
    return tuple(nodes)


class PdfRepairService:
    """Classifies each PDF page and repairs only what is broken or uncovered, losslessly."""

    def __init__(
        self,
        cascade_ocr: CascadeOcrService,
        detector: TextDetector,
        emitter: SurgicalPdfEmitter,
        optimizer: PdfOptimizer | None = None,
        settings: Flip2PdfSettings | None = None,
    ) -> None:
        self._cascade_ocr = cascade_ocr
        self._detector = detector
        self._emitter = emitter
        self._optimizer = optimizer or PdfOptimizer()
        self._settings = settings or Flip2PdfSettings()

    async def repair_pdf(
        self,
        src_pdf: Path,
        dst_pdf: Path,
        language: str = "en",
        page_indices: Sequence[int] | None = None,
        deep_check: bool = True,
        optimize: bool = False,
        optimize_options: OptimizeOptions | None = None,
        save_ir_path: Path | None = None,
        glossary: frozenset[str] = frozenset(),
    ) -> RepairReport:
        """Analyze, classify, surgically repair, optionally optimize, and post-verify src_pdf."""
        src_resolved = src_pdf.resolve()
        dst_pdf.parent.mkdir(parents=True, exist_ok=True)
        source_sha256 = await asyncio.to_thread(_sha256_file, src_resolved)

        doc = _PM.open(src_resolved)
        pk_src = pikepdf.open(src_resolved)
        try:
            total_pages = doc.page_count
            selected = (
                list(range(total_pages))
                if page_indices is None
                else [i for i in page_indices if 0 <= i < total_pages]
            )

            before_img_hashes = {
                idx: collect_image_hashes(pk_src.pages[idx].get("/Resources", None))
                for idx in range(total_pages)
            }

            page_docs: list[PageDocument] = []
            words_before_map: dict[int, int] = {}

            for idx in selected:
                page_t0 = time.perf_counter()
                page = doc[idx]
                pk_page = pk_src.pages[idx]
                page_num = idx + 1
                width_pt = max(1.0, float(page.rect.width))
                height_pt = max(1.0, float(page.rect.height))
                rot = int(page.rotation) % 360

                raw_text = page.get_text("text")
                raw_words = page.get_text("words")
                words_before_map[page_num] = len(raw_words)

                clean_pct = compute_clean_word_ratio([str(w[4]) for w in raw_words])
                corrupt_pct = estimate_corrupted_glyph_ratio(raw_text)
                tr_counts = await asyncio.to_thread(inspect_page_tr_modes, pk_page)
                invisible_ops = tr_counts.get(3, 0)
                visible_ops = sum(cnt for tr, cnt in tr_counts.items() if tr != 3)
                has_full_scan = _page_has_full_scan_image(page, width_pt, height_pt)

                img_rgb: NDArray[np.uint8] | None = None
                dbnet_pt: tuple[BBox, ...] = ()
                dbnet_count = 0
                dbnet_recall = 100.0

                needs_dbnet = (
                    deep_check
                    and len(raw_words) > 0
                    and corrupt_pct < 5.0
                    and clean_pct >= self._settings.clean_word_ratio_threshold
                )
                if needs_dbnet:
                    img_rgb = await asyncio.to_thread(_render_page_rgb, page, 180)
                    h_px, w_px = img_rgb.shape[:2]
                    dbnet_px = await self._detector.detect(img_rgb)
                    dbnet_count = len(dbnet_px)
                    if dbnet_px:
                        sx = width_pt / float(max(1, w_px))
                        sy = height_pt / float(max(1, h_px))
                        dbnet_pt = tuple(
                            BBox(
                                x0=b.x0 * sx,
                                y0=b.y0 * sy,
                                x1=b.x1 * sx,
                                y1=b.y1 * sy,
                            )
                            for b in dbnet_px
                        )
                        native_pt_check = _raw_words_to_nodes(
                            raw_words, TextProvenance.NATIVE_VECTOR
                        )
                        dbnet_recall, _ = compute_dbnet_box_recall(
                            dbnet_pt,
                            native_pt_check,
                            coverage_threshold=self._settings.rescue_ios_threshold,
                        )

                signals = PageTextSignals(
                    total_words=len(raw_words),
                    clean_word_ratio_pct=clean_pct,
                    dbnet_box_count=dbnet_count,
                    dbnet_box_recall_pct=dbnet_recall,
                    invisible_text_ops=invisible_ops,
                    visible_text_ops=visible_ops,
                    has_full_page_scan=has_full_scan,
                    corrupted_glyph_ratio_pct=corrupt_pct,
                )
                page_class, strip_mode = classify_page(
                    signals,
                    clean_word_threshold=self._settings.clean_word_ratio_threshold,
                )

                rescue_words = 0
                if page_class in {PageClass.VECTOR_CLEAN, PageClass.OCR_HEALTHY}:
                    if save_ir_path is not None and raw_words:
                        if img_rgb is None:
                            img_rgb = await asyncio.to_thread(_render_page_rgb, page, 180)
                        vector_broken_cmap = (
                            page_class == PageClass.VECTOR_CLEAN and corrupt_pct >= 5.0
                        )
                        if vector_broken_cmap:
                            cascade_res = await self._cascade_ocr.process_page(
                                image_rgb=img_rgb,
                                page_number=page_num,
                                width_pt=width_pt,
                                height_pt=height_pt,
                                language=language,
                                rotation_deg=rot,
                                native_words=(),
                                page_class=PageClass.VECTOR_CLEAN,
                                strip_mode=StripMode.NONE,
                            )
                            rescue_words = cascade_res.page.metrics.rescue_words_added
                            clean_ir_page, _ = postprocess_spelling(
                                cascade_res.page,
                                language=language,
                                glossary=glossary,
                            )
                            page_docs.append(clean_ir_page)
                        else:
                            prov = (
                                TextProvenance.NATIVE_VECTOR
                                if page_class == PageClass.VECTOR_CLEAN
                                else TextProvenance.OCR_PASS1
                            )
                            render_modes = _extract_word_render_modes(page, raw_words)
                            existing_nodes = _raw_words_to_nodes(
                                raw_words, prov, render_modes=render_modes
                            )
                            passthrough_doc = (
                                await self._cascade_ocr.build_passthrough_page_document(
                                    image_rgb=img_rgb,
                                    page_number=page_num,
                                    width_pt=width_pt,
                                    height_pt=height_pt,
                                    rotation_deg=rot,
                                    native_words_pt=existing_nodes,
                                    page_class=page_class,
                                    dbnet_boxes_pt=dbnet_pt,
                                )
                            )
                            page_docs.append(passthrough_doc)
                    else:
                        page_docs.append(
                            PageDocument(
                                page_number=page_num,
                                width_pt=width_pt,
                                height_pt=height_pt,
                                rotation_deg=rot,
                                classification=page_class,
                                strip_mode=StripMode.NONE,
                                dbnet_boxes_pt=dbnet_pt,
                            )
                        )
                else:
                    if img_rgb is None:
                        img_rgb = await asyncio.to_thread(_render_page_rgb, page, 180)

                    native_nodes: tuple[WordNode, ...] = ()
                    if page_class == PageClass.HYBRID_GAPS:
                        render_modes = _extract_word_render_modes(page, raw_words)
                        native_nodes = _raw_words_to_nodes(
                            raw_words,
                            TextProvenance.NATIVE_VECTOR,
                            render_modes=render_modes,
                        )

                    cascade_res = await self._cascade_ocr.process_page(
                        image_rgb=img_rgb,
                        page_number=page_num,
                        width_pt=width_pt,
                        height_pt=height_pt,
                        language=language,
                        rotation_deg=rot,
                        native_words=native_nodes,
                        page_class=page_class,
                        strip_mode=strip_mode,
                    )
                    rescue_words = cascade_res.page.metrics.rescue_words_added
                    final_page, _ = postprocess_spelling(
                        cascade_res.page,
                        language=language,
                        glossary=glossary,
                    )
                    page_docs.append(final_page)

                logger.info(
                    "page_processed",
                    page_number=page_num,
                    classification=page_class.value,
                    strip_mode=strip_mode.value,
                    elapsed_s=round(time.perf_counter() - page_t0, 3),
                    words_before=len(raw_words),
                    rescue_words=rescue_words,
                )
        finally:
            doc.close()
            pk_src.close()

        doc_ir = DocumentIR(
            source_id=src_resolved.stem,
            source_sha256=source_sha256,
            title=src_resolved.stem,
            language=language,
            pages=tuple(page_docs),
        )

        opt_report: OptimizeReport | None = None
        if optimize:
            with tempfile.TemporaryDirectory(prefix="flip2pdf_repair_") as td:
                stage_pdf = Path(td) / "repaired_stage.pdf"
                await self._emitter.emit(src_resolved, stage_pdf, doc_ir)
                opt_report = await self._optimizer.optimize(
                    stage_pdf,
                    dst_pdf,
                    options=optimize_options,
                    document_ir=doc_ir,
                )
        else:
            await self._emitter.emit(src_resolved, dst_pdf, doc_ir)

        ir_saved: str | None = None
        if save_ir_path is not None:
            await asyncio.to_thread(save_document_ir, doc_ir, save_ir_path)
            ir_saved = str(save_ir_path.resolve())

        # Post-verify destination PDF
        compress_used = bool(optimize and optimize_options and optimize_options.compress_images)
        images_lossless = True
        question_marks_after = 0
        summaries: list[PageRepairSummary] = []

        chk_doc = _PM.open(dst_pdf)
        try:
            for pg_doc in page_docs:
                idx = pg_doc.page_number - 1
                chk_pg = chk_doc[idx]
                question_marks_after += chk_pg.get_text("text").count("?")
                words_after = len(chk_pg.get_text("words"))
                summaries.append(
                    PageRepairSummary(
                        page_number=pg_doc.page_number,
                        classification=pg_doc.classification,
                        strip_mode=pg_doc.strip_mode,
                        words_before=words_before_map.get(pg_doc.page_number, 0),
                        words_after=words_after,
                        rescue_words_added=pg_doc.metrics.rescue_words_added,
                    )
                )
        finally:
            chk_doc.close()

        if not compress_used:
            with pikepdf.open(dst_pdf) as pk_dst:
                allow_dedup = bool(
                    optimize and (optimize_options is None or optimize_options.deduplicate_images)
                )
                for idx, expected in before_img_hashes.items():
                    if (
                        expected
                        and not allow_dedup
                        and collect_image_hashes(pk_dst.pages[idx].get("/Resources", None))
                        != expected
                    ):
                        images_lossless = False
                        break

        class_counts: dict[str, int] = {}
        repaired_cnt = 0
        pass_cnt = 0
        for s in summaries:
            key = s.classification.value
            class_counts[key] = class_counts.get(key, 0) + 1
            if s.classification in {PageClass.VECTOR_CLEAN, PageClass.OCR_HEALTHY}:
                pass_cnt += 1
            else:
                repaired_cnt += 1

        return RepairReport(
            source_pdf=str(src_resolved),
            output_pdf=str(dst_pdf.resolve()),
            ir_path=ir_saved,
            total_pages=len(summaries),
            class_counts=class_counts,
            pages_repaired=repaired_cnt,
            pages_passed_through=pass_cnt,
            question_marks_after=question_marks_after,
            images_lossless=images_lossless,
            optimize_report=opt_report,
            pages=tuple(summaries),
        )
