"""Unified QA metrics evaluation and provenance-colored Visual QA overlay PDF generator."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pymupdf

from flip2pdf.domain.ir import (
    BBox,
    DocumentIR,
    PageDocument,
    PageMetrics,
    TextProvenance,
    WordNode,
)
from flip2pdf.services.spatial_merger import compute_dbnet_box_recall

_CLEAN_WORD_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:['’\-/\.][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*$")
_EDGE_STRIP = ".,;:!?()[]{}\"'«»—–-"

_PROVENANCE_COLORS: dict[
    TextProvenance, tuple[tuple[float, float, float], tuple[float, float, float]]
] = {
    TextProvenance.NATIVE_VECTOR: ((0.08, 0.55, 0.22), (0.15, 0.85, 0.35)),
    TextProvenance.OCR_PASS1: ((0.06, 0.35, 0.82), (0.15, 0.55, 0.95)),
    TextProvenance.OCR_RESCUE: ((0.88, 0.42, 0.02), (1.00, 0.55, 0.08)),
    TextProvenance.REFERENCE_ALIGNED: ((0.04, 0.62, 0.72), (0.10, 0.82, 0.90)),
}


def compute_clean_word_ratio(words: Sequence[str]) -> float:
    """Compute percentage of tokens matching clean Latin/alphanumeric word morphology."""
    if not words:
        return 0.0
    clean = 0
    for word in words:
        stripped = word.strip(_EDGE_STRIP)
        if stripped and _CLEAN_WORD_RE.match(stripped):
            clean += 1
    return round((clean / float(max(1, len(words)))) * 100.0, 1)


def _iter_page_words(page: PageDocument) -> list[WordNode]:
    return [word for reg in page.regions for line in reg.lines for word in line.words]


def evaluate_page_metrics(
    page: PageDocument,
    dbnet_boxes: Sequence[BBox],
    ios_threshold: float = 0.35,
) -> PageMetrics:
    """Compute real DBNet recall, clean-word ratio, and rescue telemetry for a PageDocument."""
    words = _iter_page_words(page)
    word_texts = [w.text for w in words]
    clean_pct = compute_clean_word_ratio(word_texts) if words else 100.0
    recall_pct, uncovered = compute_dbnet_box_recall(
        dbnet_boxes,
        words,
        coverage_threshold=ios_threshold,
    )
    rescue_added = sum(1 for w in words if w.provenance == TextProvenance.OCR_RESCUE)

    return PageMetrics(
        dbnet_box_count=len(dbnet_boxes),
        dbnet_box_recall_pct=recall_pct,
        clean_word_ratio_pct=clean_pct,
        rescue_words_added=rescue_added,
        residual_uncovered_boxes=len(uncovered),
    )


def generate_provenance_qa_overlay(
    pdf_path: Path,
    document: DocumentIR,
    overlay_output: Path,
    uncovered_by_page: dict[int, tuple[BBox, ...]] | None = None,
) -> Path:
    """Generate a Visual QA overlay PDF color-coded by TextProvenance and LayoutRegion."""
    overlay_output.parent.mkdir(parents=True, exist_ok=True)
    pm: Any = pymupdf
    src_doc = pm.open(pdf_path)
    qa_doc = pm.open()
    pages_by_num = {p.page_number: p for p in document.pages}

    try:
        for idx in range(src_doc.page_count):
            page_num = idx + 1
            qa_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
            qa_page = qa_doc[-1]
            page_doc = pages_by_num.get(page_num)
            if page_doc is None:
                continue

            sx = float(qa_page.rect.width) / page_doc.width_pt
            sy = float(qa_page.rect.height) / page_doc.height_pt

            # 1. Word highlights grouped by provenance color
            by_prov: dict[TextProvenance, list[Any]] = {p: [] for p in TextProvenance}
            for word in _iter_page_words(page_doc):
                rect = pm.Rect(
                    word.bbox.x0 * sx,
                    word.bbox.y0 * sy,
                    word.bbox.x1 * sx,
                    word.bbox.y1 * sy,
                )
                by_prov[word.provenance].append(rect)

            for prov, rects in by_prov.items():
                if not rects:
                    continue
                stroke, fill = _PROVENANCE_COLORS[prov]
                shape = qa_page.new_shape()
                for r in rects:
                    shape.draw_rect(r)
                shape.finish(color=stroke, fill=fill, fill_opacity=0.24, width=0.45)
                shape.commit()

            # 2. Uncovered DBNet boxes in Red
            misses = (uncovered_by_page or {}).get(page_num, ())
            if misses:
                shape = qa_page.new_shape()
                for mb in misses:
                    shape.draw_rect(pm.Rect(mb.x0 * sx, mb.y0 * sy, mb.x1 * sx, mb.y1 * sy))
                shape.finish(
                    color=(0.88, 0.08, 0.08),
                    fill=(1.0, 0.12, 0.12),
                    fill_opacity=0.22,
                    width=1.2,
                )
                shape.commit()

            # 3. Purple LayoutRegion outlines & reading-order badges
            for reg in sorted(page_doc.regions, key=lambda r: r.reading_order):
                rbox = pm.Rect(
                    reg.bbox.x0 * sx,
                    reg.bbox.y0 * sy,
                    reg.bbox.x1 * sx,
                    reg.bbox.y1 * sy,
                )
                shape = qa_page.new_shape()
                shape.draw_rect(rbox)
                shape.finish(color=(0.55, 0.15, 0.80), width=0.8)
                badge = pm.Rect(
                    max(2.0, rbox.x0),
                    max(18.0, rbox.y0),
                    max(2.0, rbox.x0) + 26.0,
                    max(18.0, rbox.y0) + 11.0,
                )
                shape.draw_rect(badge)
                shape.finish(
                    color=(0.55, 0.15, 0.80),
                    fill=(0.55, 0.15, 0.80),
                    fill_opacity=0.85,
                    width=0.5,
                )
                shape.commit()
                qa_page.insert_text(
                    pm.Point(badge.x0 + 2.0, badge.y1 - 2.5),
                    f"#{reg.reading_order}",
                    fontsize=7.0,
                    fontname="helv",
                    color=(1.0, 1.0, 1.0),
                )

            # 4. Top telemetry banner
            m = page_doc.metrics
            banner = pm.Rect(0, 0, qa_page.rect.width, 16)
            shape = qa_page.new_shape()
            shape.draw_rect(banner)
            shape.finish(fill=(0.10, 0.16, 0.28), color=(0.10, 0.16, 0.28))
            shape.commit()
            banner_txt = (
                f"Page {page_num} | Class: {page_doc.classification.value} | "
                f"DBNet Recall: {m.dbnet_box_recall_pct:.1f}% | "
                f"Clean: {m.clean_word_ratio_pct:.1f}% | "
                f"Rescue (+): {m.rescue_words_added} | Missed (Red): {m.residual_uncovered_boxes}"
            )
            qa_page.insert_text(
                pm.Point(6.0, 11.5),
                banner_txt,
                fontsize=8.0,
                fontname="helv",
                color=(1.0, 1.0, 1.0),
            )

        qa_doc.save(str(overlay_output), deflate=True, garbage=3)
    finally:
        qa_doc.close()
        src_doc.close()

    return overlay_output
