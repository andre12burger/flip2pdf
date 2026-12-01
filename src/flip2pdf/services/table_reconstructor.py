"""Deterministic geometric table reconstruction from spatial WordNode coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from flip2pdf.domain.ir import DocumentIR, LayoutRegion, RegionKind, WordNode


@dataclass(slots=True)
class _CellSpan:
    x0: float
    x1: float
    text: str


@dataclass(slots=True)
class _ColumnInterval:
    x0: float
    x1: float

    @property
    def center(self) -> float:
        return (self.x0 + self.x1) * 0.5


def _cluster_words_into_rows(words: list[WordNode], med_h: float) -> list[list[WordNode]]:
    sorted_words = sorted(words, key=lambda w: ((w.bbox.y0 + w.bbox.y1) * 0.5, w.bbox.x0))
    rows: list[list[WordNode]] = []
    row_centers: list[float] = []
    y_tol = max(3.5, med_h * 0.55)

    for wd in sorted_words:
        cy = (wd.bbox.y0 + wd.bbox.y1) * 0.5
        best_idx = -1
        best_dist = y_tol + 1.0
        for idx, rc in enumerate(row_centers):
            dist = abs(cy - rc)
            if dist <= y_tol and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= 0:
            rows[best_idx].append(wd)
            row_centers[best_idx] = median((w.bbox.y0 + w.bbox.y1) * 0.5 for w in rows[best_idx])
        else:
            rows.append([wd])
            row_centers.append(cy)

    # Sort rows top-to-bottom cleanly
    paired = sorted(zip(row_centers, rows, strict=True), key=lambda pair: pair[0])
    return [sorted(r, key=lambda w: w.bbox.x0) for _cy, r in paired]


def _merge_row_cell_spans(row_words: list[WordNode], med_h: float) -> list[_CellSpan]:
    gap_thresh = max(5.0, med_h * 0.85)
    spans: list[_CellSpan] = []
    for wd in row_words:
        txt = wd.text.strip()
        if not txt:
            continue
        if not spans:
            spans.append(_CellSpan(wd.bbox.x0, wd.bbox.x1, txt))
            continue
        prev = spans[-1]
        if (wd.bbox.x0 - prev.x1) <= gap_thresh:
            prev.x1 = max(prev.x1, wd.bbox.x1)
            prev.text = f"{prev.text} {txt}"
        else:
            spans.append(_CellSpan(wd.bbox.x0, wd.bbox.x1, txt))
    return spans


def reconstruct_table_cells(region: LayoutRegion) -> tuple[tuple[str, ...], ...]:
    """Reconstruct a 2D table grid from WordNodes inside a TABLE LayoutRegion."""
    if region.table_cells is not None:
        return region.table_cells

    words = [wd for ln in region.lines for wd in ln.words if wd.text.strip()]
    if not words:
        return ()

    med_h = float(median(max(2.0, w.bbox.height) for w in words))
    rows = _cluster_words_into_rows(words, med_h)
    row_spans = [_merge_row_cell_spans(r, med_h) for r in rows]

    all_spans = sorted((sp for r in row_spans for sp in r), key=lambda sp: sp.x0)
    if not all_spans:
        return ()

    pad = max(3.0, med_h * 0.30)
    columns: list[_ColumnInterval] = []
    for sp in all_spans:
        sp_center = (sp.x0 + sp.x1) * 0.5
        best_col: _ColumnInterval | None = None
        best_dist = float("inf")
        for col in columns:
            overlaps = min(sp.x1, col.x1) - max(sp.x0, col.x0) > 0.0
            center_inside = (col.x0 - pad) <= sp_center <= (col.x1 + pad)
            if overlaps or center_inside:
                dist = abs(sp_center - col.center)
                if dist < best_dist:
                    best_dist = dist
                    best_col = col
        if best_col is not None:
            best_col.x0 = min(best_col.x0, sp.x0)
            best_col.x1 = max(best_col.x1, sp.x1)
        else:
            columns.append(_ColumnInterval(sp.x0, sp.x1))

    columns.sort(key=lambda col: col.x0)
    num_cols = len(columns)

    grid: list[tuple[str, ...]] = []
    for spans in row_spans:
        cells = [""] * num_cols
        for sp in spans:
            sp_center = (sp.x0 + sp.x1) * 0.5
            col_idx = min(range(num_cols), key=lambda idx: abs(sp_center - columns[idx].center))
            cells[col_idx] = f"{cells[col_idx]} {sp.text}".strip() if cells[col_idx] else sp.text
        if any(cells):
            grid.append(tuple(cells))

    return tuple(grid)


def enrich_document_tables(document: DocumentIR) -> DocumentIR:
    """Populate reconstructed table_cells on all RegionKind.TABLE regions."""
    new_pages = []
    for page in document.pages:
        new_regions = []
        for reg in page.regions:
            if reg.kind == RegionKind.TABLE and reg.table_cells is None:
                new_regions.append(
                    reg.model_copy(update={"table_cells": reconstruct_table_cells(reg)})
                )
            else:
                new_regions.append(reg)
        new_pages.append(page.model_copy(update={"regions": tuple(new_regions)}))
    return document.model_copy(update={"pages": tuple(new_pages)})
