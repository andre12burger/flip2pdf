"""Cascade OCR orchestrator: DBNet + Layout + Pass 1 + Rescue Crops + IoS Merger."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from flip2pdf.domain.ir import (
    BBox,
    LayoutRegion,
    LineNode,
    PageClass,
    PageDocument,
    RegionKind,
    StripMode,
    SuppressionReason,
    TextProvenance,
    WordNode,
)
from flip2pdf.domain.policies import (
    RescueReason,
    find_rescue_candidates,
    is_corrupted_native_token,
    is_suspicious_token,
)
from flip2pdf.repositories.interfaces import LayoutAnalyzer, TextDetector, TextRecognizer
from flip2pdf.repositories.ocr.crop_preprocessor import (
    PreprocessedCrop,
    compute_quad_angle_deg,
    order_quad_points,
    preprocess_rescue_crop,
    preprocess_rescue_quad,
)
from flip2pdf.services.layout_ordering import order_regions_and_lines
from flip2pdf.services.qa_inspector import evaluate_page_metrics
from flip2pdf.services.spatial_merger import (
    compute_dbnet_box_recall,
    compute_ios_matrix,
    merge_words_by_provenance,
)


class CascadeOcrResult(BaseModel):
    """Structured result emitted by CascadeOcrService for one processed page."""

    model_config = ConfigDict(frozen=True)

    page: PageDocument
    dbnet_boxes: tuple[BBox, ...]
    uncovered_boxes: tuple[BBox, ...]
    rescue_candidates_count: int


def _scale_bbox(bbox: BBox, sx: float, sy: float) -> BBox:
    return BBox(
        x0=bbox.x0 * sx,
        y0=bbox.y0 * sy,
        x1=bbox.x1 * sx,
        y1=bbox.y1 * sy,
    )


def _is_valid_ocr_word(word: WordNode) -> bool:
    """Reject low-confidence OCR hallucinations (e.g., stray letters on artwork)."""
    if word.provenance == TextProvenance.NATIVE_VECTOR:
        return True
    txt = word.text.strip()
    if not txt:
        return False
    conf = word.confidence
    if conf is None:
        return True
    if conf < 0.55:
        return False
    return not (len(txt) == 1 and not txt.isdigit() and conf < 0.78)


def _scale_word(word: WordNode, sx: float, sy: float) -> WordNode:
    scaled_quad = (
        tuple((px * sx, py * sy) for px, py in word.quad) if word.quad is not None else None
    )
    return word.model_copy(update={"bbox": _scale_bbox(word.bbox, sx, sy), "quad": scaled_quad})


def _group_words_into_lines(
    words: Sequence[WordNode],
    *,
    column_gap_multiplier: float = 2.8,
    min_column_gap_pt: float = 24.0,
) -> tuple[LineNode, ...]:
    """Cluster WordNodes by vertical baseline band and split across column gutters."""
    if not words:
        return ()

    sorted_y = sorted(words, key=lambda w: ((w.bbox.y0 + w.bbox.y1) * 0.5, w.bbox.x0))
    rows: list[list[WordNode]] = []
    for wd in sorted_y:
        cy = (wd.bbox.y0 + wd.bbox.y1) * 0.5
        wh = max(2.0, wd.bbox.height)
        placed = False
        for row in reversed(rows):
            ref = row[-1]
            ref_cy = (ref.bbox.y0 + ref.bbox.y1) * 0.5
            ref_h = max(2.0, ref.bbox.height)
            if abs(cy - ref_cy) <= 0.55 * min(wh, ref_h):
                row.append(wd)
                placed = True
                break
        if not placed:
            rows.append([wd])

    lines: list[LineNode] = []
    for row in rows:
        ordered = sorted(row, key=lambda w: w.bbox.x0)
        heights = sorted(max(2.0, w.bbox.height) for w in ordered)
        median_h = heights[len(heights) // 2]
        gap_threshold = max(min_column_gap_pt, column_gap_multiplier * median_h)

        # Split row into independent column segments on large horizontal gutters
        segments: list[list[WordNode]] = [[ordered[0]]]
        for wd in ordered[1:]:
            prev = segments[-1][-1]
            if (wd.bbox.x0 - prev.bbox.x1) > gap_threshold:
                segments.append([wd])
            else:
                segments[-1].append(wd)

        for seg in segments:
            seg_tuple = tuple(seg)
            lines.append(
                LineNode(
                    words=seg_tuple,
                    bbox=BBox(
                        x0=min(w.bbox.x0 for w in seg_tuple),
                        y0=min(w.bbox.y0 for w in seg_tuple),
                        x1=max(w.bbox.x1 for w in seg_tuple),
                        y1=max(w.bbox.y1 for w in seg_tuple),
                    ),
                    angle_deg=seg_tuple[0].angle_deg,
                )
            )
    return tuple(lines)


def _extract_table_cells(lines: Sequence[LineNode]) -> tuple[tuple[str, ...], ...] | None:
    """Cluster words inside a TABLE region into structured (row, col) text cells."""
    all_words = [w for ln in lines for w in ln.words]
    if not all_words:
        return None

    heights = sorted(max(2.0, w.bbox.height) for w in all_words)
    median_h = heights[len(heights) // 2]
    cell_gap = max(10.0, 1.5 * median_h)

    sorted_y = sorted(all_words, key=lambda w: ((w.bbox.y0 + w.bbox.y1) * 0.5, w.bbox.x0))
    row_bands: list[list[WordNode]] = []
    for wd in sorted_y:
        cy = (wd.bbox.y0 + wd.bbox.y1) * 0.5
        if row_bands:
            ref = row_bands[-1][0]
            ref_cy = (ref.bbox.y0 + ref.bbox.y1) * 0.5
            if abs(cy - ref_cy) <= 0.65 * median_h:
                row_bands[-1].append(wd)
                continue
        row_bands.append([wd])

    table_rows: list[tuple[str, ...]] = []
    for band in row_bands:
        ordered = sorted(band, key=lambda w: w.bbox.x0)
        cells: list[list[str]] = [[ordered[0].text]]
        prev_x1 = ordered[0].bbox.x1
        for wd in ordered[1:]:
            if (wd.bbox.x0 - prev_x1) > cell_gap:
                cells.append([wd.text])
            else:
                cells[-1].append(wd.text)
            prev_x1 = max(prev_x1, wd.bbox.x1)
        table_rows.append(tuple(" ".join(c).strip() for c in cells))

    return tuple(table_rows) if table_rows else None


def _intersection_area(a: BBox, b: BBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _apply_legacy_ocr_figure_soft_delete(
    regions: Sequence[LayoutRegion],
    dbnet_boxes_pt: Sequence[BBox],
) -> tuple[LayoutRegion, ...]:
    """Soft-delete orphan invisible legacy OCR (render_mode == 3) inside FIGURE regions."""
    out: list[LayoutRegion] = []
    for reg in regions:
        if reg.kind != RegionKind.FIGURE or not reg.lines:
            out.append(reg)
            continue
        new_lines: list[LineNode] = []
        changed_reg = False
        for ln in reg.lines:
            new_words: list[WordNode] = []
            changed_ln = False
            for wd in ln.words:
                if (
                    wd.provenance == TextProvenance.NATIVE_VECTOR
                    and wd.render_mode == 3
                    and wd.suppressed_reason is None
                ):
                    max_ov = 0.0
                    if dbnet_boxes_pt:
                        w_area = max(1.0, wd.bbox.area)
                        for db in dbnet_boxes_pt:
                            inter = _intersection_area(wd.bbox, db)
                            if inter > 0.0:
                                union = max(1.0, w_area + db.area - inter)
                                max_ov = max(max_ov, inter / union)
                    if max_ov < 0.05:
                        wd = wd.model_copy(
                            update={"suppressed_reason": SuppressionReason.LEGACY_OCR_IN_FIGURE}
                        )
                        changed_ln = True
                new_words.append(wd)
            if changed_ln:
                changed_reg = True
                new_lines.append(ln.model_copy(update={"words": tuple(new_words)}))
            else:
                new_lines.append(ln)
        if changed_reg:
            out.append(reg.model_copy(update={"lines": tuple(new_lines)}))
        else:
            out.append(reg)
    return tuple(out)


def _assign_lines_to_regions(
    lines: Sequence[LineNode],
    regions: Sequence[LayoutRegion],
    width_pt: float,
    height_pt: float,
) -> tuple[LayoutRegion, ...]:
    """Attach each LineNode to its highest-overlap LayoutRegion (or fallback BODY region)."""
    if not regions:
        return (
            LayoutRegion(
                region_id="body_fallback_0",
                kind=RegionKind.BODY,
                reading_order=0,
                bbox=BBox(x0=0.0, y0=0.0, x1=width_pt, y1=height_pt),
                lines=tuple(lines),
            ),
        )

    buckets: dict[int, list[LineNode]] = {idx: [] for idx in range(len(regions))}
    unassigned: list[LineNode] = []

    for ln in lines:
        best_idx = -1
        best_ov = 0.0
        for idx, reg in enumerate(regions):
            ov = _intersection_area(ln.bbox, reg.bbox)
            if ov > best_ov:
                best_ov = ov
                best_idx = idx
        if best_idx >= 0 and best_ov > 0.0:
            buckets[best_idx].append(ln)
        else:
            unassigned.append(ln)

    out_regions: list[LayoutRegion] = []
    for idx, reg in enumerate(regions):
        assigned = tuple(buckets[idx])
        if assigned or reg.kind in {RegionKind.FIGURE, RegionKind.TABLE}:
            cells = _extract_table_cells(assigned) if reg.kind == RegionKind.TABLE else None
            out_regions.append(reg.model_copy(update={"lines": assigned, "table_cells": cells}))

    if unassigned:
        out_regions.append(
            LayoutRegion(
                region_id="unassigned_body",
                kind=RegionKind.BODY,
                reading_order=len(out_regions),
                bbox=BBox(
                    x0=min(ln.bbox.x0 for ln in unassigned),
                    y0=min(ln.bbox.y0 for ln in unassigned),
                    x1=max(ln.bbox.x1 for ln in unassigned),
                    y1=max(ln.bbox.y1 for ln in unassigned),
                ),
                lines=tuple(unassigned),
            )
        )
    return tuple(out_regions)


class CascadeOcrService:
    """Orchestrates DBNet detection, layout segmentation, Pass 1 OCR, Rescue Pass, and IoS merge."""

    def __init__(
        self,
        detector: TextDetector,
        layout_analyzer: LayoutAnalyzer,
        primary_recognizer: TextRecognizer,
        rescue_recognizer: TextRecognizer,
        ios_threshold: float = 0.35,
        conf_threshold: float = 0.85,
        ios_dedup_threshold: float = 0.50,
        min_crop_height_px: int = 56,
    ) -> None:
        self._detector = detector
        self._layout_analyzer = layout_analyzer
        self._primary_recognizer = primary_recognizer
        self._rescue_recognizer = rescue_recognizer
        self._ios_threshold = ios_threshold
        self._conf_threshold = conf_threshold
        self._ios_dedup_threshold = ios_dedup_threshold
        self._min_crop_height_px = min_crop_height_px

    async def _recognize_rescue_crop(
        self,
        crop_rgb: NDArray[np.uint8],
        crop_meta: PreprocessedCrop,
        language: str,
    ) -> tuple[WordNode, ...]:
        recognize_crop = getattr(self._rescue_recognizer, "recognize_crop", None)
        if callable(recognize_crop):
            crop_words: tuple[WordNode, ...] = await recognize_crop(
                crop_rgb,
                crop_meta,
                language=language,
            )
            return crop_words

        lines = await self._rescue_recognizer.recognize(crop_rgb, language=language)
        mapped: list[WordNode] = []
        for ln in lines:
            for wd in ln.words:
                mapped.append(
                    wd.model_copy(
                        update={
                            "bbox": crop_meta.map_to_page(
                                wd.bbox.x0, wd.bbox.y0, wd.bbox.x1, wd.bbox.y1
                            ),
                            "quad": crop_meta.map_quad_to_page(wd.quad),
                            "provenance": TextProvenance.OCR_RESCUE,
                        }
                    )
                )
        return tuple(mapped)

    async def _recognize_rescue_crops_batch(
        self,
        crops: Sequence[tuple[NDArray[np.uint8], PreprocessedCrop]],
        language: str,
    ) -> list[tuple[WordNode, ...]]:
        if not crops:
            return []
        recognize_batch = getattr(self._rescue_recognizer, "recognize_crops_batch", None)
        if callable(recognize_batch):
            batch_words: list[tuple[WordNode, ...]] = await recognize_batch(
                crops,
                language=language,
            )
            return batch_words
        results: list[tuple[WordNode, ...]] = []
        for crop_rgb, crop_meta in crops:
            results.append(await self._recognize_rescue_crop(crop_rgb, crop_meta, language))
        return results

    @staticmethod
    def _is_better_replacement(
        orig_conf: float | None,
        orig_text: str | None,
        rescued_words: Sequence[WordNode],
    ) -> bool:
        if not rescued_words:
            return False
        if orig_conf is None:
            # Replace WinRT suspicious token if Rescue produced clean text
            return not all(is_suspicious_token(w.text) for w in rescued_words)
        max_rescue_conf = max((w.confidence or 0.0) for w in rescued_words)
        return max_rescue_conf > orig_conf or any(
            w.text.strip() and w.text.strip() != (orig_text or "").strip() for w in rescued_words
        )

    async def process_page(
        self,
        image_rgb: NDArray[np.uint8],
        page_number: int,
        width_pt: float,
        height_pt: float,
        language: str = "en",
        rotation_deg: int = 0,
        native_words: Sequence[WordNode] = (),
        page_class: PageClass = PageClass.IMAGE_ONLY,
        strip_mode: StripMode = StripMode.NONE,
    ) -> CascadeOcrResult:
        """Analyze one page image into a fully ordered PageDocument IR with metrics."""
        h_px, w_px = image_rgb.shape[:2]
        sx = width_pt / float(max(1, w_px))
        sy = height_pt / float(max(1, h_px))

        # Stage 1 & 2: Detection, Layout segmentation, and Pass 1 recognition
        detect_quads_fn = getattr(self._detector, "detect_quads", None)
        dbnet_quads_px: list[tuple[tuple[float, float], ...]] = []
        if callable(detect_quads_fn):
            quad_pairs = await detect_quads_fn(image_rgb)
            dbnet_boxes_px = tuple(b for b, _ in quad_pairs)
            dbnet_quads_px = [q for _, q in quad_pairs]
        else:
            dbnet_boxes_px = await self._detector.detect(image_rgb)
        raw_regions_px = await self._layout_analyzer.analyze(image_rgb)
        pass1_lines_px = await self._primary_recognizer.recognize(image_rgb, language=language)
        pass1_words_px = [wd for ln in pass1_lines_px for wd in ln.words if _is_valid_ocr_word(wd)]

        # Convert native_words (PDF points) into pixels for unified Rescue candidate checks.
        inv_sx = float(max(1, w_px)) / width_pt
        inv_sy = float(max(1, h_px)) / height_pt
        native_words_px = [_scale_word(w, inv_sx, inv_sy) for w in native_words]

        # Pre-filter Pass 1 OCR words that already overlap healthy Native Vector text so
        # Stage 3 Rescue never wastes crops or leaks ghost boxes over clean native text.
        if native_words_px and pass1_words_px:
            healthy_native_px = [
                w for w in native_words_px if not is_corrupted_native_token(w.text)
            ]
            if healthy_native_px:
                p1_vs_native = compute_ios_matrix(
                    [w.bbox for w in pass1_words_px],
                    [w.bbox for w in healthy_native_px],
                )
                pass1_words_px = [
                    w
                    for idx, w in enumerate(pass1_words_px)
                    if float(p1_vs_native[idx].max()) < 0.30
                ]

        combined_before_rescue = [*native_words_px, *pass1_words_px]

        candidates = find_rescue_candidates(
            dbnet_boxes_px,
            combined_before_rescue,
            ios_threshold=self._ios_threshold,
            conf_threshold=self._conf_threshold,
            dbnet_quads=dbnet_quads_px,
        )

        # Stage 3: Targeted Rescue Crops (with conditional perspective warp + GPU mini-batching)
        rescue_words_px: list[WordNode] = []
        superseded_pass1_indices: set[int] = set()
        superseded_native_indices: set[int] = set()

        prepared_crops: list[tuple[NDArray[np.uint8], PreprocessedCrop]] = []
        for cand in candidates:
            use_warp = False
            if cand.quad is not None and len(cand.quad) == 4:
                try:
                    ordered_q = order_quad_points(np.array(cand.quad, dtype=np.float32))
                    angle = compute_quad_angle_deg(ordered_q)
                    use_warp = abs(angle) > 2.5 or (
                        cand.confidence is not None and cand.confidence < self._conf_threshold
                    )
                except Exception:
                    use_warp = False

            if use_warp and cand.quad is not None:
                crop_rgb, crop_meta = preprocess_rescue_quad(
                    image_rgb,
                    cand.quad,
                    min_height_px=self._min_crop_height_px,
                )
            else:
                crop_rgb, crop_meta = preprocess_rescue_crop(
                    image_rgb,
                    cand.bbox,
                    min_height_px=self._min_crop_height_px,
                )
            prepared_crops.append((crop_rgb, crop_meta))

        batch_recovered = await self._recognize_rescue_crops_batch(
            prepared_crops,
            language=language,
        )

        for cand, raw_recovered in zip(candidates, batch_recovered, strict=True):
            recovered = tuple(w for w in raw_recovered if _is_valid_ocr_word(w))
            if not recovered:
                continue

            if cand.reason in {RescueReason.LOW_CONFIDENCE, RescueReason.SUSPICIOUS_TOKEN}:
                if self._is_better_replacement(cand.confidence, cand.word_text, recovered):
                    replaced_p1 = False
                    for idx, p1_w in enumerate(pass1_words_px):
                        if p1_w.bbox == cand.bbox and p1_w.text == cand.word_text:
                            superseded_pass1_indices.add(idx)
                            replaced_p1 = True
                            break
                    if not replaced_p1 and cand.reason == RescueReason.SUSPICIOUS_TOKEN:
                        for idx, nat_w in enumerate(native_words_px):
                            if nat_w.bbox == cand.bbox and nat_w.text == cand.word_text:
                                superseded_native_indices.add(idx)
                                break
                    rescue_words_px.extend(recovered)
            else:
                rescue_words_px.extend(recovered)

        filtered_native_px = [
            w for idx, w in enumerate(native_words_px) if idx not in superseded_native_indices
        ]
        filtered_pass1_px = [
            w for idx, w in enumerate(pass1_words_px) if idx not in superseded_pass1_indices
        ]
        merged_px = merge_words_by_provenance(
            filtered_native_px,
            filtered_pass1_px,
            rescue_words_px,
            ios_dedup_threshold=self._ios_dedup_threshold,
            native_ios_dedup_threshold=0.25,
        )

        # Convert pixels -> PDF points for canonical PageDocument IR
        merged_pt = [_scale_word(w, sx, sy) for w in merged_px]
        dbnet_pt = tuple(_scale_bbox(b, sx, sy) for b in dbnet_boxes_px)
        regions_pt = [
            reg.model_copy(update={"bbox": _scale_bbox(reg.bbox, sx, sy)}) for reg in raw_regions_px
        ]

        lines_pt = _group_words_into_lines(merged_pt)
        assigned_regions = _assign_lines_to_regions(lines_pt, regions_pt, width_pt, height_pt)
        ordered_regions = order_regions_and_lines(assigned_regions, width_pt, height_pt)
        ordered_regions = _apply_legacy_ocr_figure_soft_delete(ordered_regions, dbnet_pt)

        page_doc = PageDocument(
            page_number=page_number,
            width_pt=width_pt,
            height_pt=height_pt,
            rotation_deg=rotation_deg,
            classification=page_class,
            strip_mode=strip_mode,
            regions=ordered_regions,
            dbnet_boxes_pt=dbnet_pt,
        )
        metrics = evaluate_page_metrics(page_doc, dbnet_pt, ios_threshold=self._ios_threshold)
        final_page = page_doc.model_copy(update={"metrics": metrics})

        _, uncovered_idx = compute_dbnet_box_recall(
            dbnet_pt,
            merged_pt,
            coverage_threshold=self._ios_threshold,
        )
        uncovered_pt = tuple(dbnet_pt[i] for i in uncovered_idx)

        return CascadeOcrResult(
            page=final_page,
            dbnet_boxes=dbnet_pt,
            uncovered_boxes=uncovered_pt,
            rescue_candidates_count=len(candidates),
        )

    async def build_passthrough_page_document(
        self,
        image_rgb: NDArray[np.uint8],
        page_number: int,
        width_pt: float,
        height_pt: float,
        rotation_deg: int,
        native_words_pt: Sequence[WordNode],
        page_class: PageClass,
        dbnet_boxes_pt: Sequence[BBox] = (),
    ) -> PageDocument:
        """Build a layout-ordered PageDocument from existing PDF text for IR export."""
        h_px, w_px = image_rgb.shape[:2]
        sx = width_pt / float(max(1, w_px))
        sy = height_pt / float(max(1, h_px))
        raw_regions_px = await self._layout_analyzer.analyze(image_rgb)
        regions_pt = [
            reg.model_copy(update={"bbox": _scale_bbox(reg.bbox, sx, sy)}) for reg in raw_regions_px
        ]
        lines_pt = _group_words_into_lines(native_words_pt)
        assigned_regions = _assign_lines_to_regions(lines_pt, regions_pt, width_pt, height_pt)
        ordered_regions = order_regions_and_lines(assigned_regions, width_pt, height_pt)
        ordered_regions = _apply_legacy_ocr_figure_soft_delete(ordered_regions, dbnet_boxes_pt)

        page_doc = PageDocument(
            page_number=page_number,
            width_pt=width_pt,
            height_pt=height_pt,
            rotation_deg=rotation_deg,
            classification=page_class,
            strip_mode=StripMode.NONE,
            regions=ordered_regions,
            dbnet_boxes_pt=tuple(dbnet_boxes_pt),
        )
        metrics = evaluate_page_metrics(page_doc, dbnet_boxes_pt, ios_threshold=self._ios_threshold)
        return page_doc.model_copy(update={"metrics": metrics})
