"""Pure domain policies for surgical stripping and Rescue Pass candidate selection."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from flip2pdf.domain.ir import BBox, PageClass, StripMode, TextProvenance, WordNode


class RescueReason(StrEnum):
    """Reason why a region or token triggers Stage 3 Rescue OCR."""

    UNCOVERED_GAP = "uncovered_gap"
    LOW_CONFIDENCE = "low_confidence"


class RescueCandidate(BaseModel):
    """Immutable descriptor of a crop requiring Stage 3 Rescue Pass OCR."""

    model_config = ConfigDict(frozen=True)

    reason: RescueReason
    bbox: BBox
    word_text: str | None = None
    confidence: float | None = None


def decide_strip_mode(
    page_class: PageClass,
    invisible_ops: int = 0,
    visible_ops: int = 0,
) -> StripMode:
    """Determine the surgical text-stripping mode required for a classified page."""
    if page_class in {
        PageClass.VECTOR_CLEAN,
        PageClass.OCR_HEALTHY,
        PageClass.HYBRID_GAPS,
        PageClass.IMAGE_ONLY,
    }:
        return StripMode.NONE

    total_ops = invisible_ops + visible_ops
    if total_ops > 0 and (invisible_ops / float(total_ops)) >= 0.80:
        return StripMode.INVISIBLE_ONLY
    return StripMode.ALL_TEXT


def _intersection_area(a: BBox, b: BBox) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def find_rescue_candidates(
    dbnet_boxes: Sequence[BBox],
    words: Sequence[WordNode],
    ios_threshold: float = 0.35,
    conf_threshold: float = 0.85,
) -> tuple[RescueCandidate, ...]:
    """Identify uncovered DBNet polygons and low-confidence OCR words for Rescue Pass."""
    candidates: list[RescueCandidate] = []

    for dbox in dbnet_boxes:
        d_area = max(1.0, dbox.area)
        overlap_sum = sum(_intersection_area(dbox, word.bbox) for word in words)
        coverage = min(1.0, overlap_sum / d_area)
        if coverage < ios_threshold:
            candidates.append(
                RescueCandidate(
                    reason=RescueReason.UNCOVERED_GAP,
                    bbox=dbox,
                )
            )

    for word in words:
        if word.provenance == TextProvenance.NATIVE_VECTOR:
            continue
        if word.confidence is not None and word.confidence < conf_threshold:
            candidates.append(
                RescueCandidate(
                    reason=RescueReason.LOW_CONFIDENCE,
                    bbox=word.bbox,
                    word_text=word.text,
                    confidence=word.confidence,
                )
            )

    return tuple(candidates)
