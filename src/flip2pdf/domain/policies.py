"""Pure domain policies for surgical stripping and Rescue Pass candidate selection."""

from __future__ import annotations

import re
from collections.abc import Sequence
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from flip2pdf.domain.ir import BBox, PageClass, StripMode, TextProvenance, WordNode

_EDGE_PUNCT = ".,;:!?()[]{}\"'«»—–-/|"
_SUSPICIOUS_INNER_RE = re.compile(r"[@#$~^*_=<>\\|`]")
_CJK_PUNCT_RE = re.compile(r"[（），。；：！？【】「」]")
_CTRL_OR_QMARK_INNER_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]\?[A-Za-zÀ-ÖØ-öø-ÿ]|\ufffd")
_CORRUPT_LOWER_UPPER_RUN_RE = re.compile(r"[a-zà-öø-ÿ][A-ZÀ-ÖØ-Þ]{3,}")
_CORRUPT_UPPER_TAIL_LOWER_RE = re.compile(r"^[A-ZÀ-ÖØ-Þ]{2,}[a-rt-zà-öø-ÿ]$")
_CORRUPT_AMP_SLASH_RE = re.compile(r"^&[A-Za-z0-9]+/[A-Za-z0-9]+")


class RescueReason(StrEnum):
    """Reason why a region or token triggers Stage 3 Rescue OCR."""

    UNCOVERED_GAP = "uncovered_gap"
    LOW_CONFIDENCE = "low_confidence"
    SUSPICIOUS_TOKEN = "suspicious_token"


class RescueCandidate(BaseModel):
    """Immutable descriptor of a crop requiring Stage 3 Rescue Pass OCR."""

    model_config = ConfigDict(frozen=True)

    reason: RescueReason
    bbox: BBox
    quad: tuple[tuple[float, float], ...] | None = None
    word_text: str | None = None
    confidence: float | None = None


def is_suspicious_token(text: str) -> bool:
    """Detect lexical or encoding anomalies in OCR tokens lacking confidence scores.

    Intended primarily for Pass 1 backends such as WinRT that return confidence=None,
    catching fused symbols ('@sabedoria'), CJK fullwidth punctuation, or broken chars.
    """
    stripped = text.strip()
    if not stripped:
        return True

    if _CJK_PUNCT_RE.search(stripped) or _CTRL_OR_QMARK_INNER_RE.search(stripped):
        return True

    # Check symbols fused with alphanumeric characters (ignoring normal word-edge punctuation)
    core = stripped.strip(_EDGE_PUNCT)
    if not core:
        return False

    if _SUSPICIOUS_INNER_RE.search(stripped) and any(ch.isalnum() for ch in stripped):
        return True

    # Suspicious repeated punctuation fused inside an alphanumeric word (e.g., "drag..on")
    return bool(re.search(r"[A-Za-zÀ-ÖØ-öø-ÿ]{2,}[^\w\s'’-][A-Za-zÀ-ÖØ-öø-ÿ]{2,}", core))


def is_corrupted_native_token(text: str) -> bool:
    """Strictly detect garbled/broken tokens embedded inside a Native Vector text layer.

    Designed for zero false positives on clean English/Portuguese prose, TOC dot-leaders,
    acronyms (D&D, NPCs, PCs, DMs), and CamelCase names (McDonalds, iPhone).
    """
    stripped = text.strip()
    if not stripped:
        return False
    if _CJK_PUNCT_RE.search(stripped) or _CTRL_OR_QMARK_INNER_RE.search(stripped):
        return True
    if _CORRUPT_AMP_SLASH_RE.search(stripped):
        return True
    core = stripped.strip(_EDGE_PUNCT)
    if not core:
        return False
    if _SUSPICIOUS_INNER_RE.search(stripped) and any(ch.isalnum() for ch in stripped):
        return True
    if _CORRUPT_LOWER_UPPER_RUN_RE.search(core):
        return True
    return bool(_CORRUPT_UPPER_TAIL_LOWER_RE.match(core))


def decide_strip_mode(
    page_class: PageClass,
    invisible_ops: int = 0,
    visible_ops: int = 0,
    has_full_page_scan: bool = False,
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
    if visible_ops > 0 and not has_full_page_scan:
        # Never delete visible 0 Tr vector glyphs unless a full-page scan image backs the page.
        return StripMode.NONE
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
    dbnet_quads: Sequence[tuple[tuple[float, float], ...] | None] = (),
) -> tuple[RescueCandidate, ...]:
    """Identify uncovered DBNet polygons, low-confidence words, and suspicious tokens."""
    candidates: list[RescueCandidate] = []

    for idx, dbox in enumerate(dbnet_boxes):
        d_area = max(1.0, dbox.area)
        overlap_sum = sum(_intersection_area(dbox, word.bbox) for word in words)
        coverage = min(1.0, overlap_sum / d_area)
        if coverage < ios_threshold:
            quad = dbnet_quads[idx] if idx < len(dbnet_quads) else None
            candidates.append(
                RescueCandidate(
                    reason=RescueReason.UNCOVERED_GAP,
                    bbox=dbox,
                    quad=quad,
                )
            )

    for word in words:
        if word.provenance == TextProvenance.NATIVE_VECTOR:
            if is_corrupted_native_token(word.text):
                candidates.append(
                    RescueCandidate(
                        reason=RescueReason.SUSPICIOUS_TOKEN,
                        bbox=word.bbox,
                        word_text=word.text,
                        confidence=None,
                    )
                )
            continue
        if word.confidence is not None:
            if word.confidence < conf_threshold:
                candidates.append(
                    RescueCandidate(
                        reason=RescueReason.LOW_CONFIDENCE,
                        bbox=word.bbox,
                        quad=word.quad,
                        word_text=word.text,
                        confidence=word.confidence,
                    )
                )
        elif is_suspicious_token(word.text):
            candidates.append(
                RescueCandidate(
                    reason=RescueReason.SUSPICIOUS_TOKEN,
                    bbox=word.bbox,
                    word_text=word.text,
                    confidence=None,
                )
            )

    return tuple(candidates)
