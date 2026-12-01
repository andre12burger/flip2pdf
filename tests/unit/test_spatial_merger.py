"""Unit tests for NumPy IoS spatial merger and dual-trigger Rescue Pass policy."""

from flip2pdf.domain.ir import BBox, TextProvenance, WordNode
from flip2pdf.domain.policies import RescueReason, find_rescue_candidates
from flip2pdf.services.spatial_merger import compute_dbnet_box_recall, merge_words_by_provenance


def _word(
    text: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    prov: TextProvenance,
    conf: float | None = 0.98,
) -> WordNode:
    return WordNode(
        text=text,
        bbox=BBox(x0=x0, y0=y0, x1=x1, y1=y1),
        confidence=conf,
        provenance=prov,
    )


def test_merge_words_strict_precedence_and_ios_dedup() -> None:
    native = [_word("Dragon", 10, 10, 60, 25, TextProvenance.NATIVE_VECTOR, conf=None)]
    pass1 = [
        # Overlaps native completely -> must be dropped
        _word("Drag0n", 11, 10, 59, 25, TextProvenance.OCR_PASS1, conf=0.80),
        # Distinct region -> must be kept
        _word("Queen", 70, 10, 120, 25, TextProvenance.OCR_PASS1, conf=0.95),
    ]
    rescue = [
        # Overlaps pass1 "Queen" -> must be dropped
        _word("Quecn", 72, 11, 118, 24, TextProvenance.OCR_RESCUE, conf=0.90),
        # Uncovered gap word -> must be kept
        _word("+10", 200, 10, 230, 25, TextProvenance.OCR_RESCUE, conf=0.92),
    ]

    merged = merge_words_by_provenance(native, pass1, rescue, ios_dedup_threshold=0.50)
    assert [(w.text, w.provenance) for w in merged] == [
        ("Dragon", TextProvenance.NATIVE_VECTOR),
        ("Queen", TextProvenance.OCR_PASS1),
        ("+10", TextProvenance.OCR_RESCUE),
    ]


def test_dbnet_box_recall_and_dual_rescue_triggers() -> None:
    dbnet = [
        BBox(x0=10, y0=10, x1=120, y1=25),  # Covered well by two words
        BBox(x0=200, y0=10, x1=260, y1=25),  # Completely uncovered gap
    ]
    words = [
        _word("Dungeon", 10, 10, 65, 25, TextProvenance.OCR_PASS1, conf=0.97),
        # Low confidence word (< 0.85) triggers LOW_CONFIDENCE even though DBNet is covered
        _word("Moster", 70, 10, 120, 25, TextProvenance.OCR_PASS1, conf=0.72),
        # Native vector without confidence must NOT trigger LOW_CONFIDENCE
        _word("Native", 10, 40, 60, 55, TextProvenance.NATIVE_VECTOR, conf=None),
    ]

    recall, uncovered = compute_dbnet_box_recall(dbnet, words, coverage_threshold=0.35)
    assert recall == 50.0
    assert uncovered == (1,)

    candidates = find_rescue_candidates(dbnet, words, ios_threshold=0.35, conf_threshold=0.85)
    assert len(candidates) == 2
    assert candidates[0].reason == RescueReason.UNCOVERED_GAP
    assert candidates[0].bbox == dbnet[1]
    assert candidates[1].reason == RescueReason.LOW_CONFIDENCE
    assert candidates[1].word_text == "Moster"
