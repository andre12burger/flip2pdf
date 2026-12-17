"""Deterministic anti-regression promotion gate for repaired PDFs."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pymupdf
from pydantic import BaseModel, ConfigDict

_PM: Any = pymupdf


class PromotionGateResult(BaseModel):
    """Structured outcome of pre-promotion sanity and regression checks."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    reasons: tuple[str, ...] = ()
    page_count_in: int = 0
    page_count_out: int = 0
    size_ratio: float = 1.0
    text_retention_ratio: float = 1.0


def evaluate_promotion_gate(
    orig_pdf: Path,
    proc_pdf: Path,
    *,
    ir_path: Path | None = None,
    min_text_retention: float = 0.85,
    min_size_ratio: float = 0.35,
    max_size_ratio: float = 2.50,
) -> PromotionGateResult:
    """Verify page count, text preservation (outside ocr_broken), size ratio, and IR validity."""
    reasons: list[str] = []
    if not orig_pdf.exists():
        return PromotionGateResult(passed=False, reasons=("missing_original_pdf",))
    if not proc_pdf.exists():
        return PromotionGateResult(passed=False, reasons=("missing_processed_pdf",))

    orig_size = max(1, orig_pdf.stat().st_size)
    proc_size = proc_pdf.stat().st_size
    size_ratio = round(proc_size / float(orig_size), 3)

    doc_in = _PM.open(orig_pdf)
    doc_out = _PM.open(proc_pdf)
    try:
        pages_in = int(doc_in.page_count)
        pages_out = int(doc_out.page_count)
        if pages_in != pages_out:
            reasons.append(f"page_count_mismatch:{pages_in}!={pages_out}")

        chars_in = sum(len(doc_in[i].get_text("text").strip()) for i in range(pages_in))
        chars_out = sum(len(doc_out[i].get_text("text").strip()) for i in range(pages_out))
    finally:
        doc_in.close()
        doc_out.close()

    retention = round(chars_out / float(max(1, chars_in)), 3) if chars_in > 0 else 1.0
    is_mostly_image_only = chars_in < (pages_in * 15)

    if not is_mostly_image_only and retention < min_text_retention:
        reasons.append(f"text_retention_low:{retention}<{min_text_retention}")

    if not is_mostly_image_only and not (min_size_ratio <= size_ratio <= max_size_ratio):
        reasons.append(f"size_ratio_out_of_bounds:{size_ratio}")

    if ir_path is not None:
        if not ir_path.exists():
            reasons.append("missing_ir_sidecar")
        else:
            try:
                raw = ir_path.read_bytes()
                if raw[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(raw)
                parsed = json.loads(raw.decode("utf-8"))
                if not isinstance(parsed, dict) or "pages" not in parsed:
                    reasons.append("invalid_ir_schema")
            except Exception as exc:
                reasons.append(f"corrupt_ir:{type(exc).__name__}")

    return PromotionGateResult(
        passed=len(reasons) == 0,
        reasons=tuple(reasons),
        page_count_in=pages_in,
        page_count_out=pages_out,
        size_ratio=size_ratio,
        text_retention_ratio=retention,
    )
