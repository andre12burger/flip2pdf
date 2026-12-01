"""Visual QA (permanent Ctrl+A highlight + missed-text detection) and Ground-Truth OCR Benchmarking."""

from __future__ import annotations

import difflib
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf

from flip2pdf.models import BuildConfig, OcrLine
from flip2pdf.ocr.layout import sort_reading_order
from flip2pdf.pipeline.runner import run_build


@dataclass(slots=True)
class VisualQaPageResult:
    """Per-page visual & textual quality metrics without needing ground truth."""

    page_num: int
    chars: int
    words: int
    blocks: int
    ink_coverage_pct: float  # % of detected text-like ink covered by selectable PDF text boxes
    missed_text_regions: int  # Number of text-like ink regions with NO selectable text box
    clean_word_ratio_pct: float  # % of tokens that look like clean words (not OCR gibberish)
    quality_score: float  # Composite 0..100 score
    suggested_status: str  # "Verified OK" | "Partial / Low Text" | "Issue" | "Cover / Map"


@dataclass(slots=True)
class VisualQaReport:
    """Summary of visual QA verification across a PDF."""

    pdf_path: str
    overlay_pdf_path: str
    pages_analyzed: int
    avg_quality_score: float
    avg_ink_coverage_pct: float
    total_missed_regions: int
    worst_pages: list[int]
    pages: list[VisualQaPageResult] = field(default_factory=list)


@dataclass(slots=True)
class BenchmarkPageResult:
    """Per-page accuracy metrics comparing OCR output against an official WotC ground-truth PDF."""

    page_num: int
    gt_chars: int
    ocr_chars: int
    gt_words: int
    ocr_words: int
    char_accuracy_pct: float  # 100 * (1 - CER)
    word_accuracy_pct: float  # 100 * (1 - WER)
    bag_of_words_recall_pct: float  # % of ground-truth words found anywhere on the page
    reading_order_pct: float  # Sequence similarity (penalizes scrambled 2-column order)


@dataclass(slots=True)
class BenchmarkReport:
    """Aggregate benchmark report against a ground-truth vector PDF."""

    ground_truth_pdf: str
    ocr_pdf_path: str
    overlay_pdf_path: str
    pages_tested: int
    dpi: int
    ocr_engine: str
    ocr_lang: str
    elapsed_seconds: float
    avg_char_accuracy_pct: float
    avg_word_accuracy_pct: float
    avg_word_recall_pct: float
    avg_reading_order_pct: float
    pages: list[BenchmarkPageResult] = field(default_factory=list)


_CLEAN_WORD_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:['’\-/\.][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*$")


def _normalize_text(text: str) -> str:
    """Normalize whitespace, ligatures, and curly quotes for fair OCR comparison."""
    if not text:
        return ""
    replacements = {
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00ad": "",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    # Rejoin hyphenated line breaks (e.g. "adven-\nturer" -> "adventurer")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _clean_word_ratio(words: list[str]) -> float:
    if not words:
        return 0.0
    clean = 0
    for w in words:
        stripped = w.strip(".,;:!?()[]{}\"'«»—–-")
        if not stripped:
            continue
        if _CLEAN_WORD_RE.match(stripped):
            clean += 1
    return round((clean / max(1, len(words))) * 100.0, 1)


def _detect_missed_text_regions(
    page: pymupdf.Page,
    word_rects: list[pymupdf.Rect],
    render_scale: float = 1.0,
) -> tuple[float, list[pymupdf.Rect]]:
    """
    Compare visual dark text-like ink on the rendered page against the PDF's selectable
    text bounding boxes. Returns (ink_coverage_pct, list_of_missed_rects_in_page_coords).
    """
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python-headless (cv2) is required for visual ink-coverage QA. "
            "Install it with: pip install opencv-python-headless"
        ) from exc

    max_dim = max(1.0, float(page.rect.width), float(page.rect.height))
    render_scale = min(render_scale, 1500.0 / max_dim)
    mat = pymupdf.Matrix(render_scale, render_scale)
    pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)

    # Adaptive threshold isolates crisp dark ink strokes (text) while ignoring parchment backgrounds
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 18
    )

    # Build a mask of all selectable text boxes (slightly dilated for natural padding)
    covered_mask = np.zeros_like(binary)
    for r in word_rects:
        x0 = max(0, int(r.x0 * render_scale) - 3)
        y0 = max(0, int(r.y0 * render_scale) - 3)
        x1 = min(pix.width, int(r.x1 * render_scale) + 3)
        y1 = min(pix.height, int(r.y1 * render_scale) + 3)
        if x1 > x0 and y1 > y0:
            covered_mask[y0:y1, x0:x1] = 255

    # Ignore page margins / borders (outer 3%) and huge solid illustrations using morphological filtering
    # Group horizontal character strokes into line-like blobs
    kernel_line = cv2.getStructuringElement(cv2.MORPH_RECT, (14, 3))
    dilated = cv2.dilate(binary, kernel_line, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dilated, connectivity=8)

    total_text_ink_pixels = 0
    covered_text_ink_pixels = 0
    missed_rects: list[pymupdf.Rect] = []

    h_img, w_img = binary.shape
    for lbl in range(1, num_labels):
        x, y, w, h, area = stats[lbl]
        # Filter to text-line shaped components (skip tiny noise specks and giant full-page art)
        if w < 22 or h < 6 or h > 42 or w > w_img * 0.85:
            continue
        aspect = w / max(1, h)
        if aspect < 1.6:
            continue

        roi_bin = binary[y : y + h, x : x + w]
        ink_px = int(np.count_nonzero(roi_bin))
        if ink_px < 35:
            continue
        # Reject solid filled boxes (decorations/banners with >75% ink density)
        fill_density = ink_px / float(w * h)
        if fill_density > 0.72:
            continue

        roi_cov = covered_mask[y : y + h, x : x + w]
        cov_px = int(np.count_nonzero((roi_bin > 0) & (roi_cov > 0)))

        total_text_ink_pixels += ink_px
        covered_text_ink_pixels += cov_px

        if cov_px / float(ink_px) < 0.25:
            missed_rects.append(
                pymupdf.Rect(
                    x / render_scale,
                    y / render_scale,
                    (x + w) / render_scale,
                    (y + h) / render_scale,
                )
            )

    if total_text_ink_pixels == 0:
        coverage_pct = 100.0 if word_rects else 0.0
    else:
        coverage_pct = round((covered_text_ink_pixels / float(total_text_ink_pixels)) * 100.0, 1)

    return coverage_pct, missed_rects


def parse_page_range(page_spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-based page spec like '1-5,10,12-15' into 0-based page indices."""
    if not page_spec:
        return list(range(total_pages))
    indices: list[int] = []
    for part in page_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_str, b_str = part.split("-", 1)
            a = max(1, int(a_str))
            b = min(total_pages, int(b_str))
            indices.extend(range(a - 1, b))
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                indices.append(p - 1)
    return sorted(set(indices))


def generate_visual_qa_pdf(
    pdf_path: str | Path,
    overlay_output: str | Path,
    page_spec: str | None = None,
    only_anomalies: bool = False,
) -> VisualQaReport:
    """
    Create a human-inspectable 'permanent Ctrl+A' Visual QA PDF:
      - Green translucent highlights over every selectable text word box
      - Numbered blue badges showing reading order of text blocks (1, 2, 3...)
      - Red warning boxes around visual text-like ink regions that have NO selectable text
      - Top summary banner on each page with Quality Score (0-100) and Ink Coverage %
    """
    src = Path(pdf_path)
    out = Path(overlay_output)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(src)
    qa_doc = pymupdf.open()
    page_results: list[VisualQaPageResult] = []

    try:
        target_indices = parse_page_range(page_spec, doc.page_count)
        for idx in target_indices:
            page = doc[idx]
            txt = page.get_text().strip()
            chars = len(txt)
            words_raw = page.get_text("words")
            word_strs = [w[4] for w in words_raw]
            word_rects = [pymupdf.Rect(w[0], w[1], w[2], w[3]) for w in words_raw]
            blocks = [b for b in page.get_text("blocks") if b[6] == 0 and str(b[4]).strip()]

            ink_cov_pct, missed_rects = _detect_missed_text_regions(page, word_rects)
            clean_pct = _clean_word_ratio(word_strs)

            # Composite 0..100 score
            if chars < 60 and len(missed_rects) <= 2:
                status = "Cover / Map"
                score = 100.0
            else:
                missed_penalty = min(35.0, len(missed_rects) * 3.5)
                score = max(
                    0.0,
                    min(100.0, round(0.55 * ink_cov_pct + 0.45 * clean_pct - missed_penalty, 1)),
                )
                if score >= 82.0 and chars >= 300:
                    status = "Verified OK"
                elif score >= 55.0:
                    status = "Partial / Low Text"
                else:
                    status = "Issue"

            res = VisualQaPageResult(
                page_num=idx + 1,
                chars=chars,
                words=len(word_strs),
                blocks=len(blocks),
                ink_coverage_pct=ink_cov_pct,
                missed_text_regions=len(missed_rects),
                clean_word_ratio_pct=clean_pct,
                quality_score=score,
                suggested_status=status,
            )
            page_results.append(res)

            if only_anomalies and status == "Verified OK":
                continue

            # Copy page into QA overlay PDF and draw visual annotations
            qa_doc.insert_pdf(doc, from_page=idx, to_page=idx)
            qa_page = qa_doc[-1]
            shape = qa_page.new_shape()

            # 1. Green translucent highlights on all selectable word boxes (permanent Ctrl+A)
            for wr in word_rects:
                shape.draw_rect(wr)
            shape.finish(
                color=(0.05, 0.55, 0.25), fill=(0.15, 0.85, 0.35), fill_opacity=0.22, width=0.35
            )

            # 2. Red boxes around missed ink regions (text visible in image, missing from PDF text)
            if missed_rects:
                for mr in missed_rects:
                    shape.draw_rect(mr)
                shape.finish(
                    color=(0.85, 0.08, 0.08), fill=(1.0, 0.15, 0.15), fill_opacity=0.18, width=1.2
                )

            # 3. Blue reading-order numbers on text blocks
            for b_idx, blk in enumerate(blocks, start=1):
                bx0, by0 = blk[0], blk[1]
                badge = pymupdf.Rect(
                    max(2, bx0 - 2), max(18, by0 - 2), max(2, bx0 - 2) + 16, max(18, by0 - 2) + 11
                )
                shape.draw_rect(badge)
                shape.finish(
                    color=(0.05, 0.3, 0.75), fill=(0.05, 0.35, 0.85), fill_opacity=0.85, width=0.5
                )
                qa_page.insert_text(
                    pymupdf.Point(badge.x0 + 2, badge.y1 - 2.5),
                    str(b_idx),
                    fontsize=7.5,
                    fontname="helv",
                    color=(1, 1, 1),
                )

            # 4. Top QA status banner
            banner_rect = pymupdf.Rect(0, 0, qa_page.rect.width, 16)
            banner_color = (
                (0.07, 0.45, 0.28)
                if status == "Verified OK"
                else (0.75, 0.45, 0.05)
                if status == "Partial / Low Text"
                else (0.7, 0.05, 0.05)
                if status == "Issue"
                else (0.15, 0.35, 0.65)
            )
            shape.draw_rect(banner_rect)
            shape.finish(fill=banner_color, color=banner_color)
            shape.commit()

            banner_txt = (
                f"QA Page {idx + 1} | Status: {status} | Score: {score:.1f}/100 | "
                f"Ink Coverage: {ink_cov_pct:.1f}% | Clean Words: {clean_pct:.1f}% | "
                f"Missed Regions (Red): {len(missed_rects)} | Words: {len(word_strs)}"
            )
            qa_page.insert_text(
                pymupdf.Point(6, 11.5), banner_txt, fontsize=8.5, fontname="helv", color=(1, 1, 1)
            )

        if qa_doc.page_count > 0:
            qa_doc.save(str(out), garbage=3, deflate=True)
    finally:
        qa_doc.close()
        doc.close()

    avg_score = round(sum(p.quality_score for p in page_results) / max(1, len(page_results)), 1)
    avg_cov = round(sum(p.ink_coverage_pct for p in page_results) / max(1, len(page_results)), 1)
    total_missed = sum(p.missed_text_regions for p in page_results)
    worst = [p.page_num for p in sorted(page_results, key=lambda x: x.quality_score)[:5]]

    return VisualQaReport(
        pdf_path=str(src.resolve()),
        overlay_pdf_path=str(out.resolve()) if out.exists() else "",
        pages_analyzed=len(page_results),
        avg_quality_score=avg_score,
        avg_ink_coverage_pct=avg_cov,
        total_missed_regions=total_missed,
        worst_pages=worst,
        pages=page_results,
    )


def _extract_canonical_reading_order_text(page: pymupdf.Page) -> str:
    """Extract text from a vector PDF page sorted into canonical visual reading order (XY-Cut).

    Many publisher PDFs (e.g. Adobe InDesign exports like WotC Basic Rules) store text streams
    in arbitrary layer order (footer first, then right column, then left column). Sorting the
    ground-truth line boxes with XY-Cut produces the true human reading order for fair Ctrl+A
    comparison against flip2pdf's emitted PDF stream.
    """
    lines: list[OcrLine] = []
    data = page.get_text("dict")
    for blk in data.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            spans = ln.get("spans", [])
            txt = "".join(sp.get("text", "") for sp in spans).strip()
            if not txt:
                continue
            x0, y0, x1, y1 = ln.get("bbox", (0.0, 0.0, 0.0, 0.0))
            lines.append(
                OcrLine(
                    text=txt,
                    x=float(x0),
                    y=float(y0),
                    w=max(1.0, float(x1 - x0)),
                    h=max(1.0, float(y1 - y0)),
                )
            )
    if not lines:
        return page.get_text("text")
    ordered = sort_reading_order(lines, float(page.rect.width), float(page.rect.height))
    return "\n".join(ln.text for ln in ordered)


def _compute_text_accuracy(gt_text: str, ocr_text: str) -> tuple[float, float, float, float]:
    """
    Compute (char_accuracy_pct, word_accuracy_pct, bag_of_words_recall_pct, reading_order_pct)
    between normalized ground-truth text and OCR output text.
    """
    gt_norm = _normalize_text(gt_text)
    ocr_norm = _normalize_text(ocr_text)

    if not gt_norm:
        return (100.0, 100.0, 100.0, 100.0) if not ocr_norm else (0.0, 0.0, 0.0, 0.0)

    # Character-level similarity (fast approximation of 1 - CER via SequenceMatcher ratio)
    char_ratio = difflib.SequenceMatcher(
        None, gt_norm.lower(), ocr_norm.lower(), autojunk=False
    ).ratio()

    gt_words = re.findall(r"[a-zà-öø-ÿ0-9']+", gt_norm.lower())
    ocr_words = re.findall(r"[a-zà-öø-ÿ0-9']+", ocr_norm.lower())

    if not gt_words:
        return round(char_ratio * 100.0, 2), 100.0, 100.0, round(char_ratio * 100.0, 2)

    # Word-level sequence similarity (captures BOTH spelling accuracy AND 2-column reading order!)
    word_seq_ratio = difflib.SequenceMatcher(None, gt_words, ocr_words, autojunk=False).ratio()

    # Bag-of-words recall (independent of reading order, isolates pure OCR recognition vs column sorting)
    gt_counts: dict[str, int] = {}
    for w in gt_words:
        gt_counts[w] = gt_counts.get(w, 0) + 1
    ocr_counts: dict[str, int] = {}
    for w in ocr_words:
        ocr_counts[w] = ocr_counts.get(w, 0) + 1

    matched_bag = sum(min(cnt, ocr_counts.get(w, 0)) for w, cnt in gt_counts.items())
    bow_recall = matched_bag / float(len(gt_words))

    return (
        round(char_ratio * 100.0, 2),
        round(word_seq_ratio * 100.0, 2),
        round(bow_recall * 100.0, 2),
        round(word_seq_ratio * 100.0, 2),
    )


def benchmark_against_ground_truth(
    ground_truth_pdf: str | Path,
    page_spec: str | None = "1-10",
    dpi: int = 180,
    ocr_engine: str = "auto",
    ocr_lang: str = "auto",
    overlay_output: str | Path | None = None,
    ocr_pdf_output: str | Path | None = None,
) -> BenchmarkReport:
    """
    End-to-end accuracy benchmark against a vector ground-truth PDF (e.g. official WotC Basic Rules):
      1. Extracts true vector text from selected pages of the ground-truth PDF.
      2. Rasterizes those pages to clean PNGs (stripping all text).
      3. Runs flip2pdf's full OCR + column layout + PDF builder pipeline on those images.
      4. Measures Char Accuracy %, Word Accuracy %, Word Recall %, and Reading Order % per page.
      5. Optionally emits a permanent Ctrl+A Visual QA overlay PDF for human inspection.
    """
    gt_path = Path(ground_truth_pdf)
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground truth PDF not found: {gt_path}")

    t0 = time.perf_counter()
    gt_doc = pymupdf.open(gt_path)
    target_indices = parse_page_range(page_spec, gt_doc.page_count)
    if not target_indices:
        gt_doc.close()
        raise ValueError(f"No valid pages selected for spec '{page_spec}' in {gt_path}")

    gt_texts: list[tuple[int, str]] = []
    with tempfile.TemporaryDirectory(prefix="flip2pdf_bench_") as tmp:
        tmp_dir = Path(tmp)
        img_dir = tmp_dir / "pages"
        img_dir.mkdir(parents=True, exist_ok=True)

        zoom = dpi / 72.0
        mat = pymupdf.Matrix(zoom, zoom)
        for seq_idx, p_idx in enumerate(target_indices, start=1):
            page = gt_doc[p_idx]
            gt_texts.append((p_idx + 1, _extract_canonical_reading_order_text(page)))
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(str(img_dir / f"{seq_idx:04d}.png"))
        gt_doc.close()

        out_pdf = Path(ocr_pdf_output) if ocr_pdf_output else (tmp_dir / "bench_ocr.pdf")
        cfg = BuildConfig(
            quality=92,
            ocr_engine=ocr_engine,
            ocr_lang=ocr_lang,
            use_reference_text=False,
        )
        run_build(str(img_dir), out_pdf, cfg)

        # Read back generated selectable text from our built PDF
        ocr_doc = pymupdf.open(out_pdf)
        page_metrics: list[BenchmarkPageResult] = []
        try:
            for seq_idx, (orig_page_num, gt_txt) in enumerate(gt_texts):
                ocr_txt = ocr_doc[seq_idx].get_text("text")
                c_acc, w_acc, bow_rec, r_ord = _compute_text_accuracy(gt_txt, ocr_txt)
                gt_n = _normalize_text(gt_txt)
                ocr_n = _normalize_text(ocr_txt)
                page_metrics.append(
                    BenchmarkPageResult(
                        page_num=orig_page_num,
                        gt_chars=len(gt_n),
                        ocr_chars=len(ocr_n),
                        gt_words=len(gt_n.split()),
                        ocr_words=len(ocr_n.split()),
                        char_accuracy_pct=c_acc,
                        word_accuracy_pct=w_acc,
                        bag_of_words_recall_pct=bow_rec,
                        reading_order_pct=r_ord,
                    )
                )
        finally:
            ocr_doc.close()

        overlay_path_str = ""
        if overlay_output:
            qa_rep = generate_visual_qa_pdf(out_pdf, overlay_output)
            overlay_path_str = qa_rep.overlay_pdf_path

    elapsed = round(time.perf_counter() - t0, 2)
    text_pages = [p for p in page_metrics if p.gt_chars >= 50] or page_metrics

    return BenchmarkReport(
        ground_truth_pdf=str(gt_path.resolve()),
        ocr_pdf_path=str(Path(ocr_pdf_output).resolve()) if ocr_pdf_output else "<temp>",
        overlay_pdf_path=overlay_path_str,
        pages_tested=len(page_metrics),
        dpi=dpi,
        ocr_engine=ocr_engine,
        ocr_lang=ocr_lang,
        elapsed_seconds=elapsed,
        avg_char_accuracy_pct=round(
            sum(p.char_accuracy_pct for p in text_pages) / len(text_pages), 2
        ),
        avg_word_accuracy_pct=round(
            sum(p.word_accuracy_pct for p in text_pages) / len(text_pages), 2
        ),
        avg_word_recall_pct=round(
            sum(p.bag_of_words_recall_pct for p in text_pages) / len(text_pages), 2
        ),
        avg_reading_order_pct=round(
            sum(p.reading_order_pct for p in text_pages) / len(text_pages), 2
        ),
        pages=page_metrics,
    )


AUDIT_SCHEMA_VERSION = 2


@dataclass(slots=True)
class FullPageAudit:
    """Complete per-page audit record for Tab 11 and persistent history."""

    page_num: int
    width_px: int
    height_px: int
    chars: int
    words: int
    ocr_lines: int
    is_full_page_scan: bool
    clean_word_ratio_pct: float
    ink_coverage_pct: float
    missed_text_regions: int
    quality_score: float
    page_status: str
    pct_vs_book_avg: float = 0.0
    notes: str = ""


@dataclass(slots=True)
class FullPdfAudit:
    """Complete per-file audit record for Tab 10 and persistent history."""

    schema_version: int
    pdf_path: str
    size_mb: float
    page_count: int
    has_toc: bool
    pdf_type: str
    ocr_status: str
    pages_with_text: int
    full_page_scan_pages: int
    total_chars: int
    total_words: int
    avg_chars_per_page: float
    avg_words_per_page: float
    min_width_px: int
    avg_width_px: int
    clean_word_ratio_pct: float
    avg_ink_coverage_pct: float
    ocr_health_pct: float
    flagged_pages_count: int
    flagged_pages: list[int]
    detected_language: str
    sample_text: str
    elapsed_seconds: float
    pages: list[FullPageAudit] = field(default_factory=list)


def _detect_language_hint(text: str) -> str:
    """Quick heuristic to distinguish PT-BR vs EN from extracted sample text."""
    low = " " + re.sub(r"[^a-zà-öø-ÿ]+", " ", text.lower()) + " "
    pt_hits = sum(
        low.count(w)
        for w in (
            " que ",
            " para ",
            " com ",
            " uma ",
            " dos ",
            " das ",
            " não ",
            " você ",
            " nível ",
            " personagem ",
            " aventura ",
            " capítulo ",
        )
    )
    en_hits = sum(
        low.count(w)
        for w in (
            " the ",
            " and ",
            " with ",
            " that ",
            " from ",
            " your ",
            " level ",
            " character ",
            " adventure ",
            " chapter ",
            " damage ",
            " dungeon ",
        )
    )
    if pt_hits == 0 and en_hits == 0:
        return "Unknown"
    return "PT-BR" if pt_hits > en_hits else "EN"


def _page_image_info(page: pymupdf.Page) -> tuple[int, int, bool]:
    """Return (max_img_width_px, max_img_height_px, is_full_page_scan)."""
    max_w, max_h = 0, 0
    full_scan = False
    p_w, p_h = float(page.rect.width or 1.0), float(page.rect.height or 1.0)
    for info in page.get_image_info(xrefs=False):
        w = int(info.get("width", 0) or 0)
        h = int(info.get("height", 0) or 0)
        if w * h > max_w * max_h:
            max_w, max_h = w, h
        bbox = info.get("bbox")
        if bbox and len(bbox) == 4:
            bw = abs(float(bbox[2]) - float(bbox[0]))
            bh = abs(float(bbox[3]) - float(bbox[1]))
            if bw >= p_w * 0.82 and bh >= p_h * 0.82 and w >= 400 and h >= 400:
                full_scan = True
    return max_w, max_h, full_scan


def audit_pdf_full(
    pdf_path: str | Path,
    run_visual_ink_on_scans: bool = True,
    render_scale: float = 1.15,
) -> FullPdfAudit:
    """
    Complete, deterministic audit of every page in a PDF:
      - Tier 1 (all pages, instant): chars, words, lines, resolution, TOC, scan detection, clean-word ratio.
      - Tier 2 (Scanned+OCR pages only, when run_visual_ink_on_scans=True): OpenCV ink coverage & missed regions.
      - Skips OpenCV on Native Vector PDFs (100% digital text) and Image-Only PDFs (0% OCR) for max speed.
    """
    src = Path(pdf_path)
    t0 = time.perf_counter()
    size_mb = round(src.stat().st_size / (1024 * 1024), 2)
    doc = pymupdf.open(src)
    try:
        page_count = doc.page_count
        has_toc = len(doc.get_toc()) > 0
        raw_pages: list[FullPageAudit] = []
        sample_chunks: list[str] = []

        # Pass 1: fast vector/text + image scan across 100% of pages
        scan_count = 0
        text_pages_count = 0
        for idx in range(page_count):
            page = doc[idx]
            txt = page.get_text("text").strip()
            chars = len(txt)
            words_raw = page.get_text("words")
            word_strs = [w[4] for w in words_raw]
            words_n = len(word_strs)
            ocr_lines = len([ln for ln in txt.splitlines() if ln.strip()])
            w_px, h_px, is_scan = _page_image_info(page)
            if is_scan:
                scan_count += 1
            if words_n >= 10:
                text_pages_count += 1
            if len(sample_chunks) < 8 and chars >= 120:
                sample_chunks.append(txt[:600])
            clean_pct = _clean_word_ratio(word_strs)

            raw_pages.append(
                FullPageAudit(
                    page_num=idx + 1,
                    width_px=w_px,
                    height_px=h_px,
                    chars=chars,
                    words=words_n,
                    ocr_lines=ocr_lines,
                    is_full_page_scan=is_scan,
                    clean_word_ratio_pct=clean_pct,
                    ink_coverage_pct=100.0 if (not is_scan and words_n > 0) else 0.0,
                    missed_text_regions=0,
                    quality_score=100.0,
                    page_status="Verified OK",
                )
            )

        # Classify overall PDF type
        text_ratio = text_pages_count / max(1, page_count)
        scan_ratio = scan_count / max(1, page_count)
        widths = [p.width_px for p in raw_pages if p.width_px > 0]
        min_w = min(widths) if widths else 0
        avg_w = int(round(sum(widths) / len(widths))) if widths else 0

        if text_pages_count == 0 or (
            text_ratio < 0.15 and sum(p.words for p in raw_pages) < page_count * 15
        ):
            ocr_status = "No - Image Only"
            pdf_type = "Scanned (No OCR)"
        elif scan_ratio >= 0.45:
            ocr_status = "Yes - Selectable Text" if text_ratio >= 0.70 else "Partial"
            pdf_type = "High-Res Scan (OCR)" if avg_w >= 1200 else "Standard Scan (OCR)"
        else:
            ocr_status = "Yes - Selectable Text" if text_ratio >= 0.65 else "Partial"
            pdf_type = "Official PDF (Digital)"

        # Pass 2: OpenCV ink coverage ONLY on Scanned+OCR pages (never wastes CPU on Digital Vector or Image-Only)
        is_scanned_with_ocr = (
            ocr_status != "No - Image Only" and pdf_type != "Official PDF (Digital)"
        )
        if run_visual_ink_on_scans and is_scanned_with_ocr:
            for idx, p_rec in enumerate(raw_pages):
                if not p_rec.is_full_page_scan:
                    p_rec.ink_coverage_pct = 100.0 if p_rec.words > 0 else 0.0
                    continue
                page = doc[idx]
                words_raw = page.get_text("words")
                word_rects = [pymupdf.Rect(w[0], w[1], w[2], w[3]) for w in words_raw]
                ink_cov, missed = _detect_missed_text_regions(
                    page, word_rects, render_scale=render_scale
                )
                p_rec.ink_coverage_pct = ink_cov
                p_rec.missed_text_regions = len(missed)
    finally:
        doc.close()

    total_chars = sum(p.chars for p in raw_pages)
    total_words = sum(p.words for p in raw_pages)
    avg_chars = round(total_chars / max(1, page_count), 1)
    avg_words = round(total_words / max(1, page_count), 1)
    # Book average across non-cover pages for % vs Book Avg
    body_chars = [p.chars for p in raw_pages if p.chars >= 200]
    ref_avg_chars = (sum(body_chars) / len(body_chars)) if body_chars else max(1.0, avg_chars)

    flagged_pages: list[int] = []
    for p in raw_pages:
        p.pct_vs_book_avg = round((p.chars / max(1.0, ref_avg_chars)) * 100.0, 1)
        if ocr_status == "No - Image Only":
            p.quality_score = 0.0
            p.page_status = "No OCR"
            p.notes = "Image-only page (0 selectable text)"
            flagged_pages.append(p.page_num)
            continue

        if p.chars < 60 and p.missed_text_regions <= 2:
            p.page_status = "Cover / Map"
            p.quality_score = 100.0
            continue

        if p.is_full_page_scan and run_visual_ink_on_scans and pdf_type != "Official PDF (Digital)":
            missed_pen = min(35.0, p.missed_text_regions * 3.5)
            p.quality_score = max(
                0.0,
                min(
                    100.0,
                    round(
                        0.55 * p.ink_coverage_pct + 0.45 * p.clean_word_ratio_pct - missed_pen, 1
                    ),
                ),
            )
        else:
            p.quality_score = round(p.clean_word_ratio_pct, 1)

        if p.quality_score >= 82.0 and p.chars >= 150:
            p.page_status = "Verified OK"
        elif p.quality_score >= 55.0:
            p.page_status = "Partial / Low Text"
            p.notes = f"Score {p.quality_score}% | Clean {p.clean_word_ratio_pct}% | Ink {p.ink_coverage_pct}% | Missed {p.missed_text_regions}"
            flagged_pages.append(p.page_num)
        else:
            p.page_status = "Issue"
            p.notes = f"Score {p.quality_score}% | Clean {p.clean_word_ratio_pct}% | Ink {p.ink_coverage_pct}% | Missed {p.missed_text_regions}"
            flagged_pages.append(p.page_num)

    scored_pages = [p for p in raw_pages if p.page_status != "Cover / Map"] or raw_pages
    avg_clean = round(sum(p.clean_word_ratio_pct for p in scored_pages) / len(scored_pages), 1)
    avg_ink = round(sum(p.ink_coverage_pct for p in scored_pages) / len(scored_pages), 1)
    ocr_health = round(sum(p.quality_score for p in scored_pages) / len(scored_pages), 1)
    sample_text = "\n---\n".join(sample_chunks)[:1500]
    lang = _detect_language_hint(sample_text)

    return FullPdfAudit(
        schema_version=AUDIT_SCHEMA_VERSION,
        pdf_path=str(src),
        size_mb=size_mb,
        page_count=page_count,
        has_toc=has_toc,
        pdf_type=pdf_type,
        ocr_status=ocr_status,
        pages_with_text=text_pages_count,
        full_page_scan_pages=scan_count,
        total_chars=total_chars,
        total_words=total_words,
        avg_chars_per_page=avg_chars,
        avg_words_per_page=avg_words,
        min_width_px=min_w,
        avg_width_px=avg_w,
        clean_word_ratio_pct=avg_clean,
        avg_ink_coverage_pct=avg_ink,
        ocr_health_pct=ocr_health,
        flagged_pages_count=len(flagged_pages),
        flagged_pages=flagged_pages,
        detected_language=lang,
        sample_text=sample_text,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
        pages=raw_pages,
    )
