"""Producer-consumer pipeline overlapping downloads with in-memory OCR."""

import asyncio
import io
import queue
import threading
import time
from pathlib import Path
from PIL import Image
import httpx

from flip2pdf.adapters import resolve_source
from flip2pdf.models import BuildConfig, BuildReport, PageAsset
from flip2pdf.ocr import create_ocr_backend
from flip2pdf.ocr.correct import correct_with_reference
from flip2pdf.ocr.layout import sort_reading_order
from flip2pdf.ocr.spell_post import correct_ocr_spelling
from flip2pdf.pipeline.fetcher import _fetch_one
from flip2pdf.pdf.builder import PdfBuilder


def _start_producer(
    pages: list[PageAsset],
    out_q: queue.Queue,
    max_concurrency: int,
) -> threading.Thread:
    """Run async HTTP downloads in a background thread, pushing pages into out_q as they arrive."""

    async def _produce() -> None:
        sem = asyncio.Semaphore(max(1, max_concurrency))
        limits = httpx.Limits(
            max_connections=max_concurrency + 2,
            max_keepalive_connections=max_concurrency,
        )
        async with httpx.AsyncClient(
            timeout=30.0,
            follow_redirects=True,
            limits=limits,
            headers={"User-Agent": "Mozilla/5.0"},
        ) as client:

            async def _worker(asset: PageAsset) -> None:
                idx, content, err = await _fetch_one(client, sem, asset)
                out_q.put((idx, content, err))

            await asyncio.gather(*(_worker(p) for p in pages))
        out_q.put(None)

    thread = threading.Thread(target=lambda: asyncio.run(_produce()), daemon=True)
    thread.start()
    return thread


def run_build(
    source: str, output_path: str | Path, config: BuildConfig | None = None
) -> BuildReport:
    """Resolve source, stream-download pages, run OCR + XY-Cut sorting, and write PDF."""
    cfg = config or BuildConfig()
    t0 = time.perf_counter()

    spec = resolve_source(source)
    ocr = create_ocr_backend(cfg.ocr_engine, cfg.ocr_lang)
    ocr_lang = getattr(ocr, "language", "")
    if getattr(ocr, "name", "") == "winrt" and ocr_lang and not ocr_lang.lower().startswith("en"):
        spec.warnings.append(
            f"Windows OCR is using '{ocr_lang}' (en-US not installed); applying offline English spell-correction. "
            "Run 'flip2pdf setup --lang en-US' to install native English OCR."
        )
    builder = PdfBuilder(
        title=spec.title,
        author=spec.author,
        target_width_pt=cfg.target_width_pt,
        quality=cfg.quality,
    )

    out_q: queue.Queue = queue.Queue()
    producer = _start_producer(spec.pages, out_q, cfg.max_concurrency)

    ready: dict[int, tuple[bytes | None, str | None]] = {}
    expected_idx = 1
    total_pages = len(spec.pages)
    failed_pages: list[int] = []
    first_error: str | None = None
    corrected_words = 0

    while expected_idx <= total_pages:
        item = out_q.get()
        if item is None:
            break
        idx, content, err = item
        ready[idx] = (content, err)

        while expected_idx in ready:
            page_bytes, page_err = ready.pop(expected_idx)
            if not page_bytes:
                failed_pages.append(expected_idx)
                if first_error is None and page_err:
                    first_error = page_err
            else:
                with Image.open(io.BytesIO(page_bytes)) as im:
                    w_px, h_px = im.size
                    lines = ocr.recognize(im, target_height=cfg.ocr_target_height)
                    ordered = sort_reading_order(lines, float(w_px), float(h_px))
                    ref = spec.page_texts.get(expected_idx) if cfg.use_reference_text else None
                    if ref:
                        corrected_words += correct_with_reference(ordered, ref)
                    elif cfg.ocr_engine != "none":
                        corrected_words += correct_ocr_spelling(ordered)
                    builder.add_page(im, ordered)
            expected_idx += 1

    producer.join(timeout=5.0)
    if len(failed_pages) == total_pages:
        raise RuntimeError(
            f"All {total_pages} pages failed to download (first error: {first_error})"
        )
    out_file = Path(output_path)
    size_mb = builder.save(out_file)
    elapsed = time.perf_counter() - t0
    ok_pages = max(1, total_pages - len(failed_pages))

    return BuildReport(
        output_path=str(out_file.resolve()),
        adapter=spec.adapter_name,
        total_pages=total_pages,
        failed_pages=failed_pages,
        total_lines=builder.total_lines,
        avg_lines_per_page=round(builder.total_lines / ok_pages, 1),
        elapsed_seconds=round(elapsed, 2),
        size_mb=round(size_mb, 2),
        ocr_language=getattr(ocr, "language", ""),
        reference_text_pages=len(spec.page_texts) if cfg.use_reference_text else 0,
        corrected_words=corrected_words,
        warnings=spec.warnings,
    )
