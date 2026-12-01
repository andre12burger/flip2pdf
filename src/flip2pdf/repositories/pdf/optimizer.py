"""Lossless PDF structural optimizer: SHA-256 XObject dedup, linearization, and TOC."""

from __future__ import annotations

import asyncio
import hashlib
import io
from pathlib import Path
from typing import Any

import pikepdf
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from flip2pdf.domain.ir import DocumentIR, RegionKind


class OptimizeOptions(BaseModel):
    """Configuration options controlling lossless optimization and opt-in image compression."""

    model_config = ConfigDict(frozen=True)

    deduplicate_images: bool = True
    linearize: bool = True
    generate_toc: bool = False
    compress_images: bool = False
    max_image_dpi: int = Field(default=300, ge=72, le=1200)
    jpeg_quality: int = Field(default=88, ge=40, le=100)


class OptimizeReport(BaseModel):
    """Summary returned after optimizing a PDF file."""

    model_config = ConfigDict(frozen=True)

    output_path: str
    before_size_kb: float = Field(..., ge=0.0)
    after_size_kb: float = Field(..., ge=0.0)
    saved_kb: float
    duplicate_images_deduped: int = Field(..., ge=0)
    toc_entries_added: int = Field(..., ge=0)
    toc_preserved: bool
    images_recompressed: int = Field(..., ge=0)
    linearized: bool


def _image_dedup_key(obj: pikepdf.Stream) -> tuple[Any, ...]:
    raw_sha = hashlib.sha256(bytes(obj.read_raw_bytes())).hexdigest()
    smask = obj.get("/SMask", None)
    smask_sha = (
        hashlib.sha256(bytes(smask.read_raw_bytes())).hexdigest()
        if isinstance(smask, pikepdf.Stream)
        else ""
    )
    return (
        raw_sha,
        int(obj.get("/Width", 0)),
        int(obj.get("/Height", 0)),
        str(obj.get("/ColorSpace", "")),
        int(obj.get("/BitsPerComponent", 0)),
        str(obj.get("/Filter", "")),
        smask_sha,
    )


def _dedup_resources_images(
    resources: Any,
    canonical_by_key: dict[tuple[Any, ...], pikepdf.Stream],
    visited_forms: set[tuple[int, int]],
) -> int:
    if not isinstance(resources, pikepdf.Dictionary) or "/XObject" not in resources:
        return 0
    xobjs = resources["/XObject"]
    if not isinstance(xobjs, pikepdf.Dictionary):
        return 0

    dedup_count = 0
    for name in list(xobjs.keys()):
        obj = xobjs[name]
        if not isinstance(obj, pikepdf.Stream):
            continue
        subtype = str(obj.get("/Subtype", ""))
        if subtype == "/Image":
            key = _image_dedup_key(obj)
            canonical = canonical_by_key.get(key)
            if canonical is None:
                canonical_by_key[key] = obj
            elif obj.objgen != canonical.objgen:
                xobjs[name] = canonical
                dedup_count += 1
        elif subtype == "/Form":
            if obj.objgen in visited_forms:
                continue
            visited_forms.add(obj.objgen)
            if "/Resources" in obj:
                dedup_count += _dedup_resources_images(
                    obj["/Resources"], canonical_by_key, visited_forms
                )
    return dedup_count


def _maybe_recompress_large_images(
    pdf: pikepdf.Pdf,
    max_image_dpi: int,
    jpeg_quality: int,
) -> int:
    """Opt-in compression targeting only uncompressed or oversized (>max_image_dpi) bitmaps."""
    recompressed = 0
    seen_objgens: set[tuple[int, int]] = set()

    for page in pdf.pages:
        mbox = page.get("/MediaBox", [0, 0, 612, 792])
        page_w_in = max(1.0, (float(mbox[2]) - float(mbox[0])) / 72.0)
        page_h_in = max(1.0, (float(mbox[3]) - float(mbox[1])) / 72.0)

        res = page.get("/Resources", None)
        if not isinstance(res, pikepdf.Dictionary) or "/XObject" not in res:
            continue
        xobjs = res["/XObject"]
        if not isinstance(xobjs, pikepdf.Dictionary):
            continue

        for name in list(xobjs.keys()):
            obj = xobjs[name]
            if not isinstance(obj, pikepdf.Stream) or str(obj.get("/Subtype", "")) != "/Image":
                continue
            if obj.objgen in seen_objgens:
                continue
            seen_objgens.add(obj.objgen)

            # Never recompress existing JPEG unless it exceeds DPI ceiling
            w_px = int(obj.get("/Width", 0))
            h_px = int(obj.get("/Height", 0))
            if w_px <= 0 or h_px <= 0:
                continue
            est_dpi = max(w_px / page_w_in, h_px / page_h_in)
            flt = str(obj.get("/Filter", ""))
            is_jpeg = "DCTDecode" in flt
            if is_jpeg and est_dpi <= max_image_dpi:
                continue
            if not is_jpeg and est_dpi <= max_image_dpi and flt:
                continue

            try:
                pimg = pikepdf.PdfImage(obj).as_pil_image().convert("RGB")
                if est_dpi > max_image_dpi:
                    scale = max_image_dpi / est_dpi
                    new_w = max(1, int(round(pimg.width * scale)))
                    new_h = max(1, int(round(pimg.height * scale)))
                    pimg = pimg.resize((new_w, new_h), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                pimg.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
                obj.write(buf.getvalue(), filter=pikepdf.Name("/DCTDecode"))
                obj["/Width"] = pimg.width
                obj["/Height"] = pimg.height
                obj["/ColorSpace"] = pikepdf.Name("/DeviceRGB")
                obj["/BitsPerComponent"] = 8
                recompressed += 1
            except Exception:
                continue

    return recompressed


def _apply_toc_from_ir(pdf: pikepdf.Pdf, document_ir: DocumentIR) -> tuple[bool, int]:
    """Preserve existing TOC; only generate entries from DocumentIR headings if empty."""
    with pdf.open_outline() as outline:
        if len(outline.root) > 0:
            return True, 0

        added = 0
        for pg in document_ir.pages:
            for reg in sorted(pg.regions, key=lambda r: r.reading_order):
                if reg.kind not in {RegionKind.TITLE, RegionKind.SECTION_HEADING}:
                    continue
                heading = " ".join(ln.text for ln in reg.lines).strip()
                if not heading or len(heading) > 120:
                    continue
                outline.root.append(pikepdf.OutlineItem(heading, pg.page_number - 1))
                added += 1
        return False, added


class PdfOptimizer:
    """Lossless PDF optimizer: XObject dedup, Flate recompression, and Fast Web View."""

    def optimize_sync(
        self,
        src_pdf: Path,
        dst_pdf: Path,
        options: OptimizeOptions | None = None,
        document_ir: DocumentIR | None = None,
    ) -> OptimizeReport:
        """Synchronously optimize src_pdf and write dst_pdf."""
        opts = options or OptimizeOptions()
        dst_pdf.parent.mkdir(parents=True, exist_ok=True)
        before_kb = round(src_pdf.stat().st_size / 1024.0, 2)

        deduped = 0
        toc_preserved = False
        toc_added = 0
        recompressed = 0

        with pikepdf.open(src_pdf) as pdf:
            if opts.deduplicate_images:
                canonical: dict[tuple[Any, ...], pikepdf.Stream] = {}
                visited_forms: set[tuple[int, int]] = set()
                for page in pdf.pages:
                    deduped += _dedup_resources_images(
                        page.get("/Resources", None),
                        canonical,
                        visited_forms,
                    )

            if opts.compress_images:
                recompressed = _maybe_recompress_large_images(
                    pdf,
                    max_image_dpi=opts.max_image_dpi,
                    jpeg_quality=opts.jpeg_quality,
                )

            if opts.generate_toc and document_ir is not None:
                toc_preserved, toc_added = _apply_toc_from_ir(pdf, document_ir)
            else:
                with pdf.open_outline() as outline:
                    toc_preserved = len(outline.root) > 0

            pdf.remove_unreferenced_resources()
            pdf.save(
                str(dst_pdf),
                compress_streams=True,
                object_stream_mode=pikepdf.ObjectStreamMode.generate,
                recompress_flate=True,
                linearize=opts.linearize,
            )

        after_kb = round(dst_pdf.stat().st_size / 1024.0, 2)
        return OptimizeReport(
            output_path=str(dst_pdf.resolve()),
            before_size_kb=before_kb,
            after_size_kb=after_kb,
            saved_kb=round(before_kb - after_kb, 2),
            duplicate_images_deduped=deduped,
            toc_entries_added=toc_added,
            toc_preserved=toc_preserved,
            images_recompressed=recompressed,
            linearized=opts.linearize,
        )

    async def optimize(
        self,
        src_pdf: Path,
        dst_pdf: Path,
        options: OptimizeOptions | None = None,
        document_ir: DocumentIR | None = None,
    ) -> OptimizeReport:
        """Asynchronously optimize a PDF without blocking the event loop."""
        return await asyncio.to_thread(
            self.optimize_sync,
            src_pdf,
            dst_pdf,
            options,
            document_ir,
        )
