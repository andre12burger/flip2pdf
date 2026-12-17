"""On-demand PDF & DocumentIR visual review and HITL curation service.

Renders pages strictly in memory on request (zero temporary PNG clutter on disk)
and supports both processed PDFs (paired with .ir.json / .ir.json.gz) and raw
unprocessed PDFs (falling back to PyMuPDF native text/character geometry).
"""

from __future__ import annotations

import gzip
import json
import os
import tempfile
import threading
from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import pymupdf

from flip2pdf.domain.ir import DocumentIR, PageClass

_PM: Any = pymupdf
_VALID_STATUSES = frozenset({"pending", "approved", "flagged", "rejected"})
_REPAIRED_CLASSES = frozenset(
    {
        PageClass.OCR_BROKEN.value,
        PageClass.HYBRID_GAPS.value,
        PageClass.IMAGE_ONLY.value,
    }
)


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _find_ir_sidecar(pdf_path: Path) -> Path | None:
    stem = pdf_path.with_suffix("")
    for suffix in (".ir.json.gz", ".ir.json"):
        candidate = Path(f"{stem}{suffix}")
        if candidate.is_file():
            return candidate
    return None


def _load_document_ir(ir_path: Path) -> DocumentIR:
    raw = ir_path.read_bytes()
    if ir_path.name.lower().endswith(".gz"):
        raw = gzip.decompress(raw)
    return DocumentIR.model_validate_json(raw.decode("utf-8"))


class ReviewWorkspaceService:
    """Thread-safe workspace indexer, on-demand renderer, and HITL state store."""

    def __init__(
        self,
        root_path: Path,
        *,
        compare_dir: Path | None = None,
        state_path: Path | None = None,
        ir_cache_size: int = 4,
    ) -> None:
        resolved = root_path.resolve()
        if resolved.is_file():
            self._single_file: Path | None = resolved
            self._root_dir = resolved.parent
        elif resolved.is_dir():
            self._single_file = None
            self._root_dir = resolved
        else:
            raise FileNotFoundError(f"Review path does not exist: {root_path}")

        self._compare_dir = compare_dir.resolve() if compare_dir else None
        self._state_path = (
            state_path.resolve() if state_path else self._root_dir / "review_state.json"
        )
        self._ir_cache_size = max(1, ir_cache_size)
        self._ir_cache: OrderedDict[Path, tuple[float, DocumentIR]] = OrderedDict()
        self._lock = threading.RLock()

    @property
    def root_dir(self) -> Path:
        """Return resolved workspace root directory."""
        return self._root_dir

    @property
    def compare_dir(self) -> Path | None:
        """Return optional comparison directory for original PDFs."""
        return self._compare_dir

    @property
    def state_path(self) -> Path:
        """Return path to the persisted HITL review JSON file."""
        return self._state_path

    def _load_state(self) -> dict[str, dict[str, Any]]:
        if not self._state_path.is_file():
            return {}
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        items = raw.get("items", {}) if isinstance(raw, dict) else {}
        return {str(k): dict(v) for k, v in items.items() if isinstance(v, dict)}

    def _save_state_atomic(self, items: dict[str, dict[str, Any]]) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "root_dir": str(self._root_dir),
            "updated_at": _utc_now_iso(),
            "items": items,
        }
        data = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self._state_path.parent),
            prefix=".review_state_",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.replace(tmp_path, self._state_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def _resolve_safe_pdf(self, rel_path: str, *, source: str = "primary") -> Path:
        clean = rel_path.strip().lstrip("/\\")
        if not clean:
            raise ValueError("Empty document path.")
        posix = PurePosixPath(clean.replace("\\", "/"))
        if any(part in ("..", "") for part in posix.parts):
            raise ValueError(f"Invalid document path: {rel_path!r}")

        base = self._compare_dir if source == "compare" else self._root_dir
        if base is None:
            raise FileNotFoundError("Compare directory is not configured.")

        candidates = [
            base.joinpath(*posix.parts),
            base.joinpath(*(p.replace(":", " ") for p in posix.parts)),
        ]
        for cand in candidates:
            resolved = cand.resolve()
            if not resolved.is_relative_to(base):
                raise ValueError(f"Path escapes workspace root: {rel_path!r}")
            if resolved.is_file():
                return resolved
        raise FileNotFoundError(f"PDF not found ({source}): {rel_path}")

    def _get_cached_ir(self, ir_path: Path) -> DocumentIR:
        mtime = ir_path.stat().st_mtime
        with self._lock:
            cached = self._ir_cache.get(ir_path)
            if cached is not None and cached[0] == mtime:
                self._ir_cache.move_to_end(ir_path)
                return cached[1]
        doc_ir = _load_document_ir(ir_path)
        with self._lock:
            self._ir_cache[ir_path] = (mtime, doc_ir)
            self._ir_cache.move_to_end(ir_path)
            while len(self._ir_cache) > self._ir_cache_size:
                self._ir_cache.popitem(last=False)
        return doc_ir

    def build_file_tree(self) -> dict[str, Any]:
        """Return nested folder/file tree of PDFs with IR and HITL review status."""
        state = self._load_state()
        pdf_paths = (
            [self._single_file]
            if self._single_file is not None
            else sorted(self._root_dir.rglob("*.pdf"), key=lambda p: p.as_posix().lower())
        )

        root_node: dict[str, Any] = {
            "name": self._root_dir.name or str(self._root_dir),
            "type": "dir",
            "path": "",
            "children": [],
        }
        dir_index: dict[tuple[str, ...], dict[str, Any]] = {(): root_node}
        counts = {"total": 0, "with_ir": 0, "approved": 0, "flagged": 0, "rejected": 0}

        for pdf_path in pdf_paths:
            rel_parts = pdf_path.relative_to(self._root_dir).parts
            rel_posix = PurePosixPath(*rel_parts).as_posix()
            parent_key: tuple[str, ...] = ()
            for seg in rel_parts[:-1]:
                next_key = (*parent_key, seg)
                if next_key not in dir_index:
                    node: dict[str, Any] = {
                        "name": seg,
                        "type": "dir",
                        "path": PurePosixPath(*next_key).as_posix(),
                        "children": [],
                    }
                    dir_index[parent_key]["children"].append(node)
                    dir_index[next_key] = node
                parent_key = next_key

            has_ir = _find_ir_sidecar(pdf_path) is not None
            has_compare = False
            if self._compare_dir is not None:
                try:
                    self._resolve_safe_pdf(rel_posix, source="compare")
                    has_compare = True
                except (FileNotFoundError, ValueError):
                    has_compare = False

            rec = state.get(rel_posix, {})
            status = str(rec.get("status", "pending"))
            if status not in _VALID_STATUSES:
                status = "pending"

            counts["total"] += 1
            if has_ir:
                counts["with_ir"] += 1
            if status in counts:
                counts[status] += 1

            dir_index[parent_key]["children"].append(
                {
                    "name": pdf_path.name,
                    "type": "file",
                    "path": rel_posix,
                    "size_mb": round(pdf_path.stat().st_size / (1024.0 * 1024.0), 2),
                    "has_ir": has_ir,
                    "has_compare": has_compare,
                    "review_status": status,
                    "notes": str(rec.get("notes", "")),
                }
            )

        return {
            "root_dir": str(self._root_dir),
            "compare_dir": str(self._compare_dir) if self._compare_dir else None,
            "counts": counts,
            "tree": root_node,
        }

    def get_document_info(self, rel_path: str) -> dict[str, Any]:
        """Return page count, TOC, HITL state, and per-page IR triage summaries."""
        pdf_path = self._resolve_safe_pdf(rel_path, source="primary")
        ir_path = _find_ir_sidecar(pdf_path)
        has_compare = False
        if self._compare_dir is not None:
            try:
                self._resolve_safe_pdf(rel_path, source="compare")
                has_compare = True
            except (FileNotFoundError, ValueError):
                has_compare = False

        doc = _PM.open(pdf_path)
        try:
            page_count = int(doc.page_count)
            toc = [
                {"level": int(lv), "title": str(title), "page": int(pg)}
                for lv, title, pg in doc.get_toc()[:200]
            ]
        finally:
            doc.close()

        pages_summary: list[dict[str, Any]] = []
        if ir_path is not None:
            doc_ir = self._get_cached_ir(ir_path)
            ir_by_num = {p.page_number: p for p in doc_ir.pages}
            for p_num in range(1, page_count + 1):
                p_doc = ir_by_num.get(p_num)
                if p_doc is None:
                    pages_summary.append(
                        {
                            "page_number": p_num,
                            "classification": "unknown",
                            "strip_mode": "none",
                            "repaired": False,
                            "word_count": 0,
                            "low_conf_count": 0,
                            "region_count": 0,
                            "residual_uncovered_boxes": 0,
                        }
                    )
                    continue
                words = [w for r in p_doc.regions for ln in r.lines for w in ln.words]
                low_conf = sum(1 for w in words if w.confidence is not None and w.confidence < 0.85)
                cls_val = p_doc.classification.value
                pages_summary.append(
                    {
                        "page_number": p_num,
                        "classification": cls_val,
                        "strip_mode": p_doc.strip_mode.value,
                        "repaired": cls_val in _REPAIRED_CLASSES,
                        "word_count": len(words),
                        "low_conf_count": low_conf,
                        "region_count": len(p_doc.regions),
                        "residual_uncovered_boxes": p_doc.metrics.residual_uncovered_boxes,
                        "clean_word_ratio_pct": p_doc.metrics.clean_word_ratio_pct,
                        "rescue_words_added": p_doc.metrics.rescue_words_added,
                    }
                )
        else:
            for p_num in range(1, page_count + 1):
                pages_summary.append(
                    {
                        "page_number": p_num,
                        "classification": "native_pdf",
                        "strip_mode": "none",
                        "repaired": False,
                        "word_count": None,
                        "low_conf_count": 0,
                        "region_count": 0,
                        "residual_uncovered_boxes": 0,
                    }
                )

        state = self._load_state().get(rel_path, {})
        return {
            "path": rel_path,
            "name": pdf_path.name,
            "page_count": page_count,
            "has_ir": ir_path is not None,
            "has_compare": has_compare,
            "toc": toc,
            "review": {
                "status": str(state.get("status", "pending")),
                "notes": str(state.get("notes", "")),
                "page_flags": dict(state.get("page_flags", {})),
                "updated_at": state.get("updated_at"),
            },
            "pages": pages_summary,
        }

    def _extract_native_page_overlay(
        self,
        pdf_path: Path,
        page_number: int,
        *,
        include_chars: bool,
    ) -> dict[str, Any]:
        doc = _PM.open(pdf_path)
        try:
            if page_number < 1 or page_number > int(doc.page_count):
                raise IndexError(f"Page {page_number} out of range 1..{doc.page_count}")
            page = doc[page_number - 1]
            width_pt = float(page.rect.width)
            height_pt = float(page.rect.height)
            raw_dict = page.get_text("dict")
            raw_words = page.get_text("words")

            regions: list[dict[str, Any]] = []
            lines: list[dict[str, Any]] = []
            words: list[dict[str, Any]] = []
            flow_blocks: list[dict[str, Any]] = []

            for b_idx, block in enumerate(raw_dict.get("blocks", [])):
                if block.get("type") != 0:
                    continue
                bx0, by0, bx1, by1 = (float(v) for v in block["bbox"])
                regions.append(
                    {
                        "region_id": f"native_b{b_idx}",
                        "kind": "body",
                        "reading_order": len(regions),
                        "bbox": {"x0": bx0, "y0": by0, "x1": bx1, "y1": by1},
                    }
                )
                block_lines_txt: list[str] = []
                for ln in block.get("lines", []):
                    lx0, ly0, lx1, ly1 = (float(v) for v in ln["bbox"])
                    ln_txt = "".join(str(sp.get("text", "")) for sp in ln.get("spans", [])).strip()
                    if ln_txt:
                        block_lines_txt.append(ln_txt)
                        lines.append(
                            {
                                "bbox": {"x0": lx0, "y0": ly0, "x1": lx1, "y1": ly1},
                                "text": ln_txt,
                            }
                        )
                if block_lines_txt:
                    flow_blocks.append(
                        {
                            "reading_order": len(flow_blocks),
                            "kind": "body",
                            "text": "\n".join(block_lines_txt),
                        }
                    )

            for w_idx, w in enumerate(raw_words):
                txt = str(w[4]).strip()
                if not txt:
                    continue
                words.append(
                    {
                        "id": f"w{w_idx}",
                        "text": txt,
                        "bbox": {
                            "x0": float(w[0]),
                            "y0": float(w[1]),
                            "x1": float(w[2]),
                            "y1": float(w[3]),
                        },
                        "confidence": None,
                        "provenance": "native_vector",
                        "region_kind": "body",
                        "reading_order": int(w[5]) if len(w) > 5 else 0,
                    }
                )

            chars = self._extract_chars_from_page(page) if include_chars else []
        finally:
            doc.close()

        return {
            "page_number": page_number,
            "width_pt": width_pt,
            "height_pt": height_pt,
            "has_ir": False,
            "classification": "native_pdf",
            "strip_mode": "none",
            "metrics": {},
            "regions": regions,
            "lines": lines,
            "words": words,
            "chars": chars,
            "reading_flow": flow_blocks,
        }

    @staticmethod
    def _extract_chars_from_page(page: Any, max_chars: int = 12000) -> list[dict[str, Any]]:
        chars: list[dict[str, Any]] = []
        raw = page.get_text("rawdict")
        for block in raw.get("blocks", []):
            if block.get("type") != 0:
                continue
            for ln in block.get("lines", []):
                for span in ln.get("spans", []):
                    for ch in span.get("chars", []):
                        c_txt = str(ch.get("c", ""))
                        if not c_txt or c_txt.isspace():
                            continue
                        cx0, cy0, cx1, cy1 = (float(v) for v in ch["bbox"])
                        chars.append(
                            {
                                "c": c_txt,
                                "bbox": {"x0": cx0, "y0": cy0, "x1": cx1, "y1": cy1},
                            }
                        )
                        if len(chars) >= max_chars:
                            return chars
        return chars

    def get_page_overlay(
        self,
        rel_path: str,
        page_number: int,
        *,
        include_chars: bool = False,
        source: str = "primary",
    ) -> dict[str, Any]:
        """Return regions, lines, words, optional chars, and reading flow for one page."""
        pdf_path = self._resolve_safe_pdf(rel_path, source=source)
        ir_path = _find_ir_sidecar(pdf_path) if source == "primary" else None
        if ir_path is None:
            return self._extract_native_page_overlay(
                pdf_path, page_number, include_chars=include_chars
            )

        doc_ir = self._get_cached_ir(ir_path)
        p_doc = next((p for p in doc_ir.pages if p.page_number == page_number), None)
        if p_doc is None:
            return self._extract_native_page_overlay(
                pdf_path, page_number, include_chars=include_chars
            )

        regions: list[dict[str, Any]] = []
        lines: list[dict[str, Any]] = []
        words: list[dict[str, Any]] = []
        flow_blocks: list[dict[str, Any]] = []

        w_counter = 0
        for reg in sorted(p_doc.regions, key=lambda r: r.reading_order):
            regions.append(
                {
                    "region_id": reg.region_id,
                    "kind": reg.kind.value,
                    "reading_order": reg.reading_order,
                    "bbox": reg.bbox.model_dump(),
                }
            )
            reg_lines_txt: list[str] = []
            for ln in reg.lines:
                active_texts = [w.text for w in ln.words if w.suppressed_reason is None]
                ln_txt = " ".join(active_texts).strip()
                if ln_txt:
                    reg_lines_txt.append(ln_txt)
                lines.append({"bbox": ln.bbox.model_dump(), "text": ln_txt})
                for w in ln.words:
                    words.append(
                        {
                            "id": f"w{w_counter}",
                            "text": w.text,
                            "bbox": w.bbox.model_dump(),
                            "quad": [list(pt) for pt in w.quad] if w.quad else None,
                            "confidence": w.confidence,
                            "provenance": w.provenance.value,
                            "suppressed_reason": (
                                w.suppressed_reason.value if w.suppressed_reason else None
                            ),
                            "region_kind": reg.kind.value,
                            "reading_order": reg.reading_order,
                        }
                    )
                    w_counter += 1
            if reg_lines_txt:
                flow_blocks.append(
                    {
                        "reading_order": reg.reading_order,
                        "kind": reg.kind.value,
                        "text": "\n".join(reg_lines_txt),
                        "table_cells": [list(r) for r in reg.table_cells]
                        if reg.table_cells
                        else None,
                    }
                )

        chars: list[dict[str, Any]] = []
        if include_chars:
            doc = _PM.open(pdf_path)
            try:
                if 1 <= page_number <= int(doc.page_count):
                    chars = self._extract_chars_from_page(doc[page_number - 1])
            finally:
                doc.close()

        return {
            "page_number": p_doc.page_number,
            "width_pt": p_doc.width_pt,
            "height_pt": p_doc.height_pt,
            "has_ir": True,
            "classification": p_doc.classification.value,
            "strip_mode": p_doc.strip_mode.value,
            "metrics": p_doc.metrics.model_dump(),
            "regions": regions,
            "lines": lines,
            "words": words,
            "chars": chars,
            "reading_flow": flow_blocks,
        }

    def render_page_png(
        self,
        rel_path: str,
        page_number: int,
        *,
        dpi: int = 144,
        source: str = "primary",
    ) -> bytes:
        """Render a single PDF page to PNG bytes strictly in memory."""
        pdf_path = self._resolve_safe_pdf(rel_path, source=source)
        clamped_dpi = max(72, min(240, int(dpi)))
        doc = _PM.open(pdf_path)
        try:
            if page_number < 1 or page_number > int(doc.page_count):
                raise IndexError(f"Page {page_number} out of range 1..{doc.page_count}")
            page = doc[page_number - 1]
            pix = page.get_pixmap(dpi=clamped_dpi, alpha=False)
            return bytes(pix.tobytes("png"))
        finally:
            doc.close()

    def save_review(
        self,
        rel_path: str,
        status: str,
        *,
        notes: str = "",
        page_flags: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Persist a document-level HITL curation decision atomically."""
        self._resolve_safe_pdf(rel_path, source="primary")
        norm_status = status.strip().lower()
        if norm_status not in _VALID_STATUSES:
            raise ValueError(f"Invalid review status: {status!r}")
        with self._lock:
            items = self._load_state()
            existing = dict(items.get(rel_path, {}))
            merged_flags = dict(existing.get("page_flags", {}))
            if page_flags is not None:
                for k, v in page_flags.items():
                    if v:
                        merged_flags[str(k)] = str(v)
                    else:
                        merged_flags.pop(str(k), None)
            entry = {
                "status": norm_status,
                "notes": notes,
                "page_flags": merged_flags,
                "updated_at": _utc_now_iso(),
            }
            items[rel_path] = entry
            self._save_state_atomic(items)
        return {"path": rel_path, "review": entry}

    def save_word_edit(
        self,
        rel_path: str,
        page_number: int,
        word_id: str,
        *,
        original_text: str,
        corrected_text: str,
    ) -> dict[str, Any]:
        """Persist an inline human word correction in review_state.json."""
        self._resolve_safe_pdf(rel_path, source="primary")
        key = f"{int(page_number)}:{word_id}"
        with self._lock:
            items = self._load_state()
            existing = dict(items.get(rel_path, {"status": "pending", "notes": ""}))
            edits = dict(existing.get("word_edits", {}))
            clean_new = corrected_text.strip()
            if clean_new and clean_new != original_text:
                edits[key] = {
                    "page": int(page_number),
                    "word_id": word_id,
                    "original": original_text,
                    "corrected": clean_new,
                    "updated_at": _utc_now_iso(),
                }
            else:
                edits.pop(key, None)
            existing["word_edits"] = edits
            existing["updated_at"] = _utc_now_iso()
            items[rel_path] = existing
            self._save_state_atomic(items)
        return {"path": rel_path, "edit_key": key, "word_edits": edits}
