"""Surgical content-stream text stripper via pikepdf preserving XObjects and graphics."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Any

import pikepdf
from pydantic import BaseModel, ConfigDict

from flip2pdf.domain.exceptions import PdfStripError
from flip2pdf.domain.ir import StripMode

_TEXT_DRAW_OPS = frozenset({"Tj", "TJ", "'", '"'})


class StripResult(BaseModel):
    """Audit summary of a surgical page text-layer strip operation."""

    model_config = ConfigDict(frozen=True)

    tr_counts: dict[int, int]
    effective_mode: StripMode
    form_xobjects_stripped: int
    images_verified_count: int


def collect_image_hashes(
    resources: Any,
    prefix: str = "",
) -> dict[str, str]:
    """Recursively SHA-256 hash all /Image XObject raw streams inside page or Form resources."""
    hashes: dict[str, str] = {}
    if not isinstance(resources, pikepdf.Dictionary) or "/XObject" not in resources:
        return hashes
    xobjs = resources["/XObject"]
    if not isinstance(xobjs, pikepdf.Dictionary):
        return hashes

    for key, obj in xobjs.items():
        if not isinstance(obj, pikepdf.Stream):
            continue
        subtype = str(obj.get("/Subtype", ""))
        if subtype == "/Image":
            hashes[f"{prefix}{key}"] = hashlib.sha256(bytes(obj.read_raw_bytes())).hexdigest()
        elif subtype == "/Form" and "/Resources" in obj:
            hashes.update(collect_image_hashes(obj["/Resources"], prefix=f"{prefix}{key}/"))
    return hashes


def iter_form_xobjects(
    resources: Any,
    visited: set[tuple[int, int]] | None = None,
) -> Iterator[pikepdf.Stream]:
    """Recursively yield nested Form XObject streams with cycle protection via objgen."""
    if not isinstance(resources, pikepdf.Dictionary) or "/XObject" not in resources:
        return
    xobjs = resources["/XObject"]
    if not isinstance(xobjs, pikepdf.Dictionary):
        return

    seen = visited if visited is not None else set()
    for obj in xobjs.values():
        if not isinstance(obj, pikepdf.Stream):
            continue
        obj_key = obj.objgen
        if obj_key != (0, 0):
            if obj_key in seen:
                continue
            seen.add(obj_key)
        if str(obj.get("/Subtype", "")) != "/Form":
            continue
        yield obj
        yield from iter_form_xobjects(obj.get("/Resources", None), seen)


def _count_stream_tr_modes(stream_or_page: Any) -> dict[int, int]:
    """Count text-drawing operators in a single content stream grouped by Tr mode."""
    instructions = pikepdf.parse_content_stream(stream_or_page)
    tr_counts: dict[int, int] = {}
    cur_tr = 0
    in_bt = False
    for item in instructions:
        if isinstance(item, pikepdf.ContentStreamInlineImage):
            continue
        operands = item.operands
        op_s = str(item.operator)
        if op_s == "BT":
            in_bt = True
        elif op_s == "ET":
            in_bt = False
        elif op_s == "Tr" and operands:
            cur_tr = int(operands[0])
        elif in_bt and op_s in _TEXT_DRAW_OPS:
            tr_counts[cur_tr] = tr_counts.get(cur_tr, 0) + 1
    return tr_counts


def inspect_page_tr_modes(stream_or_page: Any) -> dict[int, int]:
    """Count text-drawing operators across a page stream and nested Form XObjects."""
    tr_counts = _count_stream_tr_modes(stream_or_page)
    resources = stream_or_page.get("/Resources", None) if hasattr(stream_or_page, "get") else None
    for form_xobj in iter_form_xobjects(resources):
        for tr_mode, cnt in _count_stream_tr_modes(form_xobj).items():
            tr_counts[tr_mode] = tr_counts.get(tr_mode, 0) + cnt
    return tr_counts


def _strip_content_stream(
    stream_or_page: Any,
    mode: StripMode,
) -> tuple[bytes, dict[int, int]]:
    instructions = pikepdf.parse_content_stream(stream_or_page)
    tr_counts: dict[int, int] = {}
    filtered: list[Any] = []

    cur_tr = 0
    in_bt = False
    bt_buf: list[tuple[Any, pikepdf.Operator]] = []
    bt_has_visible_draw = False
    bt_has_invisible_draw = False

    for item in instructions:
        if isinstance(item, pikepdf.ContentStreamInlineImage):
            if not in_bt:
                filtered.append(item)
            continue
        operands = item.operands
        operator = item.operator
        op_s = str(operator)
        if op_s == "BT":
            in_bt = True
            bt_buf = [(operands, operator)]
            bt_has_visible_draw = False
            bt_has_invisible_draw = False
            continue

        if op_s == "ET" and in_bt:
            bt_buf.append((operands, operator))
            in_bt = False
            if mode == StripMode.ALL_TEXT:
                bt_buf = []
                continue
            if mode == StripMode.INVISIBLE_ONLY:
                if not bt_has_visible_draw:
                    # Purely invisible (3 Tr) or empty text block: drop cleanly
                    bt_buf = []
                    continue
                if not bt_has_invisible_draw:
                    # Purely visible text block: keep untouched
                    filtered.extend(bt_buf)
                    bt_buf = []
                    continue
                # Mixed BT..ET block: filter out only drawing ops executed while Tr == 3
                inner_tr = 0
                for b_ops, b_op in bt_buf:
                    b_op_s = str(b_op)
                    if b_op_s == "Tr" and b_ops:
                        inner_tr = int(b_ops[0])
                    if b_op_s in _TEXT_DRAW_OPS and inner_tr == 3:
                        continue
                    filtered.append((b_ops, b_op))
                bt_buf = []
                continue
            filtered.extend(bt_buf)
            bt_buf = []
            continue

        if op_s == "Tr" and operands:
            cur_tr = int(operands[0])
            if in_bt:
                bt_buf.append((operands, operator))
            else:
                filtered.append((operands, operator))
            continue

        if in_bt:
            if op_s in _TEXT_DRAW_OPS:
                tr_counts[cur_tr] = tr_counts.get(cur_tr, 0) + 1
                if cur_tr == 3:
                    bt_has_invisible_draw = True
                else:
                    bt_has_visible_draw = True
            bt_buf.append((operands, operator))
        else:
            filtered.append((operands, operator))

    # Defensive flush if an unclosed BT block existed
    if bt_buf and mode != StripMode.ALL_TEXT:
        filtered.extend(bt_buf)

    return pikepdf.unparse_content_stream(filtered), tr_counts


def _strip_form_xobjects(
    resources: Any,
    mode: StripMode,
    tr_counts: dict[int, int],
) -> int:
    stripped_forms = 0
    for obj in iter_form_xobjects(resources):
        form_bytes, form_tr = _strip_content_stream(obj, mode)
        if form_tr:
            for k, v in form_tr.items():
                tr_counts[k] = tr_counts.get(k, 0) + v
            obj.write(form_bytes)
            stripped_forms += 1
    return stripped_forms


def strip_page_text(
    pdf: pikepdf.Pdf,
    page: pikepdf.Page,
    mode: StripMode,
) -> StripResult:
    """Surgically strip text operators from a page without altering image XObjects."""
    resources = page.get("/Resources", None)
    before_hashes = collect_image_hashes(resources)

    if mode == StripMode.NONE:
        return StripResult(
            tr_counts=inspect_page_tr_modes(page),
            effective_mode=StripMode.NONE,
            form_xobjects_stripped=0,
            images_verified_count=len(before_hashes),
        )

    try:
        new_stream_bytes, tr_counts = _strip_content_stream(page, mode)
        page["/Contents"] = pdf.make_stream(new_stream_bytes)
        forms_stripped = _strip_form_xobjects(resources, mode, tr_counts)
    except Exception as exc:
        raise PdfStripError(f"Failed to strip page text stream ({mode}): {exc}") from exc

    after_hashes = collect_image_hashes(page.get("/Resources", None))
    if before_hashes != after_hashes:
        raise PdfStripError("Image XObject SHA-256 verification failed after surgical text strip.")

    return StripResult(
        tr_counts=tr_counts,
        effective_mode=mode,
        form_xobjects_stripped=forms_stripped,
        images_verified_count=len(after_hashes),
    )
