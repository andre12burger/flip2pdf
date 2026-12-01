"""Region-first macro reading-order sorting combined with local recursive XY-Cut."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from flip2pdf.domain.ir import BBox, LayoutRegion, LineNode, RegionKind


def _xy_cut_items[T](
    items: Sequence[T],
    get_bbox: Callable[[T], BBox],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> list[T]:
    """Recursively split bounding boxes along horizontal (Y) then vertical (X) whitespace gaps."""
    if len(items) <= 1:
        return list(items)

    sorted_y = sorted(items, key=lambda it: (get_bbox(it).y0, get_bbox(it).x0))
    max_y_gap = 0.0
    split_y_idx = -1
    cur_bottom = get_bbox(sorted_y[0]).y1
    avg_h = sum(max(1.0, get_bbox(it).height) for it in sorted_y) / float(len(sorted_y))

    for i in range(1, len(sorted_y)):
        bb = get_bbox(sorted_y[i])
        gap = bb.y0 - cur_bottom
        if gap > max_y_gap:
            max_y_gap = gap
            split_y_idx = i
        cur_bottom = max(cur_bottom, bb.y1)

    has_y_split = 0 < split_y_idx < len(sorted_y) and max_y_gap > max(8.0, avg_h * 0.8)
    strong_y_split = 0 < split_y_idx < len(sorted_y) and max_y_gap > max(12.0, avg_h * 1.35)

    sorted_x = sorted(items, key=lambda it: (get_bbox(it).x0, get_bbox(it).y0))
    max_x_gap = 0.0
    split_x_idx = -1
    cur_right = get_bbox(sorted_x[0]).x1
    page_w = max(1.0, x1 - x0)

    for i in range(1, len(sorted_x)):
        bb = get_bbox(sorted_x[i])
        gap = bb.x0 - cur_right
        if gap > max_x_gap:
            max_x_gap = gap
            split_x_idx = i
        cur_right = max(cur_right, bb.x1)

    has_x_split = 0 < split_x_idx < len(sorted_x) and max_x_gap > max(18.0, page_w * 0.025)

    if strong_y_split or (has_y_split and not has_x_split):
        top = sorted_y[:split_y_idx]
        bot = sorted_y[split_y_idx:]
        mid_y = (max(get_bbox(it).y1 for it in top) + min(get_bbox(it).y0 for it in bot)) / 2.0
        return _xy_cut_items(top, get_bbox, x0, y0, x1, mid_y) + _xy_cut_items(
            bot, get_bbox, x0, mid_y, x1, y1
        )

    if has_x_split:
        left = sorted_x[:split_x_idx]
        right = sorted_x[split_x_idx:]
        mid_x = (max(get_bbox(it).x1 for it in left) + min(get_bbox(it).x0 for it in right)) / 2.0
        return _xy_cut_items(left, get_bbox, x0, y0, mid_x, y1) + _xy_cut_items(
            right, get_bbox, mid_x, y0, x1, y1
        )

    band_h = max(4.0, avg_h * 0.5)
    return sorted(items, key=lambda it: (round(get_bbox(it).y0 / band_h), get_bbox(it).x0))


def order_lines_xy_cut(lines: Sequence[LineNode], region_bbox: BBox) -> tuple[LineNode, ...]:
    """Order LineNode items within a single layout region using local XY-Cut."""
    if not lines:
        return ()
    ordered = _xy_cut_items(
        lines,
        lambda ln: ln.bbox,
        region_bbox.x0,
        region_bbox.y0,
        region_bbox.x1,
        region_bbox.y1,
    )
    return tuple(ordered)


def order_regions_and_lines(
    regions: Sequence[LayoutRegion],
    page_width: float,
    page_height: float,
) -> tuple[LayoutRegion, ...]:
    """Order LayoutRegions into macro reading tiers and apply local XY-Cut inside each region."""
    if not regions:
        return ()

    headers = sorted(
        (r for r in regions if r.kind == RegionKind.HEADER),
        key=lambda r: (r.bbox.y0, r.bbox.x0),
    )
    titles = sorted(
        (r for r in regions if r.kind == RegionKind.TITLE),
        key=lambda r: (r.bbox.y0, r.bbox.x0),
    )
    primary_kinds = {
        RegionKind.SECTION_HEADING,
        RegionKind.BODY,
        RegionKind.TABLE,
        RegionKind.FIGURE,
        RegionKind.CAPTION,
        RegionKind.UNKNOWN,
    }
    primary_raw = [r for r in regions if r.kind in primary_kinds]
    primary = _xy_cut_items(primary_raw, lambda r: r.bbox, 0.0, 0.0, page_width, page_height)

    sidebars = sorted(
        (r for r in regions if r.kind == RegionKind.SIDEBAR),
        key=lambda r: (r.bbox.y0, r.bbox.x0),
    )
    footers = sorted(
        (r for r in regions if r.kind == RegionKind.FOOTER),
        key=lambda r: (r.bbox.y0, r.bbox.x0),
    )

    macro_ordered = [*headers, *titles, *primary, *sidebars, *footers]
    result: list[LayoutRegion] = []
    for order_idx, reg in enumerate(macro_ordered):
        sorted_lines = order_lines_xy_cut(reg.lines, reg.bbox)
        result.append(
            reg.model_copy(
                update={
                    "reading_order": order_idx,
                    "lines": sorted_lines,
                }
            )
        )
    return tuple(result)
