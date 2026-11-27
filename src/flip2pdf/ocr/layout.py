"""Recursive XY-Cut layout sorting for mixed 1-column, 2-column, and sidebar pages."""

from flip2pdf.models import OcrLine


def _xy_cut_sort(lines: list[OcrLine], x0: float, y0: float, x1: float, y1: float) -> list[OcrLine]:
    """Recursively split bounding boxes by horizontal (Y) then vertical (X) whitespace gaps."""
    if len(lines) <= 1:
        return lines

    # 1. Try horizontal split (Y-bands) first so full-width headers stay above columns
    sorted_y = sorted(lines, key=lambda ln: (ln.y, ln.x))
    max_y_gap = 0.0
    split_y_idx = -1
    cur_bottom = sorted_y[0].y + sorted_y[0].h
    avg_h = sum(ln.h for ln in sorted_y) / len(sorted_y)

    for i in range(1, len(sorted_y)):
        gap = sorted_y[i].y - cur_bottom
        if gap > max_y_gap:
            max_y_gap = gap
            split_y_idx = i
        cur_bottom = max(cur_bottom, sorted_y[i].y + sorted_y[i].h)

    has_y_split = 0 < split_y_idx < len(sorted_y) and max_y_gap > max(8.0, avg_h * 0.8)
    strong_y_split = 0 < split_y_idx < len(sorted_y) and max_y_gap > max(12.0, avg_h * 1.35)

    # 2. Check vertical split (X-columns)
    sorted_x = sorted(lines, key=lambda ln: (ln.x, ln.y))
    max_x_gap = 0.0
    split_x_idx = -1
    cur_right = sorted_x[0].x + sorted_x[0].w
    page_w = max(1.0, x1 - x0)

    for i in range(1, len(sorted_x)):
        gap = sorted_x[i].x - cur_right
        if gap > max_x_gap:
            max_x_gap = gap
            split_x_idx = i
        cur_right = max(cur_right, sorted_x[i].x + sorted_x[i].w)

    has_x_split = 0 < split_x_idx < len(sorted_x) and max_x_gap > max(18.0, page_w * 0.025)

    if strong_y_split or (has_y_split and not has_x_split):
        top = sorted_y[:split_y_idx]
        bot = sorted_y[split_y_idx:]
        mid_y = (max(ln.y + ln.h for ln in top) + min(ln.y for ln in bot)) / 2.0
        return _xy_cut_sort(top, x0, y0, x1, mid_y) + _xy_cut_sort(bot, x0, mid_y, x1, y1)

    if has_x_split:
        left = sorted_x[:split_x_idx]
        right = sorted_x[split_x_idx:]
        mid_x = (max(ln.x + ln.w for ln in left) + min(ln.x for ln in right)) / 2.0
        return _xy_cut_sort(left, x0, y0, mid_x, y1) + _xy_cut_sort(right, mid_x, y0, x1, y1)

    # 3. Base case: sort top-to-bottom, then left-to-right
    return sorted(lines, key=lambda ln: (round(ln.y / max(4.0, avg_h * 0.5)), ln.x))


def sort_reading_order(lines: list[OcrLine], width: float, height: float) -> list[OcrLine]:
    """Order OCR lines into natural reading order using recursive XY-Cut."""
    if not lines:
        return []
    return _xy_cut_sort(lines, 0.0, 0.0, width, height)
