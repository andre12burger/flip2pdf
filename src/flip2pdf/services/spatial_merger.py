"""Pure NumPy spatial merging via Intersection-over-Smaller (IoS) and recall scoring."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from flip2pdf.domain.ir import BBox, WordNode


def _boxes_to_array(boxes: Sequence[BBox]) -> NDArray[np.float32]:
    return np.array([[b.x0, b.y0, b.x1, b.y1] for b in boxes], dtype=np.float32)


def compute_ios_matrix(
    boxes_a: Sequence[BBox],
    boxes_b: Sequence[BBox],
) -> NDArray[np.float32]:
    """Compute pairwise Intersection-over-Smaller (IoS) matrix in vectorized NumPy."""
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    arr_a = _boxes_to_array(boxes_a)
    arr_b = _boxes_to_array(boxes_b)

    ix0 = np.maximum(arr_a[:, None, 0], arr_b[None, :, 0])
    iy0 = np.maximum(arr_a[:, None, 1], arr_b[None, :, 1])
    ix1 = np.minimum(arr_a[:, None, 2], arr_b[None, :, 2])
    iy1 = np.minimum(arr_a[:, None, 3], arr_b[None, :, 3])

    inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
    area_a = np.maximum(1.0, (arr_a[:, 2] - arr_a[:, 0]) * (arr_a[:, 3] - arr_a[:, 1]))
    area_b = np.maximum(1.0, (arr_b[:, 2] - arr_b[:, 0]) * (arr_b[:, 3] - arr_b[:, 1]))
    smaller = np.minimum(area_a[:, None], area_b[None, :])
    result: NDArray[np.float32] = (inter / smaller).astype(np.float32)
    return result


def compute_dbnet_box_recall(
    dbnet_boxes: Sequence[BBox],
    words: Sequence[WordNode],
    coverage_threshold: float = 0.35,
) -> tuple[float, tuple[int, ...]]:
    """Compute DBNet box-level recall (%) and indices of uncovered DBNet regions."""
    if not dbnet_boxes:
        return 100.0, ()
    if not words:
        return 0.0, tuple(range(len(dbnet_boxes)))

    arr_d = _boxes_to_array(dbnet_boxes)
    arr_w = _boxes_to_array([w.bbox for w in words])

    ix0 = np.maximum(arr_d[:, None, 0], arr_w[None, :, 0])
    iy0 = np.maximum(arr_d[:, None, 1], arr_w[None, :, 1])
    ix1 = np.minimum(arr_d[:, None, 2], arr_w[None, :, 2])
    iy1 = np.minimum(arr_d[:, None, 3], arr_w[None, :, 3])
    inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)

    area_d = np.maximum(1.0, (arr_d[:, 2] - arr_d[:, 0]) * (arr_d[:, 3] - arr_d[:, 1]))
    cov_ratio = np.minimum(1.0, inter.sum(axis=1) / area_d)

    uncovered = tuple(
        int(idx) for idx, ratio in enumerate(cov_ratio) if float(ratio) < coverage_threshold
    )
    covered_count = len(dbnet_boxes) - len(uncovered)
    recall_pct = round((covered_count / float(len(dbnet_boxes))) * 100.0, 2)
    return recall_pct, uncovered


def merge_words_by_provenance(
    native_words: Sequence[WordNode],
    pass1_words: Sequence[WordNode],
    rescue_words: Sequence[WordNode],
    ios_dedup_threshold: float = 0.50,
    native_ios_dedup_threshold: float | None = None,
) -> tuple[WordNode, ...]:
    """Merge word streams under strict precedence: NATIVE_VECTOR > OCR_PASS1 > OCR_RESCUE."""
    accepted: list[WordNode] = list(native_words)
    native_count = len(accepted)
    native_thresh = (
        ios_dedup_threshold if native_ios_dedup_threshold is None else native_ios_dedup_threshold
    )

    for candidates in (pass1_words, rescue_words):
        if not candidates:
            continue
        if not accepted:
            accepted.extend(candidates)
            continue

        ios = compute_ios_matrix([c.bbox for c in candidates], [a.bbox for a in accepted])
        for row_idx, cand in enumerate(candidates):
            row = ios[row_idx]
            if native_count > 0 and float(row[:native_count].max()) > native_thresh:
                continue
            if float(row.max()) <= ios_dedup_threshold:
                accepted.append(cand)

    return tuple(accepted)
