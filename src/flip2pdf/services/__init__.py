"""Pure domain services for page classification, IoS spatial merging, and layout ordering."""

from flip2pdf.services.layout_ordering import order_lines_xy_cut, order_regions_and_lines
from flip2pdf.services.page_classifier import PageTextSignals, classify_page
from flip2pdf.services.spatial_merger import (
    compute_dbnet_box_recall,
    compute_ios_matrix,
    merge_words_by_provenance,
)

__all__ = [
    "PageTextSignals",
    "classify_page",
    "compute_dbnet_box_recall",
    "compute_ios_matrix",
    "merge_words_by_provenance",
    "order_lines_xy_cut",
    "order_regions_and_lines",
]
