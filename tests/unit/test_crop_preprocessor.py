"""Offline unit tests for Rescue Pass OpenCV crop preprocessing."""

from __future__ import annotations

import numpy as np

from flip2pdf.domain.ir import BBox
from flip2pdf.repositories.ocr.crop_preprocessor import preprocess_rescue_crop


def test_dark_banner_auto_inverts_and_upscales() -> None:
    """Dark background with light text must set inverted=True and scale >= min_height_px."""
    img = np.full((120, 300, 3), 25, dtype=np.uint8)
    # White text stroke inside dark box
    img[50:68, 40:180] = 240
    bbox = BBox(x0=35, y0=48, x1=185, y1=70)  # height 22 -> upscaled >= 56

    crop_rgb, meta = preprocess_rescue_crop(img, bbox, min_height_px=56)
    assert meta.inverted is True
    assert meta.height >= 56
    assert crop_rgb.ndim == 3 and crop_rgb.shape[2] == 3

    # After inverting dark banner, outer border should be bright (~255) and text stroke dark
    assert float(np.median(crop_rgb[0, :, 0])) > 180.0
    mapped = meta.map_to_page(0.0, 0.0, float(meta.width), float(meta.height))
    assert abs(mapped.x0 - meta.crop_x0) < 1.0
    assert abs(mapped.y0 - meta.crop_y0) < 1.0


def test_light_parchment_background_not_inverted_and_normalized() -> None:
    """Light textured background must keep inverted=False and normalize shading."""
    rng = np.random.default_rng(42)
    # Parchment noise centered around 215 with dark text band
    img = rng.integers(195, 235, size=(160, 320, 3), dtype=np.uint8)
    img[70:85, 60:220] = 30
    bbox = BBox(x0=60, y0=68, x1=220, y1=88)

    crop_rgb, meta = preprocess_rescue_crop(img, bbox, min_height_px=56)
    assert meta.inverted is False
    assert meta.height >= 56
    assert float(np.median(crop_rgb[1, :, 0])) > 180.0
