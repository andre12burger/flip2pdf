"""Surgical OpenCV preprocessing for Rescue Pass text crops."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from flip2pdf.domain.ir import BBox


class PreprocessedCrop(BaseModel):
    """Coordinate mapping metadata linking an enhanced crop back to full-page pixels."""

    model_config = ConfigDict(frozen=True)

    crop_x0: int
    crop_y0: int
    crop_x1: int
    crop_y1: int
    scale_x: float
    scale_y: float
    inverted: bool
    width: int
    height: int

    def map_to_page(
        self, local_x0: float, local_y0: float, local_x1: float, local_y1: float
    ) -> BBox:
        """Map bounding box coordinates in processed-crop space back to full-page pixels."""
        return BBox(
            x0=self.crop_x0 + (local_x0 / self.scale_x),
            y0=self.crop_y0 + (local_y0 / self.scale_y),
            x1=self.crop_x0 + (local_x1 / self.scale_x),
            y1=self.crop_y0 + (local_y1 / self.scale_y),
        )

    def map_quad_to_page(
        self, quad: tuple[tuple[float, float], ...] | None
    ) -> tuple[tuple[float, float], ...] | None:
        """Map 4-point polygon coordinates in processed-crop space back to full-page pixels."""
        if quad is None:
            return None
        return tuple(
            (self.crop_x0 + (px / self.scale_x), self.crop_y0 + (py / self.scale_y))
            for px, py in quad
        )


def preprocess_rescue_crop(
    image_rgb: NDArray[np.uint8],
    bbox: BBox,
    margin_ratio: float = 0.20,
    min_height_px: int = 56,
    dark_luminance_threshold: float = 115.0,
) -> tuple[NDArray[np.uint8], PreprocessedCrop]:
    """Crop, pad, adaptively upscale, normalize background, and auto-invert dark banners.

    Args:
        image_rgb: Full page RGB uint8 array of shape (H, W, 3).
        bbox: Target text region in page pixel coordinates.
        margin_ratio: Fractional padding added relative to box height.
        min_height_px: Minimum output height in pixels after adaptive upscaling.
        dark_luminance_threshold: Border median luminance below which colors invert.

    Returns:
        Tuple of (enhanced_rgb_uint8, PreprocessedCrop coordinate mapping).
    """
    h_img, w_img = image_rgb.shape[:2]
    pad_y = max(4, int(round(max(8.0, bbox.height) * margin_ratio)))
    pad_x = max(6, int(round(max(8.0, bbox.height) * (margin_ratio * 1.5))))

    cx0 = max(0, int(np.floor(bbox.x0)) - pad_x)
    cy0 = max(0, int(np.floor(bbox.y0)) - pad_y)
    cx1 = min(w_img, int(np.ceil(bbox.x1)) + pad_x)
    cy1 = min(h_img, int(np.ceil(bbox.y1)) + pad_y)

    if cx1 <= cx0:
        cx1 = min(w_img, cx0 + 2)
        cx0 = max(0, cx1 - 2)
    if cy1 <= cy0:
        cy1 = min(h_img, cy0 + 2)
        cy0 = max(0, cy1 - 2)

    crop = image_rgb[cy0:cy1, cx0:cx1]
    ch, cw = crop.shape[:2]

    scale = max(2.0, float(min_height_px) / max(1.0, float(ch)))
    scale = min(scale, 4.0)
    up_w = max(2, int(round(cw * scale)))
    up_h = max(2, int(round(ch * scale)))
    upscaled = cv2.resize(crop, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_RGB2GRAY)

    # Measure border median luminance to detect dark banners/callouts with light text
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    inverted = float(np.median(border)) < dark_luminance_threshold
    if inverted:
        gray = (255 - gray).astype(np.uint8)

    # Remove parchment / uneven shading via median illumination division
    ksize = min(51, max(15, (min(gray.shape[:2]) // 2) | 1))
    if ksize % 2 == 0:
        ksize += 1
    bg = cv2.medianBlur(gray, ksize)
    bg_safe = np.maximum(bg.astype(np.float32), 1.0)
    norm = np.clip((gray.astype(np.float32) / bg_safe) * 255.0, 0.0, 255.0).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(norm)
    rgb_out = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB).astype(np.uint8)

    meta = PreprocessedCrop(
        crop_x0=cx0,
        crop_y0=cy0,
        crop_x1=cx1,
        crop_y1=cy1,
        scale_x=up_w / float(max(1, cx1 - cx0)),
        scale_y=up_h / float(max(1, cy1 - cy0)),
        inverted=inverted,
        width=up_w,
        height=up_h,
    )
    return rgb_out, meta
