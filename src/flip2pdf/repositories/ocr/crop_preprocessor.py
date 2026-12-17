"""Surgical OpenCV preprocessing for Rescue Pass text crops."""

from __future__ import annotations

import math

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from flip2pdf.domain.exceptions import InvalidQuadError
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
    inv_matrix: tuple[tuple[float, ...], ...] | None = None

    def _transform_points(
        self, pts: tuple[tuple[float, float], ...]
    ) -> tuple[tuple[float, float], ...]:
        if self.inv_matrix is None:
            return tuple(
                (self.crop_x0 + (px / self.scale_x), self.crop_y0 + (py / self.scale_y))
                for px, py in pts
            )
        mat = np.array(self.inv_matrix, dtype=np.float32)
        arr = np.array([[list(p) for p in pts]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(arr, mat)[0]
        return tuple((float(p[0]), float(p[1])) for p in mapped)

    def map_to_page(
        self, local_x0: float, local_y0: float, local_x1: float, local_y1: float
    ) -> BBox:
        """Map bounding box coordinates in processed-crop space back to full-page pixels."""
        if self.inv_matrix is None:
            return BBox(
                x0=self.crop_x0 + (local_x0 / self.scale_x),
                y0=self.crop_y0 + (local_y0 / self.scale_y),
                x1=self.crop_x0 + (local_x1 / self.scale_x),
                y1=self.crop_y0 + (local_y1 / self.scale_y),
            )
        corners = (
            (local_x0, local_y0),
            (local_x1, local_y0),
            (local_x1, local_y1),
            (local_x0, local_y1),
        )
        mapped = self._transform_points(corners)
        xs = [p[0] for p in mapped]
        ys = [p[1] for p in mapped]
        return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))

    def map_quad_to_page(
        self, quad: tuple[tuple[float, float], ...] | None
    ) -> tuple[tuple[float, float], ...] | None:
        """Map 4-point polygon coordinates in processed-crop space back to full-page pixels."""
        if quad is None:
            return None
        return self._transform_points(quad)


def order_quad_points(points: NDArray[np.float32]) -> NDArray[np.float32]:
    """Order four 2D points deterministically as (TL, TR, BR, BL)."""
    if points.shape != (4, 2):
        raise InvalidQuadError(f"Expected quad shape (4, 2), got {points.shape}")
    pts = points.astype(np.float32)
    coord_sum = pts.sum(axis=1)
    coord_diff = np.diff(pts, axis=1).ravel()

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(coord_sum)]
    ordered[2] = pts[np.argmax(coord_sum)]
    ordered[1] = pts[np.argmin(coord_diff)]
    ordered[3] = pts[np.argmax(coord_diff)]

    if float(cv2.contourArea(ordered)) < 4.0:
        raise InvalidQuadError("Degenerate quad with near-zero area.")
    return ordered


def compute_quad_angle_deg(ordered_pts: NDArray[np.float32]) -> float:
    """Compute top-edge inclination angle in degrees."""
    dx = float(ordered_pts[1, 0] - ordered_pts[0, 0])
    dy = float(ordered_pts[1, 1] - ordered_pts[0, 1])
    return math.degrees(math.atan2(dy, dx))


def expand_quad_anisotropic(
    ordered_pts: NDArray[np.float32],
    img_width: int,
    img_height: int,
    pad_x_ratio: float = 0.07,
    pad_y_ratio: float = 0.14,
) -> NDArray[np.float32]:
    """Expand a quad along its local axes to protect accents, ascenders, and descenders."""
    tl, tr, br, bl = ordered_pts
    vec_x = ((tr - tl) + (br - bl)) * 0.5
    vec_y = ((bl - tl) + (br - tr)) * 0.5
    dx = vec_x * pad_x_ratio
    dy = vec_y * pad_y_ratio

    expanded = np.array(
        [tl - dx - dy, tr + dx - dy, br + dx + dy, bl - dx + dy],
        dtype=np.float32,
    )
    expanded[:, 0] = np.clip(expanded[:, 0], 0.0, float(max(1, img_width - 1)))
    expanded[:, 1] = np.clip(expanded[:, 1], 0.0, float(max(1, img_height - 1)))
    return expanded


def preprocess_rescue_quad(
    image_rgb: NDArray[np.uint8],
    quad: tuple[tuple[float, float], ...],
    min_height_px: int = 56,
    luma_std_threshold: float = 38.0,
) -> tuple[NDArray[np.uint8], PreprocessedCrop]:
    """Rectify a tilted 4-point quad via perspective warp + conditional LAB CLAHE."""
    img_h, img_w = image_rgb.shape[:2]
    ordered = order_quad_points(np.array(quad, dtype=np.float32))
    expanded = expand_quad_anisotropic(ordered, img_w, img_h)

    w_top = float(np.linalg.norm(expanded[1] - expanded[0]))
    w_bot = float(np.linalg.norm(expanded[2] - expanded[3]))
    h_left = float(np.linalg.norm(expanded[3] - expanded[0]))
    h_right = float(np.linalg.norm(expanded[2] - expanded[1]))

    raw_w = max(8.0, w_top, w_bot)
    raw_h = max(8.0, h_left, h_right)
    scale = min(4.0, max(2.0, float(min_height_px) / raw_h))
    dst_w = max(8, int(round(raw_w * scale)))
    dst_h = max(8, int(round(raw_h * scale)))

    dst_pts = np.array(
        [[0.0, 0.0], [dst_w - 1.0, 0.0], [dst_w - 1.0, dst_h - 1.0], [0.0, dst_h - 1.0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(expanded, dst_pts)
    inv_mat = cv2.getPerspectiveTransform(dst_pts, expanded)
    warped = cv2.warpPerspective(
        image_rgb,
        matrix,
        (dst_w, dst_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    if float(np.std(l_ch)) < luma_std_threshold:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        l_ch = clahe.apply(l_ch)
        warped = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
        warped = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)

    inv_tuple = tuple(tuple(float(v) for v in row) for row in inv_mat)
    meta = PreprocessedCrop(
        crop_x0=int(np.floor(expanded[:, 0].min())),
        crop_y0=int(np.floor(expanded[:, 1].min())),
        crop_x1=int(np.ceil(expanded[:, 0].max())),
        crop_y1=int(np.ceil(expanded[:, 1].max())),
        scale_x=scale,
        scale_y=scale,
        inverted=False,
        width=dst_w,
        height=dst_h,
        inv_matrix=inv_tuple,
    )
    return warped.astype(np.uint8), meta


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
