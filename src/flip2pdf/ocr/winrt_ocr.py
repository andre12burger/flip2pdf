"""In-memory Windows.Media.Ocr backend using pywinrt (zero disk I/O)."""

import asyncio
from PIL import Image
from flip2pdf.models import OcrLine
from flip2pdf.ocr.base import OcrBackend, normalize_for_ocr


class WinRtOcrBackend(OcrBackend):
    """Fast native Windows OCR operating directly on in-memory RGBA buffers."""

    name = "winrt"

    def __init__(self) -> None:
        from winrt.windows.graphics.imaging import (
            BitmapAlphaMode,
            BitmapPixelFormat,
            SoftwareBitmap,
        )
        from winrt.windows.media.ocr import OcrEngine
        from winrt.windows.storage.streams import DataWriter

        self._SoftwareBitmap = SoftwareBitmap
        self._BitmapPixelFormat = BitmapPixelFormat
        self._BitmapAlphaMode = BitmapAlphaMode
        self._DataWriter = DataWriter
        self._engine = OcrEngine.try_create_from_user_profile_languages()
        if self._engine is None:
            raise RuntimeError("Windows OCR engine unavailable for current user profile languages.")

    async def _recognize_async(self, rgba_bytes: bytes, w: int, h: int, inv_scale: float) -> list[OcrLine]:
        writer = self._DataWriter()
        writer.write_bytes(rgba_bytes)
        ibuf = writer.detach_buffer()
        bitmap = self._SoftwareBitmap.create_copy_from_buffer(
            ibuf,
            self._BitmapPixelFormat.RGBA8,
            w,
            h,
            self._BitmapAlphaMode.PREMULTIPLIED,
        )
        try:
            result = await self._engine.recognize_async(bitmap)
        finally:
            bitmap.close()

        lines: list[OcrLine] = []
        for line in result.lines:
            words = list(line.words)
            if not words:
                continue
            min_x = min(w_obj.bounding_rect.x for w_obj in words) * inv_scale
            min_y = min(w_obj.bounding_rect.y for w_obj in words) * inv_scale
            max_x = max(w_obj.bounding_rect.x + w_obj.bounding_rect.width for w_obj in words) * inv_scale
            max_y = max(w_obj.bounding_rect.y + w_obj.bounding_rect.height for w_obj in words) * inv_scale
            lines.append(
                OcrLine(
                    text=line.text,
                    x=min_x,
                    y=min_y,
                    w=max(1.0, max_x - min_x),
                    h=max(2.0, max_y - min_y),
                )
            )
        return lines

    def recognize(self, image: Image.Image, target_height: int = 1800) -> list[OcrLine]:
        scaled_img, inv_scale = normalize_for_ocr(image, target_height)
        rgba = scaled_img.convert("RGBA")
        w, h = rgba.size
        raw = rgba.tobytes()

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # Avoid nested event-loop error when called from an async MCP context
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    lambda: asyncio.run(self._recognize_async(raw, w, h, inv_scale))
                ).result()

        return asyncio.run(self._recognize_async(raw, w, h, inv_scale))
