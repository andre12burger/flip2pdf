"""In-memory Windows.Media.Ocr backend using pywinrt (zero disk I/O)."""

import asyncio
from PIL import Image
from flip2pdf.models import OcrLine, OcrWord
from flip2pdf.ocr.base import OcrBackend, preprocess_for_ocr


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
            words_raw = list(line.words)
            if not words_raw:
                continue
            word_objs: list[OcrWord] = []
            for w_obj in words_raw:
                r = w_obj.bounding_rect
                word_objs.append(
                    OcrWord(
                        text=w_obj.text,
                        x=r.x * inv_scale,
                        y=r.y * inv_scale,
                        w=max(1.0, r.width * inv_scale),
                        h=max(2.0, r.height * inv_scale),
                    )
                )
            min_x = min(wd.x for wd in word_objs)
            min_y = min(wd.y for wd in word_objs)
            max_x = max(wd.x + wd.w for wd in word_objs)
            max_y = max(wd.y + wd.h for wd in word_objs)
            lines.append(
                OcrLine(
                    text=line.text,
                    x=min_x,
                    y=min_y,
                    w=max(1.0, max_x - min_x),
                    h=max(2.0, max_y - min_y),
                    words=word_objs,
                )
            )
        return lines

    def recognize(self, image: Image.Image, target_height: int = 2400) -> list[OcrLine]:
        scaled_img, inv_scale = preprocess_for_ocr(image, target_height)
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
