"""In-memory Windows.Media.Ocr backend using pywinrt (zero disk I/O)."""

import asyncio
from PIL import Image
from flip2pdf.models import OcrLine, OcrWord
from flip2pdf.ocr.base import OcrBackend, preprocess_for_ocr


class WinRtOcrBackend(OcrBackend):
    """Fast native Windows OCR operating directly on in-memory RGBA buffers."""

    name = "winrt"

    def __init__(self, lang: str = "auto") -> None:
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
        self._engine = self._create_engine(OcrEngine, lang)
        if self._engine is None:
            raise RuntimeError("Windows OCR engine unavailable for current user profile languages.")
        self.language = self._engine.recognizer_language.language_tag

    @staticmethod
    def available_languages() -> list[str]:
        from winrt.windows.media.ocr import OcrEngine

        return [l.language_tag for l in OcrEngine.available_recognizer_languages]

    @staticmethod
    def _create_engine(OcrEngine, lang: str):
        installed = [l.language_tag for l in OcrEngine.available_recognizer_languages]
        wanted = lang
        if lang == "auto":
            # English-trained dictionary gives better results on English books than e.g. pt-BR.
            wanted = next((t for t in installed if t.lower().startswith("en")), "")
        if wanted:
            match = next((t for t in installed if t.lower() == wanted.lower()), None)
            if match is None and lang != "auto":
                raise RuntimeError(
                    f"Windows OCR language '{lang}' is not installed (installed: {installed}). "
                    f"Install it with (admin PowerShell): "
                    f"Add-WindowsCapability -Online -Name 'Language.OCR~~~{lang}~0.0.1.0'"
                )
            if match:
                from winrt.windows.globalization import Language

                return OcrEngine.try_create_from_language(Language(match))
        return OcrEngine.try_create_from_user_profile_languages()

    async def _recognize_async(
        self, rgba_bytes: bytes, w: int, h: int, inv_scale: float
    ) -> list[OcrLine]:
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


def install_windows_ocr_language(lang: str = "en-US") -> dict:
    """Ensure a Windows OCR language pack is installed, triggering a UAC prompt if needed."""
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    if sys.platform != "win32":
        return {"installed": False, "reason": "Windows-only feature"}

    from winrt.windows.media.ocr import OcrEngine

    installed = [l.language_tag for l in OcrEngine.available_recognizer_languages]
    if any(t.lower() == lang.lower() for t in installed):
        return {"installed": True, "already_present": True, "languages": installed}

    cap = f"Language.OCR~~~{lang}~0.0.1.0"
    tmp_dir = Path(tempfile.gettempdir())
    log_path = tmp_dir / f"flip2pdf_ocr_setup_{lang}.log"
    script_path = tmp_dir / f"flip2pdf_ocr_setup_{lang}.ps1"
    script_path.write_text(
        f"try {{\n"
        f"    Add-WindowsCapability -Online -Name '{cap}' -ErrorAction Stop | Out-File -FilePath '{log_path}' -Encoding utf8\n"
        f"}} catch {{\n"
        f"    $_ | Out-String | Out-File -FilePath '{log_path}' -Encoding utf8\n"
        f"    exit 1\n"
        f"}}\n",
        encoding="utf-8",
    )
    ps_cmd = (
        f"Start-Process powershell -Verb RunAs -Wait -ArgumentList "
        f"@('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', '{script_path}')"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    updated = [l.language_tag for l in OcrEngine.available_recognizer_languages]
    ok = any(t.lower() == lang.lower() for t in updated)
    log_text = (
        log_path.read_text(encoding="utf-8-sig", errors="ignore").strip()
        if log_path.is_file()
        else ""
    )
    if not log_text and proc.stderr:
        log_text = proc.stderr.strip()
    return {
        "installed": ok,
        "already_present": False,
        "languages": updated,
        "log": log_text,
    }
