"""Async Latin/English PP-OCRv5 ONNX recognizer implementing TextRecognizer."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
from numpy.typing import NDArray

from flip2pdf.domain.exceptions import OcrBackendError
from flip2pdf.domain.ir import BBox, LineNode, TextProvenance, WordNode
from flip2pdf.repositories.ocr.crop_preprocessor import PreprocessedCrop
from flip2pdf.repositories.ocr.onnx_runtime import DevicePreference, resolve_rapid_engine_flags


def _poly_to_bbox(poly: Any) -> BBox:
    if isinstance(poly[0], (list, tuple, np.ndarray)):
        xs = [float(p[0]) for p in poly]
        ys = [float(p[1]) for p in poly]
        return BBox(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))
    return BBox(
        x0=float(poly[0]),
        y0=float(poly[1]),
        x1=float(poly[2]),
        y1=float(poly[3]),
    )


def _poly_to_quad(poly: Any) -> tuple[tuple[float, float], ...] | None:
    """Extract a 4-point polygon quad when RapidOCR returns 4 (x, y) vertices."""
    if (
        isinstance(poly, (list, tuple, np.ndarray))
        and len(poly) == 4
        and isinstance(poly[0], (list, tuple, np.ndarray))
        and len(poly[0]) >= 2
    ):
        return tuple((float(p[0]), float(p[1])) for p in poly)
    return None


def _split_line_words_proportionally(
    text: str,
    bbox: BBox,
    score: float,
    provenance: TextProvenance,
) -> tuple[WordNode, ...]:
    tokens = [t for t in text.split() if t]
    if not tokens:
        return ()
    total_chars = max(1, sum(len(tok) for tok in tokens))
    width = max(1.0, bbox.width)
    cx = bbox.x0
    words: list[WordNode] = []
    for tok in tokens:
        w = max(1.0, width * (len(tok) / float(total_chars)))
        words.append(
            WordNode(
                text=tok,
                bbox=BBox(x0=cx, y0=bbox.y0, x1=cx + w, y1=bbox.y1),
                confidence=min(1.0, max(0.0, score)),
                provenance=provenance,
            )
        )
        cx += w
    return tuple(words)


class OnnxLatinTextRecognizer:
    """DirectML/CPU PP-OCRv5 recognizer using dedicated EN and Latin recognition models.

    Uses empirically validated Gate 2.0 winners:
      - English ('en*'): en_PP-OCRv5_rec_mobile (16/16 modifiers, zero ES/E4 bugs)
      - Portuguese/Latin ('pt*', 'latin*'): latin_PP-OCRv5_rec_mobile (full PT-BR diacritics)
    Never uses Chinese ch_PP-OCRv4_rec for Latin scripts.
    """

    def __init__(
        self,
        use_directml: bool = True,
        device: DevicePreference = "auto",
    ) -> None:
        self._use_directml = use_directml
        self._device: DevicePreference = device
        self._engines: dict[str, Any] = {}

    @staticmethod
    def _normalize_lang_family(language: str) -> str:
        low = language.strip().lower()
        if low.startswith("pt") or low.startswith("latin") or low in {"es", "fr", "it", "de"}:
            return "latin"
        return "en"

    def _get_engine(self, lang_family: str) -> Any:
        cached = self._engines.get(lang_family)
        if cached is not None:
            return cached

        use_cuda, use_dml = resolve_rapid_engine_flags(
            device=self._device,
            use_directml=self._use_directml,
        )
        try:
            from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

            rec_lang = LangRec.LATIN if lang_family == "latin" else LangRec.EN
            engine = RapidOCR(
                params={
                    "EngineConfig.onnxruntime.use_cuda": use_cuda,
                    "EngineConfig.onnxruntime.use_dml": use_dml,
                    "Det.ocr_version": OCRVersion.PPOCRV4,
                    "Det.model_type": ModelType.MOBILE,
                    "Rec.ocr_version": OCRVersion.PPOCRV5,
                    "Rec.lang_type": rec_lang,
                    "Rec.model_type": ModelType.MOBILE,
                }
            )
            self._engines[lang_family] = engine
            return engine
        except Exception as exc:
            raise OcrBackendError(
                f"Failed to initialize ONNX PP-OCRv5 recognizer ({lang_family}): {exc}"
            ) from exc

    @staticmethod
    def _unpack_output(
        out: Any,
        provenance: TextProvenance,
    ) -> tuple[LineNode, ...]:
        raw_boxes = getattr(out, "boxes", None)
        raw_txts = getattr(out, "txts", None)
        raw_scores = getattr(out, "scores", None)
        raw_word_results = getattr(out, "word_results", None)

        boxes = list(raw_boxes) if raw_boxes is not None else []
        txts = list(raw_txts) if raw_txts is not None else []
        scores = list(raw_scores) if raw_scores is not None else []
        word_results = list(raw_word_results) if raw_word_results is not None else []

        lines: list[LineNode] = []
        for idx, line_txt_raw in enumerate(txts):
            line_txt = str(line_txt_raw or "").strip()
            if not line_txt:
                continue
            line_score = float(scores[idx]) if idx < len(scores) else 1.0
            line_bbox = (
                _poly_to_bbox(boxes[idx])
                if idx < len(boxes)
                else BBox(x0=0.0, y0=0.0, x1=10.0, y1=10.0)
            )

            words: list[WordNode] = []
            raw_line_words = (
                word_results[idx]
                if len(word_results) == len(txts) and idx < len(word_results)
                else None
            )
            if isinstance(raw_line_words, (list, tuple)) and len(raw_line_words) > 0:
                for item in raw_line_words:
                    if not isinstance(item, (list, tuple)) or len(item) < 3:
                        continue
                    w_txt = str(item[0] or "").strip()
                    w_score = min(1.0, max(0.0, float(item[1])))
                    w_poly = item[2]
                    if not w_txt or w_poly is None:
                        continue
                    words.append(
                        WordNode(
                            text=w_txt,
                            bbox=_poly_to_bbox(w_poly),
                            quad=_poly_to_quad(w_poly),
                            confidence=w_score,
                            provenance=provenance,
                        )
                    )

            if not words:
                words = list(
                    _split_line_words_proportionally(line_txt, line_bbox, line_score, provenance)
                )

            if words:
                lines.append(
                    LineNode(
                        words=tuple(words),
                        bbox=BBox(
                            x0=min(w.bbox.x0 for w in words),
                            y0=min(w.bbox.y0 for w in words),
                            x1=max(w.bbox.x1 for w in words),
                            y1=max(w.bbox.y1 for w in words),
                        ),
                    )
                )
        return tuple(lines)

    def _recognize_sync(
        self,
        image_rgb: NDArray[np.uint8],
        language: str,
    ) -> tuple[LineNode, ...]:
        family = self._normalize_lang_family(language)
        engine = self._get_engine(family)
        out = engine(image_rgb, return_word_box=True)
        return self._unpack_output(out, provenance=TextProvenance.OCR_PASS1)

    def _recognize_crop_sync(
        self,
        crop_rgb: NDArray[np.uint8],
        crop_meta: PreprocessedCrop,
        language: str,
    ) -> tuple[WordNode, ...]:
        family = self._normalize_lang_family(language)
        engine = self._get_engine(family)

        # Compact single-line rescue crops skip DBNet det to avoid empty-det warnings
        # and extra det overhead; multi-line crops run det+rec for word-level bboxes.
        if int(crop_rgb.shape[0]) > 110:
            out = engine(crop_rgb, use_det=True, use_cls=False, use_rec=True, return_word_box=True)
            lines = self._unpack_output(out, provenance=TextProvenance.OCR_RESCUE)
            if lines:
                mapped_words = [
                    wd.model_copy(
                        update={
                            "bbox": crop_meta.map_to_page(
                                wd.bbox.x0, wd.bbox.y0, wd.bbox.x1, wd.bbox.y1
                            ),
                            "quad": crop_meta.map_quad_to_page(wd.quad),
                        }
                    )
                    for ln in lines
                    for wd in ln.words
                ]
                return tuple(mapped_words)

        # Single-line recognition for compact crops or when det skipped a tight token
        rec_out = engine(crop_rgb, use_det=False, use_cls=False, use_rec=True)
        raw_txts = getattr(rec_out, "txts", None)
        raw_scores = getattr(rec_out, "scores", None)
        txts = list(raw_txts) if raw_txts is not None else []
        scores = list(raw_scores) if raw_scores is not None else []
        if not txts:
            return ()
        raw_text = str(txts[0] or "").strip()
        raw_score = min(1.0, max(0.0, float(scores[0]))) if scores else 0.0
        if not raw_text:
            return ()
        crop_bbox = BBox(
            x0=0.0,
            y0=0.0,
            x1=float(crop_meta.width),
            y1=float(crop_meta.height),
        )
        local_words = _split_line_words_proportionally(
            raw_text, crop_bbox, raw_score, TextProvenance.OCR_RESCUE
        )
        return tuple(
            wd.model_copy(
                update={
                    "bbox": crop_meta.map_to_page(wd.bbox.x0, wd.bbox.y0, wd.bbox.x1, wd.bbox.y1)
                }
            )
            for wd in local_words
        )

    async def recognize(
        self,
        image_rgb: NDArray[np.uint8],
        language: str = "en",
    ) -> tuple[LineNode, ...]:
        """Recognize text lines and per-word confidence scores asynchronously."""
        return await asyncio.to_thread(self._recognize_sync, image_rgb, language)

    async def recognize_crop(
        self,
        crop_rgb: NDArray[np.uint8],
        crop_meta: PreprocessedCrop,
        language: str = "en",
    ) -> tuple[WordNode, ...]:
        """Recognize a preprocessed Rescue Crop and map words back to full-page pixels."""
        return await asyncio.to_thread(self._recognize_crop_sync, crop_rgb, crop_meta, language)
