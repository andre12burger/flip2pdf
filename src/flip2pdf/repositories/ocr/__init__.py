"""OCR and layout repository implementations for flip2pdf v2."""

from flip2pdf.repositories.ocr.crop_preprocessor import PreprocessedCrop, preprocess_rescue_crop
from flip2pdf.repositories.ocr.dbnet_detector import DbNetTextDetector, is_dark_background
from flip2pdf.repositories.ocr.layout_analyzer import (
    HeuristicLayoutAnalyzer,
    RapidLayoutAnalyzer,
)
from flip2pdf.repositories.ocr.onnx_recognizer import OnnxLatinTextRecognizer
from flip2pdf.repositories.ocr.onnx_runtime import is_directml_available, select_onnx_providers
from flip2pdf.repositories.ocr.winrt_recognizer import WinRtTextRecognizer

__all__ = [
    "DbNetTextDetector",
    "HeuristicLayoutAnalyzer",
    "OnnxLatinTextRecognizer",
    "PreprocessedCrop",
    "RapidLayoutAnalyzer",
    "WinRtTextRecognizer",
    "is_dark_background",
    "is_directml_available",
    "preprocess_rescue_crop",
    "select_onnx_providers",
]
