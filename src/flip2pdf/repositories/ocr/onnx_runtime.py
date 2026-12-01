"""Centralized ONNX Runtime execution-provider selection (DirectML + CPU fallback)."""

from __future__ import annotations

import structlog

logger = structlog.get_logger(__name__)


def is_directml_available() -> bool:
    """Return True if onnxruntime exposes DmlExecutionProvider."""
    try:
        import onnxruntime as ort

        providers = [str(p) for p in ort.get_available_providers()]
        return "DmlExecutionProvider" in providers
    except Exception:
        return False


def select_onnx_providers(use_directml: bool = True) -> list[str]:
    """Select ordered ONNX Runtime execution providers with graceful CPU fallback."""
    if use_directml and is_directml_available():
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        logger.debug("onnx_providers_selected", providers=providers)
        return providers

    providers = ["CPUExecutionProvider"]
    logger.debug("onnx_providers_selected", providers=providers, requested_directml=use_directml)
    return providers
