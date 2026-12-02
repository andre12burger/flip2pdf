"""Centralized ONNX Runtime execution-provider selection (CUDA > DirectML > CPU)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import structlog

from flip2pdf.domain.exceptions import OcrBackendError

logger = structlog.get_logger(__name__)

DevicePreference = Literal["auto", "cuda", "dml", "cpu"]
_CUDA_PRELOADED = False


def preload_cuda_runtime() -> bool:
    """Invoke onnxruntime.preload_dlls() once when available to bind CUDA libraries."""
    global _CUDA_PRELOADED
    if _CUDA_PRELOADED:
        return True
    try:
        import onnxruntime as ort

        preload_fn = getattr(ort, "preload_dlls", None)
        if callable(preload_fn):
            preload_fn()
            _CUDA_PRELOADED = True
            logger.debug("onnx_cuda_dlls_preloaded")
            return True
    except Exception as exc:
        logger.debug("onnx_cuda_preload_skipped", error=str(exc))
    return False


def get_available_onnx_providers() -> list[str]:
    """Return available ONNX Runtime execution provider names, or [] if unavailable."""
    try:
        import onnxruntime as ort

        return [str(p) for p in ort.get_available_providers()]
    except Exception:
        return []


def is_cuda_available(available_providers: Sequence[str] | None = None) -> bool:
    """Return True if onnxruntime exposes CUDAExecutionProvider."""
    avail = (
        list(available_providers)
        if available_providers is not None
        else get_available_onnx_providers()
    )
    return "CUDAExecutionProvider" in avail


def is_directml_available(available_providers: Sequence[str] | None = None) -> bool:
    """Return True if onnxruntime exposes DmlExecutionProvider."""
    avail = (
        list(available_providers)
        if available_providers is not None
        else get_available_onnx_providers()
    )
    return "DmlExecutionProvider" in avail


def select_onnx_providers(
    device: DevicePreference = "auto",
    use_directml: bool = True,
    available_providers: Sequence[str] | None = None,
) -> list[str]:
    """Select ordered ONNX Runtime execution providers: CUDA > DirectML > CPU."""
    avail = (
        list(available_providers)
        if available_providers is not None
        else get_available_onnx_providers()
    )

    if device == "cpu":
        providers = ["CPUExecutionProvider"]
        logger.debug("onnx_providers_selected", device=device, providers=providers)
        return providers

    if device == "cuda":
        if "CUDAExecutionProvider" not in avail:
            raise OcrBackendError(
                "Requested device='cuda' but CUDAExecutionProvider is unavailable. "
                f"Available providers: {avail}"
            )
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        logger.debug("onnx_providers_selected", device=device, providers=providers)
        return providers

    if device == "dml":
        if "DmlExecutionProvider" not in avail:
            raise OcrBackendError(
                "Requested device='dml' but DmlExecutionProvider is unavailable. "
                f"Available providers: {avail}"
            )
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        logger.debug("onnx_providers_selected", device=device, providers=providers)
        return providers

    # Auto priority: CUDA -> DirectML (when use_directml=True) -> CPU
    if "CUDAExecutionProvider" in avail:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        logger.debug("onnx_providers_selected", device=device, providers=providers)
        return providers

    if use_directml and "DmlExecutionProvider" in avail:
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        logger.debug("onnx_providers_selected", device=device, providers=providers)
        return providers

    providers = ["CPUExecutionProvider"]
    logger.debug(
        "onnx_providers_selected",
        device=device,
        providers=providers,
        requested_directml=use_directml,
    )
    return providers


def resolve_rapid_engine_flags(
    device: DevicePreference = "auto",
    use_directml: bool = True,
    available_providers: Sequence[str] | None = None,
) -> tuple[bool, bool]:
    """Return (use_cuda, use_dml) flags ensuring RapidOCR/RapidLayout honor CUDA > DML > CPU."""
    selected = select_onnx_providers(
        device=device,
        use_directml=use_directml,
        available_providers=available_providers,
    )
    primary = selected[0] if selected else "CPUExecutionProvider"
    use_cuda = primary == "CUDAExecutionProvider"
    if use_cuda and available_providers is None:
        preload_cuda_runtime()
    return (use_cuda, primary == "DmlExecutionProvider")
