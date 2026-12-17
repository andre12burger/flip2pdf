"""MCP Server v2 exposing typed async PDF inspection, repair, and flipbook fetch tools."""

from __future__ import annotations

import asyncio
import gzip
import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pymupdf
from pydantic import BaseModel, ConfigDict, Field

from flip2pdf import __version__
from flip2pdf.domain.batch import atomic_write_bytes
from flip2pdf.domain.planner import ColabTransport, GpuPolicy
from flip2pdf.main import build_container, fetch_and_build_searchable_pdf
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions
from flip2pdf.services.text_postprocessor import load_glossary

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer


def _create_mcp_server(name: str) -> MCPServer:
    try:
        mod = importlib.import_module("mcp.server.mcpserver")
        server: MCPServer = mod.MCPServer(name)
        return server
    except ImportError:  # pragma: no cover - fallback for mcp 1.x
        mod = importlib.import_module("mcp.server.fastmcp")
        fallback: MCPServer = mod.FastMCP(name)
        return fallback


class InspectPdfRequest(BaseModel):
    """Validated arguments for inspecting a PDF."""

    model_config = ConfigDict(frozen=True)

    pdf_path: str
    deep_check: bool = False


class RepairPdfRequest(BaseModel):
    """Validated arguments for surgical lossless PDF repair."""

    model_config = ConfigDict(frozen=True)

    pdf_path: str
    output_path: str
    language: str = "en"
    optimize: bool = False
    generate_toc: bool = False
    deep_check: bool = True
    save_ir: bool = False
    compress_ir: bool = False


class PlanBatchRequest(BaseModel):
    """Validated arguments for planning GPU tiers and LPT shards for a batch job."""

    model_config = ConfigDict(frozen=True)

    input_dir: str
    output_dir: str
    queue_path: str | None = None
    policy: GpuPolicy = "balanced"
    max_workers: int = Field(default=2, ge=1, le=8)
    target_minutes: float = Field(default=90.0, gt=0.0)
    deep_check: bool = True
    save_ir: bool = True
    max_files: int = Field(default=0, ge=0)
    shards_dir: str | None = None


class ColabRunBatchRequest(BaseModel):
    """Validated arguments for headless Windows -> WSL2 Colab batch execution."""

    model_config = ConfigDict(frozen=True)

    input_dir: str
    output_dir: str
    queue_path: str | None = None
    policy: GpuPolicy = "balanced"
    max_workers: int = Field(default=2, ge=1, le=8)
    target_minutes: float = Field(default=90.0, gt=0.0)
    deep_check: bool = True
    save_ir: bool = True
    compress_ir: bool = True
    optimize: bool = True
    generate_toc: bool = False
    transport: ColabTransport = "ssh"
    flip2pdf_ref: str = f"v{__version__}"
    max_files: int = Field(default=0, ge=0)
    dry_run: bool = True


class FetchFlipbookRequest(BaseModel):
    """Validated arguments for streaming flipbook/PDF/HAR/folder extraction."""

    model_config = ConfigDict(frozen=True)

    source: str
    output_path: str
    language: str = "en"
    resume: bool = Field(default=True)
    optimize: bool = False


class ExportDocumentRequest(BaseModel):
    """Validated arguments for exporting a DocumentIR or PDF to structured formats."""

    model_config = ConfigDict(frozen=True)

    input_path: str
    output_dir: str
    formats: list[str] = Field(default_factory=lambda: ["json", "markdown"])
    extract_assets: bool = False
    reflow: bool = True
    pdf_source: str | None = None
    language: str = "en"


_container = build_container()
mcp: MCPServer = _create_mcp_server("flip2pdf-v2")


def _inspect_sync(pdf_path: Path, deep_check: bool) -> dict[str, Any]:
    pm: Any = pymupdf
    doc = pm.open(pdf_path)
    try:
        page_count = int(doc.page_count)
        pages_with_text = 0
        total_words = 0
        for idx in range(page_count):
            words = doc[idx].get_text("words")
            if words:
                pages_with_text += 1
                total_words += len(words)
        has_toc = len(doc.get_toc()) > 0
    finally:
        doc.close()

    return {
        "pdf_path": str(pdf_path.resolve()),
        "page_count": page_count,
        "pages_with_text": pages_with_text,
        "total_words": total_words,
        "has_toc": has_toc,
        "deep_check_requested": deep_check,
        "size_mb": round(pdf_path.stat().st_size / (1024.0 * 1024.0), 2),
    }


@mcp.tool()
async def flip2pdf_inspect_pdf(pdf_path: str, deep_check: bool = False) -> dict[str, Any]:
    """Inspect a PDF's page count, selectable text coverage, TOC presence, and file size."""
    req = InspectPdfRequest(pdf_path=pdf_path, deep_check=deep_check)
    return await asyncio.to_thread(_inspect_sync, Path(req.pdf_path), req.deep_check)


@mcp.tool()
async def flip2pdf_repair_pdf(
    pdf_path: str,
    output_path: str,
    language: str = "en",
    optimize: bool = False,
    generate_toc: bool = False,
    deep_check: bool = True,
    save_ir: bool = False,
    compress_ir: bool = False,
) -> dict[str, Any]:
    """Classify pages and surgically repair/inject lossless OCR Unicode text layers."""
    req = RepairPdfRequest(
        pdf_path=pdf_path,
        output_path=output_path,
        language=language,
        optimize=optimize,
        generate_toc=generate_toc,
        deep_check=deep_check,
        save_ir=save_ir,
        compress_ir=compress_ir,
    )
    out_p = Path(req.output_path)
    ir_p = out_p.with_suffix(".ir.json") if req.save_ir else None
    glossary = load_glossary(_container.settings.glossary_path)
    rep = await _container.repair_service.repair_pdf(
        src_pdf=Path(req.pdf_path),
        dst_pdf=out_p,
        language=req.language,
        deep_check=req.deep_check,
        optimize=req.optimize,
        optimize_options=OptimizeOptions(generate_toc=req.generate_toc),
        save_ir_path=ir_p,
        glossary=glossary,
    )
    payload = rep.model_dump()
    if req.save_ir and req.compress_ir and ir_p is not None and ir_p.is_file():
        gz_path = out_p.with_suffix(".ir.json.gz")
        raw_bytes = await asyncio.to_thread(ir_p.read_bytes)
        gz_bytes = await asyncio.to_thread(gzip.compress, raw_bytes, 6)
        await asyncio.to_thread(atomic_write_bytes, gz_path, gz_bytes, ".ir_gz_")
        await asyncio.to_thread(ir_p.unlink, True)
        payload["ir_path"] = str(gz_path.resolve())
    return payload


@mcp.tool()
async def flip2pdf_plan_batch(
    input_dir: str,
    output_dir: str,
    queue_path: str | None = None,
    policy: GpuPolicy = "balanced",
    max_workers: int = 2,
    target_minutes: float = 90.0,
    deep_check: bool = True,
    save_ir: bool = True,
    max_files: int = 0,
    shards_dir: str | None = None,
) -> dict[str, Any]:
    """Estimate PDF workload duration/cost, pick GPU tiers, and emit LPT parallel shards."""
    req = PlanBatchRequest(
        input_dir=input_dir,
        output_dir=output_dir,
        queue_path=queue_path,
        policy=policy,
        max_workers=max_workers,
        target_minutes=target_minutes,
        deep_check=deep_check,
        save_ir=save_ir,
        max_files=max_files,
        shards_dir=shards_dir,
    )
    plan = await asyncio.to_thread(
        _container.batch_planner.plan,
        Path(req.input_dir),
        Path(req.output_dir),
        queue_path=Path(req.queue_path) if req.queue_path else None,
        policy=req.policy,
        max_workers=req.max_workers,
        target_minutes=req.target_minutes,
        deep_check=req.deep_check,
        save_ir=req.save_ir,
        max_files=req.max_files,
    )
    if req.shards_dir:
        plan = await asyncio.to_thread(
            _container.batch_planner.write_shard_queues, plan, Path(req.shards_dir)
        )
    return plan.model_dump()


@mcp.tool()
async def flip2pdf_colab_status() -> dict[str, Any]:
    """Check non-interactive Google Colab CLI auth state, sessions, and Compute Units."""
    status = await _container.colab_bridge.get_status()
    return status.model_dump()


@mcp.tool()
async def flip2pdf_colab_run_batch(
    input_dir: str,
    output_dir: str,
    queue_path: str | None = None,
    policy: GpuPolicy = "balanced",
    max_workers: int = 2,
    target_minutes: float = 90.0,
    deep_check: bool = True,
    save_ir: bool = True,
    compress_ir: bool = True,
    optimize: bool = True,
    generate_toc: bool = False,
    transport: ColabTransport = "ssh",
    flip2pdf_ref: str = f"v{__version__}",
    max_files: int = 0,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Plan and execute a zero-touch parallel Colab GPU batch over SSH/SCP."""
    req = ColabRunBatchRequest(
        input_dir=input_dir,
        output_dir=output_dir,
        queue_path=queue_path,
        policy=policy,
        max_workers=max_workers,
        target_minutes=target_minutes,
        deep_check=deep_check,
        save_ir=save_ir,
        compress_ir=compress_ir,
        optimize=optimize,
        generate_toc=generate_toc,
        transport=transport,
        flip2pdf_ref=flip2pdf_ref,
        max_files=max_files,
        dry_run=dry_run,
    )
    in_dir = Path(req.input_dir)
    out_dir = Path(req.output_dir)
    plan = await asyncio.to_thread(
        _container.batch_planner.plan,
        in_dir,
        out_dir,
        queue_path=Path(req.queue_path) if req.queue_path else None,
        policy=req.policy,
        max_workers=req.max_workers,
        target_minutes=req.target_minutes,
        deep_check=req.deep_check,
        save_ir=req.save_ir,
        max_files=req.max_files,
    )
    report = await _container.colab_bridge.run_plan(
        plan,
        in_dir,
        out_dir,
        transport=req.transport,
        flip2pdf_ref=req.flip2pdf_ref,
        optimize=req.optimize,
        generate_toc=req.generate_toc,
        compress_ir=req.compress_ir,
        dry_run=req.dry_run,
    )
    return {"plan": plan.model_dump(), "run": report.model_dump()}


@mcp.tool()
async def flip2pdf_fetch_flipbook(
    source: str,
    output_path: str,
    language: str = "en",
    resume: bool = True,
    optimize: bool = False,
) -> dict[str, Any]:
    """Stream pages from a flipbook URL, HAR, HTML, PDF, or folder into a searchable PDF."""
    req = FetchFlipbookRequest(
        source=source,
        output_path=output_path,
        language=language,
        resume=resume,
        optimize=optimize,
    )
    return await fetch_and_build_searchable_pdf(
        container=_container,
        source=req.source,
        output_pdf=Path(req.output_path),
        language=req.language,
        resume=req.resume,
        optimize=req.optimize,
    )


@mcp.tool()
async def flip2pdf_export_document(
    input_path: str,
    output_dir: str,
    formats: list[str] | None = None,
    extract_assets: bool = False,
    reflow: bool = True,
    pdf_source: str | None = None,
    language: str = "en",
) -> dict[str, Any]:
    """Export a .ir.json or PDF into structured JSON, Markdown, HTML5, and/or XML."""
    req = ExportDocumentRequest(
        input_path=input_path,
        output_dir=output_dir,
        formats=formats or ["json", "markdown"],
        extract_assets=extract_assets,
        reflow=reflow,
        pdf_source=pdf_source,
        language=language,
    )
    rep = await _container.export_service.export_from_path(
        input_path=Path(req.input_path),
        output_dir=Path(req.output_dir),
        formats=req.formats,
        extract_assets=req.extract_assets,
        pdf_source=Path(req.pdf_source) if req.pdf_source else None,
        reflow=req.reflow,
        language=req.language,
    )
    return rep.model_dump()


def main() -> None:
    """Run the flip2pdf v2 MCP server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()
