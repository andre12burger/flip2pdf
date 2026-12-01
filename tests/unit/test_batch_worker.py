"""Offline unit tests for Colab BatchWorkerService, ONNX CUDA>DML>CPU priority, and notebook."""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from flip2pdf.domain.batch import BatchItemStatus, load_batch_queue, load_manifest
from flip2pdf.domain.exceptions import BatchWorkerError, OcrBackendError
from flip2pdf.domain.ir import (
    BBox,
    DocumentIR,
    LayoutRegion,
    LineNode,
    PageClass,
    PageDocument,
    RegionKind,
    StripMode,
    TextProvenance,
    WordNode,
    save_document_ir,
)
from flip2pdf.repositories.ocr.onnx_runtime import (
    resolve_rapid_engine_flags,
    select_onnx_providers,
)
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions
from flip2pdf.services.batch_worker import BatchOptions, BatchWorkerService
from flip2pdf.services.export_service import ExportService
from flip2pdf.services.pdf_repair_service import RepairReport


class _FakeRepairService:
    """Offline double simulating PdfRepairService with configurable failure filenames."""

    def __init__(self, fail_names: set[str] | None = None) -> None:
        self._fail_names = fail_names or set()
        self.calls: list[tuple[Path, Path, str]] = []

    async def repair_pdf(
        self,
        src_pdf: Path,
        dst_pdf: Path,
        language: str = "en",
        page_indices: Sequence[int] | None = None,
        deep_check: bool = True,
        optimize: bool = False,
        optimize_options: OptimizeOptions | None = None,
        save_ir_path: Path | None = None,
        glossary: frozenset[str] = frozenset(),
    ) -> RepairReport:
        self.calls.append((src_pdf, dst_pdf, language))
        raw = src_pdf.read_bytes()
        if any(tag in raw.decode("latin-1", errors="ignore") for tag in self._fail_names):
            raise RuntimeError("Simulated corrupt PDF failure")

        dst_pdf.parent.mkdir(parents=True, exist_ok=True)
        dst_pdf.write_bytes(raw + b"\n%repaired\n")

        if save_ir_path is not None:
            word = WordNode(
                text="Hello",
                bbox=BBox(x0=20, y0=20, x1=80, y1=40),
                provenance=TextProvenance.OCR_PASS1,
            )
            doc_ir = DocumentIR(
                source_id=src_pdf.stem,
                title=src_pdf.stem,
                language=language,
                pages=(
                    PageDocument(
                        page_number=1,
                        width_pt=612.0,
                        height_pt=792.0,
                        classification=PageClass.IMAGE_ONLY,
                        strip_mode=StripMode.NONE,
                        regions=(
                            LayoutRegion(
                                region_id="r0",
                                kind=RegionKind.BODY,
                                reading_order=0,
                                bbox=BBox(x0=10, y0=10, x1=200, y1=60),
                                lines=(
                                    LineNode(
                                        words=(word,),
                                        bbox=BBox(x0=20, y0=20, x1=80, y1=40),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
            save_document_ir(doc_ir, save_ir_path)

        return RepairReport(
            source_pdf=str(src_pdf),
            output_pdf=str(dst_pdf),
            ir_path=str(save_ir_path) if save_ir_path else None,
            total_pages=1,
            class_counts={"image_only": 1},
            pages_repaired=1,
            pages_passed_through=0,
            question_marks_after=0,
            images_lossless=True,
        )


def test_select_onnx_providers_priority_and_validation() -> None:
    assert select_onnx_providers(
        device="auto",
        available_providers=[
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ],
    ) == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    assert select_onnx_providers(
        device="auto",
        available_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    ) == ["DmlExecutionProvider", "CPUExecutionProvider"]

    assert select_onnx_providers(
        device="auto",
        use_directml=False,
        available_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    ) == ["CPUExecutionProvider"]

    assert select_onnx_providers(
        device="cpu",
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) == ["CPUExecutionProvider"]

    with pytest.raises(OcrBackendError):
        select_onnx_providers(device="cuda", available_providers=["CPUExecutionProvider"])

    with pytest.raises(OcrBackendError):
        select_onnx_providers(device="dml", available_providers=["CPUExecutionProvider"])

    assert resolve_rapid_engine_flags(
        device="auto",
        available_providers=[
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "CPUExecutionProvider",
        ],
    ) == (True, False)
    assert resolve_rapid_engine_flags(
        device="auto",
        available_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
    ) == (False, True)


@pytest.mark.asyncio
async def test_batch_worker_ssd_staging_cleanup_and_idempotent_resume(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    stage_dir = tmp_path / "ssd_stage"
    manifest_path = out_dir / "manifest.json"
    (in_dir / "en").mkdir(parents=True)
    pdf_a = in_dir / "en" / "book_a.pdf"
    pdf_b = in_dir / "book_b.pdf"
    pdf_a.write_bytes(b"%PDF-1.4\n%content_a\n")
    pdf_b.write_bytes(b"%PDF-1.4\n%content_b\n")

    fake = _FakeRepairService()
    worker = BatchWorkerService(repair_service=fake, export_service=ExportService())
    opts = BatchOptions(
        input_dir=in_dir,
        output_dir=out_dir,
        staging_dir=stage_dir,
        manifest_path=manifest_path,
        compress_ir=True,
        export_formats=("json", "markdown"),
    )

    # First run: both PDFs run inside SSD stage, outputs + gzip IR + exports land in out_dir
    rep1 = await worker.run(opts)
    assert rep1.total_discovered == 2
    assert rep1.processed == 2
    assert rep1.skipped == 0
    assert rep1.failed == 0
    assert len(fake.calls) == 2
    # Staging directory must be clean (all per-item dirs deleted in finally)
    assert list(stage_dir.iterdir()) == []
    # Check mirrored structure + gzipped IR + exports
    assert (out_dir / "en" / "book_a.pdf").is_file()
    gz_ir = out_dir / "en" / "book_a.ir.json.gz"
    assert gz_ir.is_file()
    decompressed = gzip.decompress(gz_ir.read_bytes()).decode("utf-8")
    parsed_ir = DocumentIR.model_validate_json(decompressed)
    assert parsed_ir.source_id == "book_a"
    assert (out_dir / "en" / "book_a_exports" / "book_a.md").is_file()

    # Second run (resume): both unchanged items skipped without calling repair_service again
    rep2 = await worker.run(opts)
    assert rep2.processed == 0
    assert rep2.skipped == 2
    assert len(fake.calls) == 2

    # Mutate book_a -> SHA-256 mismatch causes book_a alone to reprocess while book_b stays skipped
    pdf_a.write_bytes(b"%PDF-1.4\n%content_a_v2\n")
    rep3 = await worker.run(opts)
    assert rep3.processed == 1
    assert rep3.skipped == 1
    assert len(fake.calls) == 3

    # Force mode reprocesses both
    rep4 = await worker.run(opts.model_copy(update={"force": True}))
    assert rep4.processed == 2
    assert rep4.skipped == 0
    assert len(fake.calls) == 5


@pytest.mark.asyncio
async def test_batch_worker_failure_isolation_and_staging_cleanup(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    stage_dir = tmp_path / "stage"
    manifest_path = out_dir / "manifest.json"
    in_dir.mkdir(parents=True)
    (in_dir / "01_ok.pdf").write_bytes(b"%PDF-1.4\n%good\n")
    (in_dir / "02_bad.pdf").write_bytes(b"%PDF-1.4\n%CORRUPT_TRIGGER\n")
    (in_dir / "03_ok.pdf").write_bytes(b"%PDF-1.4\n%good2\n")

    fake = _FakeRepairService(fail_names={"CORRUPT_TRIGGER"})
    worker = BatchWorkerService(repair_service=fake)
    opts = BatchOptions(
        input_dir=in_dir,
        output_dir=out_dir,
        staging_dir=stage_dir,
        manifest_path=manifest_path,
    )

    rep = await worker.run(opts)
    assert rep.processed == 2
    assert rep.failed == 1
    assert list(stage_dir.iterdir()) == []

    manifest = load_manifest(manifest_path, in_dir, out_dir)
    assert manifest.entries["01_ok.pdf"].status == BatchItemStatus.DONE
    assert manifest.entries["02_bad.pdf"].status == BatchItemStatus.FAILED
    assert "Simulated corrupt PDF failure" in (manifest.entries["02_bad.pdf"].error_message or "")
    assert manifest.entries["03_ok.pdf"].status == BatchItemStatus.DONE


@pytest.mark.asyncio
async def test_batch_worker_queue_dry_run_max_files_and_path_traversal(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    stage_dir = tmp_path / "stage"
    in_dir.mkdir(parents=True)
    (in_dir / "a.pdf").write_bytes(b"%PDF-1.4\n%a\n")
    (in_dir / "sub").mkdir()
    (in_dir / "sub" / "b.pdf").write_bytes(b"%PDF-1.4\n%b\n")

    q_path = tmp_path / "queue.json"
    q_path.write_text(
        json.dumps(
            {
                "items": [
                    {"relative_path": "a.pdf", "file_id": "id_a", "language": "pt"},
                    {"relative_path": "sub/b.pdf", "file_id": "id_b", "language": "en"},
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded_q = load_batch_queue(q_path)
    assert len(loaded_q) == 2

    fake = _FakeRepairService()
    worker = BatchWorkerService(repair_service=fake)

    # Dry run creates zero outputs and zero OCR calls
    dry_rep = await worker.run(
        BatchOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            staging_dir=stage_dir,
            manifest_path=out_dir / "manifest.json",
            queue_path=q_path,
            dry_run=True,
        )
    )
    assert dry_rep.dry_run is True
    assert len(dry_rep.items) == 2
    assert len(fake.calls) == 0

    # Max files = 1 runs only first item with its queue-level language override ('pt')
    max_rep = await worker.run(
        BatchOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            staging_dir=stage_dir,
            manifest_path=out_dir / "manifest.json",
            queue_path=q_path,
            max_files=1,
        )
    )
    assert max_rep.processed == 1
    assert fake.calls[0][2] == "pt"

    # Reject path traversal and absolute escape in queue
    for bad_rel in ("../escape.pdf", "/etc/passwd.pdf", "C:\\escape.pdf"):
        bad_q = tmp_path / "bad_queue.json"
        bad_q.write_text(json.dumps([bad_rel]), encoding="utf-8")
        with pytest.raises(BatchWorkerError):
            await worker.run(
                BatchOptions(
                    input_dir=in_dir,
                    output_dir=out_dir,
                    staging_dir=stage_dir,
                    manifest_path=out_dir / "manifest.json",
                    queue_path=bad_q,
                )
            )


def test_colab_notebook_structure_is_valid_nbformat4() -> None:
    nb_path = Path(__file__).resolve().parents[2] / "notebooks" / "colab_batch_worker.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 5
    joined = "\n".join("".join(c.get("source", [])) for c in code_cells)
    for token in (
        "#@param",
        "flip2pdf[colab]",
        "CUDAExecutionProvider",
        "flip2pdf",
        "batch-run",
        "runtime.unassign()",
    ):
        assert token in joined
