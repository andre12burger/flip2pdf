"""Offline unit tests for Colab BatchWorkerService, ONNX CUDA>DML>CPU priority, and notebook."""

from __future__ import annotations

import gzip
import io
import json
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from flip2pdf.api.progress import BatchProgressReporter
from flip2pdf.domain.batch import (
    BatchItemStatus,
    BatchProgressEvent,
    load_batch_queue,
    load_manifest,
)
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
from flip2pdf.repositories.ocr import onnx_runtime
from flip2pdf.repositories.ocr.crop_preprocessor import PreprocessedCrop
from flip2pdf.repositories.ocr.onnx_recognizer import OnnxLatinTextRecognizer
from flip2pdf.repositories.ocr.onnx_runtime import (
    preload_cuda_runtime,
    resolve_rapid_engine_flags,
    select_onnx_providers,
)
from flip2pdf.repositories.pdf.optimizer import OptimizeOptions
from flip2pdf.services import batch_worker as batch_worker_mod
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


@pytest.mark.asyncio
async def test_batch_worker_emits_progress_events(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    stage_dir = tmp_path / "stage"
    in_dir.mkdir(parents=True)
    (in_dir / "doc1.pdf").write_bytes(b"%PDF-1.4\n%doc1\n")
    (in_dir / "doc2.pdf").write_bytes(b"%PDF-1.4\n%doc2\n")

    worker = BatchWorkerService(repair_service=_FakeRepairService())
    events: list[BatchProgressEvent] = []
    summary = await worker.run(
        BatchOptions(
            input_dir=in_dir,
            output_dir=out_dir,
            staging_dir=stage_dir,
            manifest_path=out_dir / "manifest.json",
        ),
        progress_callback=events.append,
    )

    assert summary.processed == 2
    assert [e.stage for e in events] == [
        "start",
        "item_start",
        "item_done",
        "item_start",
        "item_done",
        "complete",
    ]
    assert events[0].total == 2
    assert events[2].status == BatchItemStatus.DONE
    assert events[2].done_count == 1
    assert events[2].pages == 1
    assert events[-1].done_count == 2
    assert events[-1].failed_count == 0


def test_batch_progress_reporter_tty_and_non_tty_streams(
    capsys: pytest.CaptureFixture[str],
) -> None:
    non_tty_buf = io.StringIO()
    with BatchProgressReporter(stream=non_tty_buf, enabled=True, force_tty=False) as reporter:
        reporter(BatchProgressEvent(stage="start", total=2, skipped_count=1))
        reporter(BatchProgressEvent(stage="item_start", index=1, total=2, relative_path="a.pdf"))
        reporter(
            BatchProgressEvent(
                stage="item_done",
                index=1,
                total=2,
                relative_path="a.pdf",
                status=BatchItemStatus.DONE,
                pages=4,
                elapsed_seconds=8.0,
                avg_sec_per_page=2.0,
                done_count=1,
            )
        )
        reporter(
            BatchProgressEvent(
                stage="complete",
                index=2,
                total=2,
                elapsed_seconds=12.5,
                done_count=2,
                skipped_count=1,
            )
        )

    non_tty_out = non_tty_buf.getvalue()
    assert "\r" not in non_tty_out
    assert "[batch] start pending=2 skipped=1" in non_tty_out
    assert "[batch 1/2] done a.pdf (4p in 8.0s, 2.00s/p)" in non_tty_out
    assert "[batch] complete ok=2 fail=0 skip=1 total=2" in non_tty_out

    tty_buf = io.StringIO()
    with BatchProgressReporter(stream=tty_buf, enabled=True, force_tty=True) as tty_rep:
        tty_rep(BatchProgressEvent(stage="start", total=1))
        tty_rep(BatchProgressEvent(stage="item_start", index=1, total=1, relative_path="b.pdf"))
        tty_rep(
            BatchProgressEvent(
                stage="item_done",
                index=1,
                total=1,
                relative_path="b.pdf",
                status=BatchItemStatus.DONE,
                pages=2,
                elapsed_seconds=1.0,
                avg_sec_per_page=0.5,
                done_count=1,
            )
        )
        tty_rep(BatchProgressEvent(stage="complete", index=1, total=1, done_count=1))
    assert "batch-run" in tty_buf.getvalue()

    captured = capsys.readouterr()
    assert captured.out == ""


def test_preload_cuda_runtime_invokes_hook_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.preload_dlls = lambda: calls.append("preloaded")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(onnx_runtime, "_CUDA_PRELOADED", False)

    assert preload_cuda_runtime() is True
    assert preload_cuda_runtime() is True
    assert calls == ["preloaded"]


def test_onnx_recognizer_skips_det_on_compact_rescue_crop() -> None:
    recorded_calls: list[dict[str, object]] = []

    def _fake_engine(
        _img: object,
        *,
        use_det: bool = True,
        use_cls: bool = False,
        use_rec: bool = True,
        return_word_box: bool = False,
    ) -> SimpleNamespace:
        recorded_calls.append(
            {
                "use_det": use_det,
                "use_cls": use_cls,
                "use_rec": use_rec,
                "return_word_box": return_word_box,
            }
        )
        return SimpleNamespace(txts=["Fireball"], scores=[0.98], boxes=None, word_results=())

    recognizer = OnnxLatinTextRecognizer(device="cpu")
    recognizer._engines["en"] = _fake_engine

    compact_img = np.zeros((72, 220, 3), dtype=np.uint8)
    compact_meta = PreprocessedCrop(
        crop_x0=10,
        crop_y0=20,
        crop_x1=120,
        crop_y1=56,
        scale_x=2.0,
        scale_y=2.0,
        inverted=False,
        width=220,
        height=72,
    )
    words = recognizer._recognize_crop_sync(compact_img, compact_meta, "en")
    assert len(words) == 1
    assert words[0].text == "Fireball"
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["use_det"] is False

    tall_img = np.zeros((160, 220, 3), dtype=np.uint8)
    recognizer._recognize_crop_sync(tall_img, compact_meta.model_copy(update={"height": 160}), "en")
    assert recorded_calls[1]["use_det"] is True


def test_colab_wsl_batch_script_is_valid() -> None:
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "colab_wsl_batch.sh"
    assert script_path.is_file()
    raw = script_path.read_bytes()
    assert b"\r\n" not in raw, "Shell scripts must use LF line endings for WSL/Linux."
    text = raw.decode("utf-8")
    for token in (
        "set -euo pipefail",
        'NEW_ARGS=(new -s "${SESSION_NAME}" --gpu "${GPU_TYPE}")',
        "colab drivemount -s",
        "colab exec -s",
        "--timeout 0",
        "colab stop -s",
        "onnxruntime-gpu",
        "CUDAExecutionProvider",
        '"flip2pdf",',
        '"batch-run",',
        "trap cleanup EXIT",
    ):
        assert token in text


@pytest.mark.asyncio
async def test_batch_worker_avoids_prehashing_non_done_or_beyond_max_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    stage_dir = tmp_path / "stage"
    in_dir.mkdir(parents=True)
    for idx in range(1, 5):
        (in_dir / f"0{idx}.pdf").write_bytes(f"%PDF-1.4\n%file{idx}\n".encode("ascii"))

    hashed_paths: list[Path] = []
    orig_sha256 = batch_worker_mod._sha256_file

    def _spy_sha256(path: Path) -> str:
        hashed_paths.append(path)
        return orig_sha256(path)

    monkeypatch.setattr(batch_worker_mod, "_sha256_file", _spy_sha256)

    worker = BatchWorkerService(repair_service=_FakeRepairService())
    opts = BatchOptions(
        input_dir=in_dir,
        output_dir=out_dir,
        staging_dir=stage_dir,
        manifest_path=out_dir / "manifest.json",
    )

    rep1 = await worker.run(opts.model_copy(update={"max_files": 2}))
    assert rep1.processed == 2
    assert len(hashed_paths) == 2
    assert all(p.is_relative_to(stage_dir) for p in hashed_paths)

    hashed_paths.clear()
    rep2 = await worker.run(opts.model_copy(update={"max_files": 1}))
    assert rep2.processed == 1
    assert rep2.skipped == 2
    assert hashed_paths == [
        in_dir / "01.pdf",
        in_dir / "02.pdf",
        next(p for p in hashed_paths if p.is_relative_to(stage_dir)),
    ]
    assert not any(p.name == "04.pdf" for p in hashed_paths)


def test_onnx_recognizer_unpack_handles_wordinfo_and_misaligned_word_results() -> None:
    word_info_like = SimpleNamespace(words=[["Arcane", "Bolt"]], line_txt_len=11.0)
    out_wordinfo = SimpleNamespace(
        txts=("Arcane Bolt",),
        scores=(0.95,),
        boxes=[[[10.0, 10.0], [110.0, 10.0], [110.0, 30.0], [10.0, 30.0]]],
        word_results=(word_info_like,),
    )
    lines_wi = OnnxLatinTextRecognizer._unpack_output(out_wordinfo, TextProvenance.OCR_PASS1)
    assert len(lines_wi) == 1
    assert [w.text for w in lines_wi[0].words] == ["Arcane", "Bolt"]

    out_misaligned = SimpleNamespace(
        txts=("First line", "Second line"),
        scores=(0.9, 0.92),
        boxes=[
            [[0.0, 0.0], [100.0, 0.0], [100.0, 20.0], [0.0, 20.0]],
            [[0.0, 30.0], [100.0, 30.0], [100.0, 50.0], [0.0, 50.0]],
        ],
        word_results=([("Only", 0.9, [[0.0, 0.0], [40.0, 0.0], [40.0, 20.0], [0.0, 20.0]])],),
    )
    lines_mis = OnnxLatinTextRecognizer._unpack_output(out_misaligned, TextProvenance.OCR_PASS1)
    assert len(lines_mis) == 2
    assert [w.text for w in lines_mis[0].words] == ["First", "line"]
    assert [w.text for w in lines_mis[1].words] == ["Second", "line"]

    out_valid = SimpleNamespace(
        txts=("Fireball",),
        scores=(0.99,),
        boxes=[[[10.0, 10.0], [80.0, 10.0], [80.0, 30.0], [10.0, 30.0]]],
        word_results=(
            [("Fireball", 0.99, [[10.0, 10.0], [80.0, 10.0], [80.0, 30.0], [10.0, 30.0]])],
        ),
    )
    lines_ok = OnnxLatinTextRecognizer._unpack_output(out_valid, TextProvenance.OCR_PASS1)
    assert len(lines_ok) == 1
    assert len(lines_ok[0].words) == 1
    assert lines_ok[0].words[0].text == "Fireball"
    assert lines_ok[0].words[0].confidence == pytest.approx(0.99)
    assert lines_ok[0].words[0].bbox.x1 == pytest.approx(80.0)
