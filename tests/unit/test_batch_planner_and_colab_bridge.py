"""Offline unit tests for BatchPlannerService, manifest merge, and ColabBridgeService."""

from __future__ import annotations

import gzip
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from flip2pdf.domain.batch import (
    BatchItemStatus,
    BatchManifest,
    BatchManifestEntry,
    BatchQueueItem,
    load_manifest,
    merge_shard_manifests,
    save_manifest_atomic,
)
from flip2pdf.domain.planner import GpuTier
from flip2pdf.services.batch_planner import BatchPlannerService
from flip2pdf.services.colab_bridge import (
    ColabBridgeService,
    CommandResult,
    windows_to_wsl_path,
)


class _FakeRunner:
    """Offline mock CommandRunner simulating WSL + colab CLI + ssh/scp."""

    def __init__(self, *, fail_tiers: set[str] | None = None, fail_repair: bool = False) -> None:
        self.calls: list[tuple[str, ...]] = []
        self._fail_tiers = fail_tiers or set()
        self._fail_repair = fail_repair

    async def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout_s: float = 0.0,
    ) -> CommandResult:
        cmd_tuple = tuple(argv)
        self.calls.append(cmd_tuple)
        joined = " ".join(cmd_tuple)

        if "sessions" in cmd_tuple:
            return CommandResult(
                returncode=0, stdout="[colab] No active sessions found on server.\n"
            )
        if "usage" in cmd_tuple:
            return CommandResult(
                returncode=0,
                stdout=(
                    "Current balance: 531.73 compute units\n"
                    "Usage rate: 0.00/hr\nActive assignments: 0\n"
                ),
            )
        if "ssh-keygen" in (stdin_text or "") or "ssh-keygen" in joined:
            return CommandResult(returncode=0, stdout="/home/andre/.ssh/id_ed25519\n")
        if " new " in f" {joined} " or "colab new" in joined:
            for tier in self._fail_tiers:
                if tier in cmd_tuple:
                    return CommandResult(returncode=1, stderr=f"Error 503 Unavailable for {tier}")
            return CommandResult(returncode=0, stdout="[colab] Session READY.\n")
        if " exec " in f" {joined} " or "colab exec" in joined:
            assert stdin_text is not None and "CUDAExecutionProvider" in stdin_text
            return CommandResult(returncode=0, stdout="CUDA_OK ['CUDAExecutionProvider']\n")
        if " stop " in f" {joined} " or "colab stop" in joined:
            return CommandResult(returncode=0, stdout="[colab] Session terminated.\n")

        shell_cmd = (stdin_text or "").strip()
        if shell_cmd.startswith("ssh "):
            if "flip2pdf repair" in shell_cmd:
                if self._fail_repair:
                    return CommandResult(returncode=1, stderr="Simulated OCR GPU error")
                payload = {
                    "total_pages": 4,
                    "pages_repaired": 1,
                    "class_counts": {"image_only": 1, "vector_clean": 3},
                }
                return CommandResult(returncode=0, stdout=json.dumps(payload))
            return CommandResult(returncode=0, stdout="")

        if shell_cmd.startswith("scp "):
            raw_dst = shell_cmd.rsplit(" ", 1)[-1].strip("'")
            if not raw_dst.startswith("root@colab-runtime:"):
                dst_path = Path(raw_dst)
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                if raw_dst.endswith(".ir.json"):
                    dst_path.write_text('{"source_id": "test", "pages": []}', encoding="utf-8")
                else:
                    dst_path.write_bytes(b"%PDF-1.4\n%repaired_via_ssh\n")
            return CommandResult(returncode=0, stdout="")

        return CommandResult(returncode=0, stdout="")


def test_windows_to_wsl_path_conversion() -> None:
    assert windows_to_wsl_path(Path(r"D:\Program_boy\Github\DnD5e\test.pdf")) == (
        "/mnt/d/Program_boy/Github/DnD5e/test.pdf"
    )
    assert windows_to_wsl_path(Path("/tmp/work/out.pdf")) == "/tmp/work/out.pdf"


def test_planner_gpu_selection_and_lpt_balancing(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    q_path = tmp_path / "queue.json"

    items = [
        BatchQueueItem(relative_path="small_a.pdf", pages=10, size_bytes=1_000_000),
        BatchQueueItem(relative_path="small_b.pdf", pages=12, size_bytes=1_200_000),
        BatchQueueItem(relative_path="already_done.pdf", pages=200, size_bytes=20_000_000),
    ]
    q_path.write_text(
        json.dumps({"items": [it.model_dump() for it in items]}),
        encoding="utf-8",
    )
    # Mark already_done.pdf as DONE so planner excludes it
    save_manifest_atomic(
        BatchManifest(
            input_dir=str(in_dir),
            output_dir=str(out_dir),
            entries={
                "already_done.pdf": BatchManifestEntry(
                    relative_path="already_done.pdf",
                    status=BatchItemStatus.DONE,
                )
            },
        ),
        out_dir / "manifest.json",
    )

    planner = BatchPlannerService()
    small_plan = planner.plan(
        in_dir,
        out_dir,
        queue_path=q_path,
        policy="balanced",
        max_workers=3,
        inspect_local_pdfs=False,
    )
    assert small_plan.already_done_files == 1
    assert small_plan.total_pending_files == 2
    assert small_plan.total_pages == 22
    assert small_plan.recommended_gpu == "T4"
    assert small_plan.recommended_workers == 1

    # Heavy workload (> 180 min on T4): promotes to A100 + scales to multiple LPT shards
    heavy_items = [
        BatchQueueItem(
            relative_path=f"book_{batch_idx}_{idx:02d}.pdf",
            pages=p,
            size_bytes=p * 100_000,
        )
        for batch_idx in range(6)
        for idx, p in enumerate((400, 350, 300, 250, 200, 150, 100, 80), start=1)
    ]  # 10,980 unique pages across 48 PDFs
    q_heavy = tmp_path / "heavy.json"
    q_heavy.write_text(
        json.dumps({"items": [it.model_dump() for it in heavy_items]}),
        encoding="utf-8",
    )

    heavy_plan = planner.plan(
        in_dir,
        out_dir,
        queue_path=q_heavy,
        policy="balanced",
        max_workers=3,
        target_minutes=40.0,
        inspect_local_pdfs=False,
    )
    assert heavy_plan.recommended_gpu == "A100"
    assert heavy_plan.gpu_fallback_order == ("A100", "G4", "L4", "T4")
    assert heavy_plan.recommended_workers == 3
    shard_pages = [s.total_pages for s in heavy_plan.shards]
    assert max(shard_pages) - min(shard_pages) <= 400

    written = planner.write_shard_queues(heavy_plan, tmp_path / "shards")
    assert all(Path(s.queue_path).is_file() for s in written.shards)


def test_merge_shard_manifests_precedence(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    base_m = out_dir / "manifest.json"
    s1_m = out_dir / "manifest_s1.json"
    s2_m = out_dir / "manifest_s2.json"

    save_manifest_atomic(
        BatchManifest(
            input_dir=str(in_dir),
            output_dir=str(out_dir),
            entries={
                "a.pdf": BatchManifestEntry(
                    relative_path="a.pdf",
                    status=BatchItemStatus.FAILED,
                    updated_at="2026-12-01T00:00:00Z",
                )
            },
        ),
        base_m,
    )
    save_manifest_atomic(
        BatchManifest(
            input_dir=str(in_dir),
            output_dir=str(out_dir),
            entries={
                "a.pdf": BatchManifestEntry(
                    relative_path="a.pdf",
                    status=BatchItemStatus.DONE,
                    updated_at="2026-12-01T01:00:00Z",
                )
            },
        ),
        s1_m,
    )
    save_manifest_atomic(
        BatchManifest(
            input_dir=str(in_dir),
            output_dir=str(out_dir),
            entries={
                "b.pdf": BatchManifestEntry(
                    relative_path="b.pdf",
                    status=BatchItemStatus.DONE,
                    updated_at="2026-12-01T01:00:00Z",
                )
            },
        ),
        s2_m,
    )

    merged = merge_shard_manifests(base_m, [s1_m, s2_m], in_dir, out_dir)
    assert merged.entries["a.pdf"].status == BatchItemStatus.DONE
    assert merged.entries["b.pdf"].status == BatchItemStatus.DONE
    reloaded = load_manifest(base_m, in_dir, out_dir)
    assert len(reloaded.entries) == 2


@pytest.mark.asyncio
async def test_colab_bridge_zero_touch_ssh_and_gpu_fallback(tmp_path: Path) -> None:
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir(parents=True)
    (in_dir / "book1.pdf").write_bytes(b"%PDF-1.4\n%book1\n")
    (in_dir / "book2.pdf").write_bytes(b"%PDF-1.4\n%book2\n")

    runner = _FakeRunner(fail_tiers={"A100", "G4"})
    bridge = ColabBridgeService(runner=runner, use_wsl=False)

    status = await bridge.get_status()
    assert status.authenticated is True
    assert status.balance_cu == pytest.approx(531.73)

    planner = BatchPlannerService()
    plan = planner.plan(
        in_dir,
        out_dir,
        policy="speed",
        max_workers=1,
        inspect_local_pdfs=False,
    )
    cands: tuple[GpuTier, ...] = ("A100", "G4", "L4", "T4")
    plan = plan.model_copy(
        update={"shards": (plan.shards[0].model_copy(update={"gpu_candidates": cands}),)}
    )

    report = await bridge.run_plan(
        plan,
        in_dir,
        out_dir,
        transport="ssh",
        compress_ir=True,
        dry_run=False,
    )
    assert report.processed == 2
    assert report.failed == 0
    assert report.shard_gpus[1] == "L4"
    assert (out_dir / "book1.pdf").is_file()
    gz = out_dir / "book1.ir.json.gz"
    assert gz.is_file()
    assert "test" in gzip.decompress(gz.read_bytes()).decode("utf-8")
    assert any("stop" in c for c in runner.calls)

    # Error isolation & guaranteed colab stop on remote failure
    err_runner = _FakeRunner(fail_repair=True)
    err_bridge = ColabBridgeService(runner=err_runner, use_wsl=False)
    out_err = tmp_path / "out_err"
    err_plan = planner.plan(
        in_dir, out_err, policy="economy", max_workers=1, inspect_local_pdfs=False
    )
    err_report = await err_bridge.run_plan(err_plan, in_dir, out_err, dry_run=False)
    assert err_report.failed == 2
    assert any("stop" in c for c in err_runner.calls)


def test_parallel_colab_script_is_lf_clean() -> None:
    script = Path(__file__).resolve().parents[2] / "scripts" / "colab_wsl_parallel.sh"
    assert script.is_file()
    raw = script.read_bytes()
    assert b"\r\n" not in raw
    txt = raw.decode("utf-8")
    for tok in (
        "batch-plan",
        "batch-merge-manifests",
        "colab new -s",
        "colab drivemount -s",
        "trap cleanup EXIT",
    ):
        assert tok in txt
