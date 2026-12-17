"""Zero-touch Windows -> WSL2 Google Colab orchestration bridge over colab ssh / scp."""

from __future__ import annotations

import asyncio
import gzip
import json
import re
import shlex
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import structlog
from pydantic import BaseModel, ConfigDict, Field

from flip2pdf import __version__
from flip2pdf.domain.batch import (
    BatchItemStatus,
    BatchManifest,
    BatchManifestEntry,
    atomic_write_bytes,
    load_manifest,
    merge_shard_manifests,
    save_manifest_atomic,
    validate_relative_batch_path,
)
from flip2pdf.domain.exceptions import BatchWorkerError
from flip2pdf.domain.planner import BatchExecutionPlan, ColabTransport, GpuTier, ShardPlan

logger = structlog.get_logger(__name__)
DEFAULT_COLAB_REF = f"v{__version__}"

_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", re.IGNORECASE)
_ASSIGN_RE = re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)
_WIN_DRIVE_PATH_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


class CommandResult(BaseModel):
    """Result captured from an async subprocess command execution."""

    model_config = ConfigDict(frozen=True)

    returncode: int
    stdout: str = ""
    stderr: str = ""


class ColabStatus(BaseModel):
    """Non-interactive Google Colab CLI authentication and quota snapshot."""

    model_config = ConfigDict(frozen=True)

    authenticated: bool
    balance_cu: float | None = None
    usage_rate_per_hr: float | None = None
    active_assignments: int = 0
    raw_sessions: str = ""
    raw_usage: str = ""


class ColabRunReport(BaseModel):
    """Structured summary produced after running a planned batch across Colab workers."""

    model_config = ConfigDict(frozen=True)

    transport: ColabTransport
    dry_run: bool
    total_shards: int = Field(default=0, ge=0)
    processed: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    shard_sessions: dict[int, str] = Field(default_factory=dict)
    shard_gpus: dict[int, str] = Field(default_factory=dict)
    manifest_path: str
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    errors: tuple[str, ...] = ()


class CommandRunner(Protocol):
    """Async command execution abstraction enabling deterministic offline testing."""

    async def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout_s: float = 0.0,
    ) -> CommandResult: ...


class SubprocessCommandRunner:
    """Async subprocess runner closing stdin when unused so CLI tools never hang."""

    async def run(
        self,
        argv: Sequence[str],
        *,
        stdin_text: str | None = None,
        timeout_s: float = 0.0,
    ) -> CommandResult:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            stdin=(
                asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdin_bytes = stdin_text.encode("utf-8") if stdin_text is not None else None
        try:
            coro = proc.communicate(input=stdin_bytes)
            out_b, err_b = (
                await asyncio.wait_for(coro, timeout=timeout_s) if timeout_s > 0 else await coro
            )
        except TimeoutError as exc:
            proc.kill()
            await proc.wait()
            raise BatchWorkerError(
                f"Command timed out after {timeout_s}s: {' '.join(argv)}"
            ) from exc
        return CommandResult(
            returncode=int(proc.returncode or 0),
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
        )


def windows_to_wsl_path(path: Path) -> str:
    """Convert a Windows path like D:\\foo\\bar into /mnt/d/foo/bar (idempotent on POSIX)."""
    raw = str(path)
    m = _WIN_DRIVE_PATH_RE.match(raw)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    if re.match(r"^[A-Za-z]:$", raw):
        return f"/mnt/{raw[0].lower()}"
    return raw.replace("\\", "/")


def _extract_json_payload(stdout: str) -> dict[str, Any]:
    start = stdout.find("{")
    end = stdout.rfind("}")
    if start < 0 or end <= start:
        raise BatchWorkerError(f"Expected JSON output from remote repair, got: {stdout[:300]!r}")
    data: Any = json.loads(stdout[start : end + 1])
    if not isinstance(data, dict):
        raise BatchWorkerError("Remote repair JSON payload must be an object.")
    return data


class ColabBridgeService:
    """Orchestrates zero-touch Colab GPU execution over WSL2 + colab ssh/scp."""

    def __init__(
        self,
        runner: CommandRunner | None = None,
        wsl_distro: str = "Ubuntu-24.04",
        use_wsl: bool | None = None,
    ) -> None:
        self._runner: CommandRunner = runner or SubprocessCommandRunner()
        self._wsl_distro = wsl_distro
        self._use_wsl = (sys.platform == "win32") if use_wsl is None else use_wsl

    def _colab_argv(self, *args: str) -> list[str]:
        if self._use_wsl:
            return ["wsl", "-d", self._wsl_distro, "--", "colab", *args]
        return ["colab", *args]

    def _shell_stdin_argv(self) -> list[str]:
        if self._use_wsl:
            return ["wsl", "-d", self._wsl_distro, "--", "bash", "-s"]
        return ["bash", "-s"]

    def _ssh_base_args(self, session_name: str, key_path: str) -> list[str]:
        return [
            "-i",
            key_path,
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            f"ProxyCommand=colab ssh --proxy-mode -s {shlex.quote(session_name)}",
        ]

    async def get_status(self) -> ColabStatus:
        """Read Colab CLI auth status and compute unit balance non-interactively."""
        sess_res = await self._runner.run(self._colab_argv("sessions"), timeout_s=20.0)
        usage_res = await self._runner.run(self._colab_argv("usage"), timeout_s=20.0)

        combined_usage = f"{usage_res.stdout}\n{usage_res.stderr}".strip()
        combined_sess = f"{sess_res.stdout}\n{sess_res.stderr}".strip()

        bal_m = _BALANCE_RE.search(combined_usage)
        rate_m = _RATE_RE.search(combined_usage)
        assign_m = _ASSIGN_RE.search(combined_usage)
        auth_ok = (
            usage_res.returncode == 0
            and sess_res.returncode == 0
            and "To authorize colab-cli" not in combined_usage
            and "To authorize colab-cli" not in combined_sess
        )
        return ColabStatus(
            authenticated=auth_ok,
            balance_cu=float(bal_m.group(1)) if bal_m else None,
            usage_rate_per_hr=float(rate_m.group(1)) if rate_m else None,
            active_assignments=int(assign_m.group(1)) if assign_m else 0,
            raw_sessions=combined_sess,
            raw_usage=combined_usage,
        )

    async def ensure_ssh_key(self) -> str:
        """Ensure an Ed25519 key exists inside the WSL/Linux environment (non-interactive)."""
        script = (
            'mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh" && '
            'KEY="$HOME/.ssh/id_ed25519" && '
            '[ -f "$KEY" ] || ssh-keygen -q -t ed25519 -N "" -f "$KEY" && '
            'printf "%s\\n" "$KEY"\n'
        )
        res = await self._runner.run(self._shell_stdin_argv(), stdin_text=script, timeout_s=20.0)
        if res.returncode != 0:
            raise BatchWorkerError(
                f"Failed to provision Ed25519 SSH key for Colab bridge: {res.stderr or res.stdout}"
            )
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        return lines[-1] if lines else "~/.ssh/id_ed25519"

    async def provision_with_fallback(
        self,
        session_name: str,
        gpu_candidates: Sequence[GpuTier],
        *,
        high_mem: bool = False,
    ) -> GpuTier:
        """Try each GPU tier in order until Colab allocates the named session."""
        if not gpu_candidates:
            raise BatchWorkerError("gpu_candidates must contain at least one GPU tier.")
        failures: list[str] = []
        for tier in gpu_candidates:
            argv = self._colab_argv("new", "-s", session_name, "--gpu", tier)
            if high_mem and tier not in ("L4",):
                argv.append("--high-mem")
            res = await self._runner.run(argv, timeout_s=180.0)
            if res.returncode == 0:
                logger.info("colab_session_provisioned", session=session_name, gpu=tier)
                return tier
            msg = (res.stderr or res.stdout).strip()
            failures.append(f"{tier}: rc={res.returncode} ({msg[:160]})")
            logger.warning(
                "colab_gpu_tier_failed_fallback",
                session=session_name,
                gpu=tier,
                returncode=res.returncode,
            )
        raise BatchWorkerError(
            f"All GPU tiers failed for session '{session_name}': {'; '.join(failures)}"
        )

    async def stop_session(self, session_name: str) -> None:
        """Terminate a named Colab session best-effort."""
        res = await self._runner.run(self._colab_argv("stop", "-s", session_name), timeout_s=60.0)
        if res.returncode != 0:
            logger.warning(
                "colab_stop_failed",
                session=session_name,
                stderr=(res.stderr or res.stdout).strip()[:200],
            )

    async def install_runtime(
        self,
        session_name: str,
        *,
        flip2pdf_ref: str = DEFAULT_COLAB_REF,
    ) -> None:
        """Install flip2pdf[colab] + onnxruntime-gpu and verify CUDAExecutionProvider."""
        logger.info(
            "colab_runtime_install_start",
            session=session_name,
            flip2pdf_ref=flip2pdf_ref,
        )
        pkg = f"flip2pdf[colab] @ git+https://github.com/andre12burger/flip2pdf.git@{flip2pdf_ref}"
        install_script = "\n".join(
            [
                "import subprocess, sys",
                f"pkg = {pkg!r}",
                'subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)',
                (
                    'subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", '
                    '"onnxruntime"], check=False)'
                ),
                (
                    'subprocess.run([sys.executable, "-m", "pip", "install", "-q", '
                    '"--no-cache-dir", "--force-reinstall", "onnxruntime-gpu"], check=True)'
                ),
                "verify_code = (",
                '    "import onnxruntime as ort; "',
                '    "from flip2pdf.repositories.ocr.onnx_runtime import preload_cuda_runtime, '
                'select_onnx_providers; "',
                '    "preload_cuda_runtime(); "',
                '    "avail = ort.get_available_providers(); "',
                '    "assert \\"CUDAExecutionProvider\\" in avail, f\\"CUDA missing: {avail}\\"; "',
                '    "sel = select_onnx_providers(device=\\"cuda\\", available_providers=avail); "',
                '    "print(\\"CUDA_OK\\", sel)"',
                ")",
                'subprocess.run([sys.executable, "-c", verify_code], check=True)',
            ]
        )
        res = await self._runner.run(
            self._colab_argv("exec", "-s", session_name, "--timeout", "0"),
            stdin_text=install_script,
            timeout_s=600.0,
        )
        if res.returncode != 0:
            raise BatchWorkerError(
                f"Failed to install/verify CUDA runtime on '{session_name}': "
                f"{res.stderr or res.stdout}"
            )

    async def _run_ssh_cmd(
        self, session_name: str, key_path: str, remote_cmd: str
    ) -> CommandResult:
        opts = shlex.join(self._ssh_base_args(session_name, key_path))
        full = f"ssh {opts} root@colab-runtime {shlex.quote(remote_cmd)}\n"
        return await self._runner.run(self._shell_stdin_argv(), stdin_text=full, timeout_s=0.0)

    async def _run_scp_upload(
        self,
        session_name: str,
        key_path: str,
        local_path: Path,
        remote_path: str,
    ) -> CommandResult:
        opts = shlex.join(self._ssh_base_args(session_name, key_path))
        wsl_src = windows_to_wsl_path(local_path.resolve()) if self._use_wsl else str(local_path)
        full = (
            f"scp {opts} {shlex.quote(wsl_src)} "
            f"{shlex.quote(f'root@colab-runtime:{remote_path}')}\n"
        )
        return await self._runner.run(self._shell_stdin_argv(), stdin_text=full, timeout_s=300.0)

    async def _run_scp_download(
        self,
        session_name: str,
        key_path: str,
        remote_path: str,
        local_path: Path,
    ) -> CommandResult:
        opts = shlex.join(self._ssh_base_args(session_name, key_path))
        wsl_dst = windows_to_wsl_path(local_path) if self._use_wsl else str(local_path)
        full = (
            f"scp {opts} {shlex.quote(f'root@colab-runtime:{remote_path}')} "
            f"{shlex.quote(wsl_dst)}\n"
        )
        return await self._runner.run(self._shell_stdin_argv(), stdin_text=full, timeout_s=300.0)

    async def run_shard_ssh(
        self,
        shard: ShardPlan,
        input_dir: Path,
        output_dir: Path,
        *,
        flip2pdf_ref: str = DEFAULT_COLAB_REF,
        default_language: str = "en",
        optimize: bool = True,
        generate_toc: bool = False,
        compress_images: bool = False,
        deep_check: bool = True,
        save_ir: bool = True,
        compress_ir: bool = True,
    ) -> tuple[GpuTier, int, int, int, tuple[str, ...]]:
        """Process all items of one ShardPlan over zero-touch colab ssh/scp and stop VM."""
        manifest_path = (
            Path(shard.manifest_path)
            if shard.manifest_path
            else output_dir / f"manifest_shard_{shard.shard_index}.json"
        )
        manifest = await asyncio.to_thread(load_manifest, manifest_path, input_dir, output_dir)
        entries: dict[str, BatchManifestEntry] = dict(manifest.entries)

        if not shard.items:
            return shard.gpu_candidates[0], 0, 0, 0, ()

        key_path = await self.ensure_ssh_key()
        used_gpu = await self.provision_with_fallback(shard.session_name, shard.gpu_candidates)
        processed = 0
        failed = 0
        skipped = 0
        errors: list[str] = []

        try:
            await self.install_runtime(shard.session_name, flip2pdf_ref=flip2pdf_ref)

            for item in shard.items:
                t0 = time.perf_counter()
                norm_rel, src_pdf = validate_relative_batch_path(input_dir, item.relative_path)
                _, dst_pdf = validate_relative_batch_path(output_dir, norm_rel)
                existing = entries.get(norm_rel)

                if (
                    existing is not None
                    and existing.status == BatchItemStatus.DONE
                    and dst_pdf.is_file()
                ):
                    skipped += 1
                    continue

                remote_dir = f"/content/work/{shard.shard_index}_{uuid4().hex[:10]}"
                remote_in = f"{remote_dir}/in.pdf"
                remote_out = f"{remote_dir}/out.pdf"
                remote_ir = f"{remote_dir}/out.ir.json"
                item_lang = item.language or default_language

                try:
                    if not src_pdf.is_file():
                        raise FileNotFoundError(f"Source PDF not found: {src_pdf}")

                    mk_res = await self._run_ssh_cmd(
                        shard.session_name, key_path, f"mkdir -p {shlex.quote(remote_dir)}"
                    )
                    if mk_res.returncode != 0:
                        raise BatchWorkerError(f"Remote mkdir failed: {mk_res.stderr}")

                    up_res = await self._run_scp_upload(
                        shard.session_name, key_path, src_pdf, remote_in
                    )
                    if up_res.returncode != 0:
                        raise BatchWorkerError(f"scp upload failed: {up_res.stderr}")

                    repair_parts = [
                        "FLIP2PDF_DEVICE=cuda",
                        "PYTHONUNBUFFERED=1",
                        "flip2pdf",
                        "repair",
                        shlex.quote(remote_in),
                        "-o",
                        shlex.quote(remote_out),
                        "--lang",
                        shlex.quote(item_lang),
                    ]
                    if optimize:
                        repair_parts.append("--optimize")
                    if generate_toc:
                        repair_parts.append("--generate-toc")
                    if compress_images:
                        repair_parts.append("--compress-images")
                    if not deep_check:
                        repair_parts.append("--no-deep-check")
                    if save_ir:
                        repair_parts.extend(["--save-ir", shlex.quote(remote_ir)])

                    rep_res = await self._run_ssh_cmd(
                        shard.session_name, key_path, " ".join(repair_parts)
                    )
                    if rep_res.returncode != 0:
                        raise BatchWorkerError(
                            f"Remote flip2pdf repair failed: {rep_res.stderr or rep_res.stdout}"
                        )
                    report_json = _extract_json_payload(rep_res.stdout)

                    with tempfile.TemporaryDirectory(prefix="flip2pdf_ssh_out_") as td:
                        td_path = Path(td)
                        local_stage_pdf = td_path / "out.pdf"
                        dl_pdf = await self._run_scp_download(
                            shard.session_name, key_path, remote_out, local_stage_pdf
                        )
                        if dl_pdf.returncode != 0:
                            raise BatchWorkerError(f"scp download PDF failed: {dl_pdf.stderr}")
                        await asyncio.to_thread(
                            atomic_write_bytes, dst_pdf, local_stage_pdf.read_bytes(), ".pdf_out_"
                        )

                        final_ir_path: str | None = None
                        if save_ir:
                            local_stage_ir = td_path / "out.ir.json"
                            dl_ir = await self._run_scp_download(
                                shard.session_name, key_path, remote_ir, local_stage_ir
                            )
                            if dl_ir.returncode == 0 and local_stage_ir.is_file():
                                stem_rel = (
                                    norm_rel[:-4] if norm_rel.lower().endswith(".pdf") else norm_rel
                                )
                                ir_rel = (
                                    f"{stem_rel}.ir.json.gz"
                                    if compress_ir
                                    else f"{stem_rel}.ir.json"
                                )
                                _, ir_dst = validate_relative_batch_path(output_dir, ir_rel)
                                ir_bytes = await asyncio.to_thread(local_stage_ir.read_bytes)
                                if compress_ir:
                                    ir_bytes = await asyncio.to_thread(gzip.compress, ir_bytes, 6)
                                await asyncio.to_thread(
                                    atomic_write_bytes, ir_dst, ir_bytes, ".ir_out_"
                                )
                                final_ir_path = str(ir_dst)

                    processed += 1
                    entry = BatchManifestEntry(
                        relative_path=norm_rel,
                        file_id=item.file_id,
                        status=BatchItemStatus.DONE,
                        output_pdf=str(dst_pdf),
                        ir_path=final_ir_path,
                        total_pages=int(report_json.get("total_pages", 0)),
                        class_counts=dict(report_json.get("class_counts", {})),
                        pages_repaired=int(report_json.get("pages_repaired", 0)),
                        elapsed_seconds=round(time.perf_counter() - t0, 3),
                        updated_at=datetime.now(UTC).isoformat(),
                    )
                except Exception as exc:
                    failed += 1
                    errors.append(f"{norm_rel}: {exc}")
                    logger.error("colab_ssh_item_failed", relative_path=norm_rel, error=str(exc))
                    entry = BatchManifestEntry(
                        relative_path=norm_rel,
                        file_id=item.file_id,
                        status=BatchItemStatus.FAILED,
                        elapsed_seconds=round(time.perf_counter() - t0, 3),
                        error_message=str(exc),
                        updated_at=datetime.now(UTC).isoformat(),
                    )
                finally:
                    await self._run_ssh_cmd(
                        shard.session_name, key_path, f"rm -rf {shlex.quote(remote_dir)}"
                    )

                entries[norm_rel] = entry
                updated_manifest = BatchManifest(
                    input_dir=str(input_dir.resolve()),
                    output_dir=str(output_dir.resolve()),
                    updated_at=datetime.now(UTC).isoformat(),
                    entries=dict(entries),
                )
                await asyncio.to_thread(save_manifest_atomic, updated_manifest, manifest_path)
        finally:
            await self.stop_session(shard.session_name)

        return used_gpu, processed, failed, skipped, tuple(errors)

    async def run_plan(
        self,
        plan: BatchExecutionPlan,
        input_dir: Path,
        output_dir: Path,
        *,
        transport: ColabTransport = "ssh",
        flip2pdf_ref: str = DEFAULT_COLAB_REF,
        default_language: str = "en",
        optimize: bool = True,
        generate_toc: bool = False,
        compress_images: bool = False,
        compress_ir: bool = True,
        dry_run: bool = False,
    ) -> ColabRunReport:
        """Execute a BatchExecutionPlan across Colab GPU workers and merge manifests."""
        t0 = time.perf_counter()
        base_manifest = output_dir / "manifest.json"
        if dry_run or not plan.shards or plan.total_pending_files == 0:
            return ColabRunReport(
                transport=transport,
                dry_run=dry_run,
                total_shards=len(plan.shards),
                shard_sessions={s.shard_index: s.session_name for s in plan.shards},
                shard_gpus={s.shard_index: s.gpu_candidates[0] for s in plan.shards},
                manifest_path=str(base_manifest.resolve()),
                elapsed_seconds=round(time.perf_counter() - t0, 3),
            )

        if transport != "ssh":
            raise BatchWorkerError(
                "Non-interactive headless execution requires transport='ssh'; "
                "use scripts/colab_wsl_parallel.sh for interactive Drive TTY mounts."
            )

        shards_dir = output_dir / "_shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        hydrated: list[ShardPlan] = []
        for s in plan.shards:
            m_path = s.manifest_path or str(
                (shards_dir / f"manifest_shard_{s.shard_index}.json").resolve()
            )
            hydrated.append(s.model_copy(update={"manifest_path": m_path}))

        results = await asyncio.gather(
            *(
                self.run_shard_ssh(
                    shard,
                    input_dir,
                    output_dir,
                    flip2pdf_ref=flip2pdf_ref,
                    default_language=default_language,
                    optimize=optimize,
                    generate_toc=generate_toc,
                    compress_images=compress_images,
                    deep_check=plan.deep_check,
                    save_ir=plan.save_ir,
                    compress_ir=compress_ir,
                )
                for shard in hydrated
            )
        )

        shard_sessions: dict[int, str] = {}
        shard_gpus: dict[int, str] = {}
        total_proc = 0
        total_fail = 0
        total_skip = 0
        all_errors: list[str] = []
        shard_manifest_paths = [Path(s.manifest_path) for s in hydrated]

        for shard, (used_gpu, proc, fail, skip, errs) in zip(hydrated, results, strict=True):
            shard_sessions[shard.shard_index] = shard.session_name
            shard_gpus[shard.shard_index] = used_gpu
            total_proc += proc
            total_fail += fail
            total_skip += skip
            all_errors.extend(errs)

        await asyncio.to_thread(
            merge_shard_manifests,
            base_manifest,
            shard_manifest_paths,
            input_dir,
            output_dir,
        )

        return ColabRunReport(
            transport=transport,
            dry_run=False,
            total_shards=len(hydrated),
            processed=total_proc,
            failed=total_fail,
            skipped=total_skip,
            shard_sessions=shard_sessions,
            shard_gpus=shard_gpus,
            manifest_path=str(base_manifest.resolve()),
            elapsed_seconds=round(time.perf_counter() - t0, 3),
            errors=tuple(all_errors),
        )
