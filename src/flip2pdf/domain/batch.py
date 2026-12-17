"""Pure domain models, path-safety validators, and atomic manifest helpers for batch jobs."""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from flip2pdf.domain.exceptions import BatchWorkerError

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class BatchItemStatus(StrEnum):
    """Execution status for an individual document inside a batch manifest."""

    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class BatchQueueItem(BaseModel):
    """Single item requested via an explicit batch queue file or directory scan."""

    model_config = ConfigDict(frozen=True)

    relative_path: str
    file_id: str | None = None
    language: str | None = None
    reason: str | None = None
    pages: int | None = Field(default=None, ge=0)
    size_bytes: int | None = Field(default=None, ge=0)


class BatchManifestEntry(BaseModel):
    """Persistent execution record for one PDF inside manifest.json."""

    model_config = ConfigDict(frozen=True)

    relative_path: str
    file_id: str | None = None
    status: BatchItemStatus
    input_sha256: str = ""
    engine_version: str = ""
    output_pdf: str | None = None
    ir_path: str | None = None
    exported_outputs: dict[str, str] = Field(default_factory=dict)
    total_pages: int = Field(default=0, ge=0)
    class_counts: dict[str, int] = Field(default_factory=dict)
    pages_repaired: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    error_message: str | None = None
    updated_at: str = ""


class BatchManifest(BaseModel):
    """Resumable JSON manifest tracking processed, skipped, and failed PDFs."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = 1
    input_dir: str
    output_dir: str
    updated_at: str = ""
    entries: dict[str, BatchManifestEntry] = Field(default_factory=dict)


class BatchRunSummary(BaseModel):
    """Structured run report returned by BatchWorkerService."""

    model_config = ConfigDict(frozen=True)

    manifest_path: str
    total_discovered: int = Field(default=0, ge=0)
    processed: int = Field(default=0, ge=0)
    skipped: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    dry_run: bool = False
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    items: tuple[BatchManifestEntry, ...] = ()


class BatchProgressEvent(BaseModel):
    """Structured progress snapshot emitted by BatchWorkerService during a run."""

    model_config = ConfigDict(frozen=True)

    stage: Literal["start", "item_start", "item_done", "complete"]
    index: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)
    relative_path: str = ""
    status: BatchItemStatus | None = None
    pages: int = Field(default=0, ge=0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    avg_sec_per_page: float = Field(default=0.0, ge=0.0)
    done_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)


def validate_relative_batch_path(base_dir: Path, raw_rel_path: str) -> tuple[str, Path]:
    """Normalize a relative batch path and reject any path-traversal or absolute escape."""
    cleaned = raw_rel_path.strip().replace("\\", "/")
    if not cleaned:
        raise BatchWorkerError("Batch relative_path must not be empty.")
    if cleaned.startswith("/") or _WINDOWS_DRIVE_RE.match(cleaned):
        raise BatchWorkerError(f"Absolute batch path is forbidden: {raw_rel_path!r}")

    posix_parts = [part for part in cleaned.split("/") if part not in ("", ".")]
    if not posix_parts or any(part == ".." for part in posix_parts):
        raise BatchWorkerError(f"Path traversal segment '..' is forbidden: {raw_rel_path!r}")

    normalized_rel = str(PurePosixPath(*posix_parts))
    resolved_base = base_dir.resolve()
    resolved_target = (resolved_base / Path(*posix_parts)).resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise BatchWorkerError(
            f"Resolved path '{resolved_target}' escapes base directory '{resolved_base}'."
        )
    return normalized_rel, resolved_target


def atomic_write_bytes(path: Path, data: bytes, prefix: str = ".batch_") -> None:
    """Atomically write bytes to target path via temp file, fsync, and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_batch_queue(queue_path: Path) -> tuple[BatchQueueItem, ...]:
    """Load and validate an explicit batch queue JSON file (list or {'items': [...]})."""
    if not queue_path.is_file():
        raise BatchWorkerError(f"Batch queue file not found: {queue_path}")
    try:
        raw_obj: Any = json.loads(queue_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BatchWorkerError(f"Invalid JSON in batch queue {queue_path}: {exc}") from exc

    raw_items: Any
    if isinstance(raw_obj, dict):
        if "items" not in raw_obj:
            raise BatchWorkerError(f"Batch queue object missing 'items' key: {queue_path}")
        raw_items = raw_obj["items"]
    elif isinstance(raw_obj, list):
        raw_items = raw_obj
    else:
        raise BatchWorkerError(
            f"Batch queue must be a JSON list or object with 'items': {queue_path}"
        )

    if not isinstance(raw_items, list):
        raise BatchWorkerError(f"Batch queue 'items' must be a list: {queue_path}")

    parsed: list[BatchQueueItem] = []
    for entry in raw_items:
        if isinstance(entry, str):
            parsed.append(BatchQueueItem(relative_path=entry))
        elif isinstance(entry, dict):
            parsed.append(BatchQueueItem.model_validate(entry))
        else:
            raise BatchWorkerError(f"Unsupported queue item type {type(entry).__name__!r}")
    return tuple(parsed)


def load_manifest(path: Path, input_dir: Path, output_dir: Path) -> BatchManifest:
    """Load an existing BatchManifest from disk or initialize an empty manifest."""
    if not path.is_file():
        return BatchManifest(
            input_dir=str(input_dir.resolve()),
            output_dir=str(output_dir.resolve()),
        )
    try:
        raw = path.read_text(encoding="utf-8")
        return BatchManifest.model_validate_json(raw)
    except Exception as exc:
        raise BatchWorkerError(f"Failed to parse batch manifest {path}: {exc}") from exc


def save_manifest_atomic(manifest: BatchManifest, path: Path) -> None:
    """Persist a BatchManifest atomically as UTF-8 JSON."""
    payload = manifest.model_dump_json(indent=2).encode("utf-8")
    atomic_write_bytes(path, payload, prefix=".manifest_")


_STATUS_PRECEDENCE: dict[BatchItemStatus, int] = {
    BatchItemStatus.DONE: 4,
    BatchItemStatus.FAILED: 3,
    BatchItemStatus.SKIPPED: 2,
    BatchItemStatus.PENDING: 1,
}


def merge_shard_manifests(
    base_manifest_path: Path,
    shard_manifest_paths: Sequence[Path],
    input_dir: Path,
    output_dir: Path,
) -> BatchManifest:
    """Merge shard manifests into a base manifest with deterministic status precedence."""
    base = load_manifest(base_manifest_path, input_dir, output_dir)
    merged: dict[str, BatchManifestEntry] = dict(base.entries)

    for shard_path in shard_manifest_paths:
        if not shard_path.is_file():
            continue
        shard = load_manifest(shard_path, input_dir, output_dir)
        for key, candidate in shard.entries.items():
            current = merged.get(key)
            if current is None:
                merged[key] = candidate
                continue
            cand_rank = _STATUS_PRECEDENCE.get(candidate.status, 0)
            curr_rank = _STATUS_PRECEDENCE.get(current.status, 0)
            if cand_rank > curr_rank or (
                cand_rank == curr_rank and candidate.updated_at > current.updated_at
            ):
                merged[key] = candidate

    combined = BatchManifest(
        input_dir=str(input_dir.resolve()),
        output_dir=str(output_dir.resolve()),
        updated_at=datetime.now(UTC).isoformat(),
        entries=merged,
    )
    save_manifest_atomic(combined, base_manifest_path)
    return combined
