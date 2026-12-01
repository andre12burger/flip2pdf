"""Atomic disk checkpoint store enabling constant-memory streaming and --resume recovery."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import tempfile
from pathlib import Path

from flip2pdf.domain.ir import PageDocument

_PAGE_IR_RE = re.compile(r"^page_(\d+)\.ir\.json$")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".ckpt_", suffix=".tmp", dir=str(path.parent))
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


class DiskCheckpointStore:
    """Atomic per-page IR and asset cache under <cache_dir>/<job_hash>/."""

    def __init__(self, cache_dir: Path, job_key: str) -> None:
        self._cache_dir = cache_dir
        self._job_hash = hashlib.sha256(job_key.encode("utf-8")).hexdigest()[:16]
        self._job_dir = self._cache_dir / self._job_hash

    @property
    def job_hash(self) -> str:
        """Return deterministic 16-char SHA-256 job hash."""
        return self._job_hash

    @property
    def job_dir(self) -> Path:
        """Return checkpoint directory path for this job."""
        return self._job_dir

    def _ir_path(self, page_number: int) -> Path:
        return self._job_dir / f"page_{page_number:04d}.ir.json"

    def _asset_path(self, page_number: int, ext: str) -> Path:
        clean_ext = ext if ext.startswith(".") else f".{ext}"
        return self._job_dir / f"page_{page_number:04d}{clean_ext}"

    def _save_page_ir_sync(self, page: PageDocument) -> Path:
        target = self._ir_path(page.page_number)
        _atomic_write_bytes(target, page.model_dump_json(indent=2).encode("utf-8"))
        return target

    def _load_page_ir_sync(self, page_number: int) -> PageDocument | None:
        target = self._ir_path(page_number)
        if not target.is_file():
            return None
        return PageDocument.model_validate_json(target.read_text(encoding="utf-8"))

    def _list_completed_sync(self) -> set[int]:
        if not self._job_dir.is_dir():
            return set()
        pages: set[int] = set()
        for entry in self._job_dir.iterdir():
            if not entry.is_file():
                continue
            match = _PAGE_IR_RE.match(entry.name)
            if match:
                pages.add(int(match.group(1)))
        return pages

    async def save_page_ir(self, page: PageDocument) -> Path:
        """Atomically persist one PageDocument IR checkpoint."""
        return await asyncio.to_thread(self._save_page_ir_sync, page)

    async def load_page_ir(self, page_number: int) -> PageDocument | None:
        """Load a previously checkpointed PageDocument IR, or None if missing."""
        return await asyncio.to_thread(self._load_page_ir_sync, page_number)

    async def has_page_ir(self, page_number: int) -> bool:
        """Return True if a completed PageDocument checkpoint exists for page_number."""
        return await asyncio.to_thread(self._ir_path(page_number).is_file)

    async def save_page_asset(self, page_number: int, data: bytes, ext: str = ".bin") -> Path:
        """Atomically persist raw page image bytes to disk."""
        target = self._asset_path(page_number, ext)
        await asyncio.to_thread(_atomic_write_bytes, target, data)
        return target

    async def load_page_asset(self, page_number: int, ext: str = ".bin") -> bytes | None:
        """Load cached raw page asset bytes, or None if absent."""
        target = self._asset_path(page_number, ext)
        if not await asyncio.to_thread(target.is_file):
            return None
        return await asyncio.to_thread(target.read_bytes)

    async def list_completed_pages(self) -> set[int]:
        """Return set of 1-based page numbers with persisted IR checkpoints."""
        return await asyncio.to_thread(self._list_completed_sync)
