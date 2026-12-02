"""Adaptive GPU planner and LPT parallel sharding service for batch PDF workloads."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pymupdf

from flip2pdf.domain.batch import (
    BatchItemStatus,
    BatchQueueItem,
    atomic_write_bytes,
    load_batch_queue,
    load_manifest,
    validate_relative_batch_path,
)
from flip2pdf.domain.planner import (
    DEFAULT_GPU_PROFILES,
    BatchExecutionPlan,
    GpuPolicy,
    GpuProfile,
    GpuTier,
    ShardPlan,
)

_PM: Any = pymupdf


def _inspect_pdf_stats(pdf_path: Path) -> tuple[int, int]:
    """Return (page_count, size_bytes) cleanly using local stat + PyMuPDF when available."""
    size_bytes = int(pdf_path.stat().st_size)
    doc = _PM.open(pdf_path)
    try:
        page_count = max(1, int(doc.page_count))
    finally:
        doc.close()
    return page_count, size_bytes


class BatchPlannerService:
    """Estimate duration/cost, select GPU fallback order, and balance shards via LPT."""

    def __init__(self, profiles: dict[GpuTier, GpuProfile] | None = None) -> None:
        self._profiles = profiles or DEFAULT_GPU_PROFILES

    def _resolve_items(
        self,
        input_dir: Path,
        queue_path: Path | None,
    ) -> tuple[tuple[BatchQueueItem, str, Path], ...]:
        if queue_path is not None:
            raw_items = load_batch_queue(queue_path)
        else:
            root = input_dir.resolve()
            if not root.is_dir():
                return ()
            pdfs = sorted(
                (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"),
                key=lambda p: p.relative_to(root).as_posix().lower(),
            )
            raw_items = tuple(
                BatchQueueItem(relative_path=p.relative_to(root).as_posix()) for p in pdfs
            )

        resolved: list[tuple[BatchQueueItem, str, Path]] = []
        seen: set[str] = set()
        for item in raw_items:
            norm_rel, src_pdf = validate_relative_batch_path(input_dir, item.relative_path)
            if norm_rel in seen:
                continue
            seen.add(norm_rel)
            resolved.append(
                (item.model_copy(update={"relative_path": norm_rel}), norm_rel, src_pdf)
            )
        return tuple(resolved)

    def _estimate_item_weight(
        self,
        item: BatchQueueItem,
        src_pdf: Path,
        *,
        inspect_local_pdfs: bool,
    ) -> tuple[int, int]:
        size_bytes = int(item.size_bytes) if item.size_bytes is not None else 0
        if size_bytes == 0 and src_pdf.is_file():
            size_bytes = int(src_pdf.stat().st_size)

        if item.pages is not None:
            pages = max(1, int(item.pages))
        elif inspect_local_pdfs and src_pdf.is_file():
            pages, measured_size = _inspect_pdf_stats(src_pdf)
            if size_bytes == 0:
                size_bytes = measured_size
        elif size_bytes > 0:
            pages = max(1, round((size_bytes / 1_048_576.0) * 4.0))
        else:
            pages = 10

        return pages, size_bytes

    def _select_gpu_and_workers(
        self,
        total_pages: int,
        pending_count: int,
        *,
        policy: GpuPolicy,
        max_workers: int,
        target_minutes: float,
        deep_check: bool,
        save_ir: bool,
        eligible_gpus: Sequence[GpuTier] | None,
    ) -> tuple[tuple[GpuTier, ...], int]:
        use_deep = deep_check or save_ir
        t4_rate = (
            self._profiles["T4"].sec_per_page_deep
            if use_deep
            else self._profiles["T4"].sec_per_page_fast
        )
        t4_min = (total_pages * t4_rate) / 60.0

        base_order: tuple[GpuTier, ...]
        if policy == "economy":
            base_order = ("T4", "L4", "G4", "A100")
        elif policy == "speed":
            base_order = ("A100", "G4", "L4", "T4")
        else:
            if t4_min <= 25.0:
                base_order = ("T4", "L4", "G4", "A100")
            elif t4_min <= 90.0:
                base_order = ("L4", "G4", "T4", "A100")
            else:
                base_order = ("A100", "G4", "L4", "T4")

        if eligible_gpus:
            allowed = set(eligible_gpus)
            filtered = tuple(tier for tier in base_order if tier in allowed)
            order = filtered if filtered else base_order
        else:
            order = base_order

        if pending_count <= 0:
            return order, 1

        primary = self._profiles[order[0]]
        primary_rate = primary.sec_per_page_deep if use_deep else primary.sec_per_page_fast
        primary_min = (total_pages * primary_rate) / 60.0
        safe_target = max(1.0, target_minutes)

        if policy == "balanced" and t4_min <= 25.0:
            workers = 1
        else:
            needed = max(1, math.ceil(primary_min / safe_target))
            if (policy == "balanced" and t4_min > 180.0) or (
                policy == "speed" and primary_min > max(15.0, safe_target * 0.5)
            ):
                needed = max(2, needed)
            workers = min(max(1, max_workers), pending_count, needed)

        return order, max(1, workers)

    def plan(
        self,
        input_dir: Path,
        output_dir: Path,
        *,
        queue_path: Path | None = None,
        manifest_path: Path | None = None,
        policy: GpuPolicy = "balanced",
        max_workers: int = 2,
        target_minutes: float = 90.0,
        deep_check: bool = True,
        save_ir: bool = True,
        max_files: int = 0,
        eligible_gpus: Sequence[GpuTier] | None = None,
        session_prefix: str = "flip2pdf-s",
        inspect_local_pdfs: bool = True,
    ) -> BatchExecutionPlan:
        """Analyze pending PDFs and emit an adaptive GPU + LPT-balanced execution plan."""
        effective_manifest = manifest_path or (output_dir / "manifest.json")
        manifest = load_manifest(effective_manifest, input_dir, output_dir)
        discovered = self._resolve_items(input_dir, queue_path)

        done_count = 0
        weighted_pending: list[tuple[int, int, BatchQueueItem]] = []
        for item, norm_rel, src_pdf in discovered:
            existing = manifest.entries.get(norm_rel)
            if existing is not None and existing.status == BatchItemStatus.DONE:
                done_count += 1
                continue
            pages, size_bytes = self._estimate_item_weight(
                item,
                src_pdf,
                inspect_local_pdfs=inspect_local_pdfs,
            )
            enriched = item.model_copy(update={"pages": pages, "size_bytes": size_bytes})
            weighted_pending.append((pages, size_bytes, enriched))
            if max_files > 0 and len(weighted_pending) >= max_files:
                break

        total_pages = sum(w[0] for w in weighted_pending)
        total_size_mb = round(sum(w[1] for w in weighted_pending) / 1_048_576.0, 2)
        order, workers = self._select_gpu_and_workers(
            total_pages=total_pages,
            pending_count=len(weighted_pending),
            policy=policy,
            max_workers=max_workers,
            target_minutes=target_minutes,
            deep_check=deep_check,
            save_ir=save_ir,
            eligible_gpus=eligible_gpus,
        )

        # Longest Processing Time (LPT) first bin-packing across workers
        sorted_items = sorted(
            weighted_pending,
            key=lambda row: (row[0], row[1], row[2].relative_path),
            reverse=True,
        )
        bins_pages = [0] * workers
        bins_bytes = [0] * workers
        bins_items: list[list[BatchQueueItem]] = [[] for _ in range(workers)]

        for pages, size_bytes, item in sorted_items:
            target_idx = min(
                range(workers), key=lambda idx: (bins_pages[idx], bins_bytes[idx], idx)
            )
            bins_pages[target_idx] += pages
            bins_bytes[target_idx] += size_bytes
            bins_items[target_idx].append(item)

        primary = self._profiles[order[0]]
        sec_per_page = (
            primary.sec_per_page_deep if (deep_check or save_ir) else primary.sec_per_page_fast
        )

        shards: list[ShardPlan] = []
        for idx in range(workers):
            s_pages = bins_pages[idx]
            s_mb = round(bins_bytes[idx] / 1_048_576.0, 2)
            est_min = round((s_pages * sec_per_page) / 60.0, 2)
            est_cu = round((est_min / 60.0) * primary.cu_per_hour, 2)
            shards.append(
                ShardPlan(
                    shard_index=idx + 1,
                    session_name=f"{session_prefix}{idx + 1}",
                    gpu_candidates=order,
                    item_count=len(bins_items[idx]),
                    total_pages=s_pages,
                    total_size_mb=s_mb,
                    estimated_minutes=est_min,
                    estimated_cu=est_cu,
                    items=tuple(bins_items[idx]),
                )
            )

        wall_minutes = max((s.estimated_minutes for s in shards), default=0.0)
        total_cu = round(sum(s.estimated_cu for s in shards), 2)

        return BatchExecutionPlan(
            total_discovered_files=len(discovered),
            already_done_files=done_count,
            total_pending_files=len(weighted_pending),
            total_pages=total_pages,
            total_size_mb=total_size_mb,
            recommended_gpu=order[0],
            gpu_fallback_order=order,
            recommended_workers=workers,
            estimated_wall_minutes=wall_minutes,
            estimated_total_cu=total_cu,
            policy=policy,
            deep_check=deep_check,
            save_ir=save_ir,
            shards=tuple(shards),
        )

    def write_shard_queues(
        self,
        plan: BatchExecutionPlan,
        shards_dir: Path,
    ) -> BatchExecutionPlan:
        """Persist per-shard queue JSON files atomically and return an updated plan."""
        shards_dir.mkdir(parents=True, exist_ok=True)
        updated_shards: list[ShardPlan] = []
        for shard in plan.shards:
            q_file = (shards_dir / f"shard_{shard.shard_index}.json").resolve()
            m_file = (shards_dir / f"manifest_shard_{shard.shard_index}.json").resolve()
            payload = {
                "shard_index": shard.shard_index,
                "session_name": shard.session_name,
                "gpu_candidates": list(shard.gpu_candidates),
                "items": [it.model_dump(exclude_none=True) for it in shard.items],
            }
            atomic_write_bytes(
                q_file,
                json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
                prefix=".shard_",
            )
            updated_shards.append(
                shard.model_copy(update={"queue_path": str(q_file), "manifest_path": str(m_file)})
            )
        return plan.model_copy(update={"shards": tuple(updated_shards)})
