"""Pure domain models for adaptive GPU selection, LPT sharding, and Colab execution plans."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from flip2pdf.domain.batch import BatchQueueItem

GpuTier = Literal["T4", "L4", "G4", "A100"]
GpuPolicy = Literal["balanced", "speed", "economy"]
ColabTransport = Literal["ssh", "drive"]


class GpuProfile(BaseModel):
    """Performance and Compute-Unit cost characteristics for a Colab GPU accelerator."""

    model_config = ConfigDict(frozen=True)

    tier: GpuTier
    sec_per_page_deep: float = Field(..., gt=0.0)
    sec_per_page_fast: float = Field(..., gt=0.0)
    cu_per_hour: float = Field(..., gt=0.0)


DEFAULT_GPU_PROFILES: dict[GpuTier, GpuProfile] = {
    "T4": GpuProfile(
        tier="T4",
        sec_per_page_deep=1.8,
        sec_per_page_fast=0.25,
        cu_per_hour=1.24,
    ),
    "L4": GpuProfile(
        tier="L4",
        sec_per_page_deep=0.9,
        sec_per_page_fast=0.15,
        cu_per_hour=4.82,
    ),
    "G4": GpuProfile(
        tier="G4",
        sec_per_page_deep=0.7,
        sec_per_page_fast=0.12,
        cu_per_hour=6.50,
    ),
    "A100": GpuProfile(
        tier="A100",
        sec_per_page_deep=0.45,
        sec_per_page_fast=0.09,
        cu_per_hour=11.77,
    ),
}


class ShardPlan(BaseModel):
    """Balanced workload shard assigned to a single ephemeral Colab GPU worker."""

    model_config = ConfigDict(frozen=True)

    shard_index: int = Field(..., ge=1)
    session_name: str
    gpu_candidates: tuple[GpuTier, ...]
    item_count: int = Field(default=0, ge=0)
    total_pages: int = Field(default=0, ge=0)
    total_size_mb: float = Field(default=0.0, ge=0.0)
    estimated_minutes: float = Field(default=0.0, ge=0.0)
    estimated_cu: float = Field(default=0.0, ge=0.0)
    queue_path: str = ""
    manifest_path: str = ""
    items: tuple[BatchQueueItem, ...] = ()


class BatchExecutionPlan(BaseModel):
    """Complete execution blueprint with GPU recommendation, ETA, CU estimate, and shards."""

    model_config = ConfigDict(frozen=True)

    total_discovered_files: int = Field(default=0, ge=0)
    already_done_files: int = Field(default=0, ge=0)
    total_pending_files: int = Field(default=0, ge=0)
    total_pages: int = Field(default=0, ge=0)
    total_size_mb: float = Field(default=0.0, ge=0.0)
    recommended_gpu: GpuTier = "T4"
    gpu_fallback_order: tuple[GpuTier, ...] = ("T4", "L4", "G4", "A100")
    recommended_workers: int = Field(default=1, ge=1)
    estimated_wall_minutes: float = Field(default=0.0, ge=0.0)
    estimated_total_cu: float = Field(default=0.0, ge=0.0)
    policy: GpuPolicy = "balanced"
    deep_check: bool = True
    save_ir: bool = True
    shards: tuple[ShardPlan, ...] = ()
