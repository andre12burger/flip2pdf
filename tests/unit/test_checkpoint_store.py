"""Offline unit tests for atomic DiskCheckpointStore and resume recovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from flip2pdf.domain.ir import PageClass, PageDocument
from flip2pdf.repositories.checkpoint_store import DiskCheckpointStore


@pytest.mark.asyncio
async def test_checkpoint_store_atomic_ir_and_asset_roundtrip(tmp_path: Path) -> None:
    store = DiskCheckpointStore(tmp_path, job_key="book_abc_en")
    p1 = PageDocument(
        page_number=1,
        width_pt=612.0,
        height_pt=792.0,
        classification=PageClass.IMAGE_ONLY,
    )
    p3 = p1.model_copy(update={"page_number": 3})

    assert await store.has_page_ir(1) is False
    await store.save_page_ir(p1)
    await store.save_page_ir(p3)
    await store.save_page_asset(1, b"RAW_PAGE_1")

    assert await store.has_page_ir(1) is True
    assert await store.has_page_ir(2) is False
    loaded = await store.load_page_ir(1)
    assert loaded == p1
    assert await store.load_page_asset(1) == b"RAW_PAGE_1"
    assert await store.list_completed_pages() == {1, 3}
