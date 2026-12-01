"""Concurrent page asset fetcher with semaphore rate-limiting and retry backoff."""

import asyncio
import random
import httpx
from flip2pdf.models import PageAsset


async def _fetch_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    asset: PageAsset,
    retries: int = 3,
) -> tuple[int, bytes | None, str | None]:
    if asset.raw_bytes is not None:
        return asset.index, asset.raw_bytes, None
    if asset.local_path is not None:
        return asset.index, asset.local_path.read_bytes(), None
    if not asset.url:
        return asset.index, None, "No URL or local path"

    async with sem:
        for attempt in range(retries):
            try:
                resp = await client.get(asset.url, headers=asset.headers)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"HTTP {resp.status_code}", request=resp.request, response=resp
                    )
                resp.raise_for_status()
                return asset.index, resp.content, None
            except Exception as exc:
                if attempt == retries - 1:
                    return asset.index, None, str(exc)
                await asyncio.sleep((0.5 * (2**attempt)) + random.uniform(0, 0.3))
    return asset.index, None, "Unreachable"


async def fetch_all_bytes(
    pages: list[PageAsset],
    max_concurrency: int = 6,
) -> tuple[dict[int, bytes], list[int]]:
    """Download or load all page assets concurrently, returning {index: bytes} and failed indices."""
    sem = asyncio.Semaphore(max(1, max_concurrency))
    limits = httpx.Limits(
        max_connections=max_concurrency + 2, max_keepalive_connections=max_concurrency
    )
    async with httpx.AsyncClient(
        timeout=30.0,
        follow_redirects=True,
        limits=limits,
        headers={"User-Agent": "Mozilla/5.0"},
    ) as client:
        tasks = [_fetch_one(client, sem, page) for page in pages]
        results = await asyncio.gather(*tasks)

    data: dict[int, bytes] = {}
    failed: list[int] = []
    for idx, content, _err in results:
        if content:
            data[idx] = content
        else:
            failed.append(idx)
    return data, sorted(failed)
