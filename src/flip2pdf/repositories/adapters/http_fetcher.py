"""Resilient async HTTP fetcher with Retry-After, backoff, and per-page fallback."""

from __future__ import annotations

import asyncio
import random

import httpx
import structlog

from flip2pdf.domain.exceptions import SourceAdapterError

logger = structlog.get_logger(__name__)

_FALLBACK_CODES = frozenset({403, 404, 410})


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    try:
        return max(0.0, float(header_val.strip()))
    except ValueError:
        return None


class ResilientHttpFetcher:
    """Async HTTP client honoring HTTP 429 Retry-After and per-page URL fallbacks."""

    def __init__(
        self,
        retries: int = 3,
        timeout: float = 30.0,
        base_delay_s: float = 0.4,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._retries = max(1, retries)
        self._timeout = timeout
        self._base_delay_s = base_delay_s
        self._transport = transport

    def _build_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0"},
            transport=self._transport,
        )

    async def get_bytes(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> bytes:
        """Download bytes from url with Retry-After handling and exponential backoff."""
        own_client = client is None
        active = self._build_client() if own_client else client
        assert active is not None

        last_exc: Exception | None = None
        try:
            for attempt in range(self._retries):
                try:
                    resp = await active.get(url, headers=headers)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                        last_exc = httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                        if attempt == self._retries - 1:
                            raise last_exc
                        delay = (
                            retry_after
                            if retry_after is not None
                            else (self._base_delay_s * (2**attempt)) + random.uniform(0.0, 0.25)
                        )
                        logger.debug(
                            "http_retry_wait",
                            url=url,
                            status=resp.status_code,
                            delay_s=round(delay, 3),
                        )
                        await asyncio.sleep(delay)
                        continue
                    resp.raise_for_status()
                    return bytes(resp.content)
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code in _FALLBACK_CODES:
                        raise
                    last_exc = exc
                except httpx.HTTPError as exc:
                    last_exc = exc
                if attempt < self._retries - 1:
                    delay = (self._base_delay_s * (2**attempt)) + random.uniform(0.0, 0.25)
                    await asyncio.sleep(delay)
        finally:
            if own_client:
                await active.aclose()

        raise SourceAdapterError(f"Failed to fetch {url}: {last_exc}") from last_exc

    async def fetch_with_fallback(
        self,
        primary_url: str,
        fallback_url: str | None = None,
        headers: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> bytes:
        """Fetch primary_url and fall back to fallback_url per page on 403/404/410."""
        try:
            return await self.get_bytes(primary_url, headers=headers, client=client)
        except httpx.HTTPStatusError as exc:
            if (
                fallback_url
                and fallback_url != primary_url
                and exc.response.status_code in _FALLBACK_CODES
            ):
                logger.info(
                    "http_per_page_fallback",
                    primary_url=primary_url,
                    fallback_url=fallback_url,
                    status=exc.response.status_code,
                )
                return await self.get_bytes(fallback_url, headers=headers, client=client)
            raise SourceAdapterError(f"HTTP error fetching {primary_url}: {exc}") from exc
