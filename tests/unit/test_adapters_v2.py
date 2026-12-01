"""Offline unit tests for resilient streaming v2 adapters."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx
import pymupdf
import pytest
from PIL import Image

from flip2pdf.repositories.adapters.anyflip_adapter import (
    AnyFlipStreamAdapter,
    parse_flipbook_config,
)
from flip2pdf.repositories.adapters.har_adapter import HarStreamAdapter
from flip2pdf.repositories.adapters.http_fetcher import ResilientHttpFetcher
from flip2pdf.repositories.adapters.pdf_stream_adapter import PdfStreamAdapter, compute_safe_zoom
from flip2pdf.repositories.adapters.saved_html_adapter import SavedHtmlStreamAdapter


@pytest.mark.asyncio
async def test_resilient_http_fetcher_429_retry_after_and_per_page_fallback() -> None:
    calls: dict[str, int] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls[url] = calls.get(url, 0) + 1
        if url.endswith("/1.webp"):
            if calls[url] == 1:
                return httpx.Response(429, headers={"Retry-After": "0"})
            return httpx.Response(200, content=b"LARGE_PAGE_1")
        if url.endswith("/files/large/2.webp"):
            return httpx.Response(404)
        if url.endswith("/files/mobile/2.webp"):
            return httpx.Response(200, content=b"MOBILE_PAGE_2")
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    fetcher = ResilientHttpFetcher(retries=3, base_delay_s=0.01, transport=transport)

    p1 = await fetcher.fetch_with_fallback(
        "https://cdn.example.com/files/large/1.webp",
        "https://cdn.example.com/files/mobile/1.webp",
    )
    p2 = await fetcher.fetch_with_fallback(
        "https://cdn.example.com/files/large/2.webp",
        "https://cdn.example.com/files/mobile/2.webp",
    )
    assert p1 == b"LARGE_PAGE_1"
    assert p2 == b"MOBILE_PAGE_2"
    assert calls["https://cdn.example.com/files/large/1.webp"] == 2


def test_parse_flipbook_config_extracts_toc_and_metadata() -> None:
    js = (
        'var htmlConfig = {"meta":{"title":"Dragons","author":"WotC","pageCount":2,'
        '"pageWidth":612,"pageHeight":792},'
        '"tableOfContents":[{"title":"Chapter 1","page":1,'
        '"children":[{"title":"Intro","page":2}]}],'
        '"fliphtml5_pages":[{"n":["../files/mobile/1.webp"]},{"n":["../files/mobile/2.webp"]}]};'
    )
    meta, urls = parse_flipbook_config(js, "https://online.anyflip.com/abc/xyz")
    assert meta.title == "Dragons"
    assert meta.author == "WotC"
    assert meta.toc == ((1, "Chapter 1", 1), (2, "Intro", 2))
    assert urls[0][1] == "https://online.anyflip.com/abc/xyz/files/large/1.webp"
    assert urls[0][2] == "https://online.anyflip.com/abc/xyz/files/mobile/1.webp"


@pytest.mark.asyncio
async def test_anyflip_stream_adapter_per_page_fallback() -> None:
    cfg = (
        'var htmlConfig = {"meta":{"title":"TestBook","pageCount":2},'
        '"fliphtml5_pages":[{"n":["files/large/1.webp"]},{"n":["files/large/2.webp"]}]};'
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/mobile/javascript/config.js"):
            return httpx.Response(200, text=cfg)
        if url.endswith("/files/search/bookText.xml"):
            return httpx.Response(200, text='<pages><page Index="1">Hello</page></pages>')
        if url.endswith("/files/large/1.webp"):
            return httpx.Response(200, content=b"IMG1_LARGE")
        if url.endswith("/files/large/2.webp"):
            return httpx.Response(404)
        if url.endswith("/files/mobile/2.webp"):
            return httpx.Response(200, content=b"IMG2_MOBILE")
        return httpx.Response(404)

    fetcher = ResilientHttpFetcher(base_delay_s=0.01, transport=httpx.MockTransport(_handler))
    adapter = AnyFlipStreamAdapter(fetcher=fetcher)
    pages = [p async for p in adapter.stream_pages("https://anyflip.com/aaa/bbb")]
    assert [p.image_bytes for p in pages] == [b"IMG1_LARGE", b"IMG2_MOBILE"]
    assert pages[0].reference_text == "Hello"


@pytest.mark.asyncio
async def test_har_adapter_accepts_tiny_minimalist_page_and_sorts_by_query_param(
    tmp_path: Path,
) -> None:
    # Minimalist white 800x1000 PNG compresses to ~3 KB (< 15 KB!) and MUST NOT be dropped!
    buf = io.BytesIO()
    Image.new("RGB", (800, 1000), "white").save(buf, format="PNG")
    b64_page = base64.b64encode(buf.getvalue()).decode("ascii")
    assert len(buf.getvalue()) < 15_000

    icon_buf = io.BytesIO()
    Image.new("RGB", (32, 32), "red").save(icon_buf, format="PNG")
    b64_icon = base64.b64encode(icon_buf.getvalue()).decode("ascii")

    har = {
        "log": {
            "entries": [
                {
                    "request": {"url": "https://cdn.example.org/img?token=abc&page=10"},
                    "response": {
                        "status": 200,
                        "content": {
                            "mimeType": "image/png",
                            "encoding": "base64",
                            "text": b64_page,
                        },
                    },
                },
                {
                    "request": {"url": "https://cdn.example.org/avatar.png"},
                    "response": {
                        "status": 200,
                        "content": {
                            "mimeType": "image/png",
                            "encoding": "base64",
                            "text": b64_icon,
                        },
                    },
                },
                {
                    "request": {"url": "https://cdn.example.org/img?token=xyz&page=2"},
                    "response": {
                        "status": 200,
                        "content": {
                            "mimeType": "image/png",
                            "encoding": "base64",
                            "text": b64_page,
                        },
                    },
                },
            ]
        }
    }
    har_path = tmp_path / "book.har"
    har_path.write_text(json.dumps(har), encoding="utf-8")

    adapter = HarStreamAdapter(min_width_px=200, min_height_px=200)
    pages = [p async for p in adapter.stream_pages(str(har_path))]
    assert [p.source_url for p in pages] == [
        "https://cdn.example.org/img?token=xyz&page=2",
        "https://cdn.example.org/img?token=abc&page=10",
    ]


@pytest.mark.asyncio
async def test_saved_html_adapter_discovers_non_anyflip_cdn_dynamically(tmp_path: Path) -> None:
    html_file = tmp_path / "custom_book.html"
    files_dir = tmp_path / "custom_book_files"
    files_dir.mkdir()
    html_file.write_text(
        '<html><script src="https://books.custom-cdn.example/pub42/mobile/javascript/config.js"></script></html>',
        encoding="utf-8",
    )
    (files_dir / "config.js").write_text(
        'var htmlConfig = {"meta":{"title":"CustomCDN","pageCount":1},'
        '"fliphtml5_pages":[{"n":["files/large/1.webp"]}]};',
        encoding="utf-8",
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://books.custom-cdn.example/pub42/files/large/1.webp":
            return httpx.Response(200, content=b"CUSTOM_CDN_PAGE_1")
        return httpx.Response(404)

    adapter = SavedHtmlStreamAdapter(
        fetcher=ResilientHttpFetcher(base_delay_s=0.01, transport=httpx.MockTransport(_handler))
    )
    pages = [p async for p in adapter.stream_pages(str(html_file))]
    assert len(pages) == 1
    assert pages[0].image_bytes == b"CUSTOM_CDN_PAGE_1"
    assert adapter.last_metadata is not None and adapter.last_metadata.title == "CustomCDN"


@pytest.mark.asyncio
async def test_pdf_stream_adapter_clamps_zoom_on_giant_page(tmp_path: Path) -> None:
    assert compute_safe_zoom(5000.0, 5000.0, dpi=180, max_px=2200) <= (2200.0 / 5000.0) + 1e-6
    pdf_path = tmp_path / "giant.pdf"
    doc = pymupdf.open()
    doc.new_page(width=5000, height=4000)
    doc.save(str(pdf_path))
    doc.close()

    adapter = PdfStreamAdapter(dpi=180, max_dim_px=2200)
    pages = [p async for p in adapter.stream_pages(str(pdf_path))]
    assert len(pages) == 1
    assert pages[0].image_bytes is not None
    with Image.open(io.BytesIO(pages[0].image_bytes)) as im:
        assert max(im.size) <= 2205
