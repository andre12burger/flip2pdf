import json
import sys
from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw

from flip2pdf.adapters.anyflip import AnyFlipAdapter, parse_anyflip_config
from flip2pdf.adapters.fliphtml5 import FlipHtml5Adapter
from flip2pdf.adapters.folder import FolderAdapter
from flip2pdf.adapters.har_adapter import HarAdapter
from flip2pdf.models import BuildConfig, OcrLine
from flip2pdf.ocr.layout import sort_reading_order
from flip2pdf.pdf.verifier import verify_pdf
from flip2pdf.pipeline.runner import run_build


def test_parse_anyflip_config_prefers_large():
    js = 'var htmlConfig = {"meta":{"title":"Test Book","pageCount":2},"fliphtml5_pages":[{"n":["../files/mobile/1.webp"]},{"n":["../files/mobile/2.webp"]}]};'
    spec = parse_anyflip_config(js, "https://online.anyflip.com/abc/xyz")
    assert spec.title == "Test Book"
    assert len(spec.pages) == 2
    assert spec.pages[0].url == "https://online.anyflip.com/abc/xyz/files/large/1.webp"
    assert AnyFlipAdapter().can_handle("https://anyflip.com/lwrj/tdos/basic")
    assert FlipHtml5Adapter().can_handle("https://fliphtml5.com/abcd/efgh/")


def test_har_adapter_filters_and_sorts(tmp_path: Path):
    har = {
        "log": {
            "entries": [
                {
                    "request": {"url": "https://cdn.example.com/icon.png", "headers": []},
                    "response": {"status": 200, "content": {"mimeType": "image/png", "size": 1200}},
                },
                {
                    "request": {"url": "https://cdn.example.com/pages/10.webp", "headers": []},
                    "response": {"status": 200, "content": {"mimeType": "image/webp", "size": 120000}},
                },
                {
                    "request": {"url": "https://cdn.example.com/pages/2.webp", "headers": []},
                    "response": {"status": 200, "content": {"mimeType": "image/webp", "size": 110000}},
                },
            ]
        }
    }
    har_path = tmp_path / "capture.har"
    har_path.write_text(json.dumps(har), encoding="utf-8")
    spec = HarAdapter().resolve(str(har_path))
    assert [p.url for p in spec.pages] == [
        "https://cdn.example.com/pages/2.webp",
        "https://cdn.example.com/pages/10.webp",
    ]


def test_folder_adapter_natural_sort(tmp_path: Path):
    for name in ("page10.png", "page2.png", "page1.png"):
        Image.new("RGB", (50, 50), "white").save(tmp_path / name)
    spec = FolderAdapter().resolve(str(tmp_path))
    assert [p.local_path.name for p in spec.pages] == ["page1.png", "page2.png", "page10.png"]


def test_xy_cut_mixed_header_and_two_columns():
    lines = [
        OcrLine("RIGHT_1", 550, 200, 300, 24),
        OcrLine("LEFT_2", 50, 250, 300, 24),
        OcrLine("TITLE_WIDE", 100, 40, 800, 40),
        OcrLine("LEFT_1", 50, 200, 300, 24),
        OcrLine("RIGHT_2", 550, 250, 300, 24),
    ]
    ordered = sort_reading_order(lines, 1000.0, 1400.0)
    assert [ln.text for ln in ordered] == ["TITLE_WIDE", "LEFT_1", "LEFT_2", "RIGHT_1", "RIGHT_2"]


def test_end_to_end_folder_build(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for idx, word in enumerate(("HELLO", "WORLD"), start=1):
        im = Image.new("RGB", (800, 1000), "white")
        draw = ImageDraw.Draw(im)
        draw.text((100, 100), f"{word} PAGE {idx}", fill="black")
        im.save(img_dir / f"{idx}.png")

    out_pdf = tmp_path / "out.pdf"
    engine = "winrt" if sys.platform == "win32" else "none"
    report = run_build(str(img_dir), out_pdf, BuildConfig(ocr_engine=engine))
    assert report.total_pages == 2
    assert report.failed_pages == []
    assert out_pdf.is_file()

    doc = pymupdf.open(out_pdf)
    assert doc.page_count == 2
    doc.close()

    v_report = verify_pdf(out_pdf)
    assert v_report.page_count == 2
    assert v_report.pages_with_images == 2
    assert v_report.min_image_width_px == 800
    if engine == "winrt":
        assert v_report.pages_with_text >= 1
        assert v_report.status == "OK"
