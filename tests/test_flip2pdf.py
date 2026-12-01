import json
import sys
from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw

from flip2pdf.adapters.anyflip import AnyFlipAdapter, parse_anyflip_config
from flip2pdf.adapters.fliphtml5 import FlipHtml5Adapter
from flip2pdf.adapters.folder import FolderAdapter
from flip2pdf.adapters.har_adapter import HarAdapter
from flip2pdf.models import BuildConfig, OcrLine, OcrWord
from flip2pdf.ocr.correct import correct_with_reference
from flip2pdf.ocr.layout import sort_reading_order
from flip2pdf.pdf.builder import PdfBuilder
from flip2pdf.pdf.verifier import inspect_pdf_pages, verify_pdf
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
                    "response": {
                        "status": 200,
                        "content": {"mimeType": "image/webp", "size": 120000},
                    },
                },
                {
                    "request": {"url": "https://cdn.example.com/pages/2.webp", "headers": []},
                    "response": {
                        "status": 200,
                        "content": {"mimeType": "image/webp", "size": 110000},
                    },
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


def _line(words: list[tuple[str, float]], y: float = 100.0, h: float = 20.0) -> OcrLine:
    ws = [OcrWord(t, x, y, len(t) * 9.0, h) for t, x in words]
    x0, x1 = ws[0].x, ws[-1].x + ws[-1].w
    return OcrLine(" ".join(t for t, _ in words), x0, y, x1 - x0, h, ws)


def test_text_layer_word_positions_match_ocr_boxes(tmp_path: Path):
    """Every OCR word must land at its exact x position, with one uniform baseline per line."""
    line = _line(
        [("Justified", 50.0), ("text", 200.0), ("with", 320.0), ("wide", 480.0), ("gaps", 700.0)]
    )
    builder = PdfBuilder(target_width_pt=800.0)
    builder.add_page(Image.new("RGB", (800, 400), "white"), [line])
    out = tmp_path / "layer.pdf"
    builder.save(out)

    doc = pymupdf.open(out)
    pdf_words = doc[0].get_text("words")
    text = doc[0].get_text().strip()
    doc.close()

    assert text == "Justified text with wide gaps"
    assert [w[4] for w in pdf_words] == ["Justified", "text", "with", "wide", "gaps"]
    for pw, ow in zip(pdf_words, line.words):
        assert abs(pw[0] - ow.x) < 0.5
    assert (
        len({round(pw[3], 1) for pw in pdf_words}) == 1
    )  # same baseline/bottom for the whole line


def test_text_layer_handles_special_characters(tmp_path: Path):
    line = _line([("Faerûn’s", 20.0), ("(cult)", 200.0), ("\\path", 350.0)])
    builder = PdfBuilder(target_width_pt=600.0)
    builder.add_page(Image.new("RGB", (600, 300), "white"), [line])
    out = tmp_path / "chars.pdf"
    builder.save(out)
    doc = pymupdf.open(out)
    assert doc[0].get_text().strip() == "Faerûn’s (cult) \\path"
    doc.close()


def test_reference_correction_fixes_spelling_but_not_positions():
    line = _line(
        [
            ("Characters", 10.0),
            ("begin", 120.0),
            ("at", 200.0),
            ("Ist", 240.0),
            ("level,", 290.0),
            ("Who", 380.0),
        ]
    )
    before = [(w.x, w.y, w.w, w.h) for w in line.words]
    fixed = correct_with_reference([line], "Characters begin at 1st level, who")
    assert fixed == 2
    assert [w.text for w in line.words] == ["Characters", "begin", "at", "1st", "level,", "who"]
    assert [(w.x, w.y, w.w, w.h) for w in line.words] == before
    assert line.text == "Characters begin at 1st level, who"


def test_reference_correction_ignores_letter_spaced_titles():
    line = _line([("Tyranny", 10.0), ("of", 120.0), ("Dragons", 160.0)])
    correct_with_reference([line], "T y r a n n y o f Dragons")
    assert [w.text for w in line.words] == ["Tyranny", "of", "Dragons"]


def test_reference_correction_splits_glued_words():
    line = _line([("Cult", 10.0), ("ofthe", 60.0), ("Dragon", 130.0)])
    fixed = correct_with_reference([line], "Cult of the Dragon")
    assert fixed == 1
    assert [w.text for w in line.words] == ["Cult", "of", "the", "Dragon"]
    assert line.words[1].x == 60.0
    assert line.words[2].x > 60.0


def test_offline_spell_post_fixes_ocr_errors_and_keeps_proper_nouns():
    from flip2pdf.ocr.spell_post import correct_ocr_spelling

    line = _line(
        [
            ("Though", 10.0),
            ("thc", 80.0),
            ("Waterdeep", 120.0),
            ("allies", 220.0),
            ("ofthe", 280.0),
            ("frec", 350.0),
            ("world.", 410.0),
        ]
    )
    fixed = correct_ocr_spelling([line])
    assert fixed >= 3
    assert [w.text for w in line.words] == [
        "Though",
        "the",
        "Waterdeep",
        "allies",
        "of",
        "the",
        "free",
        "world.",
    ]


def test_inspect_pdf_pages_and_total_words(tmp_path: Path):
    line = _line([("Dragon", 20.0), ("Queen", 100.0)])
    builder = PdfBuilder(target_width_pt=600.0)
    builder.add_page(Image.new("RGB", (600, 300), "white"), [line])
    out = tmp_path / "stats.pdf"
    builder.save(out)

    rep = verify_pdf(out)
    assert rep.total_words == 2
    assert rep.has_toc is False
    pages = inspect_pdf_pages(out)
    assert len(pages) == 1
    assert pages[0].words == 2
    assert pages[0].width_px == 600
    assert pages[0].suggested_status == "Cover / Map"
    assert inspect_pdf_pages(out, anomalies_only=True) == pages


def test_qa_parse_page_range():
    from flip2pdf.pdf.qa import parse_page_range

    assert parse_page_range(None, 4) == [0, 1, 2, 3]
    assert parse_page_range("1,3-5", 10) == [0, 2, 3, 4]
    assert parse_page_range("2-20", 4) == [1, 2, 3]


def test_qa_compute_text_accuracy_separates_recall_from_order():
    from flip2pdf.pdf.qa import _compute_text_accuracy

    gt = "Left column first paragraph. Right column second paragraph."
    c, w, r, o = _compute_text_accuracy(gt, gt)
    assert (c, w, r, o) == (100.0, 100.0, 100.0, 100.0)

    swapped = "Right column second paragraph. Left column first paragraph."
    c2, w2, r2, o2 = _compute_text_accuracy(gt, swapped)
    assert r2 == 100.0  # All words captured
    assert o2 < 70.0  # Reading order mismatch caught


def test_qa_canonical_reading_order_fixes_indesign_reverse_columns(tmp_path: Path):
    from flip2pdf.pdf.qa import _extract_canonical_reading_order_text

    pdf_path = tmp_path / "indesign_reverse.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    # Emit RIGHT column first in PDF stream, then LEFT column (like WotC InDesign PDFs)
    page.insert_text((320, 100), "Right column line one", fontsize=12)
    page.insert_text((320, 120), "Right column line two", fontsize=12)
    page.insert_text((50, 100), "Left column line one", fontsize=12)
    page.insert_text((50, 120), "Left column line two", fontsize=12)
    doc.save(pdf_path)
    doc.close()

    doc = pymupdf.open(pdf_path)
    canonical = _extract_canonical_reading_order_text(doc[0])
    doc.close()

    assert canonical.index("Left column line one") < canonical.index("Right column line one")


def test_generate_visual_qa_pdf_creates_overlay(tmp_path: Path):
    from flip2pdf.pdf.qa import generate_visual_qa_pdf

    im = Image.new("RGB", (600, 400), "white")
    draw = ImageDraw.Draw(im)
    draw.text((40, 80), "Dragon Queen Adventure", fill="black")

    line = _line([("Dragon", 40.0), ("Queen", 110.0), ("Adventure", 180.0)], y=78.0, h=18.0)
    builder = PdfBuilder(target_width_pt=600.0)
    builder.add_page(im, [line])
    src_pdf = tmp_path / "sample.pdf"
    builder.save(src_pdf)

    overlay_pdf = tmp_path / "sample_qa.pdf"
    report = generate_visual_qa_pdf(src_pdf, overlay_pdf)
    assert overlay_pdf.is_file()
    assert report.pages_analyzed == 1
    assert report.pages[0].words == 3
    assert report.avg_quality_score >= 80.0
