# flip2pdf v2

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/andre12burger/flip2pdf/blob/main/notebooks/colab_batch_worker.ipynb)

**Canonical Document IR PDF Repair Engine, Lossless Optimizer, Flipbook Streamer, Structured Multi-Format Exporter (`JSON`, `Markdown`, `HTML`, `XML`), Resumable Batch Worker, and MCP v2 Server.**

`flip2pdf` turns scanned PDFs, broken-CMap PDFs, hybrid vector/image PDFs, flipbook CDNs, saved HTML, HAR captures, and image folders into:
1. **Impeccable searchable PDFs** using a shared minimal Unicode Type0 `GlyphlessFont` (`3 Tr`), lossless XObject preservation, and surgical page-by-page repair.
2. **Clean structured outputs** (`JSON`, GitHub-Flavored `Markdown`, XSS-escaped `HTML5`, and `ElementTree` `XML`) with reconstructed tables, paragraph reflow, de-hyphenation, and extracted PNG figure assets.

---

## Core Capabilities

- **Surgical Page Classifier (`PageClass`):** Inspects every page individually and avoids touching already clean content:
  - `VECTOR_CLEAN` & `OCR_HEALTHY` → untouched pass-through
  - `OCR_BROKEN` → strips broken `0 Tr` CMap text (`ALL_TEXT`) or stale `3 Tr` layers (`INVISIBLE_ONLY`) without recompressing images, then reinjects clean Unicode `GlyphlessFont`
  - `HYBRID_GAPS` → preserves native vector text and injects `3 Tr` **only** into uncovered raster gaps (tables/callouts)
  - `IMAGE_ONLY` → lossless in-place invisible Unicode text injection
- **3-Stage Cascade OCR + Rescue Pass:**
  - Stage 1: DBNet text detection + `PP_DOC_LAYOUTV2` semantic layout segmentation (`DirectML` GPU or CPU fallback)
  - Stage 2: Dedicated Latin/English ONNX recognition (`en_PP-OCRv5`, `latin_PP-OCRv5`, or native Windows `WinRT`)
  - Stage 3: Targeted Rescue Crops (`UNCOVERED_GAP`, `LOW_CONFIDENCE < 0.85`, or `SUSPICIOUS_TOKEN`) with 2x+ adaptive upscaling, parchment normalization, dark-banner auto-inversion, and NumPy IoS spatial merging
- **Shared Unicode `GlyphlessFont` (`< 15 KB` overhead):** Single document-wide Type0/CID font + `/ToUnicode` CMap + `q/Q` graphics isolation + full affine matrix support for `/Rotate` (`0°/90°/180°/270°`) and shifted `/CropBox` (`0` `?` characters).
- **Lossless PDF Optimizer (`--optimize`):** SHA-256 `/Image` XObject deduplication across pages, unreferenced resource pruning, Flate recompression, Fast Web View linearization, and TOC preservation / automatic `--generate-toc`.
- **Constant-Memory Streaming & Disk Checkpoints:** Bounded `asyncio.Queue` producer-consumer orchestration with atomic `.ir.json` checkpoints (`--resume`) and resilient HTTP fetching (`Retry-After` on `429` + per-page `large` → `mobile` fallback).
- **Multi-Format Exporters:** Reconstructs 2D tables (`table_reconstructor`), reflows and de-hyphenates EN/PT-BR paragraphs (`text_flow`), extracts `FIGURE` PNG crops safely, and writes semantic `JSON`, `Markdown`, `HTML5`, and `XML`.

---

## Installation

```bash
git clone https://github.com/andre12burger/flip2pdf.git
cd flip2pdf
pip install -e ".[ocr-fallback]"
```

On Windows with an AMD/NVIDIA/Intel GPU, add DirectML acceleration without requiring a CUDA Toolkit:

```bash
pip install -e ".[ocr-fallback,gpu-dml]"
```

On Linux or Google Colab with an NVIDIA CUDA GPU:

```bash
pip install -e ".[colab]"
```

(`select_onnx_providers()` prioritizes `CUDAExecutionProvider` > `DmlExecutionProvider` > `CPUExecutionProvider`, configurable via `FLIP2PDF_DEVICE=auto|cuda|dml|cpu`.)

---

## CLI Usage

```bash
# Inspect a PDF
flip2pdf inspect "book.pdf"

# Surgically repair and losslessly optimize an existing PDF + save Document IR
flip2pdf repair "book.pdf" -o "book_repaired.pdf" --lang en --optimize --generate-toc --save-ir "book.ir.json"

# Stream a flipbook CDN / HAR / HTML / PDF / image directory into a searchable PDF
flip2pdf fetch "https://anyflip.com/<user>/<book>/" -o "book.pdf" --lang pt-BR --optimize

# Export a saved .ir.json (or PDF) to JSON, Markdown, HTML, and XML + cropped figure PNGs
flip2pdf export "book.ir.json" -o "./exported/" --formats json,markdown,html,xml --extract-assets --pdf-source "book.pdf"

# Resumable SSD-staged batch repair (local or Google Colab CUDA worker)
flip2pdf batch-run --input-dir "./raw_pdfs" --output-dir "./repaired" --staging-dir "/content/work" --optimize --compress-ir

# Start MCP v2 stdio server
flip2pdf mcp
```
```

---

## MCP v2 Server (`flip2pdf-mcp`)

Compatible with both `mcp 2.x` (`MCPServer`) and `mcp 1.x` (`FastMCP`), emitting structured JSON logs strictly to `stderr` (`0` bytes of noise on `stdout`):

```json
{
  "mcpServers": {
    "flip2pdf": {
      "command": "flip2pdf-mcp",
      "env": {
        "FLIP2PDF_USE_DIRECTML": "true",
        "FLIP2PDF_OCR_CONCURRENCY": "1",
        "FLIP2PDF_LOG_LEVEL": "INFO"
      }
    }
  }
}
```

### Exposed MCP Tools

| Tool | Description |
| :--- | :--- |
| `flip2pdf_inspect_pdf` | Inspect page count, selectable text coverage, TOC presence, and size. |
| `flip2pdf_repair_pdf` | Classify pages and surgically repair/inject lossless OCR Unicode layers + optional optimize/TOC/IR. |
| `flip2pdf_fetch_flipbook` | Stream pages from URL, `.har`, `.html`, `.pdf`, or folder into a searchable PDF with checkpoint resume. |
| `flip2pdf_export_document` | Export `.ir.json` or PDF into `json`, `markdown`, `html`, and `xml` with optional PNG asset extraction. |

---

## Development, Colab Worker & Architecture

- [docs/architecture.md](docs/architecture.md) — Clean Architecture boundaries, `DocumentIR` schema, and quality gates (`ruff`, `mypy --strict`, `pytest`).
- [docs/colab-worker.md](docs/colab-worker.md) — Ephemeral Google Colab Pro (`CUDA`) batch worker pattern, SSD staging, atomic `manifest.json` resume, and [notebooks/colab_batch_worker.ipynb](notebooks/colab_batch_worker.ipynb).
