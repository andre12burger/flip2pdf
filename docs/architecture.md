# flip2pdf v2 Architecture

## Overview

`flip2pdf v2` decouples document analysis from output generation via an immutable canonical **Document Intermediate Representation (`DocumentIR`)**. Every input source (scanned PDF, broken-CMap PDF, flipbook CDN, HAR capture, saved HTML, or image folder) passes through layout segmentation and cascade OCR once, producing structured `PageDocument` records that feed both the **Surgical PDF Emitter** and **Structured Multi-Format Exporters**.

```text
[PDF / Flipbook / HAR / HTML / Folder]
                 │  (AsyncIterator + Bounded Queue + Disk Checkpoint)
                 ▼
       ┌───────────────────┐
       │  CascadeOcrService│  DBNet + PP_DOC_LAYOUTV2 + EN/Latin PP-OCRv5
       │   + Rescue Pass   │  (Gap / Low-Conf / Suspicious Token Crops)
       └─────────┬─────────┘
                 ▼
         Canonical DocumentIR (Pydantic v2 frozen=True, .ir.json)
           │                                   │
           ▼                                   ▼
 ┌─────────────────────────┐       ┌──────────────────────────┐
 │ SurgicalPdfEmitter      │       │ ExportService            │
 │ + TextStripper (pikepdf)│       │ + TableReconstructor     │
 │ + Shared GlyphlessFont  │       │ + TextFlow (Reflow/Hyphen│
 │ + PdfOptimizer (Lossless│       │ + AssetExtractor (PNG)   │
 └─────────────────────────┘       │ -> JSON / MD / HTML / XML│
                                   └──────────────────────────┘
```

## Layer Boundaries

1. **Domain (`src/flip2pdf/domain/`):** Pure Pydantic v2 frozen models (`ir.py`), rescue/strip policies (`policies.py`), and domain exceptions (`exceptions.py`) with zero I/O dependencies.
2. **Services (`src/flip2pdf/services/`):** Pure domain & orchestration logic (`page_classifier.py`, `spatial_merger.py`, `layout_ordering.py`, `cascade_ocr.py`, `text_postprocessor.py`, `qa_inspector.py`, `pdf_repair_service.py`, `pipeline_orchestrator.py`, `table_reconstructor.py`, `text_flow.py`, `export_service.py`).
3. **Repositories (`src/flip2pdf/repositories/`):** Concrete implementations of async `Protocol`s in `interfaces.py`:
   - `pdf/`: `SharedGlyphlessFontBuilder`, `strip_page_text`, `SurgicalPdfEmitter`, `PdfOptimizer`, `AssetExtractor`.
   - `ocr/`: `DbNetTextDetector`, `OnnxLatinTextRecognizer`, `WinRtTextRecognizer`, `RapidLayoutAnalyzer`, `crop_preprocessor`.
   - `adapters/`: Streaming `AnyFlipStreamAdapter`, `FlipHtml5StreamAdapter`, `SavedHtmlStreamAdapter`, `HarStreamAdapter`, `PdfStreamAdapter`, `LocalDirStreamAdapter`, backed by `ResilientHttpFetcher`.
   - `exporters/`: `JsonDocumentExporter`, `MarkdownDocumentExporter`, `HtmlDocumentExporter`, `XmlDocumentExporter`.
   - `checkpoint_store.py`: Atomic `.ir.json` & raw asset disk persistence.
4. **Composition Root & API (`main.py`, `api/`):** DI wiring (`AppContainer`), async CLI (`flip2pdf`), and `stdio` MCP v2 server (`flip2pdf-mcp`) with structured `structlog` JSON on `stderr`.
