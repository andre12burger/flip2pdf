# Ephemeral Colab Batch Worker (`flip2pdf batch-run`)

`flip2pdf v2` separates **collection intelligence (Control Plane)** from **GPU PDF processing (Compute Worker)** so large collections of hundreds of PDFs can run cleanly on Google Colab GPUs (T4 / L4 / A100) without duplicating logic inside a notebook.

---

## Architecture: Local Control Plane + Ephemeral Compute Worker

```text
+-----------------------------------+        colab_queue.json (optional)        +-------------------------------------+
| Local Machine (Control Plane)     | ------------------------------------------> | Google Colab VM (Compute Worker)    |
| - Audit history / MCP server      |                                             | - CUDA GPU via onnxruntime-gpu      |
| - Interactive DirectML / WinRT    |        repaired PDF + .ir.json.gz +         | - Stage 1 PDF at a time on /content |
| - Generates explicit target queue | <------------------------------------------ | - Atomic manifest.json per file     |
+-----------------------------------+               manifest.json                 +-------------------------------------+
```

### Why SSD Staging Matters on Colab
Google Drive FUSE (`/content/drive/MyDrive/...`) has high latency on random reads/writes and small temp churn. `BatchWorkerService` copies **one PDF at a time** into `--staging-dir` (`/content/work` local SSD), runs repair/optimization/export locally, commits results atomically (`tmp + fsync + os.replace`) back to `--output-dir`, and deletes that file's staging folder in a `finally:` block before moving on. VM disk usage stays bounded to a single document.

---

## Execution Provider Priority (`FLIP2PDF_DEVICE`)

`flip2pdf` selects ONNX Runtime execution providers in priority order:

1. `CUDAExecutionProvider` (Linux / Windows NVIDIA CUDA via `onnxruntime-gpu`)
2. `DmlExecutionProvider` (Windows DirectML via `onnxruntime-directml`, when `FLIP2PDF_USE_DIRECTML=true`)
3. `CPUExecutionProvider` (universal fallback)

Set `FLIP2PDF_DEVICE=auto|cuda|dml|cpu` to override (`cuda` or `dml` fail explicitly if the requested provider is missing).

---

## CLI Usage

Process an entire folder recursively (resuming safely from `manifest.json`):

```bash
flip2pdf batch-run \
  --input-dir "/content/drive/MyDrive/Library/Input" \
  --output-dir "/content/drive/MyDrive/Library/Repaired" \
  --staging-dir "/content/work" \
  --optimize \
  --compress-ir
```

Process only a targeted list generated from your local Control Plane:

```bash
flip2pdf batch-run \
  --input-dir "/content/drive/MyDrive/Library" \
  --output-dir "/content/drive/MyDrive/Library_Repaired" \
  --staging-dir "/content/work" \
  --queue "/content/drive/MyDrive/Library/colab_queue.json" \
  --optimize \
  --compress-ir
```

### Key Flags

- `--dry-run`: Lists pending vs. skipped (`done` with matching `input_sha256`) documents without modifying files.
- `--max-files N`: Caps how many pending documents run in the current session.
- `--force`: Reprocesses documents even if `manifest.json` already marks them `done` with matching SHA-256.
- `--compress-ir`: Writes gzip-compressed `.ir.json.gz` artifacts beside repaired PDFs to save Drive space.
- `--export-formats json,markdown,html,xml`: Optionally exports structured formats directly during the batch run.

---

## Thin Colab Launcher & Compute Unit Protection

Open [notebooks/colab_batch_worker.ipynb](../notebooks/colab_batch_worker.ipynb) directly in Google Colab:

1. Installs `flip2pdf[colab]` directly from GitHub (`winrt-*` packages are automatically skipped on Linux via `sys_platform == 'win32'`), and reinstalls `onnxruntime-gpu` after removing `rapidocr`'s CPU `onnxruntime` wheel so `CUDAExecutionProvider` is active on first run without restarting the runtime.
2. Mounts Google Drive and exposes all flags via Colab `#@param` fields.
3. Confirms `CUDAExecutionProvider` is active before starting OCR.
4. Streams `flip2pdf batch-run` output live inside a `try ... finally` guard that invokes `google.colab.runtime.unassign()` when `AUTO_UNASSIGN_RUNTIME=True`, preventing idle GPU charges if a batch finishes early or fails.
