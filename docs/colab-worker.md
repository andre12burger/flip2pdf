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


---

## Live Progress & Non-TTY Output (`tqdm`)

`flip2pdf batch-run` renders live batch progress to **`stderr`** (keeping **`stdout`** strictly reserved for final JSON summary output):

- **Interactive TTY:** displays a `tqdm` progress bar showing current file, completed/failed counts, and average seconds per page (`s/p`).
- **Non-TTY / Colab / WSL Pipes:** emits clean single-line status updates (`[batch 3/100] done ... eta=...`) without carriage-return (`\r`) redraw noise.
- Pass `--no-progress` to disable progress lines altogether.

---

## Headless Colab Runs via WSL + `google-colab-cli`

You can trigger and monitor Colab GPU runs directly from a headless Linux/WSL terminal without keeping a browser tab open, saving local RAM/CPU:

1. **Ensure a Linux WSL distro (e.g. `Ubuntu-24.04`) is installed on Windows:**
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
2. **Inside WSL/Linux, install `google-colab-cli` and complete first-time OAuth2 sign-in:**
   ```bash
   pip install --upgrade google-colab-cli
   colab sessions   # triggers first-time Google OAuth2 prompt (or use --auth adc)
   ```
3. **Launch [`scripts/colab_wsl_batch.sh`](../scripts/colab_wsl_batch.sh) with your Drive paths:**
   ```bash
   GPU_TYPE=L4 \
   INPUT_DIR="/content/drive/MyDrive/Library/Input" \
   OUTPUT_DIR="/content/drive/MyDrive/Library/Repaired" \
   QUEUE_PATH="/content/drive/MyDrive/Library/colab_queue.json" \
   MAX_FILES=100 \
   bash scripts/colab_wsl_batch.sh
   ```

> [!NOTE]
> The script provisions a named GPU session (`colab new -s ... --gpu L4`), mounts Google Drive (`colab drivemount`), installs `flip2pdf[colab]` + `onnxruntime-gpu`, verifies `CUDAExecutionProvider`, runs `flip2pdf batch-run` via `colab exec --timeout 0`, and stops the session automatically on exit (`colab stop -s ...`; set `AUTO_STOP=0` to keep the runtime alive).


---

## Adaptive GPU Planning, Parallel Sharding & Zero-Touch SSH (`v2.2.0`)

`flip2pdf` can predict workload runtime/cost and eliminate interactive Drive mount `/dev/tty` prompts:

- **Adaptive Planner (`flip2pdf batch-plan` / `flip2pdf_plan_batch`):** estimates pages, wall-clock duration, and Compute Units across GPU tiers (`T4`, `L4`, `G4`, `A100`), chooses GPU fallback order (`balanced`, `speed`, `economy`), and balances pending items into `K` shards via LPT bin-packing.
- **Zero-Touch Bridge (`flip2pdf colab-run --transport ssh` / `flip2pdf_colab_run_batch`):** provisions GPUs in WSL2 via `google-colab-cli`, auto-provisions an Ed25519 key in `~/.ssh/id_ed25519`, transfers each PDF via `scp` over `colab ssh --proxy-mode`, repairs with CUDA on Colab, writes outputs atomically back, stops all sessions in `finally:`, and merges shard manifests via `batch-merge-manifests`.
- **Parallel Drive Mode (`scripts/colab_wsl_parallel.sh`):** for workflows already stored on Google Drive when running inside an interactive WSL TTY (`MAX_WORKERS=2`, `POLICY=balanced`).
