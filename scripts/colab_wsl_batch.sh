#!/usr/bin/env bash
set -euo pipefail

# Headless Google Colab GPU batch runner via google-colab-cli (WSL / Linux / macOS).
# Prerequisites inside WSL/Linux:
#   pip install google-colab-cli
#   colab sessions   # triggers first-time OAuth2 login (or use --auth adc)

SESSION_NAME="${SESSION_NAME:-flip2pdf-batch}"
GPU_TYPE="${GPU_TYPE:-L4}"
GPU_FALLBACK="${GPU_FALLBACK:-${GPU_TYPE}}"
HIGH_MEM="${HIGH_MEM:-0}"
MOUNT_DRIVE="${MOUNT_DRIVE:-1}"
DRIVE_MOUNT_PATH="${DRIVE_MOUNT_PATH:-/content/drive}"
LANGUAGE="${LANGUAGE:-en}"
MAX_FILES="${MAX_FILES:-0}"
FLIP2PDF_REF="${FLIP2PDF_REF:-main}"
INPUT_DIR="${INPUT_DIR:-/content/drive/MyDrive/flip2pdf/input}"
OUTPUT_DIR="${OUTPUT_DIR:-/content/drive/MyDrive/flip2pdf/output}"
QUEUE_PATH="${QUEUE_PATH:-}"
MANIFEST_PATH="${MANIFEST_PATH:-}"
STAGING_DIR="${STAGING_DIR:-/content/work}"
AUTO_STOP="${AUTO_STOP:-1}"

if ! command -v colab >/dev/null 2>&1; then
  echo "Error: 'colab' CLI not found. Install google-colab-cli in WSL/Linux first:" >&2
  echo "  pip install --upgrade google-colab-cli" >&2
  exit 1
fi

cleanup() {
  if [[ "${AUTO_STOP}" == "1" ]]; then
    echo "[wsl-colab] Stopping Colab session '${SESSION_NAME}'..." >&2
    colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

IFS=',' read -ra _GPU_LIST <<<"${GPU_FALLBACK}"
ALLOCATED_GPU=""
for _CAND_GPU in "${_GPU_LIST[@]}"; do
  _CAND_GPU="$(echo "${_CAND_GPU}" | xargs)"
  [[ -z "${_CAND_GPU}" ]] && continue
  GPU_TYPE="${_CAND_GPU}"
  NEW_ARGS=(new -s "${SESSION_NAME}" --gpu "${GPU_TYPE}")
  if [[ "${HIGH_MEM}" == "1" && "${GPU_TYPE}" != "L4" ]]; then
    NEW_ARGS+=(--high-mem)
  fi
  echo "[wsl-colab] Provisioning Colab session '${SESSION_NAME}' (gpu=${GPU_TYPE})..." >&2
  if colab "${NEW_ARGS[@]}"; then
    ALLOCATED_GPU="${GPU_TYPE}"
    break
  fi
  echo "[wsl-colab] GPU '${GPU_TYPE}' unavailable; trying next fallback..." >&2
done
if [[ -z "${ALLOCATED_GPU}" ]]; then
  echo "Error: Failed to provision any GPU from '${GPU_FALLBACK}'." >&2
  exit 1
fi

if [[ "${MOUNT_DRIVE}" == "1" ]]; then
  echo "[wsl-colab] Mounting Google Drive at '${DRIVE_MOUNT_PATH}'..." >&2
  colab drivemount -s "${SESSION_NAME}" "${DRIVE_MOUNT_PATH}"
fi

echo "[wsl-colab] Installing flip2pdf[${FLIP2PDF_REF}] + CUDA runtime..." >&2
colab exec -s "${SESSION_NAME}" --timeout 0 \
  --env "FLIP2PDF_REF=${FLIP2PDF_REF}" <<'PY'
import os
import subprocess
import sys

ref = os.environ["FLIP2PDF_REF"]
pkg = f"flip2pdf[colab] @ git+https://github.com/andre12burger/flip2pdf.git@{ref}"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "pip"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"], check=False)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "--force-reinstall", "onnxruntime-gpu"],
    check=True,
)
PY

echo "[wsl-colab] Verifying CUDAExecutionProvider and preload_dlls()..." >&2
colab exec -s "${SESSION_NAME}" --timeout 120 <<'PY'
import onnxruntime as ort
from flip2pdf.repositories.ocr.onnx_runtime import (
    preload_cuda_runtime,
    resolve_rapid_engine_flags,
    select_onnx_providers,
)

preloaded = preload_cuda_runtime()
avail = ort.get_available_providers()
selected = select_onnx_providers(device="auto", available_providers=avail)
use_cuda, _ = resolve_rapid_engine_flags(device="cuda", available_providers=avail)
print("onnxruntime:", ort.__version__, "| preload_dlls:", preloaded, "| providers:", avail)
assert use_cuda and "CUDAExecutionProvider" in selected, f"CUDA missing: {avail}"
PY

echo "[wsl-colab] Running flip2pdf batch-run (max_files=${MAX_FILES})..." >&2
colab exec -s "${SESSION_NAME}" --timeout 0 \
  --env "FLIP2PDF_DEVICE=cuda" \
  --env "PYTHONUNBUFFERED=1" \
  --env "INPUT_DIR=${INPUT_DIR}" \
  --env "OUTPUT_DIR=${OUTPUT_DIR}" \
  --env "STAGING_DIR=${STAGING_DIR}" \
  --env "LANGUAGE=${LANGUAGE}" \
  --env "MAX_FILES=${MAX_FILES}" \
  --env "QUEUE_PATH=${QUEUE_PATH}" \
  --env "MANIFEST_PATH=${MANIFEST_PATH}" <<'PY'
import os
import subprocess

cmd = [
    "flip2pdf",
    "batch-run",
    "--input-dir", os.environ["INPUT_DIR"],
    "--output-dir", os.environ["OUTPUT_DIR"],
    "--staging-dir", os.environ["STAGING_DIR"],
    "--lang", os.environ["LANGUAGE"],
    "--max-files", os.environ["MAX_FILES"],
    "--optimize",
    "--compress-ir",
]
queue_path = os.environ.get("QUEUE_PATH", "").strip()
if queue_path:
    cmd.extend(["--queue", queue_path])
manifest_path = os.environ.get("MANIFEST_PATH", "").strip()
if manifest_path:
    cmd.extend(["--manifest", manifest_path])

with subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
) as proc:
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()

if rc != 0:
    raise SystemExit(rc)
PY

echo "[wsl-colab] Batch execution finished." >&2
