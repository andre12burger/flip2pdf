#!/usr/bin/env bash
set -euo pipefail

# Parallel Colab batch runner (Drive mount mode with adaptive GPU sharding & fallback).
# Note: Google Drive drivemount requires an interactive TTY once per session; for
# 100% zero-touch automation without TTY prompts, use: flip2pdf colab-run --transport ssh

INPUT_DIR="${INPUT_DIR:-/content/drive/MyDrive/flip2pdf/input}"
OUTPUT_DIR="${OUTPUT_DIR:-/content/drive/MyDrive/flip2pdf/output}"
QUEUE_PATH="${QUEUE_PATH:-}"
SHARDS_DIR="${SHARDS_DIR:-/tmp/flip2pdf_shards}"
POLICY="${POLICY:-balanced}"
MAX_WORKERS="${MAX_WORKERS:-2}"
TARGET_MINUTES="${TARGET_MINUTES:-90}"
LANGUAGE="${LANGUAGE:-en}"
FLIP2PDF_REF="${FLIP2PDF_REF:-v2.2.0}"
AUTO_STOP="${AUTO_STOP:-1}"

if ! command -v colab >/dev/null 2>&1; then
  echo "Error: 'colab' CLI not found. Install google-colab-cli first." >&2
  exit 1
fi
if ! command -v flip2pdf >/dev/null 2>&1; then
  echo "Error: 'flip2pdf' CLI not found locally." >&2
  exit 1
fi

PLAN_ARGS=(
  batch-plan
  --input-dir "${INPUT_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --policy "${POLICY}"
  --max-workers "${MAX_WORKERS}"
  --target-minutes "${TARGET_MINUTES}"
  --shards-dir "${SHARDS_DIR}"
)
if [[ -n "${QUEUE_PATH}" ]]; then
  PLAN_ARGS+=(--queue "${QUEUE_PATH}")
fi

PLAN_JSON="$(flip2pdf "${PLAN_ARGS[@]}")"
ACTIVE_SESSIONS=()

cleanup() {
  if [[ "${AUTO_STOP}" == "1" ]]; then
    for sess in "${ACTIVE_SESSIONS[@]:-}"; do
      [[ -n "${sess}" ]] && colab stop -s "${sess}" >/dev/null 2>&1 || true
    done
  fi
}
trap cleanup EXIT

mapfile -t SHARD_LINES < <(
  python3 -c '
import json, sys
plan = json.loads(sys.stdin.read())
for s in plan.get("shards", []):
    if s.get("item_count", 0) > 0:
        print(f"{s[\"shard_index\"]}|{s[\"session_name\"]}|{",".join(s[\"gpu_candidates\"])}|{s[\"queue_path\"]}|{s[\"manifest_path\"]}")
' <<<"${PLAN_JSON}"
)

if [[ "${#SHARD_LINES[@]}" -eq 0 ]]; then
  echo "[parallel-colab] Nothing pending to process." >&2
  exit 0
fi

# Provision & mount each worker sequentially (handles interactive Drive auth cleanly)
WORKER_SPECS=()
for line in "${SHARD_LINES[@]}"; do
  IFS='|' read -r s_idx s_name gpu_csv q_path m_path <<<"${line}"
  IFS=',' read -ra gpu_list <<<"${gpu_csv}"
  allocated=""
  for tier in "${gpu_list[@]}"; do
    echo "[parallel-colab] Provisioning '${s_name}' with --gpu ${tier}..." >&2
    if colab new -s "${s_name}" --gpu "${tier}"; then
      allocated="${tier}"
      break
    fi
  done
  if [[ -z "${allocated}" ]]; then
    echo "Error: Could not allocate any GPU tier (${gpu_csv}) for ${s_name}." >&2
    exit 1
  fi
  ACTIVE_SESSIONS+=("${s_name}")
  colab drivemount -s "${s_name}" /content/drive
  WORKER_SPECS+=("${s_idx}|${s_name}|${q_path}|${m_path}")
done

# Run all shards concurrently across provisioned Colab GPUs
PIDS=()
SHARD_MANIFESTS=()
for spec in "${WORKER_SPECS[@]}"; do
  IFS='|' read -r s_idx s_name q_path m_path <<<"${spec}"
  SHARD_MANIFESTS+=("${m_path}")
  (
    echo "[parallel-colab] Installing v${FLIP2PDF_REF} on ${s_name}..." >&2
    colab exec -s "${s_name}" --timeout 0 --env "FLIP2PDF_REF=${FLIP2PDF_REF}" <<'PY'
import os, subprocess, sys
ref = os.environ["FLIP2PDF_REF"]
pkg = f"flip2pdf[colab] @ git+https://github.com/andre12burger/flip2pdf.git@{ref}"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "--force-reinstall", "onnxruntime-gpu"], check=True)
PY
    colab exec -s "${s_name}" --timeout 0 \
      --env "FLIP2PDF_DEVICE=cuda" \
      --env "PYTHONUNBUFFERED=1" \
      --env "INPUT_DIR=${INPUT_DIR}" \
      --env "OUTPUT_DIR=${OUTPUT_DIR}" \
      --env "QUEUE_PATH=${q_path}" \
      --env "MANIFEST_PATH=${m_path}" \
      --env "LANGUAGE=${LANGUAGE}" <<'PY'
import os, subprocess
cmd = [
    "flip2pdf", "batch-run",
    "--input-dir", os.environ["INPUT_DIR"],
    "--output-dir", os.environ["OUTPUT_DIR"],
    "--staging-dir", "/content/work",
    "--queue", os.environ["QUEUE_PATH"],
    "--manifest", os.environ["MANIFEST_PATH"],
    "--lang", os.environ["LANGUAGE"],
    "--optimize", "--compress-ir",
]
with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
    assert proc.stdout is not None
    for out_line in proc.stdout:
        print(out_line, end="", flush=True)
    rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
PY
  ) &
  PIDS+=("$!")
done

FAIL=0
for pid in "${PIDS[@]}"; do
  wait "${pid}" || FAIL=1
done

flip2pdf batch-merge-manifests \
  --input-dir "${INPUT_DIR}" \
  --output-dir "${OUTPUT_DIR}" \
  --base-manifest "${OUTPUT_DIR}/manifest.json" \
  "${SHARD_MANIFESTS[@]}"

exit "${FAIL}"
