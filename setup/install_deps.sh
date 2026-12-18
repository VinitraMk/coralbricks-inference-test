#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo " 00_preflight.sh — Read-Only Host & Network Validation"
echo "============================================================"

echo -e "\n[1/5] GPU Inventory & Driver"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

echo -e "\n[2/5] GPU Interconnect Topology (verify NV# / NVLink for TP/EP)"
nvidia-smi topo -m

echo -e "\n[3/5] Disk Layout (verify free space on / and /workspace)"
df -h / /workspace 2>/dev/null || df -h /

echo -e "\n[4/5] Environment Variables"
echo "  HF_HOME                   = ${HF_HOME:-<UNSET>}"
echo "  HF_HUB_ENABLE_HF_TRANSFER = ${HF_HUB_ENABLE_HF_TRANSFER:-<UNSET>}"
echo "  HF_TOKEN                  = ${HF_TOKEN:+<SET>}${HF_TOKEN:-<UNSET (optional for ungated models)>}"

echo -e "\n[5/5] Hugging Face CDN Speed & Optional Repo Check"
AUTH_HEADER=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

if [[ "$#" -gt 0 ]]; then
  for repo in "$@"; do
    code=$(curl -sS -o /dev/null -w "%{http_code}" ${AUTH_HEADER[@]+"${AUTH_HEADER[@]}"} \
      "https://huggingface.co/${repo}/resolve/main/config.json")
    echo "  Repo check ${repo}: HTTP ${code}"
    if [[ "$code" != "200" && "$code" != "302" ]]; then
      echo "  [ERROR] Cannot access ${repo} (HTTP ${code})."
      exit 1
    fi
  done
else
  echo "  (No model repos passed; skipping per-repo check. Pass repo IDs as args to verify.)"
fi

curl -L -sS --max-time 10 -o /dev/null \
  -w "  HF single-stream speed: %{speed_download} B/s (%{size_download} bytes in %{time_total}s)\n" \
  "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors" || true

echo -e "\n[OK] Preflight checks complete."