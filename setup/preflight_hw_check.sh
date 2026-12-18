#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo " 00_preflight.sh — Read-Only Host & Access Validation"
echo "============================================================"

echo -e "\n[1/5] GPU Inventory & Driver"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

echo -e "\n[2/5] GPU Interconnect Topology (verify NV# / NVLink for TP=2)"
nvidia-smi topo -m

echo -e "\n[3/5] Disk Layout (verify >= 300 GB available on /workspace, >= 30 GB on /)"
df -h / /workspace 2>/dev/null || df -h /

echo -e "\n[4/5] Environment Variables"
echo "  HF_HOME                  = ${HF_HOME:-<UNSET>}"
echo "  HF_HUB_ENABLE_HF_TRANSFER= ${HF_HUB_ENABLE_HF_TRANSFER:-<UNSET>}"
echo "  HF_TOKEN                 = ${HF_TOKEN:+<SET>}${HF_TOKEN:-<UNSET>}"
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "  [WARN] HF_TOKEN is unset. Shared cloud IPs may hit HF rate limits (HTTP 429)."
fi

echo -e "\n[5/5] Hugging Face Access & CDN Speed Check (10s probe -> /dev/null)"
AUTH_HEADER=()
if [[ -n "${HF_TOKEN:-}" ]]; then
  AUTH_HEADER=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

for repo in \
  "unsloth/Llama-3.3-70B-Instruct" \
  "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic"
do
  code=$(curl -sS -o /dev/null -w "%{http_code}" "${AUTH_HEADER[@]}" \
    "https://huggingface.co/${repo}/resolve/main/config.json")
  echo "  Repo check ${repo}: HTTP ${code}"
  if [[ "$code" != "200" && "$code" != "302" ]]; then
    echo "  [ERROR] Cannot access ${repo} (HTTP ${code}). Check HF_TOKEN / access."
    exit 1
  fi
done

curl -L -sS --max-time 10 -o /dev/null \
  -w "  HF single-stream speed: %{speed_download} B/s (%{size_download} bytes in %{time_total}s)\n" \
  "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors" || true

echo -e "\n[OK] Preflight checks complete."
