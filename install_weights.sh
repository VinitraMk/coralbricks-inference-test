#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-all}" # all | bf16 | fp8
VENV_DIR="${VENV_DIR:-/opt/vllm-env}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "============================================================"
echo " 02_download_weights.sh — Model Weight Acquisition (${MODE})"
echo "============================================================"
echo "  HF_HOME                  : ${HF_HOME}"
echo "  HF_HUB_ENABLE_HF_TRANSFER: ${HF_HUB_ENABLE_HF_TRANSFER}"
mkdir -p "${HF_HOME}"

python3 - "${MODE}" << 'EOF'
import sys
from huggingface_hub import snapshot_download

mode = sys.argv[1]
models = {
    "bf16": "unsloth/Llama-3.3-70B-Instruct",
    "fp8":  "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
}

if mode == "all":
    targets = [models["bf16"], models["fp8"]]
elif mode in models:
    targets = [models[mode]]
else:
    raise SystemExit(f"Usage: $0 [all|bf16|fp8], got: {mode}")

for repo in targets:
    print(f"\n>>> Downloading {repo} (skipping duplicate original/* weights)...", flush=True)
    path = snapshot_download(repo_id=repo, ignore_patterns=["original/*"])
    print(f">>> Ready: {repo} -> {path}", flush=True)
EOF

echo -e "\n[OK] Weight download complete. Current cache footprint:"
du -sh "${HF_HOME}/hub"/models--* 2>/dev/null || true
