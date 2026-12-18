#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 1 ]]; then
  echo "Usage: $0 <hf_repo_id> [hf_repo_id_2 ...]"
  echo "Example: $0 Qwen/Qwen3.5-122B-A10B-FP8"
  exit 1
fi

VENV_DIR="${VENV_DIR:-/opt/vllm-env}"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "============================================================"
echo " download_weights.sh — Model Weight Acquisition"
echo "============================================================"
echo "  HF_HOME                   : ${HF_HOME}"
echo "  HF_HUB_ENABLE_HF_TRANSFER : ${HF_HUB_ENABLE_HF_TRANSFER}"
echo "  Repos                     : $*"
mkdir -p "${HF_HOME}"

python3 - "$@" << 'PYEOF'
import sys
from huggingface_hub import snapshot_download

for repo in sys.argv[1:]:
    print(f"\n>>> Downloading {repo}...", flush=True)
    path = snapshot_download(repo_id=repo, ignore_patterns=["original/*"])
    print(f">>> Ready: {repo} -> {path}", flush=True)
PYEOF

echo -e "\n[OK] Weight download complete. Current cache footprint:"
du -sh "${HF_HOME}/hub"/models--* 2>/dev/null || true