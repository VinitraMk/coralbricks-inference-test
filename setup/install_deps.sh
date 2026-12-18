#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${VENV_DIR:-/opt/vllm-env}"
UV_CACHE="${UV_CACHE_DIR:-/tmp/uv-cache}"
VLLM_PKG="${VLLM_VERSION:+vllm==${VLLM_VERSION}}"
VLLM_PKG="${VLLM_PKG:-vllm}"

echo "============================================================"
echo " 01_install_env.sh — Isolated Local-SSD vLLM Environment"
echo "============================================================"
echo "  VENV_DIR : ${VENV_DIR}"
echo "  UV_CACHE : ${UV_CACHE}"
echo "  VLLM_PKG : ${VLLM_PKG}"

echo -e "\n[1/4] Installing uv package manager"
pip install -q -U uv

echo -e "\n[2/4] Creating Python 3.12 venv on local SSD (${VENV_DIR})"
uv venv "${VENV_DIR}" --python 3.12
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo -e "\n[3/4] Installing vLLM + benchmark & plotting dependencies (binary wheels only)"
UV_CACHE_DIR="${UV_CACHE}" uv pip install \
  "${VLLM_PKG}" \
  huggingface_hub \
  hf_transfer \
  httpx \
  openai \
  datasets \
  numpy \
  pandas \
  matplotlib

echo -e "\n[4/4] Verifying PyTorch, CUDA, vLLM, and GPU visibility"
python3 -c "
import torch, vllm
print('  PyTorch :', torch.__version__)
print('  CUDA    :', torch.version.cuda)
print('  vLLM    :', vllm.__version__)
print('  GPUs    :', torch.cuda.device_count())
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, 'No CUDA GPUs visible!'
"

echo -e "\n[OK] Environment ready. Activate with: source ${VENV_DIR}/bin/activate"
