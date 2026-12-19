#!/usr/bin/env bash
set -euo pipefail

VENV_DIR="${VENV_DIR:-/opt/vllm-env}"
UV_CACHE="${UV_CACHE_DIR:-/tmp/uv-cache}"

pip install -q -U uv
uv venv "${VENV_DIR}" --python 3.12
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

UV_CACHE_DIR="${UV_CACHE}" uv pip install \
  vllm huggingface_hub hf_transfer httpx openai datasets numpy pandas matplotlib

python3 -c "import torch, vllm; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| vLLM:', vllm.__version__, '| GPUs:', torch.cuda.device_count())"
EOF