# Infrastructure & Environment Setup Guide

This document describes the hardware sizing rationale, cloud provisioning steps, and reproducible setup workflow used for benchmarking **Llama-3.3-70B-Instruct** on **vLLM**.

Setup is intentionally separated into three idempotent scripts (`00_preflight.sh`, `01_install_env.sh`, `02_download_weights.sh`) so each stage has a distinct purpose and fresh spot/on-demand instances can be validated before spending time downloading ~215 GB of weights.

---

## 1. Model Selection & Hardware Sizing

### Model Choice (50B+ Parameters)
* **Baseline (BF16):** `unsloth/Llama-3.3-70B-Instruct` (70.55B dense parameters — exact ungated mirror of `meta-llama/Llama-3.3-70B-Instruct` BF16 weights eliminating Meta license-gate delays on ephemeral instances).
<!--
* **Quantized (FP8 W8A8):** `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic` (dynamic per-token activation + per-channel weight FP8 in `compressed-tensors` format, native Hopper Tensor Core execution). -- Optional -->
* **Why Llama-3.3-70B-Instruct over alternatives:**
  * Most dedicated open `-Coder` dense models (`Qwen2.5-Coder-32B`, `Codestral-22B`) are under 50B parameters, while 236B–480B MoE coders require 4x–8x H100s. Bigger models are may be too heavy for this test.
  * Strong coding & instruction-following performance without bilingual token-leak artifacts (sometimes happens with Qwen).

---

## 2. Cloud Provisioning (RunPod)

### Instance & Region Selection
1. **GPU:** `2x H200 SXM` (preferred) or `2x H100 NVL` / `2x H100 SXM`.
   * *Spot vs. On-Demand:* Use Spot/Interruptible where capacity is available; if RunPod has no Spot inventory for `2x H200/H100`, use On-Demand (billed per millisecond) and terminate immediately between sessions.
2. **Region:** Prefer a **US region** when available. Empirically, `eur-is-4` (Iceland) exhibited fast Hugging Face CDN throughput (`~100 MB/s` single-stream) but sluggish PyPI resolution (`3m+`).
3. **Base Container Image:** RunPod PyTorch template (`CUDA 12.x` preferred; CUDA 13.x host drivers remain backward-compatible with vLLM's bundled CUDA 12.x wheels inside the isolated venv).

### Storage Layout (Important Performance Distinction)
| Mount | RunPod Setting | Size | Purpose | Why |
|---|---|---:|---|---|
| `/` | **Container Disk** | `50 GB` | OS, `/opt/vllm-env`, `/tmp/uv-cache` | Local SSD — fast for unpacking 20k+ tiny Python wheel files. |
| `/workspace` | **Volume Disk (Legacy)** | `350 GB` | `HF_HOME` weights (~215 GB), repo, logs, results | Large capacity + persists across Pod Stop/Start without Global Volume IOPS charges. Avoid placing Python venvs here on MooseFS (`mfs#`) mounts. |

> **Disk-constrained fallback (`200 GB`):** Download BF16 only (`02_download_weights.sh bf16`), run Exp 0 Baseline, delete the BF16 cache, then run `02_download_weights.sh fp8` for Exp 1–5.

### Environment Variables (Set in Pod Overrides)
Configure these in RunPod's **Set overrides $\rightarrow$ Environment Variables** before deploying (never commit `HF_TOKEN` to git):
* `HF_TOKEN` = `<your_hf_read_token>` *(prevents HTTP 429 rate-limits on shared datacenter IPs)*
* `HF_HOME` = `/workspace/hf_cache`
* `HF_HUB_ENABLE_HF_TRANSFER` = `1`

---

## 3. Reproducible Bootstrap Workflow

After SSHing into a fresh pod and cloning this repository into `/workspace/coralbricks-inference-test`:

```bash
cd /workspace/coralbricks-inference-test
chmod +x scripts/setup/*.sh

# Step 1: Validate GPU, NVLink (NV#), disk space, env vars, and HF CDN speed (~15s)
./setup/preflight_hw_check.sh

# Step 2: Create isolated Python 3.12 venv on local SSD (/opt/vllm-env) & verify vLLM (~1-4m)
./setup/install_deps.sh
# Optional: pin exact version via VLLM_VERSION=0.x.y ./scripts/setup/01_install_env.sh

# Step 3: Pull BF16 + FP8 checkpoints into /workspace/hf_cache (~5-6m on 100+ MB/s links)
./setup/download_weights.sh all

