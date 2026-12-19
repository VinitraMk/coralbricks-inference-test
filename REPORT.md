# CoralBricks Inference Benchmark — Qwen3.5-122B-A10B-FP8 on vLLM

Latency and throughput benchmarking + optimization of a 50B+ open MoE model on realistic agentic coding workloads using vLLM.

## Setup
- **Model:** `Qwen/Qwen3.5-122B-A10B-FP8` (122B total / 10B active MoE, 256 experts, block-wise FP8 `[128,128]`)
- **Hardware:** `2x NVIDIA H200 SXM` (`280.8 GiB` VRAM total, `NV18` NVLink) on RunPod (`$10.58/hr`)
- **Engine:** `vLLM v0.35.0` (V1 engine, `enable_chunked_prefill=True`, default `max_num_batched_tokens=8192`)
- **Dataset:** `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`)
  - **Single-turn cold mix (`data/openhands_cold_mix.jsonl`):** 50 Turn-1 short + 50 later-turn long prompts (min `3,398`, p50 `4,707`, p95 `7,374`, max `11,194` input tokens; `--custom-output-len 256`)
  - **Multi-turn (`data/openhands_multiturn.jsonl`):** 64 sequential 4-turn sessions (used for Prefix Caching evaluation)

See [`docs/setup_guide.md`](docs/setup_guide.md) and [`setup/`](setup/) for reproducible host validation, environment setup, and weight acquisition.

---

## Experiment Progression (Single-Turn Cold Mix)

VLLM serving command (final):
```
vllm serve Qwen/Qwen3.5-122B-A10B-FP8 \
  --tensor-parallel-size 2 \
  --max-model-len 16384 \
  --max-num-batched-tokens 16384 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' \
  --no-enable-prefix-caching \
  --port 8000 2>&1 | tee logs/<expt_id>.log
```

### Single-Turn Cold Mix — Interactive Regime (`C = 1, 16, 32`)

| Experiment | Flag Change | C=1 TPOT (ms) | C=16 Out tok/s | C=16 ITL P95 (ms) | C=32 Out tok/s | C=32 TPOT (ms) | C=32 ITL P95 (ms) | Verdict | Log |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Exp 0 (Baseline)** | `-tp 2 --max-model-len 16384 --no-enable-prefix-caching` | 4.36 | 914.3 | 10.85 | 1134.6 | 25.33 | 120.82 | Baseline (clean up to C=16) | [`exp0`](logs/exp0_cold_baseline.md) |
| **Exp 1 (EP)** | `+ --enable-expert-parallel` | 6.45 | 817.5 | 12.46 | 1014.3 | 27.91 | 129.67 | Regressed (dropped) | [`exp1`](logs/exp1_cold_ep2.md) |
| **Exp 2 (Chunk 2048)** | `Drop EP; + --max-num-batched-tokens 2048` | 4.65 | 565.5 | 115.28 | 654.3 | 44.40 | 117.41 | Regressed (dropped) | [`exp2`](logs/exp2_cold_chunk2048.md) |
| **Exp 2b (Chunk 16384)** | `--max-num-batched-tokens 16384` | 4.37 | 940.6 | **10.64** | 1204.8 | 21.99 | **14.85** | **Best smooth streaming (`ITL P95`)** | [`exp2b`](logs/exp2b_cold_chunk16384.md) |
| **Exp 3a (MTP k=2)** | `+ --speculative-config mtp (k=2)` | **2.44** | **1136.4** | 127.74 | **1436.6** | **18.73** | 184.61 | **Best throughput & TPOT (+27% tok/s, -26% TPOT; bursty ITL)** | [`exp3a`](logs/exp3_cold_mtp2.md) |
| **Exp 3b (MTP k=4)** | `+ --speculative-config mtp (k=4)` | **2.08** | **1245.1** | 138.58 | **1484.6** | **17.86** | 215.21 | **Peak throughput & lowest TPOT (+31% tok/s, -30% TPOT; diminishing returns past k=4)** | [`exp3b`](logs/exp3b_cold_mtp4.md) |

### Saturation Regime (`C = 64`)

| Experiment | C=64 Out tok/s | C=64 TTFT P95 (ms) | C=64 TPOT (ms) | C=64 ITL P95 (ms) | Note |
|---|---:|---:|---:|---:|---|
| **Exp 0 (Baseline)** | 1325.9 | 6349.9 | 36.58 | 177.18 | Compute-saturated (~28.2k tot tok/s) |
| **Exp 1 (EP)** | 1205.7 | 6788.3 | 40.45 | 190.65 | Worse across all metrics |
| **Exp 2 (Chunk 2048)** | 699.7 | 16100.5 | 68.42 | **116.99** | Capped ITL P95, but -47% throughput / 2.5x TTFT |
| **Exp 2b (Chunk 16384)** | 1384.1 | **5577.1** | 36.08 | 139.27 | Modest gains (+4.4% tok/s, -12% TTFT, -21% ITL) |
| **Exp 3a (MTP k=2)** | **1646.6** | 5819.7 | **26.84** | 333.11 | **+24.2% tok/s, -27% TPOT** (~34.6k tot tok/s; ~2.53 mean accept len), burstier ITL |
| **Exp 3b (MTP k=4)** | **1683.3** | 5856.6 | **25.58** | 337.74 | **+27% tok/s, -30% TPOT** (~35.4k tot tok/s; only +2.2% over k=2) |

## Detailed Remarks

### Exp 0 — Cold Baseline Highlights
- Single-request latency is fast (`C=1`: TTFT P50 `129.8 ms`, TPOT `4.36 ms`), so higher-`C` TTFT spikes (`6.35 s` at `C=64`) reflect queueing and compute saturation.
- `ITL P95` jumps ~11x from `C=16` (`10.85 ms`) to `C=32` (`120.82 ms`), reaching `177.18 ms` at `C=64`—pointing to prefill-decode contention where large incoming cold prefills (`max_num_batched_tokens=8192`) stall active decoding requests.

### Exp 1 - EP = 2 Highlights
- This experiment essentially regressed over the baseline, throughput drop while expected I had thought perhaps latenc
will improve but it hasn't. All latency metrics getting worse.

### Exp 2 - Modifying chunk prefill batch tokens
- Lowering `max-num-batched-tokens` to 2048 regressed across the board: throughput dropped ~47% at C=64 and ITL P95 spiked much earlier (starting at C=8). Splitting prompts into smaller chunks forced multiple prefill passes per prompt, each still reading nearly all 256 MoE experts' weights and interrupting decode more often.
- Increasing `max-num-batched-tokens` to 16384 processed more prompt tokens per pass, amortizing MoE weight reads and cutting prefill interruptions—lifting throughput (+6.2% at C=32, +4.4% at C=64) and dropping C=32 ITL P95 by 8.1x (120.8 → 14.9 ms).

### Exp 3 - Speculative decoding
- MTP (`k=2`, ~2.53 mean accepted tokens/step) cut `TPOT` by 17–44% across all Cs, since verifying 2 draft tokens on a sparse 256-expert MoE rides on idle H200 compute (~2 tokens/expert even at `C=64`).
- Because each request finished generating sooner, the server cleared more requests per second and lifted both output and total token throughput (`Out tok/s`, `Tot tok/s`), with the trade-off of burstier `ITL P95`.
- Pushing MTP from `k=2` to `k=4` further lowered `TPOT` and raised throughput across every concurrency (`2.1x` faster `C=1` TPOT, `+31%` `C=32` throughput vs. baseline).
- Marginal gains over `k=2` taper off at high concurrency (`+14%` at C=1 down to `+2.2%` at C=64) while `C=32` ITL P95 gets burstier (`215 ms`), indicating diminishing returns past `k=4`.

## Multi-Turn Agentic Evaluation (Prefix Caching: APC OFF vs. APC ON)

**Setup:** Disjoint 4-turn OpenHands conversations (`data/multi_turn/mt_c{8,16}_t{1..4}.jsonl`, 32 conversations per `C`, `--custom-output-len 256`, `--disable-shuffle`) run on our best cold config (`-tp 2 --max-model-len 16384 --max-num-batched-tokens 16384 --speculative-config mtp k=4`).

**VLLM serving command:**
```
vllm serve Qwen/Qwen3.5-122B-A10B-FP8 \
  --tensor-parallel-size 2 \
  --max-model-len 16384 \
  --max-num-batched-tokens 16384 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' \
  --enable-prefix-caching \
  --port 8000 2>&1 | tee logs/exp4b_mtp4_apc_stress.log
```

*Full turn-by-turn breakdown (T1–T4): [`logs/exp4_mtp4_apc_on.md`](logs/exp4_mtp4_apc_on.md) — Final Prefix Cache Hit Rate: **`60.8%`**.*

| C | Turn | Avg In Tok | Out tok/s (OFF → ON) | TTFT P95 ms (OFF → ON) | TPOT P50 ms (OFF → ON) | ITL P95 ms (OFF → ON) |
|---:|---:|---:|---|---|---|---|
| 8 | T1 | 3696 | 1146.1 → **1151.8** | 680.2 → **406.5** | 5.61 → 6.28 | 110.81 → 111.49 |
| 8 | T4 | 6384 | 773.1 → **934.1** (+21%) | 935.7 → **477.1** (2.0x) | 8.51 → **7.10** | 119.59 → **107.90** |
| 16 | T1 | 3811 | 1513.0 → **1814.6** (+20%) | 1207.5 → **671.6** | 8.27 → **7.14** | 109.43 → 122.92 |
| 16 | T4 | 6156 | 966.2 → **1289.3** (+33%) | 1850.4 → **622.4** (3.0x) | 12.85 → **8.97** (-30%) | 152.67 → **121.02** (-21%) |

### Detailed Remarks
- **TTFT stays flat as context grows:** With APC OFF, `C=16` `TTFT P95` climbed from `1208 → 1850 ms` (T1 → T4). With APC ON (`60.8%` hit rate), it stayed flat (`~620–815 ms`) and cut Turn-4 `TTFT P95` by **3.0x**.
- **Secondary decode & throughput gains:** Skipping cached prefill tokens reduced prefill-decode contention—lifting Turn-4 `Out tok/s` (`+33%`), lowering `TPOT` (`-30%`), and trimming `ITL P95` (`-21%`).
- **Cross-conversation Turn-1 hits:** Even T1 improved because the shared OpenHands system prompt exceeded Qwen3.5's `2,112`-token hybrid DeltaNet block size.

---

## Multi-Turn Agentic Evaluation Stress Testing (APC On)

<!--
## Trade-Offs
- *(To fill in after Exp 1–4: SLA vs. $/1M tokens, chunked prefill TTFT vs. ITL trade-off, hybrid DeltaNet 2,112-token block alignment for APC, quantization quality gate.)*

## Ship Readiness
- **Spot / Cold-Start Resilience:** First-boot JIT compilation on Hopper (`FlashInfer fused_moe_90` 248 CUTLASS objects + `DeepGEMM` 4,800 kernels) takes ~15–20 min; production Spot images must pre-bake AOT kernels (`flashinfer-cubin`) and JIT caches.
- *(To fill in: final recommended `vllm serve` command, DP replica scaling + sticky/prefix-aware routing, Prometheus alerts on `num_preemptions_total` / `kv_cache_usage_perc` / `prefix_cache_hits_total`, and P/D disaggregation path.)*
-->