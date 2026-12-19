# CoralBricks Inference Benchmark — Qwen3.5-122B-A10B-FP8 on vLLM

Latency and throughput benchmarking and optimization of a 50B+ MoE model on agentic coding scenarios using vLLM.

## Setup
- **Model:** `Qwen/Qwen3.5-122B-A10B-FP8` (122B total / 10B active MoE, FP8)
- **Hardware:** `2x NVIDIA H200 SXM` (RunPod)
- **Engine:** `vLLM`
- **Dataset:** `nebius/SWE-rebench-openhands-trajectories`
  - **Single-turn cold mix (`data/openhands_cold_mix.jsonl`):** A mix of short early-turn and long later-turn coding prompts used to establish a cold baseline and evaluate engine, batching, etc.
  - **Multi-turn (`data/multi_turn/`):** Sequential 4-turn coding conversations replayed turn by turn to evaluate Prefix Caching as context grows.

See [`docs/setup_guide.md`](docs/setup_guide.md) and [`setup/`](setup/) for environment setup and reproduction steps.

## Dataset & Workload Structure

Source: **`nebius/SWE-rebench-openhands-trajectories`** — recorded multi-turn OpenHands agent sessions solving real GitHub issues (`system` → `user` → `assistant` + `tool_calls` → `tool` output → ...).

Trajectories are extracted into JSONL format (`{"prompt": "..."}`) for `vllm bench serve` across two workloads:

```text
          nebius/SWE-rebench-openhands-trajectories (trajectories.parquet)
          1 row = 1 full coding conversation: [sys, u1, a1, tool1, a2, tool2, ...]
                                        |
                   +--------------------+--------------------+
                   |                                         |
                   v                                         v
     SINGLE-TURN COLD MIX                      MULTI-TURN REPLAY (disjoint sets per C)
     `data/openhands_cold_mix.jsonl`           `data/multi_turn/mt_c{8,16,32,64}_t{1..4}.jsonl`
     +-----------------------------------+     +-------------------------------------------+
     | 1 item = 1 independent snapshot   |     | Same conversations split across 4 files:  |
     | from a distinct conversation:     |     |                                           |
     |                                   |     |  t1.jsonl: [sys, u1]              (cold)  |
     |  • 50 Short: Turn 1               |     |     |                                     |
     |      [sys, u1]                    |     |     v  (caches T1 KV blocks)              |
     |  • 50 Long:  Later turn           |     |  t2.jsonl: [sys, u1, a1, u2]      (warm)  |
     |      [sys, u1, ..., tool_k]       |     |     |                                     |
     |                                   |     |     v  (caches T1-T2 KV blocks)           |
     | Shuffled & fired independently    |     |  t3.jsonl: [sys, ..., u3]         (warm)  |
     | -> isolates cold prefill          |     |     |                                     |
     |                                   |     |     v  (caches T1-T3 KV blocks)           |
     +-----------------------------------+     |  t4.jsonl: [sys, ..., u4]         (warm)  |
                                               |                                           |
                                               | Replayed T1 -> T2 -> T3 -> T4 in order    |
                                               | -> isolates Prefix Caching on growing     |
                                               |    agentic context.                       |
                                               +-------------------------------------------+
```
---

## Experiment Progression (Single-Turn Cold Mix)

### Single-Turn Cold Mix — Interactive Regime (`C = 1, 16, 32`)

```text
+-------------------------------------------------------------------+
| Exp 0 — Baseline                                                  |
| What:    Pure TP=2, default chunking (8192), APC off              |
| Verdict: Clean to C=16; C=32 ITL_P95 spikes 11x (10.9 -> 121 ms)  |
+-------------------------------------------------------------------+
                 |                                 |
                 v                                 v
+----------------------------------+  +----------------------------------+
| Exp 1 — EP=2          [DROPPED]  |  | Exp 2 — Chunk 2048    [DROPPED]  |
| What:    Expert Parallelism      |  | What:    Smaller prefill chunks  |
| Verdict: Regressed (-11% to -30% |  | Verdict: Regressed (-42% tok/s,  |
|          tok/s, worse latency)   |  |          10x worse C=8/16 ITL)   |
+----------------------------------+  +----------------------------------+
                 |
                 v  (Increased chunk budget -> kept TP=2)
+-------------------------------------------------------------------+
| Exp 2b — Chunk 16384                      [BEST SMOOTH STREAMING] |
| What:    Larger prefill chunk budget (16384)                      |
| Verdict: C=32 ITL_P95 cut 8.1x (121 -> 14.9 ms), +6% Out tok/s    |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Exp 3a / 3b — MTP Speculative Decoding (k=2 -> k=4) [BEST SPEED]  |
| What:    Native MTP drafting on top of Chunk 16384                |
| Verdict: TPOT -30% (C=32) to -52% (C=1),                          |
| C=32 Out tok/s +31%; burstier ITL_P95                             |
+-------------------------------------------------------------------+

```

### Saturation Regime (`C = 64`)

```text
+-------------------------------------------------------------------+
| Exp 0 — Baseline                                                  |
| What:    Pure TP=2, default chunking (8192)                       |
| Verdict: Compute-bound (~28k tot tok/s): 1326 Out tok/s,          |
|                        TTFT 6.35s                                 |
+-------------------------------------------------------------------+
                 |                                 |
                 v                                 v
+----------------------------------+  +----------------------------------+
| Exp 1 — EP=2          [DROPPED]  |  | Exp 2 — Chunk 2048    [DROPPED]  |
| What:    Expert Parallelism      |  | What:    Smaller prefill chunks  |
| Verdict: -9% tok/s, worse TTFT   |  | Verdict: ITL -34%, -47% Out tok/s|
|          and ITL across board    |  |                 & 2.5x TTFT      |
+----------------------------------+  +----------------------------------+
                 |
                 v
+-------------------------------------------------------------------+
| Exp 2b — Chunk 16384                                              |
| What:    Larger prefill chunk budget (16384)                      |
| Verdict: +4% Out tok/s, -12% TTFT_P95,                            |
|           -21% ITL_P95 (still saturated)                          |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Exp 3a / 3b — MTP Speculative Decoding (k=2 -> k=4)               |
| What:    Native MTP drafting on top of Chunk 16384                |
| Verdict: +27% tok/s (1683), -30% TPOT                             |
+-------------------------------------------------------------------+
```

![Single-Turn Progression](plots/single_turn_progression.png)

### 3. Multi-Turn Conversations — Prefix Caching (`T1 → T4`, starting on `Exp 3b` config)

```text
+-------------------------------------------------------------------+
| Exp 6 (Base) — APC OFF (Full Scale `C = 8..128`, T1 -> T4)        |
| What:    TP=2 + Chunk 16384 + MTP k=4, Prefix Caching OFF         |
| Verdict: TTFT_P95 climbs T1->T4 across all Cs                     |
+-------------------------------------------------------------------+
                                  |
                                  v  (Enable `--enable-prefix-caching`)
+-------------------------------------------------------------------+
| Exp 4a — APC ON (`C = 8, 16`, T1 -> T4)       [60.8% CACHE HIT]   |
| What:    Automatic Prefix Caching ON (BF16 KV, mode:0)            |
| Verdict: C=16 T4 TTFT_P95 -3.0x, out tok/s +33%,                  |
|          TPOT -30%, ITL -21% (TTFT stays flat across T1 -> T4)    |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Exp 4b — High-Concurrency Stress (`C = 32, 64`)                   |
| What:    APC ON + MTP k=4 (BF16 KV)                               |
| Verdict: Up to 2154 out tok/s (C=64 @ T1), but C=32/64 T4         |
|          TTFT_P95 hits 3.9s / 7.8s -> clean cap at C=16/node      |
+-------------------------------------------------------------------+
                                  |
                                  v  (+ `--kv-cache-dtype fp8` & `mode:3`)
+-------------------------------------------------------------------+
| Exp 5 — Full Scale (`C = 8..128`, T1 -> T4)   [BEST MULTI-TURN]   |
| What:    Add FP8 KV cache + torch.compile Inductor (`mode: 3`)    |
| Verdict: True peak at C=96 (2429 out tok/s); collapses at C=128   |
|          ideal cap to C=32/node                                   |
+-------------------------------------------------------------------+
```

![Multi-Turn Prefix Caching](plots/multiturn_apc_off_vs_on.png)
---
![Multi-Turn Scaling](plots/exp5_t4_scaling.png)

## Ship Readiness

### Recommended Serving Configuration with `2x H200 SXM`
Across all single-turn and multi-turn runs, the strongest shippable configuration for agentic coding combines **pure `TP=2`**, a **larger prefill chunk budget (`16384`)**, **built-in MTP speculative decoding**, and **Automatic Prefix Caching**:

```bash
vllm serve Qwen/Qwen3.5-122B-A10B-FP8 \
  --tensor-parallel-size 2 \
  --max-model-len 16384 \
  --max-num-batched-tokens 16384 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 4}' \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --compilation-config '{"mode": 3}' \
  --load-format fastsafetensors
```

### Latency, Throughput & Scaling Takeaways
- **Interactive operating point (`C = 16–32` per `2x H200` node):**
  - **`C = 16`** stays under 1s tail TTFT.
  - Adding `FP8 KV` + Inductor `mode: 3` raises the practical agentic cap to **`C = 32`** —cutting Turn-4 `TTFT_P95` by `39%` and lifting `out tok/s` `+59%`.
- **True throughput peak at `C = 96` & collapse at `C = 128`:**
  - Turn-4 output throughput peaks at **`2,429 out tok/s` (`10.71 req/s`) at `C = 96`** (`TTFT_P95 4.68s`, `TPOT 26.1 ms`); This is best suited for async/batch agent runs where throughput matters more than interactive TTFT.
  - Pushing to **`C = 128` causes a sharp collapse**, establishing a hard upper concurrency boundary to guard against in production.
- **SLA switches:**
  - Use `MTP k=2` for slightly less bursty `ITL` with minimal throughput loss.
  - **drop `--speculative-config`** entirely for human-facing streaming where smooth token-by-token `ITL` matters most than E2E turn completion speed.

### Key Production Lookouts
- **Spot cold-start overhead:** First-boot JIT compilation (`DeepGEMM`) and loading weights over network storage slow down Spot recovery; pre-bake AOT/JIT caches into the deployment image and stream weights from local NVMe (`fastsafetensors` for ex).
- **Scaling & routing:** Scaling past `C = 32` across multiple `2x H200` replicas requires prefix-aware routing to keep caches warm (with Prefill-Decode disaggregation as a longer-term step for heavy concurrency bursts).
- **Guardrails & monitoring:** Keep `--max-model-len` bounded so runaway agent loops don't starve KV cache, and alerts should be placed on vLLM KV usage, preemption, and cache-hit metrics.