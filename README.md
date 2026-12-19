# CoralBricks Inference Benchmark — Qwen3.5-122B-A10B-FP8 on vLLM

Latency and throughput benchmarking and optimization of a 50B+ MoE model on agentic coding scenarios using vLLM.

## Setup
- **Model:** `Qwen/Qwen3.5-122B-A10B-FP8` (122B total / 10B active MoE, FP8)
- **Hardware:** `2x NVIDIA H200 SXM` (RunPod)
- **Engine:** `vLLM`
- **Dataset:** `nebius/SWE-rebench-openhands-trajectories`
  - **Single-turn cold mix (`data/openhands_cold_mix.jsonl`):** A mix of short early-turn and long later-turn coding prompts used to establish a cold baseline and evaluate engine, batching, and decoding optimizations.
  - **Multi-turn (`data/multi_turn/`):** Sequential 4-turn coding conversations replayed turn by turn to evaluate Prefix Caching as context grows.

See [`docs/setup_guide.md`](docs/setup_guide.md) and [`setup/`](setup/) for environment setup and reproduction steps.

---

## Experiment Progression (Single-Turn Cold Mix)

### Single-Turn Cold Mix — Interactive Regime (`C = 1, 16, 32`)

```text
+-------------------------------------------------------------------+
| Exp 0 — Baseline                                                  |
| What:    Pure TP=2, default chunking (8192), APC off              |
| Verdict: Clean to C=16; C=32 ITL P95 spikes 11x (10.9 -> 121 ms)  |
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
| Verdict: C=32 ITL P95 cut 8.1x (121 -> 14.9 ms), +6% tok/s        |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Exp 3a / 3b — MTP Speculative Decoding (k=2 -> k=4) [BEST SPEED]  |
| What:    Native MTP drafting on top of Chunk 16384                |
| Verdict: TPOT -30% (C=32) to -52% (C=1),                          |
| C=32 tok/s +31%; burstier ITL P95                                 |
+-------------------------------------------------------------------+

```

### Saturation Regime (`C = 64`)

```text
+-------------------------------------------------------------------+
| Exp 0 — Baseline                                                  |
| What:    Pure TP=2, default chunking (8192)                       |
| Verdict: Compute-bound (~28k tot tok/s): 1326 tok/s, TTFT 6.35s   |
+-------------------------------------------------------------------+
                 |                                 |
                 v                                 v
+----------------------------------+  +----------------------------------+
| Exp 1 — EP=2          [DROPPED]  |  | Exp 2 — Chunk 2048    [DROPPED]  |
| What:    Expert Parallelism      |  | What:    Smaller prefill chunks  |
| Verdict: -9% tok/s, worse TTFT   |  | Verdict: ITL -34%, but -47%      |
|          and ITL across board    |  |          tok/s & 2.5x TTFT       |
+----------------------------------+  +----------------------------------+
                 |
                 v
+-------------------------------------------------------------------+
| Exp 2b — Chunk 16384                                              |
| What:    Larger prefill chunk budget (16384)                      |
| Verdict: +4% tok/s, -12% TTFT P95, -21% ITL P95 (still saturated) |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Exp 3a / 3b — MTP Speculative Decoding (k=2 -> k=4)               |
| What:    Native MTP drafting on top of Chunk 16384                |
| Verdict: +27% tok/s (1683), -30% TPOT; plateau past k=4 (+2.2%)   |
+-------------------------------------------------------------------+
```

### 3. Multi-Turn Conversations — Prefix Caching (`T1 → T4`, stacked on `Exp 3b`)

```text
+-------------------------------------------------------------------+
| Exp 4a Base — APC OFF (`C = 8, 16`, T1 -> T4)                     |
| What:    TP=2 + Chunk 16384 + MTP k=4, Prefix Caching OFF         |
| Verdict: C=16 TTFT P95 climbs T1->T4 (1208 -> 1850 ms); 966 tok/s |
+-------------------------------------------------------------------+
                                  |
                                  v  (Enable `--enable-prefix-caching`)
+-------------------------------------------------------------------+
| Exp 4a — APC ON (`C = 8, 16`, T1 -> T4)       [60.8% CACHE HIT]   |
| What:    Automatic Prefix Caching ON                              |
| Verdict: C=16 T4 TTFT P95 -3.0x (1850 -> 622 ms), Out tok/s +33%, |
|          TPOT -30%, ITL -21% (TTFT stays flat across T1 -> T4)    |
+-------------------------------------------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
| Exp 4b — High-Concurrency Stress (`C = 32, 64`)   [SATURATION]    |
| What:    Push APC ON + MTP k=4 to C=32 and C=64                   |
| Verdict: Peak 2154 out tok/s (C=64 T1), but C=32/64 T4 TTFT P95   |
|          hits 3.9s / 7.8s -> clean interactive cap is C=16/node   |
+-------------------------------------------------------------------+