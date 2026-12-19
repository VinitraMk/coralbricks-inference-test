# exp0_cold_baseline

| Field | Value |
|---|---|
| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |
| **Log File** | `logs/exp0_cold_baseline.log` |
| **Server Flags** | `--tensor-parallel-size 2 --max-model-len 16384 --no-enable-prefix-caching` |
| **Source Dataset** | `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`) |
| **Benchmark File** | `data/openhands_cold_mix.jsonl` (50 Turn-1 short + 50 later-turn long, shuffled) |
| **Workload Type** | Single-turn cold mix (`--dataset-name custom`, `--custom-output-len 256`, `--request-rate inf`) |

| Concurrency (C) | Prompts | Avg In Tok | Avg Out Tok | Req/s | Out tok/s | Tot tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 4467 | 237 | 0.86 | 203.6 | 4048.7 | 129.8 | 158.2 | 170.9 | 4.36 | 4.42 | 0 |
| 8 | 100 | 4840 | 236 | 2.97 | 701.0 | 15061.6 | 149.2 | 573.2 | 813.9 | 10.45 | 7.89 | 0 |
| 16 | 100 | 4840 | 243 | 3.77 | 914.3 | 19155.7 | 369.2 | 1187.8 | 1533.9 | 15.36 | 10.85 | 0 |
| 32 | 100 | 4840 | 240 | 4.73 | 1134.6 | 24039.3 | 445.9 | 2774.9 | 3306.0 | 25.33 | 120.82 | 0 |
| 64 | 100 | 4840 | 239 | 5.56 | 1325.9 | 28211.1 | 1481.7 | 6349.9 | 6527.0 | 36.58 | 177.18 | 0 |

## Remarks
- Single-request latency is fast, so the TTFT spikes at higher concurrency point to queueing and compute saturation.
- ITL P95 jumps ~11x from C=16 to C=32, pointing to prefill-decode contention where heavy incoming prefills stall active decoding requests.

## Next optimization plan
- Enable MoE expert parallelism (`--enable-expert-parallel`). Unclear how much it helps on 2 GPUs, but testing whether keeping whole experts per GPU improves over splitting MLPs + AllReduce.
- Tune `--max-num-batched-tokens` next to cut the prefill-decode contention at C=32–64.
