# exp2_cold_chunk2048

| Field | Value |
|---|---|
| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |
| **Log File** | `logs/exp2_cold_chunk2048.log` |
| **Server Flags** | `--tensor-parallel-size 2 --max-model-len 16384 --max-num-batched-tokens 2048 --no-enable-prefix-caching` |
| **Source Dataset** | `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`) |
| **Benchmark File** | `data/openhands_cold_mix.jsonl` (50 Turn-1 short + 50 later-turn long, shuffled) |
| **Workload Type** | Single-turn cold mix (`--dataset-name custom`, `--custom-output-len 256`, `--request-rate inf`) |

| Concurrency (C) | Prompts | Avg In Tok | Avg Out Tok | Req/s | Out tok/s | Tot tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 4467 | 236 | 0.73 | 172.6 | 3443.6 | 225.3 | 366.8 | 419.4 | 4.65 | 4.72 | 0 |
| 8 | 100 | 4840 | 241 | 1.94 | 467.6 | 9871.4 | 364.0 | 958.4 | 1725.2 | 15.08 | 113.66 | 0 |
| 16 | 100 | 4840 | 243 | 2.32 | 565.5 | 11812.4 | 523.6 | 2767.9 | 3681.0 | 25.67 | 115.28 | 0 |
| 32 | 100 | 4840 | 246 | 2.66 | 654.3 | 13509.5 | 607.8 | 7247.6 | 8333.5 | 44.40 | 117.41 | 0 |
| 64 | 100 | 4840 | 231 | 3.03 | 699.7 | 15350.6 | 3562.3 | 16100.5 | 17022.9 | 68.42 | 116.99 | 0 |

## Remarks

- 
