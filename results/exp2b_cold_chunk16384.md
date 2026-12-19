# exp2b_cold_chunk16384

| Field | Value |
|---|---|
| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |
| **Log File** | `logs/exp2b_cold_chunk16384.log` |
| **Server Flags** | `--tensor-parallel-size 2 --max-model-len 16384 --max-num-batched-tokens 16384 --no-enable-prefix-caching` |
| **Source Dataset** | `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`) |
| **Benchmark File** | `data/openhands_cold_mix.jsonl` (50 Turn-1 short + 50 later-turn long, shuffled) |
| **Workload Type** | Single-turn cold mix (`--dataset-name custom`, `--custom-output-len 256`, `--request-rate inf`) |

| Concurrency (C) | Prompts | Avg In Tok | Avg Out Tok | Req/s | Out tok/s | Tot tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 4467 | 237 | 0.86 | 204.0 | 4055.1 | 121.5 | 157.2 | 172.9 | 4.37 | 4.43 | 0 |
| 8 | 100 | 4840 | 241 | 2.95 | 711.6 | 15011.7 | 142.1 | 613.9 | 733.9 | 10.39 | 7.90 | 0 |
| 16 | 100 | 4840 | 242 | 3.89 | 940.6 | 19777.8 | 442.0 | 1214.1 | 1386.0 | 14.63 | 10.64 | 0 |
| 32 | 100 | 4840 | 243 | 4.95 | 1204.8 | 25158.8 | 902.2 | 2670.0 | 3003.0 | 21.99 | 14.85 | 0 |
| 64 | 100 | 4840 | 241 | 5.74 | 1384.1 | 29155.6 | 1425.2 | 5577.1 | 5872.3 | 36.08 | 139.27 | 0 |

## Remarks

- 
