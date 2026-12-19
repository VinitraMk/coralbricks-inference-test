# exp3_cold_mtp2

| Field | Value |
|---|---|
| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |
| **Log File** | `logs/exp3_cold_mtp2.log` |
| **Server Flags** | `--tensor-parallel-size 2 --max-model-len 16384 --max-num-batched-tokens 16384 --speculative-config '{"method":"mtp","num_speculative_tokens":2}' --no-enable-prefix-caching` |
| **Source Dataset** | `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`) |
| **Benchmark File** | `data/openhands_cold_mix.jsonl` (50 Turn-1 short + 50 later-turn long, shuffled) |
| **Workload Type** | Single-turn cold mix (`--dataset-name custom`, `--custom-output-len 256`, `--request-rate inf`) |

| Concurrency (C) | Prompts | Avg In Tok | Avg Out Tok | Req/s | Out tok/s | Tot tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 4467 | 238 | 1.37 | 326.7 | 6450.5 | 131.6 | 155.2 | 168.9 | 2.44 | 6.52 | 0 |
| 8 | 100 | 4840 | 243 | 3.80 | 922.8 | 19297.9 | 165.0 | 449.6 | 765.3 | 7.71 | 115.04 | 0 |
| 16 | 100 | 4840 | 237 | 4.80 | 1136.4 | 24384.8 | 165.4 | 1110.7 | 1435.2 | 12.78 | 127.74 | 0 |
| 32 | 100 | 4840 | 242 | 5.93 | 1436.6 | 30154.6 | 471.0 | 2809.0 | 3151.7 | 18.73 | 184.61 | 0 |
| 64 | 100 | 4840 | 242 | 6.82 | 1646.6 | 34646.2 | 1471.8 | 5819.7 | 6142.4 | 26.84 | 333.11 | 0 |

## Remarks

- 
