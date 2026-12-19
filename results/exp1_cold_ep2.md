# exp1_cold_ep2

| Field | Value |
|---|---|
| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |
| **Log File** | `logs/exp1_cold_ep2.log` |
| **Server Flags** | `--tensor-parallel-size 2 --enable-expert-parallel --max-model-len 16384 --no-enable-prefix-caching` |
| **Source Dataset** | `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`) |
| **Benchmark File** | `data/openhands_cold_mix.jsonl` (50 Turn-1 short + 50 later-turn long, shuffled) |
| **Workload Type** | Single-turn cold mix (`--dataset-name custom`, `--custom-output-len 256`, `--request-rate inf`) |

| Concurrency (C) | Prompts | Avg In Tok | Avg Out Tok | Req/s | Out tok/s | Tot tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 4467 | 240 | 0.60 | 143.4 | 2816.3 | 115.2 | 177.4 | 190.9 | 6.45 | 6.56 | 0 |
| 8 | 100 | 4840 | 239 | 2.49 | 595.5 | 12652.8 | 162.8 | 502.8 | 863.0 | 12.41 | 9.73 | 0 |
| 16 | 100 | 4840 | 243 | 3.36 | 817.5 | 17078.7 | 455.4 | 1265.3 | 1641.5 | 17.20 | 12.46 | 0 |
| 32 | 100 | 4840 | 241 | 4.22 | 1014.3 | 21421.8 | 486.4 | 2986.8 | 3550.8 | 27.91 | 129.67 | 0 |
| 64 | 100 | 4840 | 239 | 5.05 | 1205.7 | 25624.8 | 1525.3 | 6788.3 | 6979.2 | 40.45 | 190.65 | 0 |

## Remarks

- This experiment essentially regressed over the baseline, throughput drop while expected I had thought perhaps latenc
will improve but it hasn't. All latency metrics getting worse.
