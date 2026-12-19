# exp3b_cold_mtp4

| Field | Value |
|---|---|
| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |
| **Log File** | `logs/exp3b_cold_mtp4.log` |
| **Server Flags** | `--tensor-parallel-size 2 --max-model-len 16384 --max-num-batched-tokens 16384 --speculative-config '{"method":"mtp","num_speculative_tokens":4}' --no-enable-prefix-caching` |
| **Source Dataset** | `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`) |
| **Benchmark File** | `data/openhands_cold_mix.jsonl` (50 Turn-1 short + 50 later-turn long, shuffled) |
| **Workload Type** | Single-turn cold mix (`--dataset-name custom`, `--custom-output-len 256`, `--request-rate inf`) |

| Concurrency (C) | Prompts | Avg In Tok | Avg Out Tok | Req/s | Out tok/s | Tot tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 4467 | 242 | 1.54 | 372.6 | 7236.4 | 123.3 | 159.6 | 167.8 | 2.08 | 7.69 | 0 |
| 8 | 100 | 4840 | 234 | 4.12 | 964.0 | 20913.7 | 172.0 | 548.6 | 754.1 | 7.05 | 113.50 | 0 |
| 16 | 100 | 4840 | 240 | 5.19 | 1245.1 | 26354.4 | 270.0 | 1111.3 | 1442.3 | 10.46 | 138.58 | 0 |
| 32 | 100 | 4840 | 240 | 6.17 | 1484.6 | 31369.7 | 432.5 | 2813.0 | 3164.8 | 17.86 | 215.21 | 0 |
| 64 | 100 | 4840 | 242 | 6.97 | 1683.3 | 35403.0 | 1485.8 | 5856.6 | 6202.0 | 25.58 | 337.74 | 0 |

## Remarks
- MTP (`k=2`, ~2.53 mean accepted tokens/step) cut `TPOT` by 17–44% across all Cs, since verifying 2 draft tokens on a sparse 256-expert MoE rides on idle H200 compute (~2 tokens/expert even at `C=64`).
- Because each request finished generating sooner, the server cleared more requests per second and lifted both output and total token throughput (`Out tok/s`, `Tot tok/s`), with the trade-off of burstier `ITL P95`.
- Pushing MTP from `k=2` to `k=4` further lowered `TPOT` and raised throughput across every concurrency (`2.1x` faster `C=1` TPOT, `+31%` `C=32` throughput vs. baseline).
- Marginal gains over `k=2` taper off at high concurrency (`+14%` at C=1 down to `+2.2%` at C=64) while `C=32` ITL P95 gets burstier (`215 ms`), indicating diminishing returns past `k=4`.

