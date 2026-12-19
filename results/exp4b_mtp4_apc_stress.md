# exp4b_mtp4_apc_stress — Multi-Turn Saturation (`C = 32, 64`, `MTP k=4 + APC ON`)

| Field | Value |
|---|---|
| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |
| **Log File** | `logs/exp4b_mtp4_apc_stress.log` |
| **Server Flags** | `-tp 2 --max-model-len 16384 --max-num-batched-tokens 16384 --speculative-config '{"method":"mtp","num_speculative_tokens":4}' --enable-prefix-caching` |
| **Benchmark Files** | `data/multi_turn/mt_c32_t{1..4}.jsonl` (64 convs) & `mt_c64_t{1..4}.jsonl` (96 convs) |
| **Final Prefix Cache Hit Rate** | `see log` |

| C | Turn | Avg In Tok | Req/s | Out tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | T1 | 3812 | 6.64 | 1690.1 | 930.0 | 3296.0 | 13.53 | 185.28 | 0 |
| 32 | T2 | 4303 | 7.28 | 1139.5 | 490.4 | 2819.1 | 19.10 | 213.12 | 0 |
| 32 | T3 | 5123 | 6.21 | 1396.8 | 728.2 | 3159.2 | 15.99 | 259.56 | 0 |
| 32 | T4 | 6325 | 5.05 | 1056.4 | 663.6 | 3898.4 | 23.49 | 290.69 | 0 |
| 64 | T1 | 3715 | 8.43 | 2153.5 | 1509.8 | 4865.8 | 20.41 | 336.42 | 0 |
| 64 | T2 | 4210 | 8.13 | 1573.2 | 1517.8 | 5308.9 | 26.63 | 338.58 | 0 |
| 64 | T3 | 4928 | 6.90 | 1601.3 | 1855.8 | 6271.0 | 27.94 | 341.44 | 0 |
| 64 | T4 | 6011 | 5.80 | 1255.6 | 2235.7 | 7751.9 | 35.45 | 347.37 | 0 |

## Remarks

- 
