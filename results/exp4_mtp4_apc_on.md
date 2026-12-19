# exp4_mtp4_apc_on — Multi-Turn Prefix Caching (APC OFF vs. APC ON)

| Field | Value |
|---|---|
| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |
| **Log File** | `logs/exp4_mtp4_apc_on.log` |
| **Server Flags** | `-tp 2 --max-model-len 16384 --max-num-batched-tokens 16384 --speculative-config '{"method":"mtp","num_speculative_tokens":4}'` (`--no-enable-prefix-caching` vs. `--enable-prefix-caching`) |
| **Source Dataset** | `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`) |
| **Benchmark Files** | `data/multi_turn/mt_c{8,16}_t{1..4}.jsonl` (32 disjoint 4-turn conversations per C, `--custom-output-len 256`, `--disable-shuffle`) |
| **Final Prefix Cache Hit Rate (APC ON)** | `60.8%` |

| C | Turn | Avg In Tok | Out tok/s (OFF → ON) | TTFT P50 ms (OFF → ON) | TTFT P95 ms (OFF → ON) | TPOT P50 ms (OFF → ON) | ITL P95 ms (OFF → ON) |
|---:|---:|---:|---|---|---|---|---|
| 8 | T1 | 3696 | 1146.1 → **1151.8** | 249.5 → **202.4** | 680.2 → **406.5** | 5.61 → **6.28** | 110.81 → **111.49** |
| 8 | T2 | 4209 | 958.1 → **957.8** | 152.0 → **160.0** | 737.3 → **479.2** | 6.87 → **6.41** | 111.18 → **112.64** |
| 8 | T3 | 5156 | 960.7 → **1044.5** | 154.1 → **146.3** | 785.0 → **461.9** | 6.51 → **5.81** | 113.21 → **112.35** |
| 8 | T4 | 6384 | 773.1 → **934.1** | 194.7 → **143.0** | 935.7 → **477.1** | 8.51 → **7.10** | 119.59 → **107.90** |
| 16 | T1 | 3811 | 1513.0 → **1814.6** | 410.4 → **381.0** | 1207.5 → **671.6** | 8.27 → **7.14** | 109.43 → **122.92** |
| 16 | T2 | 4357 | 1291.9 → **1551.8** | 409.7 → **237.4** | 1443.9 → **690.9** | 8.66 → **7.62** | 108.35 → **106.66** |
| 16 | T3 | 5146 | 1225.7 → **1440.0** | 383.5 → **399.7** | 1568.8 → **814.8** | 9.16 → **8.42** | 125.31 → **112.51** |
| 16 | T4 | 6156 | 966.2 → **1289.3** | 414.5 → **355.6** | 1850.4 → **622.4** | 12.85 → **8.97** | 152.67 → **121.02** |

## Remarks
- Enabling APC achieved a `60.8%` prefix cache hit rate and delivered major gains on growing turns: at `C=16` Turn 4, `TTFT P95` dropped 3.0x (`1850 → 622 ms`), throughput rose `+33%` (`966 → 1289 tok/s`), `TPOT` dropped `-30%`, and `ITL P95` dropped `-21%`.
- With APC OFF, `TTFT P95` climbed steadily from Turn 1 to Turn 4 (`1208 → 1850 ms`); with APC ON, it stayed flat (`~620–815 ms`) across turns.
- Even Turn 1 saw cross-conversation hits because the shared OpenHands system prefix exceeded Qwen3.5's `2,112`-token block alignment.

