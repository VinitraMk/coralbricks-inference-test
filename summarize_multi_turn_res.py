"""Aggregate multi-turn APC OFF vs. APC ON results into logs/exp4_mtp4_apc_on.md."""
import json
import re
from pathlib import Path

LOG_FILE = Path("logs/exp4_mtp4_apc_on.log")
OUT_MD = LOG_FILE.with_suffix(".md")

# Pull final prefix cache hit rate from server log if available
hit_rate = "see log"
if LOG_FILE.exists():
    matches = re.findall(r"Prefix cache hit rate:\s*([0-9.]+%)", LOG_FILE.read_text(errors="ignore"))
    if matches:
        hit_rate = matches[-1]

# Construct the main table of results for C = 8, 16 and T = 1, 2, 3, 4
lines = [
    "# exp4_mtp4_apc_on — Multi-Turn Prefix Caching (APC OFF vs. APC ON)",
    "",
    "| Field | Value |",
    "|---|---|",
    "| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |",
    f"| **Log File** | `{LOG_FILE}` |",
    "| **Server Flags** | `-tp 2 --max-model-len 16384 --max-num-batched-tokens 16384 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":4}'` (`--no-enable-prefix-caching` vs. `--enable-prefix-caching`) |",
    "| **Source Dataset** | `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`) |",
    "| **Benchmark Files** | `data/multi_turn/mt_c{8,16}_t{1..4}.jsonl` (32 disjoint 4-turn conversations per C, `--custom-output-len 256`, `--disable-shuffle`) |",
    f"| **Final Prefix Cache Hit Rate (APC ON)** | `{hit_rate}` |",
    "",
    "| C | Turn | Avg In Tok | Out tok/s (OFF → ON) | TTFT P50 ms (OFF → ON) | TTFT P95 ms (OFF → ON) | TPOT P50 ms (OFF → ON) | ITL P95 ms (OFF → ON) |",
    "|---:|---:|---:|---|---|---|---|---|",
]

for C in [8, 16]:
    for T in [1, 2, 3, 4]:
        off = json.load(open(f"results/exp4_apc_off_c{C}_t{T}.json"))
        on = json.load(open(f"results/exp4_apc_on_c{C}_t{T}.json"))
        avg_in = int(off["total_input_tokens"] / max(off["completed"], 1))
        lines.append(
            f"| {C} | T{T} | {avg_in} | "
            f"{off['output_throughput']:.1f} → **{on['output_throughput']:.1f}** | "
            f"{off['p50_ttft_ms']:.1f} → **{on['p50_ttft_ms']:.1f}** | "
            f"{off['p95_ttft_ms']:.1f} → **{on['p95_ttft_ms']:.1f}** | "
            f"{off['p50_tpot_ms']:.2f} → **{on['p50_tpot_ms']:.2f}** | "
            f"{off['p95_itl_ms']:.2f} → **{on['p95_itl_ms']:.2f}** |"
        )

lines += ["", "## Remarks", "", "- ", ""]

OUT_MD.parent.mkdir(parents=True, exist_ok=True)
out = "\n".join(lines)
OUT_MD.write_text(out)
print(f"[saved] {OUT_MD}\n")
print(out)
