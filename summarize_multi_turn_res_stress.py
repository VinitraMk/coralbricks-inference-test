import json, re
from pathlib import Path

log_file = Path("logs/exp4b_mtp4_apc_stress.log")
hit_rate = "see log"
if log_file.exists():
    m = re.findall(r"Prefix cache hit rate:\s*([0-9.]+%)", log_file.read_text(errors="ignore"))
    if m:
        hit_rate = m[-1]

lines = [
    "# exp4b_mtp4_apc_stress — Multi-Turn Saturation (`C = 32, 64`, `MTP k=4 + APC ON`)",
    "",
    "| Field | Value |",
    "|---|---|",
    "| **Model** | `Qwen/Qwen3.5-122B-A10B-FP8` |",
    f"| **Log File** | `{log_file}` |",
    "| **Server Flags** | `-tp 2 --max-model-len 16384 --max-num-batched-tokens 16384 --speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":4}' --enable-prefix-caching` |",
    "| **Benchmark Files** | `data/multi_turn/mt_c32_t{1..4}.jsonl` (64 convs) & `mt_c64_t{1..4}.jsonl` (96 convs) |",
    f"| **Final Prefix Cache Hit Rate** | `{hit_rate}` |",
    "",
    "| C | Turn | Avg In Tok | Req/s | Out tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |",
    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]

for C in [32, 64]:
    for T in [1, 2, 3, 4]:
        d = json.load(open(f"results/exp4b_apc_on_c{C}_t{T}.json"))
        avg_in = int(d["total_input_tokens"] / max(d["completed"], 1))
        lines.append(
            f"| {C} | T{T} | {avg_in} | {d['request_throughput']:.2f} | {d['output_throughput']:.1f} | "
            f"{d['p50_ttft_ms']:.1f} | {d['p95_ttft_ms']:.1f} | {d['p50_tpot_ms']:.2f} | {d['p95_itl_ms']:.2f} | {d['failed']} |"
        )

lines += ["", "## Remarks", "", "- ", ""]
out = "\n".join(lines)
Path("logs/exp4b_mtp4_apc_stress.md").write_text(out)
print(out)