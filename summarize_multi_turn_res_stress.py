import json, re
from pathlib import Path

log_file = Path("logs/exp5_fp8kv_aot_apc_on.log")
hit_rate = "see log"
if log_file.exists():
    m = re.findall(r"Prefix cache hit rate:\s*([0-9.]+%)", log_file.read_text(errors="ignore"))
    if m:
        hit_rate = m[-1]

lines = [
    "# exp5_fp8kv_aot_apc_on — Multi-Turn (`FP8 KV + Inductor mode:3 + MTP k=4 + APC ON`)",
    "",
    f"- **Final Prefix Cache Hit Rate:** `{hit_rate}`",
    "",
    "| C | Turn | Avg In Tok | Req/s | Out tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |",
    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for C in [8, 16, 32, 64]:
    for T in [1, 2, 3, 4]:
        d = json.load(open(f"results/exp5_fp8kv_aot_c{C}_t{T}.json"))
        avg_in = int(d["total_input_tokens"] / max(d["completed"], 1))
        lines.append(
            f"| {C} | T{T} | {avg_in} | {d['request_throughput']:.2f} | {d['output_throughput']:.1f} | "
            f"{d['p50_ttft_ms']:.1f} | {d['p95_ttft_ms']:.1f} | {d['p50_tpot_ms']:.2f} | {d['p95_itl_ms']:.2f} | {d['failed']} |"
        )
out = "\n".join(lines)
Path("logs/exp5_fp8kv_aot_apc_on.md").write_text(out)
print(out)