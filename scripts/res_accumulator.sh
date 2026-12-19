python3 - << 'PYEOF'
import glob, json

files = sorted(glob.glob("results/exp0_baseline_single_c*.json"), key=lambda p: int(p.split("_c")[-1].split(".")[0]))
print("| Concurrency (C) | Req/s | Out tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|")
for f in files:
    d = json.load(open(f))
    c = d.get("max_concurrency")
    print(
        f"| {c} | {d['request_throughput']:.2f} | {d['output_throughput']:.1f} | "
        f"{d['p50_ttft_ms']:.1f} | {d['p95_ttft_ms']:.1f} | "
        f"{d['p50_tpot_ms']:.2f} | {d['p95_itl_ms']:.2f} | {d['failed']} |"
    )
PYEOF
