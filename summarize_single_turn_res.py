"""Summarize single-turn `vllm bench serve` JSONs into logs/<log_stem>.md."""
import argparse
import glob
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log_file", help="Path to log file, e.g. logs/exp0_cold_baseline.log")
    p.add_argument("--flags", default="", help="Optional vllm serve flags summary")
    p.add_argument("--json-prefix", default="", help="Optional JSON prefix if different from log name")
    args = p.parse_args()

    log_path = Path(args.log_file)
    stem = log_path.stem
    prefix = args.json_prefix or stem

    # Look for *.json in logs/ first, then results/
    files = glob.glob(str(log_path.parent / f"{prefix}_c*.json"))
    if not files:
        files = glob.glob(str(Path("results") / f"{prefix}_c*.json"))
    files = sorted(files, key=lambda f: int(f.split("_c")[-1].split(".")[0]))
    if not files:
        raise SystemExit(f"No JSON files found matching {prefix}_c*.json in {log_path.parent}/ or results/")

    first = json.load(open(files[0]))
    model = first.get("model_id", "Qwen/Qwen3.5-122B-A10B-FP8")

    # Construct the main table of results for all C
    lines = [
        f"# {stem}",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| **Model** | `{model}` |",
        f"| **Log File** | `{log_path}` |",
        f"| **Server Flags** | `{args.flags or 'see log file'}` |",
        "| **Source Dataset** | `nebius/SWE-rebench-openhands-trajectories` (`resolved == 1`) |",
        "| **Benchmark File** | `data/openhands_cold_mix.jsonl` (50 Turn-1 short + 50 later-turn long, shuffled) |",
        "| **Workload Type** | Single-turn cold mix (`--dataset-name custom`, `--custom-output-len 256`, `--request-rate inf`) |",
        "",
        "| Concurrency (C) | Prompts | Avg In Tok | Avg Out Tok | Req/s | Out tok/s | Tot tok/s | TTFT P50 (ms) | TTFT P95 (ms) | TTFT P99 (ms) | TPOT P50 (ms) | ITL P95 (ms) | Failed |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for f in files:
        d = json.load(open(f))
        comp = max(d.get("completed", d.get("num_prompts", 1)), 1)
        avg_in = d.get("total_input_tokens", 0) / comp
        avg_out = d.get("total_output_tokens", 0) / comp
        lines.append(
            f"| {d['max_concurrency']} | {comp} | {avg_in:.0f} | {avg_out:.0f} | "
            f"{d['request_throughput']:.2f} | {d['output_throughput']:.1f} | {d.get('total_token_throughput', 0):.1f} | "
            f"{d['p50_ttft_ms']:.1f} | {d['p95_ttft_ms']:.1f} | {d.get('p99_ttft_ms', 0):.1f} | "
            f"{d['p50_tpot_ms']:.2f} | {d['p95_itl_ms']:.2f} | {d['failed']} |"
        )

    lines += ["", "## Remarks", "", "- ", ""]

    out_md = log_path.with_suffix(".md")
    out_md.write_text("\n".join(lines))
    print(f"[saved] {out_md}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()