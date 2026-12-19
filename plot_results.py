"""Generate clean summary charts from results/*.json into plots/."""

import json
from pathlib import Path
import matplotlib.pyplot as plt

RESULTS = Path("results")
PLOTS = Path("plots")
PLOTS.mkdir(exist_ok=True)


def load_series(prefix: str, cs=(1, 8, 16, 32, 64)):
    xs, out_tps, tpots = [], [], []
    for c in cs:
        p = RESULTS / f"{prefix}_c{c}.json"
        if not p.exists():
            continue
        d = json.load(open(p))
        xs.append(c)
        out_tps.append(d["output_throughput"])
        tpots.append(d["p50_tpot_ms"])
    return xs, out_tps, tpots


# ---------- Plot 1: Single-Turn Progression ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

configs = [
    ("exp0_cold_single",     "Exp 0: Baseline (TP=2, 8192)", "#444444", "--", "o"),
    ("exp1_cold_ep2",        "Exp 1: EP=2 (dropped)",        "#d62728", ":",  "x"),
    ("exp2_cold_chunk2048",  "Exp 2: Chunk 2048 (dropped)",  "#ff7f0e", ":",  "v"),
    ("exp2b_cold_chunk16384","Exp 2b: Chunk 16384",          "#1f77b4", "-",  "s"),
    ("exp3_cold_mtp2",       "Exp 3a: 16384 + MTP k=2",      "#2ca02c", "-",  "^"),
    ("exp3b_cold_mtp4",      "Exp 3b: 16384 + MTP k=4",      "#0b6e4f", "-",  "D"),
]

for prefix, label, color, ls, marker in configs:
    xs, tps, tpots = load_series(prefix)
    if not xs:
        continue
    ax1.plot(xs, tps, label=label, color=color, linestyle=ls, marker=marker, linewidth=2)
    ax2.plot(xs, tpots, label=label, color=color, linestyle=ls, marker=marker, linewidth=2)

ax1.set_title("Single-Turn Cold Mix: Output Throughput")
ax1.set_xlabel("Concurrency (C)")
ax1.set_ylabel("Output Throughput (tok/s)")
ax1.set_xticks([1, 8, 16, 32, 64])
ax1.grid(True, alpha=0.3)

ax2.set_title("Single-Turn Cold Mix: Decode Latency (TPOT P50)")
ax2.set_xlabel("Concurrency (C)")
ax2.set_ylabel("TPOT P50 (ms/tok) — lower is better")
ax2.set_xticks([1, 8, 16, 32, 64])
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=8, loc="upper left")

fig.tight_layout()
fig.savefig(PLOTS / "single_turn_progression.png", bbox_inches="tight")
plt.close(fig)
print("[saved] plots/single_turn_progression.png")


# ---------- Plot 2-a: Multi-Turn APC & High-C Scaling ----------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=150)

turns = [1, 2, 3, 4]
off_ttft = [json.load(open(RESULTS / f"exp4_apc_off_c16_t{t}.json"))["p95_ttft_ms"] for t in turns]
on_ttft  = [json.load(open(RESULTS / f"exp4_apc_on_c16_t{t}.json"))["p95_ttft_ms"] for t in turns]

ax1.plot(turns, off_ttft, label="APC OFF (C=16)", color="#d62728", linestyle="--", marker="o", linewidth=2)
ax1.plot(turns, on_ttft,  label="APC ON (C=16, 60.8% hit)", color="#0b6e4f", linestyle="-", marker="s", linewidth=2.5)
ax1.set_title("Multi-Turn Prefix Caching (C = 16): TTFT P95")
ax1.set_xlabel("Conversation Turn")
ax1.set_ylabel("TTFT P95 (ms) — lower is better")
ax1.set_xticks(turns)
ax1.set_xticklabels(["T1", "T2", "T3", "T4"])
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=9)

# Plot 2-b: Turn-4 TTFT P95 scaling across C = 8, 16, 32, 64 (APC ON)
labels, t4_ttfts, t4_tps = [], [], []
for c, prefix in [(8, "exp4_apc_on"), (16, "exp4_apc_on"), (32, "exp4b_apc_on"), (64, "exp4b_apc_on")]:
    p = RESULTS / f"{prefix}_c{c}_t4.json"
    if p.exists():
        d = json.load(open(p))
        labels.append(f"C={c}")
        t4_ttfts.append(d["p95_ttft_ms"])
        t4_tps.append(d["output_throughput"])

x = range(len(labels))
colors = ["#2ca02c" if v < 1000 else "#d62728" for v in t4_ttfts]
bars = ax2.bar(x, t4_ttfts, color=colors, alpha=0.75, width=0.5, label="Turn-4 TTFT P95 (ms)")
ax2.axhline(1000, color="#555555", linestyle="--", linewidth=1, label="1s latency target")
for b, v in zip(bars, t4_ttfts):
    ax2.text(b.get_x() + b.get_width() / 2, v + 140, f"{v/1000:.2f}s" if v >= 1000 else f"{v:.0f}ms",
             ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax2.set_title("Multi-Turn Turn 4 (APC ON): TTFT P95 vs. Throughput")
ax2.set_xticks(list(x))
ax2.set_xticklabels(labels)
ax2.set_ylabel("Turn-4 TTFT P95 (ms) — lower is better")
ax2.set_ylim(0, max(t4_ttfts) * 1.18)
ax2.grid(True, axis="y", alpha=0.3)

# Secondary y-axis: Output Throughput (Out tok/s) line
ax2_tp = ax2.twinx()
ax2_tp.plot(list(x), t4_tps, color="#1f77b4", marker="D", linewidth=2.5, markersize=6, label="Turn-4 Out tok/s")
for xi, tp in zip(x, t4_tps):
    ax2_tp.annotate(f"{tp:.0f}", (xi, tp), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, color="#1f77b4", fontweight="bold")
ax2_tp.set_ylabel("Output Throughput (out tok/s) — higher is better", color="#1f77b4")
ax2_tp.tick_params(axis="y", labelcolor="#1f77b4")
ax2_tp.set_ylim(0, max(t4_tps) * 1.35)

# Combined legend
h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_tp.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")

fig.tight_layout()
fig.savefig(PLOTS / "multiturn_apc.png", bbox_inches="tight")
plt.close(fig)
print("[saved] plots/multiturn_apc.png")
