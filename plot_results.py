"""Generate clean summary charts from results/*.json into plots/."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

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


def load_turns(prefix: str, c: int, field: str = "p95_ttft_ms"):
    ts, vals = [], []
    for t in [1, 2, 3, 4]:
        p = RESULTS / f"{prefix}_c{c}_t{t}.json"
        if p.exists():
            ts.append(t)
            vals.append(json.load(open(p))[field])
    return ts, vals


# ============================================================
# Plot 2: Clean 5-Panel Grid (C = 16, 32, 64, 96, 128) — APC OFF vs. ON
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 7.8), dpi=150)
axes_flat = axes.flatten()
cs_grid = [16, 32, 64, 96, 128]

for ax, c in zip(axes_flat, cs_grid):
    ts_off, v_off = load_turns("exp6_fp8kv_aot_apc_off", c, "p95_ttft_ms")
    ts_on,  v_on  = load_turns("exp5_fp8kv_aot",         c, "p95_ttft_ms")

    if ts_off:
        ax.plot(ts_off, v_off, label="Exp 6: APC OFF", color="#e67e22", linestyle="--", marker="o", linewidth=2.2, markersize=6)
    if ts_on:
        ax.plot(ts_on,  v_on,  label="Exp 5: APC ON",  color="#0b6e4f", linestyle="-",  marker="D", linewidth=2.4, markersize=6)

    ax.axhline(1000, color="#ff0033", linestyle="-.", linewidth=2.0, label="1s target", zorder=4)
    ax.set_title(f"C = {c}", fontweight="bold")
    ax.set_xlabel("Turn")
    ax.set_ylabel("TTFT P95 (ms)")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["T1", "T2", "T3", "T4"])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="best")

axes_flat[5].axis("off")
fig.suptitle("Multi-Turn Prefix Caching (FP8 KV + mode:3 + MTP k=4): TTFT P95 (C = 16–128)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(PLOTS / "multiturn_apc_off_vs_on.png", bbox_inches="tight")
plt.close(fig)
print("[saved] plots/multiturn_apc_off_vs_on.png")


# ============================================================
# Plot 3: Exp 5 (APC ON) Turn-4 Scaling Across ALL C = 8..128
# ============================================================
cs_all = [8, 16, 32, 64, 96, 128]
t4_ttfts, t4_tps, valid_cs = [], [], []
for c in cs_all:
    p = RESULTS / f"exp5_fp8kv_aot_c{c}_t4.json"
    if p.exists():
        d = json.load(open(p))
        valid_cs.append(c)
        t4_ttfts.append(d["p95_ttft_ms"])
        t4_tps.append(d["output_throughput"])

fig, ax1 = plt.subplots(figsize=(11, 5.0), dpi=150)
x = np.arange(len(valid_cs))
bar_colors = ["#2a9d8f" if v < 1500 else ("#e9c46a" if v < 5000 else "#8d99ae") for v in t4_ttfts]
bars = ax1.bar(x, t4_ttfts, width=0.52, color=bar_colors, alpha=0.85, label="Turn-4 TTFT P95 (ms)")
ax1.axhline(1000, color="#ff0033", linestyle="-.", linewidth=2.2, label="1s target", zorder=5)

for b, v in zip(bars, t4_ttfts):
    lbl = f"{v/1000:.2f}s" if v >= 1000 else f"{v:.0f}ms"
    ax1.text(b.get_x() + b.get_width()/2, v + 220, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax1.set_title("Exp 5 (FP8 KV + mode:3 + MTP k=4 + APC ON): Turn-4 Concurrency vs. TTFT P95 & Throughput", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels([f"C = {c}" for c in valid_cs])
ax1.set_ylabel("Turn-4 TTFT P95 (ms) — lower is better")
ax1.set_ylim(0, max(t4_ttfts) * 1.18)
ax1.grid(True, axis="y", alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(x, t4_tps, color="#08519c", linestyle="-", marker="D", linewidth=2.6, markersize=7, label="Turn-4 Out tok/s")
for xi, tp in zip(x, t4_tps):
    ax2.annotate(f"{tp:.0f}", (xi, tp), textcoords="offset points", xytext=(0, 9),
                 ha="center", fontsize=8.5, color="#08519c", fontweight="bold")

ax2.set_ylabel("Turn-4 Output Throughput (out tok/s) — higher is better", color="#08519c")
ax2.tick_params(axis="y", labelcolor="#08519c")
ax2.set_ylim(0, max(t4_tps) * 1.38)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper left")

fig.tight_layout()
fig.savefig(PLOTS / "exp5_t4_scaling.png", bbox_inches="tight")
plt.close(fig)
print("[saved] plots/exp5_t4_scaling.png")
