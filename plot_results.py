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
# Plot 2: Full-width Multi-Turn TTFT P95 (C = 16 | 32 | 64)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=150)

panels = [
    (16, "C = 16 (Interactive)", [
        ("exp4_apc_off",   "Exp 4a: APC OFF",            "#d62728", "--", "o"),
        ("exp4_apc_on",    "Exp 4a: APC ON (BF16 KV)",   "#ff7f0e", "-",  "s"),
        ("exp5_fp8kv_aot", "Exp 5: APC ON + FP8 KV + O3","#0b6e4f", "-",  "D"),
    ]),
    (32, "C = 32 (Mid-High Load)", [
        ("exp4b_apc_on",   "Exp 4b: APC ON (BF16 KV)",   "#ff7f0e", "--", "s"),
        ("exp5_fp8kv_aot", "Exp 5: APC ON + FP8 KV + O3","#0b6e4f", "-",  "D"),
    ]),
    (64, "C = 64 (High Load)", [
        ("exp4b_apc_on",   "Exp 4b: APC ON (BF16 KV)",   "#ff7f0e", "--", "s"),
        ("exp5_fp8kv_aot", "Exp 5: APC ON + FP8 KV + O3","#0b6e4f", "-",  "D"),
    ]),
]

for ax, (c, title, series) in zip(axes, panels):
    for prefix, label, color, ls, marker in series:
        ts, vals = load_turns(prefix, c, "p95_ttft_ms")
        if ts:
            ax.plot(ts, vals, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.2, markersize=6)
    ax.axhline(1000, color="#666666", linestyle=":", linewidth=1, label="1s reference")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Conversation Turn")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xticklabels(["T1", "T2", "T3", "T4"])
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")

axes[0].set_ylabel("TTFT P95 (ms) — lower is better")
fig.suptitle("Multi-Turn Prefix Caching: TTFT P95 Across Turns (C = 16, 32, 64)", fontsize=12, fontweight="bold", y=1.02)
fig.tight_layout()
fig.savefig(PLOTS / "multiturn_ttft_by_turn.png", bbox_inches="tight")
plt.close(fig)
print("[saved] plots/multiturn_ttft_by_turn.png")


# ============================================================
# Plot 3: Dedicated Full-Width Turn-4 TTFT P95 vs. Out tok/s
# ============================================================
cs = [8, 16, 32, 64]
exp4_ttfts, exp4_tps = [], []
exp5_ttfts, exp5_tps = [], []

for c in cs:
    p4 = RESULTS / f"{'exp4_apc_on' if c <= 16 else 'exp4b_apc_on'}_c{c}_t4.json"
    p5 = RESULTS / f"exp5_fp8kv_aot_c{c}_t4.json"
    d4, d5 = json.load(open(p4)), json.load(open(p5))
    exp4_ttfts.append(d4["p95_ttft_ms"])
    exp4_tps.append(d4["output_throughput"])
    exp5_ttfts.append(d5["p95_ttft_ms"])
    exp5_tps.append(d5["output_throughput"])

fig, ax1 = plt.subplots(figsize=(10, 4.8), dpi=150)
x = np.arange(len(cs))
w = 0.34

b4 = ax1.bar(x - w/2, exp4_ttfts, width=w, color="#e07a5f", alpha=0.80, label="Exp 4 TTFT P95 (BF16 KV, mode:0)")
b5 = ax1.bar(x + w/2, exp5_ttfts, width=w, color="#2a9d8f", alpha=0.85, label="Exp 5 TTFT P95 (FP8 KV + mode:3)")
ax1.axhline(1000, color="#555555", linestyle=":", linewidth=1.1, label="1s target")

for bars in (b4, b5):
    for b in bars:
        v = b.get_height()
        lbl = f"{v/1000:.2f}s" if v >= 1000 else f"{v:.0f}ms"
        ax1.text(b.get_x() + b.get_width()/2, v + 140, lbl,
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax1.set_title("Multi-Turn Turn 4 (APC ON): Concurrency vs. TTFT P95 & Output Throughput", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels([f"C = {c}" for c in cs])
ax1.set_ylabel("Turn-4 TTFT P95 (ms) — lower is better")
ax1.set_ylim(0, max(exp4_ttfts) * 1.22)
ax1.grid(True, axis="y", alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(x - w/2, exp4_tps, color="#6baed6", linestyle="--", marker="o", linewidth=2,   markersize=6, label="Exp 4 Out tok/s")
ax2.plot(x + w/2, exp5_tps, color="#08519c", linestyle="-",  marker="D", linewidth=2.6, markersize=7, label="Exp 5 Out tok/s")

for xi, tp in zip(x + w/2, exp5_tps):
    ax2.annotate(f"{tp:.0f} tok/s", (xi, tp), textcoords="offset points", xytext=(0, 9),
                 ha="center", fontsize=8.5, color="#08519c", fontweight="bold")

ax2.set_ylabel("Turn-4 Output Throughput (out tok/s) — higher is better", color="#08519c")
ax2.tick_params(axis="y", labelcolor="#08519c")
ax2.set_ylim(0, max(exp5_tps) * 1.40)

h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=8.5, loc="upper left", ncol=2)

fig.tight_layout()
fig.savefig(PLOTS / "multiturn_t4_scaling.png", bbox_inches="tight")
plt.close(fig)
print("[saved] plots/multiturn_t4_scaling.png")