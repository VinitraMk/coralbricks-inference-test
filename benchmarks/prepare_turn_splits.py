import json
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

pq_path = hf_hub_download("nebius/SWE-rebench-openhands-trajectories", "trajectories.parquet", repo_type="dataset")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-122B-A10B-FP8", trust_remote_code=True)
count = lambda s: len(tok.encode(s, add_special_tokens=False))

def render(m):
    parts = [m["content"].strip()] if isinstance(m.get("content"), str) and m["content"].strip() else []
    if m.get("tool_calls"):
        parts.append(f"<tool_calls>{json.dumps(m['tool_calls'])}</tool_calls>")
    return "\n".join(parts)

def fmt(msgs):
    return "\n\n".join(f"[{m['role'].upper()}]\n{render(m)}" for m in msgs if render(m))

rows_collected = []
pf = pq.ParquetFile(pq_path)
for batch in pf.iter_batches(batch_size=256, columns=["trajectory", "resolved"]):
    for row in batch.to_pylist():
        if row["resolved"] != 1:
            continue
        traj = row["trajectory"]
        asst_idxs = [i for i, m in enumerate(traj) if m["role"] == "assistant"]
        if len(asst_idxs) < 4:
            continue
        prompts = [fmt(traj[:asst_idxs[k]]) for k in range(4)]
        lens = [count(p) for p in prompts]
        if lens[0] >= 1500 and 4500 <= lens[3] <= 13000:
            rows_collected.append(prompts)
        if len(rows_collected) >= 224:
            break
    else:
        continue
    break


out_dir = Path("data/multi_turn")
out_dir.mkdir(parents=True, exist_ok=True)
for label, subset in [
    ("c8",  rows_collected[:32]),
    ("c16", rows_collected[32:64]),
    ("c32", rows_collected[64:128]),
    ("c64", rows_collected[128:224]),
]:
    if (out_dir / f"mt_{label}_t1.jsonl").exists():
        print(f"skipping {label} (already exists)")
        continue
    for t in range(1, 5):
        p = out_dir / f"mt_{label}_t{t}.jsonl"
        p.write_text("\n".join(json.dumps({"prompt": conv[t - 1]}) for conv in subset) + "\n")
    avgs = [sum(count(conv[t]) for conv in subset) // len(subset) for t in range(4)]
    print(f"data/multi_turn/mt_{label}: n={len(subset)} convs | avg in_tok T1={avgs[0]} T2={avgs[1]} T3={avgs[2]} T4={avgs[3]}")