"""Extract 2 OpenHands serving datasets from nebius/SWE-rebench-openhands-trajectories:
  1. data/openhands_cold_mix.json   (50 Turn-1 short + 50 later-turn long, ShareGPT format)
  2. data/openhands_multiturn.jsonl (64 sequential 4-turn sessions for APC testing)
"""
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

DATASET_REPO = "nebius/SWE-rebench-openhands-trajectories"
PARQUET_FILE = "trajectories.parquet"
TOKENIZER_ID = "Qwen/Qwen3.5-122B-A10B-FP8"
OUT_DIR = Path("data")

NUM_SHORT = 50         # Cold Turn-1 prompts (~1.5k-4.5k tok)
NUM_LONG = 50          # Cold later-turn prompts (~5k-12k tok)
NUM_MULTITURN = 64     # Sequential 4-turn sessions (for APC)


def msg_to_text(msg: dict) -> str:
    parts = []
    if isinstance(msg.get("content"), str) and msg["content"].strip():
        parts.append(msg["content"].strip())
    if msg.get("tool_calls"):
        parts.append(f"<tool_calls>{json.dumps(msg['tool_calls'])}</tool_calls>")
    return "\n".join(parts)


def format_history(messages: list[dict]) -> str:
    return "\n\n".join(
        f"[{m.get('role', 'user').upper()}]\n{msg_to_text(m)}"
        for m in messages if msg_to_text(m)
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parquet_path = hf_hub_download(DATASET_REPO, PARQUET_FILE, repo_type="dataset")
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID, trust_remote_code=True)
    count_tok = lambda s: len(tok.encode(s, add_special_tokens=False))

    short_items, long_items, multiturn = [], [], []
    pf = pq.ParquetFile(parquet_path)

    for batch in pf.iter_batches(batch_size=256, columns=["trajectory_id", "repo", "trajectory", "resolved"]):
        for row in batch.to_pylist():
            if row["resolved"] != 1:
                continue
            traj = row["trajectory"]
            if not isinstance(traj, list) or len(traj) < 8:
                continue
            tid = row["trajectory_id"]

            # 1a. Cold short prompt (Turn 1)
            if len(short_items) < NUM_SHORT:
                first_asst = next((i for i, m in enumerate(traj) if m["role"] == "assistant"), None)
                if first_asst and first_asst >= 2:
                    prompt, reply = format_history(traj[:first_asst]), msg_to_text(traj[first_asst])
                    if 400 <= count_tok(prompt) <= 4500 and 64 <= count_tok(reply) <= 1024:
                        short_items.append({"id": f"short_{tid}", "conversations": [
                            {"from": "human", "value": prompt},
                            {"from": "gpt", "value": reply},
                        ]})

            # 1b. Cold long prompt (later turn from a distinct trajectory)
            elif len(long_items) < NUM_LONG:
                for i, m in enumerate(traj):
                    if i < 6 or m["role"] != "assistant":
                        continue
                    prompt = format_history(traj[:i])
                    in_t = count_tok(prompt)
                    if in_t < 5000:
                        continue
                    if in_t > 12000:
                        break
                    reply = msg_to_text(traj[i])
                    if 64 <= count_tok(reply) <= 1024:
                        long_items.append({"id": f"long_{tid}_t{i}", "conversations": [
                            {"from": "human", "value": prompt},
                            {"from": "gpt", "value": reply},
                        ]})
                        break

            # 2. Multi-turn sequential session (4 consecutive turns, <= 12k tokens total)
            if len(multiturn) < NUM_MULTITURN and traj[0]["role"] == "system":
                sys_prompt = msg_to_text(traj[0])
                turns, obs, total_tok = [], [], count_tok(sys_prompt)
                for m in traj[1:]:
                    txt = msg_to_text(m)
                    if not txt:
                        continue
                    if m["role"] in ("user", "tool"):
                        obs.append(txt)
                    elif m["role"] == "assistant" and obs:
                        user_msg = "\n\n".join(obs)
                        obs = []
                        t_in, t_out = count_tok(user_msg), min(count_tok(txt), 512)
                        if total_tok + t_in + t_out > 12000:
                            break
                        if t_out >= 32:
                            turns.append({"user": user_msg, "max_tokens": t_out})
                            total_tok += t_in + t_out
                        if len(turns) == 4:
                            break
                if len(turns) == 4:
                    multiturn.append({"id": f"mt_{tid}", "repo": row["repo"], "system": sys_prompt, "turns": turns})

            if len(short_items) >= NUM_SHORT and len(long_items) >= NUM_LONG and len(multiturn) >= NUM_MULTITURN:
                break
        else:
            continue
        break

    cold_mix = short_items + long_items
    random.Random(42).shuffle(cold_mix)

    (OUT_DIR / "openhands_cold_mix.json").write_text(json.dumps(cold_mix, indent=2))
    with open(OUT_DIR / "openhands_multiturn.jsonl", "w") as f:
        for s in multiturn:
            f.write(json.dumps(s) + "\n")

    for label, items in [("short_slice", short_items), ("long_slice", long_items), ("openhands_cold_mix.json", cold_mix)]:
        ins = [count_tok(x["conversations"][0]["value"]) for x in items]
        outs = [count_tok(x["conversations"][1]["value"]) for x in items]
        print(f"{label:24s} | n={len(items):3d} | in p50={int(np.percentile(ins,50)):5d} p95={int(np.percentile(ins,95)):5d} | out p50={int(np.percentile(outs,50)):4d} p95={int(np.percentile(outs,95)):4d}")
    print(f"{'openhands_multiturn.jsonl':24s} | n={len(multiturn):3d} sessions x 4 turns")


if __name__ == "__main__":
    main()
