"""Run one arm of the Phase 0 MATH-500 pilot and save per-problem results.

What it does
  1. Picks a fixed random subset of MATH-500 (HuggingFaceH4/MATH-500, test split):
     random.Random(--subset-seed).sample(range(500), --n). Same subset for every arm.
  2. Loads the arm (base / edited / adapter@s / merged@s, see harness/model.py).
  3. Generates 1 sample per problem with the blog's sampling (temperature 0.6, top-p 0.95,
     top-k 20, presence penalty 1.5 over generated tokens), thinking on unless
     --no-thinking, up to --max-tokens new tokens; optional --think-budget forces
     </think> after that many thinking tokens and lets the model answer.
  4. Grades the last \\boxed{} with harness/grader.py.

Run:    .venv/bin/python run_eval.py --arm base [--n 100] [--think-budget 6000] [--tag base_budget6k] [--engine rigel]
Writes: runs/<tag>.jsonl          one line per problem (metrics + answer tail)
        runs/<tag>.text.jsonl.gz  full generated text per problem
        runs/<tag>.meta.json      arm settings, wall-clock, throughput
        runs/subset_ids.json      the problem ids used (identical across arms)
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
import time
from pathlib import Path

import mlx.core as mx
from datasets import load_dataset

from harness.generate import THINK_CLOSE, chat_prompt
from harness.grader import grade
from harness.model import load_arm
from harness.sampling import BLOG_SAMPLING

RUNS = Path("runs")


def load_subset(n: int, seed: int) -> list[dict]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    idx = random.Random(seed).sample(range(len(ds)), n)
    rows = [dict(ds[i], index=i) for i in idx]
    ids_file = RUNS / "subset_ids.json"
    ids = {"dataset": "HuggingFaceH4/MATH-500", "split": "test", "seed": seed, "n": n,
           "unique_ids": [r["unique_id"] for r in rows]}
    if ids_file.exists():
        prev = json.loads(ids_file.read_text())
        if prev["seed"] == seed and prev["n"] == n and prev["unique_ids"] != ids["unique_ids"]:
            raise SystemExit("subset differs from runs/subset_ids.json for the same seed/n; dataset changed?")
    if n >= 100:  # only the main subset is recorded
        ids_file.write_text(json.dumps(ids, indent=2) + "\n")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--tag")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--subset-seed", type=int, default=0)
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--think-budget", type=int)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--engine", choices=["mlx", "rigel"], default="mlx", help="rigel is faster, see harness/generate_rigel.py")
    args = ap.parse_args()
    tag = args.tag or args.arm.replace("@", "_s") + ("_rigel" if args.engine == "rigel" else "")
    RUNS.mkdir(exist_ok=True)
    if args.engine == "rigel":
        from harness.generate_rigel import generate_all
    else:
        from harness.generate import generate_all

    rows = load_subset(args.n, args.subset_seed)
    model, tok = load_arm(args.arm)
    prompts = [chat_prompt(tok, r["problem"], thinking=not args.no_thinking) for r in rows]

    mx.random.seed(args.sample_seed)
    t0 = time.perf_counter()
    gens = generate_all(model, tok, prompts, max_tokens=args.max_tokens, sampling=BLOG_SAMPLING,
                        batch_size=args.batch, think_budget=args.think_budget, label=tag)
    wall = time.perf_counter() - t0

    records, texts = [], []
    for r, g in zip(rows, gens):
        text = tok.decode(g.tokens, skip_special_tokens=False)
        for stop in ("<|im_end|>", "<|endoftext|>"):
            text = text.removesuffix(stop)
        pred, ok = grade(text, r["answer"])
        n_tok = len(g.tokens)
        think_end = g.tokens.index(THINK_CLOSE) if THINK_CLOSE in g.tokens else None
        records.append({
            "tag": tag, "arm": args.arm, "unique_id": r["unique_id"], "index": r["index"],
            "subject": r["subject"], "level": r["level"], "gold": r["answer"], "pred": pred,
            "correct": ok, "tokens": n_tok, "finish": g.finish,
            "hit_cap": g.finish == "length" and n_tok >= args.max_tokens,
            "think_tokens": think_end, "forced_at": g.forced_at,
            "latency_s": round(g.t_end - g.t_start, 2), "answer_tail": text[-300:],
        })
        texts.append({"unique_id": r["unique_id"], "text": text})

    with open(RUNS / f"{tag}.jsonl", "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    with gzip.open(RUNS / f"{tag}.text.jsonl.gz", "wt") as f:
        for t in texts:
            f.write(json.dumps(t) + "\n")
    total = sum(r["tokens"] for r in records)
    meta = {
        "tag": tag, "arm": args.arm, "engine": args.engine, "n": len(records), "subset_seed": args.subset_seed,
        "sample_seed": args.sample_seed, "max_tokens": args.max_tokens, "think_budget": args.think_budget,
        "thinking": not args.no_thinking, "batch": args.batch, "sampling": BLOG_SAMPLING,
        "wall_s": round(wall, 1), "gen_tokens": total, "agg_tok_s": round(total / wall, 1),
        "accuracy": sum(r["correct"] for r in records) / len(records),
        "hit_cap_share": sum(r["hit_cap"] for r in records) / len(records),
        "median_tokens": statistics.median(r["tokens"] for r in records),
    }
    (RUNS / f"{tag}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
