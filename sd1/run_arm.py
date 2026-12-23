"""Run one SD1 arm (a model variant) on one problem split and save per-problem results.

What it does
  1. Reads the split's problem ids from runs/sd1/splits.json (MATH-500 test set).
  2. Loads the arm:
       base            Qwen3.5-0.8B as released
       astra           the Astra edit as Phase 0's rank-1 adapter at scale 1.0 (= k 6, layers 15+19)
       cand:<name>@<k> base + the SD1 candidate edit adapters/sd1/<name>/ at scale k
  3. Generates one sample per problem with Phase 0's protocol (thinking on, temperature 0.6,
     top-p 0.95, top-k 20, presence penalty 1.5, cap 8,192 new tokens unless --max-tokens).
  4. Grades the last \\boxed{}, flags cap hits and loops (Phase 0's zlib loop detector:
     the last 1k/2k/4k characters compress to < 0.2 of their size).

Run:     .venv/bin/python sd1/run_arm.py --split validation --arm base --seed 0 [--batch 64] [--engine rigel]
Writes:  runs/sd1/gen/<tag>.jsonl, <tag>.text.jsonl.gz (text + token ids), <tag>.meta.json.
         Skips (exit 0) if <tag>.meta.json already exists. Nothing else is changed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.generate import chat_prompt  # noqa: E402
from harness.grader import grade  # noqa: E402
from harness.model import load_arm  # noqa: E402
from harness.sampling import BLOG_SAMPLING  # noqa: E402
from sd1 import edits  # noqa: E402
from summarize import ends_in_loop  # noqa: E402

GEN = ROOT / "runs" / "sd1" / "gen"


def load_model(arm: str):
    """(model, tokenizer, description) for 'base', 'astra' or 'cand:<name>@<k>'."""
    if arm == "base":
        model, tok = load_arm("base")
        return model, tok, {"kind": "base"}
    if arm == "astra":
        model, tok = load_arm("adapter@1.0")
        return model, tok, {"kind": "astra", "note": "Phase 0 rank-1 adapter at scale 1.0 = k 6 on layers 15 and 19"}
    if arm.startswith("cand:"):
        name, _, k = arm.removeprefix("cand:").partition("@")
        cfg, a, b = edits.load_candidate(name)
        model, tok = load_arm("base")
        edits.attach(model, cfg["layer"], a, b, float(k))
        return model, tok, {"kind": "candidate", "name": name, "k": float(k), "layer": cfg["layer"]}
    raise SystemExit(f"unknown arm {arm!r}")


def problems(split: str) -> list[dict]:
    ids = json.loads((ROOT / "runs" / "sd1" / "splits.json").read_text())[split]
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_id = {ds[i]["unique_id"]: dict(ds[i], index=i) for i in range(len(ds))}
    return [by_id[u] for u in ids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--engine", choices=["mlx", "rigel"], default="mlx", help="rigel is faster, see harness/generate_rigel.py")
    args = ap.parse_args()
    tag = args.tag or ("rigel__" if args.engine == "rigel" else "") + f"{args.split}__{args.arm.replace(':', '_').replace('@', '_k')}__s{args.seed}"
    GEN.mkdir(parents=True, exist_ok=True)
    if (GEN / f"{tag}.meta.json").exists():
        print(f"skip {tag} (done)")
        return

    if args.engine == "rigel":
        from harness.generate_rigel import generate_all
    else:
        from harness.generate import generate_all
    rows = problems(args.split)
    model, tok, desc = load_model(args.arm)
    prompts = [chat_prompt(tok, r["problem"]) for r in rows]
    mx.random.seed(args.seed)
    t0 = time.perf_counter()
    gens = generate_all(model, tok, prompts, max_tokens=args.max_tokens, sampling=BLOG_SAMPLING,
                        batch_size=args.batch, label=tag)
    wall = time.perf_counter() - t0

    records = []
    with gzip.open(GEN / f"{tag}.text.jsonl.gz", "wt") as f:
        for r, p, g in zip(rows, prompts, gens):
            text = tok.decode(g.tokens, skip_special_tokens=False)
            for stop in ("<|im_end|>", "<|endoftext|>"):
                text = text.removesuffix(stop)
            pred, ok = grade(text, r["answer"])
            n_tok = len(g.tokens)
            records.append({
                "tag": tag, "arm": args.arm, "split": args.split, "unique_id": r["unique_id"],
                "level": r["level"], "subject": r["subject"], "gold": r["answer"], "pred": pred,
                "correct": ok, "tokens": n_tok, "finish": g.finish,
                "hit_cap": g.finish == "length" and n_tok >= args.max_tokens,
                "loop": ends_in_loop(text), "prompt_tokens": len(p),
            })
            f.write(json.dumps({"unique_id": r["unique_id"], "text": text, "prompt": p, "tokens": g.tokens}) + "\n")
    with open(GEN / f"{tag}.jsonl", "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    total = sum(r["tokens"] for r in records)
    n = len(records)
    meta = {"tag": tag, "arm": args.arm, "engine": args.engine, "arm_desc": desc, "split": args.split, "n": n, "seed": args.seed,
            "max_tokens": args.max_tokens, "batch": args.batch, "sampling": BLOG_SAMPLING,
            "wall_s": round(wall, 1), "gen_tokens": total, "agg_tok_s": round(total / wall, 1),
            "accuracy": sum(r["correct"] for r in records) / n,
            "hit_cap": sum(r["hit_cap"] for r in records), "loop": sum(r["loop"] for r in records),
            "median_tokens": statistics.median(r["tokens"] for r in records)}
    (GEN / f"{tag}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
