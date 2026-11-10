"""Speed check: does keeping the edit as an unmerged adapter cost anything at inference?

What it does
  For each arm (base, edited = merged weights, adapter@1.0 = unmerged rank-1 LoRA):
    single stream  generate exactly 512 tokens (EOS ignored), blog sampling, 3 repeats;
                   reports decode tokens/s (excludes prefill) and prefill time
    batched        32 sequences x 512 tokens through mlx-lm's BatchGenerator, 1 repeat;
                   reports aggregate tokens/s (what the eval actually uses)

Run:    .venv/bin/python bench_speed.py
Writes: runs/bench_speed.json. Nothing else.
"""

from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.generate import generate_step

from harness.generate import chat_prompt, generate_all
from harness.model import load_arm
from harness.sampling import BLOG_SAMPLING, PresencePenalty, make_sampler

ARMS = ["base", "edited", "adapter@1.0"]
QUESTION = "Find the number of ordered pairs of positive integers $(a,b)$ such that $a+b=1000$ and neither $a$ nor $b$ has a zero digit."
N_TOKENS, REPEATS, BATCH = 512, 3, 32


def single_stream(model, prompt: list[int], seed: int) -> dict:
    mx.random.seed(seed)
    vocab = model.language_model.model.embed_tokens.weight.shape[0]
    s = BLOG_SAMPLING
    sampler = make_sampler(s["temperature"], s["top_p"], s["top_k"])
    t0 = time.perf_counter()
    t_first = None
    n = 0
    for tok, _ in generate_step(mx.array(prompt), model, max_tokens=N_TOKENS, sampler=sampler,
                                logits_processors=[PresencePenalty(s["presence_penalty"], vocab)]):
        n += 1
        if t_first is None:
            t_first = time.perf_counter()
    t_end = time.perf_counter()
    return {"tokens": n, "prefill_s": t_first - t0, "decode_tok_s": (n - 1) / (t_end - t_first)}


def main() -> None:
    out = {"n_tokens": N_TOKENS, "repeats": REPEATS, "batch": BATCH, "arms": {}}
    for arm in ARMS:
        model, tok = load_arm(arm)
        prompt = chat_prompt(tok, QUESTION)
        single_stream(model, prompt, seed=999)  # warm-up (kernel compilation)
        runs = [single_stream(model, prompt, seed=r) for r in range(REPEATS)]
        mx.random.seed(0)
        t0 = time.perf_counter()
        gens = generate_all(model, tok, [prompt] * BATCH, max_tokens=N_TOKENS, sampling=BLOG_SAMPLING,
                            batch_size=BATCH, log_every=0)
        dt = time.perf_counter() - t0
        n_batch = sum(len(g.tokens) for g in gens)
        rates = [r["decode_tok_s"] for r in runs]
        out["arms"][arm] = {
            "single_stream_runs": runs,
            "single_decode_tok_s_mean": statistics.mean(rates),
            "single_decode_tok_s_sd": statistics.stdev(rates),
            "batched_tokens": n_batch,
            "batched_seconds": dt,
            "batched_tok_s": n_batch / dt,
        }
        a = out["arms"][arm]
        print(f"{arm:12s} single {a['single_decode_tok_s_mean']:.1f} +/- {a['single_decode_tok_s_sd']:.1f} tok/s; "
              f"batch{BATCH} {a['batched_tok_s']:.0f} tok/s ({n_batch} tok in {dt:.1f}s)", flush=True)
        del model
        gc.collect()
        mx.clear_cache()
    Path("runs/bench_speed.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
