"""generate_all() on rigel instead of mlx-lm. Same arguments, same kind of result, less time.

rigel is a GPU engine for small language models on Macs: https://github.com/mahimn01/rigel
run_eval.py and sd1/run_arm.py use this file with --engine rigel. `model` is what load_arm() returns.

What differs from harness/generate.py
  - rigel calculates in float16 with float32 sums and scores, mlx-lm in bf16. rigel keeps the
    history of the attention layers in 8 bits. It takes the normalisation weights as they are in
    the model, while mlx-lm rounds them to bf16. So single texts differ from those of mlx-lm, as
    they do between two seeds.
  - A LoRA adapter is added into the weights first and rounded once to float16. To compare an
    unmerged adapter with a merged one, use mlx-lm.
  - A text that uses up its `think_budget` gets the exit phrase and goes on at once. With mlx-lm
    it waits until all other texts are done, and is then read again.
  - Every prompt has its own random numbers. They come from mx.random, so a seed still makes a
    run repeatable.
  - `top_k` can be 64 at most.
  - If macOS stops the work on the GPU, rigel prints a warning and goes on from the last tokens.

Read-only apart from the returned data: no files are written here.
"""

from __future__ import annotations

import time
from functools import partial

import mlx.core as mx
from rigel.engine import Engine, Job, Sampling
from rigel.weights import Loaded

from .generate import FORCE_EXIT, STOP_IDS, THINK_CLOSE, Gen
from .model import BASE_DIR


def generate_all(model, tokenizer, prompts: list[list[int]], *, max_tokens: int,
                 sampling: dict, batch_size: int, think_budget: int | None = None,
                 log_every: float = 60.0, label: str = "") -> list[Gen]:
    engine = Engine(Loaded(model, BASE_DIR), slots=batch_size, length=max(map(len, prompts)) + max_tokens)
    how = Sampling(sampling["temperature"], sampling["top_p"], sampling["top_k"], sampling["presence_penalty"])
    budget = think_budget if think_budget and think_budget < max_tokens else None
    force_ids = tokenizer.encode(FORCE_EXIT, add_special_tokens=False)
    forced_at: dict[int, int] = {}

    def at_budget(i: int, tokens: list[int]) -> list[int]:
        """rigel calls this when text i has used up its budget, adds the returned tokens and goes on."""
        if THINK_CLOSE in tokens:
            return []
        forced_at[i] = len(tokens)
        return force_ids

    last_log = time.perf_counter()

    def log(done: int, n_tok: int) -> None:
        nonlocal last_log
        now = time.perf_counter()
        if log_every and now - last_log > log_every:
            print(f"  [{label}] {done}/{len(prompts)} done, {n_tok:,} tokens", flush=True)
            last_log = now

    seeds = mx.random.randint(0, 2**31 - 1, (len(prompts), 2)).tolist()
    jobs = [Job(prompt, max_tokens, how, seed=tuple(seed), stops=STOP_IDS, pause=budget, then=partial(at_budget, i))
            for i, (prompt, seed) in enumerate(zip(prompts, seeds))]
    results = engine.run(jobs, batch=batch_size, progress=log)
    return [Gen(r.tokens, r.finish, forced_at.get(i), r.start, r.end) for i, r in enumerate(results)]
