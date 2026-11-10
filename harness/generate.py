"""Batched generation with mlx-lm's continuous-batching BatchGenerator.

`generate_all` runs a list of prompts to completion and returns, per prompt, the
generated token ids, why it stopped, and timing. With `think_budget` set, any
sequence still thinking after that many tokens gets the Qwen3 early-exit phrase
appended ("Considering the limited time ... </think>") and then continues to answer,
all inside the same overall token cap (the "decoding-only fix" arm).

Read-only apart from the returned data: no files are written here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import mlx.core as mx
from mlx_lm.generate import BatchGenerator

from .sampling import PresencePenalty, make_sampler

GB = 2**30
# MLX keeps freed GPU buffers for reuse; uncapped, that cache grew to ~20 GB when many
# long sequences finished and re-batched (2026-11-03 base_budget6k run thrashed the Mac).
# Capping it changes memory reuse only, never the numbers computed.
CACHE_LIMIT = 2 * GB
PREFILL_STEP = 512  # smaller prefill chunks keep the attention-score peak low for 6k-token histories
THINK_OPEN, THINK_CLOSE = 248068, 248069
STOP_IDS = (248046, 248044)  # <|im_end|>, <|endoftext|>
# Qwen3 technical report's thinking-budget early-exit text.
FORCE_EXIT = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n"


@dataclass
class Gen:
    tokens: list[int] = field(default_factory=list)
    finish: str | None = None  # "stop" (EOS) or "length" (hit the cap)
    forced_at: int | None = None  # token index where FORCE_EXIT was inserted
    t_start: float = 0.0  # first generated token
    t_end: float = 0.0


def _settle_cache_counters(gen: BatchGenerator) -> None:
    """Evaluate the per-layer padding counters of the running batch.

    mlx-lm 0.32.2 runs `left_padding -= 1` on every linear-attention cache at every step,
    but only reads the first layer's. In the other 17 layers each lazy decrement keeps a
    scalar Metal buffer alive, and at about 29k decode steps Metal's 499,000-buffer limit
    is hit ("[metal::malloc] Resource limit (499000) exceeded"; it killed the first
    edited_32k run on 2026-11-03). Evaluating them collapses the chain; values are unchanged.
    """
    arrays = [a for c in gen._generation_batch.prompt_cache
              for a in (getattr(c, "left_padding", None), getattr(c, "lengths", None)) if a is not None]
    if arrays:
        mx.eval(arrays)


def _run(gen: BatchGenerator, prompts: list[list[int]], max_tokens: list[int],
         processors: list[PresencePenalty], log_every: float, label: str) -> list[Gen]:
    uids = gen.insert(prompts, max_tokens=max_tokens, logits_processors=[[p] for p in processors])
    by_uid = {u: Gen() for u in uids}
    pending = set(uids)
    last_log = time.perf_counter()
    n_tok = steps = 0
    while pending:
        steps += 1
        if steps % 256 == 0:
            _settle_cache_counters(gen)
        responses = gen.next_generated()
        if not responses:
            raise RuntimeError(f"BatchGenerator returned nothing with {len(pending)} sequences pending")
        now = time.perf_counter()
        for r in responses:
            g = by_uid[r.uid]
            if not g.tokens:
                g.t_start = now
            g.tokens.append(r.token)
            n_tok += 1
            if r.finish_reason is not None:
                g.finish, g.t_end = r.finish_reason, now
                pending.discard(r.uid)
        if log_every and now - last_log > log_every:
            print(f"  [{label}] {len(uids) - len(pending)}/{len(uids)} done, {n_tok:,} tokens", flush=True)
            last_log = now
    return [by_uid[u] for u in uids]


def generate_all(model, tokenizer, prompts: list[list[int]], *, max_tokens: int,
                 sampling: dict, batch_size: int, think_budget: int | None = None,
                 log_every: float = 60.0, label: str = "") -> list[Gen]:
    vocab = model.language_model.model.embed_tokens.weight.shape[0]
    mx.set_cache_limit(CACHE_LIMIT)
    gen = BatchGenerator(model, stop_tokens=[[t] for t in STOP_IDS],
                         sampler=make_sampler(sampling["temperature"], sampling["top_p"], sampling["top_k"]),
                         completion_batch_size=batch_size, prefill_batch_size=min(8, batch_size),
                         prefill_step_size=PREFILL_STEP)
    try:
        pen = sampling["presence_penalty"]
        first_cap = min(think_budget, max_tokens) if think_budget else max_tokens
        out = _run(gen, prompts, [first_cap] * len(prompts),
                   [PresencePenalty(pen, vocab) for _ in prompts], log_every, label)
        if not think_budget or think_budget >= max_tokens:
            return out

        # Phase 2: sequences that used the whole thinking budget. If they never closed
        # </think>, append the early-exit phrase; either way continue to the overall cap.
        force_ids = tokenizer.encode(FORCE_EXIT, add_special_tokens=False)
        cont_idx, cont_prompts, cont_caps, cont_pens = [], [], [], []
        for i, g in enumerate(out):
            if g.finish != "length":
                continue
            extra = []
            if THINK_CLOSE not in g.tokens:
                extra = force_ids
                g.forced_at = len(g.tokens)
            remaining = max_tokens - len(g.tokens) - len(extra)
            if remaining <= 0:
                continue
            g.tokens += extra
            cont_idx.append(i)
            cont_prompts.append(prompts[i] + g.tokens)
            cont_caps.append(remaining)
            cont_pens.append(PresencePenalty(pen, vocab, seed_tokens=g.tokens))
        if cont_idx:
            more = _run(gen, cont_prompts, cont_caps, cont_pens, log_every, label + ":phase2")
            for i, m in zip(cont_idx, more):
                out[i].tokens += m.tokens
                out[i].finish, out[i].t_end = m.finish, m.t_end
        return out
    finally:
        gen.close()


def chat_prompt(tokenizer, question: str, thinking: bool = True) -> list[int]:
    """Blog prompt: the problem + 'Please reason step by step, and put your final answer within \\boxed{}.'"""
    content = f"{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    text = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)
    return tokenizer.encode(text, add_special_tokens=False)
