"""Sampling that follows vLLM's order, so our runs match the blog's protocol.

vLLM (which the blog used) applies, per step:
  presence penalty over all GENERATED tokens so far (prompt tokens excluded)
  -> divide by temperature -> keep top-k -> keep top-p (renormalised inside top-k) -> sample.
mlx-lm's built-ins differ: its presence penalty only looks at the last 20 tokens (prompt
included) and it applies top-p before temperature. Both matter for looping, so we
re-implement them here.
"""

from __future__ import annotations

from typing import Callable, Iterable

import mlx.core as mx

BLOG_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}


def make_sampler(temperature: float, top_p: float, top_k: int) -> Callable[[mx.array], mx.array]:
    """Batched sampler: (B, V) log-probs -> (B,) token ids."""

    def sampler(logprobs: mx.array) -> mx.array:
        logits = logprobs / temperature
        # Top-k: indices of the k largest logits (unordered), then their values.
        idx = mx.argpartition(-logits, kth=top_k - 1, axis=-1)[:, :top_k]
        vals = mx.take_along_axis(logits, idx, axis=-1)
        # Top-p inside the top-k set: sort descending, keep tokens whose preceding mass < top_p.
        order = mx.argsort(-vals, axis=-1)
        vals = mx.take_along_axis(vals, order, axis=-1)
        idx = mx.take_along_axis(idx, order, axis=-1)
        probs = mx.softmax(vals, axis=-1)
        mass_before = mx.cumsum(probs, axis=-1) - probs
        vals = mx.where(mass_before < top_p, vals, -mx.inf)
        choice = mx.random.categorical(vals, axis=-1)
        return mx.take_along_axis(idx, choice[:, None], axis=-1).squeeze(-1)

    return sampler


class PresencePenalty:
    """Subtract `penalty` from every token id that has appeared in this sequence's output.

    mlx-lm's BatchGenerator calls this once per decode step with the sequence's token
    context; the first call's context ends with the last PROMPT token, so only tokens
    appended after that first call are generated ones. `seed_tokens` pre-loads tokens
    generated in an earlier phase (used when a run is resumed after forcing </think>).
    """

    def __init__(self, penalty: float, vocab_size: int, seed_tokens: Iterable[int] = ()):
        self.penalty = penalty
        self.mask = mx.zeros((1, vocab_size), dtype=mx.float32)
        seed = sorted(set(seed_tokens))
        if seed:
            self.mask[:, mx.array(seed)] = penalty
        self.start: int | None = None

    def __call__(self, context: mx.array, logits: mx.array) -> mx.array:
        n = context.shape[0]
        if self.start is None:
            self.start = n
        elif n > self.start:
            self.mask[:, context[-1:]] = self.penalty
        return logits - self.mask
