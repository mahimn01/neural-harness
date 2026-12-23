"""Check that rigel and mlx-lm agree in this harness.

What it does
  1. Reading. Both engines say how likely each token of one fixed MATH prompt is after the tokens
     before it, for base, adapter@1.0 and (if models/edited_tensors.safetensors is there) edited.
  2. Writing. With top_k = 1 nothing is random: rigel has to write the token with the highest score
     after the presence penalty. mlx-lm then reads the texts, and this script works out how far each
     token was behind the best one.
  3. Forced exit. With a thinking budget of 30 tokens, both engines have to insert the exit phrase
     at the same place and keep to the token cap.
  Random drawing is not checked here. rigel's own tests do that.

Run:   .venv/bin/python verify_rigel.py    (about 15 seconds)
Writes nothing.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
from rigel.engine import Engine, Job, inside
from rigel.weights import Loaded

from harness import generate, generate_rigel
from harness.model import BASE_DIR, EDITED_TENSORS, load_arm
from harness.sampling import BLOG_SAMPLING
from verify_adapter import fixed_prompt, logits_of

QUESTIONS = ["What is 17 * 23?", "How many primes are below 30?", "Solve x^2 - 5x + 6 = 0.", "Factor 91."]
PENALTY = BLOG_SAMPLING["presence_penalty"]
APART = 0.05  # largest mean difference in log-probability; leaving out the adapter makes 0.09
BUDGET, CAP = 30, 80


def by_mlx(model, text: list[int]) -> np.ndarray:
    """Log-probability of every token but the first, given the tokens before it."""
    logits = logits_of(model, text)[:-1]
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return np.array(mx.take_along_axis(logp, mx.array(text[1:])[:, None], axis=-1)[:, 0])


def by_rigel(model, text: list[int]) -> np.ndarray:
    [result] = Engine(Loaded(model, BASE_DIR), slots=1, length=len(text)).run([Job(text, asks=inside(text, 1))])
    return np.array([logp for _, logp in result.answers])


def check_reading() -> None:
    for arm in ["base", "adapter@1.0"] + (["edited"] if EDITED_TENSORS.exists() else []):
        model, tok = load_arm(arm)
        text = fixed_prompt(tok)
        apart = np.abs(by_mlx(model, text) - by_rigel(model, text)).mean()
        print(f"reading, {arm}: mean difference in log-probability {apart:.3f}", flush=True)
        if not apart < APART:
            raise SystemExit("the engines do not agree")


def check_writing(model, tok, prompts: list[list[int]]) -> None:
    behind = []
    gens = generate_rigel.generate_all(model, tok, prompts, max_tokens=150, sampling=BLOG_SAMPLING | {"top_k": 1}, batch_size=4)
    for prompt, gen in zip(prompts, gens):
        scores = np.array(logits_of(model, prompt + gen.tokens))[len(prompt) - 1 : -1]
        for i, row in enumerate(scores):
            row[gen.tokens[:i]] -= PENALTY  # once per token, however often it was written
            behind.append(row.max() - row[gen.tokens[i]])
    print(f"writing: {behind.count(0)} of {len(behind)} tokens are mlx-lm's first choice too, the others at most {max(behind):.2f} behind it", flush=True)
    if not np.max(behind) < PENALTY / 2:
        raise SystemExit("rigel does not follow the harness's rule")


def check_forced_exit(model, tok, prompts: list[list[int]]) -> None:
    force_ids = tok.encode(generate.FORCE_EXIT, add_special_tokens=False)
    for name, engine in (("mlx-lm", generate), ("rigel", generate_rigel)):
        gens = engine.generate_all(model, tok, prompts, max_tokens=CAP, sampling=BLOG_SAMPLING, batch_size=4, think_budget=BUDGET)
        print(f"forced exit, {name}: at {[g.forced_at for g in gens]}, lengths {[len(g.tokens) for g in gens]}", flush=True)
        if any(g.forced_at != BUDGET or g.tokens[BUDGET : BUDGET + len(force_ids)] != force_ids or len(g.tokens) > CAP for g in gens):
            raise SystemExit("the forced exit went wrong")


def main() -> None:
    mx.random.seed(0)
    check_reading()
    model, tok = load_arm("base")
    prompts = [generate.chat_prompt(tok, q) for q in QUESTIONS]
    check_writing(model, tok, prompts)
    check_forced_exit(model, tok, prompts)
    print("rigel agrees with mlx-lm")


if __name__ == "__main__":
    main()
