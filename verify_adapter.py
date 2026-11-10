"""Check, inside the real model, that the rank-1 adapter behaves like the published edit.

What it does
  Runs one fixed MATH prompt (plus a short fixed continuation) through four arms in mlx:
  base, edited (published checkpoint), adapter@1.0 (unmerged LoRA), merged@1.0 (LoRA
  folded into bf16 weights). Compares next-token logits at every position against
  `edited`: max |logit diff|, mean KL divergence, and top-1 agreement. Then decodes 128
  greedy tokens per arm and reports where each first diverges from `edited`.
  Finally measures the bf16 noise floor: KL between `base` and `base` with N random
  +/-1-ulp flips in the same two matrices (a perturbation that cannot matter).

Why: delta_to_lora.py proves the weights match; this proves the model's behaviour does,
up to the floor any 1-ulp difference produces.

Run:   .venv/bin/python verify_adapter.py
Writes: runs/verify_adapter.json (numbers only). Read-only otherwise.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from harness.generate import chat_prompt
from harness.model import _get_module, load_adapter_weights, load_arm

QUESTION = "Convert the point $(0,3)$ in rectangular coordinates to polar coordinates.  Enter your answer in the form $(r,\\theta),$ where $r > 0$ and $0 \\le \\theta < 2 \\pi.$"
CONTINUATION = "Okay, so I need to convert the point (0, 3) from rectangular to polar coordinates. Let me recall the formulas: r = sqrt(x^2 + y^2) and theta = arctan(y/x)."
ARMS = ["edited", "adapter@1.0", "merged@1.0", "base"]
GREEDY_TOKENS = 128


def greedy(model, prompt: list[int], n: int) -> list[int]:
    """Plain greedy decoding without a cache (short, so simplicity beats speed)."""
    toks = list(prompt)
    for _ in range(n):
        logits = model(mx.array(toks)[None])[0, -1]
        toks.append(int(mx.argmax(logits).item()))
    return toks[len(prompt):]


def fixed_prompt(tok) -> list[int]:
    return chat_prompt(tok, QUESTION) + tok.encode(CONTINUATION, add_special_tokens=False)


def logits_of(model, prompt: list[int]) -> mx.array:
    return model(mx.array(prompt)[None])[0].astype(mx.float32)


def kl(ref_logits: mx.array, logits: mx.array) -> mx.array:
    """Per-position KL(ref || other) from raw logits."""
    ref = ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return (mx.exp(ref) * (ref - lp)).sum(-1)


def noise_floor(flips: tuple[int, ...] = (1, 60, 6000)) -> dict[str, float]:
    """Mean KL(base || base with `n` random +/-1-ulp flips per edited matrix)."""
    model, tok = load_arm("base")
    prompt = fixed_prompt(tok)
    ref = logits_of(model, prompt)
    mods = [_get_module(model, path) for path in load_adapter_weights()]
    originals = [getattr(p, n).weight for p, n in mods]
    rng = np.random.default_rng(0)
    out = {}
    for n_flip in flips:
        for (p, n), w in zip(mods, originals):
            bits = np.array(w.view(mx.uint16)).reshape(-1)
            idx = rng.choice(bits.size, size=n_flip, replace=False)
            step = rng.choice(np.array([1, 0xFFFF], dtype=np.uint16), size=n_flip)  # +1 / -1 in uint16
            bits[idx] = bits[idx] + step
            getattr(p, n).weight = mx.array(bits.reshape(w.shape)).view(mx.bfloat16)
        out[f"{n_flip}_flips"] = float(kl(ref, logits_of(model, prompt)).mean().item())
        for (p, n), w in zip(mods, originals):
            getattr(p, n).weight = w
    print("noise floor (KL base vs base+random 1-ulp flips):", json.dumps(out), flush=True)
    return out


def main() -> None:
    results: dict = {}
    ref_logits = ref_greedy = None
    for arm in ARMS:
        model, tok = load_arm(arm)
        prompt = fixed_prompt(tok)
        logits = logits_of(model, prompt)
        g = greedy(model, prompt, GREEDY_TOKENS)
        if ref_logits is None:
            ref_logits, ref_greedy = logits, g
            results[arm] = {"positions": len(prompt), "role": "reference"}
        else:
            k = kl(ref_logits, logits)
            div = next((i for i, (a, b) in enumerate(zip(ref_greedy, g)) if a != b), None)
            results[arm] = {
                "max_abs_logit_diff": float(mx.abs(logits - ref_logits).max().item()),
                "mean_kl_vs_edited": float(k.mean().item()),
                "max_kl_vs_edited": float(k.max().item()),
                "top1_agreement": float((mx.argmax(logits, -1) == mx.argmax(ref_logits, -1)).mean().item()),
                "greedy_first_divergence": div,
                "greedy_identical_128": div is None,
            }
        print(arm, json.dumps(results[arm]), flush=True)
        del model
        gc.collect()
        mx.clear_cache()
    results["noise_floor_kl"] = noise_floor()
    Path("runs").mkdir(exist_ok=True)
    Path("runs/verify_adapter.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
