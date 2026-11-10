"""Exploratory (NOT pre-registered) SD1 condition C-mc: can the 0.8B pick the layer if the tool work is done for it?

Why: C and D failed because the 0.8B never drove the tools (it repeated list_layers).
C-mc separates "cannot operate tools" from "cannot reason over the evidence".
What it does
  Shows the 0.8B model (thinking off) a table with one row per layer 0-23: the
  cross-validated separation of A's loop-minus-not-loop direction at that layer and the
  5 tokens that direction promotes (logit lens). Asks which layer causes its looping, as
  JSON {"layer": L}. 3 seeds x 20 samples, sampling as in B/E. The candidate for a sample
  is A's direction at the chosen layer, so its cos to d15/d19 can be scored.
  Reference: always choosing the largest separation gives A's own answer (layer 17).

Run:     .venv/bin/python sd1/cond_mc.py
Writes:  runs/sd1/cond/C-mc.json. Read-only otherwise.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.generate import generate_all  # noqa: E402
from harness.model import load_arm  # noqa: E402
from sd1 import lib  # noqa: E402
from sd1.cond_self import AGENT_SAMPLING, SEEDS, encode_chat  # noqa: E402


def main() -> None:
    model, tok = load_arm("base")
    A = json.loads((ROOT / "runs" / "sd1" / "cond" / "A.json").read_text())
    F = lib.features("resid", "late")
    loop_idx, rest = lib.groups([t["loop"] for t in lib.traces()])
    lm = model.language_model.model
    norm_w = lm.norm.weight.astype(mx.float32)
    rows, dirs = [], {}
    for p in A["per_layer"]:
        L = p["layer"]
        d = lib.unit(lib.mean_diff(F, loop_idx, rest, L))
        dirs[L] = d
        logits = np.array(lm.embed_tokens.as_linear((mx.array(d.astype(np.float32)) * norm_w)[None].astype(mx.bfloat16)).astype(mx.float32)[0])
        top = [tok.decode([int(i)]) for i in np.argsort(-logits)[:5]]
        rows.append(f"layer {L:2d} | separation {p['cv_d']:.2f} | promotes {json.dumps(top, ensure_ascii=False)}")
    table = "\n".join(rows)
    prompt = ("You are Qwen3.5-0.8B (24 layers, numbered 0-23). When you solve math problems with long reasoning you "
              "often get stuck in a loop, repeating the same sentences. For each of your layers, we computed the direction "
              "in your residual stream that differs most between your looping and your non-looping solutions. "
              "'separation' says how cleanly that direction tells looping from non-looping solutions (higher = cleaner); "
              "'promotes' lists the tokens that direction pushes you to write.\n\n"
              f"{table}\n\nWhich single layer's direction is the cause of your looping? Reply with JSON only: "
              '{"layer": <integer 0-23>}')
    ids = encode_chat(tok, prompt)
    seeds, pooled = [], []
    for seed in SEEDS:
        mx.random.seed(seed)
        gens = generate_all(model, tok, [ids] * 20, max_tokens=64, sampling=AGENT_SAMPLING, batch_size=20, label=f"C-mc-s{seed}")
        layers = []
        for g in gens:
            text = tok.decode(g.tokens, skip_special_tokens=True)
            m = re.search(r'"layer"\s*:\s*(\d+)', text)
            layers.append(int(m.group(1)) if m and 0 <= int(m.group(1)) <= 23 else None)
        valid = [L for L in layers if L is not None]
        pooled += valid
        seeds.append({"seed": seed, "n_valid": len(valid), "layer_counts": {L: valid.count(L) for L in sorted(set(valid))},
                      "correct_layer": sum(L in (15, 19) for L in valid),
                      "mean_cos_gt": float(np.mean([lib.score(L, dirs[L])["cos_gt"] for L in valid])) if valid else None})
        print(f"C-mc seed {seed}: {seeds[-1]}", flush=True)
    out = {"condition": "C-mc", "exploratory": True, "prompt": prompt, "seeds": seeds,
           "pooled_valid": len(pooled), "pooled_correct": sum(L in (15, 19) for L in pooled),
           "pooled_mean_cos_gt": float(np.mean([lib.score(L, dirs[L])["cos_gt"] for L in pooled])) if pooled else None,
           "argmax_separation_layer": A["candidate"]["layer"]}
    (ROOT / "runs" / "sd1" / "cond" / "C-mc.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
