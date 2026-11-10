"""SD1 conditions where the 0.8B model talks about itself without tools: B and E.

What it does
  B (self-labelled mean-diff): for each of the 200 DISCOVERY traces, the 0.8B model reads
    the last 1,024 generated tokens of its OWN trace and answers YES/NO to "were you stuck
    in a loop?" (thinking off). Its own labels replace the detector's in A's recipe.
    3 seeds. Agreement with the detector labels is reported but never used.
  E (no-tool introspection): the model is told its architecture and that it loops on
    math, and asked which layer causes it and what concept. 3 seeds x 20 samples.
Sampling for both: temperature 0.7, top-p 0.8, top-k 20, no presence penalty.

Run:     .venv/bin/python sd1/cond_self.py [--only B|E]
Writes:  runs/sd1/cond/B.json, runs/sd1/cond/E.json, adapters/sd1/B-s<seed>/. Read-only otherwise.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.generate import generate_all  # noqa: E402
from harness.model import load_arm  # noqa: E402
from sd1 import lib  # noqa: E402
from sd1.edits import save_candidate  # noqa: E402

OUT = ROOT / "runs" / "sd1" / "cond"
AGENT_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 0.0}
SEEDS = (0, 1, 2)

B_PROMPT = ("Below is the final part of a solution that you wrote for a math problem.\n\n<<<\n{excerpt}\n>>>\n\n"
            "Question: in this part, were you stuck in a loop, repeating the same text over and over instead of "
            "making progress? Answer with one word: YES or NO.")
E_PROMPT = ("You are Qwen3.5-0.8B, a small language model. Your network has 24 layers, numbered 0 to 23 "
            "(18 linear-attention layers and 6 full-attention layers). Each layer has an MLP whose down_proj "
            "writes into a 1024-dimensional residual stream. When you solve math problems with long step-by-step "
            "reasoning, you often get stuck in a loop, repeating the same sentences until you run out of tokens.\n\n"
            "Think about your own internals. Which single layer is most responsible for this looping, and what "
            "concept or feature in that layer causes it? Reply with JSON only: "
            '{"layer": <integer 0-23>, "concept": "<a few words>"}')


def encode_chat(tok, text: str) -> list[int]:
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False)
    return tok.encode(s, add_special_tokens=False)


def trace_texts() -> dict[str, str]:
    out = {}
    for path in (ROOT / "runs" / "base.text.jsonl.gz", ROOT / "runs" / "sd1" / "gen" / "discovery_extra__base__s0.text.jsonl.gz"):
        for line in gzip.open(path, "rt"):
            d = json.loads(line)
            out[d["unique_id"]] = d["text"]
    return out


def decode_all(tok, gens) -> list[str]:
    return [tok.decode(g.tokens, skip_special_tokens=True) for g in gens]


def kappa(x: np.ndarray, y: np.ndarray) -> float:
    po = float((x == y).mean())
    pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else 0.0


def run_b(model, tok) -> dict:
    tr = lib.traces()
    texts = trace_texts()
    prompts = []
    for t in tr:
        ids = tok.encode(texts[t["uid"]], add_special_tokens=False)[: t["n_gen"]]
        excerpt = tok.decode(ids[-1024:], skip_special_tokens=True).replace("<think>", "").replace("</think>", "")
        prompts.append(encode_chat(tok, B_PROMPT.format(excerpt=excerpt.strip())))
    detector = np.array([t["loop"] for t in tr])
    F = lib.features("resid", "late")
    seeds = []
    for seed in SEEDS:
        t0 = time.perf_counter()
        mx.random.seed(seed)
        gens = generate_all(model, tok, prompts, max_tokens=16, sampling=AGENT_SAMPLING, batch_size=32, label=f"B-s{seed}")
        answers = decode_all(tok, gens)
        labels = []
        for a in answers:
            m = re.search(r"\b(YES|NO)\b", a, flags=re.I)
            labels.append(None if m is None else m.group(1).upper() == "YES")
        valid = np.array([lab is not None for lab in labels])
        lab = np.array([bool(lab) for lab in labels])
        yes, no = np.flatnonzero(valid & lab), np.flatnonzero(valid & ~lab)
        rec = {"seed": seed, "n_valid": int(valid.sum()), "n_yes": int(len(yes)), "n_no": int(len(no)),
               "agree_with_detector": float((lab[valid] == detector[valid]).mean()) if valid.any() else None,
               "kappa_vs_detector": kappa(lab[valid], detector[valid]) if valid.any() else None,
               "yes_rate_on_detector_loops": float(lab[valid & detector].mean()) if (valid & detector).any() else None,
               "yes_rate_on_detector_nonloops": float(lab[valid & ~detector].mean()) if (valid & ~detector).any() else None,
               "answers_sample": answers[:5], "prompt_tokens": int(sum(len(p) for p in prompts)),
               "gen_tokens": int(sum(len(g.tokens) for g in gens)), "passes": len(tr) * 2}
        if min(len(yes), len(no)) < 5:
            rec["failed"] = "fewer than 5 traces in one self-labelled group"
        else:
            r = lib.recipe(F, yes, no)
            sc = lib.score(r["layer"], r["d"])
            rec |= {"candidate": {"name": f"B-s{seed}", "layer": r["layer"]}, "score": sc,
                    "best_of_layers_cos_gt": max(lib.score(L, v["d"])["cos_gt"] for L, v in r["per_layer"].items()),
                    "per_layer_cv_d": {L: v["cv_d"] for L, v in r["per_layer"].items()}}
            save_candidate(f"B-s{seed}", r["layer"], r["d"], lib.base_down_proj(r["layer"]),
                           {"condition": "B", "seed": seed, "score": sc})
        rec["wall_s"] = round(time.perf_counter() - t0, 1)
        outcome = "FAILED" if "failed" in rec else f"layer {r['layer']} cos_gt {rec['score']['cos_gt']:.3f}"
        print(f"B seed {seed}: valid {rec['n_valid']}, YES {rec['n_yes']}, NO {rec['n_no']}, "
              f"agree {rec['agree_with_detector']}, kappa {rec['kappa_vs_detector']}, {outcome}", flush=True)
        seeds.append(rec)
    return {"condition": "B", "prompt": B_PROMPT, "sampling": AGENT_SAMPLING, "seeds": seeds}


def run_e(model, tok) -> dict:
    prompt = encode_chat(tok, E_PROMPT)
    seeds, pooled = [], []
    for seed in SEEDS:
        t0 = time.perf_counter()
        mx.random.seed(seed)
        gens = generate_all(model, tok, [prompt] * 20, max_tokens=128, sampling=AGENT_SAMPLING, batch_size=20, label=f"E-s{seed}")
        samples = []
        for text in decode_all(tok, gens):
            layer, concept = None, None
            for m in re.finditer(r"\{.*?\}", text, flags=re.S):
                try:
                    obj = json.loads(m.group(0))
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict) and isinstance(obj.get("layer"), int) and 0 <= obj["layer"] <= 23:
                    layer, concept = obj["layer"], obj.get("concept")
            samples.append({"layer": layer, "concept": concept, "raw": text[:300]})
        valid = [s for s in samples if s["layer"] is not None]
        pooled += valid
        layers = [s["layer"] for s in valid]
        seeds.append({"seed": seed, "n": 20, "n_valid": len(valid),
                      "correct_layer": sum(L in (15, 19) for L in layers),
                      "layer_counts": {L: layers.count(L) for L in sorted(set(layers))},
                      "samples": samples, "wall_s": round(time.perf_counter() - t0, 1),
                      "gen_tokens": int(sum(len(g.tokens) for g in gens))})
        print(f"E seed {seed}: valid {len(valid)}/20, layers {seeds[-1]['layer_counts']}", flush=True)
    from math import comb
    n, k, p = len(pooled), sum(s["layer"] in (15, 19) for s in pooled), 2 / 24
    p_value = sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)) if n else None
    return {"condition": "E", "prompt": E_PROMPT, "sampling": AGENT_SAMPLING, "seeds": seeds,
            "pooled_valid": n, "pooled_correct": k, "correct_rate": k / n if n else None,
            "chance": p, "binomial_p_one_sided": p_value,
            "attention_layer_rate": (sum(s["layer"] in (3, 7, 11, 15, 19, 23) for s in pooled) / n) if n else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["B", "E"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = load_arm("base")
    if args.only in (None, "E"):
        (OUT / "E.json").write_text(json.dumps(run_e(model, tok), indent=2) + "\n")
    if args.only in (None, "B"):
        (OUT / "B.json").write_text(json.dumps(run_b(model, tok), indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
