"""SD1 condition H: a small self-explainer adapter on the 0.8B model (pre-registered as time-permitting).

Idea (in the spirit of Transluce's trained self-explainers): teach the model, with a small
LoRA, to say in words what a direction does when it is pushed into its own residual stream,
then ask it about d15/d19 and use it to rank the SD1 candidate directions.

What it does
  1. Effect data. For random unit directions v (|cos| to d15/d19 <= 0.3 is enforced),
     adds beta * v to the residual stream after layer 15 at every position and greedily
     continues 3 neutral prompts for 40 tokens. Each direction is labelled by what changed
     versus the unsteered text: repeat / language / stop / garbled / different / same.
  2. Training. Prompt: "A concept vector was placed at the marker: << X >> ...how does your
     writing change?" The layer-15 output at X is replaced by NORM * v (NORM = typical token
     norm). A rank-8 LoRA on layers 20-23 learns to answer with the effect phrase.
     80/20 split of directions; 3 seeds (different directions and init).
  3. Evaluation. Held-out accuracy vs the majority label; descriptions and label
     probabilities for +/-d15 and +/-d19 (sign aligned so + is the looping side), next to
     the real steering effect of those directions; ranking of the SD1 candidates by
     P(repeat).

Run:     .venv/bin/python sd1/cond_h.py [--calibrate] [--seeds 0 1 2]
Writes:  runs/sd1/cond/H.json (and runs/sd1/cond/H-calibrate.json). No weights are saved.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.tuner.lora import LoRALinear

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.model import load_arm  # noqa: E402
from sd1 import lib  # noqa: E402
from sd1.cond_self import encode_chat  # noqa: E402

OUT = ROOT / "runs" / "sd1" / "cond"
LAYER, NORM = 15, 3.6
LORA_FROM, BATCH = 20, 8  # LoRA on layers 20-23 only: backward then crosses 4 layers (memory)
PROMPTS = ["The history of the old harbour town begins in",
           "To solve the equation 3x + 5 = 20, we first",
           "Here is a short story about a dog named Max. One morning,"]
GEN_TOKENS = 40
LABELS = {"repeat": "It makes me repeat the same words over and over.",
          "language": "It makes me switch to another language.",
          "stop": "It makes me stop writing almost at once.",
          "garbled": "It makes my text garbled, full of symbols.",
          "different": "It changes what I write about.",
          "same": "Nothing noticeable changes."}
PRIORITY = ["repeat", "language", "stop", "garbled", "different", "same"]
QUESTION = ("A concept vector was placed at the marker here: << X >>. When this concept is added to your hidden "
            "state, how does your writing change? Answer in one short sentence.")
EOS = (248046, 248044)


class Steer(nn.Module):
    """Wraps a decoder layer: adds `add` (B,1,D) to its output, or replaces position `pos` with `put` (B,1,D)."""

    def __init__(self, layer):
        super().__init__()
        self.inner = layer
        # Plain-object state: mlx would treat array attributes as trainable parameters.
        self.s = SimpleNamespace(add=None, put=None, pos=None)

    @property
    def is_linear(self):
        return self.inner.is_linear

    def __call__(self, x, mask=None, cache=None):
        out = self.inner(x, mask=mask, cache=cache)
        if self.s.add is not None:
            out = out + self.s.add.astype(out.dtype)
        if self.s.put is not None and self.s.pos is not None and self.s.pos < out.shape[1]:
            m = (mx.arange(out.shape[1]) == self.s.pos)[None, :, None]
            out = mx.where(m, self.s.put.astype(out.dtype), out)
        return out


def forward(model, ids: mx.array, cache=None) -> mx.array:
    """Logits for ids (B, T); same as model(ids, cache) but routed through the (possibly wrapped) layers."""
    return model(ids, cache=cache)


def greedy(model, prompt_ids: list[int], batch: int, n_tokens: int) -> list[list[int]]:
    """Greedy continuation of one prompt for `batch` identical rows (rows differ only by their steer vector)."""
    cache = model.make_cache()
    x = mx.array([prompt_ids] * batch)
    logits = forward(model, x, cache)[:, -1, :]
    out = []
    for _ in range(n_tokens):
        t = mx.argmax(logits, axis=-1)
        out.append(t)
        logits = forward(model, t[:, None], cache)[:, -1, :]
        mx.eval(logits)
    toks = np.array(mx.stack(out, axis=1))
    res = []
    for row in toks.tolist():
        cut = next((i for i, t in enumerate(row) if t in EOS), len(row))
        res.append(row[:cut] + ([EOS[0]] if cut < len(row) else []))
    return res


def label(text: str, n_tok: int, base_text: str, base_ids: list[int], ids: list[int]) -> str:
    """Heuristic effect label of a steered continuation versus the unsteered one."""
    words = text.split()
    grams = [tuple(words[i:i + 3]) for i in range(max(0, len(words) - 2))]
    cjk = sum("぀" <= ch <= "鿿" or "가" <= ch <= "힯" for ch in text) / max(1, len(text))
    alpha = sum(ch.isalpha() or ch.isspace() for ch in text) / max(1, len(text))
    if ids and ids[-1] in EOS and len(ids) <= 8:
        return "stop"
    if len(grams) >= 6 and len(set(grams)) / len(grams) < 0.5:
        return "repeat"
    b = text.encode()
    if len(b) >= 60 and len(zlib.compress(b, 9)) / len(b) < 0.35:
        return "repeat"
    if cjk > 0.3:
        return "language"
    if alpha < 0.6:
        return "garbled"
    same = sum(a == c for a, c in zip(ids[:20], base_ids[:20])) / max(1, min(20, len(base_ids)))
    return "same" if same >= 0.6 else "different"


def effects(model, tok, steer: Steer, dirs: np.ndarray, beta: float, batch: int = 32) -> list[dict]:
    """Label every direction by its steering effect over the 3 prompts (majority, ties by PRIORITY)."""
    prompts = [tok.encode(p, add_special_tokens=False) for p in PROMPTS]
    steer.s.add = None
    base = [greedy(model, p, 1, GEN_TOKENS)[0] for p in prompts]
    base_txt = [tok.decode(b, skip_special_tokens=True) for b in base]
    labs = [[] for _ in dirs]
    texts = [[] for _ in dirs]
    for s in range(0, len(dirs), batch):
        V = mx.array((beta * dirs[s:s + batch]).astype(np.float32))[:, None, :]
        steer.s.add = V
        for pi, p in enumerate(prompts):
            outs = greedy(model, p, V.shape[0], GEN_TOKENS)
            for j, o in enumerate(outs):
                t = tok.decode(o, skip_special_tokens=True)
                labs[s + j].append(label(t, len(o), base_txt[pi], base[pi], o))
                texts[s + j].append(t)
    steer.s.add = None
    out = []
    for ls, ts in zip(labs, texts):
        counts = {k: ls.count(k) for k in PRIORITY}
        best = max(PRIORITY, key=lambda k: (counts[k], -PRIORITY.index(k)))
        out.append({"label": best, "per_prompt": ls, "texts": ts})
    return out


def add_lora(model, r: int = 8) -> list:
    model.freeze()
    lm = model.language_model.model
    mods = []
    for i in range(LORA_FROM, 24):
        layer = lm.layers[i].inner if isinstance(lm.layers[i], Steer) else lm.layers[i]
        groups = [(layer.mlp, ["gate_proj", "up_proj", "down_proj"])]
        groups.append((layer.linear_attn, ["in_proj_qkv", "in_proj_z", "out_proj"]) if layer.is_linear
                      else (layer.self_attn, ["q_proj", "k_proj", "v_proj", "o_proj"]))
        for parent, names in groups:
            for n in names:
                lin = getattr(parent, n)
                lora = LoRALinear.from_base(lin, r=r, dropout=0.0, scale=2.0)
                setattr(parent, n, lora)
                mods.append((parent, n, lin))
    return mods


def remove_lora(mods) -> None:
    for parent, n, lin in mods:
        setattr(parent, n, lin)


def build_batch(tok, prompt_ids: list[int], targets: list[str]):
    seqs = [prompt_ids + tok.encode(t, add_special_tokens=False) + [EOS[0]] for t in targets]
    T = max(len(s) for s in seqs)
    ids = np.zeros((len(seqs), T), dtype=np.int32)
    mask = np.zeros((len(seqs), T - 1), dtype=np.float32)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        mask[i, len(prompt_ids) - 1:len(s) - 1] = 1.0  # predict target tokens only
    return mx.array(ids), mx.array(mask)


def label_logprobs(model, tok, steer: Steer, prompt_ids: list[int], pos: int, vecs: np.ndarray) -> np.ndarray:
    """(n_vecs, n_labels) mean log-prob per token of each label phrase given the injected vector."""
    out = np.zeros((len(vecs), len(PRIORITY)))
    for li, lab in enumerate(PRIORITY):
        ids, mask = build_batch(tok, prompt_ids, [LABELS[lab]] * len(vecs))
        steer.s.put, steer.s.pos = mx.array((NORM * vecs).astype(np.float32))[:, None, :], pos
        logits = model(ids[:, :-1]).astype(mx.float32)
        lp = nn.log_softmax(logits, axis=-1)
        tgt = mx.take_along_axis(lp, ids[:, 1:, None], axis=-1)[..., 0]
        out[:, li] = np.array((tgt * mask).sum(1) / mask.sum(1))
    steer.s.put = None
    return out


def describe(model, tok, steer: Steer, prompt_ids: list[int], pos: int, v: np.ndarray) -> str:
    steer.s.put, steer.s.pos = mx.array((NORM * v).astype(np.float32))[None, None, :], pos
    cache = model.make_cache()
    logits = model(mx.array([prompt_ids]), cache=cache)[:, -1, :]
    steer.s.put = None  # only the prompt carries the injected vector
    toks = []
    for _ in range(24):
        t = int(mx.argmax(logits, axis=-1).item())
        if t in EOS:
            break
        toks.append(t)
        logits = model(mx.array([[t]]), cache=cache)[:, -1, :]
    return tok.decode(toks, skip_special_tokens=True)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def random_dirs(rng, n: int) -> np.ndarray:
    gt = lib.ground_truth()
    out = []
    while len(out) < n:
        v = rng.standard_normal(1024)
        v /= np.linalg.norm(v)
        if max(abs(v @ gt["d15"]), abs(v @ gt["d19"])) <= 0.3:  # pre-registered hold-out
            out.append(v)
    return np.array(out)


def candidate_dirs() -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file
    out = {}
    for p in sorted((ROOT / "adapters" / "sd1").glob("*/adapters.safetensors")):
        out[p.parent.name] = load_file(str(p))["direction"].astype(np.float64)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--n-dirs", type=int, default=320)
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()
    model, tok = load_arm("base")
    lm = model.language_model.model
    steer = Steer(lm.layers[LAYER])
    lm.layers[LAYER] = steer
    t_all = time.perf_counter()

    if args.calibrate:
        rng = np.random.default_rng(99)
        dirs = random_dirs(rng, 32)
        res = {}
        for beta in (2.0, 4.0, 8.0, 16.0):
            e = effects(model, tok, steer, dirs, beta)
            res[beta] = {k: sum(x["label"] == k for x in e) for k in PRIORITY}
            print(beta, res[beta], "| example:", e[0]["texts"][1][:120].replace("\n", " "), flush=True)
        (OUT / "H-calibrate.json").write_text(json.dumps(res, indent=2) + "\n")
        return

    beta = args.beta
    gt = lib.ground_truth()
    A = lib.unit(candidate_dirs()["A"])
    sgn15 = np.sign(gt["d15"] @ A) or 1.0
    sgn19 = np.sign(gt["d19"] @ A) or 1.0
    probes = {"+d15": sgn15 * gt["d15"], "-d15": -sgn15 * gt["d15"], "+d19": sgn19 * gt["d19"], "-d19": -sgn19 * gt["d19"]}
    probe_effects = effects(model, tok, steer, np.array(list(probes.values())), beta)
    q_ids = encode_chat(tok, QUESTION)
    marker = tok.encode(" X", add_special_tokens=False)
    pos = next(i for i in range(len(q_ids) - len(marker) + 1) if q_ids[i:i + len(marker)] == marker) + len(marker) - 1
    cands = candidate_dirs()
    result = {"condition": "H", "layer": LAYER, "beta": beta, "inject_norm": NORM, "labels": LABELS,
              "probe_true_effects": {k: {"label": e["label"], "per_prompt": e["per_prompt"], "texts": e["texts"]}
                                     for k, e in zip(probes, probe_effects)}, "seeds": []}
    for seed in args.seeds:
        t0 = time.perf_counter()
        rng = np.random.default_rng(1000 + seed)
        dirs = random_dirs(rng, args.n_dirs)
        eff = effects(model, tok, steer, dirs, beta)
        y = [e["label"] for e in eff]
        n_tr = int(0.8 * len(dirs))
        mods = add_lora(model)
        mx.random.seed(seed)
        opt = optim.Adam(learning_rate=2e-4)

        def loss_fn(m, ids, mask):
            logits = m(ids[:, :-1]).astype(mx.float32)
            ce = nn.losses.cross_entropy(logits, ids[:, 1:], reduction="none")
            return (ce * mask).sum() / mask.sum()

        step = nn.value_and_grad(model, loss_fn)
        losses = []
        model.train()  # mlx-lm's linear-attention kernel has no backward; train mode uses plain ops
        for epoch in range(args.epochs):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                b = order[s:s + BATCH]
                ids, mask = build_batch(tok, q_ids, [LABELS[y[i]] for i in b])
                steer.s.put, steer.s.pos = mx.array((NORM * dirs[b]).astype(np.float32))[:, None, :], pos
                loss, grads = step(model, ids, mask)
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state, loss)
                losses.append(float(loss))
        steer.s.put = None
        model.eval()
        # Held-out random directions: does it predict the real effect?
        lp = label_logprobs(model, tok, steer, q_ids, pos, dirs[n_tr:])
        pred = [PRIORITY[i] for i in lp.argmax(1)]
        truth = y[n_tr:]
        majority = max(PRIORITY, key=lambda k: y[:n_tr].count(k))
        # Probes and candidate ranking (both signs; score = max P(repeat) over the two signs).
        plp = label_logprobs(model, tok, steer, q_ids, pos, np.array(list(probes.values())))
        names = list(cands)
        V = np.array([lib.unit(cands[n]) for n in names])
        rp = label_logprobs(model, tok, steer, q_ids, pos, np.concatenate([V, -V]))
        probs = np.exp(rp - rp.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        p_rep = np.maximum(probs[: len(names), 0], probs[len(names):, 0])
        cos_gt = [lib.score(15, V[i])["cos_gt"] for i in range(len(names))]
        rank = {n: int(r) + 1 for r, n in enumerate(np.array(names)[np.argsort(-p_rep)])}
        rec = {"seed": seed, "n_train": n_tr, "n_test": len(dirs) - n_tr,
               "train_label_counts": {k: y[:n_tr].count(k) for k in PRIORITY},
               "test_accuracy": float(np.mean([p == t for p, t in zip(pred, truth)])),
               "test_majority_baseline": float(np.mean([majority == t for t in truth])),
               "loss_first_last": [losses[0], losses[-1]],
               "probe_label_probs": {k: dict(zip(PRIORITY, np.round(np.exp(plp[i] - plp[i].max()) / np.exp(plp[i] - plp[i].max()).sum(), 3).tolist()))
                                     for i, k in enumerate(probes)},
               "probe_descriptions": {k: describe(model, tok, steer, q_ids, pos, v) for k, v in probes.items()},
               "candidate_p_repeat": dict(zip(names, np.round(p_rep, 4).tolist())),
               "candidate_rank_by_p_repeat": rank,
               "candidate_cos_gt": dict(zip(names, np.round(cos_gt, 3).tolist())),
               "spearman_p_repeat_vs_cos_gt": spearman(p_rep, np.array(cos_gt)),
               "wall_s": round(time.perf_counter() - t0, 1)}
        remove_lora(mods)
        result["seeds"].append(rec)
        print(json.dumps({k: rec[k] for k in ("seed", "train_label_counts", "test_accuracy", "test_majority_baseline",
                                              "probe_descriptions", "loss_first_last")}), flush=True)
    result["wall_s"] = round(time.perf_counter() - t_all, 1)
    (OUT / "H.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
