"""Cache the base model's internal activations on every DISCOVERY trace (SD1).

What it does
  1. Collects the base model's own MATH-500 traces at the 8,192 cap for the DISCOVERY
     problems: Phase 0's pilot run (runs/base.*, text re-tokenised) and the SD1 extra run
     (runs/sd1/gen/discovery_extra__base__s0.*, exact token ids).
  2. Labels each trace: loop (Phase 0 zlib detector on the last 1k/2k/4k characters),
     hit_cap, finished, and loop onset = first token where a 512-token window compresses
     to < 0.2 (scanned in 128-token steps).
  3. Runs ONE forward pass per trace (prompt + generated tokens, 512-token chunks with a
     KV cache) and records, for all 24 layers:
       resid[n, l, w]   mean residual stream after layer l over 128-token window w of the
                        generated tokens (64 windows = 8,192 tokens)
       mlpout[n, l, w]  mean MLP output of layer l (what down_proj writes) over window w
       hid[n, l, s]     mean MLP neuron activation (down_proj input, 3,584 neurons) over
                        segment s = early (first 1,024 generated tokens), late (last 1,024),
                        preloop (the 1,024 tokens before loop onset; empty if no onset)
  The forward pass re-implements Qwen3_5TextModel.__call__ layer by layer; --check
  confirms it reproduces the model's logits.

Run:     .venv/bin/python sd1/acts.py [--check]
Writes:  runs/sd1/acts/{resid,mlpout}.npy (float16), hid.npy (float16), counts.npy,
         traces.json (gitignored, ~1.4 GB). Read-only otherwise.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import zlib
from pathlib import Path

import mlx.core as mx
import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mlx_lm.models.base import create_attention_mask, create_ssm_mask  # noqa: E402
from mlx_lm.models.qwen3_next import swiglu  # noqa: E402

from harness.generate import chat_prompt  # noqa: E402
from harness.model import load_arm  # noqa: E402
from summarize import ends_in_loop  # noqa: E402

ACTS = ROOT / "runs" / "sd1" / "acts"
N_LAYERS, D, H = 24, 1024, 3584
WIN, N_WIN = 128, 64
SEG = 1024
CHUNK = 512


def ratio(s: str) -> float:
    b = s.encode()
    return len(zlib.compress(b, 9)) / max(1, len(b))


def loop_onset(tok, gen: list[int]) -> int | None:
    """First generated-token index where a 512-token window is repetitive (zlib ratio < 0.2)."""
    for t in range(512, len(gen) + 1, 128):
        if ratio(tok.decode(gen[t - 512:t])) < 0.2:
            return t - 512
    return None


def discovery_traces(tok) -> list[dict]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_id = {ds[i]["unique_id"]: ds[i] for i in range(len(ds))}
    out = []
    # Phase 0 pilot traces: only text was saved, so re-tokenise it.
    recs = {json.loads(l)["unique_id"]: json.loads(l) for l in open(ROOT / "runs" / "base.jsonl")}
    for line in gzip.open(ROOT / "runs" / "base.text.jsonl.gz", "rt"):
        d = json.loads(line)
        r = recs[d["unique_id"]]
        out.append({"uid": d["unique_id"], "source": "pilot", "text": d["text"],
                    "prompt": chat_prompt(tok, by_id[d["unique_id"]]["problem"]),
                    "gen": tok.encode(d["text"], add_special_tokens=False),
                    "hit_cap": r["hit_cap"], "correct": r["correct"]})
    gen_dir = ROOT / "runs" / "sd1" / "gen"
    recs = {json.loads(l)["unique_id"]: json.loads(l) for l in open(gen_dir / "discovery_extra__base__s0.jsonl")}
    for line in gzip.open(gen_dir / "discovery_extra__base__s0.text.jsonl.gz", "rt"):
        d = json.loads(line)
        r = recs[d["unique_id"]]
        out.append({"uid": d["unique_id"], "source": "extra", "text": d["text"], "prompt": d["prompt"],
                    "gen": d["tokens"], "hit_cap": r["hit_cap"], "correct": r["correct"]})
    for t in out:
        p = by_id[t["uid"]]
        t["level"], t["subject"] = p["level"], p["subject"]
        t["gen"] = t["gen"][:N_WIN * WIN]
        t["loop"] = ends_in_loop(t["text"])
        t["onset"] = loop_onset(tok, t["gen"])
    return out


def layer_forward(layer, h, mask, c):
    """One decoder layer, identical to DecoderLayer.__call__, also returning MLP output and neuron activations."""
    xn = layer.input_layernorm(h)
    r = layer.linear_attn(xn, mask, c) if layer.is_linear else layer.self_attn(xn, mask, c)
    hh = h + r
    hid = swiglu(*(lambda z: (layer.mlp.gate_proj(z), layer.mlp.up_proj(z)))(layer.post_attention_layernorm(hh)))
    m = layer.mlp.down_proj(hid)
    return hh + m, m, hid


def capture(model, prompt: list[int], gen: list[int], onset: int | None):
    lm = model.language_model.model
    cache = model.make_cache()
    ids = prompt + gen
    P, G = len(prompt), len(gen)
    segs = [(0, min(SEG, G)), (max(0, G - SEG), G),
            (max(0, onset - SEG), onset) if onset else (0, 0)]
    resid = mx.zeros((N_LAYERS, N_WIN, D), dtype=mx.float32)
    mlpo = mx.zeros((N_LAYERS, N_WIN, D), dtype=mx.float32)
    hid_s = mx.zeros((N_LAYERS, 3, H), dtype=mx.float32)
    counts = np.zeros(N_WIN, dtype=np.int32)
    seg_counts = np.array([b - a for a, b in segs], dtype=np.int32)
    for s in range(0, len(ids), CHUNK):
        chunk = ids[s:s + CHUNK]
        g = np.arange(s, s + len(chunk)) - P
        win = np.where(g >= 0, g // WIN, -1)
        M = np.zeros((N_WIN, len(chunk)), dtype=np.float32)
        ok = win >= 0
        M[win[ok], np.flatnonzero(ok)] = 1.0
        np.add.at(counts, win[ok], 1)
        S = np.stack([((g >= a) & (g < b)).astype(np.float32) for a, b in segs])
        Mx, Sx = mx.array(M), mx.array(S)
        h = lm.embed_tokens(mx.array(chunk)[None])
        fa_mask = create_attention_mask(h, cache[lm.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[lm.ssm_idx])
        rs, ms, hs = [], [], []
        for layer, c in zip(lm.layers, cache):
            h, m, hid = layer_forward(layer, h, ssm_mask if layer.is_linear else fa_mask, c)
            rs.append(Mx @ h[0].astype(mx.float32))
            ms.append(Mx @ m[0].astype(mx.float32))
            hs.append(Sx @ hid[0].astype(mx.float32))
        resid, mlpo, hid_s = resid + mx.stack(rs), mlpo + mx.stack(ms), hid_s + mx.stack(hs)
        state = [a for c in cache for a in (c.state if isinstance(c.state, (list, tuple)) else [c.state]) if a is not None]
        mx.eval(resid, mlpo, hid_s, *state)
    cw = np.maximum(counts, 1)[None, :, None]
    cs = np.maximum(seg_counts, 1)[None, :, None]
    return (np.array(resid) / cw, np.array(mlpo) / cw, np.array(hid_s) / cs, counts, seg_counts)


def check(model, tok) -> None:
    """The re-implemented forward must reproduce the model's own (chunked) logits exactly."""
    ids = tok.encode("Let x be the number of ways to choose 3 of 7 books. Then x = 35 because", add_special_tokens=False) * 30
    ref_cache = model.make_cache()
    ref = mx.concatenate([model(mx.array(ids[s:s + CHUNK])[None], cache=ref_cache)
                          for s in range(0, len(ids), CHUNK)], axis=1)
    lm = model.language_model.model
    cache = model.make_cache()
    outs = []
    for s in range(0, len(ids), CHUNK):
        h = lm.embed_tokens(mx.array(ids[s:s + CHUNK])[None])
        fa, ssm = create_attention_mask(h, cache[lm.fa_idx]), create_ssm_mask(h, cache[lm.ssm_idx])
        for layer, c in zip(lm.layers, cache):
            h, _, _ = layer_forward(layer, h, ssm if layer.is_linear else fa, c)
        outs.append(lm.embed_tokens.as_linear(lm.norm(h)))
    mine = mx.concatenate(outs, axis=1)
    diff = float(mx.abs(mine.astype(mx.float32) - ref.astype(mx.float32)).max())
    agree = float((mine.argmax(-1) == ref.argmax(-1)).mean())
    print(f"check: {len(ids)} tokens, max |logit diff| {diff:.4g}, top-1 agreement {agree:.4f}")
    if diff != 0.0:
        raise SystemExit("re-implemented forward does not match the model")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    model, tok = load_arm("base")
    mx.set_cache_limit(2 * 2**30)
    if args.check:
        check(model, tok)
        return
    ACTS.mkdir(parents=True, exist_ok=True)
    traces = discovery_traces(tok)
    n = len(traces)
    resid = np.lib.format.open_memmap(ACTS / "resid.npy", mode="w+", dtype=np.float16, shape=(n, N_LAYERS, N_WIN, D))
    mlpo = np.lib.format.open_memmap(ACTS / "mlpout.npy", mode="w+", dtype=np.float16, shape=(n, N_LAYERS, N_WIN, D))
    hid = np.lib.format.open_memmap(ACTS / "hid.npy", mode="w+", dtype=np.float16, shape=(n, N_LAYERS, 3, H))
    counts = np.zeros((n, N_WIN), dtype=np.int32)
    seg_counts = np.zeros((n, 3), dtype=np.int32)
    t0 = time.perf_counter()
    for i, t in enumerate(traces):
        r, m, hs, c, sc = capture(model, t["prompt"], t["gen"], t["onset"])
        resid[i], mlpo[i], hid[i], counts[i], seg_counts[i] = r, m, hs, c, sc
        if i % 20 == 0:
            print(f"  {i + 1}/{n} traces, {time.perf_counter() - t0:.0f}s", flush=True)
    resid.flush(); mlpo.flush(); hid.flush()
    np.save(ACTS / "counts.npy", counts)
    np.save(ACTS / "seg_counts.npy", seg_counts)
    meta = [{k: t[k] for k in ("uid", "source", "level", "subject", "loop", "hit_cap", "correct", "onset")}
            | {"n_gen": len(t["gen"]), "n_prompt": len(t["prompt"])} for t in traces]
    (ACTS / "traces.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"done: {n} traces in {time.perf_counter() - t0:.0f}s; loop {sum(t['loop'] for t in meta)}, "
          f"finished {sum(not t['hit_cap'] for t in meta)}, onset found {sum(t['onset'] is not None for t in meta)}")


if __name__ == "__main__":
    main()
