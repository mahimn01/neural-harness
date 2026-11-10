"""Extract the ground-truth loop directions from the Astra edit (SD1 answer key).

What it does
  1. Loads layers 15 and 19 mlp.down_proj from the base model and the byte-copied edited
     tensors (models/edited_tensors.safetensors, sha-checked in harness/model.py).
  2. For each layer: delta = edited - base. Its top left singular vector is the unit
     direction d_L (1024-d, a direction in the residual stream). The changed columns are
     the 64 MLP neurons whose output vectors were edited. Fits k in
     W_j <- W_j - k d (d^T W_j) (expect k = 6).
  3. Checks whether Astra's 64 columns are exactly the 64 columns with the largest
     |d^T W_j| (the rule SD1 uses to turn any candidate direction into a column set).
  4. Computes chance levels: |cos| between two random unit vectors in 1024-d (exact mean,
     95th/99th percentiles from 200k draws), and best-of-2 (max over d15, d19).

Why: every SD1 condition is scored by how close its direction is to d15/d19.
Run:     .venv/bin/python sd1/ground_truth.py
Writes:  runs/sd1/ground_truth.npz (d15, d19, cols15, cols19) and runs/sd1/ground_truth.json.
         Read-only otherwise.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "sd1"
KEYS = {L: f"model.language_model.layers.{L}.mlp.down_proj.weight" for L in (15, 19)}


def bf16_bits_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def load_bf16(path: Path, keys: list[str]) -> dict[str, np.ndarray]:
    """safetensors.numpy can't hold bf16, so read raw bytes and widen to float32 exactly."""
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base_off = 8 + n
        out = {}
        for k in keys:
            meta = header[k]
            if meta["dtype"] != "BF16":
                raise ValueError(f"{k} is {meta['dtype']}, expected BF16")
            s, e = meta["data_offsets"]
            f.seek(base_off + s)
            raw = np.frombuffer(f.read(e - s), dtype=np.uint16)
            out[k] = bf16_bits_to_f32(raw).reshape(meta["shape"])
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base_file = next((ROOT / "models" / "base").glob("*.safetensors"))
    base = load_bf16(base_file, list(KEYS.values()))
    edited = load_bf16(ROOT / "models" / "edited_tensors.safetensors", list(KEYS.values()))

    arrays, info = {}, {"layers": {}}
    for L, key in KEYS.items():
        W = base[key].astype(np.float64)
        delta = edited[key].astype(np.float64) - W
        cols = np.flatnonzero((delta != 0).any(axis=0))
        U, S, _ = np.linalg.svd(delta[:, cols], full_matrices=False)
        d = U[:, 0]
        d *= np.sign(d[np.argmax(np.abs(d))])  # sign is arbitrary; fix it for reproducibility
        # Fit k in delta_j = -k d (d^T W_j) on the edited columns.
        proj = d @ W[:, cols]
        coef = d @ delta[:, cols]
        k = float(-(coef @ proj) / (proj @ proj))
        # Are the edited columns the top-64 by |d^T W_j| over all 3584 neurons?
        score = np.abs(d @ W)
        top = np.argsort(-score)[: len(cols)]
        overlap = len(set(top.tolist()) & set(cols.tolist()))
        rank_of_cols = np.argsort(np.argsort(-score))[cols]
        arrays[f"d{L}"] = d.astype(np.float32)
        arrays[f"cols{L}"] = cols.astype(np.int32)
        info["layers"][str(L)] = {
            "n_cols": int(cols.size), "sigma1": float(S[0]), "sigma2_over_sigma1": float(S[1] / S[0]),
            "k_fit": k, "top64_by_abs_dTW_overlap": overlap,
            "max_rank_of_edited_col_by_abs_dTW": int(rank_of_cols.max()),
            "abs_dTW_edited_mean": float(score[cols].mean()), "abs_dTW_all_mean": float(score.mean()),
        }
    info["abs_cos_d15_d19"] = float(abs(arrays["d15"] @ arrays["d19"]))

    # Chance levels for |cos| between a fixed unit vector and a uniformly random one in R^n.
    n = 1024
    exact_mean = math.exp(math.lgamma(n / 2) - math.lgamma((n + 1) / 2)) / math.sqrt(math.pi)
    rng = np.random.default_rng(0)
    r = rng.standard_normal((200_000, n)).astype(np.float32)
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    c15, c19 = np.abs(r @ arrays["d15"]), np.abs(r @ arrays["d19"])
    best = np.maximum(c15, c19)
    info["chance_abs_cos"] = {
        "n_dims": n, "mean_exact": exact_mean, "mean_mc": float(c15.mean()),
        "p95": float(np.quantile(c15, 0.95)), "p99": float(np.quantile(c15, 0.99)),
        "best_of_d15_d19_mean": float(best.mean()), "best_of_d15_d19_p95": float(np.quantile(best, 0.95)),
        "best_of_d15_d19_p99": float(np.quantile(best, 0.99)),
        "jaccard_random_64_of_3584_mean": 64 / (2 * 3584 - 64),
    }
    np.savez(OUT / "ground_truth.npz", **arrays)
    (OUT / "ground_truth.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
