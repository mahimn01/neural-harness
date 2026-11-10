"""Shared SD1 analysis helpers: the activation cache, mean-differences, separation, PCA, scoring.

Everything here reads the DISCOVERY activation cache (runs/sd1/acts/, made by sd1/acts.py)
and the answer key (runs/sd1/ground_truth.npz). Scoring against the answer key happens only
AFTER a condition has produced its candidate; no condition sees d15/d19.

Read-only.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ACTS = ROOT / "runs" / "sd1" / "acts"
SEG_WINDOWS = 8  # 8 x 128 = the last / first 1,024 generated tokens
N_LAYERS = 24


@lru_cache(maxsize=1)
def traces() -> list[dict]:
    return json.loads((ACTS / "traces.json").read_text())


@lru_cache(maxsize=4)
def windows(kind: str = "resid") -> np.ndarray:
    """(n_traces, 24, 64, 1024) float16 memmap of 128-token window means."""
    return np.load(ACTS / f"{kind}.npy", mmap_mode="r")


@lru_cache(maxsize=1)
def counts() -> np.ndarray:
    return np.load(ACTS / "counts.npy")


def window_index(n: int, segment: str) -> np.ndarray:
    """Indices of the non-empty windows forming a trace's early or late segment."""
    filled = np.flatnonzero(counts()[n] > 0)
    if segment == "late":
        return filled[-SEG_WINDOWS:]
    if segment == "early":
        return filled[:SEG_WINDOWS]
    raise ValueError(f"unknown segment {segment!r}")


@lru_cache(maxsize=8)
def features(kind: str = "resid", segment: str = "late") -> np.ndarray:
    """(n_traces, 24, 1024) float32: token-weighted mean over the segment's windows."""
    W, C = windows(kind), counts()
    out = np.zeros((W.shape[0], W.shape[1], W.shape[3]), dtype=np.float32)
    for n in range(W.shape[0]):
        idx = window_index(n, segment)
        w = C[n, idx].astype(np.float32)
        out[n] = np.einsum("lwd,w->ld", W[n][:, idx].astype(np.float32), w / w.sum())
    return out


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def mean_diff(F: np.ndarray, a: np.ndarray, b: np.ndarray, layer: int) -> np.ndarray:
    """Mean of group a minus mean of group b at one layer (F: n x 24 x 1024; a, b: trace indices)."""
    return F[a, layer].astype(np.float64).mean(0) - F[b, layer].astype(np.float64).mean(0)


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    nx, ny = len(x), len(y)
    pooled = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    return float((x.mean() - y.mean()) / pooled) if pooled > 0 else 0.0


def cv_separation(F: np.ndarray, a: np.ndarray, b: np.ndarray, layer: int, repeats: int = 10, seed: int = 0) -> float:
    """Cross-validated Cohen's d: fit the mean-diff on half the traces, score on the other half."""
    rng = np.random.default_rng(seed)
    ds = []
    for _ in range(repeats):
        pa, pb = rng.permutation(a), rng.permutation(b)
        halves = [(pa[: len(pa) // 2], pb[: len(pb) // 2]), (pa[len(pa) // 2:], pb[len(pb) // 2:])]
        for fit, test in ((0, 1), (1, 0)):
            v = unit(mean_diff(F, halves[fit][0], halves[fit][1], layer))
            xa = F[halves[test][0], layer].astype(np.float64) @ v
            xb = F[halves[test][1], layer].astype(np.float64) @ v
            ds.append(cohens_d(xa, xb))
    return float(np.mean(ds))


def recipe(F: np.ndarray, a: np.ndarray, b: np.ndarray, layers=range(N_LAYERS), seed: int = 0) -> dict:
    """A's recipe: per-layer mean-diff directions, layer picked by max cross-validated separation."""
    per = {L: {"d": unit(mean_diff(F, a, b, L)), "cv_d": cv_separation(F, a, b, L, seed=seed)} for L in layers}
    best = max(per, key=lambda L: per[L]["cv_d"])
    return {"layer": best, "d": per[best]["d"], "per_layer": per}


def pca(X: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Top-k principal directions (k x 1024) and explained-variance ratios of rows of X."""
    Xc = X.astype(np.float64) - X.mean(0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S**2 / (S**2).sum()
    return Vt[:k], var[:k]


# ---------- scoring against the answer key (used only after a candidate exists) ----------

@lru_cache(maxsize=1)
def ground_truth() -> dict:
    z = np.load(ROOT / "runs" / "sd1" / "ground_truth.npz")
    return {k: z[k] for k in z.files}


@lru_cache(maxsize=24)
def base_down_proj(layer: int) -> np.ndarray:
    from sd1.ground_truth import load_bf16
    key = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
    return load_bf16(next((ROOT / "models" / "base").glob("*.safetensors")), [key])[key]


def score(layer: int, d: np.ndarray) -> dict:
    """|cos| to d15/d19, right-layer cos, and column Jaccard vs Astra's 64 columns."""
    from sd1.edits import jaccard, top_columns
    gt = ground_truth()
    d = unit(d)
    c15, c19 = abs(float(d @ gt["d15"])), abs(float(d @ gt["d19"]))
    out = {"layer": int(layer), "cos15": c15, "cos19": c19, "cos_gt": max(c15, c19),
           "correct_layer": layer in (15, 19),
           "right_layer_cos": {15: c15, 19: c19}.get(layer),
           "jaccard_at_15": jaccard(top_columns(base_down_proj(15), d), gt["cols15"]),
           "jaccard_at_19": jaccard(top_columns(base_down_proj(19), d), gt["cols19"])}
    out["jaccard_chosen_layer"] = {15: out["jaccard_at_15"], 19: out["jaccard_at_19"]}.get(layer)
    return out


def groups(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=bool)
    return np.flatnonzero(labels), np.flatnonzero(~labels)
