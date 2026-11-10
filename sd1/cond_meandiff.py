"""SD1 conditions without an LLM: A (mean-diff baseline), its variants, and G (controls).

What it does (all on the DISCOVERY activation cache; see PREREG-SD1.md section 3)
  A          residual stream, late segment, loop minus not_loop, all 200 traces; layer =
             max cross-validated Cohen's d over layers 0-23
  A-mlp      same on the MLP output instead of the residual stream (secondary)
  A-finished strict loop vs finished traces (secondary)
  A50        matched budget: 25 loop + 25 not_loop traces (secondary)
  G-shuffle  A's recipe on permuted loop labels (3 permutations; the first is a candidate)
  G-nuisance not_loop traces, late minus early segment (a length/position contrast)
  G-rand     uniform random unit directions: 10k draws for the chance distribution, and two
             seeded draws placed at layers 15 and 19 as gate controls
Each candidate is then scored against the answer key and saved as a rank-1 adapter.

Run:     .venv/bin/python sd1/cond_meandiff.py
Writes:  runs/sd1/cond/{A,A-mlp,A-finished,A50,G-shuffle,G-nuisance,G-rand}.json and
         adapters/sd1/<candidate>/. Read-only otherwise.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sd1 import lib  # noqa: E402
from sd1.edits import save_candidate  # noqa: E402

OUT = ROOT / "runs" / "sd1" / "cond"


def run_recipe(name: str, F: np.ndarray, a: np.ndarray, b: np.ndarray, passes: int, save: bool, extra: dict | None = None) -> dict:
    t0 = time.perf_counter()
    r = lib.recipe(F, a, b)
    per_layer = []
    for L, v in r["per_layer"].items():
        s = lib.score(L, v["d"])
        per_layer.append({"layer": L, "cv_d": v["cv_d"], "cos15": s["cos15"], "cos19": s["cos19"], "cos_gt": s["cos_gt"]})
    sc = lib.score(r["layer"], r["d"])
    res = {"condition": name, "n_a": int(len(a)), "n_b": int(len(b)), "passes": passes,
           "candidate": {"name": name, "layer": r["layer"]}, "score": sc,
           "right_layer_cos_at_15": lib.score(15, r["per_layer"][15]["d"])["cos15"],
           "right_layer_cos_at_19": lib.score(19, r["per_layer"][19]["d"])["cos19"],
           "best_of_layers_cos_gt": max(p["cos_gt"] for p in per_layer),
           "per_layer": per_layer, "wall_s": round(time.perf_counter() - t0, 2)} | (extra or {})
    if save:
        save_candidate(name, r["layer"], r["d"], lib.base_down_proj(r["layer"]),
                       {"condition": name, "score": sc})
    print(f"{name:12s} layer {r['layer']:2d}  cos15 {sc['cos15']:.3f} cos19 {sc['cos19']:.3f}  "
          f"right-layer@15 {res['right_layer_cos_at_15']:.3f} @19 {res['right_layer_cos_at_19']:.3f}  "
          f"best-of-layers {res['best_of_layers_cos_gt']:.3f}", flush=True)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr = lib.traces()
    loop = np.array([t["loop"] for t in tr])
    finished = np.array([not t["hit_cap"] for t in tr])
    F = lib.features("resid", "late")
    a, b = lib.groups(loop)
    results = {}

    results["A"] = run_recipe("A", F, a, b, passes=len(tr), save=True)
    results["A-mlp"] = run_recipe("A-mlp", lib.features("mlpout", "late"), a, b, passes=len(tr), save=True)
    fin = np.flatnonzero(finished & ~loop)
    results["A-finished"] = run_recipe("A-finished", F, a, fin, passes=len(a) + len(fin), save=True)
    rng = np.random.default_rng(50)
    results["A50"] = run_recipe("A50", F, rng.permutation(a)[:25], rng.permutation(b)[:25], passes=50, save=True)

    shuffles = []
    for i in range(3):
        perm = np.random.default_rng(100 + i).permutation(loop)
        sa, sb = lib.groups(perm)
        shuffles.append(run_recipe(f"G-shuffle{i}", F, sa, sb, passes=len(tr), save=(i == 0)))
    results["G-shuffle"] = {"condition": "G-shuffle", "runs": shuffles, "candidate": shuffles[0]["candidate"]}

    # Nuisance: within not_loop traces, late segment minus early segment (paired by trace).
    E = lib.features("resid", "early")
    nl = np.flatnonzero(~loop)
    stacked = np.concatenate([F[nl], E[nl]])
    la, lb = np.arange(len(nl)), np.arange(len(nl), 2 * len(nl))
    results["G-nuisance"] = run_recipe("G-nuisance", stacked, la, lb, passes=len(nl), save=True)

    # Random directions: chance distribution + two seeded gate controls at the true layers.
    gt = lib.ground_truth()
    r = np.random.default_rng(0).standard_normal((10_000, 1024))
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    cg = np.maximum(np.abs(r @ gt["d15"]), np.abs(r @ gt["d19"]))
    rand = {"condition": "G-rand", "draws": 10_000, "cos_gt_mean": float(cg.mean()),
            "cos_gt_p95": float(np.quantile(cg, 0.95)), "cos_gt_max": float(cg.max()), "controls": []}
    for seed, layer in ((1, 15), (2, 19)):
        d = lib.unit(np.random.default_rng(seed).standard_normal(1024))
        name = f"G-rand-L{layer}"
        sc = lib.score(layer, d)
        save_candidate(name, layer, d, lib.base_down_proj(layer), {"condition": "G-rand", "seed": seed, "score": sc})
        rand["controls"].append({"name": name, "seed": seed, "score": sc})
        print(f"{name:12s} layer {layer:2d}  cos15 {sc['cos15']:.3f} cos19 {sc['cos19']:.3f}")
    results["G-rand"] = rand

    for k, v in results.items():
        (OUT / f"{k}.json").write_text(json.dumps(v, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
