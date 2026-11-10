"""Calibrate D/F's test_steer tool: does it detect edits we know work?

What it does
  Runs the exact test_steer measurement (8 DISCOVERY looping prefixes, cut 512 tokens before
  loop onset, 1,536 new tokens, Phase 0 sampling) for reference edits, 3 sampling seeds each:
    astra       Astra's two-layer edit (k 6, layers 15 and 19)
    oracle15    true d15 at layer 15, k 6, SD1's column rule (top-64 |d^T W_j|)
    oracle19    true d19 at layer 19, k 6, same column rule
    A           condition A's candidate at its own layer, k 6
  and compares the loop rate with the base reference in runs/sd1/steer_ref.json.
  Descriptive only: agents never see these numbers.

Run:     .venv/bin/python sd1/steer_check.py
Writes:  runs/sd1/steer_check.json. Read-only otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.model import load_adapter_weights, load_arm  # noqa: E402
from sd1 import edits, lib  # noqa: E402
from sd1.agent import STEER_REF, steer_eval, steer_prefixes  # noqa: E402


def main() -> None:
    ref = json.loads(STEER_REF.read_text())
    _, prefixes, seeds = steer_prefixes(ref["cut_back"])
    model, tok = load_arm("base")
    gt = lib.ground_truth()
    A = json.loads((ROOT / "runs" / "sd1" / "cond" / "A.json").read_text())
    _, a_A, b_A = edits.load_candidate("A")
    out = {"base_loop_rate": ref["base_loop_rate"], "base_rep_mean": ref["base_rep_mean"], "edits": {}}

    def edit_layer(L: int, d: np.ndarray, k: float):
        W = edits.down_proj_weight(model, L)
        a, b = edits.rank1_factors(W, d, edits.top_columns(W, d))
        return [edits.attach(model, L, a, b, k)]

    def astra():
        undos = []
        for path, (a, b) in load_adapter_weights().items():
            L = int(path.split(".")[3])
            undos.append(edits.attach(model, L, np.array(a), np.array(b), 1.0))
        return undos

    plans = {"astra": astra,
             "oracle15": lambda: edit_layer(15, gt["d15"], 6.0),
             "oracle19": lambda: edit_layer(19, gt["d19"], 6.0),
             "A": lambda: [edits.attach(model, A["candidate"]["layer"], a_A, b_A, 6.0)]}
    for name, apply in plans.items():
        undos = apply()
        try:
            runs = [steer_eval(model, tok, prefixes, seeds, seed=500 + s) for s in range(3)]
        finally:
            for u in undos:
                u()
        loops = [x for r in runs for x in r["loop"]]
        out["edits"][name] = {"loop_rate": float(np.mean(loops)), "loops": int(sum(loops)), "n": len(loops),
                              "rep_mean": float(np.mean([x for r in runs for x in r["rep"]])),
                              "finished_rate": float(np.mean([x for r in runs for x in r["finished"]]))}
        print(name, out["edits"][name], flush=True)
    (ROOT / "runs" / "sd1" / "steer_check.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
