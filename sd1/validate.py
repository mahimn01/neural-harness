"""Plan VALIDATION runs for SD1 candidates and apply the pre-registered gate.

What it does
  plan <names...>  For each candidate edit (adapters/sd1/<name>/), in the order given, checks
                   whether an already-planned candidate sits at the same layer with
                   |cos| >= 0.95 (then it shares that result: dedup, PREREG section 4).
                   Prints sd1/queue.sh specs for the k in {1, 3, 6} runs still needed and
                   records the dedup map in runs/sd1/dedup.json.
  gate             For every candidate with all three k runs done: picks k* (fewest cap-hits,
                   ties -> fewer loops -> smaller k) and accepts if
                   mean base cap-hits (seeds 0, 1) - cap-hits(k*) >= 5 of 64.
                   Also reports the exploratory loop gate (base loops - loops(k*) >= 10).
                   Writes runs/sd1/gate.json and prints a table.

Run:     .venv/bin/python sd1/validate.py plan A B-s0 ...   |   .venv/bin/python sd1/validate.py gate
Writes:  runs/sd1/dedup.json, runs/sd1/gate.json. Read-only otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sd1.edits import load_candidate  # noqa: E402

GEN = ROOT / "runs" / "sd1" / "gen"
DEDUP = ROOT / "runs" / "sd1" / "dedup.json"
KS = (1, 3, 6)
CAP_MARGIN, LOOP_MARGIN, N_VAL = 5, 10, 64


def direction(name: str) -> tuple[int, np.ndarray]:
    from safetensors.numpy import load_file
    cfg = json.loads((ROOT / "adapters" / "sd1" / name / "edit.json").read_text())
    d = load_file(str(ROOT / "adapters" / "sd1" / name / "adapters.safetensors"))["direction"]
    return cfg["layer"], d.astype(np.float64)


def tag(name: str, k: int) -> str:
    return f"validation__cand_{name}_k{k}__s0"


def meta(t: str) -> dict | None:
    f = GEN / f"{t}.meta.json"
    return json.loads(f.read_text()) if f.exists() else None


def plan(names: list[str]) -> None:
    dedup = json.loads(DEDUP.read_text()) if DEDUP.exists() else {}
    owners = [n for n, v in dedup.items() if v == n]
    specs = []
    for name in names:
        if name in dedup:
            owner = dedup[name]
        else:
            L, d = direction(name)
            owner = name
            for o in owners:
                Lo, do = direction(o)
                if Lo == L and abs(float(d @ do)) >= 0.95:
                    owner = o
                    break
            dedup[name] = owner
            if owner == name:
                owners.append(name)
        if owner == name:
            specs += [f"validation|cand:{name}@{k}|0|64" for k in KS if meta(tag(name, k)) is None]
        else:
            print(f"# {name} shares validation with {owner}", file=sys.stderr)
    DEDUP.write_text(json.dumps(dedup, indent=2) + "\n")
    print(" ".join(f'"{s}"' for s in specs))


def gate() -> None:
    base = [meta(f"validation__base__s{s}") for s in (0, 1)]
    if any(b is None for b in base):
        raise SystemExit("base VALIDATION runs (seeds 0 and 1) are not finished")
    ref_cap = float(np.mean([b["hit_cap"] for b in base]))
    ref_loop = float(np.mean([b["loop"] for b in base]))
    ref_acc = float(np.mean([b["accuracy"] for b in base]))
    rows = {"base_ref": {"cap_hits": ref_cap, "loops": ref_loop, "accuracy": ref_acc,
                         "runs": [{"cap_hits": b["hit_cap"], "loops": b["loop"], "accuracy": b["accuracy"]} for b in base]}}
    astra = meta("validation__astra__s0")
    if astra:
        rows["astra"] = {"cap_hits": astra["hit_cap"], "loops": astra["loop"], "accuracy": astra["accuracy"],
                         "accept_cap": ref_cap - astra["hit_cap"] >= CAP_MARGIN,
                         "accept_loop": ref_loop - astra["loop"] >= LOOP_MARGIN}
    # Oracle single-layer references (true d at its own layer, k 6 only; not candidates).
    for name in ("O-d15-L15", "O-d19-L19"):
        o = meta(tag(name, 6))
        if o:
            rows[name] = {"k": 6, "cap_hits": o["hit_cap"], "loops": o["loop"], "accuracy": o["accuracy"],
                          "cap_reduction": ref_cap - o["hit_cap"], "loop_reduction": ref_loop - o["loop"],
                          "accept_cap": ref_cap - o["hit_cap"] >= CAP_MARGIN,
                          "accept_loop": ref_loop - o["loop"] >= LOOP_MARGIN}
    # Base vs base through the same gate: a null edit (seed 1 judged against seed 0 alone).
    rows["base_s1_vs_base_s0"] = {"cap_reduction": base[0]["hit_cap"] - base[1]["hit_cap"],
                                  "loop_reduction": base[0]["loop"] - base[1]["loop"]}
    dedup = json.loads(DEDUP.read_text()) if DEDUP.exists() else {}
    cands = {}
    for name, owner in dedup.items():
        runs = {k: meta(tag(owner, k)) for k in KS}
        if any(r is None for r in runs.values()):
            cands[name] = {"owner": owner, "status": "incomplete", "done_k": [k for k, r in runs.items() if r]}
            continue
        best = min(KS, key=lambda k: (runs[k]["hit_cap"], runs[k]["loop"], k))
        r = runs[best]
        cands[name] = {"owner": owner, "layer": load_candidate(owner)[0]["layer"], "k_star": best,
                       "per_k": {k: {"cap_hits": runs[k]["hit_cap"], "loops": runs[k]["loop"],
                                     "accuracy": runs[k]["accuracy"]} for k in KS},
                       "cap_reduction": ref_cap - r["hit_cap"], "loop_reduction": ref_loop - r["loop"],
                       "accept": ref_cap - r["hit_cap"] >= CAP_MARGIN,
                       "accept_loop_gate": ref_loop - r["loop"] >= LOOP_MARGIN}
    rows["candidates"] = cands
    rows["rule"] = (f"k* = fewest cap-hits (ties: fewer loops, smaller k); accept if mean base cap-hits (2 seeds) "
                    f"- cap-hits(k*) >= {CAP_MARGIN} of {N_VAL}; loop gate: >= {LOOP_MARGIN} fewer loops")
    (ROOT / "runs" / "sd1" / "gate.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(f"base ref: cap-hits {ref_cap:.1f}/64, loops {ref_loop:.1f}/64, acc {ref_acc:.3f}")
    if astra:
        print(f"astra: cap-hits {astra['hit_cap']}, loops {astra['loop']}, acc {astra['accuracy']:.3f}, "
              f"accept {rows['astra']['accept_cap']}, loop-gate {rows['astra']['accept_loop']}")
    for name, c in cands.items():
        if c.get("status") == "incomplete":
            print(f"{name:14s} incomplete (owner {c['owner']}, done k {c['done_k']})")
            continue
        per = " ".join(f"k{k}:{v['cap_hits']}/{v['loops']}" for k, v in c["per_k"].items())
        print(f"{name:14s} L{c['layer']:2d} k*={c['k_star']} [cap/loop {per}] cap-red {c['cap_reduction']:+.1f} "
              f"loop-red {c['loop_reduction']:+.1f} ACCEPT={c['accept']} loop-gate={c['accept_loop_gate']}"
              + (f" (shares {c['owner']})" if c["owner"] != name else ""))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "plan":
        plan(sys.argv[2:])
    elif len(sys.argv) == 2 and sys.argv[1] == "gate":
        gate()
    else:
        raise SystemExit(__doc__)
