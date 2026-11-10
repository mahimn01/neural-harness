"""Choose the SD1 TEST arms from the VALIDATION gate, by the pre-registered rule (PREREG section 5).

What it does
  Reads runs/sd1/gate.json and prints sd1/queue.sh specs for the TEST split:
    base and Astra always;
    then, in priority order A, D, C, F, B, controls (G-*): each condition's accepted edit at
    its k* (several accepted seeds -> the one with the fewest validation cap-hits);
    if no non-control edit passed, the non-control edit with the largest validation cap-hit
    reduction (ties: loop reduction) as an exploratory, ungated arm.
  At most 8 arms. Also writes the choice and its reasons to runs/sd1/test_plan.json.

Run:     .venv/bin/python sd1/test_plan.py
Writes:  runs/sd1/test_plan.json. Read-only otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRIORITY = ["A", "D", "C", "F", "B", "G"]
BATCH = 50


def condition(name: str) -> str | None:
    for c in PRIORITY:
        if name == c or name.startswith(f"{c}-"):
            return c
    return None


def main() -> None:
    gate = json.loads((ROOT / "runs" / "sd1" / "gate.json").read_text())
    cands = {n: c for n, c in gate["candidates"].items() if c.get("status") != "incomplete" and condition(n)}
    arms = [("base", "reference"), ("astra", "reference")]
    reasons = {}
    for cond in PRIORITY:
        acc = [(n, c) for n, c in cands.items() if condition(n) == cond and c["accept"]]
        if not acc:
            continue
        n, c = min(acc, key=lambda nc: (nc[1]["per_k"][str(nc[1]["k_star"])]["cap_hits"], nc[0]))
        arm = f"cand:{c['owner']}@{c['k_star']}"
        if arm not in [a for a, _ in arms]:
            arms.append((arm, f"accepted ({cond}: {n})"))
    if not any(r.startswith("accepted") and not r.startswith("accepted (G") for _, r in arms):
        pool = [(n, c) for n, c in cands.items() if condition(n) != "G"]
        if pool:
            n, c = max(pool, key=lambda nc: (nc[1]["cap_reduction"], nc[1]["loop_reduction"]))
            arms.append((f"cand:{c['owner']}@{c['k_star']}", f"exploratory ungated (largest validation cap-hit reduction: {n})"))
    arms = arms[:8]
    reasons = [{"arm": a, "why": r} for a, r in arms]
    (ROOT / "runs" / "sd1" / "test_plan.json").write_text(json.dumps(reasons, indent=2) + "\n")
    print(" ".join(f'"test|{a}|0|{BATCH}"' for a, _ in arms))


if __name__ == "__main__":
    main()
