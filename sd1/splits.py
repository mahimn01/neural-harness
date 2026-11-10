"""Make the SD1 problem splits (seeded, disjoint) and record them in runs/sd1/splits.json.

What it does
  MATH-500 has 500 problems. Phase 0 used a 100-problem pilot subset
  (random.Random(0).sample(range(500), 100)); its base traces at the 8,192 cap already exist.
  The other 400 are shuffled with random.Random(SEED) and cut into:
    TEST        100 problems, disjoint from the pilot (final evaluation, touched once)
    VALIDATION   64 problems (gates edits and picks the edit scale k)
    DISCOVERY   the 100 pilot problems + the next 100 (used to diagnose; base traces only)
  The remaining 136 problems are unused.

Run:     .venv/bin/python sd1/splits.py
Writes:  runs/sd1/splits.json (refuses to overwrite a different existing split).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "sd1" / "splits.json"
SEED = 2026_11_04
N_TEST, N_VAL, N_DISC_EXTRA = 100, 64, 100


def main() -> None:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    uid = [ds[i]["unique_id"] for i in range(len(ds))]
    pilot = random.Random(0).sample(range(len(ds)), 100)
    phase0 = json.loads((ROOT / "runs" / "subset_ids.json").read_text())["unique_ids"]
    if [uid[i] for i in pilot] != phase0:
        raise SystemExit("pilot subset does not match runs/subset_ids.json")
    rest = [i for i in range(len(ds)) if i not in set(pilot)]
    random.Random(SEED).shuffle(rest)
    test = rest[:N_TEST]
    val = rest[N_TEST:N_TEST + N_VAL]
    disc_extra = rest[N_TEST + N_VAL:N_TEST + N_VAL + N_DISC_EXTRA]
    splits = {
        "dataset": "HuggingFaceH4/MATH-500", "split": "test", "seed": SEED,
        "rule": "pilot = random.Random(0).sample(range(500),100); rest shuffled with random.Random(seed): "
                "test = rest[:100], validation = rest[100:164], discovery_extra = rest[164:264]",
        "discovery_pilot": [uid[i] for i in pilot],
        "discovery_extra": [uid[i] for i in disc_extra],
        "validation": [uid[i] for i in val],
        "test": [uid[i] for i in test],
    }
    groups = ["discovery_pilot", "discovery_extra", "validation", "test"]
    all_ids = [u for g in groups for u in splits[g]]
    if len(all_ids) != len(set(all_ids)):
        raise SystemExit("splits overlap")
    if OUT.exists():
        prev = json.loads(OUT.read_text())
        if any(prev.get(g) != splits[g] for g in groups):
            raise SystemExit(f"{OUT} exists with different splits; refusing to overwrite")
        splits = prev | {g: splits[g] for g in groups}
    OUT.write_text(json.dumps(splits, indent=2) + "\n")
    levels = {g: sorted(ds[uid.index(u)]["level"] for u in splits[g]) for g in groups}
    for g in groups:
        print(g, len(splits[g]), "levels:", {lv: levels[g].count(lv) for lv in range(1, 6)})


if __name__ == "__main__":
    main()
