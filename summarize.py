"""Build the Phase 0 summary table from runs/<tag>.jsonl + runs/<tag>.meta.json.

What it does
  Per arm: accuracy with a Wilson 95% interval, share of answers that hit the token cap,
  mean/median tokens, wall-clock per problem (arm wall-clock / n, batched) and mean
  per-sequence latency, aggregate tokens/s. Then paired exact McNemar tests between
  arms on the same problems, and, as a reference, the published 32k-token results
  (models/edited/eval/scores_*_math500.json, math-verify, 4 samples) on our subset.
  Loop diagnostic (crude, descriptive): an output "ends in a loop" if its last 1k, 2k
  or 4k characters zlib-compress to < 0.2 of their size (repetition compresses well;
  normal reasoning text sits around 0.3-0.45).

Run:    .venv/bin/python summarize.py
Writes: runs/summary.md and runs/summary.json. Read-only otherwise.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
import zlib
from pathlib import Path

RUNS = Path("runs")
ORDER = ["base", "edited", "adapter_s0.5", "adapter_s1.0", "adapter_s1.5",
         "base_budget6k", "edited_budget6k", "base_nothink", "edited_32k"]
PAIRS = [("edited", "base"), ("adapter_s1.0", "edited"), ("base_budget6k", "base"),
         ("edited", "base_budget6k"), ("edited_budget6k", "base_budget6k"), ("edited_budget6k", "edited"),
         ("adapter_s1.5", "edited"), ("adapter_s0.5", "edited"), ("base_nothink", "base"),
         ("edited_32k", "edited"), ("edited_32k", "base_budget6k"), ("edited_32k", "base_nothink")]
Z = 1.959964


def wilson(k: int, n: int) -> tuple[float, float]:
    p = k / n
    denom = 1 + Z**2 / n
    centre = (p + Z**2 / (2 * n)) / denom
    half = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def ends_in_loop(text: str) -> bool:
    ratios = [len(zlib.compress(t, 9)) / len(t) for n in (1000, 2000, 4000) if (t := text[-n:].encode())]
    return bool(ratios) and min(ratios) < 0.2


def loop_flags(tag: str) -> dict[str, bool]:
    with gzip.open(RUNS / f"{tag}.text.jsonl.gz", "rt") as f:
        return {(d := json.loads(line))["unique_id"]: ends_in_loop(d["text"]) for line in f}


def load(tag: str) -> tuple[list[dict], dict] | None:
    f, m = RUNS / f"{tag}.jsonl", RUNS / f"{tag}.meta.json"
    if not f.exists() or not m.exists():
        return None
    return [json.loads(line) for line in f.open()], json.loads(m.read_text())


def main() -> None:
    arms = {t: v for t in ORDER if (v := load(t))}
    if not arms:
        raise SystemExit("no runs found")
    rows = []
    for tag, (recs, meta) in arms.items():
        n, k = len(recs), sum(r["correct"] for r in recs)
        lo, hi = wilson(k, n)
        toks = [r["tokens"] for r in recs]
        finished = [r for r in recs if not r["hit_cap"]]
        loops = loop_flags(tag)
        rows.append({
            "tag": tag, "n": n, "correct": k, "acc": k / n, "ci_lo": lo, "ci_hi": hi,
            "hit_cap": sum(r["hit_cap"] for r in recs) / n,
            "ends_in_loop": sum(loops[r["unique_id"]] for r in recs) / n,
            "forced": sum(r["forced_at"] is not None for r in recs) / n,
            "acc_if_finished": (sum(r["correct"] for r in finished) / len(finished)) if finished else None,
            "mean_tokens": statistics.mean(toks), "median_tokens": statistics.median(toks),
            "s_per_problem": meta["wall_s"] / n,
            "mean_latency_s": statistics.mean(r["latency_s"] for r in recs),
            "agg_tok_s": meta["agg_tok_s"], "batch": meta["batch"], "wall_min": meta["wall_s"] / 60,
            "cap": meta["max_tokens"],
        })

    pairs = []
    for a, b in PAIRS:
        if a not in arms or b not in arms:
            continue
        ca = {r["unique_id"]: r["correct"] for r in arms[a][0]}
        cb = {r["unique_id"]: r["correct"] for r in arms[b][0]}
        if set(ca) != set(cb):
            raise SystemExit(f"{a} and {b} were run on different problems")
        only_a = sum(ca[u] and not cb[u] for u in ca)
        only_b = sum(cb[u] and not ca[u] for u in ca)
        pairs.append({"a": a, "b": b, "only_a": only_a, "only_b": only_b,
                      "diff_pp": 100 * (only_a - only_b) / len(ca), "p_mcnemar": mcnemar_exact(only_a, only_b)})

    # Published 32k-token reference on the same subset (edited: 500 problems x 4 samples).
    ref = {}
    ids = json.loads((RUNS / "subset_ids.json").read_text())["unique_ids"]
    for name in ("edited", "base"):
        f = Path(f"models/edited/eval/scores_{name}_math500.json")
        if f.exists():
            per = {p["id"]: p["correct"] for p in json.loads(f.read_text())["per_problem"]}
            hit = [per[u] for u in ids if u in per]
            if hit:
                flat = [c for s in hit for c in s]
                ref[name] = {"problems_covered": len(hit), "samples": len(flat), "acc": sum(flat) / len(flat)}

    lines = ["| Arm | Cap | n | Accuracy | Wilson 95% CI | Hit cap | Ends in loop | Forced </think> | Acc. if finished | Mean tokens | Median tokens | s/problem (batched) | Mean latency s | Agg. tok/s | Batch |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        fin = f"{r['acc_if_finished']:.1%}" if r["acc_if_finished"] is not None else "n/a"
        lines.append(f"| {r['tag']} | {r['cap']:,} | {r['n']} | {r['acc']:.1%} ({r['correct']}) | {r['ci_lo']:.1%} to {r['ci_hi']:.1%} | "
                     f"{r['hit_cap']:.0%} | {r['ends_in_loop']:.0%} | {r['forced']:.0%} | {fin} | {r['mean_tokens']:,.0f} | {r['median_tokens']:,.0f} | "
                     f"{r['s_per_problem']:.1f} | {r['mean_latency_s']:.0f} | {r['agg_tok_s']:,.0f} | {r['batch']} |")
    lines += ["", "| Paired comparison (same problems) | A right, B wrong | A wrong, B right | A minus B (pp) | exact McNemar p |",
              "|---|---|---|---|---|"]
    for p in pairs:
        lines.append(f"| {p['a']} vs {p['b']} | {p['only_a']} | {p['only_b']} | {p['diff_pp']:+.0f} | {p['p_mcnemar']:.3g} |")
    if ref:
        lines += ["", "| Published reference (32,768-token cap, math-verify, 4 samples/problem) on this subset | Problems | Samples | Accuracy |",
                  "|---|---|---|---|"]
        for name, v in ref.items():
            lines.append(f"| {name} | {v['problems_covered']} | {v['samples']} | {v['acc']:.1%} |")
    (RUNS / "summary.md").write_text("\n".join(lines) + "\n")
    (RUNS / "summary.json").write_text(json.dumps({"arms": rows, "pairs": pairs, "published_32k_reference": ref}, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
