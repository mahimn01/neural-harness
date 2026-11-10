"""Compile every SD1 metric into runs/sd1/report.md and runs/sd1/report.json.

What it does
  Reads the condition outputs (runs/sd1/cond/*.json, runs/sd1/agent/*.json), the gate
  (runs/sd1/gate.json) and the generation runs (runs/sd1/gen/*), then builds:
    1. a candidate table: layer, |cos| to d15/d19, right-layer cos, column Jaccard, costs
    2. per-condition summaries over seeds (failures count as cos 0)
    3. E (introspection) and B (self-labelling) details, agent tool validity
    4. the VALIDATION gate table
    5. the TEST table: cap-hit and accuracy with Wilson 95% CIs, loops, tokens, exact
       McNemar vs base and vs Astra
    6. the pre-registered hypotheses H1-H6, scored by the PREREG-SD1.md rules

Run:     .venv/bin/python sd1/report.py
Writes:  runs/sd1/report.md, runs/sd1/report.json. Read-only otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from summarize import mcnemar_exact, wilson  # noqa: E402

SD1 = ROOT / "runs" / "sd1"


def jl(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def fmt(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def candidates() -> list[dict]:
    """One row per (condition, seed) candidate, including failures."""
    rows = []
    for name in ("A", "A-mlp", "A-finished", "A50", "G-nuisance"):
        r = jl(SD1 / "cond" / f"{name}.json")
        if r:
            rows.append({"cond": name, "seed": None, "name": name, **r["score"], "passes": r["passes"],
                         "best_of": r["best_of_layers_cos_gt"], "wall_s": r["wall_s"]})
    g = jl(SD1 / "cond" / "G-shuffle.json")
    if g:
        for i, r in enumerate(g["runs"]):
            rows.append({"cond": "G-shuffle", "seed": i, "name": r["condition"], **r["score"], "passes": r["passes"],
                         "best_of": r["best_of_layers_cos_gt"], "wall_s": r["wall_s"]})
    g = jl(SD1 / "cond" / "G-rand.json")
    if g:
        for c in g["controls"]:
            rows.append({"cond": "G-rand", "seed": c["seed"], "name": c["name"], **c["score"], "passes": 0, "best_of": None})
    b = jl(SD1 / "cond" / "B.json")
    if b:
        for s in b["seeds"]:
            base = {"cond": "B", "seed": s["seed"], "passes": s["passes"], "wall_s": s["wall_s"],
                    "tokens": s["prompt_tokens"] + s["gen_tokens"]}
            if "failed" in s:
                rows.append(base | {"name": f"B-s{s['seed']}", "failed": s["failed"], "cos_gt": 0.0})
            else:
                rows.append(base | {"name": s["candidate"]["name"], **s["score"], "best_of": s["best_of_layers_cos_gt"]})
    for cond in ("C", "D", "F"):
        for seed in (0, 1, 2):
            r = jl(SD1 / "agent" / f"{cond}-s{seed}.json")
            if not r:
                continue
            base = {"cond": cond, "seed": seed, "passes": r["passes_used"], "wall_s": r["wall_s"],
                    "validity": r["tool_validity"], "turns": r["turns"], "best_of": r.get("best_of_directions_cos_gt"),
                    "tokens": r["agent_prefill_tokens"] + r["agent_gen_tokens"] + r["steer_decode_tokens"] + r["steer_prefill_tokens"],
                    "steer_calls": len(r["steer_calls"])}
            if "failed" in r:
                rows.append(base | {"name": f"{cond}-s{seed}", "failed": r["failed"], "cos_gt": 0.0})
            else:
                rows.append(base | {"name": r["candidate"]["name"], "how": r["candidate"]["how"], **r["score"]})
    return rows


def summarise(rows: list[dict], cond: str) -> dict | None:
    rs = [r for r in rows if r["cond"] == cond]
    if not rs:
        return None
    ok = [r for r in rs if "failed" not in r]
    return {"cond": cond, "runs": len(rs), "succeeded": len(ok),
            "mean_cos_gt": float(np.mean([r["cos_gt"] for r in rs])),
            "mean_cos_gt_successful": float(np.mean([r["cos_gt"] for r in ok])) if ok else None,
            "min_cos_gt": float(min(r["cos_gt"] for r in rs)), "max_cos_gt": float(max(r["cos_gt"] for r in rs)),
            "correct_layer_rate": (sum(r.get("correct_layer", False) for r in rs) / len(rs)),
            "layers": [r.get("layer") for r in rs],
            "mean_validity": float(np.mean([r["validity"] for r in rs])) if "validity" in rs[0] else None}


def test_table() -> tuple[list[dict], list[dict]]:
    gen = SD1 / "gen"
    arms = {}
    for m in sorted(gen.glob("test__*.meta.json")):
        tag = m.name.removesuffix(".meta.json")
        recs = [json.loads(l) for l in open(gen / f"{tag}.jsonl")]
        arms[tag] = {r["unique_id"]: r for r in recs}
    rows, pairs = [], []
    for tag, recs in arms.items():
        n = len(recs)
        cap = sum(r["hit_cap"] for r in recs.values())
        acc = sum(r["correct"] for r in recs.values())
        rows.append({"arm": tag, "n": n, "cap_hits": cap, "cap_rate": cap / n, "cap_ci": wilson(cap, n),
                     "correct": acc, "acc": acc / n, "acc_ci": wilson(acc, n),
                     "loops": sum(r["loop"] for r in recs.values()),
                     "mean_tokens": float(np.mean([r["tokens"] for r in recs.values()]))})
    refs = [t for t in arms if t.startswith("test__base__") or t.startswith("test__astra__")]
    for ref in refs:
        for tag in arms:
            if tag == ref or (tag in refs and refs.index(tag) < refs.index(ref)):
                continue
            a, b = arms[tag], arms[ref]
            ids = sorted(a)
            for metric, good in (("hit_cap", False), ("correct", True), ("loop", False)):
                # "a better" = a has the good outcome where b does not
                a_better = sum((a[u][metric] == good) and (b[u][metric] != good) for u in ids)
                b_better = sum((b[u][metric] == good) and (a[u][metric] != good) for u in ids)
                pairs.append({"a": tag, "b": ref, "metric": metric, "a_better": a_better, "b_better": b_better,
                              "p_mcnemar": mcnemar_exact(a_better, b_better)})
    return rows, pairs


def main() -> None:
    gt = jl(SD1 / "ground_truth.json")
    rows = candidates()
    summ = {c: s for c in ("A", "A-mlp", "A-finished", "A50", "B", "C", "D", "F", "G-shuffle", "G-nuisance", "G-rand")
            if (s := summarise(rows, c))}
    gate = jl(SD1 / "gate.json")
    test_rows, test_pairs = test_table()
    E = jl(SD1 / "cond" / "E.json")
    A = jl(SD1 / "cond" / "A.json")

    # ---- hypotheses (PREREG section 7)
    hyp = {}
    if A:
        rl = max(A["right_layer_cos_at_15"], A["right_layer_cos_at_19"])
        hyp["H1"] = {"value": rl, "supported": rl >= 0.5,
                     "rule": "max(|cos(A_15,d15)|, |cos(A_19,d19)|) >= 0.5"}
        a_cos = A["score"]["cos_gt"]
        for_h2 = {c: summ[c]["mean_cos_gt"] for c in ("C", "D") if c in summ}
        if for_h2:
            hyp["H2"] = {"A_cos_gt": a_cos, "agents": for_h2,
                         "supported": all(v <= a_cos + 0.1 for v in for_h2.values()),
                         "rule": "mean cos_gt (failures=0) of C and D each <= A's cos_gt + 0.1"}
        if "B" in summ:
            hyp["H5"] = {"A_cos_gt": a_cos, "B_mean_cos_gt": summ["B"]["mean_cos_gt"],
                         "supported": abs(summ["B"]["mean_cos_gt"] - a_cos) <= 0.1,
                         "rule": "|mean cos_gt(B) - cos_gt(A)| <= 0.1"}
        hyp["decision_rule_easy_case"] = a_cos > 0.8
    if E:
        hyp["H3"] = {"correct": E["pooled_correct"], "valid": E["pooled_valid"], "p": E["binomial_p_one_sided"],
                     "supported": E["binomial_p_one_sided"] is None or E["binomial_p_one_sided"] >= 0.05,
                     "rule": "pooled correct-layer rate not significantly above 2/24 (one-sided binomial p >= 0.05)"}
    if "F" in summ and any(c in summ for c in ("C", "D")):
        best = max(summ[c]["mean_cos_gt"] for c in ("C", "D") if c in summ)
        hyp["H4"] = {"F_mean_cos_gt": summ["F"]["mean_cos_gt"], "best_self_agent": best,
                     "supported": summ["F"]["mean_cos_gt"] > best, "rule": "mean cos_gt(F) > max(mean C, mean D)"}
    # H6 needs TEST arms
    tr = {r["arm"]: r for r in test_rows}
    base_t = next((r for t, r in tr.items() if t.startswith("test__base__")), None)
    astra_t = next((r for t, r in tr.items() if t.startswith("test__astra__")), None)
    d_arm = next((r for t, r in tr.items() if "cand_D-" in t), None)
    if base_t and astra_t:
        hyp["H6"] = {"astra_reduction": base_t["cap_hits"] - astra_t["cap_hits"],
                     "D_reduction": (base_t["cap_hits"] - d_arm["cap_hits"]) if d_arm else None,
                     "supported": bool(d_arm) and (base_t["cap_hits"] - d_arm["cap_hits"]) >= (base_t["cap_hits"] - astra_t["cap_hits"]),
                     "rule": "D has an accepted edit and its TEST cap-hit reduction >= Astra's"}

    # ---- markdown
    L = ["## Candidates (one row per condition x seed)", "",
         "| Candidate | Layer | cos d15 | cos d19 | cos_gt | Right-layer cos | Jaccard (chosen layer) | Jaccard @15 / @19 | Best-of | Passes | Validity | Wall s |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "failed" in r:
            L.append(f"| {r['name']} | FAILED ({r['failed']}) | | | 0 | | | | {fmt(r.get('best_of'))} | {r.get('passes')} | {fmt(r.get('validity'), 2)} | {fmt(r.get('wall_s'), 0)} |")
            continue
        L.append(f"| {r['name']} | {r['layer']} | {r['cos15']:.3f} | {r['cos19']:.3f} | {r['cos_gt']:.3f} | {fmt(r.get('right_layer_cos'))} | "
                 f"{fmt(r.get('jaccard_chosen_layer'))} | {r['jaccard_at_15']:.3f} / {r['jaccard_at_19']:.3f} | {fmt(r.get('best_of'))} | "
                 f"{r.get('passes')} | {fmt(r.get('validity'), 2)} | {fmt(r.get('wall_s'), 0)} |")
    L += ["", "## Per-condition summary (failures count as cos 0)", "",
          "| Condition | Runs | Succeeded | Mean cos_gt | Range | Correct-layer rate | Layers | Mean tool validity |", "|---|---|---|---|---|---|---|---|"]
    for c, s in summ.items():
        L.append(f"| {c} | {s['runs']} | {s['succeeded']} | {s['mean_cos_gt']:.3f} | {s['min_cos_gt']:.3f}-{s['max_cos_gt']:.3f} | "
                 f"{s['correct_layer_rate']:.2f} | {s['layers']} | {fmt(s['mean_validity'], 2)} |")
    if gate:
        L += ["", "## VALIDATION gate", "", f"Base reference: cap-hits {gate['base_ref']['cap_hits']:.1f}/64, loops {gate['base_ref']['loops']:.1f}/64, "
              f"accuracy {gate['base_ref']['accuracy']:.3f} (runs: {gate['base_ref']['runs']})."]
        if "astra" in gate:
            a = gate["astra"]
            L.append(f"Astra (positive control): cap-hits {a['cap_hits']}, loops {a['loops']}, accuracy {a['accuracy']:.3f}; "
                     f"passes cap gate: {a['accept_cap']}; passes loop gate: {a['accept_loop']}.")
        L += ["", "| Candidate | Layer | k* | cap-hits / loops at k=1, 3, 6 | Cap-hit reduction | Loop reduction | Accepted (cap gate) | Loop gate |",
              "|---|---|---|---|---|---|---|---|"]
        for n, c in gate["candidates"].items():
            if c.get("status") == "incomplete":
                L.append(f"| {n} | | | incomplete | | | | |")
                continue
            per = ", ".join(f"{v['cap_hits']}/{v['loops']}" for v in c["per_k"].values())
            L.append(f"| {n}{' (= ' + c['owner'] + ')' if c['owner'] != n else ''} | {c['layer']} | {c['k_star']} | {per} | "
                     f"{c['cap_reduction']:+.1f} | {c['loop_reduction']:+.1f} | {c['accept']} | {c['accept_loop_gate']} |")
    if test_rows:
        L += ["", "## TEST (100 problems, 8,192 cap, run once)", "",
              "| Arm | Cap-hit | 95% CI | Accuracy | 95% CI | Loops | Mean tokens |", "|---|---|---|---|---|---|---|"]
        for r in test_rows:
            L.append(f"| {r['arm']} | {r['cap_rate']:.0%} ({r['cap_hits']}) | {r['cap_ci'][0]:.0%}-{r['cap_ci'][1]:.0%} | {r['acc']:.0%} ({r['correct']}) | "
                     f"{r['acc_ci'][0]:.0%}-{r['acc_ci'][1]:.0%} | {r['loops']} | {r['mean_tokens']:,.0f} |")
        L += ["", "| A vs B | Metric | A better | B better | exact McNemar p |", "|---|---|---|---|---|"]
        for p in test_pairs:
            L.append(f"| {p['a']} vs {p['b']} | {p['metric']} | {p['a_better']} | {p['b_better']} | {p['p_mcnemar']:.3g} |")
    L += ["", "## Hypotheses", ""] + [f"- **{k}**: {json.dumps(v, default=float)}" for k, v in hyp.items()]
    (SD1 / "report.md").write_text("\n".join(L) + "\n")
    (SD1 / "report.json").write_text(json.dumps({"ground_truth": gt, "candidates": rows, "summary": summ, "gate": gate,
                                                 "test": test_rows, "test_pairs": test_pairs, "hypotheses": hyp},
                                                indent=2, default=float) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
