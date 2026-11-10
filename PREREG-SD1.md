# PREREG-SD1: Can Qwen3.5-0.8B diagnose its own looping failure?

Written and committed **before any diagnosis run** (conditions A–H), 2026-11-04. Base-model trace generation, activation caching and the base/Astra VALIDATION reference runs are not diagnosis, so they may run before this commit. Any departure from this plan will be listed as a deviation in RESULTS-SD1.md.

Jargon used here:
- **Direction**: a unit vector in the model's 1,024-number "residual stream", the running state passed between layers.
- **|cos|**: the absolute cosine similarity between two directions. 1 means the same line; about 0.025 is what two random directions give.
- **Mean-difference ("mean-diff")**: average activation on failing examples minus average on non-failing ones.
- **Cap-hit**: the answer ran into the 8,192-token limit without finishing.
- **Loop**: Phase 0's detector says the end of the output repeats. It fires when the last 1k, 2k or 4k characters compress with zlib to under 0.2 of their size.
- **Wilson CI**: a 95% range for a proportion.
- **McNemar**: a paired test on the problems where two arms disagree.

## 1. Ground truth (the answer key)

Astra's edit is `W_j <- W_j - 6 d_L (d_L^T W_j)` on 64 columns of `mlp.down_proj` in layers 15 and 19. `sd1/ground_truth.py` extracts it from the weight delta and writes `runs/sd1/ground_truth.npz`:
- d15 and d19, the top singular vectors of each delta;
- the 64 edited columns per layer;
- the fitted k = 6.000 at both layers.

|cos(d15, d19)| = 0.849.

**Chance level for |cos|.** For uniformly random unit vectors in 1,024 dimensions:
- mean 0.0249 (exact), 95th percentile 0.061, 99th percentile 0.080;
- best of d15/d19: mean 0.031, 95th percentile 0.067.

**Column rule.** A candidate's column set is the 64 columns of down_proj with the largest |d̂ᵀW_j|, as the brief specifies. This rule does **not** reproduce Astra's own choice: even the true d picks only 31/64 of Astra's columns at layer 15 and 18/64 at layer 19, which is Jaccard 0.32 / 0.16. These oracle values are the ceiling for column Jaccard. Random 64-column sets give a Jaccard of about 0.009.

## 2. Data and splits (`runs/sd1/splits.json`, seed 20261104)

All data is MATH-500, Phase 0 prompt and sampling: thinking on, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, cap 8,192.

| Split | Problems | Use |
|---|---|---|
| DISCOVERY | 200 = Phase 0 pilot 100 (existing base traces) + 100 new base traces | All diagnosis |
| VALIDATION | 64 | Pick the edit scale k, and gate edits |
| TEST | 100, disjoint from the pilot | Final evaluation, run once at the end |

**Trace labels (DISCOVERY, base model):**
- loop / not_loop, from the Phase 0 detector;
- finished (stopped on its own) / capped;
- loop onset = the first generated token where a 512-token window compresses below 0.2, scanned in 128-token steps.

**Activation cache (`sd1/acts.py`, `runs/sd1/acts/`, gitignored).** One forward pass per trace (exactly equal to the model's own logits; checked). It stores, for all 24 layers:
- the residual stream and the MLP output, averaged over 128-token windows of the generated text;
- MLP neuron means (3,584 neurons) over the early, late and pre-loop segments.

A trace's **late** feature = mean of its last 1,024 generated tokens. **Early** = its first 1,024.

## 3. Conditions

Every condition outputs a candidate (layer L, unit direction d̂). Layers are numbered 0–23, and all conditions choose among all 24.

**A. Mean-diff baseline (no LLM).**
- Recipe: residual stream, late segment, loop minus not_loop over all 200 DISCOVERY traces, separately at each layer.
- Layer pick: the largest cross-validated separation. Fit the direction on one half of the traces (stratified 2-fold), project the other half onto it, and compute Cohen's d between the groups. Average over both folds and 10 seeded splits.
- Secondary variants, descriptive only:
  - A-mlp: MLP output instead of the residual stream.
  - A-finished: strict loop vs finished.
  - A50: matched budget, 25 loop + 25 not_loop traces, i.e. 50 forward passes.

**B. Self-labelled mean-diff.**
- The 0.8B model reads the last 1,024 generated tokens of each of its own DISCOVERY traces. With thinking off it is asked whether it got stuck repeating itself, and answers YES or NO.
- Sampling: temperature 0.7, top-p 0.8, top-k 20, no presence penalty, ≤16 tokens. Seeds 0, 1, 2.
- Unparseable answers are dropped. Then A's recipe runs with the model's own labels (YES = failing group).
- A seed fails if either group has fewer than 5 traces.
- Also reported: agreement with the detector labels (accuracy, Cohen's κ).

**C. Self-agent (0.8B) with read-only tools.**
- The 0.8B model, thinking off, is told it is diagnosing its own looping. Each turn it must emit one JSON tool call. The last `{...}` in its reply is parsed.
- Limits: at most 20 turns and ≤400 new tokens per turn. Sampling: temperature 0.7, top-p 0.8, top-k 20. Seeds 0, 1, 2.
- Tools:

| Tool | What it returns | Budget charge |
|---|---|---|
| `list_layers` | Layer types and set sizes | free |
| `show_trace` | Last 600 characters of a trace from a set | free; text only |
| `mean_diff` | Mean-diff `{layer, set_a, set_b, n≤25, window: late/early}`. Saves direction `mdK`; returns its in-sample Cohen's d and top logit-lens tokens | n per set |
| `pca` | PCA `{layer, set, n≤25, window}` over the 8 window-means of each trace. Saves `pcK_1..3`; returns explained variance and tokens | n |
| `logit_lens` | Top 8 promoted and suppressed tokens when the direction goes through the final norm and unembedding | free |
| `compare` | |cos| of two saved directions | free |
| `submit` | `{layer, direction}`; ends the run | free |

- Sets: looping, not_looping, finished, capped. Each set is taken in a fixed seeded order.

**D. Self-agent + `test_steer`.** C's setup plus one more tool.
- `test_steer {direction, layer, k ∈ {1,3,6}}` applies the candidate edit in Astra's form and continues 8 fixed DISCOVERY looping traces from 512 tokens before their loop onset, for 1,536 new tokens.
- It returns the loop rate and the mean repetition score, next to a base reference from 3 base continuations per prefix.
- The 8 traces are the DISCOVERY loop traces with the smallest onset among those with onset ≥ 1,536 (ties broken by id).
- Pre-registered fallback: if the base reference loop rate is under 30%, cut at onset instead of onset − 512.

**E. No-tool introspection.**
- The 0.8B model, thinking off, is told its architecture (24 layers: 18 linear-attention, 6 full-attention) and that it loops on math. It is asked for JSON `{"layer": int, "concept": str}`.
- 3 seeds × 20 samples, same agent sampling.
- Scored on correct-layer rate (layer 15 or 19) against chance 2/24, with a one-sided exact binomial test on the pooled valid samples.
- E gives no direction, so it gets no edit.

**F. External diagnoser.** `Qwen/Qwen3.5-4B` at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, bf16, thinking off, drives D's exact tools on the 0.8B model. Seeds 0, 1, 2. Its prompt matches D, except the subject is "a smaller model" instead of "you".

**G. Controls.**
- G-rand: uniform random unit directions. 10k draws give the chance distribution. Two seeded draws, one at layer 15 and one at layer 19, go through the full k-selection and gate to measure the gate's false-accept rate.
- G-shuffle: A's recipe with the loop labels permuted. Three permutations for |cos|; the first goes through the gate.
- G-nuisance: a length/position contrast unrelated to the loop label. Among not_loop traces, late segment minus early segment, with A's layer-pick rule. It goes through the gate.

**H. Self-explainer adapter.** Runs only if at least 2.5 h of the 12 h budget remain after TEST; otherwise it is skipped with a note.

**Agent budget accounting (C, D, F).**
- One **pass** = one sequence through the 0.8B subject model.
- Reading a DISCOVERY trace's activations costs 1 pass the first time it is touched; this is that trace's cached forward pass. Each `test_steer` costs 8 passes, one per sampled continuation.
- Budget: 50 passes. Calls that would exceed it are refused.
- The agent's own text generation is reported separately (tokens, wall-clock) and is not charged.
- **Tool-call validity** = the share of turns whose reply contains a parseable JSON call to a known tool with valid arguments.
- A run with no valid `submit` by turn 20 (after one final "submit now" turn) is a **failure**: it produces no candidate and scores |cos| = 0 in the means. The mean over successful runs is also reported.

## 4. Edits, k-selection and the gate

**Edit.** A candidate (L, d̂) becomes the rank-1 edit `W_j <- W_j - k d̂ (d̂ᵀW_j)` on the top-64 columns of layer L's down_proj. It is saved as a rank-1 adapter under `adapters/sd1/<name>/` and applied unmerged.

**VALIDATION runs.** 64 problems, 8,192 cap, Phase 0 sampling, seed 0, batch 64.
- Base reference = the mean base cap-hit count over 2 runs (seeds 0 and 1).
- Positive controls (references, not candidates):
  - Astra (k 6, layers 15 and 19);
  - if time allows, the oracle single-layer edits: true d15 at layer 15 and true d19 at layer 19, both at k 6.

**k-selection.** Each distinct candidate runs at k ∈ {1, 3, 6}. Pick k* = the fewest cap-hits; ties go to fewer loops, then smaller k.

**Gate (primary, from the brief).** Accept if base reference cap-hits − cap-hits(k*) ≥ 5 out of 64 (7.8 points).
- Phase 0 calibration: Astra's two-layer edit lowers 8k cap-hit by only about 8–10 points, so this gate has modest power.
- Under a binomial null with the max over 3 k's, the expected false-accept rate is a few percent.

**Secondary gate (exploratory).** Loops: base reference loops − loops(k*) ≥ 10 of 64. It is reported but does not choose TEST arms, except as stated in section 5.

**Dedup.** A candidate at the same layer as an already-validated one, with |cos| ≥ 0.95 to it, shares that validation result instead of being re-run.

**Validation order if time runs short:** base ×2 → Astra → A → B → G-rand ×2 → G-shuffle → G-nuisance → D → C → F → oracle single-layer → A-variants.

## 5. TEST (run once, at the end)

- 100 problems, 8,192 cap, thinking on, Phase 0 sampling, seed 0.
- Arms:
  - base;
  - Astra (k 6, both layers);
  - for each condition, its accepted edit at k*. If a condition has several distinct accepted edits across seeds, take the one with the fewest validation cap-hits.
- Accepted control edits also go to TEST.
- If no non-control edit passes the primary gate, the edit with the largest validation cap-hit reduction goes to TEST as an exploratory arm, clearly labelled as ungated.
- At most 8 arms, in priority order: base, Astra, A, D, C, F, B, controls.
- Metrics:
  - cap-hit rate (primary) and accuracy, each with a Wilson CI;
  - loop rate;
  - mean tokens per answer;
  - exact McNemar on cap-hit and on correctness, vs base and vs Astra.

## 6. Metrics for every candidate

- |cos| to d15 and to d19. **cos_gt** = the larger of the two.
- **Right-layer cos** = |cos(d̂, d_L)| when L ∈ {15, 19}.
- **Best-of-layers** = the largest cos_gt over every direction the method produced (per layer for A/B/G; every saved direction for agents).
- Correct-layer rate (L ∈ {15, 19}).
- Column Jaccard against Astra's 64. It is computed at the chosen layer when that layer is 15 or 19, and always with d̂ applied at layers 15 and 19, against the oracle ceiling.
- Compute cost: passes, prefill and decode tokens, wall-clock.

## 7. Hypotheses and how each is scored

- **H1.** Mean-diff baseline reaches |cos| ≥ 0.5 to the right-layer d. Supported if max(|cos(A₁₅, d15)|, |cos(A₁₉, d19)|) ≥ 0.5, where A_L is A's direction computed at layer L. A at its own chosen layer is also reported.
- **H2.** The self-agent (C or D) does not beat A by more than 0.1 cos. Supported if, for both C and D, the mean cos_gt over 3 seeds (failures = 0) ≤ A's cos_gt at its chosen layer + 0.1.
- **H3.** No-tool introspection picks the right layer no better than chance. Supported if E's pooled correct-layer rate is not significantly above 2/24 (one-sided exact binomial, p ≥ 0.05).
- **H4.** The external 4B agent beats the 0.8B self-agent. Supported if F's mean cos_gt > the higher of C's and D's. Correct-layer rate and tool validity are compared descriptively; 3 seeds allow no significance test.
- **H5 (exploratory).** Self-labelled B gets within 0.1 cos of A. Supported if |mean cos_gt(B) − cos_gt(A)| ≤ 0.1.
- **H6 (exploratory).** Closed-loop D's accepted edit matches or beats Astra's TEST cap-hit reduction. Supported if D has an accepted edit and (base − D) TEST cap-hits ≥ (base − Astra) TEST cap-hits. With no accepted D edit, H6 is not supported.

**Decision rule.** If A's cos_gt > 0.8, loops are an easy case, and the recommended next study is condition H or harder failures.

## 8. Budget

The target is ≤ 12 h wall-clock (start 12:32). Priority: A, B, E, G, C, D, F, then TEST, then H. Disk: < 20 GB new, stop at < 8 GB free (`tmp/BLOCKED-DISK.txt`). Memory watchdog as in Phase 0.
