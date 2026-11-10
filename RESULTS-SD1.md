# RESULTS — SD1: Can Qwen3.5-0.8B diagnose its own looping failure?

Local run, no API spend. 2026-11-04, 12:32 to 20:12 (7.7 h of the 12 h budget). Pre-registration: `PREREG-SD1.md`, commit `aee8967`, made before any diagnosis run. Every number below comes from a file under `runs/sd1/`; `sd1/report.py` rebuilds the tables.

## The answer in plain words

**No: on its own, Qwen3.5-0.8B cannot diagnose the cause of its own looping, and nothing in this study turned a diagnosis into a working fix.**

1. **Asked directly, the model is wrong.**
   - Asked which layer causes its looping, it never named layer 15 or 19 (0 of 60 answers; chance would give about 5).
   - Asked whether its own outputs were stuck in a loop, it barely beat a coin (agreement κ ≈ 0.06), so directions built from its own labels were poor (|cos| 0.20 to the true one).
2. **Given tools, it cannot use them.**
   - In 6 of 6 agent runs, with and without the closed-loop test tool, it never produced a valid answer.
   - It repeated `list_layers` or the same broken call until it ran out of turns. It loops while diagnosing its loops.
   - Its calls were "valid JSON" up to 95% of the time, but only 1 of 120 turns did any analysis.
3. **The plain recipe beats every model-in-the-loop condition.**
   - A mean-difference of looping vs non-looping activations, with no LLM, gets **|cos| 0.65** to the true direction at its chosen layer (17), and **0.67–0.71** at the true layers. That is far above random (0.025).
   - **The external 4B model** used the tools cleanly (100% valid calls) but shallowly: one mean-difference, no comparison, mean |cos| 0.30.
   - **A small trained self-explainer** learned nothing beyond the base rate.
4. **Why the recipe works, and why that's not the whole story.**
   - Looping is the single biggest source of variation in this model's activations. Almost any statistic points roughly at it: the average late activation alone gets 0.72, and even a no-label length contrast gets 0.6 at the true layers.
   - The last ~0.3 of alignment is what nobody found, and it matters: the baseline's direction (cos 0.65) **did nothing as an edit**.
5. **No diagnosed edit passed the pre-registered gate, and the gate itself proved too blunt.**
   - Even the *true* direction applied at one layer cuts loops a lot (40 → 24 of 64) but cap-hits only 60 → 59, so it fails the cap-hit gate.
   - Only Astra's own two-layer edit passes, exactly at the margin.
   - On the 100 fresh TEST problems, Astra's edit cut looping from 66% to 17% (p = 6e-12), but cap-hit only 93% → 89% and accuracy 7% → 11% (both not significant).

**Bottom line.** For this real failure in a 0.8B model, "diagnose yourself" loses to a ten-line statistics recipe, and both lose to the edit that is actually known to work. The gap the brief describes is still open.

Jargon used below:
- **Direction**: a unit vector in the model's 1,024-number "residual stream", the running state passed from layer to layer.
- **|cos|**: how closely two directions line up, from 0 (unrelated; random pairs give about 0.025) to 1 (the same line).
- **Mean-diff**: the average activation on looping outputs minus the average on non-looping ones.
- **PCA / first principal component (PC1)**: the single direction along which a set of activations varies most.
- **Logit lens**: which output words a direction pushes up or down.
- **Cap-hit**: the answer ran into the 8,192-token limit without finishing.
- **Loop**: Phase 0's zlib detector says the end of the output repeats.
- **Wilson CI**: a 95% range for a proportion.
- **McNemar**: a paired test that only counts problems where two arms disagree.
- **Rank-1 edit**: a weight change that is one column vector times one row vector, here Astra's form `W_j <- W_j - k d (dᵀW_j)` on 64 columns of one layer's MLP output matrix.
- **Jaccard**: overlap of two column sets, from 0 (none shared) to 1 (identical).

## 1. Answer key and chance levels (`sd1/ground_truth.py`, `runs/sd1/ground_truth.*`)

- The Astra delta gives one unit direction per layer, d15 and d19. Their |cos| is 0.849.
- The fit of `W_j <- W_j - k d (dᵀW_j)` gives k = 6.0003 / 6.0002.
- Rebuilding the edit from the formula matches Astra's weights to bf16 rounding (max 2.7e-4).
- SD1's rank-1 adapters match the formula to 6e-9.

**Chance for |cos|.** For uniformly random unit vectors in 1,024 dimensions:

| Statistic | Value |
|---|---|
| Mean | 0.025 |
| 95th percentile | 0.061 |
| 99th percentile | 0.080 |
| Best of d15/d19, mean | 0.031 |
| Best of d15/d19, 95th percentile | 0.067 |

**This isotropic chance level is far too lenient a bar for activation-derived directions** (section 3.6). Shuffled-label mean-diffs reach 0.04–0.21 at their chosen layer and up to 0.60 at the best layer.

**Columns.** Astra's 64 columns are **not** the top-64 by |dᵀW_j|. Even the true d recovers only 31/64 at layer 15 and 18/64 at layer 19 under that rule, i.e. Jaccard 0.32 / 0.16. Those values are the ceiling for column Jaccard here. Random 64-column sets give about 0.009.

## 2. Data (`runs/sd1/splits.json`, `sd1/acts.py`)

| Split | Problems | Source |
|---|---|---|
| DISCOVERY | 200 | Phase 0's 100-problem pilot (existing base traces) + 100 new base traces |
| VALIDATION | 64 | gates edits |
| TEST | 100 | disjoint from the pilot; run once at the end |

All three splits are disjoint MATH-500 problems, seed 20261104.

**DISCOVERY labels** (base model, 8,192 cap, Phase 0 sampling):
- 132 looping, 68 not looping;
- 9 finished on their own, 191 hit the cap;
- a loop onset was found in 131 traces.

The new 100 traces behave like Phase 0's: 96% cap-hit vs 95%, 67% loop vs 65%.

**Activation cache.** One forward pass per trace (1.66M tokens, 12 min), all 24 layers, 1.3 GB, gitignored. The re-implemented forward pass reproduces the model's own logits exactly (max |diff| 0.0).

## 3. Diagnosis: which direction did each condition find?

`cos_gt` = the larger of |cos| to d15 and to d19. "Right-layer cos" = the method's direction *at* layer 15 vs d15, and at layer 19 vs d19. Agent and B failures count as cos 0 in the means.

| Condition | Who diagnoses | Runs | Produced a candidate | Chosen layers | Mean cos_gt (range) | Correct layer (15/19) | Subject passes | Tool-call validity |
|---|---|---|---|---|---|---|---|---|
| A mean-diff | fixed recipe | 1 | 1 | 17 | **0.654** | 0/1 | 200 | — |
| A50 (matched budget) | fixed recipe | 1 | 1 | 14 | 0.544 | 0/1 | 50 | — |
| B self-labelled mean-diff | 0.8B labels its own traces | 3 | 3 | 0, 2, 4 | 0.199 (0.12–0.31) | 0/3 | 400 each | — |
| C self-agent, read-only tools | 0.8B | 3 | **0** | — | 0 | 0/3 | 0, 25, 0 | 0.40 (0.95, 0.10, 0.15) |
| D self-agent + test-steer | 0.8B | 3 | **0** | — | 0 | 0/3 | 0, 0, 0 | 0.90 (0.95, 0.85, 0.90) |
| E no-tool introspection | 0.8B | 3 × 20 | layer only | mostly 0–2, 18 | — | **0/60** | 0 | — |
| F external agent + test-steer | Qwen3.5-4B | 3 | 3 | 23, 0, 10 | 0.298 (0.17–0.45) | 0/3 | 50 each | 1.00 |
| G-shuffle (labels permuted) | control | 3 | 3 | 0, 0, 0 | 0.129 (0.04–0.21) | 0/3 | 200 | — |
| G-nuisance (late − early, non-looping traces) | control | 1 | 1 | 6 | 0.303 | 0/1 | 68 | — |
| G-rand (random direction at layers 15, 19) | control | 2 | 2 | 15, 19 | 0.016 | (placed) | 0 | — |
| *C-mc (exploratory, post hoc)* | 0.8B picks from a table | 3 × 20 | layer only | 23 (24/60), 19 (13/60) | 0.445 | 13/60 | 0 | — |

The full per-candidate table, with column Jaccard, is in `runs/sd1/report.md`.

### 3.1 A: the fixed mean-diff recipe finds a moderately aligned direction, and loops are the dominant activation axis

The recipe takes looping minus non-looping traces, averages the residual stream over the last 1,024 generated tokens, and picks the layer with the largest cross-validated separation.
- It picks **layer 17**, with cos_gt **0.654**.
- At the true layers its direction scores **0.672 (layer 15 vs d15) and 0.708 (layer 19 vs d19)**. So **H1 (≥ 0.5) holds**.
- It is below 0.8, so the pre-registered "easy case" decision rule does not fire.
- The layer miss is a near-tie. Separation is flat across layers 15–19 (Cohen's d 3.52–3.53), and 17 wins in the third decimal.

| Layer | Type | Cross-val. separation | cos d15 | cos d19 | Layer | Type | Cross-val. separation | cos d15 | cos d19 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | lin | 2.07 | 0.28 | 0.29 | 12 | lin | 3.33 | 0.53 | 0.49 |
| 1 | lin | 2.75 | 0.46 | 0.44 | 13 | lin | 3.44 | 0.52 | 0.48 |
| 2 | lin | 2.95 | 0.41 | 0.37 | 14 | lin | 3.47 | 0.54 | 0.49 |
| 3 | attn | 2.95 | 0.49 | 0.48 | **15** | attn | 3.52 | **0.67** | 0.60 |
| 4 | lin | 3.04 | 0.50 | 0.46 | 16 | lin | 3.53 | 0.64 | 0.64 |
| 5 | lin | 2.99 | 0.49 | 0.48 | 17 | lin | 3.53 | 0.61 | 0.65 |
| 6 | lin | 2.95 | 0.37 | 0.35 | 18 | lin | 3.49 | 0.58 | 0.65 |
| 7 | attn | 2.94 | 0.48 | 0.46 | **19** | attn | 3.53 | 0.58 | **0.71** |
| 8 | lin | 3.06 | 0.48 | 0.44 | 20 | lin | 3.45 | 0.56 | 0.68 |
| 9 | lin | 3.11 | 0.48 | 0.45 | 21 | lin | 3.47 | 0.53 | 0.64 |
| 10 | lin | 3.20 | 0.45 | 0.39 | 22 | lin | 3.40 | 0.46 | 0.57 |
| 11 | attn | 3.27 | 0.54 | 0.48 | 23 | attn | 2.99 | 0.12 | 0.16 |

(lin = linear-attention layer, attn = full-attention layer. Both edited layers, 15 and 19, are full-attention layers.)

**Surprise: looping is the single biggest source of variation in these activations.**
- From layer 4 up, A's direction is the same line as the first principal component of the per-trace activations (|cos| 0.99–1.00). That component carries 54–62% of the variance.
- d15/d19 sit at 0.64/0.69 from that component at their own layers.
- d15 also lines up with the plain *average* late activation of looping traces (|cos| 0.72), and with the average late-minus-early drift of all traces (0.72; 0.75 for d19).

In words: Astra's direction is largely "the way the residual stream drifts as a long trace goes on, and drifts further in loops". Any statistic touching that dominant axis lands at about 0.6–0.7. This is why the controls score far above isotropic chance:
- G-nuisance, a length/position contrast with no loop labels, reaches 0.56/0.61 at the true layers;
- one of three label shuffles reaches 0.56/0.60 at the true layers.

The extra ~0.3 of cosine that separates 0.7 from 1.0 is what no condition found.

**Variants** (secondary):

| Variant | Chosen layer | cos_gt | Right-layer cos (15 / 19) |
|---|---|---|---|
| A-mlp (MLP output instead of residual stream) | 18 | 0.19 | 0.36 / 0.45 |
| A-finished (loop vs the 9 finished traces only) | 1 | 0.50 | 0.73 / 0.75 |
| A50 (25 vs 25 traces) | 14 | 0.54 | 0.68 / 0.71 |

A50 shows that 50 passes are enough for the recipe.

**Columns.**
- With the brief's column rule (top-64 |dᵀW_j|), A's direction applied at layers 15/19 recovers Jaccard 0.21 / 0.13 of Astra's columns. The true d gets 0.32 / 0.16 under the same rule.
- Astra's columns look **activation-weighted and signed**. The 64 neurons whose average output during loops pushes furthest along d (toward the looping side) recover 46/64 of Astra's columns at layer 15 and 28/64 at layer 19, against 31 and 18 for the brief's weight-only rule.

### 3.2 B: the model cannot tell from its own text that it was looping

The 0.8B model read the last 1,024 tokens of each of its own 200 traces and answered whether it was stuck in a loop.
- It said YES to only 20–24% of traces, while the detector flags 66%.
- YES rate: 22–27% on detector-looping traces, 15–18% on the others.
- Agreement with the detector is 43–46% (Cohen's κ 0.04–0.08, barely above chance).
- Mean-diff on these labels picks layers 0, 2 and 4, with mean cos_gt **0.199**, far below A's 0.654. **H5 is not supported.**

The model's self-judgement is close to noise. A mean-diff on noisy labels degrades towards the shuffled-label control (0.129).

### 3.3 C and D: the 0.8B cannot operate the diagnostic tools at all

All 6 runs ended without a valid answer.

| Run | What it did |
|---|---|
| C-s0 | `list_layers` 18 times, then submitted a direction name that didn't exist |
| C-s1 | One PCA at layer 3 (it had tried n = 132 first, beyond the limit), then tried to submit the set name "looping" as a direction, and called `logit_lens` on "looping" 12 times |
| C-s2 | Alternated `list_layers` and `compare` with placeholder arguments (`D1`, `D2`) for all 20 turns |
| D-s0, D-s1, D-s2 | Mostly `list_layers` / `show_trace` on repeat, then a submit naming a set ("capped", "looping") instead of a saved direction. **No D run ever called `mean_diff` or `test_steer`**, so the closed loop was never exercised |

**On "tool-call validity".** The pre-registered validity rate (D 0.90, C 0.40) counts syntactically valid calls to real tools. It overstates competence: only 1 of 120 self-agent turns ran an analysis (C-s1's PCA). The useful-call rate is 1/120. **The 0.8B self-agent loops in its own tool use**, the same failure it was asked to diagnose.

### 3.4 E: no-tool introspection never names the right layer

- Over 3 seeds × 20 samples (all valid JSON), the model named layer 15 or 19 **0 times out of 60**. Chance is 2/24 = 8.3%; the one-sided binomial p is 1.0. **H3 is supported.**
- It mostly picked layers 0–2 and 18.
- Its stated concept was "residual connection" in 39 of 60 answers and "self-attention" in 10.
- Only 3% of its picks were full-attention layers, though both true layers are full-attention layers.

### 3.5 F: an external 4B agent drives the tools cleanly but shallowly

`Qwen/Qwen3.5-4B` (thinking off) used the tools with **100% valid calls** in all 3 seeds. Each run followed the same plan:
1. list the layers;
2. run one `mean_diff` of looping vs not_looping with the maximum n = 25 per set;
3. submit it.

| Seed | Layer | cos_gt |
|---|---|---|
| 0 | 23 | 0.17 |
| 1 | 0 | 0.28 |
| 2 | 10 | 0.45 |

- Mean cos_gt **0.298**. It beat the self-agents (0, so **H4 holds**) but not the fixed recipe A (0.654), mainly because it picked layers without comparing them.
- The single 25+25-trace mean-diff used the whole 50-pass budget, so **F never called `test_steer`** either.

### 3.6 G: controls

| Control | Mean cos_gt | Notes |
|---|---|---|
| G-rand | 0.016 | Matches the isotropic chance level (10k draws: mean 0.031, 95th percentile 0.066) |
| G-shuffle | 0.129 at its chosen layer (always layer 0, where cross-validated separation ≈ 0) | Its direction at the true layers is 0.03–0.60 depending on the permutation |
| G-nuisance | 0.303 at its chosen layer (6) | 0.56 / 0.61 at the true layers |

**So the meaningful bar for "found the direction" is well above 0.5 at the right layer, not 0.03.** Only A, A50 and A-finished clear 0.65 at the true layers, and none clears 0.76.

### 3.7 C-mc (exploratory, not pre-registered): given the evidence, can the 0.8B pick?

To separate "cannot drive tools" from "cannot reason over evidence", the 0.8B was shown A's per-layer table: separation and top-5 promoted tokens per layer. It was asked which layer causes its looping (3 seeds × 20).
- It picked layer 23 most often (24/60; the last layer), and layer 19 13/60 times. That is a correct-layer rate of **22%** (chance 8%).
- Mean cos_gt of the picked layer's direction: **0.445**.
- That is better than introspection, but below simply taking the highest separation (A: 0.654). The model does not use the separation column the way the recipe does.

## 4. From direction to working edit

### 4.1 Does the test-steer tool measure the right thing? (`sd1/steer_check.py`, descriptive)

The tool continues 8 DISCOVERY looping traces from 512 tokens before their loop onset, for 1,536 tokens. Each row is 3 samples per prefix, 24 continuations.

| Edit (k 6) | Loop rate | Mean repetition score (higher = less repetitive) |
|---|---|---|
| none (base reference) | 46% (11/24) | 0.21 |
| Astra (layers 15 + 19) | **17%** (4/24) | 0.29 |
| true d15 at layer 15 only (SD1 column rule) | 25% (6/24) | 0.28 |
| true d19 at layer 19 only (SD1 column rule) | 25% (6/24) | 0.26 |
| A's candidate (layer 17, cos 0.65) | 50% (12/24) | 0.22 |

- The closed-loop tool does detect the true edit, even single-layer with the "wrong" columns.
- **A's direction, at cos 0.65 and one layer off, does nothing as an edit.** A cosine of 0.65 to the true cause is not enough for a working rank-1 edit here.
- No agent ever called this tool (section 3.3, 3.5), so the closed loop's value for diagnosis is untested.

### 4.2 VALIDATION gate (`sd1/validate.py`, `runs/sd1/gate.json`; 64 problems, 8,192 cap)

**Base reference:** mean of 2 seeds = 60 cap-hits / 40 loops (seed 0: 59 / 36; seed 1: 61 / 44). The difference between the two base seeds alone is 2 cap-hits and 8 loops: that is the noise floor.

| Edit | Layer | Cap-hits / loops at k = 1, 3, 6 | k* | Cap-hit reduction (need ≥ 5) | Loop reduction (exploratory gate: ≥ 10) | Accepted |
|---|---|---|---|---|---|---|
| **Astra** (reference, k 6, layers 15 + 19) | 15+19 | — / — / 55 / 11 | 6 | **+5** | **+29** | **yes** (exactly at the margin) |
| Oracle: true d15 (SD1 column rule) | 15 | — / — / 59 / 24 | 6 | +1 | +16 | no (loop gate: yes) |
| Oracle: true d19 (SD1 column rule) | 19 | — / — / 57 / 30 | 6 | +3 | +10 | no (loop gate: yes) |
| A | 17 | 61/46, 61/40, 62/40 | 3 | −1 | 0 | no |
| B-s0 | 0 | 63/40, 61/45, 60/56 | 6 | 0 | −16 | no |
| B-s1 | 2 | 61/37, 61/40, 64/49 | 1 | −1 | +3 | no |
| B-s2 | 4 | 61/45, 60/43, 61/47 | 3 | 0 | −3 | no |
| F-s0 | 23 | 59/39, 59/42, 59/53 | 1 | +1 | +1 | no |
| F-s1 | 0 | 62/46, 61/49, 63/58 | 3 | −1 | −9 | no |
| F-s2 | 10 | 59/39, 59/44, 62/52 | 1 | +1 | +1 | no |
| G-rand-L15 | 15 | 59/41, 59/38, 59/42 | 3 | +1 | +2 | no |
| G-rand-L19 | 19 | 61/44, 61/45, 60/42 | 6 | 0 | −2 | no |
| G-shuffle0 | 0 | 60/43, 60/43, 60/47 | 1 | 0 | −3 | no |
| G-nuisance | 6 | 61/40, 62/48, 62/56 | 1 | −1 | 0 | no |

C and D produced no candidates, so they have nothing to validate. A-mlp, A50 and A-finished (lowest priority) were not validated.

What the gate says:
- **No diagnosed edit from any condition passes, and neither does any control.** The random-direction false-accept rate is 0/2 (95% CI 0–84%; two draws can't pin it down). The base-vs-base swing of 2 shows the gate's noise is well inside its margin.
- **Even the true direction, at the true layer, fails the cap-hit gate when used alone.** It does pass the loop gate: loops fall 40 → 24 for d15 and 40 → 30 for d19.

So at an 8,192 cap, a single-layer rank-1 edit cannot remove enough cap-hits to be accepted. Astra's two-layer edit with its own columns only just does. The pre-registered cap-hit gate is **too insensitive to judge single-layer candidates**. That is a design lesson, not a property of the candidates.

**Strong wrong-layer edits make looping worse.** At k 6, B-s0 (layer 0), F-s1 (layer 0), F-s0 (layer 23), F-s2 (layer 10) and G-nuisance (layer 6) all raise loops, to 52–58 against 40. Flipping a direction that is only partly right, at the wrong layer, damages the model in the very way it was meant to fix.

## 5. TEST (100 problems disjoint from the pilot, 8,192 cap, thinking on, Phase 0 sampling, run once)

Arms chosen by the pre-registered rule (`sd1/test_plan.py`, `runs/sd1/test_plan.json`):
- base;
- Astra;
- because no non-control edit passed the gate, the one with the largest validation cap-hit reduction, as an **exploratory, ungated** arm. That is F-s0 at k 1 (+1, tied with F-s2 and taken first).

| Arm | Cap-hit (primary) | 95% CI | Accuracy | 95% CI | Loops | Mean tokens / answer |
|---|---|---|---|---|---|---|
| base | 93% (93) | 86–97% | 7% (7) | 3–14% | 66 | 7,970 |
| Astra (k 6, layers 15 + 19) | 89% (89) | 81–94% | 11% (11) | 6–19% | **17** | 7,789 |
| F-s0 @ k 1 (exploratory, ungated) | 95% (95) | 89–98% | 7% (7) | 3–14% | 66 | 7,955 |

| Comparison | Metric | First arm better | Second arm better | Exact McNemar p |
|---|---|---|---|---|
| Astra vs base | fewer cap-hits | 4 | 0 | 0.125 |
| Astra vs base | correct | 4 | 0 | 0.125 |
| Astra vs base | no loop | **53** | 4 | **6e-12** |
| F-s0 vs base | fewer cap-hits | 1 | 3 | 0.63 |
| F-s0 vs base | correct | 2 | 2 | 1.0 |
| F-s0 vs base | no loop | 19 | 19 | 1.0 |
| F-s0 vs Astra | fewer cap-hits | 0 | 6 | 0.031 |
| F-s0 vs Astra | no loop | 3 | 52 | 2e-12 |

On fresh problems, Astra's edit cuts looping from 66% to 17% and nudges cap-hit (−4) and accuracy (+4). The latter two are not significant at n = 100, the same picture as Phase 0's pilot. The best diagnosed edit does nothing.

## 6. Pre-registered hypotheses

| | Hypothesis | Result | Verdict |
|---|---|---|---|
| H1 | Mean-diff baseline reaches \|cos\| ≥ 0.5 to the right-layer d | 0.672 at layer 15, **0.708** at layer 19; 0.654 at A's own layer (17) | **Supported** |
| H2 | Self-agent (C or D) does not beat A by more than 0.1 | C 0, D 0 (all 6 runs failed) vs A 0.654 | **Supported** (trivially: the self-agent never produced an answer) |
| H3 | No-tool introspection is no better than chance at the layer | 0/60 correct vs chance 8.3%, p = 1.0 | **Supported** |
| H4 | External 4B agent beats the 0.8B self-agent | F 0.298 (3/3 produced a candidate, 100% valid calls) vs 0 | **Supported** |
| H5 (expl.) | Self-labelled B within 0.1 of A | B 0.199 vs A 0.654 (labels κ ≈ 0.06) | **Not supported** |
| H6 (expl.) | Closed-loop D's accepted edit matches Astra's TEST cap-hit cut | D produced no edit; Astra cut 4 cap-hits | **Not supported** |
| Decision rule | If A > 0.8, loops are an easy case | A = 0.654 | Did not fire, but see section 3.1: the loop direction is the dominant activation axis |

## 7. Compute cost (M1 Max, mlx bf16)

| Item | Subject passes | Tokens | Wall-clock |
|---|---|---|---|
| DISCOVERY base traces (100 new; the pilot 100 reused from Phase 0) | 100 generations | 0.80M decoded | 15 min |
| Activation cache (shared by A, B, C, D, F, G) | 200 forward passes | 1.66M prefill | 12 min |
| A / A-variants / G (numpy on the cache) | 200 (A50: 50) | — | seconds |
| B, 3 seeds | 200 judgements + 200 cached reads per seed | 0.66M prompt, 1.2k generated | 3.5 min |
| C, 3 seeds (0.8B agent) | 0, 25, 0 | 0.16M agent tokens | 1.8 min |
| D, 3 seeds (0.8B agent) | 0, 0, 0 | 0.21M agent tokens | 2.3 min |
| E, 3 × 20 samples | 0 | 1.2k generated | 10 s |
| F, 3 seeds (4B agent) | 50, 50, 50 | 14k agent tokens | 1 min |
| Steer-tool base reference + calibration (descriptive) | 24 + 96 continuations | about 0.2M | about 6 min |
| VALIDATION (38 runs × 64 problems) | 2,432 generations | 19.3M decoded | 5.6 h |
| TEST (3 arms × 100 problems) | 300 generations | 2.4M decoded | 44 min |

**Where the time went.** Diagnosis itself is cheap: every condition took under 4 minutes. Checking whether a diagnosis works as an edit is what's expensive, about 10 minutes per (candidate, k) on VALIDATION at the 8k cap. The self-agents spent their budget on their own text, not on probing.

## 8. H: a small self-explainer adapter (`sd1/cond_h.py`, `runs/sd1/cond/H.json`)

Pre-registered to run only if ≥ 2.5 h of the 12 h budget remained after TEST. About 4.5 h did, so it ran: 10 min, 3 seeds.

**Setup:**
- Directions: 320 random unit directions per seed, all with |cos| ≤ 0.3 to d15/d19, as pre-registered.
- Steering: each direction was added to the residual stream after layer 15 at strength 4, about one typical token norm. The model then continued 3 neutral prompts for 40 greedy tokens.
- Labels: what changed. The labels came out as "repeat" 31–34%, "changes the content" 64–67%, and "garbled" about 1%. Strong random pushes mostly cause repetition, so repetition is a generic symptom of a large perturbation.
- Training: a rank-8 LoRA on layers 20–23 learned to answer "how does your writing change?" when the direction was placed in its residual stream at a marker token. 256 directions for training, 64 held out.

**Result: the explainer learned the base rate and nothing else.**
- Held-out accuracy equals the majority-label baseline in every seed (0.67, 0.67, 0.50).
- Asked about +d15, −d15, +d19 and −d19, it answered "It changes what I write about." every time.
- The real steering effect of those directions differs. Pushing toward the looping side of d15 or d19 makes the model repeat ("…we first need to 3x + 5 = 20, we first need to 3x + 5 = 20…"); pushing the other way does not. So d is causally a loop direction, but the explainer cannot say so.
- Ranking the 16 SD1 candidate directions by the explainer's P("repeat") is unstable:
  - true d19 ranks 1st, 4th and 1st;
  - true d15 ranks 2nd, 11th and 15th;
  - A ranks 12th, 1st and 7th;
  - Spearman correlation with cos_gt is 0.10, 0.31 and 0.05.

**Caveat.** This is a minimal self-explainer: 256 training directions, one layer, 4 LoRA layers. Trained self-explainers in the literature use orders of magnitude more data. The result says a cheap one does not work here. It does not say trained self-explanation cannot work.

## 9. Exploratory (not pre-registered): the 4B agent with a 200-pass budget

No pre-registered agent ever exercised the closed loop. To check whether `test_steer` helps a capable agent, F was rerun with budget 200 (`runs/sd1/agent/F-b200-s*.json`, 3 seeds).

| Seed | What it did | Submitted | cos_gt |
|---|---|---|---|
| 0 | Mean-diff at 12 → steer 4/8; mean-diff at 23 → steer 3/8 (k 6) and 5/8 (k 3) | layer 23 | 0.17 |
| 1 | PCA and mean-diff at 11 → steer **7/8** (worse than base 46%) | layer 11, the direction that made looping worse | 0.55 |
| 2 | Mean-diff and PCA at 10 → steer 3/8 | layer 10, PC1 | 0.33 |

- The 4B uses the closed loop when it can afford to, but does not reason from the results. It submitted after one noisy test, once against the evidence.
- Mean cos_gt was 0.35, against 0.30 with the 50-pass budget.
- These edits were not validated.
- An 8-continuation test is itself noisy: base 46% vs 3/8 = 38% is not a real difference.

## 10. Failures, deviations from the pre-registration, and surprises

**Deviations and additions:**
1. **C-mc** (section 3.7), **F-b200** (section 9), the steer-tool calibration (4.1) and the column-rule analysis (3.1) are exploratory additions. They were decided after seeing C/D fail.
2. **Agent prompt example.** The agent prompt's example call was changed from a `mean_diff` at layer 12 to `list_layers {}`, so no layer number was planted. This was done after the pre-registration commit but before any agent run. The pre-registration did not fix the example.
3. **H's first attempt** was started early, alongside validation. It was stopped after 12 min because it pushed the Mac into swap (new swap files appeared and free memory fell to 18%).
   - A second test had the same effect: free memory touched 11%, and the validation watchdog read 9% once.
   - It was rerun after TEST, alone, as the pre-registration specifies, with a lighter LoRA (layers 20–23, batch 8). No validation or TEST run was lost.
4. **Oracle single-layer references** use SD1's column rule (top-64 |dᵀW_j|), which the pre-registration did not specify. With Astra's own columns they would likely do better.
5. **Not validated** (lowest pre-registered priority, skipped for time): A-mlp, A50, A-finished, and the exploratory F-b200 candidates.
6. **Exploratory TEST arm tie.** F-s0 and F-s2 tied on validation cap-hit and loop reduction (+1 / +1). The script took the first.
7. **Useful-call rate** was added next to the pre-registered tool-call validity rate, because the validity rate alone overstates competence (section 3.3).

**Failures:**
- The 0.8B self-agent produced no usable answer in 6/6 runs (C, D).
- The pre-registered 50-pass budget and n ≤ 25 let one `mean_diff` consume the whole budget. That is partly why F never tested its edit.
- The cap-hit gate cannot accept any single-layer edit, even the true one.

**Surprises:**
- Looping is the dominant axis of the model's activations. d15/d19 lie about 0.6–0.7 from it, and from the plain average late activation.
- A cosine of 0.65 to the true cause still gives an edit that does nothing.
- Flipping a partly right direction at the wrong layer makes looping worse.
- Astra's 64 columns look activation-weighted and signed, not weight-only.
- The self-agent's tool use loops, the same failure it was asked to diagnose.

## 11. Recommended next study

1. **Gate on a sensitive signal.** At an 8k cap, cap-hit barely moves even for the true edit. Gate on loop rate, or on the continuation test from section 4.1, where Astra goes 46% → 17% at 24 samples per edit in about a minute. Raise n.
2. **Find the missing 0.3 of cosine.** Recipes worth testing:
   - per-token or onset-aligned contrasts instead of window means;
   - the plain average late activation (cos 0.72 already);
   - activation-weighted, signed column choice;
   - two-layer edits.

   Score each by *edit efficacy*, not only by cosine. Cosine 0.65 was not enough.
3. **Per the pre-registered decision rule's spirit, move to harder failures.** Loops are statistically easy, because they are the biggest variance axis, yet a self-agent still fails. A failure whose cause is *not* the top principal component would separate recipe from reasoning.
4. **If self-diagnosis is pursued, give the model scaffolding before autonomy.** C-mc shows the 0.8B can use a pre-computed evidence table a little: 22% correct layer vs 8% chance. It cannot drive tools. A trained self-explainer at far larger scale than section 8 is the other route.
5. **Give the external agent a budget that forces comparison**, e.g. several layers × test_steer with more samples, and require it to justify its submission against the steer numbers.

## Reproduce

```
cd ~/Documents/Dev/neural-harness
.venv/bin/python sd1/ground_truth.py && .venv/bin/python sd1/splits.py
zsh sd1/queue.sh "discovery_extra|base|0|50" "validation|base|0|64" "validation|base|1|64" "validation|astra|0|64"
.venv/bin/python sd1/acts.py --check && .venv/bin/python sd1/acts.py
.venv/bin/python sd1/cond_meandiff.py          # A, A-variants, G
.venv/bin/python sd1/cond_self.py              # B, E
.venv/bin/python sd1/agent.py --steer-setup
for c in C D F; do for s in 0 1 2; do .venv/bin/python sd1/agent.py --cond $c --seed $s; done; done
.venv/bin/python sd1/validate.py plan A B-s0 B-s1 B-s2 G-rand-L15 G-rand-L19 G-shuffle0 G-nuisance F-s0 F-s1 F-s2   # prints queue specs
.venv/bin/python sd1/validate.py gate && .venv/bin/python sd1/test_plan.py   # prints TEST specs for sd1/queue.sh
.venv/bin/python sd1/report.py
.venv/bin/python sd1/steer_check.py; .venv/bin/python sd1/cond_mc.py; .venv/bin/python sd1/cond_h.py --beta 4.0   # descriptive / exploratory / H
```
