# RESULTS — Phase 0 pilot (local, no API spend)

## The answer in plain words

1. **The Astra edit is exactly a rank-1 change to two matrices.** It fits in a 37 KB LoRA adapter (a small add-on file of two thin matrices) instead of a new 1.7 GB model. Run unmerged, the adapter behaves like the published edited model, up to bf16 rounding noise, at the same speed.
2. **Under an 8,192-token cap, the edit helps only a little. Simple decoding changes help much more.** The edited model scores 13%, against 6% for base. Base with thinking switched off scores 43%. Base forced to stop thinking at 6,000 tokens and answer scores 39%.
3. **When both models are forced to stop thinking at the same budget, the edit adds about 3 points (42% vs 39%), which is not statistically significant.** At this cap, the edit's benefit is mostly a *termination* effect (the model stops looping and gets to an answer), not better reasoning.
4. **At the blog's 32,768-token cap the edit's score is real, and this harness reproduces it: 54%, against the published 56% on the same 100 problems.** That is 11 points above the best cheap decoding fix (base with thinking off, 43%; p = 0.07, not significant at n=100). It also uses about 6× the tokens (21k vs 3.3k per answer). Whether a decoding fix with the same 32k budget closes those last 11 points is the main Phase 1 question.

Jargon used below: **rank-1** = the change is one column vector times one row vector. **LoRA** = storing a weight change as two thin matrices B·A that are added to a layer. **bf16** = the 16-bit number format the weights are stored in. **ulp** = the smallest step between two bf16 numbers at a given size. **KL divergence** = how different two next-token probability distributions are (0 = identical). **Wilson CI** = a 95% range for a proportion that behaves well at small n. **McNemar test** = a paired test that only counts the problems where two arms disagree.

## 1. Models and provenance

Everything is pinned in `MANIFEST.md`.
- Base: `Qwen/Qwen3.5-0.8B` at revision `2fc06364…`.
- Edited: AK's rebuild `ML-Intern-lab/Qwen3.5-0.8B-weight-space-programming` at `d694e390…`. The old `akhaliq/…` id redirects there. The authors' `RikiyaT/…` copy is byte-identical.
- The two changed tensors match the sha256 values in the model card.
- I could not fetch the blog page or the GitHub logs repo: web access outside the Hugging Face Hub was denied in this session. So the edit description here comes from the weights and the model cards.

## 2. What the edit is (from `delta_to_lora.py`, `adapters/astra_loop_fix/report.json`)

I compared all 488 tensors byte-by-byte. **Only 2 differ**: `layers.15.mlp.down_proj.weight` and `layers.19.mlp.down_proj.weight`, each 1024 × 3584.

| | Layer 15 | Layer 19 |
|---|---|---|
| Entries changed | 65,260 (1,024 rows × 64 columns) | 64,928 (1,023 rows × 64 columns) |
| Top singular values | 1.749, 0.00099, 0.00095, 0.00087 | 1.399, 0.00090, 0.00081, 0.00074 |
| σ2 / σ1 | 5.6e-4 | 6.4e-4 |
| Share of ‖Δ‖_F captured by rank 1 | 99.99973% | 99.99957% |
| Fit of column coefficient to −k·(d·W_j) | k = 6.0003, correlation −1.0000 | k = 6.0002, correlation −1.0000 |

- **The "rank-1 per edited matrix" hypothesis is confirmed.** The rank-1 part holds 99.9996%+ of the change. The rest is a flat spectrum about 1,000× smaller, which is what bf16 rounding of the edited weights produces.
- The edit's exact form is `W_j ← W_j − 6·d·(dᵀW_j)` on 64 columns, with one unit direction d per layer. So it does not just remove the d-component of those columns: it flips it and makes it 5× larger (1 − 6 = −5). The 131,072 weights quoted in the blog = 2 layers × 64 columns × 1,024 rows. The two layers' directions are similar but not the same (|cos| = 0.85).

**LoRA conversion.** At ≥ 99.99% of the Frobenius norm, the minimal rank is **1** for both matrices. The adapter is stored in float32 in two layouts: PEFT (`adapter_model.safetensors`, 37,432 bytes) and mlx-lm (`mlx/`).
- Rebuilding base + 1.0·B·A and rounding to bf16 **passes** the float tolerance (rtol 2⁻⁸, atol 2⁻¹²).
- 91% of changed entries are bit-exact, and 99.9% are within 1 bf16 ulp. The worst entry is 15 ulp (4.9e-4).
- The relative Frobenius residual is 1.2e-3 / 1.4e-3. It is the original edit's own rounding noise, which a rank-1 adapter cannot carry.
- The PEFT layout follows the PEFT format but was not load-tested, because torch isn't installed.

**Behaviour check in the real model (`verify_adapter.py`, `runs/verify_adapter.json`).** Next-token KL against the edited checkpoint, over 120 positions of a MATH prompt:

| Arm | Mean KL vs edited | Top-1 agreement |
|---|---|---|
| adapter@1.0 (unmerged) | 4.5e-4 | 100% |
| merged@1.0 | 4.6e-4 | 100% |
| base | 1.3e-2 | 99.2% |
| Noise floor: base vs base with 60 / 6,000 random ±1-ulp flips | 4.1e-4 / 4.0e-4 | — |

So the adapter sits at the bf16 noise floor: any 1-ulp difference in these matrices already causes this much KL. Greedy decoding drifts apart after 13–43 tokens for the same reason. Swapping in the exact edited tensors gives KL = 0.0, so the leftover gap is entirely the 1-ulp rounding.

## 3. Inference backend and speed (`bench_speed.py`, `runs/bench_speed.json`)

mlx-lm 0.32.2 supports Qwen3.5 natively: hybrid GatedDeltaNet + attention, vision tower dropped. Torch was not needed. Hardware: M1 Max, 32 GB. Runs were bf16, blog sampling, a fixed 512-token generation with EOS ignored, and 3 repeats after a warm-up.

| Arm | Single-stream decode tok/s (mean ± sd) | Prefill (s) | Batched, 32 × 512 tokens, tok/s |
|---|---|---|---|
| base | 141.1 ± 0.7 | 0.036 | 955 |
| edited (merged weights) | 141.9 ± 1.0 | 0.036 | 975 |
| adapter@1.0 (unmerged) | 141.0 ± 0.6 | 0.037 | 976 |

**Keeping the edit as an unmerged adapter costs nothing measurable.**

Sampling had to be re-implemented to match vLLM, which the blog used (`harness/sampling.py`).
- mlx-lm's built-in presence penalty only looks at the last 20 tokens, prompt included. vLLM penalises every token generated so far.
- mlx-lm applies top-p before temperature, where vLLM applies it after.
- Both differences directly affect looping.

## 4. Pilot evaluation

### Setup
- MATH-500 (`HuggingFaceH4/MATH-500` @ `6e4ed1a2`): 100 problems from `random.Random(0).sample(range(500), 100)`, ids in `runs/subset_ids.json`. Levels: L1 5, L2 18, L3 21, L4 29, L5 27.
- Prompt: the problem plus "Please reason step by step, and put your final answer within \boxed{}."
- Sampling: temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5. One sample per problem, seed 0, cap 8,192 new tokens.
- Batched decoding: 32 sequences at once (mlx-lm `BatchGenerator`).
- Grader (`harness/grader.py`): the last `\boxed{}` in the whole output, checked with the Hendrycks MATH `is_equiv` normalisation plus three small documented extensions (unwrap `\text{}`, thousands commas, numeric compare of plain numbers and fractions).
  - On the 20 published edited-model generations, it agreed with the blog's math-verify verdicts 20/20. That is a small check.
  - I spot-checked correct answers in the decoding-fix arms by hand; they are real final answers.
- The cost pilot (5 problems, base and edited, `runs/pilot5_*`) projected about 20 minutes per arm at batch 32, so n stayed at 100.
- Decoding-only fixes:
  - `base_budget6k`: if the model is still thinking after 6,000 tokens, append the Qwen3 report's early-exit text ("Considering the limited time by the user, I have to give the solution based on the thinking directly now. </think>"). The model then answers inside the same 8,192 cap.
  - `base_nothink`: the chat template's `enable_thinking=False`.
- Two arms beyond the brief:
  - `edited_budget6k`, the same forced exit on the edited model. This completes a 2×2 grid of weights × decoding.
  - `edited_32k`, the edited model at the blog's 32,768 cap. It checks this harness against the published number.

### Results (`runs/summary.md`, per-problem JSONL in `runs/<arm>.jsonl`, full text in `runs/<arm>.text.jsonl.gz`)

| Arm | Cap | n | Accuracy | Wilson 95% CI | Hit cap | Ends in loop | Forced </think> | Acc. if finished | Mean tokens | Median tokens | s/problem (batched) | Mean latency s | Agg. tok/s | Batch |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 8,192 | 100 | 6.0% (6) | 2.8% to 12.5% | 95% | 65% | 0% | 100.0% | 8,010 | 8,192 | 14.7 | 340 | 545 | 32 |
| edited | 8,192 | 100 | 13.0% (13) | 7.8% to 21.0% | 87% | 18% | 0% | 100.0% | 7,761 | 8,192 | 10.8 | 324 | 716 | 32 |
| adapter_s0.5 | 8,192 | 100 | 15.0% (15) | 9.3% to 23.3% | 86% | 27% | 0% | 100.0% | 7,671 | 8,192 | 12.6 | 395 | 607 | 32 |
| adapter_s1.0 | 8,192 | 100 | 15.0% (15) | 9.3% to 23.3% | 85% | 21% | 0% | 100.0% | 7,656 | 8,192 | 10.4 | 324 | 734 | 32 |
| adapter_s1.5 | 8,192 | 100 | 21.0% (21) | 14.2% to 30.0% | 77% | 14% | 0% | 91.3% | 7,333 | 8,192 | 10.4 | 313 | 702 | 32 |
| base_budget6k | 8,192 | 100 | 39.0% (39) | 30.0% to 48.8% | 59% | 30% | 98% | 95.1% | 7,493 | 8,192 | 11.9 | 805 | 629 | 32 |
| edited_budget6k *(extra)* | 8,192 | 100 | 42.0% (42) | 32.8% to 51.8% | 54% | 3% | 85% | 91.3% | 7,055 | 8,192 | 10.3 | 619 | 685 | 32 |
| base_nothink | 8,192 | 100 | 43.0% (43) | 33.7% to 52.8% | 28% | 0% | 0% | 59.7% | 3,284 | 1,194 | 5.0 | 122 | 661 | 32 |
| edited_32k *(extra)* | 32,768 | 100 | 54.0% (54) | 44.3% to 63.4% | 32% | 25% | 0% | 79.4% | 21,058 | 20,958 | 62.5 | 933 | 337 | 16 |

| Paired comparison (same problems) | A right, B wrong | A wrong, B right | A minus B (pp) | exact McNemar p |
|---|---|---|---|---|
| edited vs base | 9 | 2 | +7 | 0.065 |
| adapter_s1.0 vs edited | 6 | 4 | +2 | 0.75 |
| adapter_s0.5 vs edited | 6 | 4 | +2 | 0.75 |
| adapter_s1.5 vs edited | 14 | 6 | +8 | 0.12 |
| base_budget6k vs base | 35 | 2 | +33 | 1.0e-8 |
| base_nothink vs base | 38 | 1 | +37 | 1.5e-10 |
| edited vs base_budget6k | 1 | 27 | −26 | 2.2e-7 |
| edited_budget6k vs base_budget6k | 7 | 4 | +3 | 0.55 |
| edited_budget6k vs edited | 30 | 1 | +29 | 3.0e-8 |
| edited_32k vs edited | 41 | 0 | +41 | 9.1e-13 |
| edited_32k vs base_budget6k | 18 | 3 | +15 | 0.0015 |
| edited_32k vs base_nothink | 21 | 10 | +11 | 0.071 |

Published reference on this same subset (32,768 cap, vLLM, math-verify, 4 samples per problem, from `models/edited/eval/`): edited 56.2% over 400 samples. The published base smoke test overlaps only 3 of these problems: 8.3% over 12 samples.

Columns:
- *Hit cap* = the output was cut at the token cap.
- *Ends in loop* = the last 1k/2k/4k characters compress to < 0.2 of their size with zlib. This is a crude repetition detector; normal reasoning text compresses to about 0.3–0.45.
- *Acc. if finished* = accuracy among outputs that ended on their own.
- *s/problem* = arm wall-clock ÷ 100, with 32 problems running at once.
- *Mean latency* = first-to-last token time per sequence.
- *Agg. tok/s* = all generated tokens ÷ wall-clock.
- The two-phase forced-exit arms re-read the 6k-token history before answering. This inflates their latency but not their accuracy.

### What the numbers say

- **Looping is the base model's failure.** 95% of base answers hit the cap, and 65% end in a detectable loop (the same line repeated). Every base answer that finished was correct.
- **The edit cuts looping, and more edit cuts more** (loop share 65% → 27% / 21% / 14% at scale 0.5 / 1.0 / 1.5). But the edited model reasons at great length, so 85–87% of its answers still hit the 8k cap. Accuracy rises only from 6% to 13–15%, and to 21% at scale 1.5. Edited vs base: +7 points, McNemar p = 0.065, not significant at n=100.
- **Merged and unmerged give the same result**, as expected from section 2: the edited checkpoint scores 13%, adapter@1.0 15%, with 6 vs 4 discordant problems (p = 0.75).
- **Decoding-only fixes beat the edit by a wide margin at this cap.**
  - Forced exit at 6k: base 6% → 39% (+33 points, p = 1e-8).
  - Thinking off: base → 43% (+37 points, p = 1.5e-10). Median length is 1,194 tokens, about 5 s per problem batched.
  - The edited model at the same 8k cap is 26 points behind the forced-exit base (p = 2e-7).
- **The 2×2 isolates the weight effect.** With the same forced exit, edited 42% vs base 39% (+3 points, 7 vs 4 discordant, p = 0.55). Most of the edit's benefit at this budget is **termination**, not better reasoning. A real weight effect of a few points can't be ruled out at n=100.
- **Forced-exit runs are a lower bound on the decoding fix.** After the forced `</think>`, many answers still ran past the ~2,170 tokens left: 59 of 98 for base, 54 of 85 for edited. A larger answer allowance would likely score higher.

### Does this harness reproduce the blog? (`edited_32k`)

**Yes, closely.** At the blog's 32,768 cap, the edited model scored **54.0%** here (95% CI 44–63%). The published re-run gave 56.2% on these same 100 problems.

| | This harness (mlx, 1 sample) | Published (vLLM, 4 samples/problem, all 500 problems) |
|---|---|---|
| Answers cut at the cap | 32% | 31.6% |
| Mean tokens per answer | 21,058 | 21,704 |

It also agrees problem by problem. The problems this run got right averaged 84% correct across the published samples; the ones it missed averaged 24%. So the sampler, presence penalty and grader behave like the blog's setup, and the 8k arms above can be trusted as the same protocol with a smaller cap.

The 32k run took 1.74 h for 2.1M tokens (337 tok/s at batch 16).

### Does the decoding-only fix close the gap?

- **At the 8,192 cap: yes, and it goes past it.** Base with thinking off (43%) or a forced exit (39%) beats the edited model (13–15%). It also matches the edited model given the same forced exit (42%).
- **Against the blog's headline** (edited at a 32,768 cap: 48.1% in the blog, 51.0% in AK's full re-run, 54.0% here and 56.2% published on this subset):
  - Base with thinking off at 8k (43%) trails the edited model at 32k by 11 points. That gap is not significant at n=100 (21 vs 10 discordant problems, p = 0.07), and thinking off uses one-sixth of the tokens (3.3k vs 21k per answer).
  - The forced-exit base trails by 15 points, which is significant (p = 0.0015).
  - So the edit plus a long budget probably does buy something over the cheapest fix, but most of the blog's 8% → 48% jump is available without touching the weights.
- **Not yet tested: whether a decoding fix closes the last ~11 points at the same 32k compute.** Candidates are thinking off with a 32k cap, or a forced exit at 12k/24k with a generous answer allowance. This is the main Phase 1 question.

## 5. Caveats

- **Small n, one sample.** n = 100 problems, 1 sample each, so the 95% intervals are ±7–10 points. Paired differences under ~10 points are not resolvable (see the McNemar column). The blog used several samples per problem.
- **8k cap vs 32k.** The edited model's published answers average 21.7k tokens (mean, cut answers included). An 8k cap therefore penalises its long-reasoning style, and favours short strategies such as thinking off. The 8k numbers answer "what works on a small budget", not "is the blog's 32k number right". `edited_32k` addresses that separately.
- **Different stack from the blog.** mlx bf16 on Apple Silicon instead of vLLM on an H200. The sampler was re-implemented in vLLM's order, but random streams differ, so individual samples are not reproducible across stacks. The `edited_32k` fidelity check (54% vs 56% published, same cut share and mean length) shows the protocols match in aggregate.
- **Grader.** The grader is Hendrycks normalisation plus extensions, not math-verify. Agreement with math-verify was checked on only 20 outputs. All arms use the same grader, so comparisons between arms are fair; absolute numbers may differ slightly from math-verify.
- **Two-phase forced exit.** The forced exit is implemented in two phases: stop at 6,000, then re-read the history and continue. Accuracy is unaffected, but wall-clock and latency for those arms are inflated.
- **Loop detector.** The "ends in loop" column is a heuristic, calibrated by eye on the pilot and published outputs.
- **Adapter equivalence scope.** Adapter equivalence was measured on one prompt (120 positions). The eval itself gives a second check: edited 13% vs adapter@1.0 15%, p = 0.75.
- **Machine incident (2026-11-03).** During the first `base_budget6k` attempt, the run grew to a 24 GB footprint because MLX's free-buffer cache was uncapped. That pushed the Mac into swap, so I stopped the run.
  - I re-ran it with the cache capped at 2 GB and smaller prefill chunks. Neither change affects the computed numbers. A memory watchdog was added to `run_p0.sh`.
  - Finished arms were not affected. Free disk also dipped to 6–8 GB for a while (cause unknown, not this run) before space was freed.
- **Second incident: an mlx-lm bug crashed the first `edited_32k` attempt** after about 29k decode steps, with `[metal::malloc] Resource limit (499000) exceeded`.
  - Cause: mlx-lm 0.32.2 lowers `left_padding` lazily in every linear-attention layer at every step, but never reads it in 17 of the 18 layers. Each pending decrement holds a small Metal buffer.
  - I confirmed this by reproducing the exact crash with 499k lazy decrements in pure MLX.
  - `harness/generate.py` now evaluates those counters every 256 steps. Values are unchanged; this only matters for runs longer than ~29k steps, so the 8k arms are unaffected.
  - This is worth reporting upstream to mlx-lm.
- **Total wall-clock** was about 5.9 h (18:25 to 00:18), including both incidents, under the ~10 h budget.
- **Provenance not cross-checked.** The bit-exact diff in the GitHub logs repo could not be checked from here. Provenance rests on the Hugging Face model cards and hashes.

## 6. Recommended Phase 1 arms

1. **Accuracy-vs-tokens curves at matched compute (the decisive test).**
   - Arms: base thinking-off; base with forced exit at 4k / 8k / 16k / 24k and a generous answer allowance; edited and edited+forced-exit at the same budgets.
   - Settings: 32,768 cap, full MATH-500, ≥ 4 samples per problem, math-verify grader.
   - This answers whether the weights add anything once termination is equalised.
2. **Gradient LoRA at matched compute.** Train a rank-1 LoRA on the same two `down_proj` matrices, with the same budget the editor had (50 forward passes on GSM8K/MATH *train* problems, or the FLOP equivalent). Use (a) SFT on the base model's own short correct traces, and (b) an anti-repetition objective. Compare against the Astra adapter at matched scale.
3. **The known directional-ablation recipe, with no LLM editor.**
   - Find d as the difference of means of the layer-15/19 MLP outputs between looping and non-looping segments of base generations.
   - Pick the 64 columns with the largest |dᵀW_j| and apply `W ← (I − α·d·dᵀ)W` with α ∈ {1, 2, 4, 6}.
   - Report the cosine to Astra's d and the accuracy and loop curves. This tests whether an LLM editor is needed at all.
4. **Adapter-only experiments the LoRA form makes cheap.**
   - Dose-response in α, including > 1.5, since accuracy was still rising at 1.5 at the 8k cap.
   - A *timed* adapter that switches on only after N thinking tokens or once a loop is detected.
   - Composing it with the decoding fixes.
5. **Held-out benchmarks and side effects.**
   - GSM8K test, AIME 2024/2025 and IFEval, which the blog also reported.
   - A non-math regression check (e.g. MMLU subset, WikiText perplexity), since the edit reflects a residual-stream direction in two layers.
   - Problems kept disjoint from any data the editor saw.
6. **Presence-penalty sensitivity.** The blog's penalty of 1.5 is itself an anti-loop measure. Sweep 0 / 0.5 / 1.5 for base and edited to see how much of the base model's looping is protocol-dependent.

## Reproduce

```
cd ~/Documents/Dev/neural-harness
.venv/bin/python delta_to_lora.py        # diff + adapter + report.json
.venv/bin/python verify_adapter.py       # in-model equivalence + noise floor
.venv/bin/python bench_speed.py          # tokens/s
zsh run_p0.sh                            # all eval arms, resumable, then summarize.py
```
