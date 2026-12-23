# Neural harness: Can a small AI model repair itself?

Companion artifacts for [Can a small AI model repair itself?](https://mahimn.dev/essays/can-a-small-ai-model-repair-itself), by Mahimn Patel, November 2026.

A local Apple/MLX replication of the Qwen3.5-0.8B loop-fixing edit, plus preregistered diagnosis tests. This is a sanitized export with fresh history. It is not a claim that every possible small-model self-repair system must fail.

**New in December 2026: the harness is faster.** It can now run on [rigel](https://github.com/mahimn01/rigel), my own engine for the Mac's GPU. In two full runs of 100 problems, it took less than half the time it needs with mlx-lm. [Times and how to use it](#faster-runs-with-rigel)

## Map to the post

- [Phase-zero results and exact decoding settings](RESULTS-P0.md).
- [Diagnosis preregistration](PREREG-SD1.md) and [diagnosis results](RESULTS-SD1.md).
- [54/100 edited at 32k](runs/edited_32k.jsonl), [43/100 thinking off at 8k](runs/base_nothink.jsonl), [39/100 forced-exit base](runs/base_budget6k.jsonl), [42/100 forced-exit edit](runs/edited_budget6k.jsonl).
- Fresh 100: [base](runs/sd1/gen/test__base__s0.jsonl), [edited](runs/sd1/gen/test__astra__s0.jsonl), [statistics and diagnosis summary](runs/sd1/report.json).
- [Statistical candidate](runs/sd1/cond/A.json); [37,432-byte adapter](adapters/astra_loop_fix/adapter_model.safetensors), [configuration](adapters/astra_loop_fix/adapter_config.json), [conversion/rounding report](adapters/astra_loop_fix/report.json).
- Independent reference results on the same subset are in [the upstream per-problem score file](models/edited/eval/scores_edited_math500.json); subset IDs are [here](runs/subset_ids.json). The 56.2% comparator is the independent rerun, not the MIT headline 48.1% on the full benchmark.

## Reproduce without inference or network

Python 3.10+ and the standard library:

```sh
python tools/verify_blog_numbers.py
```

This reports archived accuracies, cap settings, matched-pair significance, held-out loop counts, independent-reference subset accuracy, adapter byte size and diagnosis summaries. It does not load models or call an API.

The original inference code is in `run_eval.py`, `harness/` and `sd1/`. A fresh inference replication requires Apple Silicon, MLX/mlx-lm, numpy and datasets, plus separately downloaded base/edited public checkpoints. Inspect the exact fixed settings in RESULTS-P0.md before running anything. The base and edited model repositories are https://huggingface.co/Qwen/Qwen3.5-0.8B and https://huggingface.co/ML-Intern-lab/Qwen3.5-0.8B-weight-space-programming. Store downloaded checkpoints locally under `models/base` and `models/edited`; model weights are not included in this repository.

Raw generated-text dumps and agent conversations are not distributed. The original `summarize.py` can recompute repetition detection after a new local generation run creates its text dumps; archived summaries and fresh-test per-question loop flags are supplied here. Diagnosis activations, intermediate arrays, full model checkpoints and personal execution logs are omitted. See [SANITIZATION.md](SANITIZATION.md).

## Faster runs with rigel

One run gives the model 100 math problems. I timed two kinds of run, each once with mlx-lm and once with rigel:

| | Engine | Time | Tokens per second | Right answers |
|---|---|---|---|---|
| Thinking off | mlx-lm | 6 min 46 s | 809 | 43 of 100 |
| | rigel | 3 min 9 s | 1,728 | 49 of 100 |
| Thinking on | mlx-lm | 16 min 4 s | 831 | 6 of 100 |
| | rigel | 6 min 41 s | 1,985 | 8 of 100 |

A token is a word or a piece of one. In tokens per second, rigel was 2.1 times as fast with thinking off and 2.4 times with thinking on. The harness works on 32 problems at the same time, and the speed counts all of them together.

This was on 23 December 2026, on a Mac Studio with an M1 Max, 32 GB of memory and macOS 27.2. Nothing else used the GPU, and loading the model is not counted. It was the base model, without the repair. The records are in [`runs/engines/`](runs/engines).

Part of the gain comes from this harness's own sampling code (`harness/sampling.py`). In a short test it took almost a quarter of mlx-lm's time, and rigel has the same thing built in. rigel's own page compares the engines on a simpler job, and there rigel is 1.7 times as fast.

### Are the answers as good?

The engines draw different random numbers and round differently, so they write different texts, just as two seeds do. The differences in right answers are small enough to be chance (McNemar test, p = 0.29 and 0.75). So is the difference in loops: with thinking on, 65 texts ended in one with mlx-lm and 56 with rigel (p = 0.14).

**The results of the essay have not changed.** They all come from mlx-lm. The two mlx-lm runs in the table repeat [`base_nothink`](runs/base_nothink.jsonl) and [`base`](runs/base.jsonl) from November, and all 200 texts came out word for word the same. In November they took 8 min 17 s and 24 min 30 s, because MLX was slower then and the second run almost stood still for some minutes near its end.

### Try it

You need a Mac with an Apple chip, macOS 15 or newer, Apple's command line tools (`xcode-select --install`) and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/mahimn01/neural-harness
cd neural-harness
uv venv --python 3.12
uv pip install mlx==0.33.0 mlx-lm==0.32.2 datasets git+https://github.com/mahimn01/rigel@7d4902ce00cfef9e719df087c0a3e797dfcddd3b
.venv/bin/hf download Qwen/Qwen3.5-0.8B --local-dir models/base
.venv/bin/python verify_rigel.py
```

The last line takes about 15 seconds and checks that the two engines agree. These are the four runs of the table, in the same order:

```sh
.venv/bin/python run_eval.py --arm base --no-thinking --tag nothink_mlx
.venv/bin/python run_eval.py --arm base --no-thinking --tag nothink_rigel --engine rigel
.venv/bin/python run_eval.py --arm base --tag think_mlx
.venv/bin/python run_eval.py --arm base --tag think_rigel --engine rigel
```

`--tag` names the result files in `runs/`. Always give one, because without it a run with mlx-lm replaces the essay's records. `sd1/run_arm.py` also takes `--engine rigel`.

mlx-lm is still the default. Use it to compare merged with unmerged adapters, because rigel always adds an adapter into the weights before it starts. The other differences are listed at the top of [`harness/generate_rigel.py`](harness/generate_rigel.py).

## Primary research sources

- [Takehi, Teoh, Zhang and Khattab](https://rikiyat.github.io/blog/weight-space-programming/).
- [Original protocol/logs README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md) and [result variants](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/eval/RESULTS_excerpt.md).
- [Independent checkpoint rerun](https://huggingface.co/ML-Intern-lab/Qwen3.5-0.8B-weight-space-programming).
- [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-0.8B), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [Arditi et al.2024](https://arxiv.org/abs/2406.11717).

## Licenses

Original harness code is MIT. The adapter, adapted grader and third-party benchmark/score records retain their upstream licenses and attribution. In particular the original weight edit/data are CC BY 4.0 and the Qwen base is Apache 2.0; they are not relabelled as solely MIT. Full notices and license copies are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`.
