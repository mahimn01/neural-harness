# Neural harness: Can a small AI model repair itself?

Companion artifacts for [Can a small AI model repair itself?](https://mahimn.dev/essays/can-a-small-ai-model-repair-itself), by Mahimn Patel, November 2026.

A local Apple/MLX replication of the Qwen3.5-0.8B loop-fixing edit, plus preregistered diagnosis tests. This is a sanitized export with fresh history. It is not a claim that every possible small-model self-repair system must fail.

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

## Primary research sources

- [Takehi, Teoh, Zhang and Khattab](https://rikiyat.github.io/blog/weight-space-programming/).
- [Original protocol/logs README](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md) and [result variants](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/eval/RESULTS_excerpt.md).
- [Independent checkpoint rerun](https://huggingface.co/ML-Intern-lab/Qwen3.5-0.8B-weight-space-programming).
- [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-0.8B), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [Arditi et al.2024](https://arxiv.org/abs/2406.11717).

## Licenses

Original harness code is MIT. The adapter, adapted grader and third-party benchmark/score records retain their upstream licenses and attribution. In particular the original weight edit/data are CC BY 4.0 and the Qwen base is Apache 2.0; they are not relabelled as solely MIT. Full notices and license copies are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`.
