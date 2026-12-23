# Public export and reproducibility boundaries

This repository was exported from an allowlist into a new directory with no original Git history. The original working repository was not given a remote and was not pushed.

Included: experiment implementations, scientific plans and amendments, architecture/results documents, numerical analysis outputs and per-question final-answer/grade records. Derived per-question grading files, when supplied, were produced offline with the original scorer. No new inference was run for this export.

Excluded: unrelated private integration projects, personal note/application data, original credential integration, credentials and configuration files, local storage and spend journals, agent/conversation transcripts, full call/message streams, scratch/build logs, large model checkpoints and activation caches. Raw generated-text dumps are also omitted from the small-model study; archived per-question scores and fresh-test repetition flags remain.

Copies of plans/results may have local paths and unrelated contact addresses redacted. Such copies are identified as sanitized, not presented as byte-identical private originals. No reported accuracy, budget, question count or statistical result was changed by privacy sanitization.

## Adapter and omitted model inputs

The 37,432-byte adapter is included. Full pretrained/edited checkpoints are not. Its origin, modifications and upstream CC BY 4.0 / Apache 2.0 notices are recorded in THIRD_PARTY_NOTICES.md. The root MIT license applies only to original harness code, not to all third-party material.

`tools/verify_blog_numbers.py` recomputes the post's key numeric claims from the supplied records using only the standard library. Fresh inference requires separately obtained public model/data inputs and the original MLX dependencies. Original reporting code that reads omitted text dumps or activation arrays requires regenerating those inputs; the archived results do not silently substitute new data.

## Release checks

Before the initial public commit, all included text/JSON records were checked for private usernames, absolute home-directory paths, unrelated integration references, unexpected email addresses and structured credential values. Gitleaks 8.30.1 was run with full redaction; no secret findings remained. Matches for `token` in the numerical records are token counts/budgets, not authentication values. Credential-variable names and literal redaction/detection prefixes in safety code are configuration or protection logic, not credentials.

The fresh release commit identifies the distributed files; the maintainer keeps per-file SHA-256 checksums outside the public tree. Third-party notices and license text are preserved. Validation/scan reports with local execution paths are kept outside this public tree.

## Added on 23 December 2026

This update adds the option to run on rigel (`harness/generate_rigel.py`, `verify_rigel.py` and `--engine` in `run_eval.py` and `sd1/run_arm.py`) and four new runs in `runs/engines/`. Unlike the original export, these four runs are new inference. They were made for the speed comparison in the README, and no result of the essay rests on them. No earlier record was changed. The full generated texts of the new runs are left out, like all others. The secret scan was repeated on the whole tree, the other checks on the new and changed files, see SCAN_RESULTS.md.
