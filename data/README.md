# Input data

Source project: https://osf.io/ehgxk/ . Paper: https://doi.org/10.31234/osf.io/r265s_v1 . Retrieved 15 December 2026.

`manifest.json` identifies the exact two files used by the pilot:

- `Mecol2_ready.csv`: reader–word records and released preprocessing fields, 367,050,151 bytes.
- `surprisal_mecol2.csv`: word-position scores including GPT2, XGLM and Cloze, 156,506 bytes.

Use `python scripts/download_data.py` to download and verify them. Raw data are not included in Git. Consult the source project for attribution and terms governing the upstream data.

The analysis uses `uniform_id` for readers and `unique_id` for text-specific word positions. The merge must be many-to-one, and each reader/word pair must be unique. `dur` is total fixation time in milliseconds; `freq` is the release's log10 word frequency. The pipeline reads `GPT2_res` and `XGLM_res` to require the same available/retained rows, but uses raw GPT2/XGLM scores with separate lexical controls in the regressions. `Cloze` is joined for provenance but is not analyzed in this pilot.

No model weights, credentials, participant names or local analysis caches are needed to reproduce the pilot.
