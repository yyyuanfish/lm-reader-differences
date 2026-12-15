# When language models disagree about readers

An exploratory pilot and proposal for **Computational Cognitive Modeling of Language Processing**, prepared by Yuan Yu for 16–17 December 2026.

**Question:** if two language models describe the same reader differently, does that disagreement repeat when the reader reads other texts?

This repository contains the completed pilot analysis, numerical outputs, standalone result figures and reproducibility documentation. Presentation files and speaker materials are kept locally. The planned Qwen3/SmolLM3 scoring and hierarchical analysis have **not** been run. The completed pilot uses existing human eye movements and released GPT-2/XGLM surprisal scores. It makes no paid API calls and trains no model.

## Start here

- [How to explain each result figure / 图表讲解](docs/figure_walkthrough.md)
- [Exact methods and analysis decisions](docs/methods.md)
- [Consistency-check results](checks/verification.json) and [fresh-run reproduction record](checks/reproduction.json)

## What was done

1. Read two public files from the [Milsthen et al. MECO predictability project](https://osf.io/ehgxk/), checking the source versions with SHA-256 hashes.
2. Apply common L2/reading-time/score-availability filters and a minimum text-coverage rule.
3. Sample 120 eligible readers with a fixed seed. The analysis contains **109,363 reader–word observations, 1,583 usable word positions and 12 texts**.
4. Split complete texts into odd-numbered and even-numbered sets. Fit per-reader OLS models of log total fixation time in both sets.
5. Compare the cross-text correlations of GPT-2, XGLM and their equal-weight average. Separately estimate shared surprisal `M` and model contrast `D` in a joint regression.
6. Quantify uncertainty with 2,000 paired reader-bootstrap samples. Check 20 additional balanced text splits and predict new texts for the same readers.

The repository version was rerun directly from the original CSVs, without the earlier local pickle cache. Its summary and numerical result tables reproduced the values in the presentation exactly in the recorded environment.

## Pilot results

| Predictor | Cross-text correlation of estimated slopes | 95% reader-bootstrap interval |
| --- | ---: | ---: |
| GPT-2 | 0.34 | [0.17, 0.50] |
| XGLM | 0.07 | [−0.13, 0.27] |
| Equal-weight average | 0.23 | [0.04, 0.41] |
| Joint model contrast D | 0.03 | [−0.17, 0.25] |

Average minus GPT-2: **Δr = −0.12**, interval **[−0.19, −0.04]**. Averaging did not improve this pilot's slope stability over GPT-2. This result does not establish that averaging is generally harmful.

![Reader slope stability](figures/slope_stability.png)

The contrast estimate is near zero, but uncertainty is broad. It does not rule out stable model-specific reader effects. Every point below is one reader's estimated joint D slope in the two text sets, not a word or trial.

![Model-contrast reader slopes](figures/reader_contrast.png)

Held-out RMSE in natural-log milliseconds is 0.4995 for controls, 0.4975 for GPT-2, 0.4982 for XGLM, and 0.4975 for the average. The unrounded average and GPT-2 values differ only slightly. Across the 20 additional text splits, D correlations range from 0.013 to 0.195. These checks concern different questions from slope stability.

![Held-out prediction and split sensitivity](figures/prediction_and_splits.png)

## Reproduce the pilot

Tested with Python 3.12.16, numpy 2.3.5 and pandas 2.2.3. The source download is approximately 367 MB. Source data and large row-level outputs are excluded from Git.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_pilot.py
python scripts/export_results.py
python scripts/plot_results.py
python scripts/verify_artifacts.py
```

The downloader verifies exact file sizes and SHA-256 values in [data/manifest.json](data/manifest.json). A changed upstream file fails verification rather than silently changing the study. To use already downloaded files:

```bash
python scripts/download_data.py --verify-only --data-dir /path/to/data
python scripts/run_pilot.py --data-dir /path/to/data
```

`run_pilot.py` writes the complete local outputs to ignored `analysis_outputs/`. `export_results.py` copies small tables to `results/` and replaces source reader IDs with deterministic display labels R001–R120. It exports the scatter coordinates rounded to six decimals, matching the PowerPoint chart. Correlations use the unrounded coefficients.

## Figure reproducibility

[plot_results.py](scripts/plot_results.py) generates three standalone figures in PNG and SVG formats directly from the published result tables. The numerical values and all 120 scatter coordinates agree with the local presentation. The public repository contains the independent plots, not slide exports.

The verification script recomputes correlations, bootstrap intervals, paired differences and prediction summaries, checks plotting coordinates against the coefficients, and verifies the generated figure hashes. It runs without PPT or PDF files. Full coefficients are in [results/reader_slopes.csv](results/reader_slopes.csv).

## What this pilot cannot establish

- Separately estimated OLS slopes contain measurement error. Their correlation is not a latent reliability estimate.
- Bootstrap intervals resample readers and condition on the chosen texts. They do not account for new-text populations or site clustering.
- The coverage rule selects readers with enough observations in both initial halves.
- The release's precomputed outlier flags use all texts. Although prediction scaling uses training texts only, the prediction experiment remains a pipeline check, not an untouched test set.
- The 20 text splits overlap. They are sensitivity checks, not independent replications.
- No conclusion about Qwen, SmolLM, Astra, a cognitive mechanism or a causal effect follows from these baseline results.

The next study will test parameter recovery and fit a joint hierarchical model before interpreting reader-effect covariance/correlation. See [methods](docs/methods.md).

## Data and attribution

Human data and released model scores come from Milsthen, Raz, Kuperman and Siegelman, *Who Relies More on Context?* ([paper](https://doi.org/10.31234/osf.io/r265s_v1), [data and code](https://osf.io/ehgxk/)). Their preprocessing scripts informed this reanalysis; the new Python pilot is not an exact replication of their full paper. Raw upstream files and the source-to-display reader mapping are not redistributed here. See [data/README.md](data/README.md).

The repository documents a course proposal and exploratory analysis, not an accepted paper or an approved final research design.
