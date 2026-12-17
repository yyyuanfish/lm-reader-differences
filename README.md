# Are you a GPT-2 reader?

An exploratory pilot and proposal for **Computational Cognitive Modeling of Language Processing**, prepared by Yuan Yu for 16–17 December 2026.

**Which reader differences carry over to new passages?** We tested how much model-specific responses add beyond general sensitivity to unexpected words.

[Hierarchical model and recovery study](docs/hierarchy.md) · [Code](scripts/hierarchy) · [Aggregate tables](results/hierarchy) · [Figures](figures/hierarchy)

Across 871 MECO L2 readers, the general response was predictable on held-out passages under two noise specifications (r = 0.242 and 0.241). The GPT-2/XGLM contrast changed from 0.024 to −0.009 after accounting for general sensitivity. The Qwen2.5/SmolLM contrast stayed near zero. These correlations compare reader slopes. Word-level prediction is a separate test.

![Held-out passage estimates and conditional reader intervals](figures/hierarchy/held_out.png)

In 10,000 simulated data sets, a one-step estimator often missed weak model-specific differences. Fifteen separate full likelihood fits checked its behavior. Treat the detection rates as design-specific. The [noise stress test and split check](docs/hierarchy.md#what-if-we-underestimate-noise) explain why a reader-by-passage effect remains uncertain.

## Earlier pilot studies

[Illustrated study guide and results](docs/study-guide.md) · [Parameter recovery results](docs/recovery.md) · [Original protocol](plan/parameter-recovery.md)

The four-model pilot uses 871 readers and 791,855 observations. The recovery study uses these data to compare two ways of increasing the number of observations. Earlier analyses remain below for comparison.

This repository contains the completed pilot analysis, numerical outputs, standalone result figures and reproducibility documentation. Presentation files and speaker materials are kept locally. The original pilot uses existing human eye movements and released GPT-2/XGLM scores. The follow-up scores GPT-2 attention, Qwen2.5-0.5B and SmolLM-135M. The larger Qwen3/SmolLM3 pair remains untested. It makes no paid API calls and trains no model.

## Does word selection improve individual prediction?

[Word selection experiment](docs/word-selection.md) · [Protocol](plan/word-selection.md) · [Code](scripts/selection) · [Results](results/selection)

With the same number of training records, giving priority to words where the models disagree changed the correlation of disagreement slopes by +0.014 for GPT-2/XGLM and −0.022 for Qwen2.5/SmolLM. Both paired reader intervals included zero.

![Cross-text consistency at equal word counts](figures/selection/reliability.png)

For GPT-2/XGLM the incremental benefit of a personal disagreement slope rose by 0.00092 percentage points. The change was sensitive to which passages supplied the training data. With the second pair the enriched sample selected no personal adjustment. All analyses reuse the same 12 English passages.

## More readers or more words per reader?

With a **hypothetical true correlation of 0.60** and a true slope SD of 0.03, the estimated cross-text correlation for GPT-2 surprisal averaged 0.332 over 500 simulations. Doubling the readers reduced variation across runs and left the average at 0.333. Doubling independent information per person raised it to 0.427. When the true correlation was zero, more readers gave lower estimation error in the tested scenarios.

![Simulation at an equal total observation count, showing the mean correlation and its variability across runs](figures/recovery/allocation.png)

Reusing the real records at roughly the same total count, we obtained mean r = 0.198 for 870 readers at half length versus 0.331 for 435 readers at full length. The model contrast gave mixed results across pairs. The [full report](docs/recovery.md) distinguishes simulated recovery from observed consistency and explains how equally stable responses can produce different measured correlations.

[Aggregate results](results/recovery) · [Reproduction steps](docs/recovery.md#method-and-reproducibility) · [Completed selection experiment](docs/word-selection.md)

## What should we personalize?

[Methods, results and reproduction](docs/alignment.md) · [All tables](results/alignment) · [Analysis scripts](scripts/alignment) · [Figures](figures/alignment)

Using 871 MECO L2 readers and 791,855 matched reader–word observations, I tested whether a reader’s response to a predictor recurs on other passages and whether adapting that response helps predict the same reader’s times on new passages. The comparison includes two LM pairs and two GPT-2 measures. I excluded the second word in each passage from the previous pilot so the entropy calculation always has at least two earlier tokens.

![Reader slope consistency and held-out prediction gain](figures/alignment/main.png)

- Selecting a single model by reader gave weak cross-text agreement. Of 871 readers, 405 switched between GPT-2 and XGLM and 440 switched between Qwen2.5 and SmolLM when in-sample relative fit was re-estimated on the other six passages.
- Adapting sensitivity to the **mean** standardized surprisal lowered held-out log-time RMSE by 0.073% and 0.059% relative to the respective shared-slope models. Personalizing the contrast alone yielded 0.001% and 0.000%. These are small reductions.
- Conditional GPT-2 surprisal slopes were more consistent than normalized attention entropy slopes (r = 0.332 versus 0.113). Adding entropy to a surprisal-only prediction model did not give a consistent gain across the two holdout designs.

These analyses probe the same materials. Reader intervals hold passages and fitted predictions fixed. The compact models use 4-bit base weights. Estimated slopes are noisy, and the data do not establish reader types or a causal mechanism. The 871-reader pilot below used a slightly larger set of word positions.

## Earlier expanded pilot on 796,603 records

**871 readers · 796,603 reader–word observations · 1,583 distinct word positions · 12 English passages.** The 120 pilot readers are included. An explicit coverage audit excluded two of the original 873 candidates who lacked one text set. Neither was in the pilot. Every model uses the same observations.

**RQ1. Does the response to model disagreement recur across passages?** After holding mean standardized surprisal constant, reader slopes for the signed GPT-2 versus XGLM contrast correlate weakly across whole-text sets. The fixed-split estimate is **r = 0.090 [0.020, 0.162]**. In the additional 751 readers alone it is 0.100 [0.026, 0.174]. All intervals here resample readers and condition on the passages. Error in individual slopes may attenuate their correlation.

![One point represents a reader's slopes on two sets of passages](figures/expanded_contrast.png)

Across all **462** unordered six-versus-six partitions, the median contrast correlation was **0.101**, with range **0.027–0.163**. The same 12 texts appear in every partition. This exploratory check measures sensitivity to regrouping. It does not yield 462 independent replications.

![Counts for all 462 text splits](figures/expanded_splits.png)

**RQ2. Does averaging improve the result?** The answer depends on which outcome matters. Shared-slope prediction uses training reader intercepts and tests the other six texts. Stability uses separate slopes for each person and text set.

| Score | Slope correlation | 95% reader interval | Held-out log density gain per 1,000 observations (nats) |
|---|---:|---:|---:|
| GPT-2 | 0.337 | [0.272, 0.399] | 4.597 |
| XGLM | 0.226 | [0.152, 0.297] | 4.093 |
| Equal-weight mean | 0.305 | [0.235, 0.373] | 5.072 |

Averaging gained only **0.47 nats per 1,000 predictions** over GPT-2. This descriptive difference has no uncertainty interval and the released outlier flags use all passages. The paired stability difference was **−0.032 [−0.064, −0.001]** versus GPT-2 and **+0.079 [0.046, 0.112]** versus XGLM. The average ranked below GPT-2 in 459 partitions and above XGLM in all 462. These estimates concern observed slopes and cannot establish a stable cognitive trait.

![Prediction and reader stability favor different choices](figures/population_prediction.png)

![Same measures for the original and expanded cohorts](figures/expanded_stability.png)

[Expanded methods and figure guide / 扩样说明](docs/expanded.md) · [Numerical results](results/expanded) · [Checks](checks/expanded.json) · [Evidence and model cards](docs/literature_evidence_map.md) · [Analysis history](plan/progress.md)

### Reproduce the expansion

Run these commands from the repository root using Python 3.12 and the packages in requirements.txt. The checked-in original pilot results serve as the 120-reader comparison. Local files containing source IDs stay in ignored folders.

```bash
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_pilot.py --sample-size 0 --require-complete-coverage --skip-row-export --output-dir analysis_outputs/expanded
python scripts/run_expanded_checks.py
python scripts/check_materials.py
python scripts/plot_expanded.py
python scripts/verify_expanded.py
```

The analysis used NumPy 2.3.5 and pandas 2.2.3. The expanded figures were rendered with Matplotlib 3.10.7. The pinned 3.10.8 used for the original pilot may give different image bytes. The plot script updates the manifest on each render.

## Original 120-reader pilot archive

- [How to explain each result figure / 图表讲解](docs/figure_walkthrough.md)
- [Exact methods and analysis decisions](docs/methods.md)
- [Consistency-check results](checks/verification.json) and [fresh-run reproduction record](checks/reproduction.json)

### What was done in the first pilot

1. Read two public files from the [Milsthen et al. MECO predictability project](https://osf.io/ehgxk/), checking the source versions with SHA-256 hashes.
2. Apply common L2/reading-time/score-availability filters and a minimum text-coverage rule.
3. Sample 120 eligible readers with a fixed seed. The analysis contains **109,363 reader–word observations, 1,583 usable word positions and 12 texts**.
4. Split complete texts into odd-numbered and even-numbered sets. Fit per-reader OLS models of log total fixation time in both sets.
5. Compare the cross-text correlations of GPT-2, XGLM and their equal-weight average. Separately estimate shared surprisal `M` and model contrast `D` in a joint regression.
6. Quantify uncertainty with 2,000 paired reader-bootstrap samples. Check 20 additional balanced text splits and predict new texts for the same readers.

The repository version was rerun directly from the original CSVs, without the earlier local pickle cache. Its summary and numerical result tables reproduced the values in the presentation exactly in the recorded environment.

### Pilot results for 120 readers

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

### Reproduce the original pilot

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

### Original figure reproducibility

[plot_results.py](scripts/plot_results.py) generates three standalone figures in PNG and SVG formats directly from the published result tables. The numerical values and all 120 scatter coordinates agree with the local presentation. The public repository contains the independent plots, not slide exports.

The verification script recomputes correlations, bootstrap intervals, paired differences and prediction summaries, checks plotting coordinates against the coefficients, and verifies the generated figure hashes. It runs without PPT or PDF files. Full coefficients are in [results/reader_slopes.csv](results/reader_slopes.csv).

### What this pilot cannot establish

- Separately estimated OLS slopes contain measurement error. Their correlation is not a latent reliability estimate.
- Bootstrap intervals resample readers and condition on the chosen texts. They do not account for new-text populations or site clustering.
- The coverage rule selects readers with enough observations in both initial halves.
- The release's precomputed outlier flags use all texts. Although prediction scaling uses training texts only, the prediction experiment remains a pipeline check, not an untouched test set.
- The 20 text splits overlap. They are sensitivity checks, not independent replications.
- No conclusion about Qwen, SmolLM, Astra, a cognitive mechanism or a causal effect follows from these baseline results.

The [parameter recovery study](docs/recovery.md) followed this pilot. The [hierarchical measurement analysis](docs/hierarchy.md) followed the recovery and selection studies.

## Data and attribution

Human data and released model scores come from Milsthen, Raz, Kuperman and Siegelman, *Who Relies More on Context?* ([paper](https://doi.org/10.31234/osf.io/r265s_v1), [data and code](https://osf.io/ehgxk/)). Their preprocessing scripts informed this reanalysis; the new Python pilot is not an exact replication of their full paper. Raw upstream files and the source-to-display reader mapping are not redistributed here. See [data/README.md](data/README.md).

The repository documents a course proposal and exploratory analysis, not an accepted paper or an approved final research design.
