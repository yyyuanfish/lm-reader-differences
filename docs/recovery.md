# More readers or more words per reader?

**Follow-up.** The [hierarchical model and recovery study](hierarchy.md) extends this earlier analysis. Its primary prediction target is an individual slope on a held-out passage.

**Exploratory parameter recovery study · 17 December 2026**

When the aim was to recover a positive cross-text correlation from estimated reader slopes, **more usable words per reader reduced underestimation** in our main simulations. **More independent readers reduced variation across repeated studies.** Which design did better depended on the target. When the true correlation was zero, extra readers yielded lower estimation error.

[Observed study](alignment.md) · [Original protocol](../plan/parameter-recovery.md) · [Scripts](../scripts/recovery) · [Aggregate outputs](../results/recovery) · [Next test](#next-test)

## What we measured

The [MECO L2 pilot](study-guide.md) has 871 readers, 791,855 valid reader–word observations and 1,574 distinct word positions in 12 English passages. The outcome is log total fixation time on fixated words. The same readers contribute data to two disjoint sets of passages. For each person and set we fit a regression with passage intercepts, length, frequency, position and two target predictors. We then correlate the estimated slopes between sets across readers.

- For GPT-2 and XGLM, then Qwen2.5-0.5B and SmolLM-135M, M is half the sum of standardized word surprisals. D is half their signed difference. A D slope measures sensitivity to this contrast conditional on M.
- For GPT-2 alone, S is standardized surprisal and H is standardized normalized attention entropy. We estimate both together.

We compared how well this procedure recovers a known population correlation ρ. The simulation evaluates the continuous slopes. It does **not** simulate which model wins, the proportion of switches, or the improvement in held-out prediction error.

![Simulation workflow with example settings for correlation and slope spread](../figures/recovery/workflow.png)

## 1. Expanding the sample at equal observation counts

The example sets both true correlations to **0.60** and the across-reader standard deviation of each true slope to **0.03** in log-time units per predictor unit. These are hypothetical settings. The simulated GPT-2 mean rounds to 0.332, coincidentally the same as the real correlation. That agreement cannot identify the real latent correlation.

![Mean correlations for GPT-2 surprisal and the GPT-2/XGLM contrast, with the spread across repeats for surprisal](../figures/recovery/allocation.png)

Each entry is the mean estimated r over 500 runs. The alternatives each have 1,583,710 effective observations. Counts per person are rounded averages.

| Response | Current, 871 × 909 | 1,742 × 909 | 871 × 1,818 |
|---|---:|---:|---:|
| GPT-2 surprisal | 0.332 | 0.333 | 0.427 |
| GPT-2 attention entropy | 0.343 | 0.344 | 0.436 |
| GPT-2/XGLM M | 0.320 | 0.319 | 0.417 |
| GPT-2/XGLM D | 0.086 | 0.085 | 0.149 |
| Qwen2.5/SmolLM M | 0.340 | 0.340 | 0.434 |
| Qwen2.5/SmolLM D | 0.055 | 0.057 | 0.103 |

For S, **SD across runs** was 0.029, 0.021 and 0.027, respectively. **Root mean squared error relative to ρ** was 0.270, 0.268 and 0.175. The first quantity measures fluctuation around the simulation mean. The second includes its distance from 0.60. These units are correlation units. The prediction test in the original study used log reading times.

Each added participant has independent true slopes and errors and uses an existing design and noise profile. Doubling words halves the slope error covariance, as would a second equally informative set of independent measurements with the same structure. Copying records would add no information. This idealized scenario does not model fatigue, adjacent-word dependence, new topics, dropout, or the relative cost of recruiting and testing. No new readers or passages were collected.

### How sensitive is that conclusion?

In [budgets.csv](../results/recovery/budgets.csv), filter on `budget=expand`. Across six measures, two scaling rules and four slope spreads, doubling words had lower estimated RMSE in all 144 comparisons with ρ in {0.30, 0.60, 0.90}. More readers had lower SD across runs in all 192 comparisons, and lower RMSE in all 48 zero-correlation settings. These are correlated comparisons using shared random draws. Some differences at low signal are smaller than their Monte Carlo error. They provide no universal allocation rule.

A second comparison starts with a balanced within-passage thinning of the design. The `restore` rows compare giving 1,742 independent readers the complementary half-designs versus giving 871 readers the full design, for exactly 791,855 observations either way. More words gave lower estimated RMSE in 143 of 144 positive settings. The primary and secondary comparisons concern the uncorrected Pearson correlation of fitted slopes. An estimator accounting for slope errors could change the trade-off.

## 2. Checking the direction in real fixation times

![Observed correlations using half the records for 870 readers or all the records for 435 readers](../figures/recovery/real-records.png)

**Within passages.** We randomly retained about half the available rows in each reader–passage cell and refit the regressions. For each comparison we used 870 readers at half length and a random subset of 435 at full length. We kept the original eligible cohort and required the totals to match within 0.5%. The arms averaged 395,471 and 395,511 rows. The 500 comparisons come from 50 partitions, both complements and five reader allocations per partition side. They overlap and reuse the original data. No additional observations were collected.

For GPT-2 S, 435 readers with half their data gave mean r = 0.196. Adding people took it to 0.198 and restoring words to 0.331. S and both M estimates were higher for full records in all 500 comparisons. For D the corresponding proportions were 78.0% and 41.2%. The compact-pair D remained near zero. These results measure changes in the observed correlation. The true value is unknown in real data. [All six outcomes and descriptive quantiles](../results/recovery/observed_thinning.csv)

**Whole passages.** Only 144 readers had valid observations in all 12 passages. We took all 400 choices of three of six passages per side. Each comparison used 864 reader–passages, either 144 people × 6 texts, or 72 people × 12 texts. For the latter, we averaged estimates from two random complementary groups of 72. Both arms had the same mean observation count across assignments. For S, the mean r was 0.270 versus 0.411. The longer condition was higher in 394 of 400 assignments. This selected subset cannot represent all readers, and the assignments share passages. [All metrics](../results/recovery/whole_passages.csv)

## 3. Can two equally stable effects look different?

All gaps are the first correlation minus the second. The real column comes from the [paired pilot estimates](../results/alignment/stability_contrasts.csv). Each simulation column is a mean over 500 runs at the current sample size, with both population correlations fixed at 0.60.

![Real gaps and simulated gaps under equal slope spread or matched signal](../figures/recovery/effect-scaling.png)

| Comparison | Real gap | Same slope SD, mean gap | Runs at least as large as real | Matched impact, mean gap |
|---|---:|---:|---:|---:|
| GPT-2/XGLM M − D | 0.218 | 0.234 | 326/500 | 0.030 |
| Qwen2.5/SmolLM M − D | 0.343 | 0.285 | 50/500 | 0.001 |
| GPT-2 S − H | 0.219 | −0.011 | 0/500 | 0.0003 |

The estimated slope can be much noisier for D because the two models often agree. After adjustment, the pooled predictor SDs are 0.841 and 0.352 for M and D in the first pair, and 0.904 and 0.257 for the second pair. With the same slope spread, D contributes much less unique variation. Under matched impact we increase D’s slope spread so its product with the residual predictor SD equals M’s. This makes the average gap much smaller. It also changes the hypothesis. Neither rule estimates the true slope spreads from these data.

The entropy comparison behaves differently. S and H have similar residual spreads. Equal slope SD rarely produces the observed gap in this example. Under a separate Gaussian stress test with slope SDs 0.03 for S and 0.01 for H, **385/500** gaps were at least as large as observed, even at equal ρ. A difference in the size of reader effects can mimic a difference in stability. Under rough moment-based scaling the first pair yielded **55/500**. These frequencies are scenario checks. They are neither p-values nor probabilities that a theory is true. Zero occurrences in 500 draws cannot rule out an event.

[Gap estimates](../results/recovery/gaps.csv) · [Predictor scales and noise](../results/recovery/calibration.csv) · [Noise and unequal-spread checks](../results/recovery/noise_checks.csv)

## Method and reproducibility

We used seed 20261217 and 500 replicates per condition. Within each predictor, draw independent standard normal u and v for each simulated reader. Set the centered true slopes to τu and τ(ρu + √(1 − ρ²)v). Predictors have independent latent slopes in the main experiment. Means drop out of Pearson r. The model conditions on the observed design, missing rows and per-reader residual variance. It does not simulate whether a word was skipped.

For the Gaussian simulations, we draw joint slope errors from the target block of σ²(XᵀX)⁻¹ for each reader and passage set. This is the exact conditional least-squares distribution under independent Gaussian residuals within each fit. We retain both slopes’ error covariance. In three direct checks per comparison, we also generated new log times row by row and refitted each regression. Across 15,678 explicit synthetic fits, the largest absolute discrepancy was below 2 × 10⁻¹³. All six observed correlations agreed with the original analysis within 10⁻⁹. [Verification and versions](../results/recovery/verification.json)

The grid includes slope SDs 0.01, 0.02, 0.03, 0.05 and correlations 0, 0.30, 0.60, 0.90, plus opposite-order controls. For `same_signal`, τ for the second predictor is rescaled by the ratio of the pooled residualized predictor SDs at the original design. A noise-only check sets both slope spreads to zero and leaves the true r undefined. Stress tests resample centered, rescaled residuals within reader and set, or give a shared word shock 10% of residual variance. These checks focus on gaps for the original sample. The larger-sample projections use the Gaussian assumptions.

Run the [alignment preparation](alignment.md#reproduction) through the design and reliability steps first. From the repository root, using Python 3.12, NumPy 2.3.5 and pandas 2.2.3, run

```bash
python3 scripts/recovery/designs.py
python3 scripts/recovery/simulate.py
python3 scripts/recovery/real_check.py
python3 scripts/recovery/passage_check.py
python3 scripts/recovery/check_noise.py
```

Use `--data-dir PATH` on the first command if the downloaded files live outside `data/`. The scripts store intermediate arrays locally under `analysis_outputs/`. Only aggregate outputs are published. To reproduce the first table, select `budget=expand`, `mode=same_slope`, `true_r=0.6` and `tau_ref=0.03` in [budgets.csv](../results/recovery/budgets.csv).

- [Estimates](../results/recovery/estimates.csv) gives bias and RMSE versus the population target, and separately versus each realized true sample correlation. Quantiles describe the simulated runs. The optional oracle diagnostic subtracts known average error variance, flags invalid corrected correlations and reports conditional RMSE only when valid. It is excluded from our decision rule.
- [Budgets](../results/recovery/budgets.csv) records paired squared-error differences, people minus words, with Monte Carlo standard errors. A positive value favors more words. [Gaps](../results/recovery/gaps.csv) compares each simulated gap with the unrounded observed gap. With 500 runs the maximum Monte Carlo SE of a fraction is about 2.2 percentage points.
- Relative to the [original plan](../plan/parameter-recovery.md), the study adds the intermediate 0.02 scale, explicit equal-observation budgets, real-data thinning and a whole-passage check. This is exploratory work following inspection of the observed data.

## Next test

The [word selection experiment](word-selection.md) has now been run. The original work plan below records the intended comparisons. See the [updated timeline](word-selection.md#remaining-work) for the work that remains.

1. **Week 1.** Fix the primary comparison as GPT-2/XGLM D, with M as a reference. Specify a fixed word count, minimum coverage per passage, control variables, target correlations and a second model pair as a check.
2. **Week 2.** Within training passages compare random samples against samples enriched for large absolute model differences, keeping both contrast signs. Match word length, frequency and position. Select using word features only. Compare slope error and correlation recovery at equal counts, including the zero-correlation case.
3. **Week 3.** Test whether the estimated personal adjustment improves prediction on unselected, held-out whole passages. Compare against shared slopes and reader-specific lexical controls. Check previous-word surprisal and report any loss of generality under enrichment.
4. **Week 4.** Write up all comparisons and reproduce the results. A subsequent study tested a hierarchical measurement model and weak-effect recovery. New texts would be needed for an independent replication.
