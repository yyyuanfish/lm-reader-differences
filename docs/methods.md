# Original pilot methods for 120 readers

**Follow-up.** The [hierarchical model and recovery study](hierarchy.md) extends this earlier analysis. Its primary prediction target is an individual slope on a held-out passage.

See [the expanded methods](expanded.md) for the 871-reader run, the coverage audit and the new prediction benchmark.

This document describes the **completed exploratory OLS pilot**. Subsequent studies scored additional models and fitted a hierarchical measurement model. Code: [run_pilot.py](../scripts/run_pilot.py). Results: [pilot_summary.json](../results/pilot_summary.json).

## Data and inclusion

The source release contains 1,384,371 rows and 1,201 readers. Excluding rows with language labels `en` and `en_uk` gives 1,106 L2 readers and 1,266,855 rows. Join raw GPT2/XGLM/Cloze scores by `unique_id`, with a many-to-one assertion.

Apply all of the following to every model comparison:

- Nonmissing `dur`, `length`, `freq`, `GPT2`, `XGLM`, `GPT2_res` and `XGLM_res`.
- `0 < dur < 2000` ms.
- `80 < firstfix.dur < 800` ms.
- `firstrun.dur < 1000` ms.
- `wordnum > 1`, excluding word-position IDs `A69` and `K15`.

These rules retain 924,923 rows from 1,106 L2 readers. The outcome is conditional on a valid fixation and includes rereading. It does not model skipping.

Set A contains texts 1, 3, 5, 7, 9 and 11. Set B contains 2, 4, 6, 8, 10 and 12. Readers need at least 180 retained rows and at least three texts in each initial half. The historical selection produced 873 candidates because the minimum operator skipped missing halves. Two of those candidates lacked one half. Both fell outside the sample of 120. The expanded analysis explicitly requires both halves, yielding 871 eligible readers. Use numpy's default random generator with seed 20261215 to sample 120 without replacement from the sorted historical candidate IDs.

The resulting sample has 109,363 records, 1,583 distinct word positions, 12 texts and 24 language/site labels. Median records per reader: 890. Minimum records in either half: 223. The published display labels R001–R120 preserve the same row ordering without distributing the original reader IDs.

## Outcome and predictors

Use `y = ln(dur)` in natural-log milliseconds. Standardize GPT2, XGLM, length, frequency and word position using the sample's distinct word positions, each counted once, with population standard deviation (`ddof=0`). For this descriptive stability analysis, both text halves share this word scale.

Let `zA = z_GPT2`, `zB = z_XGLM`, `M = (zA + zB)/2`, and `D = (zA - zB)/2`. A positive D means that GPT-2 assigns greater standardized surprisal than XGLM. M and D are predictors, not categories of readers or probabilities. Their equal-weight average is not a normalized language-model distribution.

The two word predictors correlate at 0.751682. D's standard deviation is 0.352362 on the chosen scale. Its smaller variation is relevant to the precision of the D slope.

## Per-reader regressions

For each reader and text set, fit OLS using `numpy.linalg.lstsq`:

```text
log TFT = intercept + z_length + z_freq + z_wordnum + text indicators + predictor
```

Fit separate versions for `predictor = z_GPT2`, `z_XGLM`, and `M`. These produce the three predictor rows in the slope-stability comparison.

Then fit one joint regression per reader and set:

```text
log TFT = intercept + z_length + z_freq + z_wordnum + text indicators + M + D
```

The D coefficients from these regressions produce the reader-contrast scatter plot. Each observation enters once per fitted model. Within a model, the same reading time is not duplicated as an observation for each LM.

**Average versus JointMean:** the `Average` result is the M slope in a regression containing M alone as the surprisal predictor. `JointMean` is the M slope when D is included too. Their cross-text correlations differ (0.225057 versus 0.243646) because the regressions condition on different predictors. The slope-stability comparison shows `Average`; the reader-contrast scatter plot shows `Contrast`. Do not substitute `JointMean` for the average row.

## Correlations and uncertainty

For each predictor, correlate the 120 reader slopes in set A with the corresponding 120 slopes in set B. These are Pearson correlations across readers. They are not word-level reading-time correlations or prediction accuracies.

With seed 20261216, draw 2,000 bootstrap samples of 120 readers with replacement. Resample each reader's A/B pair together and reuse the same sampled indices across predictors. Use the 2.5th and 97.5th percentiles as the reported 95% interval.

For average-minus-GPT2 and average-minus-XGLM differences, subtract the two correlations **inside each shared bootstrap resample** before taking percentiles. The interval is not obtained by subtracting the endpoints of two separate intervals.

The interval conditions on the fixed text split and treats sampled readers as the resampling units. It ignores site dependence and uncertainty from a population of new texts. The correlation of noisy OLS point estimates is not a measurement-error-corrected reliability estimate.

## Text-split sensitivity

With seed 20261217, draw 20 six-of-twelve text sets before examining their effects. For each split, refit the same regressions. The fit function requires at least 100 records and two texts per side in these sensitivity fits. All retained rows remain on the common scale defined above.

The D correlations range from 0.0133496 to 0.1945812, median 0.0917021. The overlapping splits are dependent checks of material sensitivity. They are not 20 replications or a sampling distribution used for the main confidence interval.

## New-text prediction

Train on A and predict B, then train on B and predict A, for the **same readers**. Fit standardizers to unique training words only. Fit one regression per reader with length, frequency, position and either no surprisal, GPT2, XGLM or the average. Omit text indicators because the test text has no estimated training intercept.

Save each reader/direction/model's squared-error sum and prediction count. Pool them as `RMSE = sqrt(sum(SSE) / sum(n))`, giving 109,363 predictions per model across the two directions. This is not an unweighted average of reader-specific RMSE values.

| Predictor | RMSE of log TFT |
| --- | ---: |
| Controls | 0.4995143766 |
| GPT-2 | 0.4975390272 |
| XGLM | 0.4981962321 |
| Average | 0.4974539905 |

The average and GPT-2 both round to 0.4975. No uncertainty interval for their RMSE difference was calculated, so these values do not establish predictive superiority. The release's existing residual-surprisal outlier flags use all texts. Training-only scaling does not make the whole pipeline leakage-free.

## What was verified

The source CSV hashes were checked. The repository pilot was rerun from CSVs rather than a pickle cache and reproduced the existing presentation's summary and five output tables exactly in the recorded environment. The consistency script recomputes statistics from published coefficient/error tables and checks all 120 plotting coordinates against the coefficient table. Standalone PNG/SVG plots are generated directly from the published tables. Presentation files are stored locally and are not required to reproduce the repository results.

## Planned study, not yet executed

The original plan called for two new models. The revised plan prioritizes the released predictors and leaves one extension optional. Fit a joint hierarchical model with correlated M/D reader effects across text halves. Report variances, covariance and correlation together. Run parameter-recovery simulations before interpreting near-zero variance or unstable correlations. Consider one extension with preceding-word difficulty, and keep preprocessing within training folds for a stricter prediction evaluation.

The present pilot does not establish latent traits, causal mechanisms, model superiority in general, or results for the newer models.
