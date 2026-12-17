# Do words with large model disagreements reveal stable reader differences?

**Follow-up.** The [hierarchical model and recovery study](hierarchy.md) extends this earlier analysis. Its primary prediction target is an individual slope on a held-out passage.

**Exploratory follow-up · 17 December 2026**

Giving priority to words where two models disagree **did not consistently improve cross-text reliability**. In the GPT-2/XGLM comparison, it produced a small increase in the extra prediction gain from a personal disagreement slope. Almost all of the reduction in overall error was also available with shared slopes. The second pair showed no positive benefit from personalizing disagreement on the enriched sample.

[Selection protocol](../plan/word-selection.md) · [Scripts](../scripts/selection) · [Aggregate results](../results/selection) · [Original analysis](alignment.md) · [Earlier recovery study](recovery.md)

## 1. Same number of observations, different words

![Training and evaluation rules for the two samples](../figures/selection/design.png)

The data are the same 871 MECO L2 readers, 12 passages and 791,855 usable reader–word observations as in the [matched pilot](alignment.md). Each row measures the natural log of total fixation time in milliseconds on a fixated word, including rereading. Readers saw the original passages. We subsequently selected records from them. We did not ask people to read isolated words.

The primary pair was GPT-2/XGLM. We repeated the comparison with Qwen2.5-0.5B/SmolLM-135M. For standardized word surprisals z₁ and z₂, M = (z₁ + z₂)/2 and D = (z₁ − z₂)/2. We used |D| to select observations and signed D to model responses.

1. For ranking only, standardize each model’s word scores within the current passage. This keeps the selectors independent of the other passages. No reading duration is used to rank words. The eligible rows still depend on fixation and the original quality filters.
2. For each reader and passage, group observations by length (1–3, 4–6, 7+), frequency and position (each split at the passage median) and the sign of D. Apply the same randomized rounding to both arms. Each cell has equal counts across arms. Each reader–passage total is within one observation of the target fraction.
3. In each cell either draw by random priority or take the largest |D| values. Random priority is attached to word position and shared across readers. Given availability, the exact words kept can differ between readers. Both signs of D remain eligible. Equal counts refer to reader–word records, not the number of distinct word types.
4. Use 50 paired draws at the 50% budget. Across both halves, each arm averaged 395,926 observations per draw. The two arms overlapped by about 52%. For prediction each direction uses only its own training side. All 791,855 records are tested once per draw when we combine both directions. Controls are matched in bins and adjusted continuously in the regressions.

The selection worked. Mean |D| went from 0.227 to 0.351 for GPT-2/XGLM and from 0.191 to 0.299 for the compact pair. Differences in length, frequency and position were below 0.043 SD in absolute value. **M also increased** by 0.172 and 0.257 SD. We therefore report the planned stricter check that additionally matched within passage-specific thirds of M. This reduced the M imbalances to 0.007 and 0.033 SD and also reduced the degree of enrichment. [Balance and sampling counts](../results/selection/balance.csv)

## 2. Reliability and recovery answer different questions

![Observed paired differences in correlations for the two model pairs](../figures/selection/reliability.png)

The main reliability outcome is the Pearson correlation across readers between their estimated D slopes on odd and even passages. Fit both M and D together with length, frequency, word position and passage intercepts, separately for each reader and set. Both sides use the same sampling policy. As in the original descriptive analysis, the regression scales use all distinct word positions. Predictive scales are always fitted on the training passages.

| Model pair | Random r | High-disagreement r | Δr | Paired reader 95% interval |
|---|---:|---:|---:|---:|
| GPT-2/XGLM | 0.046 | 0.060 | +0.014 | [−0.032, 0.056] |
| Qwen2.5/SmolLM | −0.004 | −0.026 | −0.022 | [−0.061, 0.018] |

Neither interval excludes zero. When just one side was sampled and the opposite side remained intact, mean changes were +0.010 and −0.017. M correlations in the two sampled halves went from 0.177 to 0.156 and from 0.201 to 0.181. The corresponding change intervals also included zero. [All reliability results](../results/selection/reliability.csv)

**Known-signal check.** Using the earlier [fixed-design simulation](recovery.md), we set ρ = 0.60 and the true slope SD to 0.03. Across 500 runs per setting, mean estimated D correlations rose from 0.045 to 0.076 and from 0.032 to 0.053. The simulated slope error SDs fell from 0.108 to 0.080 and 0.132 to 0.098. Both estimates remained far below the input. With ρ = 0 the means stayed close to zero. The simulation shows how selection affects measurement under specific assumptions. It cannot tell us the true stability of the human response.

For each simulated slope we use the diagonal of the inverse selected design cross-product times each reader and set’s **full-data** residual variance. Independent errors are drawn across sets, with common standard normal draws across policies to reduce Monte Carlo variation. Designs cycle equally across runs. We compare marginal recovery of each slope and do not simulate a joint gap or the predictive gain. [Simulation results](../results/selection/simulation.csv)

## 3. Does personalization improve?

![Gain from each personal slope over a shared-slope model in the same training sample](../figures/selection/personalization.png)

We fitted models on selected records from the six odd passages and tested on **all** valid records from the six even passages, then reversed the split. The shared model knows each reader’s average speed and uses common M, D and lexical slopes. For each personal adjustment, the model learns a reader’s slope change and preserves their training mean. The shrinkage factor is chosen from 0, 0.10, 0.25, 0.50, 0.75 and 1 by inner leave-one-training-passage-out validation using only selected records. The held-out passages play no role in choosing words, scales, slopes or shrinkage.

**Gain** = 100 × (1 − personal RMSE / shared RMSE) within one sampling policy. **Change in gain** = high-disagreement gain minus random gain, in percentage points (pp). Positive values mean a larger gain. We pool squared errors over both test directions before calculating RMSE in each draw, then average paired contrasts.

| Pair and personal slope | Random gain | Enriched gain | Change in pp | Paired reader 95% interval in pp |
|---|---:|---:|---:|---:|
| GPT-2/XGLM D | 0.00012% | 0.00104% | +0.00092 | [0.00031, 0.00152] |
| Qwen2.5/SmolLM D | −0.00020% | 0.00000% | +0.00020 | [0.00006, 0.00033] |
| GPT-2/XGLM M | 0.04713% | 0.05250% | +0.00537 | [0.00083, 0.00993] |
| Qwen2.5/SmolLM M | 0.03910% | 0.04281% | +0.00370 | [−0.00113, 0.00862] |

For the first pair, the D gain increased in 43 of 50 draws. The middle 95% of draw-level changes was [−0.00038, 0.00212] pp. For the second pair, the enriched model chose **zero adjustment in both directions in every draw**. The small positive contrast there is the removal of a loss. Adapting M added more than adapting D under both policies. M is a secondary comparison. These effects are too small to justify assigning a fixed model to an individual reader.

**Overall prediction and incremental personalization use different baselines.** With GPT-2/XGLM, switching from random to high-disagreement words reduced RMSE by 0.04719% with shared slopes and 0.04810% with personal D slopes. With Qwen2.5/SmolLM, the errors increased by 0.00856% and 0.00836%, respectively. Each percentage compares two training policies within a predictor. The incremental gains in the table compare two predictors within a policy.

[Personalization contrasts](../results/selection/personalization_pp.csv) · [RMSE and direct policy comparisons](../results/selection/prediction_rmse.csv) · [Tuning](../results/selection/shrinkage.csv) · [Individual sampling draws, aggregate outcomes only](../results/selection/by_draw.csv)

## 4. Sensitivity to the materials

![Matching checks and train-test directions for GPT-2/XGLM](../figures/selection/checks.png)

- **Matched mean surprisal.** The first pair’s Δr changed to −0.013 [−0.057, 0.032]. The extra D gain shrank to +0.00054 pp [−0.00038, 0.00148]. This check also changes which words can be selected. It cannot isolate M as the sole explanation.
- **Training direction.** The first pair gave −0.00036 pp training on odd passages and +0.00209 pp training on even passages. For the enriched odd-passage training sample the selected adjustment was always zero.
- **Post hoc passage check.** After seeing this asymmetry we repeated the test with eleven passages for training and one for testing, rotating through all twelve with 25 draws. For the first pair, ten passages showed positive changes in incremental D gain, with a pooled change of +0.00087 pp [0.00045, 0.00128]. These overlapping folds use more training data and the same texts. [Passage results](../results/selection/passage_holdout.csv)
- **Observation budget.** At 25% and 75% of the available records the first pair gave Δr = −0.001 and +0.021. Both reader intervals included zero. The incremental D changes were +0.00202 and +0.00100 pp. We used 25 draws per sensitivity setting. The 50% budget remains the primary test.

**Uncertainty.** We jointly resampled 871 readers 2,000 times, applying the same reader weights to each arm, sampling draw and direction. Intervals use percentiles of the mean paired change, conditional on the 12 texts, the word draws, the fitted predictions and tuning decisions. We did not retrain within each resample. The separate draw quantiles describe sensitivity to which words were kept. These draws and comparisons are dependent. No independent replication or multiplicity adjustment is claimed.

## Reproduce

First follow the [alignment instructions](alignment.md#reproduction) through the prediction stage and the [recovery instructions](recovery.md#method-and-reproducibility) through `designs.py`. Then run the following from the repository root with Python 3.12, NumPy 2.3.5 and pandas 2.2.3.

```bash
python3 scripts/selection/selection.py
python3 scripts/selection/report.py
python3 scripts/selection/holdout.py
python3 scripts/selection/verify.py
```

The scripts verify the full-data correlations and prediction errors before selection and assert equal counts in each sampling cell. An independent check on draw zero uses 6,968 direct reader-level regressions and separately rebuilds the shared model and personal D predictions from rows. [Verification](../results/selection/verification.json) gives seeds and numerical errors. Private caches stay under `analysis_outputs/`.

In the CSV files, filter on `budget=50`, `matching=lexical`, `comparison=selected_both` for reliability or `direction=both` for prediction. The main target is D or `personal_D`. The difference column gives Δr in the reliability file, percentage points in the personalization file, and the relative RMSE reduction in percent in the direct prediction file. Compute changes before rounding.

## Remaining work

Keep the two questions about reliability and useful prediction. Treat word selection as a diagnostic for measurement precision. In week one, distinguish the primary comparisons from post hoc checks. In week two, repeat matched selection across alternative whole-passage partitions. In week three, check preceding-word surprisal and use simulation to assess a noise-aware slope estimator. In week four, write and reproduce the study. The subsequent hierarchical study is now complete. Testing genuinely new materials would require another corpus.
