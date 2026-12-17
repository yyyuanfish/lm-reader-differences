# Which reader differences carry over to another passage?

This exploratory reanalysis separates general sensitivity to surprising words from the response to differences between language models. We asked whether we could predict a known reader’s response on a held-out passage, then tested how easily the design could miss a small effect.

[Source data and scoring](alignment.md) · [Analysis code](../scripts/hierarchy) · [Aggregate tables](../results/hierarchy) · [Figures](../figures/hierarchy)

## The main result

![Predicting reader slopes on held-out passages](../figures/hierarchy/held_out.png)

For the four-model mean G, predicted and estimated reader slopes correlated at **0.242** with a separate error variance per reader and passage, and **0.241** when pooling the residual variance within reader. The correlation was positive on all 12 held-out passages under both approaches. The first model contrast had a small positive interval under one specification and changed sign under the other. The second contrast was close to zero under both. The evidence for a repeatable additional signal specific to either model pair is weak. Small effects remain plausible.

The outcome here is a correlation of reader slopes. For the separate question of reducing word-level prediction error, see [the six-versus-six pilot](alignment.md) and [matched word selection](word-selection.md). None of those prediction tests used the new hierarchical slopes. A correlation of 0.24 does not mean 24% lower prediction error.

## How the estimates work

MECO L2 contributed 871 second-language readers, 12 English passages, 1,574 word positions and 791,855 valid reader–word observations. Each of the **8,177** observed reader–passage combinations supplied one vector of slopes and an error covariance. Readers contributed 6 to 12 passages. Missing reader–passage combinations make no contribution. [Sample counts](../results/hierarchy/design.csv)

```mermaid
flowchart LR
 A[One reader across passages] --> C[One regression for each observed reader and passage]
 B[Many readers per passage] --> C
 C --> D[Pool estimates using their error covariances]
 D --> E[Passage means]
 D --> F[Stable reader effects]
 D --> H[Reader by passage shifts]
 D --> I[Measurement error]
```

1. **Estimate a response within each passage.** Regress natural log total fixation time on an intercept, word length, frequency, within-passage position and four simultaneous predictors. Standardize each language model’s surprisal across the retained word positions. Let a, b, c and d denote GPT-2, XGLM, Qwen2.5-0.5B and SmolLM-135M scores. The regressors are G = (a+b+c+d)/4, D1 = (a−b)/2, D2 = (c−d)/2 and a nuisance contrast (a+b−c−d)/4. G represents this particular four-model average. No test here establishes a universal cognitive trait.
2. **Express the slopes on comparable scales.** For each predictor, take the square root of the sum of its within-cell residual sums of squares divided by the total record count. Multiply slopes by this scale and by 100. Thus one unit of the scaled effect is approximately one percentage point of reading time per residual predictor SD. The full sampling covariance is the scaled OLS inverse cross-product times residual variance. The default uses a separate residual variance per cell with n−8 degrees of freedom. The alternative pools residual sums of squares and degrees of freedom within reader, using training passages only in validation.
3. **Pool information.** Each measured slope vector equals a fixed passage mean plus a stable reader vector, a reader-by-passage deviation and measurement error. Fit two unrestricted positive semidefinite 4 × 4 covariance matrices by Gaussian maximum likelihood, profiling passage means. Random terms are independent across groups and components, with correlated slopes within each component. The measurement covariance enters as fixed. The posterior reader mean gives less weight to noisy cells. Adjacent-word dependence and misspecified variances could distort this decomposition.
4. **Remove the part shared with G.** For each D, subtract G multiplied by the fitted stable covariance of D and G divided by stable G variance. Apply the same training coefficient to the predicted and measured slopes. The conditional variance is Var(D) − Cov(D,G)² / Var(G). This defines an extra response to disagreement. It does not select a winning model. D1 and D2 are each adjusted for G, not residualized against each other.

| Fitted stable SD | Separate variances | Pooled within reader |
|---|---:|---:|
| General sensitivity G | 1.750% | 1.728% |
| D1 after G | 0.222% | 0.003% |
| D2 after G | 0.127% | 0.179% |

The fitted reader-by-passage SD for G changed from 1.022% to 0.791%. All entries are model-dependent effects on scaled log time. [Effect estimates](../results/hierarchy/effects.csv)

## Validation on held-out passages

Leave one passage out and refit everything in the second stage, including the G adjustment. Use only the reader’s available training passages to predict their stable component. Compute the observed slope separately on the held-out passage. Remove passage means from predictions and observations separately, stack all eligible cells and calculate Pearson r. Readers with more passages contribute more cells. Repeat the entire procedure with the other noise model. The target itself changes slightly when the G adjustment changes.

Both specifications use the same fixed corpus-level score normalization, design scale and previously screened cohort. Released exclusions can use information across passages. The target uses held-out data for evaluation and within-passage centering. This is a retrospective test of relative differences among familiar readers on these materials. An independent deployment test would require new materials and training-only preprocessing.

The 95% percentile intervals use 2,000 reader-cluster resamples with replacement, preserving all contributions by each sampled reader. Centering, passages and fitted predictions remain fixed. The intervals omit retraining and passage-sampling uncertainty. The folds share training data. We made no multiple-comparison correction. [Correlations](../results/hierarchy/validation.csv) · [Per passage](../results/hierarchy/passages.csv) · [Fit diagnostics](../results/hierarchy/fits.csv)

## Could we miss real differences?

```mermaid
flowchart LR
 A[Set true reader effects] --> B[Keep the observed design]
 B --> C[Add simulated passage shifts and slope errors]
 C --> D[Estimate variances]
 D --> E[Compare with the matching null cutoff]
```

We simulated Gaussian slope vectors conditional on the observed cell design and estimated error covariances. Ten scenarios each used 1,000 repetitions. A one-step quadratic score estimator uses the empirical model’s fixed precision, profiles passage means and corrects the expected score for estimated means. It allows negative variance estimates near zero. Conditioning on G is undefined when its true variance is zero. Those results are omitted. A fitted variance and an estimated detection rate answer different questions.

For tests of unique D, the null includes stable G, the part of other responses that covaries with G, and the fitted passage deviations. The alternatives add equal independent D1 and D2 variances. For the G interaction test, the null retains stable G but has no passage deviations. Each cutoff is the corresponding null’s one-sided 95th percentile. Its 5% reference rate follows from calibration on the same null runs.

![Detection by simulated effect size](../figures/hierarchy/detection.png)

| True unique SD set for both pairs | D1 detected | D2 detected |
|---|---:|---:|
| 0 | 5.0% | 5.0% |
| 0.22% | 13.1% | 8.8% |
| 0.50% | 84.3% | 62.3% |
| 1.00% | 100% | 100% |

0.22% is a common simulated input. The empirical D2 estimate was smaller. Detection rates are conditional on the chosen method and assumptions. With 1,000 runs, the binomial Monte Carlo standard error can reach 1.6 percentage points before accounting for the estimated cutoff. The results give no posterior probabilities for real effects. [Simulation table](../results/hierarchy/recovery.csv)

We also performed **15 full likelihood refits** on separate diagnostic draws, three per setting. On the three strong-signal draws both methods found large unique variances. Near zero the constrained fit and the unrestricted approximation sometimes differed appreciably. For example, the first G-only draw gave D1 variance 0.003 with ML versus −0.152 with the approximation. In the estimated-error diagnostic only the full fit re-estimated the error input using a chi-square multiplier. These checks cannot validate the reported detection rates for full ML. [Side-by-side checks](../results/hierarchy/refits.csv)

## What if we underestimate noise?

![Stress test with no real change by passage](../figures/hierarchy/stress.png)

With no genuine reader-by-passage variation, raising the true measurement variance by 5% while leaving the assumed variance and threshold unchanged produced 880 false alarms in 1,000 runs for G. This is one deliberately misspecified simulation. It does not estimate the false alarm rate in MECO.

![Split-word check for stable and extra variance](../figures/hierarchy/split_check.png)

For a separate check on the real records, pair adjacent retained words or adjacent blocks of eight retained positions and randomly assign one member of each pair to each half. Split each passage 30 times per rule, sharing a split across readers. Keep cells with at least 14 observations on each side. Center each slope within passage using design precision weights. Form weighted cross-products across halves within the same passage and across distinct passages for the same reader. Average numerators and denominators across splits before taking ratios. Subtract the cross-passage moment from the same-passage moment to estimate the extra variance.

Stable G variance was 3.35 or 3.34. The extra variance was 0.05 [−0.76, 0.88] or 0.64 [−0.21, 1.50]. Both reader intervals include zero. These units are squared scaled slopes. The unconstrained moments can be negative. Word dependence could remain in both splits. [Split checks](../results/hierarchy/split_check.csv)

## Reproduce

From the repository root, follow [the alignment instructions](alignment.md) through scoring and generation of the four-model design and reliability tables. Run `python3 scripts/recovery/designs.py` to construct matching private rows. Use Python 3.12 with NumPy 2.3.5 and Matplotlib 3.10.8. The figure script needs only the public tables.

```bash
python3 scripts/hierarchy/model.py
python3 scripts/hierarchy/recover.py
python3 scripts/hierarchy/split_check.py
python3 scripts/hierarchy/verify.py
python3 scripts/hierarchy/plot.py
```

Bootstrap seed 20261219. Simulation seeds 23317–23326. Full refit seed 17301. Split seed 9912 for each rule. Eigenvector sign conventions may change simulated draws across numerical libraries. Inputs, reader IDs and individual estimates stay local.

## Next four to six weeks

Fix the follow-up estimands, noise models and decision criteria before more comparisons. Examine adjacent residuals and previous-word effects. Increase the number of full refits around small effects, then reproduce the paper from a clean run. If a suitable second corpus includes repeated readers and enough English passages, test transfer with independent materials. Otherwise report the validation design and the current study’s limits.
