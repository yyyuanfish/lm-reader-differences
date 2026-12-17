# Which reader differences carry over to new passages?

**Follow-up.** The [hierarchical model and recovery study](hierarchy.md) extends this earlier analysis. Its primary prediction target is an individual slope on a held-out passage.

This guide links the exploratory MECO L2 results to their source tables. The last section links the observed estimates to a simulation with known reader differences.

[Analysis and reproduction](alignment.md) · [All aggregate estimates](../results/alignment) · [Research code](../scripts/alignment) · [Recovery results](recovery.md)

## 1. Study design

![Word-level matching and a split into two sets of complete passages](../figures/study/design.png)

We matched log total fixation duration in milliseconds to word scores in 12 English passages. Each observation corresponds to a reader fixating a word. The response includes rereading. It excludes skipped words. We used the same 871 readers in both sets. The split uses passages 1, 3, 5, 7, 9 and 11 for A and the rest for B. Tests of prediction also reverse the direction of training and testing. Every prediction baseline learns each reader’s mean speed on the training data. See [sample](../results/alignment/sample.json) and [data](https://osf.io/ehgxk/).

## 2. Does the best-fitting model change?

Each model competes on the gain in explained variance relative to the same controls. This analysis fits each half separately. The transitions describe relative fit within each half. They do not measure prediction on unseen observations.

| Set A to set B | GPT-2 and XGLM | Qwen2.5 and SmolLM |
|---|---:|---:|
| First to first | 296 | 275 |
| First to second | 222 | 176 |
| Second to first | 183 | 264 |
| Second to second | 170 | 156 |
| Either switch | 405 / 871 | 440 / 871 |

Reconstruct the first-to-second count from the [alignment summary](../results/alignment/reader_alignment.csv) by rounding 871 times first_share_A and subtracting both_first. Use first_share_B for the reverse count. First-to-first plus second-to-second gives the number that agree. For the first pair, the observed 53.50% agreement exceeds the 50.95% independence expectation by 2.56 percentage points before rounding. Its 95% interval spans −0.75 to +5.78 points. For the second pair the excess is −0.94 points [−4.34, +2.32]. The continuous fit gaps also show little stability ([table](../results/alignment/stability.csv)). These data give little support for fixed labels.

## 3. Do reader responses repeat?

![Correlation for the mean and signed contrast by model pair, with paired intervals](../figures/study/mean-and-contrast.png)

The blue bars measure the correlation between two sets of reader slopes for the mean standardized surprisal M. The orange bars do the same for the signed half difference D, with both slopes included in each regression. This D coefficient differs from the fit gap between two separately fitted models. The first estimate exceeds the second in all 462 equal splits of the same passages. These splits overlap. [Correlation estimates](../results/alignment/matched_effects.csv) · [Paired differences](../results/alignment/stability_contrasts.csv) · [Split check](../results/alignment/split_order.csv)

![Cross-text correlations of GPT-2 surprisal and attention entropy, with relative prediction gains](../figures/study/surprisal-and-entropy.png)

The left panel measures reader slope consistency. The right panel gives relative reductions in prediction error when we adapt one of two slopes in a joint model. Attention entropy describes how widely GPT-2 spreads attention weights over preceding token positions. It does not measure human visual attention. [Entropy checks and definitions](alignment.md#does-the-choice-of-entropy-measure-matter)

## 4. Which personal adjustments help?

Positive percentages mean lower root mean squared error on held-out log times. Each row compares a method with its own baseline. A reduction in prediction error does not mean faster reading.

| Reader-specific change | Reference | GPT-2 / XGLM | Qwen2.5 / SmolLM |
|---|---|---:|---:|
| Choose one model | Shared choice | −0.0055% | −0.0151% |
| Mix predictions | Shared mix | −0.0201% | −0.0210% |
| Adapt M | Shared M and D slopes | +0.0734% | +0.0591% |
| Adapt D | Shared M and D slopes | +0.0011% | 0.0000% |
| Adapt M after lexical effects | Personal length, frequency and position | +0.0202% | +0.0239% |

For GPT-2 alone, adapting surprisal in the joint surprisal and entropy regression lowered error by 0.0810%. After personal lexical effects the additional gain was 0.0226%. Under leave-one-passage-out testing, personal model selection for the first pair beat a changing global selection by 0.0615%, but increased error by 0.0087% against fixed GPT-2. Interpretation depends on the baseline. [Primary results](../results/alignment/prediction.csv) · [Alternate split](../results/alignment/prediction_lopo.csv) · [Baseline comparisons](../results/alignment/alternative_baselines.csv)

## 5. More readers or more words?

![Simulated cross-text r under two equal-observation expansion strategies](../figures/recovery/allocation.png)

The target correlation was set to 0.60 and both slope SDs to 0.03 for this example. Across 500 runs, more words per reader brought the estimated surprisal correlation closer to the target. More readers reduced its variation. The real-data check compared about 395,500 existing observations in each arm. Its results for disagreement varied across model pairs.

[Full simulations, real-data checks and future design](recovery.md) · [Original protocol](../plan/parameter-recovery.md)

## 6. Selecting words at equal counts

![Personal slope gains with random and high-disagreement selection](../figures/selection/personalization.png)

The first pair gained 0.00092 percentage points of extra prediction benefit from a personal D slope. Its cross-text reliability change was uncertain, and the second model pair did not show a consistent improvement. [Word selection, matched controls and passage checks](word-selection.md)
