# Which reader effects are worth personalizing?

**Exploratory MECO L2 reanalysis.** Each comparison asks two related questions. Does an estimated reader effect recur when the passages change? Does learning the effect from some passages help predict reading times on other passages?

[Primary figure data](../results/alignment/matched_effects.csv) · [Full results](../results/alignment) · [Protocol](../plan/alignment-protocol.md) · [Additional checks](../plan/alignment-robustness.md) · [Parameter recovery results](recovery.md)

![Within-specification comparisons](../figures/alignment/main.png)

Read each pair of rows together. On the left the difference is about consistency of estimated reader slopes. On the right both predictors enter a common model with a training intercept for each reader. We adjust just one slope at a time. A plotted improvement of 0.368 is a reduction of 0.000368 in RMSE, with a baseline around 0.50 log ms. A positive value is better. The six effects involve shared measures and readers. The plot does not estimate a general law relating consistency to predictive value.

## Main comparisons

| Pair | Measure | Cross-text r [95% interval] | RMSE decrease vs shared slopes | Decrease with one text held out |
|---|---|---|---:|---:|
| GPT-2 / XGLM | Mean M | 0.304 [0.233, 0.373] | 0.0734% | 0.0958% |
| GPT-2 / XGLM | Contrast D | 0.087 [0.019, 0.157] | 0.0011% | 0.0023% |
| Qwen2.5 / SmolLM | Mean M | 0.333 [0.268, 0.397] | 0.0591% | 0.0790% |
| Qwen2.5 / SmolLM | Contrast D | −0.010 [−0.085, 0.060] | 0.0000% | 0.0000% |
| GPT-2 | Surprisal S | 0.332 [0.267, 0.396] | 0.0810% | 0.1048% |
| GPT-2 | Attention entropy H | 0.113 [0.039, 0.181] | 0.0046% | 0.0087% |

The paired differences in r were 0.218 [0.115, 0.318], 0.343 [0.248, 0.435] and 0.219 [0.126, 0.314]. The first measure in each pair had higher consistency across all 462 regroupings of these passages. The same order held for the 690 readers with sufficient information for every regrouping. The splits overlap and provide a sensitivity check only. The compact-pair zero reflects training selection of zero adjustment. It does not bound a latent population effect.

In the two-fold test, personalizing M instead of D reduced RMSE by 0.000362 and 0.000297 for the two pairs. Personalizing S instead of H reduced it by 0.000383. All three contrasts favored the first measure in each of the 12 test passages. The numbers of readers with lower combined squared error were 501, 491 and 514 of 871. [Paired model comparisons](../results/alignment/alternative_baselines.csv)

### Reader–model alignment

For each reader in each half, compare the extra proportion of residual variance explained by each LM over the same controls (partial R²). The model with the larger value wins for that half. These are in-sample estimates of relative fit. We separately test actual out-of-sample selection below.

| Pair | Same winner | Expected from half-specific win rates under independence | Change in points [95% interval] | Correlation of continuous fit gaps |
|---|---:|---:|---:|---:|
| GPT-2 / XGLM | 53.50% | 50.95% | +2.56 [−0.75, 5.78] | 0.073 [−0.005, 0.152] |
| Qwen2.5 / SmolLM | 49.48% | 50.42% | −0.94 [−4.34, 2.32] | 0.036 [−0.042, 0.109] |

Chance agreement is pA × pB + (1−pA) × (1−pB), where pA and pB are the fractions won by the first model. In the first pair, 296 readers favored GPT-2 twice, 170 favored XGLM twice and 405 switched. In the second pair, the corresponding counts were 275, 156 and 440. The evidence does not support assigning permanent model labels to readers. [Agreement table](../results/alignment/reader_alignment.csv)

### Selection, weighting and sensitivity

![Alternative personalization strategies](../figures/alignment/prediction.png)

- **Choosing a model.** In the primary six-versus-six design, the globally selected LM was always GPT-2 or Qwen2.5 respectively. Personal selection raised error by 0.0055% and 0.0151%. The former interval includes no effect. In the one-passage-out design the global selector switched to XGLM for passage 1. The personal selector beat that adaptive baseline by 0.0615%, yet had 0.0087% higher error than always using GPT-2 and 0.0499% higher error than using the shared mean. The choice of comparator matters.
- **Mixing predicted times.** Free reader-specific convex weights raised error by 0.0201% and 0.0210% versus weights shared by all readers. A fixed 25% personal and 75% shared weighting changed error by −0.0025% and +0.0014%. The equal-weight word score M is a separate baseline from the weighted mixture of two models’ predictions.
- **Adapting a slope.** A single reader-specific response to M gave small gains in both pairs. After first adapting lexical controls, the residual gain for M fell to 0.0202% and 0.0239%. Adapting length, frequency and position jointly yielded about 0.43% by itself. These are three parameters, so this comparison cannot identify a primary cognitive cause.
- **Does attention entropy add information?** Adjusting H when H already enters the model is different from adding H to a surprisal-only model. In the primary split, adding shared H to S raised RMSE by 0.0241%. Allowing both slopes to vary raised error by 0.0208% compared with personal S alone. In leave-one-passage-out analysis those two changes were close to zero and a 0.0059% improvement respectively. The latter interval includes zero. The stability ordering generalizes across these regroupings. The prediction gain for adding entropy depends on the holdout design.

[Training choices](../results/alignment/training_choices.csv) · [Primary estimates](../results/alignment/prediction.csv) · [Leave-one-out estimates](../results/alignment/prediction_lopo.csv) · [Held-out passage errors](../results/alignment/text_losses.csv)

## Data, scoring and estimation

1. **Sample.** Start from the two [Milsthen et al. releases](https://osf.io/ehgxk/) in the [data manifest](../data/manifest.json). Apply the common [pilot filters](methods.md#data-and-inclusion). Drop position 2 in addition to position 1 so every word has at least two earlier tokens. This removes 4,748 of 796,603 observations. The new common sample has 791,855 valid reader–word observations for 1,574 distinct word positions. All 871 readers still meet the 180 observations and three-passage rule per half. The minimum observed count is 182. Duration is the natural log of total fixation time in milliseconds conditional on fixation.
2. **LM input.** Reconstruct each passage from the ordered, lowercased word_clean sequence in the word score file, including skipped words, separated by one space. Use no prompts, BOS tokens or cross-passage context. Check that concatenating the tokenized pieces yields the full passage tokenization. Causal negative log probabilities are summed over each word and expressed in bits. The local GPT-2 Small scores match the release for all 1,634 positions after the first two per passage within 0.00038 bits. Use the released GPT-2 and XGLM scores in the regressions. The two added LM measures use pinned, 4-bit base conversions of [Qwen2.5-0.5B](https://huggingface.co/mlx-community/Qwen2.5-0.5B-4bit) and [SmolLM-135M](https://huggingface.co/mlx-community/SmolLM-135M-4bit). Quantization, training data, tokenization and model size can affect comparison. No new model was trained.
3. **Entropy.** For a current GPT-2 token and each head, exclude the current position and renormalize attention over the n earlier tokens. Compute −Σ aᵢ ln(aᵢ) / ln(n) when n ≥ 2. Average over 12 heads, 12 layers and current-word subtokens. This normalized attention entropy describes the distribution of model weights. It differs from uncertainty over possible next words and from human visual attention.
4. **Stability.** For each LM pair, use M = (z₁ + z₂)/2 and D = (z₁ − z₂)/2, fitting both together. For GPT-2 jointly enter z-surprisal and z-entropy. Standardize over distinct words. Each reader and half gets a regression controlling for word length, frequency, word position and passage intercepts. Project out text means within reader, then use the same lexical controls. Correlate the resulting coefficients across readers. Smaller effects, predictor dispersion and finite per-person data can depress r. The Qwen/SmolLM word scores correlate at 0.877 and GPT-2/XGLM at 0.749. The contrast consequently has much less variation than the mean. These analyses measure consistency of estimates and cannot isolate latent reliability.
5. **Prediction.** Train on odd passages, test on even, then reverse. The second design leaves out one entire passage in turn. Test readers have training observations. Estimate all feature scaling, lexical coefficients and each reader’s baseline speed in the training material only. Omit unseen passage intercepts. Inner leave-one-training-text-out folds produce validation predictions. Minimize squared error over the two components to choose one LM or a convex prediction mixture, separately for all readers together and for each reader. The partial mixture uses a 25% personal weight. For personalized regression estimate slope adjustments to the pooled residuals using training observations centered within reader. Shrink each adjustment toward zero by a common multiplier selected on inner predictions from 0, .1, .25, .5, .75, 1. Refit on all training passages. A second step can adapt D after M or H after S. For controls, update length, frequency and position jointly first. The shuffled benchmark computes expected loss after assigning learned slope changes at random while preserving recipient training means. This is a diagnostic. Aggregate observations equally in RMSE.
6. **Uncertainty.** All intervals use paired percentile resampling of readers, 2,000 samples, seed 20261216. Keep all model estimates and both halves together. Prediction intervals condition on fitted coefficients and tuning. They omit parameter refitting and sampling of new passages. Source outlier flags used all passages. Alternative partitions use at least 100 observations from two texts per half among the 871 original readers. Counts range from 842 to 871. This analysis is exploratory with multiple comparisons and no claim of independent replication.

## Does the choice of entropy measure matter?

![Entropy definitions](../figures/alignment/attention.png)

A post hoc aggregation closer to [Oh & Schuler (2022), §4.2](https://aclanthology.org/2022.emnlp-main.632.pdf) uses the final layer, averages the heads and sums entropy over subtokens. It gives r = 0.085 versus 0.323 for surprisal. With token count and preceding-word surprisal as controls, r = 0.107 versus 0.325. The primary all-layer measure with the same controls gives 0.128 versus 0.328. Restricting to GPT-2 single-token words preserves the order, with 761,220 observations in the same cohort. These differ from the original paper in materials, preprocessing, outcome and estimation.

## Reproduction

From the repository root, first follow the [source download instructions](../README.md). The full GPT-2 scoring stage takes a local [GPT-2 snapshot](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) with config, tokenizer and safetensors. The two compact models use Apple Silicon and MLX. The [pinned manifest](../scripts/alignment/compact_models.json) specifies snapshot IDs, byte sizes and hashes. Use separate environments for the scoring stages if needed.

- GPT-2 tested with PyTorch 2.15.0, Transformers 4.57.6 and tokenizers 0.22.2. The available GPT-2 snapshot starts at revision 607a30d.
- Compact scoring tested with MLX 0.32.5, mlx-lm 0.32.2, Transformers 5.27.1 and tokenizers 0.23.3.
- Estimation tested with Python 3.12, NumPy 2.3.5 and pandas 2.2.3. Figures use Matplotlib 3.10.7. Python 3.11+ is required for file_digest in compact scoring.

```bash
python scripts/download_data.py
python scripts/alignment/score_gpt.py --model /path/to/gpt2
python scripts/alignment/score_compact.py --models analysis_outputs/models --name qwen25 --fetch
python scripts/alignment/score_compact.py --models analysis_outputs/models --name smol1 --fetch
python scripts/alignment/design.py
python scripts/alignment/reliability.py
python scripts/alignment/predict.py
python scripts/alignment/predict.py --leave-one-out
python scripts/alignment/checks.py
python scripts/alignment/comparators.py
python scripts/alignment/plot.py
```

Generated scores, fitted reader parameters, row-level fixtures and raw data stay outside version control. [Verification](../results/alignment/verification.json) includes a direct row-level check of regressions against moment calculations for four readers, both directions, and all 12 passage-loss sums. Both folds use a common collection of readers. Every comparison in this follow-up is exploratory.

## Related work

The measurement motivation follows [Haller, Ding et al.](https://doi.org/10.1111/cogs.70121). [Haller et al. (ACL 2024)](https://aclanthology.org/2024.findings-acl.469/) examine cognitive profiles and predictive fit. [Milsthen et al.](https://doi.org/10.31234/osf.io/r265s_v1) examine predictability and proficiency in the same source materials. The current question connects cross-passage consistency to prediction for known readers. It does not measure proficiency or establish that these mechanisms are unique to any group.
