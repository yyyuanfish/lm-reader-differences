# Exploratory comparison of reader effects across previously unseen passages

This is a follow-up to an inspected 871-reader pilot. We have already observed weak agreement for the released GPT-2/XGLM contrast. The comparison of the shared and differential slopes and a top-quartile illustration were also explored before this plan. This document records choices ahead of new score and personalization analyses. All results will be reported, including negative results. No confirmatory significance claim or model selection based on the outer test sets.

## Scope

Use the same MECO L2 readers, passages and fixated total duration, log ms. Same odd/even passage split. Keep both directions. Use the released surprisal_mecol2.csv cleaned word sequence for causal scoring. Exclude the first two word positions in each passage for every analysis so at least two earlier tokens are available. Require at least 180 retained observations and three texts in each half. Report any further alignment loss. Use the previously defined duration, score and eye-movement filters.

The released pair is GPT-2 Small / XGLM-564M. Add the compact Qwen2.5-0.5B Base and SmolLM-135M Base pair as a 4-bit MLX replication under the resource limits of the pilot. This pair replaces the proposed Qwen3 and SmolLM3 variants if they cannot be transferred. These pairs probe generalization across scoring choices. They do not identify a causal effect of scale, language or training data.

## Reader effects

Fit per-reader regressions for each half with word length, log-frequency field as released, word position and passage intercepts. Use Pearson correlations between estimated slopes across readers. Compare the standardized mean M and signed half difference D jointly. Also assess direct relative model fit as the difference of partial R-squared improvements over identical controls in each half. Report continuous correlation, fraction with same winner and expected fraction under independent pairing holding winner frequencies fixed.

In GPT-2 use raw attention weights excluding self, normalize by the number of preceding tokens, and average normalized entropies over heads, layers and word subtokens. Use the negative log probability of each observed token in bits summed per word for surprisal. Check the recomputed scores against the released ones. Fit the two indicators jointly. Check token-count adjustment and previous-word effects as sensitivity analyses. Do not treat transformer weights as observed human attention. No layer selection. Compare standalone and conditional stability.

## Out-of-sample prediction

Pooled slopes, reader-specific training intercepts, no test-passage intercepts. Standardize on distinct training words only. Fit training-only universal component, equal-average and joint predictors. Evaluate hard personal selection and a personalized mixture of the two component predictions. Compare to training-selected global mixtures. Calibrate mixture weights using leave-one-text-out prediction inside the six training texts, then refit the components on all six. Shrink noisy personal weights toward a shared value using training data. Separately test whether allowing individual sensitivity to M or to both M and D improves predictions. Similarly test individual GPT-2 surprisal and the additional value of attention entropy. All tuning must be restricted to training texts. Report held-out log-time errors, differences versus matched comparators and both directions. A stable overall response to surprise could coexist with negligible benefits of personalizing the choice of LM.

Uncertainty uses paired resampling of 871 (or retained) readers 2,000 times, holding the split and fitted predictions fixed. Prediction intervals are conditional on the fitted training samples and source filters. They do not include new passage sampling. No claims about new readers, proficiency, underlying traits or practical educational utility.
