# Can the design recover stable reader effects?

**Original protocol, 17 December 2026.** This protocol follows inspection of the [observed results](../docs/alignment.md). It is an exploratory proposal. The protocol below is preserved for comparison. The [completed analysis](../docs/recovery.md) includes deviations, results and an [updated work plan](../docs/recovery.md#next-test).

## Motivation and estimands

For 871 readers, the observed cross-passage Pearson correlation of estimated slopes for mean surprisal M exceeds that for the signed contrast D by 0.218 and 0.343 across the two model pairs. The corresponding difference for GPT-2 surprisal S and normalized attention entropy H is 0.219. Observed stability can differ even if the underlying reader effects have the same correlation. Measurement noise, predictor dispersion and other words in the regression all matter.

With standardized word scores z1 and z2 and correlation c, M = (z1 + z2)/2 and D = (z1 − z2)/2 have word-level variances (1 + c)/2 and (1 − c)/2. Before adjusting for other predictors, D therefore has about 14% and 7% as much variance as M for c = .749 and .877. The actual precision of a reader slope depends on that reader’s residualized design matrix. The proposed simulation keeps this information.

## Planned parameter recovery

1. **Keep the design.** Reuse the filtered 791,855 reader–word rows, the same missing observations, predictors, lexical covariates, passage indicators and odd/even split. The three specifications are GPT-2/XGLM M+D, Qwen2.5/SmolLM M+D and GPT-2 S+H. Start with the first. The analysis conditions on observed fixations. A simulation does not generate decisions to skip words.
2. **Set the truth.** For each predictor, draw two reader effects with cross-half population correlation ρ = 0, .30, .60 or .90. For independent standard normal u and v, use bA = μA + τu and bB = μB + τ(ρu + √(1 − ρ²)v). Use independent draws across predictors in the basic scenario. Set the same ρ for both predictors first. Use τ = .01, .03 and .05 log-time units per predictor unit as a sensitivity grid. These values specify scenarios. They are not estimates. Compare equal raw slope SD with matched SD of the residualized predictor contribution by rescaling τ inversely to each predictor’s residual SD. Also include a positive control with unequal ρ (.60 vs 0) and a reversed control (0 vs .60). When τ = 0 the true correlation is undefined, so use that scenario only as a noise check.
3. **Generate outcomes.** Use the original regression design, nuisance coefficients and mean slopes estimated from the observed data, replacing the reader-specific target slopes with the draws. Simulate log fixation time with independent normal errors calibrated to each reader and half’s residual SD. Use resampled centered residuals and a shared word perturbation as sensitivity checks. Never add the original fitted target slopes a second time.
4. **Refit and repeat.** Fit the same per-reader regressions as in the pilot. For the Gaussian grid, draw coefficient noise from the exact conditional OLS distribution with covariance σ²(XᵀX)⁻¹, including the cross-coefficient covariance. Check this shortcut against full row simulation on selected conditions. Run 500 replicates per core condition with seed 20261217 and record software versions. Repeat the main conditions on half as many words per reader, keeping both halves estimable. As a separate design check vary the reader count while retaining their available observations.
5. **Score recovery.** Record the realized true correlation and estimated correlation for each replicate. Report bias relative to both realized and target ρ, RMSE of recovered correlations, middle 95% of estimates, and paired differences between measures. For equal-ρ scenarios, describe how often a gap at least as large as the observed one arises. Show the scenario assumptions alongside every rate. Simulation quantiles summarize hypothetical samples and differ from the reader bootstrap intervals on the observed pilot. With 500 runs the largest Monte Carlo standard error for a proportion is about 2.2 percentage points.

## Interpretation and work plan

If equal stability often yields the observed gap under plausible assumptions, focus conclusions on how well the design measures each effect. If recovery is adequate across scenarios and the gap remains unusual, fit a limited hierarchical model of the paired slopes with reader and item variation. Check whether results depend on the previous word. Avoid claims about individual cognitive types and report conditions where the two explanations remain indistinguishable.

- Week 1 defines the scenarios, verifies the input data and tests a small full-row implementation.
- Week 2 runs recovery for the released pair and then the two further comparisons.
- Week 3 checks signal scaling and writes the main figures. Fit a hierarchical comparison only if identifiable.
- Week 4 completes the paper and reproducibility check.
- Weeks 5–6, if available, address item dependence, spillover and feedback.

The design follows the measurement concerns in [Hedge et al.](https://doi.org/10.3758/s13428-017-0935-1) and [Haller, Ding et al.](https://doi.org/10.1111/cogs.70121). For estimates and data definitions see [the pilot methods](../docs/alignment.md).
