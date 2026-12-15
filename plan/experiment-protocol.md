# Exploratory follow-up protocol (15 December 2026)

This protocol precedes the expanded run but follows inspection of the original 120-reader pilot. It is not a preregistration and the expanded cohort is not an independent replication.

## Main questions
RQ1: Does the reader-specific effect of model disagreement reproduce across whole-text sets? RQ2: Does an equal-weight average of standardized model surprisal improve cross-text slope stability or held-out prediction relative to each component?

## Data and fixed choices
Use the same released MECO L2 records and GPT-2/XGLM scores as the original pilot. Preserve all original common-record filters, eligibility (180 valid words and 3 texts per initial half), outcome log total fixation duration, lexical controls, and odd/even 6-text split. Audit and use all previously identified eligible readers once; do not try sample sizes until significance appears. Preserve the 20 text splits and seeds from the original script. No new LM inference.

## Baselines and measures
Same observations for all predictors: GPT-2, XGLM, equal standardized-score average M, joint M+D. Primary descriptive metric is Pearson correlation of per-reader OLS slopes between text sets. Paired reader bootstrap uses 2,000 draws; intervals condition on fixed texts. Report variances, text-split sensitivity, and paired average-minus-component differences. Predictive analysis reports held-out RMSE and Gaussian log predictive density from models trained on the other half. Prediction and slope reliability answer separate questions. No classification or imbalance metric applies.

## Additional diagnostics fixed before results
1. Repeat the original computation on all eligible readers and compare with the original pilot, explicitly noting overlap.
2. For a population-level benchmark, estimate shared lexical and surprisal coefficients with reader-specific intercepts on training texts only. Estimate residual variance on training data. Evaluate Gaussian log density on held-out texts for the same readers in both directions. Report mean log-density gain over controls and RMSE. This is a pooled-slope OLS check, not the planned hierarchical analysis.
3. Compare the D correlation pooled across readers and after centering A/B slopes within language/site. This descriptive sensitivity does not establish within-site latent reliability. Resample whole sites as a second uncertainty check.
4. Preserve all 20 text-split results; they are correlated robustness checks, not 20 independent replications.

## Limitations and efficiency
No causal mechanism or cognitive-trait claim follows from noisy OLS slopes. Reader-bootstrap intervals omit text uncertainty and site clustering. Source filtering already used all texts, so prediction is a pipeline check rather than a pristine test set. Record runtime and software; all fits use local CPU and existing scores. New attention metrics and new model inference are future work. No XAI contribution is claimed.

## Planned confirmatory work within 4–6 weeks
Fit a regularized joint hierarchical model for reader M/D slopes in A/B, with item, reader and text variation, site adjustment and fixed lexical/spillover choices. Report D variances and covariance as well as correlation. Verify parameter recovery under realistic noise before trait interpretation. Compare models on identical held-out whole texts. Use one additional open base-model pair only after the core pipeline passes. Optional entropy extension is one GPT-2 analysis with a predefined measure; do not jointly expand prompts, architectures, layers and human subgroups.

## Coverage audit amendment before final expanded analysis
The first expanded run exposed two of the 873 candidate IDs with a missing initial half. pandas min had skipped missing values in the original eligibility expression. Neither ID appeared in the original 120-reader sample. The final expanded run explicitly requires both halves, leaving 871 eligible readers. This is a coverage correction, not an exclusion based on an outcome or significance. The original default command retains exact reproduction; expanded analyses must pass --require-complete-coverage.
