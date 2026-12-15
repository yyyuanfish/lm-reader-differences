# Original 120-reader pilot figures / 初版图表讲解

For the current figures see the [871-reader analysis / 最新扩样图表讲解](expanded.md).

These standalone figures use the same numerical results and scatter coordinates as the local proposal presentation. The pilot reanalyses public human eye-tracking data and released GPT-2/XGLM scores. It does not contain new Qwen, SmolLM or Astra inference.

## First explain what was measured

中文：原始数据里一行是一个人读一个词时的观测。先把词长、词频和位置等影响控制住，再为每位读者估计 surprisal 与 log 总注视时间之间的斜率。然后把完整文章分成两组，在两组里各估计一次。我们最后关心的是：第一组里效应较大的读者，在第二组里是否也较大？

English: “Each raw observation is a reader looking at a word. I estimate the relationship between surprisal and log reading time separately for each reader in two sets of texts. I then ask whether the ranking of reader effects repeats across those sets.”

There are **120 readers, 109,363 observations, 1,583 usable word positions and 12 texts**. The two initial sets contain six complete texts each: odd versus even text numbers. The correlation is across readers, not across the 109,363 observations.

## Figure 1: does averaging help?

![Reader slope stability](../figures/slope_stability.png)

### Read it in this order

1. Start with the sample size: 120 readers. These are preliminary results from the same readers for all three predictors.
2. Read the three correlations: GPT-2 **0.34**, XGLM **0.07**, and their equal-weight average **0.23**. Larger positive values mean stronger agreement in reader-effect ranking between the two text sets.
3. Explain the intervals as uncertainty from resampling readers. They are not ranges containing 95% of individual readers.
4. Explain the paired comparison from the result table: average minus GPT-2 is **−0.12**, with a 95% interval **[−0.19, −0.04]**. The average is less stable than GPT-2 in this pilot. It is more stable than XGLM: **+0.16 [0.05, 0.26]** in the full output.

**English script, about 45 seconds:**

“This comparison asks whether averaging two models gives a more repeatable description of readers. GPT-2 has a cross-text correlation of 0.34, XGLM has 0.07, and their average has 0.23. So averaging falls between the two models. The paired bootstrap comparison is negative relative to GPT-2, with an interval below zero. In this sample and text split, averaging did not improve slope stability over the stronger baseline. That is a useful reason to test averaging rather than assume that it helps.”

**中文记忆法：** 先说“排名能否重复”，再说三个数，最后说平均没有超过 GPT-2。不能讲成“平均一定不好”，也不能只凭两条单独置信区间重叠与否判断两个相关是否不同。这里使用同一批重抽读者直接计算差值。

**Possible question:** Why is the average weaker?

**Answer:** “One possibility is that adding the less stable predictor dilutes useful information, but this pilot does not identify the mechanism. Scaling, model-score structure and slope-estimation noise are also relevant.”

**Exact source:** [pilot_correlations.csv](../results/pilot_correlations.csv), [paired_reliability_differences.csv](../results/paired_reliability_differences.csv). The average row is the standalone predictor M, not the M coefficient from a joint M+D regression.

## Figure 2: does model disagreement repeat?

![Reader model contrast](../figures/reader_contrast.png)

### What each part means

- **One point = one reader.** There are 120 points. A point is not a word, a trial or a model.
- **Horizontal axis:** that reader's estimated D slope in text set A.
- **Vertical axis:** the same reader's estimated D slope in text set B.
- Both axes are coefficients from regressions that include shared surprisal M, model contrast D and controls. D = (zGPT-2 − zXGLM)/2; M = (zGPT-2 + zXGLM)/2.
- A positive D coefficient means that, holding M and controls fixed, reading time rises as GPT-2 surprisal becomes larger relative to XGLM surprisal. It does not mean that this reader “uses GPT-2.”
- If individual contrast effects repeated strongly, readers high on the horizontal axis would tend to be high on the vertical axis. A broadly upward pattern would appear. Exact agreement on the diagonal is not required for positive correlation.
- The estimated correlation is **r = 0.03**, with a 95% reader-bootstrap interval of **[−0.17, 0.25]**. That is a weak observed relationship with considerable uncertainty.

**English script, about 60 seconds:**

“Each point represents one reader. The horizontal axis is that reader's estimated model-contrast effect in one set of texts, and the vertical axis is the same effect in the other set. The contrast compares GPT-2 with XGLM while controlling their shared surprisal. If the model-specific reader effect repeated strongly, I would expect an upward relationship. Here the correlation is approximately 0.03, and the interval runs from minus 0.17 to 0.25. This pilot therefore does not show a clearly repeatable contrast. But the slopes are noisy, and the interval is too broad to conclude that the underlying stable effect is absent. This motivates the planned hierarchical analysis and parameter-recovery study.”

**中文记忆法：** 点是人，横纵轴是同一个人在不同文章里的 D 斜率。现在看不到清晰的向上关系，但“没有清楚证据”不等于“证明不存在”。OLS 斜率本身有测量误差，所以 r 很小不能直接当作真实个体差异为零。

**Possible question:** Does D mean the difference between two separately estimated reader slopes?

**Answer:** “No. D is a word-level contrast predictor. The plotted values are its coefficients from a regression containing M and D together. Algebraically, this joint model is a reparameterisation of including both standardized model scores.”

**Possible question:** Is this reliability?

**Answer:** “It is the cross-text correlation of noisy estimated slopes. I use it as an exploratory stability check. A latent reliability or reader-effect covariance estimate needs a model that accounts for estimation error, together with recovery checks.”

**Exact source:** [reader_slopes.csv](../results/reader_slopes.csv) for unrounded coefficients; [slide11_reader_contrast.csv](../plot_data/slide11_reader_contrast.csv) for the six-decimal chart coordinates. Changing model order flips both axes and leaves their correlation unchanged.

## Figure 3: prediction and different text splits

![Prediction and split sensitivity](../figures/prediction_and_splits.png)

### Left side: can the model predict other texts?

Train each reader's model on set A and predict that same reader on set B; then reverse the direction. Scaling is learned on training words only. Pool squared errors across the 109,363 predictions and take their square root.

RMSE is measured on **natural-log milliseconds**, so **lower is better**. Controls score **0.4995**, GPT-2 **0.4975**, XGLM **0.4982**, and the average **0.4975**, after rounding. The exact GPT-2 and average values are 0.497539 and 0.497454. This very small difference is not a demonstrated meaningful advantage. No prediction-comparison interval is reported.

中文：左边问“预测别的文章准不准”，斜率稳定性图问“给读者排出来的效应顺序稳不稳”。两者不是同一个问题，所以平均模型可以稍微降低预测误差，却没有提高斜率稳定性。这里也不是预测从未见过的新读者。

### Right side: does the initial text split dominate the result?

The same sampled readers are analysed on **20 additional balanced text splits**, chosen with a fixed random seed. Their D correlations range from **0.013 to 0.195**, with a median of **0.092**. These are overlapping sensitivity analyses; the range is not a confidence interval, and the splits are not independent replications.

**English script, about 45 seconds:**

“These are two secondary checks. On the left, I train on one text set and predict the other for the same readers. Prediction errors are close: adding surprisal improves slightly over controls, and GPT-2 and the average round to the same value. On the right, I repeat the contrast analysis over twenty other balanced text splits. The correlations remain small but vary with the split. These overlapping splits are sensitivity checks, not independent replications. Neither result resolves the uncertainty about stable model-specific reader effects.”

**Important qualification if asked:** the released residual-based outlier flags were constructed across texts. Train-only scaling does not remove that preprocessing dependence. Present this as a pilot pipeline check, not a pristine held-out benchmark.

**Exact source:** [heldout_prediction.csv](../results/heldout_prediction.csv), [prediction_by_reader.csv](../results/prediction_by_reader.csv), [text_split_sensitivity.csv](../results/text_split_sensitivity.csv).

## A concise explanation of what has actually run

“I downloaded the public MECO release and the authors' existing GPT-2 and XGLM word scores. After common filtering and a coverage rule, I sampled 120 readers using a fixed seed. I fitted per-reader regressions separately in two sets of complete texts, compared their coefficients across sets, and used two thousand paired reader-bootstrap samples to quantify uncertainty. I also checked prediction on the other text set and twenty alternative splits. All of these outputs are reproducible from the scripts in the repository. The new-model scoring and hierarchical model are the next steps.”

中文：你已经完成的是一个真实、可复现的 baseline reanalysis，而不是新模型的全部论文实验。汇报时把“已经做了什么”和“准备做什么”分开。原始数据来源、筛选阈值、模型公式、随机种子和限制都在 [完整方法](methods.md) 里。

## Consistency with the PowerPoint

The standalone plots use the same result tables as the local slides. All 120 scatter coordinates match the local presentation chart. Presentation files and full slide screenshots are not distributed in this repository. [The plotting script](../scripts/plot_results.py) creates the PNG/SVG figures, and [the verification script](../scripts/verify_artifacts.py) checks the coefficients, numerical summaries and plotting data. See [the recorded check](../checks/verification.json).

## What to ask the teacher after these figures

“Would you agree that the joint model-contrast effect should be the primary target, with averaging as a secondary comparison?”

“For a four-to-six-week project, would a parameter-recovery study and a joint hierarchical analysis of this contrast be a sufficiently focused main contribution?”

“Should I prioritise better measurement of the existing contrast before adding more model pairs or proficiency interactions?”

“Which nearby papers would you regard as the closest comparison for the proposed novelty claim?”
