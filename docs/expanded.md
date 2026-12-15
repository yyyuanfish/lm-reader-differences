# Expanded analysis and figure guide

## Which observations enter the models?

The [original filters](methods.md#data-and-inclusion) yield 924,923 fixated reader–word records from 1,106 L2 readers. Text numbers correspond to the 12 passages. Set A uses odd passage numbers, B even. A reader needs 180 retained observations and three distinct passages **in each half**. The historical candidate list had 873 IDs because a row minimum skipped absent halves. Explicit coverage checks remove two incomplete cases, leaving **871 readers, 796,603 records, 1,583 word positions**. Both incomplete cases were outside the original 120. The same 871 contribute to both primary questions. The source includes 24 language labels.

## What does one point mean?

[Scatter](../figures/expanded_contrast.png) · [Coordinates](../results/expanded/contrast_coordinates.csv) · [Slope intervals](../results/expanded/pilot_correlations.csv)

1. Compute each model’s z scores across the distinct retained word positions, with population standard deviations. Raw GPT-2 and XGLM word scores correlate at 0.752. The mean M equals (zGPT2 + zXGLM) / 2. The signed contrast D equals (zGPT2 − zXGLM) / 2. Swapping the model labels reverses both D slopes and leaves their correlation unchanged. An absolute difference would ask another question.
2. For each reader and each text half, regress natural-log total fixation duration in ms on M and D together with length, frequency, within-text word position and passage indicators. The D coefficient measures how log time shifts toward relatively greater GPT-2 surprise at fixed M. It is a conditional association. Readers have no direct access to the model predictions.
3. Pair the two D slopes by reader and compute Pearson's r across readers. Each dot has one slope on each axis. The anonymized points are rounded to 12 decimal places. The estimates use full precision.
4. Draw 871 readers with replacement 2,000 times using seed 20261216. Keep all slopes for the same reader together. Take the 2.5th and 97.5th percentiles of the recomputed correlations. Intervals condition on these passages.

**中文读图**　横纵轴都是同一位读者的斜率，分别来自两组完整文章。点云略向右上方倾斜，但分散很大。r = 0.090 的含义是两组之间只有弱正相关。它无法支持给某位读者贴上某种模型偏好的标签。

## How much depends on the choice of passages?

[Histogram](../figures/expanded_splits.png) · [All partitions](../results/expanded/all_partitions.csv) · [Bin counts](../results/expanded/partition_bins.csv) · [Checks](../results/expanded/material_checks.json)

The initial pilot drew 20 additional partitions, with 19 distinct unordered splits. An exploratory extension enumerates all C(12,6)/2 = 462 balanced splits, including the original split, with text 1 always on the first side. Each split uses the original 871 as its starting pool. The existing sensitivity criterion requires 100 rows and two passages per half. Counts range from 842 to 871. This more permissive criterion is used **only** for regrouping. A common subset of 690 readers qualifies for every split.

Within each reader and passage, subtract the mean of each predictor and outcome. This projects out the passage indicators. Sum the resulting cross-products over texts in each half, then solve for the regression coefficients. The script checks the fixed-split slopes against row-level least squares, reproduces all 20 prior draws and verifies that the original 120 slope vectors recur in the expanded set.

**中文读图**　每根柱子数的是文章分法，横轴标出宽度为 0.02 的区间中点。例如 0.11 对应 [0.10, 0.12)，共 149 种分法。全部分法的中位数是 0.101。固定同一批 690 人时，中位数为 0.125，范围为 0.049 至 0.183。分法共享读者和文章，因此不能把柱高当作独立重复实验的成功次数。

## Does equal weighting help?

[Paired charts](../figures/population_prediction.png) · [Prediction folds](../results/expanded/population_prediction_folds.csv) · [Pooled results](../results/expanded/population_prediction.csv) · [Paired differences](../results/expanded/paired_reliability_differences.csv)

The single-predictor models use GPT-2, XGLM or M separately. The average is taken over standardized word scores **before** estimation. The M slope in M+D has a different interpretation.

**Prediction.** Fit one set of regression coefficients shared by all readers and a training intercept for each reader. Estimate scaling from distinct training words. Controls include length, frequency and position. Omit passage indicators because test passages are unseen. Train on odd passages, test on even, then reverse. Within each fold estimate Gaussian variance as training residual sum of squares divided by the training observation count. Each held-out log duration contributes −0.5 × [ln(2πσ²) + error²/σ²]. Pool both folds by observation. Subtract the mean score for controls and multiply by 1,000. Higher gains indicate better prediction of log times. A nat is a natural-log unit. Per-reader prediction in heldout_prediction.csv is a separate secondary benchmark. These are the same readers in both folds. The released outlier masks use all texts and some word-level information can carry over through preprocessing. The tiny gain has no uncertainty estimate.

**Reader measurement.** For each predictor, estimate separate slopes per reader and half, then correlate the two sets of slopes. For paired uncertainty subtract the component’s r from the average’s r inside each resample. The upper endpoint versus GPT-2 is −0.00137, close to zero.

**中文读图**　左图比较谁更能预测同一批人阅读新文章的时间。相对控制组，平均分每千条记录提高 5.072 nats，GPT-2 提高 4.597。右图把目标换成比较读者，GPT-2 单独使用时的相关为 0.337，平均分为 0.305。两个图的单位不同，只比较各图内部的数值。预测微弱改善和个体斜率更稳定是两个不同的判断。

## What changes with more readers?

[Interval comparison](../figures/expanded_stability.png) · [Table](../results/expanded/stability_comparison.csv) · [Sampling illustration](../results/expanded/resampling_precision.csv) · [Language sensitivity](../results/expanded/site_sensitivity.csv)

The additional 751 alone give D r = 0.100 [0.026, 0.174]. Centering each side within the 24 language labels yields r = 0.088, with a descriptive label-cluster bootstrap interval [0.021, 0.152]. Language labels may combine multiple sites. The resampling illustration draws with replacement 5,000 times per sample size from the observed D pairs. It conditions on these estimates, so it cannot give prospective power for an unknown latent effect. The 871-reader illustration uses a separate random sequence from the 2,000-draw primary bootstrap.

**中文读图**　空心点是 120 人样本，实心点是包含原样本的 871 人。横线表示在文章固定时对读者重抽样得到的区间。扩样使我们更能确定观察到的关联偏弱。它没有增加每个人读过的文章数，也无法排除每人斜率含有估计误差。下一步会用参数恢复模拟和分层模型检验这个问题。
