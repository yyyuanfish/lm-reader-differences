# Figure data contract

All empirical figures use real released human eye-tracking data and released LM word scores. Conceptual illustrations in slides carry an explicit illustration label and do not represent pilot observations.

| Figure | Data | Status | Source | Generator | Outputs |
|---|---|---|---|---|---|
| Expanded stability | results/expanded/stability_comparison.csv | Real | run_pilot.py, original results | scripts/plot_expanded.py | figures/expanded_stability.png and .svg |
| Expanded contrast | results/expanded/contrast_coordinates.csv | Real | full eligible cohort, paired M+D fits | scripts/plot_expanded.py | figures/expanded_contrast.png and .svg |
| Text split sensitivity | results/expanded/all_partitions.csv and partition_bins.csv | Real | all 462 unique balanced splits from check_materials.py | scripts/plot_expanded.py | figures/expanded_splits.png and .svg |
| Population prediction | results/expanded/population_prediction.csv and stability_comparison.csv | Real | shared-slope OLS trained on opposite text set and reader-specific stability fits | scripts/plot_expanded.py | figures/population_prediction.png and .svg |

The scatter coordinates are shared to 12 decimal places. Correlations and paired differences use unrounded slopes. Bars in the prediction panel multiply per-observation log-density gains by 1,000. The stand-alone plots and editable charts use identical data and category order. The interval plot corresponds to the cohort comparison table.
