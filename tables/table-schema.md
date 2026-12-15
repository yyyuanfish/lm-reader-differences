# Table schema

| Table | Rows | Measures | Source | Aggregation |
|---|---|---|---|---|
| Cross-text stability | GPT2, XGLM, Average, Contrast; original/full cohort | r and reader-bootstrap 95% interval | original and expanded pilot_correlations.csv | Pearson across readers, 2,000 paired draws |
| Paired difference | Average minus GPT2 / XGLM | delta r and paired interval | paired_reliability_differences.csv | subtract correlations inside each resample |
| Shared-slope prediction | Controls, GPT2, XGLM, Average, Joint | test RMSE and mean log-density gain | population_prediction.csv | both directions, observations weighted equally |
| Robustness | fixed split, 20 historical draws, all 462 partitions, language-centered sensitivity | r and interval or range | diagnostic tables | no independent-replication interpretation |
