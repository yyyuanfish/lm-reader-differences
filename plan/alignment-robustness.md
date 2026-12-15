# Additional checks after seeing the first two-model estimates

The primary normalized attention entropy (NAE) rule averages over layers, heads and tokens in a word. After obtaining the GPT-2 results, we checked the original aggregation in [Oh and Schuler (2022), section 4.2](https://aclanthology.org/2022.emnlp-main.632.pdf). They use the top layer, aggregate over its heads and **sum** across subword tokens. Add this raw-attention NAE variant with and without controlling GPT-2 token count and preceding-word surprisal. The mean versus sum across heads is immaterial after standardization. The outcome, cleaned input, statistical model and split still differ from their study.

Repeat prediction with one held-out passage at a time. Include the same train-only inner tuning. Treat the initial two-fold analysis as primary even if these checks give different conclusions. A further check examines single-token words when wordpiece count dominates a predictor. Also decompose the cost of fitting unconstrained personal weights using a partially pooled weight fixed at 25% personal and 75% population. This is a diagnostic choice, not a tuned deployment rule.

The core question is whether the component that generalizes across readers' text sets is also worth personalizing in a held-out prediction test. Avoid choosing the best definition after seeing its effects.
