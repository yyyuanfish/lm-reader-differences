# Evidence map for the revised proposal

Search date: 15 December 2026. Targeted primary-source search, not a systematic review. DOI metadata checked where available; ACL/publisher pages provide the primary fallback. Statements of novelty remain provisional.

| ID | Primary source | Evidence inspected | Claim usable in proposal | Slot | Boundary |
|---|---|---|---|---|---|
| C22 | [Cevoli, Watkins & Rastle (2022), Prediction as a basis for skilled reading](https://doi.org/10.1098/rsos.211837) | Abstract and indexed full-text discussion | GPT-2 predictability measures relate to eye movements; contextual entropy describes uncertainty before the observed word | Prediction example, slide 2 | Its entropy is predictive-distribution entropy, not transformer attention entropy |
| H18 | [Hedge, Powell & Sumner (2018), The reliability paradox](https://doi.org/10.3758/s13428-017-0935-1) | Abstract and discussion | A reproducible average effect need not yield reliable distinctions among people | Motivation, slide 3 | General methodological evidence, not a finding about MECO |
| H24 | [Haller, Bolliger & Jäger (2024), Language models emulate certain cognitive profiles](https://aclanthology.org/2024.findings-acl.469/) | Abstract and paper sections 4–5 | Cognitive-profile interactions affect the predictive value of LM surprisal and entropy | Related work, slide 4 | Individual differences already have a substantial precedent |
| H26 | [Haller, Ding et al. (2026 issue), Replicate Me if You Can](https://doi.org/10.1111/cogs.70121) | Methods and results sections 4–5 | Reading-effect reliability varies by predictor and measure; individual surprisal reliability can be limited | Measurement and recovery, slides 4/16 | Different sessions/methods and data; not our exact cross-model contrast |
| M26 | [Milsthen et al. (2026), Who Relies More on Context?](https://doi.org/10.31234/osf.io/r265s_v1) | Local course paper full text, especially pp. 14–23 | Predictability-source reliability and proficiency relationships are already studied | Data and related work, slides 4/6 | Preprint. Their odd/even-word reliability is not identical to a whole-text M/D comparison |
| O22 | [Oh & Schuler (2022), Entropy- and Distance-Based Predictors From GPT-2 Attention Patterns](https://aclanthology.org/2022.emnlp-main.632/) | Abstract, definitions and experimental design | Attention-derived predictors can add reading-time predictive value beyond surprisal | Attention comparison, slides 9/13 | NAE requires normalization over prior tokens; raw attention weights do not establish a human mechanism |
| W23 | [Wilcox et al. (2023), Testing the Predictions of Surprisal Theory in 11 Languages](https://aclanthology.org/2023.tacl-1.82/) | Abstract | Surprisal and contextual entropy have crosslinguistic population-level evidence | Background reading | Cross-language evidence is not person-level measurement reliability |
| K24 | [Kuribayashi, Oseki & Baldwin (2024), Psychometric Predictive Power of Large Language Models](https://aclanthology.org/2024.findings-naacl.129/) | Abstract and prompting section | Instruction tuning and prompting did not consistently improve cognitive predictive fit over small base models in their tests | Background reading | Does not directly test GPT-6.3 Astra |
| API | [OpenAI deployment checklist](https://developers.openai.com/api/docs/guides/deployment-checklist) | Model/parameter compatibility, accessed 15 December 2026 | GPT-6.3 Astra requires reasoning effort and the documented setup excludes log-probability options | Background reading | Recheck API capabilities before any future scoring experiment |

## Proposed gap, with an explicit limit

H24 shows reader-dependent predictive fit, M26 compares predictability-source reliability, and H26 tests reading-effect reliability across occasions/methods. The proposed addition is to isolate the model-contrast component in one joint M+D specification and ask whether its reader effects covary across disjoint whole-text sets, alongside an out-of-sample comparison of personalized slopes, mixtures and model selection. The reviewed sources motivate this specific test; they do not prove that no related test exists anywhere in the literature. A larger targeted search and supervisor confirmation remain part of week 1.

## Search coverage

Queries included the exact teacher-supplied title; surprisal + individual differences + reliability; attention entropy + individual differences + reading; cross-model reader reliability; and instruction tuning/prompting + reading-time prediction. The paper on stable surprisal in participants' produced answers concerns language production, so it is not treated as direct evidence about sensitivity to surprisal while reading.

## Model references and boundaries

The two released measures were obtained from the [Milsthen et al. data repository](https://osf.io/ehgxk/). The model cards describe [GPT-2](https://huggingface.co/openai-community/gpt2) and [XGLM-564M](https://huggingface.co/facebook/xglm-564M). They differ on several dimensions, so the study cannot isolate multilingual training.

The second pair in the [matched analysis](alignment.md) uses [Qwen2.5-0.5B](https://huggingface.co/mlx-community/Qwen2.5-0.5B-4bit) and [SmolLM-135M](https://huggingface.co/mlx-community/SmolLM-135M-4bit) in 4-bit base versions. GPT-2 attention entropy was compared with surprisal using the same observations. The earlier Qwen3 and SmolLM3 suggestions remain untested. The [planned parameter recovery analysis](../plan/parameter-recovery.md) examines how well the design can distinguish equal stability from different measurement precision.

For spillover and individual differences see [Ding, Wilcox & Jäger](https://doi.org/10.1016/j.jml.2026.104823).
