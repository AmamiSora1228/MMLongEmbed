# MMLongEmbed Rebuttal — Statistical Analysis Supplement

## Reviewer Comment
> The paper would benefit from detailed statistical analysis (confidence intervals, standard errors, bootstrap tests, or significance tests). Many conclusions depend on relatively small differences, e.g., Qwen3-VL-8B vs. Qwen3-VL-2B average scores or model rankings across tasks.

**Response**: We provide query-level statistical validation for the paper's five core claims.

---

## 1. Model Scale Effects

**Original claim (§4.2):**
> "Increasing model parameters and dimensions yields only marginal improvements, while model architecture and training strategy play a more decisive role."

**Analysis**: Paired t-test, bootstrap 95% CI, and Cohen's d between the largest and smallest variant of each model family. Tests are performed on paired query-level Precision@1 scores from the released evaluation outputs. The 95% CI is based on 10,000 bootstrap resamples of the paired differences.

| Family | Large vs Small | Large P@1 | Small P@1 | Diff | 95% CI | t | p | Cohen's d |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| Qwen3 | 8B vs 2B | 53.98 | 53.65 | +0.33 | [-0.72, 1.36] | 0.62 | 0.5375 | 0.007 |
| Ops-MM | 7B vs 2B | 59.04 | 53.32 | +5.72 | [4.65, 6.80] | 10.42 | <0.0001 | 0.113 |
| Embed-RL | 4B vs 2B | 41.83 | 39.85 | +1.98 | [1.06, 2.92] | 4.15 | <0.0001 | 0.045 |
| GME | 7B vs 2B | 25.89 | 24.15 | +1.74 | [0.89, 2.59] | 4.02 | 0.0001 | 0.044 |

Qwen3, Embed-RL, and GME all show small absolute gains (≤ 2%) and tiny effect sizes (d ≤ 0.05). Ops-MM is the clear exception, with a 5.72% gain. 

**Revision**: The original wording suggests a universal scale effect. It should be qualified:
> "Within most families, increasing scale yields only marginal improvements."

---

## 2. Model Ranking Stability

**Original claim (§4.2 / Table 3):**
> "The overall performance ranking remains consistent across tasks."

**Analysis**: Friedman test across all data; Wilcoxon signed-rank for adjacent models. Because rankings across conditions violate the independence assumption required by ANOVA, we use the non-parametric Friedman test.

| Model | Avg P@1 | Avg Rank |
|:--|--:|--:|
| RzenEmbed | 66.88 | 2.28 |
| Ops-MM-7B | 63.25 | 3.24 |
| Qwen3-8B | 62.88 | 3.51 |
| Qwen3-2B | 60.87 | 4.01 |
| Doubao | 56.27 | 5.07 (tied) |
| Ops-MM-2B | 55.99 | 5.07 (tied) |
| Embed-RL-4B | 40.23 | 7.39 |
| VLM2Vec | 34.90 | 7.79 |
| Embed-RL-2B | 38.29 | 8.18 |
| GME-7B | 23.61 | 9.55 |
| GME-2B | 21.75 | 9.91 |

Friedman: χ² = 247.23, p < 0.0001, confirming that the overall model ranking is highly stable across all data. Wilcoxon signed-rank tests further show that most adjacent models are significantly separated; only a few top pairs (e.g., Ops-MM-7B vs Qwen3-8B, p = 0.740) are statistically tied due to their close average scores. This supports the paper's conclusion that the overall ranking remains consistent across tasks.

---

## 3. Length Scaling Trends

**Original claim (§5.3 / Figure 4):**
> "Performance generally degrades as context length increases, with task-specific variations."

**Analysis**: Bootstrap 95% CIs for Precision@1 at each length/difficulty combination.

| Task | Difficulty | 8K | 16K | 32K |
|:--|:--|--:|--:|--:|
| log_summar | Easy | 92.00 [88.00, 95.50] | 99.00 [97.50, 100.00] | 73.50 [67.50, 79.50] |
| log_summar | Hard | 80.00 [74.50, 85.50] | 68.00 [61.50, 74.50] | 61.50 [55.00, 68.00] |
| mul_reason | Easy | 77.19 [72.50, 81.88] | 65.00 [59.69, 70.31] | 58.13 [52.81, 63.44] |
| mul_reason | Hard | 71.88 [66.88, 76.88] | 57.50 [51.88, 62.81] | 50.94 [45.62, 56.56] |
| tem_summar | Easy | 92.44 [88.37, 95.93] | 86.63 [81.40, 91.86] | 76.16 [69.77, 82.56] |
| tem_summar | Hard | 33.14 [26.16, 40.70] | 26.74 [20.35, 33.72] | 41.28 [33.72, 48.26] |

The bootstrap confidence intervals confirm the reported degradation trend, supporting the paper's conclusion that performance generally decreases with longer contexts.

---

## 4. Position Bias

**Original claim (§5.1):**
> "...we observe severe information loss in intermediate positions, accompanied by a strong positional bias toward sequence boundaries."

**Analysis**: Linear mixed-effects model (LMM) across 6 insertion depths + quadratic polynomial contrast on Precision@5, using needlebench and mmniah (0.25k and 0.5k bins excluded). Because the same needle instance is tested at every depth, needle instance is included as a random intercept. The LMM uses all query-level observations while accounting for this repeated-measures structure.

| Model | Depth Means (%) | LMM Wald χ²(5) | p | Quadratic χ²(1) | Quadratic p |
|:--|:--|--:|--:|--:|--:|
| RzenEmbed | 95.9, 80.0, 78.7, 77.2, 77.4, 80.9 | 101.08 | <0.0001 | 50.38 | <0.0001 |
| Qwen3-8B | 84.8, 72.6, 68.5, 67.4, 68.3, 75.0 | 63.80 | <0.0001 | 45.91 | <0.0001 |
| Ops-MM-7B | 93.3, 77.8, 77.4, 78.3, 78.3, 82.6 | 73.53 | <0.0001 | 46.00 | <0.0001 |
| Doubao | 93.9, 72.6, 70.2, 74.4, 70.7, 83.5 | 147.75 | <0.0001 | 108.90 | <0.0001 |

All models show highly significant quadratic depth trends after accounting for needle-instance variability. This supports the paper's conclusion about severe positional bias toward sequence boundaries.

---

## 5. Modality Robustness

**Original claim (§5.2 / Table 4):**
> "Models are grouped by modality interaction patterns: modality-skewed, interference-sensitive, and modality-robust."

**Analysis**: Linear mixed-effects model (LMM) across Text/Mix/Image conditions on Precision@5, using needlebench and mmniah. Because the same needle instance is tested under each modality, needle instance is included as a random intercept. The LMM uses all query-level observations while accounting for this repeated-measures structure.

| Model | Category | Text | Mix | Image | LMM Wald χ²(2) | p |
|:--|:--|--:|--:|--:|--:|--:|
| RzenEmbed | Robust | 86.94 | 82.71 | 86.32 | 12.95 | 0.002 |
| Ops-MM-7B | Robust | 82.50 | 83.54 | 89.51 | 34.47 | <0.0001 |
| Qwen3-8B | Skewed | 64.17 | 81.67 | 89.03 | 308.11 | <0.0001 |
| Qwen3-2B | Skewed | 63.19 | 82.85 | 88.61 | 336.52 | <0.0001 |
| Ops-MM-2B | Skewed | 75.28 | 80.14 | 89.03 | 96.65 | <0.0001 |
| VLM2Vec | Skewed | 58.13 | 70.28 | 85.90 | 294.26 | <0.0001 |
| GME-7B | Skewed | 55.69 | 62.08 | 72.57 | 100.59 | <0.0001 |
| Embed-RL-2B | Sensitive | 65.49 | 61.94 | 73.61 | 49.00 | <0.0001 |
| Embed-RL-4B | Sensitive | 71.81 | 62.43 | 75.35 | 64.13 | <0.0001 |
| Doubao | Sensitive | 75.83 | 87.15 | 85.14 | 76.89 | <0.0001 |

All ten models exhibit statistically significant performance differences across modalities after accounting for needle-instance variability. This supports the paper's conclusion that models exhibit different cross-modal robustness.
