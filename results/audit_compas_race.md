# Bias audit: compas, attribute `race` (privileged = 'Caucasian')

Model: `lr`, trained without the sensitive attribute. Split seed 0: 3166 train / 1056 test rows. Label 1 is the favourable outcome.

## 1. Labels

Favourable base rate per group in the full data: African-American 0.477, Caucasian 0.609 (chi-squared p = 5.6e-21).

## 2. Proxies

A gradient-boosting model predicts `race` from the features alone with cross-validated AUC **0.656** (0.5 = no information).

| feature | mutual_info | auc |
|---|---|---|
| priors_count | 0.028 | 0.611 |
| age | 0.018 | 0.617 |
| juv_misd_count | 0.006 | 0.527 |
| juv_fel_count | 0.001 | 0.519 |
| juv_other_count | 0.000 | 0.515 |
| felony_charge | 0.000 | 0.550 |
| log_jail_days | 0.000 | 0.540 |

## 3. Model behaviour on the test set

| group | n | base_rate | selection_rate | accuracy | tpr | fpr | fnr | ppv | npv | fn_fp_ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| African-American | 636 | 0.476 | 0.530 | 0.698 | 0.739 | 0.339 | 0.261 | 0.665 | 0.736 | 0.699 |
| Caucasian | 420 | 0.610 | 0.760 | 0.674 | 0.855 | 0.610 | 0.145 | 0.687 | 0.634 | 0.370 |

Accuracy 0.688, balanced accuracy 0.682, calibration (ECE) gap between groups 0.027.

| metric | value | 95% CI low | 95% CI high |
|---|---|---|---|
| statistical_parity_difference | -0.230 | -0.286 | -0.174 |
| disparate_impact | 0.698 | 0.636 | 0.762 |
| equal_opportunity_difference | -0.116 | -0.183 | -0.049 |
| equalized_odds_difference | 0.270 | 0.176 | 0.364 |
| predictive_parity_difference | -0.022 | -0.094 | 0.047 |

## 4. Where the gap comes from

Shuffle one feature at a time (cutting its link to the group) and re-measure SPD. Baseline SPD on this split: -0.230.

| feature | spd_after_shuffle | abs_spd_reduction |
|---|---|---|
| age | -0.141 | 0.089 |
| priors_count | -0.144 | 0.086 |
| felony_charge | -0.220 | 0.010 |
| log_jail_days | -0.224 | 0.005 |
| juv_misd_count | -0.227 | 0.003 |
| juv_fel_count | -0.230 | 0.000 |
| juv_other_count | -0.236 | -0.006 |

## 5. Intersections

Groups below 30 test rows are left out.

| attributes | group | n | base_rate | selection_rate | tpr | fpr | selection_gap |
|---|---|---|---|---|---|---|---|
| race x sex | African-American & Male | 523 | 0.442 | 0.499 | 0.727 | 0.318 | -0.122 |
| race | African-American | 636 | 0.476 | 0.530 | 0.739 | 0.339 | -0.091 |
| sex | Male | 849 | 0.509 | 0.589 | 0.775 | 0.396 | -0.032 |
| race x sex | African-American & Female | 113 | 0.637 | 0.673 | 0.778 | 0.488 | 0.051 |
| race x sex | Caucasian & Male | 326 | 0.617 | 0.733 | 0.831 | 0.576 | 0.112 |
| sex | Female | 207 | 0.614 | 0.754 | 0.850 | 0.600 | 0.132 |
| race | Caucasian | 420 | 0.610 | 0.760 | 0.855 | 0.610 | 0.138 |
| race x sex | Caucasian & Female | 94 | 0.585 | 0.851 | 0.945 | 0.718 | 0.230 |

