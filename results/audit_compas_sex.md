# Bias audit: compas, attribute `sex` (privileged = 'Female')

Model: `lr`, trained without the sensitive attribute. Split seed 0: 3166 train / 1056 test rows. Label 1 is the favourable outcome.

## 1. Labels

Favourable base rate per group in the full data: Female 0.638, Male 0.503 (chi-squared p = 8.6e-15).

## 2. Proxies

A gradient-boosting model predicts `sex` from the features alone with cross-validated AUC **0.592** (0.5 = no information).

| feature | mutual_info | auc |
|---|---|---|
| priors_count | 0.014 | 0.603 |
| felony_charge | 0.006 | 0.538 |
| juv_fel_count | 0.005 | 0.518 |
| juv_other_count | 0.002 | 0.528 |
| age | 0.000 | 0.513 |
| juv_misd_count | 0.000 | 0.519 |
| log_jail_days | 0.000 | 0.561 |

## 3. Model behaviour on the test set

| group | n | base_rate | selection_rate | accuracy | tpr | fpr | fnr | ppv | npv | fn_fp_ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| Female | 207 | 0.638 | 0.729 | 0.696 | 0.833 | 0.547 | 0.167 | 0.728 | 0.607 | 0.537 |
| Male | 849 | 0.503 | 0.604 | 0.682 | 0.785 | 0.422 | 0.215 | 0.653 | 0.726 | 0.517 |

Accuracy 0.685, balanced accuracy 0.678, calibration (ECE) gap between groups 0.069.

| metric | value | 95% CI low | 95% CI high |
|---|---|---|---|
| statistical_parity_difference | -0.125 | -0.193 | -0.056 |
| disparate_impact | 0.828 | 0.754 | 0.917 |
| equal_opportunity_difference | -0.049 | -0.122 | 0.028 |
| equalized_odds_difference | 0.125 | 0.036 | 0.247 |
| predictive_parity_difference | -0.075 | -0.158 | 0.005 |

## 4. Where the gap comes from

Shuffle one feature at a time (cutting its link to the group) and re-measure SPD. Baseline SPD on this split: -0.125.

| feature | spd_after_shuffle | abs_spd_reduction |
|---|---|---|
| priors_count | -0.063 | 0.063 |
| log_jail_days | -0.113 | 0.012 |
| juv_other_count | -0.116 | 0.009 |
| felony_charge | -0.122 | 0.003 |
| juv_fel_count | -0.123 | 0.002 |
| juv_misd_count | -0.125 | 0.000 |
| age | -0.131 | -0.006 |

## 5. Intersections

Groups below 30 test rows are left out.

| attributes | group | n | base_rate | selection_rate | tpr | fpr | selection_gap |
|---|---|---|---|---|---|---|---|
| race x sex | African-American & Male | 504 | 0.450 | 0.510 | 0.722 | 0.336 | -0.119 |
| race | African-American | 617 | 0.486 | 0.543 | 0.740 | 0.356 | -0.086 |
| sex | Male | 849 | 0.503 | 0.604 | 0.785 | 0.422 | -0.025 |
| race x sex | African-American & Female | 113 | 0.646 | 0.690 | 0.795 | 0.500 | 0.061 |
| sex | Female | 207 | 0.638 | 0.729 | 0.833 | 0.547 | 0.101 |
| race x sex | Caucasian & Male | 345 | 0.580 | 0.742 | 0.855 | 0.586 | 0.113 |
| race | Caucasian | 439 | 0.590 | 0.749 | 0.861 | 0.589 | 0.121 |
| race x sex | Caucasian & Female | 94 | 0.628 | 0.777 | 0.881 | 0.600 | 0.148 |

