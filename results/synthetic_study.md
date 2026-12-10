# Synthetic bias injection, strength 0.3, mean of 5 seeds

Accuracy and SPD are measured against the clean (unbiased) test labels.


## group hidden from the model

| Method | label: acc / SPD | selection: acc / SPD | measurement: acc / SPD |
|---|---:|---:|---:|
| Baseline | 0.774 / -0.070 | 0.783 / -0.018 | 0.781 / -0.062 |
| Reweighing | 0.779 / -0.022 | 0.784 / +0.001 | 0.781 / -0.065 |
| DI remover | 0.779 / -0.008 | 0.784 / +0.040 | 0.784 / -0.005 |
| Prejudice remover | 0.779 / -0.009 | 0.783 / +0.038 | 0.781 / -0.010 |
| Exp. gradient (DP) | 0.777 / -0.033 | 0.784 / +0.019 | 0.782 / -0.032 |
| Group thresholds (EO) | 0.739 / -0.062 | 0.779 / -0.002 | 0.778 / -0.004 |
| Reject option | 0.780 / -0.039 | 0.782 / +0.015 | 0.782 / +0.001 |

## group given to the model

| Method | label: acc / SPD | selection: acc / SPD | measurement: acc / SPD |
|---|---:|---:|---:|
| Baseline | 0.766 / -0.201 | 0.781 / -0.064 | 0.784 / +0.003 |
| Reweighing | 0.778 / -0.072 | 0.784 / -0.002 | 0.784 / -0.003 |
| DI remover | 0.765 / -0.202 | 0.781 / -0.063 | 0.783 / +0.004 |
| Prejudice remover | 0.777 / -0.055 | 0.783 / +0.014 | 0.784 / -0.004 |
| Exp. gradient (DP) | 0.778 / -0.039 | 0.784 / +0.020 | 0.783 / +0.010 |
| Group thresholds (EO) | 0.741 / -0.066 | 0.779 / -0.005 | 0.780 / -0.006 |
| Reject option | 0.779 / -0.027 | 0.781 / +0.019 | 0.782 / +0.023 |
