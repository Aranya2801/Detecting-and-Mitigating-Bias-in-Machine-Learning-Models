# Detecting and mitigating bias in machine learning models

This repo is a small library (`biasaudit`) plus a set of experiments on group fairness in binary classifiers. I implemented the standard fairness metrics and five of the six mitigation methods myself, checked them against fairlearn where an equivalent exists, and then used them to ask three questions:

1. How biased is a plain model on COMPAS, and how does it compare with the COMPAS score that was actually used in Broward County?
2. What does each mitigation method cost in accuracy, and does it matter whether the model is allowed to see the sensitive attribute?
3. If we know *how* the data got biased, which method undoes it? On real data you can't check this, so I built a synthetic world where the unbiased labels are known.

![Accuracy vs. fairness trade-off on COMPAS (race)](figures/tradeoff_compas_race.png)

## What I found

All numbers are test-set means over 10 random 60/20/20 splits of the ProPublica COMPAS data (5,278 people, African-American vs. Caucasian), unless stated otherwise. Label 1 means "did not reoffend within two years", so a positive prediction is the favourable one. SPD is the selection rate of the unprivileged group minus that of the privileged group.

### The deployed score is no better than a simple model

Treating COMPAS "low risk" (decile 1-4) as a favourable prediction gives 0.650 accuracy, SPD -0.245 and a true-positive-rate gap of -0.193 against African-American defendants. A logistic regression on age, prior counts, juvenile counts, charge degree and jail time, with race left out, gets 0.678 accuracy, SPD -0.229 and a TPR gap of -0.119. Neither is fair, but the commercial tool doesn't buy any accuracy for its extra disparity.

### Hiding race makes the disparity expensive to fix

The gradient-boosting proxy scan predicts race from the seven features with AUC 0.656, so the features carry some race information, but not much. Methods that never see race at prediction time (exponentiated gradient, prejudice remover) can only close the gap by distorting how they use age and priors. Both end up on the same curve and reach parity at about 0.58-0.59 accuracy. Give them the race column and reweighing, prejudice remover and exponentiated gradient (DP) reach |SPD| of 0.015-0.034 at 0.657-0.660 accuracy. Methods that use group membership after training (DI remover, group thresholds, reject option) end up in the same 0.65-0.67 range.

| Method (race, logistic regression) | Accuracy | SPD | Equalized odds gap |
|---|---:|---:|---:|
| COMPAS score (deployed) | 0.650 | -0.245 | 0.232 |
| Baseline, race not a feature | 0.678 | -0.229 | 0.272 |
| Reweighing | 0.675 | -0.222 | 0.267 |
| DI remover | 0.665 | -0.007 | 0.074 |
| Exponentiated gradient (DP) | 0.592 | -0.048 | 0.089 |
| Group thresholds (EO) | 0.653 | -0.062 | 0.075 |
| Reject option | 0.662 | -0.041 | 0.089 |

Full tables with standard deviations, the gradient-boosting results, the sex attribute and the aware/unaware comparison are in [results/benchmark_compas.md](results/benchmark_compas.md).

### Reweighing needs the attribute

The weights balance (group, label) cells, but if the learner can't see the group it has very little to adjust. With race as a feature, the unconstrained model has |SPD| 0.262 and reweighing brings it down to 0.020.

On the other hand, giving the model the attribute without any constraint makes things worse. For sex, the baseline |SPD| goes from 0.137 to 0.295 once sex is a feature. Women reoffend less in this data and the model uses that directly.

### Under label bias, fairness can raise true accuracy

In the synthetic study (figure below), a fraction of the minority group's positive labels are recorded as negative. Models trained on those labels and scored against the clean ones get more accurate when constrained to parity: at bias strength 0.3, with the group given to the model, the baseline gets 0.766 and reweighing / exponentiated gradient / prejudice remover get 0.777-0.778. Wick et al. (2019) reported the same effect. The exception is group thresholds for equalized odds (0.741). It equalizes error rates measured against the biased labels, so it bakes the bias into the target.

### Each kind of bias needs a different fix

With measurement bias (the minority group's features under-read their true ability), reweighing does nothing (SPD -0.065 vs. -0.062 for the baseline), because the labels are already balanced. The DI remover, which re-aligns feature distributions across groups, fixes it completely (SPD -0.005) at no accuracy cost. A model that simply sees the group also corrects it on its own, since the training labels are clean in that scenario.

![Synthetic bias injection, group hidden from the model](figures/synthetic_study_unaware.png)

Tables: [results/synthetic_study.md](results/synthetic_study.md). The "aware" version of the figure is [figures/synthetic_study_aware.png](figures/synthetic_study_aware.png).

## What's in the library

```
biasaudit/
  metrics.py          group rates, SPD, DI, EOD, average odds, equalized odds, PPV gap,
                      treatment equality, per-group calibration (ECE), Zemel consistency,
                      stratified bootstrap CIs
  detection.py        label base-rate test, proxy scan (mutual information + AUC of
                      predicting the attribute), intersectional audit, permutation-based
                      "which feature carries the gap"
  mitigation/
    preprocessing.py  Reweighing (Kamiran & Calders 2012),
                      Disparate impact remover (Feldman et al. 2015)
    inprocessing.py   Prejudice remover (Kamishima et al. 2012), analytic gradient
                      Exponentiated gradient (Agarwal et al. 2018), wraps fairlearn
    postprocessing.py Group threshold optimizer (Hardt et al. 2016), solved as an LP,
                      supports equalized odds / equal opportunity / demographic parity
                      Reject option classification (Kamiran et al. 2012)
  datasets.py         COMPAS, Adult, German credit loaders + synthetic bias injection
  pipeline.py         shared splits and a run_method() used by every experiment
  __main__.py         command line: audit and compare
```

Exponentiated gradient is the one method I didn't write from scratch. fairlearn's version is the reference implementation and a copy of it wouldn't have taught me anything new, so the wrapper just gives it the same interface as the rest.

### Implementation notes

A few things that took me a while.

Prejudice remover: the prejudice index is the mutual information between prediction and group. With a_s the mean predicted probability in group s and a the overall mean, it simplifies to sum_s n_s KL(Bern(a_s) || Bern(a)). The derivative with respect to a cancels (because sum_s n_s a_s = n a), so the gradient only needs the per-group terms. That made L-BFGS fast and let me test the gradient with `scipy.optimize.check_grad`. Unlike the original paper I fit one weight vector for everybody, so the attribute is needed only during training.

Group thresholds: for each group I take a grid of thresholds and let the decision be a mixture over them, which covers the convex hull of that group's ROC curve. Minimizing training errors subject to equal TPR/FPR is then a linear program over the mixture weights (`scipy.optimize.linprog`). A `tolerance` parameter relaxes the equalities, which is how the trade-off curve is drawn. It is fit on the validation split, never on the training split.

DI remover: COMPAS's `priors_count` is zero for a large share of people. Using the plain empirical CDF puts all of them at one end of the rank range, so I use the mid-rank of each tied block.

Conventions: label 1 is always the favourable outcome, and differences are always unprivileged minus privileged. With more than two groups, each non-privileged group is compared with the privileged one and the largest gap is reported.

## Running it

```bash
pip install -r requirements.txt

python -m pytest                                          # 42 tests, ~10 s
python -m biasaudit audit --dataset compas --attribute race   # markdown bias report
python -m biasaudit compare --dataset compas --attribute sex  # all methods, one split

python experiments/benchmark.py --dataset compas --seeds 10   # ~6 min
python experiments/summarize.py --dataset compas
python experiments/tradeoff.py --dataset compas --attribute race --seeds 5
python experiments/synthetic_study.py --seeds 5               # ~7 min
```

`make all` runs the tests and every experiment in order. Datasets download from their original sources into `data/raw/` the first time they're needed (ProPublica's GitHub for COMPAS, the UCI repository for Adult and German credit).

Example report: [results/audit_compas_race.md](results/audit_compas_race.md). It shows, among other things, that shuffling age or priors_count alone removes about 0.09 of the 0.23 parity gap, and that African-American men are the worst-off intersection (selection rate 0.50 against 0.85 for Caucasian women).

Using the library directly:

```python
from biasaudit.datasets import load_compas
from biasaudit.pipeline import split, run_method
from biasaudit.metrics import fairness_summary

ds = load_compas()
sp = split(ds.X, ds.y, ds.sensitive["race"].to_numpy(), seed=0)
pred, _ = run_method("threshold_eo", sp, privileged="Caucasian", model="lr")
print(fairness_summary(sp.y_test, pred, sp.s_test, privileged="Caucasian"))
```

## Limitations

- Only COMPAS has full results. The Adult and German loaders are written and their parsers are tested on sample rows, but I haven't included benchmark numbers for them yet.
- COMPAS labels are re-arrests, not reoffending. Re-arrest depends on policing, so "accuracy" here partly measures how well a model reproduces policing patterns. That is the main reason for the synthetic study.
- Race is restricted to two groups, as in most of the literature. The metrics handle more groups, but the trade-off results would need redoing.
- The group-aware methods (DI remover, thresholds, reject option, the "aware" variants) use the protected attribute at decision time. In many legal settings that counts as disparate treatment, so the cheaper trade-off they reach may not be an option in practice.
- Exponentiated gradient and the threshold optimizer return randomized classifiers. Two identical people can get different decisions, which is hard to defend in a real deployment.

## Next

- Run the benchmark on Adult and German credit.
- Counterfactual fairness on the synthetic data, where the causal graph is known.
- Check whether the "label bias improves accuracy" result survives with a nonlinear true labeling function.

## References

1. Kamiran & Calders (2012). Data preprocessing techniques for classification without discrimination. Knowledge and Information Systems 33(1).
2. Feldman, Friedler, Moeller, Scheidegger & Venkatasubramanian (2015). Certifying and removing disparate impact. KDD.
3. Kamishima, Akaho, Asoh & Sakuma (2012). Fairness-aware classifier with prejudice remover regularizer. ECML PKDD.
4. Agarwal, Beygelzimer, Dudík, Langford & Wallach (2018). A reductions approach to fair classification. ICML.
5. Hardt, Price & Srebro (2016). Equality of opportunity in supervised learning. NeurIPS.
6. Kamiran, Karim & Zhang (2012). Decision theory for discrimination-aware classification. ICDM.
7. Zemel, Wu, Swersky, Pitassi & Dwork (2013). Learning fair representations. ICML.
8. Chouldechova (2017). Fair prediction with disparate impact: a study of bias in recidivism prediction instruments. Big Data 5(2).
9. Wick, Panda & Tristan (2019). Unlocking fairness: a trade-off revisited. NeurIPS.
10. Angwin, Larson, Mattu & Kirchner (2016). Machine bias. ProPublica.

## License

MIT, see [LICENSE](LICENSE).
