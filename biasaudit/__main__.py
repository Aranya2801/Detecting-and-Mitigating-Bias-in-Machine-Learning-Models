"""Command line entry point.

    python -m biasaudit audit --dataset compas --attribute race
    python -m biasaudit audit --dataset compas --attribute race --model gbm --out report.md
    python -m biasaudit compare --dataset compas --attribute sex

``audit`` trains a baseline model and writes a markdown bias report.
``compare`` runs every mitigation method once on the same split.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import load
from .detection import disparity_attribution, intersectional_audit, label_bias, proxy_scan
from .metrics import bootstrap_ci, fairness_summary, group_table
from .pipeline import METHODS, make_model, run_method, split


def _md(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r) + " |")
    return "\n".join(out)


def audit(args) -> str:
    ds = load(args.dataset)
    attr, priv = args.attribute, ds.privileged[args.attribute]
    s = ds.sensitive[attr].to_numpy()
    sp = split(ds.X, ds.y, s, seed=args.seed)

    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(sp.X_train)
    model = make_model(args.model, args.seed).fit(sc.transform(sp.X_train), sp.y_train)
    prob = model.predict_proba(sc.transform(sp.X_test))[:, 1]
    pred = (prob >= 0.5).astype(int)

    lines = [f"# Bias audit: {ds.name}, attribute `{attr}` (privileged = {priv!r})", "",
             f"Model: `{args.model}`, trained without the sensitive attribute. "
             f"Split seed {args.seed}: {len(sp.y_train)} train / {len(sp.y_test)} test rows. "
             "Label 1 is the favourable outcome.", ""]

    lb = label_bias(ds.y, s)
    lines += ["## 1. Labels", "",
              "Favourable base rate per group in the full data: "
              + ", ".join(f"{k} {v:.3f}" for k, v in lb["base_rates"].items())
              + f" (chi-squared p = {lb['p_value']:.2g}).", ""]

    table, auc = proxy_scan(ds.X, s, seed=args.seed)
    lines += ["## 2. Proxies", "",
              f"A gradient-boosting model predicts `{attr}` from the features alone with "
              f"cross-validated AUC **{auc:.3f}** (0.5 = no information).", "",
              _md(table.head(8)), ""]

    fs = fairness_summary(sp.y_test, pred, sp.s_test, priv, y_prob=prob)
    lines += ["## 3. Model behaviour on the test set", "", _md(group_table(sp.y_test, pred, sp.s_test)
                                                            .reset_index(names="group")), ""]
    ci_rows = []
    for metric in ["statistical_parity_difference", "disparate_impact", "equal_opportunity_difference",
                   "equalized_odds_difference", "predictive_parity_difference"]:
        point, lo, hi = bootstrap_ci(sp.y_test, pred, sp.s_test, priv, metric, n_boot=args.n_boot,
                                     seed=args.seed)
        ci_rows.append({"metric": metric, "value": point, "95% CI low": lo, "95% CI high": hi})
    lines += [f"Accuracy {fs.accuracy:.3f}, balanced accuracy {fs.balanced_accuracy:.3f}, "
              f"calibration (ECE) gap between groups {fs.ece_gap:.3f}.", "",
              _md(pd.DataFrame(ci_rows)), ""]

    def predict_fn(X):
        return (model.predict_proba(sc.transform(X))[:, 1] >= 0.5).astype(int)

    attrib = disparity_attribution(predict_fn, sp.X_test, sp.s_test, priv, seed=args.seed)
    lines += ["## 4. Where the gap comes from", "",
              "Shuffle one feature at a time (cutting its link to the group) and re-measure SPD. "
              f"Baseline SPD on this split: {attrib.attrs['baseline_spd']:+.3f}.", "",
              _md(attrib.head(8)), ""]

    if ds.sensitive.shape[1] > 1:
        inter = intersectional_audit(sp.y_test, pred, ds.sensitive.iloc[sp.idx_test].reset_index(drop=True))
        inter = inter[["attributes", "group", "n", "base_rate", "selection_rate", "tpr", "fpr", "selection_gap"]]
        lines += ["## 5. Intersections", "",
                  "Groups below 30 test rows are left out.", "", _md(inter), ""]
    return "\n".join(lines)


def compare(args) -> str:
    ds = load(args.dataset)
    attr, priv = args.attribute, ds.privileged[args.attribute]
    sp = split(ds.X, ds.y, ds.sensitive[attr].to_numpy(), seed=args.seed)
    rows = []
    for m in METHODS:
        if m == "prejudice_remover" and args.model != "lr":
            continue
        pred, _ = run_method(m, sp, priv, model=args.model, seed=args.seed)
        fs = fairness_summary(sp.y_test, pred, sp.s_test, priv)
        rows.append({"method": m, "accuracy": fs.accuracy, "SPD": fs.statistical_parity_difference,
                     "DI": fs.disparate_impact, "EOD": fs.equal_opportunity_difference,
                     "EqOdds": fs.equalized_odds_difference})
    return _md(pd.DataFrame(rows))


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="python -m biasaudit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--dataset", default="compas")
        p.add_argument("--attribute", default="race")
        p.add_argument("--model", default="lr", choices=["lr", "gbm"])
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", type=Path)
        if name == "audit":
            p.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    text = audit(args) if args.cmd == "audit" else compare(args)
    if args.out:
        args.out.write_text(text + "\n")
        print(f"wrote {args.out}")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
