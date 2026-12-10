"""Accuracy / fairness trade-off curves: sweep each method's own knob.

    python experiments/tradeoff.py --dataset compas --attribute race --seeds 5

A single number per method hides how much fairness each one can buy and at
what price. Here every method gets its natural parameter swept and we plot
mean test accuracy against mean |SPD| (and equalized-odds gap).
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biasaudit.datasets import load  # noqa: E402
from biasaudit.metrics import fairness_summary  # noqa: E402
from biasaudit.pipeline import run_method, split  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]

SWEEPS = {
    ("dir", False): ("repair_level", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
    ("prejudice_remover", False): ("eta", [0, 10, 25, 50, 100, 200, 400]),
    ("prejudice_remover", True): ("eta", [0, 2, 5, 10, 25, 50]),
    ("eg_dp", False): ("eps", [0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.25]),
    ("eg_dp", True): ("eps", [0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.25]),
    ("threshold_eo", False): ("tolerance", [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3]),
    ("reject_option", False): ("bound", [0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.25]),
}
NAMES = {"dir": "DI remover", "prejudice_remover": "Prejudice remover", "eg_dp": "Exp. gradient (DP)",
         "threshold_eo": "Group thresholds (EO)", "reject_option": "Reject option"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="compas")
    ap.add_argument("--attribute", default="race")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    ds = load(args.dataset)
    priv = ds.privileged[args.attribute]
    s = ds.sensitive[args.attribute].to_numpy()
    rows = []
    for seed in range(args.seeds):
        sp = split(ds.X, ds.y, s, seed=seed)
        for (method, aware), (knob, values) in SWEEPS.items():
            for v in values:
                pred, _ = run_method(method, sp, priv, model="lr", seed=seed, aware=aware, **{knob: v})
                fs = fairness_summary(sp.y_test, pred, sp.s_test, priv)
                rows.append({"seed": seed, "method": method, "aware": aware, "knob": knob, "value": v,
                             "accuracy": fs.accuracy,
                             "abs_spd": abs(fs.statistical_parity_difference),
                             "eq_odds": fs.equalized_odds_difference})
        print(f"seed {seed} done", flush=True)

    df = pd.DataFrame(rows)
    out = ROOT / "results" / f"tradeoff_{args.dataset}_{args.attribute}.csv"
    df.to_csv(out, index=False, float_format="%.5f")

    agg = df.groupby(["method", "aware", "knob", "value"])[["accuracy", "abs_spd", "eq_odds"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    cmap = plt.get_cmap("tab10")
    for i, ((method, aware), _) in enumerate(SWEEPS.items()):
        r = agg[(agg.method == method) & (agg.aware == aware)].sort_values("value")
        label = NAMES[method] + (" + attribute as feature" if aware else "")
        for ax, x in zip(axes, ["abs_spd", "eq_odds"]):
            ax.plot(r[x], r.accuracy, "-o", ms=4, color=cmap(i), ls="--" if aware else "-",
                    label=label if ax is axes[0] else None)
    axes[0].set_xlabel("|statistical parity difference|")
    axes[1].set_xlabel("equalized odds difference")
    axes[0].set_ylabel("test accuracy")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].set_title(f"{args.dataset} / {args.attribute}, logistic regression, mean of {args.seeds} splits",
                      fontsize=10)
    fig.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / f"tradeoff_{args.dataset}_{args.attribute}.png", dpi=150, bbox_inches="tight")
    print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
