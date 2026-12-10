"""Which mitigation fixes which kind of bias?

On real data we only ever see the biased labels, so "accuracy" measures how
well a model reproduces past decisions, bias included. Here the world is
synthetic: the clean labels exist and are group-independent by construction
(see datasets.make_synthetic). We inject one kind of bias into the training
data, train with each method, and score the result against the *clean* test
labels.

    python experiments/synthetic_study.py --seeds 5
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biasaudit.datasets import make_synthetic  # noqa: E402
from biasaudit.metrics import fairness_summary  # noqa: E402
from biasaudit.pipeline import Split, run_method  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
METHODS = ["baseline", "reweighing", "dir", "prejudice_remover", "eg_dp", "threshold_eo", "reject_option"]
LABEL = {"baseline": "Baseline", "reweighing": "Reweighing", "dir": "DI remover",
         "prejudice_remover": "Prejudice remover", "eg_dp": "Exp. gradient (DP)",
         "threshold_eo": "Group thresholds (EO)", "reject_option": "Reject option"}
STRENGTHS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def make_split(bias, strength, seed, n_train=8000, n_test=6000):
    train, _ = make_synthetic(n_train, bias=bias, strength=strength, seed=seed)
    # validation comes from the same biased process as training (it is all we would have)
    val, _ = make_synthetic(n_train // 3, bias=bias, strength=strength, seed=seed + 1000)
    # deployment population: label and selection bias are about the *historical* data;
    # measurement bias is about the features, so it is present at deployment too
    test, y_clean = make_synthetic(n_test, bias="measurement" if bias == "measurement" else "none",
                                   strength=strength, seed=seed + 2000)
    g = lambda d: d.sensitive.group.to_numpy()  # noqa: E731
    sp = Split(train.X, val.X, test.X, train.y, val.y, y_clean, g(train), g(val), g(test),
               np.arange(n_test))
    return sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    rows = []
    for bias in ["label", "selection", "measurement"]:
        for strength in STRENGTHS:
            for seed in range(args.seeds):
                sp = make_split(bias, strength, seed)
                for aware in (False, True):
                    for method in METHODS:
                        pred, _ = run_method(method, sp, "majority", model="lr", seed=seed,
                                             aware=aware, eta=5.0 if aware else 100.0)
                        fs = fairness_summary(sp.y_test, pred, sp.s_test, "majority")
                        rows.append({"bias": bias, "strength": strength, "seed": seed,
                                     "aware": aware, "method": method,
                                     "clean_accuracy": fs.accuracy,
                                     "spd": fs.statistical_parity_difference,
                                     "eod_clean": fs.equal_opportunity_difference})
            print(f"{bias} {strength} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "synthetic_study.csv", index=False, float_format="%.5f")
    agg = df.groupby(["aware", "bias", "strength", "method"])[["clean_accuracy", "spd", "eod_clean"]].mean().reset_index()

    for aware in (False, True):
        plot(agg[agg.aware == aware], aware, args.seeds)

    lines = [f"# Synthetic bias injection, strength 0.3, mean of {args.seeds} seeds\n",
             "Accuracy and SPD are measured against the clean (unbiased) test labels.\n"]
    for aware in (False, True):
        t = agg[(agg.strength == 0.3) & (agg.aware == aware)].pivot(
            index="method", columns="bias", values=["clean_accuracy", "spd"])
        lines += [f"\n## group {'given to' if aware else 'hidden from'} the model\n",
                  "| Method | " + " | ".join(f"{b}: acc / SPD" for b in ["label", "selection", "measurement"]) + " |",
                  "|---|---:|---:|---:|"]
        for m in METHODS:
            cells = [f"{t.loc[m, ('clean_accuracy', b)]:.3f} / {t.loc[m, ('spd', b)]:+.3f}"
                     for b in ["label", "selection", "measurement"]]
            lines.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    (ROOT / "results" / "synthetic_study.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plot(agg, aware, n_seeds):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    cmap = plt.get_cmap("tab10")
    for j, bias in enumerate(["label", "selection", "measurement"]):
        for i, m in enumerate(METHODS):
            r = agg[(agg.bias == bias) & (agg.method == m)]
            axes[0, j].plot(r.strength, r.clean_accuracy, "-o", ms=3, color=cmap(i),
                            label=LABEL[m] if j == 0 else None)
            axes[1, j].plot(r.strength, r.spd, "-o", ms=3, color=cmap(i))
        axes[0, j].set_title(f"{bias} bias", fontsize=11)
        axes[1, j].set_xlabel("bias strength")
        axes[1, j].axhline(0, color="k", lw=0.6)
    axes[0, 0].set_ylabel("accuracy on clean labels")
    axes[1, 0].set_ylabel("SPD (minority - majority)")
    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    fig.legend(loc="lower center", ncol=7, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Synthetic study, logistic regression, group {'given to' if aware else 'hidden from'} "
                 f"the model, mean of {n_seeds} seeds", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    name = "synthetic_study_aware.png" if aware else "synthetic_study_unaware.png"
    fig.savefig(ROOT / "figures" / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
