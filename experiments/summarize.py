"""Turn results/benchmark_<dataset>.csv into markdown tables and figures.

    python experiments/summarize.py --dataset compas
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLS = {
    "accuracy": "Acc",
    "balanced_accuracy": "Bal. acc",
    "statistical_parity_difference": "SPD",
    "disparate_impact": "DI",
    "equal_opportunity_difference": "EOD",
    "equalized_odds_difference": "EqOdds",
    "predictive_parity_difference": "PPV diff",
}
ORDER = ["compas_score", "baseline", "reweighing", "dir", "prejudice_remover", "eg_dp", "eg_eo",
         "threshold_eo", "reject_option"]
LABEL = {"compas_score": "COMPAS score (deployed)", "baseline": "Baseline", "reweighing": "Reweighing",
         "dir": "DI remover", "prejudice_remover": "Prejudice remover", "eg_dp": "Exp. gradient (DP)",
         "eg_eo": "Exp. gradient (EO)", "threshold_eo": "Group thresholds (EO)",
         "reject_option": "Reject option"}


def table(df: pd.DataFrame) -> str:
    g = df.groupby("method")[list(COLS)]
    mean, std = g.mean(), g.std()
    lines = ["| Method | " + " | ".join(COLS.values()) + " |",
             "|---|" + "---:|" * len(COLS)]
    for m in [m for m in ORDER if m in mean.index]:
        cells = []
        for c in COLS:
            cells.append(f"{mean.loc[m, c]:.3f}" if c == "disparate_impact"
                         else f"{mean.loc[m, c]:+.3f} ± {std.loc[m, c]:.3f}"
                         if c not in ("accuracy", "balanced_accuracy")
                         else f"{mean.loc[m, c]:.3f} ± {std.loc[m, c]:.3f}")
        lines.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="compas")
    args = ap.parse_args()
    df = pd.read_csv(ROOT / "results" / f"benchmark_{args.dataset}.csv")
    n_seeds = df.seed.nunique()

    out = [f"# Benchmark: {args.dataset}\n",
           f"Mean ± std over {n_seeds} random 60/20/20 splits. Test-set numbers. "
           "Differences are unprivileged minus privileged.\n"]
    for attr in df.attribute.unique():
        for model in ["lr", "gbm"]:
            sub = df[(df.attribute == attr) & (((df.model == model) & (df.setting == "unaware"))
                                                | (df.method == "compas_score"))]
            if sub.empty:
                continue
            out += [f"\n## {attr}, {model}, sensitive attribute not a feature\n", table(sub), ""]
        aware = df[(df.attribute == attr) & (df.model == "lr")]
        if (aware.setting == "aware").any():
            out.append(f"\n## {attr}, lr: unaware vs aware\n")
            out.append("| Method | Acc (unaware) | abs SPD (unaware) | Acc (aware) | abs SPD (aware) |")
            out.append("|---|---:|---:|---:|---:|")
            a = aware.assign(abs_spd=aware.statistical_parity_difference.abs())
            piv = a.groupby(["method", "setting"])[["accuracy", "abs_spd"]].mean().unstack()
            for m in [m for m in ORDER if m in piv.index and pd.notna(piv.loc[m, ("accuracy", "aware")])]:
                out.append(f"| {LABEL[m]} | {piv.loc[m, ('accuracy', 'unaware')]:.3f} | "
                           f"{piv.loc[m, ('abs_spd', 'unaware')]:.3f} | {piv.loc[m, ('accuracy', 'aware')]:.3f} | "
                           f"{piv.loc[m, ('abs_spd', 'aware')]:.3f} |")
    path = ROOT / "results" / f"benchmark_{args.dataset}.md"
    path.write_text("\n".join(out) + "\n")
    print(path.read_text())

    # scatter: accuracy against |SPD| and EqOdds, one point per method (mean over seeds)
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    for attr in df.attribute.unique():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        sub = df[(df.attribute == attr) & ((df.setting == "unaware") | (df.method == "compas_score"))]
        agg = sub.assign(abs_spd=sub.statistical_parity_difference.abs()).groupby(["model", "method"]).agg(
            acc=("accuracy", "mean"), acc_sd=("accuracy", "std"), spd=("abs_spd", "mean"),
            spd_sd=("abs_spd", "std"), eo=("equalized_odds_difference", "mean"),
            eo_sd=("equalized_odds_difference", "std")).reset_index()
        markers = {"lr": "o", "gbm": "s", "compas_tool": "*"}
        cmap = plt.get_cmap("tab10")
        for ax, (x, xs, xl) in zip(axes, [("spd", "spd_sd", "|statistical parity difference|"),
                                         ("eo", "eo_sd", "equalized odds difference")]):
            for i, m in enumerate(ORDER):
                for model, mk in markers.items():
                    r = agg[(agg.method == m) & (agg.model == model)]
                    if r.empty:
                        continue
                    ax.errorbar(r[x], r.acc, xerr=r[xs], yerr=r.acc_sd, fmt=mk, color=cmap(i),
                                ms=11 if mk == "*" else 7, capsize=2, alpha=0.85,
                                label=LABEL[m] if model in ("lr", "compas_tool") else None)
            ax.set_xlabel(xl)
            ax.set_ylabel("test accuracy")
            ax.grid(alpha=0.3)
        axes[0].set_title(f"{args.dataset}, attribute = {attr}  (circle = LR, square = GBM)", fontsize=10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(figdir / f"{args.dataset}_{attr}_methods.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    main()
