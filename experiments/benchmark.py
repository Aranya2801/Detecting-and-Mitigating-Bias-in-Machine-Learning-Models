"""Main benchmark: every method x base model x sensitive attribute, repeated over seeds.

    python experiments/benchmark.py --dataset compas --seeds 10
    python experiments/benchmark.py --dataset adult --seeds 5 --models lr

Writes one row per (seed, attribute, model, method, setting) to
results/benchmark_<dataset>.csv. summarize.py turns that into tables and plots.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from biasaudit.datasets import load  # noqa: E402
from biasaudit.metrics import fairness_summary  # noqa: E402
from biasaudit.pipeline import METHODS, run_method, split  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = Path(__file__).resolve().parents[1] / "results"

# The "aware" ablation: same methods, sensitive attribute given to the learner
AWARE_METHODS = ["baseline", "reweighing", "prejudice_remover", "eg_dp", "eg_eo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="compas")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=["lr", "gbm"])
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    args = ap.parse_args()

    ds = load(args.dataset)
    print(ds.describe())
    rows = []
    for attr, priv in ds.privileged.items():
        s = ds.sensitive[attr].to_numpy()
        for seed in range(args.seeds):
            sp = split(ds.X, ds.y, s, seed=seed)

            # the deployed COMPAS tool, for reference: "low risk" = favourable
            if "decile_score" in ds.extra:
                pred = (ds.extra["decile_score"][sp.idx_test] <= 4).astype(int)
                fs = fairness_summary(sp.y_test, pred, sp.s_test, priv)
                rows.append({"seed": seed, "attribute": attr, "model": "compas_tool",
                             "method": "compas_score", "setting": "deployed", **fs.to_dict()})

            for model in args.models:
                jobs = [(m, False) for m in args.methods]
                if model == "lr":
                    jobs += [(m, True) for m in AWARE_METHODS if m in args.methods]
                for method, aware in jobs:
                    if method == "prejudice_remover" and model != "lr":
                        continue
                    t0 = time.time()
                    pred, prob = run_method(method, sp, priv, model=model, seed=seed, aware=aware)
                    fs = fairness_summary(sp.y_test, pred, sp.s_test, priv,
                                          y_prob=prob if method in ("baseline", "reweighing", "dir",
                                                                    "prejudice_remover") else None)
                    rows.append({"seed": seed, "attribute": attr, "model": model, "method": method,
                                 "setting": "aware" if aware else "unaware",
                                 "seconds": time.time() - t0, **fs.to_dict()})
            print(f"{attr} seed {seed} done ({len(rows)} rows)", flush=True)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"benchmark_{args.dataset}.csv"
    pd.DataFrame(rows).to_csv(out, index=False, float_format="%.5f")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
