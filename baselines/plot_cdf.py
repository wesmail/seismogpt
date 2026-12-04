#!/usr/bin/env python3
"""The whole distribution of a forecast score, not one number: cumulative curves and quantiles.

Median and mean can disagree when two models differ in different parts of the distribution:
one more exact on typical items, the other failing less often. This script shows all of it.

For every configuration (A, B, C) and subset (outside / inside the held-out band) it draws the
cumulative distribution of the forecast error  e = 1 - NCC  on a logarithmic axis:

    F(e) = fraction of items whose error is at most e        (higher curve = better)

  left part  (e ~ 0.001-0.05): how exact the good forecasts are       ("typical")
  right part (e > 0.5, i.e. NCC < 0.5): how often a model fails        ("tail")
  where two curves cross, the models swap places.

The area between the curve and 1 on a linear axis is the mean error, so the mean (= 1 - mean
error) summarises the whole curve in one number, much like the area under a ROC curve.

It also prints a quantile table (10, 25, 50, 75, 90 %) and the fractions above 0.9 and below 0.5.

  python baselines/plot_cdf.py --results results/cmp --metric ncc_Z \
      --data_dir /path/test --band 50 60 --out results/cmp/cdf_ncc_Z

    python baselines/plot_cdf.py --results results/cmp --metric ncc_Z --data_dir local/test --band 50 60 \
    --models persistence ar_burg linear knn knn_params knn_params_aligned gru_best27 sgpt_best25 \
    --out results/cmp/cdf_ncc_Z      
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from baselines.forecasters import MODELS                 # noqa: E402

CONFIGS = {"A": "1_120", "B": "1_240", "C": "2_240"}
# One fixed colour and line style per model, so a colour is never reused within one plot.
# The two networks are solid and strong; the simple baselines are thin and dashed.
STYLE = {
    "sgpt_best25":        ("#1f5fbf", "-",  2.2),
    "seismogpt":          ("#1f5fbf", "-",  2.2),
    "gru_best27":         ("#e0582a", "-",  2.2),
    "gru":                ("#e0582a", "-",  2.2),
    "knn":                ("#1a9e6c", "--", 1.4),
    "knn_params_aligned": ("#8a5cd1", "--", 1.4),
    "knn_params":         ("#c98fd9", ":",  1.4),
    "linear":             ("#b58a00", ":",  1.2),
    "ar_burg":            ("#7a7a75", ":",  1.2),
    "persistence":        ("#b0b0aa", ":",  1.2),
}
EXTRA = ["#2a9bd6", "#d6458f", "#52514e", "#6b8e23"]     # for models not listed above

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--results", default="results/eval", help="folder with one subfolder per model")
ap.add_argument("--metric", default="ncc_Z", help="an NCC column of the CSVs, e.g. ncc_Z, ncc_global")
ap.add_argument("--data_dir", help="test set, to split by distance (needs --band)")
ap.add_argument("--band", type=float, nargs=2, help="held-out distance band in degrees, e.g. 50 60")
ap.add_argument("--models", nargs="+",
                help="only these models (folder names); default: all except zero, which is a flat line")
ap.add_argument("--out", default="results/cdf", help="prefix for the figure (.pdf, .png) and table (.csv)")
a = ap.parse_args()


def load(config):
    """{model: Series of the metric indexed by item}, only items common to all models."""
    found = {}
    for m in sorted(p.name for p in Path(a.results).iterdir() if p.is_dir()):
        f = Path(a.results) / m / f"rollout_metrics_{CONFIGS[config]}.csv"
        if f.exists():
            found[m] = pd.read_csv(f).set_index("item")[a.metric]
    if not found:
        return {}, []
    common = sorted(set.intersection(*(set(s.index) for s in found.values())))
    order = [m for m in MODELS if m in found] + [m for m in found if m not in MODELS]
    order = [m for m in order if (m in a.models if a.models else m != "zero")]
    return {m: found[m].loc[common] for m in order}, common


subsets = {"all": None}
if a.data_dir and a.band:
    import seisbench.data as sbd
    dist = sbd.WaveformDataset(a.data_dir).metadata["distance_deg"].to_numpy()
    lo, hi = a.band
    inside = (dist >= lo) & (dist < hi)
    subsets = {f"outside {lo:g}-{hi:g}°": ~inside, f"inside {lo:g}-{hi:g}° (never trained)": inside}

configs = [c for c in CONFIGS if load(c)[0]]
models = list(load(configs[0])[0]) if configs else []
extra = iter(EXTRA * 3)
style = {m: STYLE.get(m) or (next(extra), "-.", 1.4) for m in models}   # fixed per model, never by rank

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6})
fig, axs = plt.subplots(len(configs), len(subsets), figsize=(3.3 * len(subsets), 2.5 * len(configs)),
                        squeeze=False, sharex=True, sharey=True, constrained_layout=True)
rows = []
e_min = 1e-3
for i, config in enumerate(configs):
    res, common = load(config)
    for j, (name, mask) in enumerate(subsets.items()):
        items = common if mask is None else [k for k in common if mask[k]]
        ax = axs[i, j]
        if not items:                                   # no test item in this subset
            ax.set_title(f"config {config}, {name}: no items", loc="left", fontsize=8)
            continue
        for m, s in res.items():
            v = s.loc[items].to_numpy()
            err = np.clip(np.sort(1.0 - v), e_min, 2.0)                  # 0 = perfect, 2 = inverted
            c, ls, lw = style[m]
            ax.step(err, np.arange(1, len(err) + 1) / len(err), where="post", lw=lw, ls=ls,
                    color=c, label=m)
            q = np.percentile(v, [10, 25, 50, 75, 90])
            rows.append({"config": config, "subset": name, "model": m, "n": len(v),
                         "q10": q[0], "q25": q[1], "median": q[2], "q75": q[3], "q90": q[4],
                         "mean": v.mean(), "frac>=0.9": np.mean(v >= 0.9), "frac<0.5": np.mean(v < 0.5)})
        ax.axvline(0.5, color="#52514e", lw=0.8, ls=(0, (3, 3)))
        ax.text(0.53, 0.04, "NCC < 0.5", fontsize=7, color="#52514e")
        ax.set_xscale("log")
        ax.set_xlim(e_min, 2.0)
        ax.set_ylim(0, 1.0)
        ax.set_title(f"config {config}, {name} ({len(items)} items)", loc="left", fontsize=8)
        if j == 0:
            ax.set_ylabel("fraction of items with error ≤ e")
        if i == len(configs) - 1:
            ax.set_xlabel(f"forecast error e = 1 − {a.metric}  (log scale; left = better)")
axs[0, 0].legend(loc="upper left", frameon=False, fontsize=7)

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(f"{out}.pdf")
fig.savefig(f"{out}.png", dpi=150)
t = pd.DataFrame(rows)
t.to_csv(f"{out}.csv", index=False)
pd.set_option("display.float_format", lambda x: f"{x:.3f}")
pd.set_option("display.width", 200)
for (c, s), g in t.groupby(["config", "subset"], sort=False):
    print(f"\n=== configuration {c}, {a.metric}, {s} ===")
    print(g.drop(columns=["config", "subset"]).to_string(index=False))
print(f"\nwrote {out}.pdf, {out}.png and {out}.csv")