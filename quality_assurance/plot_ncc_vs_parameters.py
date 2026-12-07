#!/usr/bin/env python3
"""Forecast quality against epicentral distance, source depth and magnitude (Figure 5 of the
revised paper), from the per-event result files.

Rows: (1) median NCC in bins of the parameter, with the interquartile range (the middle
half of the forecasts) as a shaded band; (2) share of forecasts with NCC below the threshold
in the same bins; (3) spectral mismatch, median and interquartile range. One curve per
configuration. Use --metric ncc_Z (ncc_N, ncc_E) for one component. The withheld distance band is
shaded in the distance panels; the depth and magnitude panels use only the events outside
the band, so that they are not mixed with the out-of-range events.

Each curve averages over the other two parameters (a marginal): a dip in one panel does not
say where in the other parameters the poor forecasts are. That needs the two-dimensional
maps (plot_ncc_corner.py).

  python quality_assurance/plot_ncc_vs_parameters.py --results results/cmp10k_psd \
      --metadata /path/test --model seismogpt --out figures/ncc_vs_parameters

With --compare gru knn the figure becomes: median NCC against distance, one panel per
configuration, one curve per model (how each model behaves through the withheld band).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIGS = {"A": "1_120", "B": "1_240", "C": "2_240"}
COL = {"A": "#1f5fbf", "B": "#e0582a", "C": "#2a9d6f"}
LS = {"A": "-", "B": "--", "C": "-."}
MODEL_STYLE = {"seismogpt": ("SeismoGPT", "#1f5fbf", "-"), "gru": ("GRU", "#e0582a", "--"),
               "knn": ("Look-up, waveform", "#2a9d6f", "-."), "seismogpt_h1": ("SeismoGPT, one-step loss", "#8a5fbf", ":")}
PARAMS = [("distance_deg", "Epicentral distance (°)", np.arange(10, 90.01, 2.0)),
          ("src_depth_km", "Source depth (km)", np.arange(5, 100.01, 5.0)),
          ("Mw", "Moment magnitude $M_w$", None)]          # bins from the data (10 equal steps)
INK, INK2, BAND = "#222222", "#555555", "#f3d9c9"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.4,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42})


def natural(p):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]


def load(results, metadata, model):
    """{config: table with the metrics and the parameters of every scored event}"""
    meta = pd.concat([pd.read_csv(f) for f in sorted(Path(metadata).glob("metadata*.csv"), key=natural)],
                     ignore_index=True)
    out = {}
    for c, tag in CONFIGS.items():
        d = pd.read_csv(Path(results) / model / f"rollout_metrics_{tag}.csv")
        m = meta.iloc[d["item"].to_numpy()].reset_index(drop=True)
        out[c] = pd.concat([d.reset_index(drop=True), m[[p for p, _, _ in PARAMS]]], axis=1)
    return out


def binned(x, v, edges, threshold, min_n=30):
    """In bins of x: median of v, its quartiles (25 %, 75 %) and the share below the threshold.
    Bins with few events are left out."""
    k = np.digitize(x, edges) - 1
    cen, med, q1, q3, poor = [], [], [], [], []
    for b in range(len(edges) - 1):
        s = v[k == b]
        if len(s) >= min_n:
            cen.append(0.5 * (edges[b] + edges[b + 1])); med.append(np.median(s))
            q1.append(np.percentile(s, 25)); q3.append(np.percentile(s, 75))
            poor.append(100 * np.mean(s < threshold))
    return np.array(cen), np.array(med), np.array(q1), np.array(q3), np.array(poor)


def shade(ax, band):
    ax.axvspan(*band, color=BAND, lw=0, zorder=0)


def figure_parameters(a):
    """Rows: NCC (median, IQR) / share of poor forecasts / spectral mismatch (median, IQR).
    Columns: distance / depth / magnitude. Every plotted value is also written to <out>.csv."""
    data = load(a.results, a.metadata, a.model)
    spec = a.metric.replace("ncc", "psd_err")            # ncc_global -> psd_err_global, ncc_Z -> psd_err_Z
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 6.0), constrained_layout=True, sharex="col")
    for i in (0, 2):                                     # NCC and spectral rows: one scale per row
        for j in (1, 2):
            axs[i, j].sharey(axs[i, 0]); axs[i, j].tick_params(labelleft=False)
    axs[1, 2].sharey(axs[1, 1]); axs[1, 2].tick_params(labelleft=False)   # the band needs its own scale
    rows = []
    for j, (par, xlab, edges) in enumerate(PARAMS):
        for c in CONFIGS:
            d = data[c]
            inside = (d["distance_deg"] >= a.band[0]) & (d["distance_deg"] < a.band[1])
            if par != "distance_deg":
                d = d[~inside]                           # depth and magnitude: familiar distances only
            x = d[par].to_numpy()
            e = edges if edges is not None else np.linspace(np.floor(x.min() * 4) / 4, np.ceil(x.max() * 4) / 4, 11)
            cen, med, q1, q3, poor = binned(x, d[a.metric].to_numpy(), e, a.threshold)
            _, smed, sq1, sq3, _ = binned(x, d[spec].to_numpy(), e, a.threshold)
            axs[0, j].fill_between(cen, q1, q3, color=COL[c], alpha=0.16, lw=0)       # interquartile range
            axs[0, j].plot(cen, med, color=COL[c], ls=LS[c], lw=1.4, label=f"Configuration {c}")
            axs[1, j].plot(cen, poor, color=COL[c], ls=LS[c], lw=1.4)
            # psd_err is a log10 difference: the factor itself is plotted
            axs[2, j].fill_between(cen, 10 ** sq1, 10 ** sq3, color=COL[c], alpha=0.16, lw=0)
            axs[2, j].plot(cen, 10 ** smed, color=COL[c], ls=LS[c], lw=1.4)
            for k in range(len(cen)):
                rows.append({"parameter": par, "bin_centre": cen[k], "config": c, "ncc_median": med[k],
                             "ncc_q25": q1[k], "ncc_q75": q3[k], "poor_percent": poor[k],
                             "spectral_mismatch_factor_median": 10 ** smed[k],
                             "spectral_mismatch_factor_q25": 10 ** sq1[k], "spectral_mismatch_factor_q75": 10 ** sq3[k]})
        for i in range(3):
            ax = axs[i, j]
            ax.grid(color="#eeeeea", lw=0.5); ax.set_axisbelow(True)
            if par == "distance_deg":
                shade(ax, a.band)
        axs[2, j].set_xlabel(xlab)
    pd.DataFrame(rows).to_csv(f"{a.out}.csv", index=False, float_format="%.4f")
    axs[0, 0].text(np.mean(a.band), 0.03, "withheld\nfrom training", transform=axs[0, 0].get_xaxis_transform(),
                   ha="center", va="bottom", fontsize=7.5, color="#8a4b2a")
    axs[0, 0].set_ylabel("NCC\n(median and IQR)"); axs[0, 0].set_ylim(-0.3, 1.02)
    axs[1, 0].set_ylabel(f"NCC < {a.threshold:g}\n(% of forecasts)"); axs[1, 0].set_ylim(bottom=0)
    axs[1, 1].set_ylim(0, max(5.0, axs[1, 1].get_ylim()[1]))
    axs[2, 0].set_yticks(range(1, 9)); axs[2, 0].set_ylim(1, 8)
    axs[2, 0].set_ylabel("Spectral mismatch factor\n(median and IQR)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=3, frameon=False)
    fig.align_ylabels(axs[:, 0])
    return fig


def figure_models(a):
    models = [a.model] + a.compare
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.3), constrained_layout=True, sharex=True, sharey="row")
    par, xlab, edges = PARAMS[0]
    for m in models:
        data = load(a.results, a.metadata, m)
        lab, col, ls = MODEL_STYLE.get(m, (m, "#777777", ":"))
        for j, c in enumerate(CONFIGS):
            cen, med, q1, q3, poor = binned(data[c][par].to_numpy(), data[c][a.metric].to_numpy(), edges, a.threshold)
            axs[0, j].fill_between(cen, q1, q3, color=col, alpha=0.16, lw=0)       # interquartile range
            axs[0, j].plot(cen, med, color=col, ls=ls, lw=1.4, label=lab)
            axs[1, j].plot(cen, poor, color=col, ls=ls, lw=1.4)
    for j, c in enumerate(CONFIGS):
        for i in (0, 1):
            shade(axs[i, j], a.band); axs[i, j].grid(color="#eeeeea", lw=0.5); axs[i, j].set_axisbelow(True)
        axs[0, j].set_title(f"Configuration {c}", loc="left", fontweight="bold")
        axs[1, j].set_xlabel(xlab)
    axs[0, 0].set_ylabel("NCC: median and IQR"); axs[0, 0].set_ylim(-0.6, 1.02)
    axs[1, 0].set_ylabel(f"NCC < {a.threshold:g} (% of forecasts)"); axs[1, 0].set_ylim(0, 100)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=len(models), frameon=False)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--model", default="seismogpt")
    ap.add_argument("--compare", nargs="*", default=[], help="other models: draws the model-against-distance figure")
    ap.add_argument("--metric", default="ncc_global")
    ap.add_argument("--band", type=float, nargs=2, default=(50, 60))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fig = figure_models(a) if a.compare else figure_parameters(a)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)
    print(f"wrote {a.out}.pdf and .png")


if __name__ == "__main__":
    main()
