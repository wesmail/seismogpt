#!/usr/bin/env python3
"""Figure 4 of the revised paper: how the forecast metrics of one model are distributed over
the test events, for the three configurations. Events inside the withheld distance band are
left out (they are shown in the model comparison).

Each curve shows the share of forecasts on the poor side of each value, on a log axis, so
that the tail (the small share of poor forecasts) is visible.

  python quality_assurance/plot_metric_distributions.py --results results/cmp10k_psd \
      --metadata /path/test --model seismogpt --out figures/metric_distributions
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

CONFIGS = {"A": "1_120", "B": "1_240", "C": "2_240"}
COL = {"A": "#1f5fbf", "B": "#e0582a", "C": "#2a9d6f"}
LS = {"A": "-", "B": "--", "C": "-."}
INK, INK2 = "#222222", "#555555"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.4,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42})


def natural(p):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]


def load(a):
    meta = pd.concat([pd.read_csv(f) for f in sorted(Path(a.metadata).glob("metadata*.csv"), key=natural)],
                     ignore_index=True)
    out = {}
    for c, tag in CONFIGS.items():
        d = pd.read_csv(Path(a.results) / a.model / f"rollout_metrics_{tag}.csv")
        dist = meta["distance_deg"].to_numpy()[d["item"].to_numpy()]
        out[c] = d[~((dist >= a.band[0]) & (dist < a.band[1]))].reset_index(drop=True)
    return out


def pct(v, _):
    return f"{v:g}"


def curves(data, a):
    """Three panels. Each curve: the share of forecasts at least as poor as the value on the
    x axis (log scale, so that the small share of poor forecasts stays visible). In every
    panel one reference value is marked, with the share of each configuration written out:
    NCC <= threshold (poor forecast), SRR <= 0 dB (residual as large as the signal),
    spectral mismatch >= a factor of 10 in power. The spectral error psd_err is a log10
    difference (1 = a factor of 10); its axis is labelled with the factors themselves."""
    panels = [  # column, x label, poor side, x range, title, reference, its label, where the numbers go
        ("ncc_global", "NCC", "below", (-0.5, 1.0), "(a) Share with NCC ≤ x",
         a.threshold, f"NCC ≤ {a.threshold:g}", (0.05, 0.96, "left")),
        ("snr_db_global", "SRR (dB)", "below", (-5, 25), "(b) Share with SRR ≤ x",
         0.0, "SRR ≤ 0 dB", (0.95, 0.42, "right")),
        ("psd_err_global", "Spectral mismatch (factor in power)", "above", (0, 2.0),
         "(c) Share with spectral mismatch ≥ x", 1.0, "Mismatch ≥ ×10", (0.95, 0.96, "right"))]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), constrained_layout=True, sharey=True)
    for ax, (col, xlab, side, xlim, title, ref, reflab, (bx, by, ha)) in zip(axs, panels):
        ax.axvline(ref, color="#888888", lw=0.7, ls=":", zorder=1)
        lines = []
        for c in CONFIGS:
            v = np.sort(data[c][col].dropna().to_numpy())
            n = len(v)
            share = 100 * (np.arange(1, n + 1) / n if side == "below" else 1 - np.arange(n) / n)
            ax.plot(v, share, color=COL[c], ls=LS[c], lw=1.4, label=f"Configuration {c}", zorder=3)
            s = 100 * (np.mean(v <= ref) if side == "below" else np.mean(v >= ref))
            if s > 0:
                ax.plot([xlim[0], ref], [s, s], color=COL[c], lw=0.7, ls=":", zorder=2)
                ax.plot(ref, s, "o", color=COL[c], ms=4.5, zorder=4)
            lines.append((c, s))
        ax.set_yscale("log")
        ax.set_ylim(0.05, 100)
        ax.set_xlim(*xlim)
        ax.yaxis.set_major_formatter(FuncFormatter(pct))
        ax.grid(color="#eeeeea", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlabel(xlab)
        ax.set_title(title, loc="left")
        if col.startswith("psd_err"):              # log10 values on the axis, factors as tick labels
            factors = [1, 2, 3, 5, 10, 30, 100]
            ax.set_xticks(np.log10(factors), [f"×{f}" for f in factors])
        # the shares at the reference value, written out
        ax.text(bx, by, reflab + ":", transform=ax.transAxes, ha=ha, va="top", fontsize=8, color=INK)
        for k, (c, s) in enumerate(lines):
            ax.text(bx, by - 0.085 * (k + 1), f"{c}:  {s:.1f} %", transform=ax.transAxes, ha=ha, va="top",
                    fontsize=8, color=COL[c])
    axs[0].set_ylabel("Share of forecasts (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=3, frameon=False)
    return fig


def draw_boxes(axs, data):
    """Box plots per component for NCC, SRR and the spectral mismatch (three axes).
    Box: 25th to 75th percentile; line: median; whiskers: 5th to 95th percentile."""
    panels = [("ncc", "NCC", (0.5, 1.005), None),
              ("snr_db", "SRR (dB)", (0, 20), None),
              ("psd_err", "Spectral mismatch (factor)", (1, 8), True)]
    w, gap = 0.22, 0.05
    for ax, (stem, ylab, ylim, as_factor) in zip(axs, panels):
        for k, comp in enumerate("ZNE"):
            for j, c in enumerate(CONFIGS):
                v = data[c][f"{stem}_{comp}"].dropna().to_numpy()
                if as_factor:                              # psd_err is a log10 difference: plot the factor itself
                    v = 10 ** v
                ax.boxplot(v, positions=[k + (j - 1) * (w + gap)], widths=w, whis=(5, 95), showfliers=False,
                           patch_artist=True, manage_ticks=False,
                           boxprops=dict(facecolor=COL[c], alpha=0.30, edgecolor=COL[c], linewidth=0.9),
                           medianprops=dict(color=COL[c], linewidth=1.8),
                           whiskerprops=dict(color=COL[c], linewidth=0.9),
                           capprops=dict(color=COL[c], linewidth=0.9))
        ax.set_xticks(range(3), ["Z", "N", "E"])
        ax.set_xlim(-0.55, 2.55)
        ax.tick_params(axis="x", length=0, labelsize=9)
        for s in (0.5, 1.5):                               # light separators between the components
            ax.axvline(s, color="#e4e3df", lw=0.6, zorder=0)
        ax.set_ylim(*ylim)
        if as_factor:
            ax.set_yticks(range(1, 9))
        elif stem == "snr_db":
            ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_ylabel(ylab)
        ax.grid(axis="y", color="#eeeeea", lw=0.5, zorder=0)
        ax.set_axisbelow(True)


def boxes(data, a):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), constrained_layout=True)
    draw_boxes(axs, data)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=COL[c], alpha=0.30, edgecolor=COL[c]) for c in CONFIGS]
    fig.legend(h, [f"Configuration {c}" for c in CONFIGS], loc="outside upper center", ncols=3, frameon=False)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--model", default="seismogpt")
    ap.add_argument("--style", choices=["curves", "boxes"], default="curves",
                    help="curves: the tail (share of forecasts on the poor side of each value); "
                         "boxes: box plots per component")
    ap.add_argument("--band", type=float, nargs=2, default=(50, 60))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = load(a)
    fig = boxes(data, a) if a.style == "boxes" else curves(data, a)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)
    print(f"wrote {a.out}.pdf and .png  ({len(data['A'])} events per configuration)")


if __name__ == "__main__":
    main()
