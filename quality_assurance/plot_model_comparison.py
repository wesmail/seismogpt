#!/usr/bin/env python3
"""Model comparison figure for the revised paper: every model on the same test events, at
distances represented in training and inside the withheld 50-60 degree band.

Top row: median NCC. Bottom row: share of forecasts with NCC below 0.5 (poor forecasts).
One column per configuration (A, B, C). Each model has two markers, familiar (filled) and
unseen (open), joined by a grey line: the length of the line is the model's loss of skill
outside its training range.

  python quality_assurance/plot_model_comparison.py \
      --results results/cmp10k --metadata /path/test --out figures/model_comparison

--results  folder with one subfolder per model, each with rollout_metrics_<r>_<T>.csv
           (written by baselines/evaluate.py; the same items for every model)
--metadata the test set folder (or any folder with its metadata*.csv files), to look up the
           distance of each item. The files are read in the same order as SeisBench reads
           them, so that item i is row i of the concatenated table.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIGS = {"A": ("1_120", "context 1×(S−P), forecast 120 s"),
           "B": ("1_240", "context 1×(S−P), forecast 240 s"),
           "C": ("2_240", "context 2×(S−P), forecast 240 s")}
# Grouped from the simplest to the learned forecasters; the ablation (seismogpt_h1) is not in
# the main figure (it is reported in the text and the appendix).
GROUPS = [["persistence", "ar_burg", "linear"],
          ["knn_params", "knn_params_aligned", "knn"],
          ["gru", "seismogpt"]]
LABEL = {"persistence": "Persistence", "ar_burg": "Burg AR", "linear": "Linear AR (learned)",
         "knn_params": "Look-up, parameters", "knn_params_aligned": "Look-up, param. (aligned)",
         "knn": "Look-up, waveform", "gru": "GRU", "seismogpt": "SeismoGPT"}
C_FAM, C_UNS, C_LINK, INK, INK2 = "#1f5fbf", "#e0582a", "#c9c8c3", "#222222", "#555555"

plt.rcParams.update({                     # as in quality_assurance/make_paper_figures.py
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 9, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "legend.fontsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.4,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 600,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42})


def natural(p):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--metric", default="ncc_global", help="ncc_global (all three components) or ncc_Z")
    ap.add_argument("--band", type=float, nargs=2, default=(50, 60))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--rows", nargs="+", default=["median", "poor"], choices=["median", "poor"],
                    help="which rows of panels to draw: median NCC, share of poor forecasts, or both")
    ap.add_argument("--out", required=True, help="output path without extension (.pdf and .png are written)")
    a = ap.parse_args()

    meta = pd.concat([pd.read_csv(f) for f in sorted(Path(a.metadata).glob("metadata*.csv"), key=natural)],
                     ignore_index=True)
    res = Path(a.results)
    models = [m for g in GROUPS for m in g]

    # ---- the numbers: median and share below the threshold, familiar and unseen ----
    rows, n_items = [], None
    for c, (tag, _) in CONFIGS.items():
        items0 = None
        for m in models:
            d = pd.read_csv(res / m / f"rollout_metrics_{tag}.csv")
            items = d["item"].to_numpy()
            if items0 is None:
                items0 = items
            elif not np.array_equal(items, items0):
                raise SystemExit(f"{m}, config {c}: not the same test items as the other models")
            dist = meta["distance_deg"].to_numpy()[items]
            inside = (dist >= a.band[0]) & (dist < a.band[1])
            v = d[a.metric].to_numpy()
            for sub, mask in (("familiar", ~inside), ("unseen", inside)):
                rows.append({"config": c, "model": m, "subset": sub, "n": int(mask.sum()),
                             "median": float(np.median(v[mask])), "mean": float(np.mean(v[mask])),
                             "poor": float(np.mean(v[mask] < a.threshold))})
        n_items = (int((~inside).sum()), int(inside.sum()))
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{a.out}.csv", index=False)       # the plotted numbers, for the text and the table

    # ---- the figure ----
    gap = 0.9                                     # extra space between the model groups
    y, seps, pos = {}, [], 0.0
    for k, g in enumerate(GROUPS[::-1]):
        for m in g[::-1]:
            y[m] = pos
            pos += 1
        if k < len(GROUPS) - 1:
            seps.append(pos - 1 + (1 + gap) / 2)  # half-way to the next group
            pos += gap
    panels = {"median": ("Median NCC", (-0.2, 1.05), [0, 0.25, 0.5, 0.75, 1.0], 1),
              "poor": (f"NCC < {a.threshold:g} (% of forecasts)", (-5, 105), [0, 25, 50, 75, 100], 100)}
    nr = len(a.rows)
    fig, axs = plt.subplots(nr, 3, figsize=(7.2, 0.45 + 2.9 * nr), sharey=True, squeeze=False,
                            constrained_layout=True)
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.08)
    for j, c in enumerate(CONFIGS):
        for i, col in enumerate(a.rows):
            xlab, xlim, ticks, scale = panels[col]
            ax = axs[i, j]
            for m in models:
                f = tab[(tab.config == c) & (tab.model == m) & (tab.subset == "familiar")][col].item() * scale
                u = tab[(tab.config == c) & (tab.model == m) & (tab.subset == "unseen")][col].item() * scale
                # both markers on the model's line. Where the two values coincide, the open
                # marker is drawn without a white centre, so the filled one shows inside it.
                close = abs(f - u) < 0.035 * (xlim[1] - xlim[0])
                ax.plot([f, u], [y[m], y[m]], color=C_LINK, lw=1.8, zorder=1, solid_capstyle="butt")
                ax.scatter(f, y[m], s=30, color=C_FAM, zorder=3, linewidths=0,
                           label="Distances in training" if m == models[0] else None)
                ax.scatter(u, y[m], s=52, facecolor="none" if close else "white", edgecolor=C_UNS,
                           linewidths=1.5, zorder=4,
                           label=f"Withheld {a.band[0]:g}–{a.band[1]:g}°" if m == models[0] else None)
            for s in seps:
                ax.axhline(s, color="#dddcd7", lw=0.6, zorder=0)
            ax.set_xlim(*xlim)
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
            ax.grid(axis="x", color="#eeeeea", lw=0.5, zorder=0)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0, pad=6)
            ax.set_xlabel(xlab)
            if i == 0:
                ax.set_title(f"Configuration {c}", loc="left", fontweight="bold", pad=6)
    for i in range(nr):
        axs[i, 0].set_yticks([y[m] for m in models], [LABEL[m] for m in models])
    axs[0, 0].set_ylim(-0.8, pos - 0.2)
    h, l = axs[0, 0].get_legend_handles_labels()
    l = [f"{l[0]} ({n_items[0]:,} events)", f"{l[1]} ({n_items[1]:,} events)"]
    fig.legend(h, l, loc="outside upper left", ncols=2, frameon=False, handletextpad=0.3, columnspacing=2.0)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=600 if ext == "pdf" else 200)
    print(f"wrote {a.out}.pdf, .png and .csv")


if __name__ == "__main__":
    main()
