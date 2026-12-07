#!/usr/bin/env python3
"""Where in the source parameters the forecasts are good or poor (Figures 6, 12 and 13 of the
revised paper): maps over pairs of epicentral distance, source depth and magnitude, for one
model and one configuration.

Rows (one colour scale each):  median NCC  /  share of forecasts with NCC below the
threshold  /  median spectral mismatch factor.
Columns: distance-depth, distance-magnitude, depth-magnitude.

The withheld distance band is outlined in the two planes that contain distance. The
depth-magnitude plane uses only the events outside the band. Cells with fewer than
--min-count events are left grey. The values of every cell are written to <out>.csv.
The colour scales are clipped (arrow at the end of the colour bar), so that the differences
among the well-forecast cells stay visible; the band is far outside them.

  python quality_assurance/plot_parameter_maps.py --results results/cmp10k_psd \
      --metadata /path/test --model seismogpt --config B --out figures/parameter_maps_B
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

CONFIGS = {"A": "1_120", "B": "1_240", "C": "2_240"}
AXES = {"distance_deg": ("Epicentral distance (°)", np.arange(10, 90.01, 5.0)),
        "src_depth_km": ("Source depth (km)", np.linspace(5, 100, 11)),
        "Mw": ("Moment magnitude $M_w$", np.linspace(3, 7, 11))}
PLANES = [("distance_deg", "src_depth_km"), ("distance_deg", "Mw"), ("src_depth_km", "Mw")]
INK, INK2, EMPTY = "#222222", "#555555", "#e9e8e4"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.4, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42})


def natural(p):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]


def cells(x, y, v, ex, ey, fun, min_count):
    """fun of v in every cell of the (x, y) grid; nan where fewer than min_count events"""
    ix, iy = np.digitize(x, ex) - 1, np.digitize(y, ey) - 1
    out = np.full((len(ey) - 1, len(ex) - 1), np.nan)
    n = np.zeros_like(out)
    for i in range(len(ex) - 1):
        for j in range(len(ey) - 1):
            s = v[(ix == i) & (iy == j)]
            n[j, i] = len(s)
            if len(s) >= min_count:
                out[j, i] = fun(s)
    return out, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--model", default="seismogpt")
    ap.add_argument("--config", default="B", choices=list(CONFIGS))
    ap.add_argument("--component", default="global", choices=["global", "Z", "N", "E"])
    ap.add_argument("--band", type=float, nargs=2, default=(50, 60))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = pd.concat([pd.read_csv(f) for f in sorted(Path(a.metadata).glob("metadata*.csv"), key=natural)],
                     ignore_index=True)
    d = pd.read_csv(Path(a.results) / a.model / f"rollout_metrics_{CONFIGS[a.config]}.csv")
    m = meta.iloc[d["item"].to_numpy()].reset_index(drop=True)
    ncc = d[f"ncc_{a.component}"].to_numpy()
    spec = 10 ** d[f"psd_err_{a.component}"].to_numpy()          # log10 difference -> factor
    inside = ((m["distance_deg"] >= a.band[0]) & (m["distance_deg"] < a.band[1])).to_numpy()

    rows = [  # label, values, statistic, colour map, limits, which end is clipped
        ("Median NCC", ncc, np.median, "Blues", (0.80, 1.00), "min"),
        (f"NCC < {a.threshold:g}\n(% of forecasts)", ncc, lambda s: 100 * np.mean(s < a.threshold), "Oranges", (0, 15), "max"),
        ("Spectral mismatch\nfactor (median)", spec, np.median, "Purples", (1.5, 4.0), "max")]
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 5.6), constrained_layout=True)
    table = []
    for i, (lab, vals, fun, cmap_name, (vmin, vmax), ext) in enumerate(rows):
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(EMPTY)
        for j, (px, py) in enumerate(PLANES):
            ax = axs[i, j]
            keep = np.ones(len(d), bool) if "distance_deg" in (px, py) else ~inside
            (xl, ex), (yl, ey) = AXES[px], AXES[py]
            z, n = cells(m[px].to_numpy()[keep], m[py].to_numpy()[keep], vals[keep], ex, ey, fun, a.min_count)
            im = ax.pcolormesh(ex, ey, np.ma.masked_invalid(z), cmap=cmap, vmin=vmin, vmax=vmax,
                               edgecolors="white", linewidth=0.3)
            if px == "distance_deg":                               # outline the withheld band
                ax.add_patch(Rectangle((a.band[0], ey[0]), a.band[1] - a.band[0], ey[-1] - ey[0], fill=False,
                                       edgecolor=INK, linewidth=0.9, linestyle=(0, (3, 2)), zorder=5))
                if i == 0:
                    ax.text(np.mean(a.band), ey[-1], "withheld", ha="center", va="bottom", fontsize=7.5, color=INK)
            ax.set_xlim(ex[0], ex[-1]); ax.set_ylim(ey[0], ey[-1])
            ax.tick_params(length=2)
            ax.set_ylabel(yl, labelpad=2)
            if i == 2:
                ax.set_xlabel(xl)
            else:
                ax.tick_params(labelbottom=False)
            for (jj, ii), val in np.ndenumerate(z):
                table.append({"row": lab.replace("\n", " "), "x": px, "y": py, "x_low": ex[ii], "x_high": ex[ii + 1],
                              "y_low": ey[jj], "y_high": ey[jj + 1], "events": int(n[jj, ii]), "value": val})
        cb = fig.colorbar(im, ax=axs[i, :], extend=ext, pad=0.015, aspect=14, shrink=0.92)
        cb.set_label(lab, fontsize=8.5)
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=7.5, length=2)
    pd.DataFrame(table).to_csv(f"{a.out}.csv", index=False, float_format="%.4f")
    for ext_ in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext_}", dpi=200)
    print(f"wrote {a.out}.pdf, .png and .csv  (config {a.config}, {len(d)} events)")


if __name__ == "__main__":
    main()
