#!/usr/bin/env python3
"""Example forecasts for the paper (Figures 8 and 9-11), with the events chosen by RANK and
not by eye: for instance the forecasts at the median, the 25th and the 5th percentile of NCC.

The forecasts are not stored by the evaluation, so they are computed again here, for the
chosen events only, through the same code as baselines/evaluate.py (the same context, the
same rollout). As a check, the NCC of each recomputed forecast is printed next to the value
in the result file; the two must agree (tiny differences between GPU types are normal).

  # Figure 8: a typical, a mediocre and a poor forecast (configuration B, familiar distances)
  python quality_assurance/plot_example_forecasts.py --results results/cmp10k_psd \
      --data_dir local/test --model seismogpt \
      --checkpoint "local/ckpt/best-epoch=48-step=4779509.ckpt" --config B \
      --select familiar:50 familiar:25 familiar:5 --out figures/paper/examples_B

  # failure cases: the worst 1 % and 0.2 %, and a typical event from the withheld band
  python quality_assurance/plot_example_forecasts.py ... \
      --select familiar:1 familiar:0.2 withheld:50 --out figures/paper/failures_B

--select  one entry per row of the figure, "<subset>:<percentile>", where subset is familiar
          (outside the withheld distance band), withheld (inside it) or all, and the
          percentile refers to NCC over all three components within that subset
          (50 = median, 5 = only 5 % of the forecasts are worse).
--seed    without it, the event closest to each percentile is taken. With it, one event is
          drawn at random among those within +-(--window) percentile of the target (default
          0.5, about 90 of 8700 events): still chosen by rank, but another seed gives another
          event of the same quality. Say in the caption how the events were chosen.
--results folder with <model>/rollout_metrics_<r>_<T>.csv from the evaluation
--from_npz  redraw a figure from the waveforms saved by an earlier run (no model, no data)

How the waveforms are drawn: in every panel truth and forecast are divided by the peak of
the TRUE waveform of that component, so their relative size is exact and every component
fills its panel. The context (what the model was given) is much weaker than what follows,
so it is drawn on a scale of its own (magnified to half the panel height); only its shape
can be read from the figure. The waveforms of the figure are also saved to <out>.npz.
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "quality_assurance")]

from baselines.forecasters import build                                           # noqa: E402
from data.data_handling import SeismicWaveformDataset                             # noqa: E402
from efficient_rollout import normalized_xcorr                                    # noqa: E402

CONFIGS = {"A": (1.0, 120.0), "B": (1.0, 240.0), "C": (2.0, 240.0)}             # context ratio, forecast seconds
KIND = {"seismogpt": "seismogpt", "seismogpt_h1": "seismogpt", "gru": "gru"}    # results folder -> forecaster
C_TRUE, C_PRED, C_CTX, INK2 = "#222222", "#e07b00", "#8a8a8a", "#555555"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "serif"],
    "mathtext.fontset": "dejavuserif", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "legend.fontsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.4,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42})


def ordinal(p):
    if p == 50:
        return "median"
    s = f"{p:g}"
    suffix = "th" if (s.endswith(("11", "12", "13")) or "." in s) else {"1": "st", "2": "nd", "3": "rd"}.get(s[-1], "th")
    return f"{s}{suffix} percentile"


def forecast_events(a):
    """Choose the events by rank and forecast them again: the same steps as baselines/evaluate.py."""
    for need in ("results", "data_dir", "checkpoint"):
        if getattr(a, need) is None:
            raise SystemExit(f"--{need} is required (or use --from_npz)")
    ratio, future = CONFIGS[a.config]
    K = a.kernel_size

    ds = SeismicWaveformDataset(data_dir=a.data_dir, kernel_size=K, stride=K, num_tokens=a.num_tokens,
                                training=False, normalize=True)
    fs, meta = ds.sr, ds.metadata
    tag = f"{ratio:g}_{future:g}"
    res = pd.read_csv(Path(a.results) / a.model / f"rollout_metrics_{tag}.csv")
    dist = meta["distance_deg"].to_numpy()[res["item"].to_numpy()]
    inside = (dist >= a.band[0]) & (dist < a.band[1])
    subsets = {"familiar": ~inside, "withheld": inside, "all": np.ones(len(res), bool)}

    # ---- choose the events by rank ----
    chosen = []
    for spec in a.select:
        sub, pc = spec.split(":")
        pc = float(pc)
        r = res[subsets[sub]]
        target = np.percentile(r["ncc_global"], pc)
        row = r.iloc[int(np.argmin(np.abs(r["ncc_global"].to_numpy() - target)))]
        if a.seed is not None:                 # at random among the events within the percentile window
            lo, hi = np.percentile(r["ncc_global"], [max(0, pc - a.window), min(100, pc + a.window)])
            cand = r[(r["ncc_global"] >= lo) & (r["ncc_global"] <= hi)]
            row = cand.iloc[int(np.random.default_rng([a.seed, len(chosen)]).integers(len(cand)))]
            print(f"{spec}: one of {len(cand)} events with NCC {lo:.3f}-{hi:.3f} (seed {a.seed})")
        chosen.append((sub, pc, int(row["item"]), float(row["ncc_global"]), len(r)))

    # ---- forecast those events again: the same steps as baselines/evaluate.py ----
    model = build(KIND[a.model], SimpleNamespace(checkpoint=a.checkpoint, device=a.device))
    events, save = [], {}
    for k, (sub, pc, item, ncc_file, n_sub) in enumerate(chosen):
        x = ds[item]["x"]                                              # [T, C, K], normalised
        m = meta.iloc[item]
        ps = m.get("trace_s_arrival_s", np.nan) - m.get("trace_p_arrival_s", np.nan)
        ctx_secs = ratio * ps if np.isfinite(ps) and ps > 0 else 60.0
        T_ctx = max(1, int(ctx_secs * fs) // K)
        n_fut = max(1, int(future * fs) // K)
        T_ctx = min(T_ctx, x.shape[0] - 1)
        n_fut = min(n_fut, x.shape[0] - T_ctx)
        pred = model.forecast(x[:T_ctx].clone(), n_fut)                # the model sees only the context
        C = x.shape[1]
        flat = lambda z: z.permute(0, 2, 1).reshape(-1, C).float().numpy()   # [time, C]
        ctx, true, pr = flat(x[:T_ctx]), flat(x[T_ctx:T_ctx + n_fut]), flat(pred)
        ncc = normalized_xcorr(true, pr)
        ncc_c = [normalized_xcorr(true[:, c], pr[:, c]) for c in range(C)]
        flag = "" if abs(ncc - ncc_file) < 0.02 else "   <-- differs from the result file: check checkpoint and data"
        print(f"{sub:9s} {ordinal(pc):18s} item {item:6d}  NCC recomputed {ncc:.3f} (result file {ncc_file:.3f}){flag}")
        events.append(dict(sub=sub, pc=pc, item=item, ncc=ncc, ncc_c=ncc_c, ctx=ctx, true=true, pred=pr, fs=fs,
                           dist=float(m["distance_deg"]), depth=float(m["src_depth_km"]), mw=float(m["Mw"])))
        save.update({f"event{k}_context": ctx, f"event{k}_truth": true, f"event{k}_forecast": pr,
                     f"event{k}_info": np.array([item, ncc, m["distance_deg"], m["src_depth_km"], m["Mw"], fs]),
                     f"event{k}_select": np.array(f"{sub}:{pc:g}")})
    return events, save



def load_npz(a):
    """The events of an earlier run, from its .npz (for restyling without the model)."""
    z = np.load(a.from_npz)
    n = sum(1 for k in z.files if k.endswith("_truth"))
    events = []
    for k in range(n):
        item, ncc, dist, depth, mw, fs = z[f"event{k}_info"]
        spec = str(z[f"event{k}_select"]) if f"event{k}_select" in z.files else a.select[k]
        sub, pc = spec.split(":")
        true, pr = z[f"event{k}_truth"], z[f"event{k}_forecast"]
        events.append(dict(sub=sub, pc=float(pc), item=int(item), ncc=float(ncc), fs=float(fs),
                           ncc_c=[normalized_xcorr(true[:, c], pr[:, c]) for c in range(true.shape[1])],
                           ctx=z[f"event{k}_context"], true=true, pred=pr, dist=float(dist), depth=float(depth), mw=float(mw)))
    return events, {k: z[k] for k in z.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results")
    ap.add_argument("--data_dir", help="the test set (SeisBench folder with the waveforms)")
    ap.add_argument("--model", default="seismogpt", choices=list(KIND))
    ap.add_argument("--checkpoint")
    ap.add_argument("--from_npz", help="redraw from the .npz of an earlier run instead of forecasting again")
    ap.add_argument("--seed", type=int, default=None, help="draw the events at random near each percentile")
    ap.add_argument("--window", type=float, default=0.5, help="with --seed: half-width of the percentile window")
    ap.add_argument("--config", default="B", choices=list(CONFIGS))
    ap.add_argument("--select", nargs="+", default=["familiar:50", "familiar:25", "familiar:5"])
    ap.add_argument("--band", type=float, nargs=2, default=(50, 60))
    ap.add_argument("--context_secs", type=float, default=100.0, help="how much of the context to draw")
    ap.add_argument("--kernel_size", type=int, default=16)
    ap.add_argument("--num_tokens", type=int, default=320)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    events, save = (load_npz(a) if a.from_npz else forecast_events(a))

    # ---- the figure: one row per event, one column per component ----
    n = len(events)
    fig, axs = plt.subplots(n, 3, figsize=(7.2, 0.5 + 1.7 * n), constrained_layout=True, sharex=True,
                            sharey=True, squeeze=False)
    top = 1.0
    for i, e in enumerate(events):
        fs = e["fs"]
        n_ctx = min(len(e["ctx"]), int(a.context_secs * fs))
        t_ctx = (np.arange(-n_ctx, 0) + 0.5) / fs
        t_fut = (np.arange(len(e["true"])) + 0.5) / fs
        for c, comp in enumerate("ZNE"):
            ax = axs[i, c]
            peak = np.abs(e["true"][:, c]).max() + 1e-12              # truth and forecast: same scale
            ctx = e["ctx"][-n_ctx:, c]
            gain = 0.5 * peak / (np.abs(ctx).max() + 1e-12)           # the context on a scale of its own
            top = max(top, np.abs(e["pred"][:, c]).max() / peak)
            ax.axvspan(0, t_fut[-1], color="#f6efe6", lw=0, zorder=0)
            ax.axvline(0, color="#999999", lw=0.6, zorder=1)
            ax.plot(t_ctx, gain * ctx / peak, color=C_CTX, lw=0.7, label="Context (model input; own scale)")
            ax.plot(t_fut, e["true"][:, c] / peak, color=C_TRUE, lw=1.0, label="Truth")
            ax.plot(t_fut, e["pred"][:, c] / peak, color=C_PRED, lw=1.0, label="Forecast")
            ax.text(0.985, 0.95, f"NCC {e['ncc_c'][c]:.2f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=7.5, color=INK2)
            if i == 0:
                ax.set_title(comp, loc="center")
            if i == n - 1:
                ax.set_xlabel("Time after forecast start (s)")
        where = "" if e["sub"] != "withheld" else ",\nwithheld band"
        axs[i, 0].set_ylabel(f"{ordinal(e['pc']).capitalize()}{where}\nNCC {e['ncc']:.2f}", fontsize=8.5)
        axs[i, 2].text(1.02, 0.5, f"Δ {e['dist']:.0f}°\n{e['depth']:.0f} km\n$M_w$ {e['mw']:.1f}",
                       transform=axs[i, 2].transAxes, ha="left", va="center", fontsize=7.5, color=INK2)
        axs[i, 0].set_xlim(-n_ctx / fs, t_fut[-1])
    lim = min(1.6, 1.12 * top)
    axs[0, 0].set_ylim(-lim, lim)
    axs[0, 0].set_yticks([-1, 0, 1])
    fig.supylabel("Amplitude relative to the peak of the truth", fontsize=8.5, x=-0.035)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncols=3, frameon=False)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if not a.from_npz:
        np.savez(f"{a.out}.npz", **save)
    for ext in ("pdf", "png"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)
    print(f"wrote {a.out}.pdf and .png" + ("" if a.from_npz else " and .npz"))


if __name__ == "__main__":
    main()