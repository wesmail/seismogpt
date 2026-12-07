#!/usr/bin/env python3
"""The numbers of the paper's tables, from the per-event result files.

  python quality_assurance/make_metric_tables.py --results results/cmp10k_psd \
      --metadata local/test --out results/paper_figures/tables

Writes two files:
  <out>_per_component.csv   one model (--model), every configuration, Z / N / E / all three
                            components, separately for the events outside the withheld
                            distance band ("familiar") and inside it ("withheld"):
                            NCC median, mean, standard deviation, share below the threshold;
                            SRR median; spectral mismatch factor (median)          -> Table 4
  <out>_models.csv          every model found in --results, all-component NCC: median, mean,
                            share below the threshold, familiar and withheld      -> model table
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

CONFIGS = {"A": "1_120", "B": "1_240", "C": "2_240"}


def natural(p):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--model", default="seismogpt")
    ap.add_argument("--band", type=float, nargs=2, default=(50, 60))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    meta = pd.concat([pd.read_csv(f) for f in sorted(Path(a.metadata).glob("metadata*.csv"), key=natural)],
                     ignore_index=True)
    res = Path(a.results)

    def load(model, tag):
        d = pd.read_csv(res / model / f"rollout_metrics_{tag}.csv")
        dist = meta["distance_deg"].to_numpy()[d["item"].to_numpy()]
        inside = (dist >= a.band[0]) & (dist < a.band[1])
        return d, {"familiar": ~inside, "withheld": inside}

    rows = []
    for c, tag in CONFIGS.items():
        d, subsets = load(a.model, tag)
        for sub, mask in subsets.items():
            f = d[mask]
            for comp, key in (("Z", "Z"), ("N", "N"), ("E", "E"), ("all", "global")):
                v = f[f"ncc_{key}"]
                rows.append({"model": a.model, "config": c, "events": sub, "n": len(f), "component": comp,
                             "ncc_median": v.median(), "ncc_mean": v.mean(), "ncc_sd": v.std(),
                             "ncc_below_threshold_percent": 100 * (v < a.threshold).mean(),
                             "srr_db_median": f[f"snr_db_{key}"].median(),
                             "spectral_mismatch_factor_median": 10 ** f[f"psd_err_{key}"].median()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(f"{a.out}_per_component.csv", index=False, float_format="%.4f")

    rows = []
    models = sorted(p.name for p in res.iterdir() if (p / f"rollout_metrics_{CONFIGS['A']}.csv").exists())
    for model in models:
        for c, tag in CONFIGS.items():
            d, subsets = load(model, tag)
            for sub, mask in subsets.items():
                v = d["ncc_global"][mask]
                rows.append({"model": model, "config": c, "events": sub, "n": int(mask.sum()),
                             "ncc_median": v.median(), "ncc_mean": v.mean(),
                             "ncc_below_threshold_percent": 100 * (v < a.threshold).mean(),
                             "spectral_mismatch_factor_median": 10 ** d["psd_err_global"][mask].median()})
    pd.DataFrame(rows).to_csv(f"{a.out}_models.csv", index=False, float_format="%.4f")
    print(f"wrote {a.out}_per_component.csv and {a.out}_models.csv ({len(models)} models)")


if __name__ == "__main__":
    main()
