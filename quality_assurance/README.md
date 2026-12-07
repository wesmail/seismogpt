# Figures and tables of the paper

This folder makes every figure and table of the paper from the results of the evaluation.
The evaluation itself (forecasting the test events with every model) is done by
`slurm/eval_all.sh` on the cluster; the scripts here only read its output, so they run on a
laptop in about a minute. Only the example waveforms need the model checkpoint again.

```
slurm/eval_all.sh                ->  results/<run>/<model>/rollout_metrics_<r>_<T>.csv
                                          (one row per test event: all metrics)
scripts/make_paper_figures.sh    ->  results/paper_figures/*.pdf, *.png, *.csv
```

## Contents

| Script | Makes | In the paper |
|---|---|---|
| `plot_model_comparison.py` | every model at familiar and at withheld distances | model comparison (new) |
| `plot_metric_distributions.py` | distribution of NCC, SRR and spectral mismatch per component; or the tail of the distribution | Figure 4; tail curves (new) |
| `plot_ncc_vs_parameters.py` | forecast quality against distance, depth and magnitude; or several models against distance | Figure 5; models through the withheld band (new) |
| `plot_parameter_maps.py` | forecast quality on maps of distance, depth and magnitude | Figure 6 (B); Figures 12, 13 (A, C) |
| `plot_example_forecasts.py` | example waveforms: context, truth, forecast, chosen by rank | Figure 8; failure cases |
| `make_metric_tables.py` | the numbers of the tables | Table 4; model table |
| `../scripts/make_paper_figures.sh` | all of the above, one command | |
| `utils.py`, `efficient_rollout.py` | the metric functions used by the evaluation (no figures) | |

## Quick start

From the repository root, with the results of the evaluation copied from the cluster (see
"Inputs" below):

```bash
# all figures and tables
RESULTS=results/cmp10k_psd_cluster TEST=local/test ./scripts/make_paper_figures.sh

# the same, plus the example waveforms (needs the checkpoint; a GPU helps but is not needed)
RESULTS=results/cmp10k_psd_cluster TEST=local/test \
CKPT="local/ckpt/best-epoch=48-step=4779509.ckpt" ./scripts/make_paper_figures.sh
```

Everything is written to `results/paper_figures/` (not tracked by git): a `.pdf` of every
figure for the paper, a `.png` to look at, and for most figures a `.csv` with every plotted
number. The script ends with `ALL FIGURES DONE`, or lists the steps that failed.

| Variable | Meaning | Default |
|---|---|---|
| `RESULTS` | folder with one subfolder per model, from `slurm/eval_all.sh` | required |
| `TEST` | the test set folder; its `metadata*.csv` give distance, depth, magnitude | required |
| `OUT` | where the figures go | `results/paper_figures` |
| `MODEL` | the model of the single-model figures | `seismogpt` |
| `CKPT` | checkpoint for the example waveforms; without it they are skipped | (skipped) |

Every Python script can also be run on its own; `python <script> --help` lists its options.

## Inputs

**The per-event result files.** `slurm/eval_all.sh` writes, for every model and every
configuration, a file `<RESULTS>/<model>/rollout_metrics_<r>_<T>.csv`, where `<r>_<T>` is
`1_120` (configuration A), `1_240` (B) or `2_240` (C). Each row is one test event: its index
in the test set (`item`) and all metrics. All models are scored on the same events (same `-n`
and `--seed`), so models can be compared event by event. To copy only these files from the
cluster:

```bash
rsync -av --include='*/' --include='rollout_metrics_*.csv' --include='rollout_metrics_*.json' \
  --exclude='*' palma:<repository>/results/cmp10k_psd/ results/cmp10k_psd_cluster/
```

**The test-set metadata.** The `metadata*.csv` files of the test set give the distance, depth
and magnitude of each event. They are read in the same order as SeisBench reads them, so
that `item` is the row number of the joined table. The waveform files (`*.hdf5`) are needed
only for the example waveforms.

## The metrics

| Name | Column | Meaning | Good |
|---|---|---|---|
| NCC | `ncc_Z`, `ncc_N`, `ncc_E`, `ncc_global` | normalised cross-correlation of forecast and truth: does the forecast have the right shape at the right time? Insensitive to amplitude | 1 |
| SRR | `snr_db_*` | signal-to-residual ratio in dB: power of the truth over power of the error. Sees amplitude; 0 dB means the error is as large as the signal | high |
| Spectral mismatch | `psd_err_*` | typical factor by which the power spectra of forecast and truth differ, inside the pass band of the data (0.02-0.476 Hz). Ignores timing | 1 |

- **All three components (`_global`).** For NCC, the three components are joined into one
  series and one NCC is computed: a weighted average in which the stronger components count
  more. For the spectral mismatch, the average of the three components. The paper's headline
  metric is the all-component NCC.
- **Spectral mismatch.** The column `psd_err` is the root-mean-square difference of the
  log10 power spectra (Welch, 64-sample pieces of 34 s, half overlapping), over the pass band
  only, with a floor at 1e-4 of the true spectrum's peak. It is a log10 difference; the
  figures show the factor `10**psd_err`. For orientation: two waveforms with the same
  spectrum score a factor of 1.6-1.9 (estimation noise), a clearly wrong spectrum about 30.
  The definition is in `utils.compute_psd_band_error`.
- **Do not use `psd_logl2_*`.** It is the metric of the submitted paper and is kept only for
  comparison. It averages over all frequencies up to the Nyquist frequency, including those
  the filter removed, and measures the noise there rather than the agreement of the spectra.
- **Poor forecast.** NCC below 0.5 (`--threshold`). The share of poor forecasts is the tail
  that a median or a box hides.

**Familiar and withheld events.** The training data contain no events at epicentral
distances of 50-60 degrees; the test data do (12.7 % of them). Events inside this band are
called *withheld*, the others *familiar*. The model comparison and the distance plots show
both; the single-model figures (4, depth and magnitude in 5, the depth-magnitude map) use
only the familiar events, so that their numbers do not depend on how many withheld events
the test set happens to contain. `--band` changes the band (default `50 60`).

## The scripts

### `plot_model_comparison.py`: every model, familiar against withheld distances

One row per model (simplest to learned), one column per configuration. Each model has two
markers: filled for familiar events, open for the withheld band; the grey line between them
is the model's loss of skill outside its training range. Top row: median NCC; bottom row:
share of poor forecasts.

```bash
python quality_assurance/plot_model_comparison.py --results <RESULTS> --metadata <TEST> \
    --out results/paper_figures/model_comparison
```

| Option | Meaning | Default |
|---|---|---|
| `--rows` | `median`, `poor` or both | both |
| `--metric` | `ncc_global` or `ncc_Z` (`ncc_N`, `ncc_E`) | `ncc_global` |
| `--threshold`, `--band` | see above | `0.5`, `50 60` |

Writes `.pdf`, `.png` and `.csv` (median, mean, share of poor forecasts for every model,
configuration and subset). The ablation (`seismogpt_h1`) is not drawn; it is reported in the
text and the appendix.

### `plot_metric_distributions.py`: Figure 4 and the tail curves

Distribution of the metrics of one model over the familiar events.

- `--style boxes` (Figure 4): box plots of NCC, SRR and spectral mismatch for Z, N and E,
  the three configurations side by side. Box: 25th-75th percentile; thick line: median;
  whiskers: 5th-95th percentile.
- `--style curves` (tail figure): for each value on the x axis, the share of forecasts that
  are at least that poor, on a logarithmic axis so that the small share of poor forecasts is
  visible. *How to read it:* pick a value on the x axis, go up to a curve, then left: that is
  the share of forecasts this poor or poorer. One reference value is marked in each panel,
  with the shares written out: NCC 0.5, SRR 0 dB, spectral mismatch 10. All-component values.

```bash
python quality_assurance/plot_metric_distributions.py --results <RESULTS> --metadata <TEST> \
    --model seismogpt --style boxes  --out results/paper_figures/metric_boxes
python quality_assurance/plot_metric_distributions.py --results <RESULTS> --metadata <TEST> \
    --model seismogpt --style curves --out results/paper_figures/metric_tail_curves
```

Writes `.pdf` and `.png`. The numbers are in Table 4 (`make_metric_tables.py`).

### `plot_ncc_vs_parameters.py`: Figure 5, and the models through the withheld band

**One model** (Figure 5): columns distance, depth, magnitude; rows (1) NCC, median with the
interquartile range (the middle half of the forecasts) as a shaded band, (2) share of poor
forecasts, (3) spectral mismatch factor, median and interquartile range. One curve per
configuration. The withheld band is shaded in the distance column; the depth and magnitude
columns use the familiar events only.

```bash
python quality_assurance/plot_ncc_vs_parameters.py --results <RESULTS> --metadata <TEST> \
    --model seismogpt --out results/paper_figures/ncc_vs_parameters
# one component (for the appendix)
python quality_assurance/plot_ncc_vs_parameters.py ... --metric ncc_Z --out .../ncc_vs_parameters_Z
```

Bins: distance 2 degrees, depth 5 km, magnitude 10 equal steps; bins with fewer than 30
events are left out. Writes `.pdf`, `.png` and `.csv` (every plotted point: bin, configuration,
NCC median and quartiles, share of poor forecasts, spectral mismatch median and quartiles).

**Several models** (`--compare`): NCC (median and interquartile range) and share of poor
forecasts against distance, one panel per configuration, one curve per model. This shows
how far into the withheld band each model keeps its skill.

```bash
python quality_assurance/plot_ncc_vs_parameters.py --results <RESULTS> --metadata <TEST> \
    --model seismogpt --compare gru knn --out results/paper_figures/models_vs_distance
```

*Caution in the text:* each curve averages over the other two parameters. A dip against
depth does not say at which distances the poor forecasts are; that needs the maps.

### `plot_parameter_maps.py`: Figures 6, 12, 13

Where in the source parameters the forecasts are good or poor, for one model and one
configuration. Rows, each with its own colour scale: median NCC; share of poor forecasts;
median spectral mismatch factor. Columns: distance-depth, distance-magnitude,
depth-magnitude. The withheld band is outlined; the depth-magnitude map uses the familiar
events only. Cells with fewer than `--min-count` events stay grey.

```bash
for cfg in B A C; do
  python quality_assurance/plot_parameter_maps.py --results <RESULTS> --metadata <TEST> \
      --model seismogpt --config $cfg --out results/paper_figures/parameter_maps_$cfg
done
```

| Option | Meaning | Default |
|---|---|---|
| `--config` | `A`, `B` or `C` | `B` |
| `--component` | `global`, `Z`, `N` or `E` | `global` |
| `--min-count` | fewest events for a cell to be shown | `20` |

Cells: distance 5 degrees, depth 9.5 km, magnitude 0.4 (45-90 events per cell with 10,000
test events). The colour scales are clipped (arrow on the colour bar): NCC at 0.8, share of
poor forecasts at 15 %, spectral mismatch at 4. Otherwise the withheld band, far worse than
everything else, would use up the whole range. Writes `.pdf`, `.png` and `.csv` (every cell:
its edges, number of events and value).

### `plot_example_forecasts.py`: Figure 8 and the failure cases

Example forecasts, with the events chosen by rank and not by eye. One row per event, one
column per component: context (what the model was given, grey), truth (black), forecast
(orange); time 0 is the start of the forecast.

The forecasts are not stored by the evaluation, so this script forecasts the chosen events
again, with the same code as `baselines/evaluate.py`. As a check it prints, for each event,
the recomputed NCC next to the value in the result file; they must agree (to about 0.01;
tiny differences between GPU types are normal). A disagreement means a different checkpoint
or test set.

```bash
# Figure 8: a typical, a mediocre and a poor forecast (configuration B, familiar distances)
python quality_assurance/plot_example_forecasts.py --results <RESULTS> --data_dir <TEST> \
    --model seismogpt --checkpoint "local/ckpt/best-epoch=48-step=4779509.ckpt" --config B \
    --select familiar:50 familiar:25 familiar:5 --out results/paper_figures/examples_B

# failure cases: among the worst forecasts, and a typical event of the withheld band
python quality_assurance/plot_example_forecasts.py ... \
    --select familiar:1 familiar:0.2 withheld:50 --out results/paper_figures/failures_B
```

| Option | Meaning | Default |
|---|---|---|
| `--select` | one entry per row: `<subset>:<percentile>`; subset `familiar`, `withheld` or `all`; percentile of all-component NCC within the subset (50 = median, 5 = only 5 % are worse) | `familiar:50 familiar:25 familiar:5` |
| `--seed` | draw each event at random among those within `--window` percentile of its target, instead of taking the closest one | (closest) |
| `--window` | half-width of that percentile window | `0.5` |
| `--model` | `seismogpt`, `seismogpt_h1` or `gru` (the checkpoint must match) | `seismogpt` |
| `--config` | `A`, `B` or `C` | `B` |
| `--context_secs` | how much of the context to draw | `100` |
| `--from_npz` | redraw from the waveforms saved by an earlier run: no model, no data needed | |
| `--device` | `cuda` or `cpu` | `cuda` if available |

**Choosing among several candidates.** With `--seed`, another seed gives another event of
the same quality. To look at five candidates:

```bash
for s in 1 2 3 4 5; do
  python quality_assurance/plot_example_forecasts.py --results <RESULTS> --data_dir <TEST> \
      --model seismogpt --checkpoint <CKPT> --config B \
      --select familiar:50 familiar:25 familiar:5 --seed $s --out results/paper_figures/examples_B_seed$s
done
```

Use one seed for the whole figure, not a different one per row, and say in the caption how
the events were chosen ("one event drawn from those within half a percentile of the
median, 25th and 5th percentile of NCC"). Near the ends the window is cut: `familiar:0.2`
draws from the worst 0.7 % of forecasts.

**How the waveforms are scaled.** In each panel, truth and forecast are divided by the peak
of the true waveform of that component, so every component fills its panel and the size of
the forecast relative to the truth is exact. The context is much weaker than what follows
(up to about 100 times) and is drawn on a scale of its own; only its shape can be read. The
caption must say both. Amplitudes are in the normalised units the model works in.

Writes `.pdf`, `.png` and `.npz` (context, truth and forecast of every event, with its item,
NCC, distance, depth, magnitude and sampling rate). To change the style later without the
model: `--from_npz results/paper_figures/examples_B_seed3.npz --out ...`.

### `make_metric_tables.py`: the numbers of the tables

```bash
python quality_assurance/make_metric_tables.py --results <RESULTS> --metadata <TEST> \
    --model seismogpt --out results/paper_figures/tables
```

| File | Content | Table |
|---|---|---|
| `tables_per_component.csv` | one model; every configuration; Z, N, E and all three; familiar and withheld: NCC median, mean, standard deviation, share below the threshold; SRR median; spectral mismatch factor (median) | Table 4 (familiar rows) |
| `tables_models.csv` | every model found in `--results`; all-component NCC median, mean, share below the threshold; spectral mismatch; familiar and withheld | model table |

Paired comparisons with bootstrap confidence intervals (model against model, event by event)
come from `baselines/compare.py`, which `slurm/eval_all.sh` already runs:
`<RESULTS>/comparison_ncc_global.csv` and `comparison_ncc_Z.csv`.

## Style

All figures use the same settings: serif font, 7.2 inches wide (the full text width), the
three configurations in fixed colours and line styles (A blue solid, B orange dashed,
C green dash-dot; the line styles keep them apart in black and white). PDFs embed their fonts
(TrueType), so they display and print the same everywhere.

## Notes and pitfalls

- **Use one result folder for everything.** All figures and tables of the paper come from
  the same run of `slurm/eval_all.sh`, so the numbers in the text, tables and figures agree.
  Its `provenance.txt` records the checkpoints, the number of events and the commit.
- **Changing a metric means scoring again.** The forecasts themselves are not stored, so a
  new metric needs a new run of `slurm/eval_all.sh` (about two hours). NCC values reproduce
  across runs (to 0.01 for single events on a different GPU type).
- **Method choices are not made on these results.** Which checkpoint, which metric, which
  bins and thresholds: decided before looking at the test results, as for the whole revision.
- **Small cells and bins are dropped,** not shown: 30 events for the curves, 20 for the maps.
