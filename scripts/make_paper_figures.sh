#!/usr/bin/env bash
# All figures and table numbers of the revised paper, from the per-event result files.
# Run from the repository root:
#
#   RESULTS=results/cmp10k_psd_cluster TEST=local/test ./scripts/make_paper_figures.sh
#
# and, to add the example waveforms (needs the checkpoint and the test waveforms; a GPU helps):
#
#   RESULTS=results/cmp10k_psd_cluster TEST=local/test \
#   CKPT="local/ckpt/best-epoch=48-step=4779509.ckpt" ./scripts/make_paper_figures.sh
#
#   RESULTS  folder with one subfolder per model (rollout_metrics_<r>_<T>.csv), from slurm/eval_all.sh
#   TEST     the test set folder (its metadata*.csv give distance, depth and magnitude)
#   OUT      where the figures go (default results/paper_figures; results/ is not in git)
#   MODEL    the model of the single-model figures (default seismogpt)
#
# Every figure is written as .pdf (for the paper) and .png (to look at); most also write a
# .csv with the plotted numbers.
set -uo pipefail
cd "$(dirname "$0")/.."
RESULTS=${RESULTS:?set RESULTS to the folder with the per-event result files}
TEST=${TEST:?set TEST to the test set folder}
OUT=${OUT:-results/paper_figures}
MODEL=${MODEL:-seismogpt}
QA=quality_assurance
mkdir -p "$OUT"
ls "$TEST"/metadata*.csv >/dev/null 2>&1 || { echo "ERROR: no metadata*.csv in $TEST"; exit 1; }
[[ -d $RESULTS/$MODEL ]] || { echo "ERROR: no folder $RESULTS/$MODEL"; exit 1; }
fail=0
run () { echo "--- $*"; "$@" || { echo "    FAILED"; fail=$((fail + 1)); }; }
common=(--results "$RESULTS" --metadata "$TEST")

# model comparison: all models, familiar against withheld distances (two rows, and median only)
run python $QA/plot_model_comparison.py "${common[@]}" --out "$OUT/model_comparison"
run python $QA/plot_model_comparison.py "${common[@]}" --rows median --out "$OUT/model_comparison_median"
# the three networks' and the look-up's quality against distance, through the withheld band
run python $QA/plot_ncc_vs_parameters.py "${common[@]}" --model "$MODEL" --compare gru knn --out "$OUT/models_vs_distance"
# Figure 4: box plots per component; and the tail curves
run python $QA/plot_metric_distributions.py "${common[@]}" --model "$MODEL" --style boxes --out "$OUT/metric_boxes"
run python $QA/plot_metric_distributions.py "${common[@]}" --model "$MODEL" --style curves --out "$OUT/metric_tail_curves"
# Figure 5: against distance, depth and magnitude (all components; then Z, N, E for the appendix)
run python $QA/plot_ncc_vs_parameters.py "${common[@]}" --model "$MODEL" --out "$OUT/ncc_vs_parameters"
for comp in Z N E; do
  run python $QA/plot_ncc_vs_parameters.py "${common[@]}" --model "$MODEL" --metric ncc_$comp --out "$OUT/ncc_vs_parameters_$comp"
done
# Figures 6, 12, 13: parameter maps for B, A, C
for cfg in B A C; do
  run python $QA/plot_parameter_maps.py "${common[@]}" --model "$MODEL" --config $cfg --out "$OUT/parameter_maps_$cfg"
done
# the numbers of the tables
run python $QA/make_metric_tables.py "${common[@]}" --model "$MODEL" --out "$OUT/tables"
# example waveforms and failure cases: only if a checkpoint is given
if [[ -n "${CKPT:-}" ]]; then
  ex=(--results "$RESULTS" --data_dir "$TEST" --model "$MODEL" --checkpoint "$CKPT" --config B)
  run python $QA/plot_example_forecasts.py "${ex[@]}" --select familiar:50 familiar:25 familiar:5 --out "$OUT/examples_B"
  run python $QA/plot_example_forecasts.py "${ex[@]}" --select familiar:1 familiar:0.2 withheld:50 --out "$OUT/failures_B"
else
  echo "--- example waveforms skipped (set CKPT to the checkpoint to make them)"
fi
echo
ls "$OUT"/*.pdf 2>/dev/null | sed 's/^/  /'
[[ $fail == 0 ]] && echo "ALL FIGURES DONE -> $OUT" || { echo "$fail STEP(S) FAILED"; exit 1; }
