#!/usr/bin/env bash
# All baselines that need no cluster, in one run: zero, persistence, Burg AR, the learned linear
# model, and both look-up (kNN) baselines, on configurations A, B, C. Made to run unattended.
#
#   TRAIN=local/train TEST=local/test ./baselines/run_overnight.sh            # the real run
#   SMOKE=1 TRAIN=local/train TEST=local/test ./baselines/run_overnight.sh    # 5-minute test first
#
# What it does, in order:
#   1. fits the linear model on N_LINEAR training windows          -> $WORK/linear_ar.npz
#   2. builds the look-up library from N_KNN training windows       -> $WORK/knn_lib/
#   3. scores each model on the same N test items, for A, B and C   -> $OUT/<model>/rollout_metrics_*.csv
#   4. makes the comparison table and the error-distribution plot   -> $OUT/comparison.*, $OUT/cdf_*
#
# A step that fails does not stop the others; the summary at the end lists what worked.
# Finished pieces are kept: run the same command again and only the missing ones are redone.
# Everything printed also goes to $OUT/overnight.log.
#
# SMOKE=1 runs every step on a tiny amount of data in separate folders, prints how long the
# real run should take, and deletes its files again.
set -uo pipefail
cd "$(dirname "$0")/.."

TRAIN=${TRAIN:?set TRAIN to the folder with the training files}
TEST=${TEST:?set TEST to the folder with the test files}
SEED=${SEED:-42}
BAND=${BAND:-50 60}
REFERENCE=${REFERENCE:-sgpt_best25}        # used for the paired comparison if its results are in $OUT
MODELS=${MODELS:-zero persistence ar_burg linear knn knn_params knn_params_aligned}

if [[ "${SMOKE:-0}" == 1 ]]; then
  N=${N:-40}; N_LINEAR=${N_LINEAR:-2000}; N_KNN=${N_KNN:-3000}
  OUT=results/smoke_baselines; WORK=$OUT/work
  rm -rf "$OUT"
else
  N=${N:-2000}; N_LINEAR=${N_LINEAR:-50000}; N_KNN=${N_KNN:-200000}
  OUT=${OUT:-results/cmp}; WORK=${WORK:-local}
fi
mkdir -p "$OUT" "$WORK"
exec > >(tee -a "$OUT/overnight.log") 2>&1

for d in "$TRAIN" "$TEST"; do
  ls "$d"/metadata*.csv >/dev/null 2>&1 || { echo "ERROR: no metadata*.csv in $d"; exit 1; }
done
python -c "import torch, seisbench" || { echo "ERROR: activate the environment with torch and seisbench"; exit 1; }
echo "=== $(date '+%F %T')  baselines: N=$N test items, linear on $N_LINEAR, look-up library of $N_KNN windows"
echo "    train: $TRAIN ($(ls "$TRAIN"/waveforms*.hdf5 | wc -l) files)   test: $TEST ($(ls "$TEST"/waveforms*.hdf5 | wc -l) files)"
echo "    GPU: $(python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU only)')")"
echo "    free disk in $WORK: $(df -h "$WORK" | awk 'NR==2{print $4}')"

declare -A STATUS SECS
step () {                                   # step <name> <command...>: run, time, record, never abort
  local name=$1; shift
  local t0=$SECONDS
  echo; echo "--- $(date '+%T')  $name"
  if "$@"; then STATUS[$name]=ok; else STATUS[$name]="FAILED (exit $?)"; fi
  SECS[$name]=$((SECONDS - t0))
  echo "--- $name: ${STATUS[$name]} in ${SECS[$name]} s"
}

# 1. linear model, 2. look-up library (skipped if they exist already)
LINEAR=$WORK/linear_ar.npz
KNN_LIB=$WORK/knn_lib
if [[ " $MODELS " == *" linear "* ]]; then
  if [[ -f $LINEAR ]]; then echo "--- exists: $LINEAR"; else
    step fit_linear python baselines/train_linear.py --data_dir "$TRAIN" --n_items "$N_LINEAR" --out "$LINEAR"
  fi
fi
if [[ " $MODELS " == *" knn"* ]]; then
  if [[ -f $KNN_LIB/index.csv ]]; then echo "--- exists: $KNN_LIB"; else   # index.csv is written last
    step build_library python baselines/build_knn_library.py --data_dir "$TRAIN" --n_items "$N_KNN" --out "$KNN_LIB"
  fi
fi

# A library built before knn_params_aligned existed has no P and S times in its index.
# Add them (seconds; the 7.4 GB of waveforms are not rebuilt).
if [[ " $MODELS " == *" knn_params_aligned "* && -f $KNN_LIB/index.csv ]] \
   && ! head -1 "$KNN_LIB/index.csv" | grep -q trace_s_arrival_s; then
  step update_index python baselines/build_knn_library.py --data_dir "$TRAIN" --out "$KNN_LIB" --update_index
fi

# 3. score every model on A, B, C
declare -A OPT=( [zero]="" [persistence]="" [ar_burg]="" [linear]="--weights $LINEAR"
                 [knn]="--library $KNN_LIB" [knn_params]="--library $KNN_LIB"
                 [knn_params_aligned]="--library $KNN_LIB" )
for model in $MODELS; do
  for cfg in "1 120" "1 240" "2 240"; do
    read -r ratio future <<< "$cfg"
    csv="$OUT/$model/rollout_metrics_${ratio}_${future}.csv"
    if [[ -f $csv ]]; then echo "--- exists: $csv"; continue; fi
    # a model whose file is missing would fail, or worse, score an empty library: do not run it
    if [[ $model == linear && ! -f $LINEAR ]]; then
      STATUS[${model}_${ratio}_${future}]="SKIPPED (no linear_ar.npz)"; SECS[${model}_${ratio}_${future}]=0; continue; fi
    if [[ $model == knn* && ! -f $KNN_LIB/index.csv ]]; then
      STATUS[${model}_${ratio}_${future}]="SKIPPED (no library)"; SECS[${model}_${ratio}_${future}]=0; continue; fi
    # shellcheck disable=SC2086
    step "${model}_${ratio}_${future}" python baselines/evaluate.py --model "$model" ${OPT[$model]:-} \
      --data_dir "$TEST" --context_ratio "$ratio" --future_secs "$future" -n "$N" --seed "$SEED" --csv "$csv"
  done
done

# 4. tables and plot (all models found in $OUT, including SeismoGPT and the GRU if they are there)
REF_OPT=""; [[ -d $OUT/$REFERENCE ]] && REF_OPT="--reference $REFERENCE"
for metric in ncc_Z ncc_global; do
  # shellcheck disable=SC2086
  step "compare_$metric" python baselines/compare.py --results "$OUT" $REF_OPT --metric "$metric" \
    --data_dir "$TEST" ${BAND:+--band $BAND} --out "$OUT/comparison_$metric"
done
if [[ -f baselines/plot_cdf.py ]]; then
  # shellcheck disable=SC2086
  step plot_cdf python baselines/plot_cdf.py --results "$OUT" --metric ncc_Z --data_dir "$TEST" \
    ${BAND:+--band $BAND} --out "$OUT/cdf_ncc_Z"
fi

# summary
echo; echo "=== $(date '+%F %T')  summary"
fail=0; total=0
for k in "${!STATUS[@]}"; do
  printf '  %-26s %-28s %6d s\n' "$k" "${STATUS[$k]}" "${SECS[$k]}"
done | sort
for k in "${!STATUS[@]}"; do total=$((total + SECS[$k])); [[ ${STATUS[$k]} == ok ]] || fail=$((fail + 1)); done
echo "  total: $((total / 60)) min, failed steps: $fail"

if [[ "${SMOKE:-0}" == 1 ]]; then
  # rough projection for the real run: each step scaled by how much more data it will see.
  # It overestimates, because start-up time (loading the dataset) does not grow with the data.
  NR=2000; NL=50000; NK=200000
  est=0
  for k in "${!SECS[@]}"; do
    s=${SECS[$k]}
    case $k in
      fit_linear)     f=$(( NL / N_LINEAR ));;
      build_library)  f=$(( NK / N_KNN ));;
      knn*)           f=$(( (NR / N) * 4 ));;
      update_index)   f=1;;      # more items, and a larger library to search
      compare*|plot*) f=1;;
      *)              f=$(( NR / N ));;
    esac
    est=$(( est + s * f ))
  done
  echo "  projected real run: at most about $(( est / 3600 )) h $(( (est % 3600) / 60 )) min (upper estimate)"
  rm -rf "$OUT"
  if [[ $fail == 0 ]]; then echo "SMOKE TEST PASSED"; else echo "SMOKE TEST FAILED: see the steps marked FAILED above"; exit 1; fi
else
  echo "  results in $OUT/ ; log in $OUT/overnight.log"
  [[ $fail == 0 ]] && echo "ALL DONE" || { echo "SOME STEPS FAILED: run the same command again to redo only those"; exit 1; }
fi