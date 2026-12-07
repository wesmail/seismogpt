#!/bin/bash
#SBATCH --job-name=eval_all
#SBATCH --partition=gpu4090,gpu3090   # not gpua100 (see train_slurm.sh)
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=9               # 8 data-loading workers + the main process
#SBATCH --gres=gpu:1
#SBATCH --mem=48G                       # the look-up library alone is about 8 GB in memory
#SBATCH --time=1-00:00:00
#SBATCH --output=%x_%j.log
#SBATCH --error=%x_%j.err
#SBATCH --open-mode=append
#
# The final evaluation for the paper, in one job: every model on the SAME test items, for the
# configurations A, B and C, then the comparison tables and the error-distribution plot.
# Submit from the repository root.
#
#   SMOKE=1 sbatch --time=00:30:00 slurm/eval_all.sh    # 10-minute test FIRST (40 items, tiny library)
#   sbatch slurm/eval_all.sh                            # the real run: N = 10 000 test items
#   N=60000 OUT=results/cmp_all sbatch slurm/eval_all.sh   # the whole test set (about 6 times longer)
#
# What it does, in order:
#   1. checks that the data and the three checkpoints are there (stops at once if not)
#   2. scores the three networks                           -> $OUT/{seismogpt,gru,seismogpt_h1}/
#   3. calls baselines/run_baselines.sh, which fits the linear model, builds the look-up
#      library, scores the seven simple baselines          -> $OUT/<model>/
#      and writes the tables and the plot                  -> $OUT/comparison_*.csv, $OUT/cdf_*
#
# Finished pieces are kept: if the job stops, submit the same command again and only the
# missing pieces are redone. Nothing here is chosen from the results: the checkpoints are
# the ones with the lowest validation loss, and N and the seed are fixed below.
#
# Settings (change them on the command line, e.g. N=20000 sbatch slurm/eval_all.sh):
#   N          number of test items (the same items for every model)        default 10000
#   OUT        results folder                                               default results/cmp10k
#   SGPT_CKPT, GRU_CKPT, H1_CKPT   the three checkpoints (defaults below)

set -uo pipefail                         # no "-e": one failed model must not stop the others

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
if [[ ! -f $REPO/main.py ]]; then
    echo "REPO=$REPO is not the repository root; submit from the root or set REPO"; exit 1
fi
cd "$REPO"

# ---- environment: the same activation as slurm/train_slurm.sh ----
if [[ -z "${SKIP_ENV:-}" ]]; then
    eval "$(micromamba shell hook --shell bash)"
    micromamba activate "${ENV_NAME:-pytorch}"
    export LD_LIBRARY_PATH="$MAMBA_ROOT_PREFIX/envs/${ENV_NAME:-pytorch}/lib:${LD_LIBRARY_PATH:-}"
fi
python -c "import torch, lightning, seisbench" 2>/dev/null || {
    echo "torch/lightning/seisbench not found in $(command -v python): environment not activated"; exit 1; }
export PYTHONUNBUFFERED=1 TERM=dumb NO_COLOR=1 COLUMNS=120 TQDM_DYNAMIC_NCOLS=0
export TQDM_MININTERVAL=60               # one progress line per minute in the log, not thousands
export WANDB_MODE=disabled               # an evaluation: nothing goes to W&B

# ---- settings ----
DATA=${DATA:-/scratch/tmp/wesmail/ErUM-WAVE/SingleStation/SobolSamplingV2}
TRAIN=${TRAIN:-$DATA/train}
TEST=${TEST:-$DATA/test}
SEED=${SEED:-42}
SGPT_CKPT=${SGPT_CKPT:-checkpoints/seismogpt_v2/best-epoch=48-step=4779509.ckpt}
GRU_CKPT=${GRU_CKPT:-checkpoints/gru_v2/best-epoch=49-step=4877050.ckpt}
H1_CKPT=${H1_CKPT:-}                     # empty: the one best-*.ckpt in checkpoints/seismogpt_h1
if [[ -n "${SMOKE:-}" ]]; then
    N=${N:-40}; OUT=results/smoke_eval; WORK=$OUT/work
    export N_LINEAR=${N_LINEAR:-2000} N_KNN=${N_KNN:-3000}
    rm -rf "$OUT"
else
    N=${N:-10000}; OUT=${OUT:-results/cmp10k}; WORK=${WORK:-local}
fi

# ---- 1. everything that is needed must be there BEFORE hours of computing start ----
problems=0
for d in "$TRAIN" "$TEST"; do
    ls "$d"/metadata*.csv >/dev/null 2>&1 || { echo "ERROR: no metadata*.csv in $d"; problems=1; }
done
if [[ -z $H1_CKPT ]]; then
    mapfile -t found < <(ls checkpoints/seismogpt_h1/best-*.ckpt 2>/dev/null)
    if [[ ${#found[@]} -eq 1 ]]; then H1_CKPT=${found[0]}
    else
        echo "ERROR: expected exactly one checkpoints/seismogpt_h1/best-*.ckpt, found ${#found[@]}:"
        printf '         %s\n' "${found[@]}"
        echo "       name the one to use: H1_CKPT=... sbatch slurm/eval_all.sh"; problems=1
    fi
fi
for f in "$SGPT_CKPT" "$GRU_CKPT" "$H1_CKPT"; do
    [[ -z $f || -f $f ]] || { echo "ERROR: checkpoint not found: $f"; problems=1; }
done
RUNNER=""
for f in baselines/run_baselines.sh baselines/run_overnight.sh; do [[ -f $f ]] && { RUNNER=$f; break; }; done
[[ -n $RUNNER ]] || { echo "ERROR: baselines/run_baselines.sh not found (git pull?)"; problems=1; }
grep -q knn_params_aligned baselines/forecasters.py 2>/dev/null \
    || { echo "ERROR: baselines/forecasters.py has no knn_params_aligned: this clone is not up to date (git pull)"; problems=1; }
[[ $problems == 0 ]] || { echo "nothing was run"; exit 1; }

mkdir -p "$OUT"
# what exactly was evaluated: kept next to the results, for the paper
{
    echo "date        $(date '+%F %T')"
    echo "host        $(hostname)   job ${SLURM_JOB_ID:-none}"
    echo "commit      $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet 2>/dev/null || echo ' (with uncommitted changes)')"
    echo "test set    $TEST"
    echo "items       N=$N seed=$SEED (the same items for every model)"
    echo "seismogpt   $SGPT_CKPT"
    echo "gru         $GRU_CKPT"
    echo "seismogpt_h1 $H1_CKPT"
    echo "GPU         $(python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU only)')")"
} | tee "$OUT/provenance.txt"

# ---- 2. the three networks ----
declare -A STATUS
score () {                               # score <folder name> <model type> <checkpoint>
    local name=$1 kind=$2 ckpt=$3 cfg ratio future csv t0
    for cfg in "1 120" "1 240" "2 240"; do
        read -r ratio future <<< "$cfg"
        csv="$OUT/$name/rollout_metrics_${ratio}_${future}.csv"
        if [[ -f $csv ]]; then echo "--- exists: $csv"; STATUS[${name}_${ratio}_${future}]=ok; continue; fi
        echo; echo "--- $(date '+%T')  $name  context ${ratio} x (S-P), forecast ${future} s"
        t0=$SECONDS
        if python baselines/evaluate.py --model "$kind" --checkpoint "$ckpt" --data_dir "$TEST" \
               --context_ratio "$ratio" --future_secs "$future" -n "$N" --seed "$SEED" \
               --num-workers 8 --csv "$csv"; then
            STATUS[${name}_${ratio}_${future}]=ok
        else
            STATUS[${name}_${ratio}_${future}]="FAILED (exit $?)"
        fi
        echo "--- ${name}_${ratio}_${future}: ${STATUS[${name}_${ratio}_${future}]} in $((SECONDS - t0)) s"
    done
}
score seismogpt    seismogpt "$SGPT_CKPT"
score gru          gru       "$GRU_CKPT"
score seismogpt_h1 seismogpt "$H1_CKPT"

# ---- 3. the simple baselines, then the tables and the plot over everything in $OUT ----
echo; echo "=== $(date '+%F %T')  baselines and tables ($RUNNER)"
# SMOKE=0: the runner has a smoke mode of its own, with its own folder; here it must use ours
if SMOKE=0 N=$N OUT=$OUT WORK=$WORK TRAIN=$TRAIN TEST=$TEST SEED=$SEED REFERENCE=seismogpt bash "$RUNNER"; then
    STATUS[baselines_and_tables]=ok
else
    STATUS[baselines_and_tables]="FAILED (see above)"
fi

# ---- summary ----
echo; echo "=== $(date '+%F %T')  eval_all summary"
fail=0
for k in "${!STATUS[@]}"; do printf '  %-28s %s\n' "$k" "${STATUS[$k]}"; done | sort
for k in "${!STATUS[@]}"; do [[ ${STATUS[$k]} == ok ]] || fail=$((fail + 1)); done
for f in comparison_ncc_Z.csv comparison_ncc_global.csv cdf_ncc_Z.csv; do
    [[ -s $OUT/$f ]] || { echo "  missing: $OUT/$f"; fail=$((fail + 1)); }
done
if [[ -n "${SMOKE:-}" ]]; then
    if [[ $fail == 0 ]]; then
        echo "  models in the comparison: $(cut -d, -f1 "$OUT/comparison_ncc_Z.csv" | tail -n +2 | sort -u | tr '\n' ' ')"
        rm -rf "$OUT"; echo "SMOKE TEST PASSED"
    else
        echo "SMOKE TEST FAILED (files kept in $OUT)"; exit 1
    fi
else
    echo "  results: $OUT/   (what was evaluated: $OUT/provenance.txt)"
    [[ $fail == 0 ]] && echo "ALL DONE" || { echo "SOME STEPS FAILED: submit the same command again to redo only those"; exit 1; }
fi
