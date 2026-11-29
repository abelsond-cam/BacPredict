#!/usr/bin/env bash
# One SLURM job of the P. aeruginosa attribution (PROJECT_STATE §3.9, Track D), submitted by run_pa_attribution.sh,
# which exports:
#   REPO, EXPECT_SHA   the checkout this was submitted from and its SHA (refuses to run if it moved)
#   MODE               baseline: the cohort-mean protein over the union of the committed cohorts (CPU)
#                      ig:       integrated gradients for one drug's cohort, one shard of it if an array task (GPU)
#   ESM, PARQ          the two halves of ONE store (esm_with_pseudogenes/, protein_sequences_with_pseudogenes/)
#   BASELINE           the baseline tensor (written by MODE=baseline, read by MODE=ig; its .json names its store)
#   ig only: DRUG, CHECKPOINT (the rung-2 run dir), OUT_DIR, and optionally N_SHARDS (with an array) and LIMIT
#
# The cohorts are read from the checkout itself (apps/pa/attribution_cohorts/<drug>.csv), so what ran is what is
# committed at EXPECT_SHA. The checkout's .venv is the shared one; bacpredict is imported from $REPO/src, and the log
# prints the path it was imported from.
#
# Submitted from a cclake login node, --export=ALL carries spack's LD_LIBRARY_PATH, built for Intel; on ampere's AMD
# CPUs `import torch` then dies with an illegal instruction and nothing on stderr. The venv is self-contained, so the
# library paths are cleared, and Python runs with -X faulthandler so a native crash is never silent.
set -euo pipefail

: "${REPO:?}" "${EXPECT_SHA:?}" "${MODE:?}" "${ESM:?}" "${PARQ:?}" "${BASELINE:?}"
[[ $(git -C "$REPO" rev-parse HEAD) == "$EXPECT_SHA" ]] || {
    echo "REPO=$REPO moved from $EXPECT_SHA to $(git -C "$REPO" rev-parse HEAD): refusing to run" >&2; exit 3; }
[[ -z $(git -C "$REPO" status --porcelain --untracked-files=no) ]] || {
    echo "REPO=$REPO has modified tracked files: what would run is not $EXPECT_SHA" >&2; exit 3; }
unset LD_LIBRARY_PATH LIBRARY_PATH LD_PRELOAD
if [[ -d /local && -w /local ]]; then export TMPDIR=/local; fi
PY=("$REPO/.venv/bin/python" -X faulthandler)
COHORTS=$REPO/src/bacpredict/apps/pa/attribution_cohorts
export PYTHONPATH=$REPO/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
imported=$("${PY[@]}" -c 'import bacpredict, os; print(os.path.dirname(os.path.realpath(bacpredict.__file__)))')
[[ $imported == "$(realpath "$REPO/src/bacpredict")" ]] || {
    echo "bacpredict imports from $imported, not $REPO/src/bacpredict: refusing to run" >&2; exit 3; }

echo "========================================================================"
echo "PsA attribution — MODE=$MODE ${DRUG:+drug=$DRUG }job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-none}"
echo "checkout:   $REPO @ $EXPECT_SHA"
echo "bacpredict: $imported"
echo "store:      $ESM | $PARQ"
echo "baseline:   $BASELINE"
echo "========================================================================"

case $MODE in
baseline)
    mapfile -t cohorts < <(ls "$COHORTS"/*.csv)
    (( ${#cohorts[@]} == 8 )) || { echo "expected 8 committed cohorts in $COHORTS, found ${#cohorts[@]}" >&2; exit 4; }
    mkdir -p "$(dirname "$BASELINE")"
    "${PY[@]}" -m bacpredict.engine.explain.build_cohort_mean_protein --organism pa --cohort-csv "${cohorts[@]}" \
        --esm-dir "$ESM" --out "$BASELINE"
    ;;
ig)
    : "${DRUG:?}" "${CHECKPOINT:?}" "${OUT_DIR:?}"
    [[ -s $BASELINE && -s ${BASELINE%.*}.json ]] || { echo "no baseline (or its manifest) at $BASELINE" >&2; exit 4; }
    args=(--organism pa --cohort-csv "$COHORTS/$DRUG.csv" --checkpoint "$CHECKPOINT" --out-dir "$OUT_DIR"
          --esm-dir "$ESM" --parquet-dir "$PARQ" --baseline "$BASELINE"
          --method integrated_gradients --dtype fp32 --n-steps 200 --internal-batch-size 4)
    if [[ -n ${SLURM_ARRAY_TASK_ID:-} && -n ${N_SHARDS:-} ]]; then
        args+=(--shard-index "$SLURM_ARRAY_TASK_ID" --n-shards "$N_SHARDS")
    fi
    if [[ -n ${LIMIT:-} ]]; then args+=(--limit "$LIMIT"); fi
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    mkdir -p "$OUT_DIR"
    "${PY[@]}" -m bacpredict.engine.explain.gene_attribution "${args[@]}"
    ;;
*)
    echo "MODE=$MODE: expected baseline or ig" >&2; exit 2 ;;
esac
