#!/usr/bin/env bash
# One SLURM job of the P. aeruginosa attribution (PROJECT_STATE §3.9, Track D), submitted by run_pa_attribution.sh,
# which exports:
#   REPO, EXPECT_SHA   the checkout this was submitted from and its SHA (refuses to run if it moved)
#   MODE               baseline:      the cohort-mean protein over the union of the committed cohorts (CPU)
#                      node-baseline: one susceptible consensus per Nuna node, for ONE drug's labels (CPU)
#                      ig:            integrated gradients for one drug's cohort, one shard of it if an array (GPU)
#   ESM, PARQ          the two halves of ONE store (esm_with_pseudogenes/, protein_sequences_with_pseudogenes/)
#   BASELINE           the baseline tensor (written by MODE=baseline, read by MODE=ig; its .json names its store)
#   ig only: DRUG, CHECKPOINT (the rung-2 run dir), OUT_DIR, and optionally N_SHARDS (with an array) and LIMIT
#
#   NODE_BASELINE      a per-slot baseline from build_node_susceptible_baseline: every protein is measured against
#                      its own Nuna node's susceptible consensus instead of one generic protein. Needs NUNA. Set for
#                      MODE=node-baseline (what to write) and optionally for MODE=ig (what to read). It costs no
#                      extra passes: IG's baseline is a tensor the same shape as the input.
#   NUNA               the Nuna assignment parquet
#   MIN_DONORS         single-copy susceptible donors a node needs to supply a consensus. Required: the
#                      driver resolves it from engine/explain/attribution_config.py, never from a literal here
#   BELOW_GATE         what a slot below that gets: zero | hold | cohort_mean (default zero)
#   SPLIT_TABLE        MODE=node-baseline only: the drug's <drug>_split.csv, the one reader of labels
#   BANK_SIZE          MODE=node-baseline only: individual donor vectors per node, for GradientSHAP (default 0)
#   DISPLACEMENT       MODE=ig: 1 also writes (x - b).grad f(x), one-step IG, for one extra pass
#   METHOD             MODE=ig: integrated_gradients (default) or gradient_shap. gradient_shap averages
#                      over SHAP_SAMPLES draws (the driver supplies it) from the reference's donor bank
#                      one path, so it needs NODE_BASELINE built with a bank, takes no n_steps, and has no
#                      completeness identity to check. SHAP_DRAW: random (captum's, with replacement) or
#                      stratified (each banked donor once).
#   N_STEPS            MODE=ig, path methods: quadrature points between baseline and genome (default 200).
#                      More is better against a NON-degenerate baseline and worse against a degenerate one,
#                      so raise it only when completeness fails for want of resolution, not to paper over a
#                      baseline the architecture cannot integrate towards.
#
# The cohorts are read from the checkout itself (COHORT_DIR, default apps/pa/attribution_cohorts/<drug>.csv),
# so what ran is what is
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
COHORTS=${COHORT_DIR:-$REPO/src/bacpredict/apps/pa/attribution_cohorts}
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
# An `[[ ... ]] && echo` would exit the script under `set -e` when the test is false.
if [[ -n ${NODE_BASELINE:-} ]]; then
    echo "node base:  $NODE_BASELINE (min donors ${MIN_DONORS:?}, below gate ${BELOW_GATE:-zero})"
fi
echo "========================================================================"

case $MODE in
baseline)
    mapfile -t cohorts < <(ls "$COHORTS"/*.csv)
    (( ${#cohorts[@]} == 8 )) || { echo "expected 8 committed cohorts in $COHORTS, found ${#cohorts[@]}" >&2; exit 4; }
    mkdir -p "$(dirname "$BASELINE")"
    "${PY[@]}" -m bacpredict.engine.explain.build_cohort_mean_protein --organism pa --cohort-csv "${cohorts[@]}" \
        --esm-dir "$ESM" --out "$BASELINE"
    ;;
node-baseline)
    : "${NODE_BASELINE:?}" "${NUNA:?}" "${SPLIT_TABLE:?}"
    [[ -s $NUNA ]] || { echo "no Nuna assignment table at $NUNA" >&2; exit 4; }
    [[ -s $SPLIT_TABLE ]] || { echo "no split table at $SPLIT_TABLE" >&2; exit 4; }
    mkdir -p "$(dirname "$NODE_BASELINE")"
    args=(--organism pa --nuna-assignments "$NUNA" --split-table "$SPLIT_TABLE"
          --esm-dir "$ESM" --out "$NODE_BASELINE")
    if [[ -n ${BANK_SIZE:-} && ${BANK_SIZE:-0} -gt 0 ]]; then
        args+=(--bank-size "$BANK_SIZE" --bank-min-donors "${MIN_DONORS:?}")
    fi
    "${PY[@]}" -m bacpredict.engine.explain.build_node_susceptible_baseline "${args[@]}"
    ;;
ig)
    : "${DRUG:?}" "${CHECKPOINT:?}" "${OUT_DIR:?}"
    args=(--organism pa --cohort-csv "$COHORTS/$DRUG.csv" --checkpoint "$CHECKPOINT" --out-dir "$OUT_DIR"
          --esm-dir "$ESM" --parquet-dir "$PARQ" --dtype fp32 --method "${METHOD:-integrated_gradients}")
    if [[ ${METHOD:-integrated_gradients} == gradient_shap ]]; then
        args+=(--shap-samples "${SHAP_SAMPLES:?}" --shap-draw "${SHAP_DRAW:-random}"
               --shap-seed "${SHAP_SEED:-0}")
    else
        args+=(--n-steps "${N_STEPS:-200}" --internal-batch-size 4)
    fi
    if [[ -n ${NODE_BASELINE:-} ]]; then
        # The per-slot baseline replaces the cohort-mean one, except under BELOW_GATE=cohort_mean, where slots
        # below the donor gate fall back to it and both are passed.
        [[ -s $NODE_BASELINE && -s ${NODE_BASELINE%.*}.json ]] || {
            echo "no node baseline (or its manifest) at $NODE_BASELINE" >&2; exit 4; }
        [[ -n ${NUNA:-} && -s ${NUNA:-} ]] || { echo "NODE_BASELINE needs NUNA, the table it was built from" >&2
                                                exit 4; }
        args+=(--node-baseline "$NODE_BASELINE" --nuna-assignments "$NUNA"
               --min-donors "${MIN_DONORS:?}" --below-gate "${BELOW_GATE:-zero}")
        if [[ ${BELOW_GATE:-zero} == cohort_mean ]]; then
            [[ -s $BASELINE && -s ${BASELINE%.*}.json ]] || {
                echo "BELOW_GATE=cohort_mean needs the cohort-mean baseline at $BASELINE" >&2; exit 4; }
            args+=(--baseline "$BASELINE")
        fi
    else
        [[ -s $BASELINE && -s ${BASELINE%.*}.json ]] || { echo "no baseline (or its manifest) at $BASELINE" >&2
                                                          exit 4; }
        args+=(--baseline "$BASELINE")
    fi
    if [[ ${DISPLACEMENT:-0} == 1 ]]; then args+=(--displacement-gradient); fi
    if [[ -n ${SLURM_ARRAY_TASK_ID:-} && -n ${N_SHARDS:-} ]]; then
        args+=(--shard-index "$SLURM_ARRAY_TASK_ID" --n-shards "$N_SHARDS")
    fi
    if [[ -n ${LIMIT:-} ]]; then args+=(--limit "$LIMIT"); fi
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
    mkdir -p "$OUT_DIR"
    "${PY[@]}" -m bacpredict.engine.explain.gene_attribution "${args[@]}"
    ;;
*)
    echo "MODE=$MODE: expected baseline, node-baseline or ig" >&2; exit 2 ;;
esac
