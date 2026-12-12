#!/usr/bin/env bash
# One SLURM job of the P. aeruginosa node substitution, submitted by run_pa_node_substitution.sh,
# which exports:
#   REPO, EXPECT_SHA   the checkout this was submitted from and its SHA (refuses to run if it moved)
#   ESM, PARQ, NUNA    the two halves of ONE store, and the Nuna assignment table
#   NODE, GENE         the Nuna node to substitute, and the gene name it is used under (naming only)
#   DONOR, DONOR_GROUP the donor pool; DONOR_GROUP empty unless DONOR=group
#   MODE               names the output file, so two donor pools never overwrite each other
#   COHORT, SPLIT_TABLE, CHECKPOINT, OUT_DIR, and optionally GROUPS and LIMIT
#
# As an ARRAY job it takes PLAN instead of NODE/GENE/DONOR/DONOR_GROUP/MODE: a plan CSV from
# apps/pa/build_node_substitution_plan.py, whose first six columns are
# task_id,node_id,label,donor,donor_group,mode and whose row with task_id = SLURM_ARRAY_TASK_ID is
# this task's. The read is positional and unquoted, which is why the writer refuses a comma in any
# of those six fields and why every one of them is checked again here before anything runs.
#
# GROUPS is optional and is RECIPIENT LABELLING ONLY — it puts each recipient's catalogue group in
# the output so the shift can be read per group. It does not define the donor unless DONOR=group.
#
# Submitted from a login node, --export=ALL carries a module system's LD_LIBRARY_PATH, which can be
# built for a different CPU than the GPU node's; `import torch` then dies with an illegal instruction
# and nothing on stderr. The venv is self-contained, so the library paths are cleared, and Python
# runs with -X faulthandler so a native crash is never silent.
set -euo pipefail

if [[ -n ${PLAN:-} ]]; then   # array mode: this task's row of the plan supplies what to substitute
    : "${SLURM_ARRAY_TASK_ID:?PLAN is an array-job input and needs SLURM_ARRAY_TASK_ID}"
    [[ -s $PLAN ]] || { echo "no plan at $PLAN" >&2; exit 3; }
    row=$(awk -F, -v id="$SLURM_ARRAY_TASK_ID" 'NR>1 && $1==id {print; exit}' "$PLAN")
    [[ -n $row ]] || { echo "no row with task_id=$SLURM_ARRAY_TASK_ID in $PLAN" >&2; exit 3; }
    IFS=, read -r _task NODE GENE DONOR DONOR_GROUP MODE _rest <<<"$row"
    [[ $NODE =~ ^[0-9]+$ ]] || { echo "plan task $SLURM_ARRAY_TASK_ID: node '$NODE' is not a node id" >&2; exit 3; }
    [[ $GENE =~ ^[0-9A-Za-z_]+$ ]] || { echo "plan task $SLURM_ARRAY_TASK_ID: label '$GENE' is not filename-safe" >&2; exit 3; }
    [[ -n $DONOR && -n $MODE ]] || { echo "plan task $SLURM_ARRAY_TASK_ID: empty donor or mode" >&2; exit 3; }
    export NODE GENE DONOR DONOR_GROUP MODE
fi

: "${REPO:?}" "${EXPECT_SHA:?}" "${ESM:?}" "${PARQ:?}" "${NUNA:?}" "${NODE:?}" "${GENE:?}" "${DONOR:?}"
: "${MODE:?}" "${COHORT:?}" "${SPLIT_TABLE:?}" "${CHECKPOINT:?}" "${OUT_DIR:?}"
[[ $(git -C "$REPO" rev-parse HEAD) == "$EXPECT_SHA" ]] || {
    echo "REPO=$REPO moved from $EXPECT_SHA to $(git -C "$REPO" rev-parse HEAD): refusing to run" >&2; exit 3; }
[[ -z $(git -C "$REPO" status --porcelain --untracked-files=no) ]] || {
    echo "REPO=$REPO has modified tracked files: what would run is not $EXPECT_SHA" >&2; exit 3; }
unset LD_LIBRARY_PATH LIBRARY_PATH LD_PRELOAD
if [[ -d /local && -w /local ]]; then export TMPDIR=/local; fi
PY=("$REPO/.venv/bin/python" -X faulthandler)
export PYTHONPATH=$REPO/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
imported=$("${PY[@]}" -c 'import bacpredict, os; print(os.path.dirname(os.path.realpath(bacpredict.__file__)))')
[[ $imported == "$(realpath "$REPO/src/bacpredict")" ]] || {
    echo "bacpredict imports from $imported, not $REPO/src/bacpredict: refusing to run" >&2; exit 3; }

echo "========================================================================"
echo "PsA substitution — $GENE (node $NODE) donor=$DONOR${DONOR_GROUP:+/$DONOR_GROUP} mode=$MODE"
echo "task:       ${SLURM_ARRAY_TASK_ID:-single}${PLAN:+ of $PLAN}"
echo "job:        ${SLURM_JOB_ID:-local}"
echo "checkout:   $REPO @ $EXPECT_SHA"
echo "bacpredict: $imported"
echo "store:      $ESM | $PARQ"
echo "nuna:       $NUNA"
echo "checkpoint: $CHECKPOINT"
echo "========================================================================"

mkdir -p "$OUT_DIR"
args=(--organism pa --nuna-node "$NODE" --nuna-assignments "$NUNA"
      --cohort-csv "$COHORT" --split-table "$SPLIT_TABLE"
      --esm-dir "$ESM" --parquet-dir "$PARQ" --checkpoint "$CHECKPOINT"
      --donor "$DONOR" --dtype fp32 --link auto
      --out "$OUT_DIR/${GENE}_${MODE}_substitution.csv")
if [[ -n ${GROUPS:-} ]]; then
    # A donor-defining group table that is missing would silently become a different donor pool.
    [[ -s $GROUPS ]] || { echo "GROUPS=$GROUPS is set but empty or missing" >&2; exit 3; }
    args+=(--genome-groups "$GROUPS")
elif [[ $DONOR == group ]]; then
    echo "DONOR=group needs GROUPS" >&2; exit 3
fi
if [[ -n ${DONOR_GROUP:-} ]]; then args+=(--donor-group "$DONOR_GROUP"); fi
if [[ -n ${LIMIT:-} ]]; then args+=(--limit "$LIMIT"); fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"${PY[@]}" -m bacpredict.engine.explain.substitute_wt_protein "${args[@]}"
