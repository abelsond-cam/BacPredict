#!/usr/bin/env bash
# One SLURM job of the P. aeruginosa node substitution, submitted by run_pa_node_substitution.sh,
# which exports:
#   REPO, EXPECT_SHA   the checkout this was submitted from and its SHA (refuses to run if it moved)
#   ESM, PARQ, NUNA    the two halves of ONE store, and the Nuna assignment table
#   NODE, GENE         the Nuna node to substitute, and the gene name it is used under (naming only)
#   DONOR, DONOR_GROUP the donor pool; DONOR_GROUP empty unless DONOR=group
#   MODE               A|B|C|D — names the output file, so the four pools never overwrite each other
#   COHORT, SPLIT_TABLE, GROUPS, CHECKPOINT, OUT_DIR, and optionally LIMIT
#
# Submitted from a login node, --export=ALL carries a module system's LD_LIBRARY_PATH, which can be
# built for a different CPU than the GPU node's; `import torch` then dies with an illegal instruction
# and nothing on stderr. The venv is self-contained, so the library paths are cleared, and Python
# runs with -X faulthandler so a native crash is never silent.
set -euo pipefail

: "${REPO:?}" "${EXPECT_SHA:?}" "${ESM:?}" "${PARQ:?}" "${NUNA:?}" "${NODE:?}" "${GENE:?}" "${DONOR:?}"
: "${MODE:?}" "${COHORT:?}" "${SPLIT_TABLE:?}" "${GROUPS:?}" "${CHECKPOINT:?}" "${OUT_DIR:?}"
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
echo "job:        ${SLURM_JOB_ID:-local}"
echo "checkout:   $REPO @ $EXPECT_SHA"
echo "bacpredict: $imported"
echo "store:      $ESM | $PARQ"
echo "nuna:       $NUNA"
echo "checkpoint: $CHECKPOINT"
echo "========================================================================"

mkdir -p "$OUT_DIR"
args=(--organism pa --nuna-node "$NODE" --nuna-assignments "$NUNA"
      --cohort-csv "$COHORT" --split-table "$SPLIT_TABLE" --genome-groups "$GROUPS"
      --esm-dir "$ESM" --parquet-dir "$PARQ" --checkpoint "$CHECKPOINT"
      --donor "$DONOR" --dtype fp32 --link auto
      --out "$OUT_DIR/${GENE}_${MODE}_substitution.csv")
if [[ -n ${DONOR_GROUP:-} ]]; then args+=(--donor-group "$DONOR_GROUP"); fi
if [[ -n ${LIMIT:-} ]]; then args+=(--limit "$LIMIT"); fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"${PY[@]}" -m bacpredict.engine.explain.substitute_wt_protein "${args[@]}"
