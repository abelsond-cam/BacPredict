#!/usr/bin/env bash
# One SLURM job of the per-segment LR screen (organism-agnostic), submitted by a per-organism driver.
#
# Runs `engine.segment_amr_lr.per_segment_lr` for one drug and one segment type. Every setting arrives as an
# environment variable so the driver, not this script, owns the method:
#
#   REPO, EXPECT_SHA   the checkout this was submitted from and its SHA (refuses to run if it moved)
#   SEGMENT_TYPE       coding | node | igr | upstream | unit
#   SPLIT_TABLE        the materialised <drug>_split.csv -- the one holdout authority
#   DRUG, OUT_DIR
#   EMBED_DIR          per-protein store dir (coding/node)
#   STORE_KIND         esm | bacformer | baclm
#   NUNA               (node) the Nuna assignment parquet
#   SEGMENTS           optional, space-separated: fit exactly these segment ids, overriding the band
#   MIN_PREVALENCE, MAX_PREVALENCE, AUROC_FILTER, N_FOLDS, SEED, N_JOBS, SEGMENT_BATCH_SIZE, STORE_DTYPE
#   MAX_TRAIN_GENOMES  optional: fit on a class-balanced subsample of train (default: ALL of train)
#   IMPUTE_ABSENT_ZERO optional, any non-empty value: fit every segment over the FULL read universe with a
#                      0-vector where the segment is absent, instead of on its carriers only. This is what
#                      makes segments RANKABLE: a carrier-only AUROC is computed on a different subset of
#                      the holdout for every segment, so two of them are not on the same denominator.
#
# Deliberately NOT defaulted here: the screen's statistical settings. An unset N_FOLDS or SEED would make two
# runs incomparable while both looked fine, so the driver must state them.
set -euo pipefail

: "${REPO:?}" "${EXPECT_SHA:?}" "${SEGMENT_TYPE:?}" "${SPLIT_TABLE:?}" "${DRUG:?}" "${OUT_DIR:?}"
: "${N_FOLDS:?}" "${SEED:?}"
[[ $(git -C "$REPO" rev-parse HEAD) == "$EXPECT_SHA" ]] || {
    echo "REPO=$REPO moved from $EXPECT_SHA to $(git -C "$REPO" rev-parse HEAD): refusing to run" >&2; exit 3; }
[[ -z $(git -C "$REPO" status --porcelain --untracked-files=no) ]] || {
    echo "REPO=$REPO has modified tracked files: what would run is not $EXPECT_SHA" >&2; exit 3; }
unset LD_LIBRARY_PATH LIBRARY_PATH LD_PRELOAD
if [[ -d /local && -w /local ]]; then export TMPDIR=/local; fi
export PYTHONPATH=$REPO/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=("$REPO/.venv/bin/python" -X faulthandler)
imported=$("${PY[@]}" -c 'import bacpredict, os; print(os.path.dirname(os.path.realpath(bacpredict.__file__)))')
[[ $imported == "$(realpath "$REPO/src/bacpredict")" ]] || {
    echo "bacpredict imports from $imported, not $REPO/src/bacpredict: refusing to run" >&2; exit 3; }

if [[ -n ${IMPUTE_ABSENT_ZERO:-} ]]; then ABSENT_MODE="zero-imputed over the full read universe"
else ABSENT_MODE="carrier-only (NOT rankable across segments)"; fi
echo "========================================================================"
echo "per-segment LR — type=$SEGMENT_TYPE drug=$DRUG store=${STORE_KIND:-esm} job=${SLURM_JOB_ID:-local}"
echo "checkout:   $REPO @ $EXPECT_SHA"
echo "split:      $SPLIT_TABLE"
echo "out:        $OUT_DIR"
echo "segments:   ${SEGMENTS:-<every segment in the prevalence band>}"
echo "absent:     $ABSENT_MODE"
echo "========================================================================"

args=(--segment-type "$SEGMENT_TYPE" --split-table "$SPLIT_TABLE" --drug "$DRUG" --out-dir "$OUT_DIR"
      --n-folds "$N_FOLDS" --seed "$SEED")
# `[[ -n $X ]] && args+=(…)` as a bare top-level list returns 1 when the test fails, which under
# `set -e` is a shell exit in some bash versions and not in others. A function that always returns 0
# removes the question entirely.
add_opt() { [[ -n ${2:-} ]] || return 0; args+=("$1" "$2"); }
add_opt --embed-dir "${EMBED_DIR:-}"
add_opt --store-kind "${STORE_KIND:-}"
add_opt --nuna-assignments "${NUNA:-}"
add_opt --min-prevalence "${MIN_PREVALENCE:-}"
add_opt --max-prevalence "${MAX_PREVALENCE:-}"
add_opt --auroc-filter "${AUROC_FILTER:-}"
add_opt --n-jobs "${N_JOBS:-}"
add_opt --segment-batch-size "${SEGMENT_BATCH_SIZE:-}"
add_opt --store-dtype "${STORE_DTYPE:-}"
add_opt --max-train-genomes "${MAX_TRAIN_GENOMES:-}"
if [[ -n ${IMPUTE_ABSENT_ZERO:-} ]]; then args+=(--impute-absent-zero); fi
if [[ -n ${SEGMENTS:-} ]]; then
    read -r -a seg <<<"$SEGMENTS"
    args+=(--segments "${seg[@]}")
fi

mkdir -p "$OUT_DIR"
exec "${PY[@]}" -m bacpredict.engine.segment_amr_lr.per_segment_lr "${args[@]}"
