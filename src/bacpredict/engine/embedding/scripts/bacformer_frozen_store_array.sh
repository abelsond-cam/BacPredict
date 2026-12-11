#!/usr/bin/env bash
# One SLURM task of a frozen-Bacformer per-protein store build (organism-agnostic).
#
# Runs `engine.embedding.write_frozen_bacformer_protein_store` over one contiguous shard of the work list:
# each genome's existing ESM-C `.pt` -> one forward of the never-fine-tuned complete-genomes model ->
# `<Sample>_bacformer_embeddings.pt` holding its real-protein rows in flat order. Nothing is re-embedded.
#
# Exported by the submitting driver (e.g. apps/pa/scripts/run_pa_node_linear_heads.sh):
#   REPO, EXPECT_SHA   the checkout this was submitted from and its SHA (refuses to run if it moved)
#   ESM_DIR            dir of <Sample>_esm_embeddings.pt (read-only)
#   OUT_DIR            dir for <Sample>_bacformer_embeddings.pt
#   MANIFEST_DIR       dir for this task's manifest JSON
#   DTYPE              bf16 (default) | fp32 — the forward AND the stored values
#   N_SHARDS           with an array: how many contiguous shards the work list is cut into
#   SAMPLES            optional sample list (sorted, unique); default = every ESM store in ESM_DIR
#   SAMPLES_MD5        optional md5 the list must still have
#   LIMIT              optional: take only the first N of the work list (the smoke)
#
# A task never redoes a genome another task finished (--skip-existing), and every file is written through a
# `.part` sibling, so a wall-time kill leaves nothing a resubmit would trust. Failures are recorded in the
# task manifest and the task still exits 0 — the driver's `check-store` stage is what fails on them.
#
# Submitted from a login node with --export=ALL, which on CSD3 carries spack's Intel LD_LIBRARY_PATH; on an
# AMD GPU node `import torch` then dies with an illegal instruction and nothing on stderr. The venv is
# self-contained, so the library paths are cleared and Python runs with -X faulthandler.
set -euo pipefail

: "${REPO:?}" "${EXPECT_SHA:?}" "${ESM_DIR:?}" "${OUT_DIR:?}" "${MANIFEST_DIR:?}"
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

task=${SLURM_ARRAY_TASK_ID:-0}
echo "========================================================================"
echo "frozen-Bacformer store — job=${SLURM_JOB_ID:-local} task=$task shards=${N_SHARDS:-1} dtype=${DTYPE:-bf16}"
echo "checkout:   $REPO @ $EXPECT_SHA"
echo "bacpredict: $imported"
echo "esm:        $ESM_DIR"
echo "out:        $OUT_DIR"
echo "========================================================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

mkdir -p "$OUT_DIR" "$MANIFEST_DIR"
args=(--esm-dir "$ESM_DIR" --out-dir "$OUT_DIR" --dtype "${DTYPE:-bf16}" --skip-existing
      --manifest "$MANIFEST_DIR/shard_${task}.json")
if [[ -n ${SAMPLES:-} ]]; then
    args+=(--samples-file "$SAMPLES")
    # Not `[[ … ]] && args+=(…)`: as a bare top-level list that returns 1 when the test fails, and under
    # `set -e` whether that exits the shell depends on the bash version.
    if [[ -n ${SAMPLES_MD5:-} ]]; then args+=(--samples-md5 "$SAMPLES_MD5"); fi
fi
if [[ -n ${LIMIT:-} ]]; then args+=(--limit "$LIMIT"); fi
if [[ -n ${SLURM_ARRAY_TASK_ID:-} && -n ${N_SHARDS:-} ]]; then
    args+=(--shard-index "$SLURM_ARRAY_TASK_ID" --n-shards "$N_SHARDS")
fi

"${PY[@]}" -m bacpredict.engine.embedding.write_frozen_bacformer_protein_store "${args[@]}"
