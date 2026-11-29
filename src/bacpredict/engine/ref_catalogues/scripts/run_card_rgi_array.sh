#!/usr/bin/env bash
# SLURM array: CARD RGI (engine/ref_catalogues/card_rgi.py) on CHUNK genomes of a roster per task.
#
#   ROSTER     TSV, no header, absolute path: Sample<TAB>contigs path. Task k takes rows k*CHUNK+1 … (k+1)*CHUNK;
#              a task whose slice is empty fails (the --array range does not match the roster).
#   OUT_DIR    <Sample>.rgi.txt.gz and <Sample>.rgi.run.json
#   RGI_BIN    bin/ of the engine/ref_catalogues pixi env — resolve at submit time, never in a task
#   DB         the CARD release dir: localDB/ (rgi load --local) + card_version.txt
#   CHUNK      genomes per task (default 1); EXPECT_SHA: refuse to run if the checkout has moved
#   REPO       the checkout to run (default ~/workspace/BacPredict); a detached worktree at the submitting SHA with
#              .venv symlinked to the shared env keeps a long array immune to other agents' pulls.
#
# A genome whose run.json records the same contigs, CARD release, RGI version and flags is skipped, so a rerun of
# the same indices only redoes what is missing or stale.
#SBATCH --job-name=card-rgi
#SBATCH --account=FLOTO-PROJECT-K-SL2-CPU
#SBATCH --partition=icelake-himem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/rds/user/dca36/hpc-work/logs/%x_%A_%a.out
#SBATCH --error=/rds/user/dca36/hpc-work/logs/%x_%A_%a.out
set -euo pipefail

: "${ROSTER:?}" "${OUT_DIR:?}" "${RGI_BIN:?}" "${DB:?}"
[[ $ROSTER == /* && -r $ROSTER ]] || { echo "ROSTER must be a readable absolute path: $ROSTER"; exit 4; }
REPO=${REPO:-$HOME/workspace/BacPredict}
CHUNK=${CHUNK:-1}
CPUS=${SLURM_CPUS_PER_TASK:-8}
K=${SLURM_ARRAY_TASK_ID:-0}
cd "$REPO"
# $REPO's own code, even when $REPO is a worktree whose .venv is the shared env: PYTHONPATH precedes site-packages
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
head=$(git rev-parse HEAD)
if [[ -n "${EXPECT_SHA:-}" && "$head" != "$EXPECT_SHA"* ]]; then
    echo "the checkout moved: HEAD ${head:0:7}, this array was submitted at $EXPECT_SHA"; exit 3
fi
if [[ -n "${EXPECT_SHA:-}" && -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "$PWD is at ${head:0:7} but its tracked files are modified: what would run is at no SHA"; exit 3
fi

# Node-local disk for the contigs, RGI's temporary files and the private localDB copy.
if [[ -d /local && -w /local ]]; then BASE=/local; else BASE=$HOME/rds/hpc-work/tmp; fi
WORK="$BASE/card_rgi_${SLURM_ARRAY_JOB_ID:-local}_${K}"
export TMPDIR=$WORK/tmp
mkdir -p "$WORK" "$TMPDIR" "$OUT_DIR"
trap 'rm -rf "$WORK"' EXIT

echo "[$(date -Is)] host=$(hostname) task=$K chunk=$CHUNK cpus=$CPUS repo=$REPO@${head:0:7} db=$DB"
# mapfile, not `while read < <(sed …)`: a process substitution's failure is invisible to set -e
mapfile -t rows < <(sed -n "$((K * CHUNK + 1)),$(((K + 1) * CHUNK))p" "$ROSTER")
if (( ${#rows[@]} == 0 )); then
    echo "task $K: no roster rows at CHUNK=$CHUNK — the array range does not match the roster"; exit 4
fi
fail=0
for row in "${rows[@]}"; do
    IFS=$'\t' read -r sample contigs <<<"$row"
    # --no-sync: concurrent tasks must not race to re-sync the shared venv
    if ! uv run --no-sync python -m bacpredict.engine.ref_catalogues.card_rgi run --sample "$sample" \
            --contigs "$contigs" --out-dir "$OUT_DIR" --rgi-bin "$RGI_BIN" --db "$DB" --threads "$CPUS" \
            --tmp-dir "$WORK/run"; then
        echo "FAIL $sample"; fail=$((fail + 1))
    fi
done
echo "[$(date -Is)] done, $fail failed"
[[ $fail -eq 0 ]]
