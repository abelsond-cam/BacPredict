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
#
# Sizing, measured on the PsA smoke (job 42202010, icelake-himem, BLAST, -n 8): ~245 s per genome warm, plus ~2 min
# cold start per task (RGI's env is read from Lustre); CPU efficiency 11 % of 8 cores (RGI runs ~1 core whatever -n
# says) and MaxRSS 1.2 GB. Hence 2 cores and 6 GB per task.
#SBATCH --job-name=card-rgi
#SBATCH --account=FLOTO-PROJECT-K-SL2-CPU
#SBATCH --partition=icelake-himem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=/rds/user/dca36/hpc-work/logs/%x_%A_%a.out
#SBATCH --error=/rds/user/dca36/hpc-work/logs/%x_%A_%a.out
set -euo pipefail

: "${ROSTER:?}" "${OUT_DIR:?}" "${RGI_BIN:?}" "${DB:?}"
[[ $ROSTER == /* && -r $ROSTER ]] || { echo "ROSTER must be a readable absolute path: $ROSTER"; exit 4; }
REPO=${REPO:-$HOME/workspace/BacPredict}
CHUNK=${CHUNK:-1}
CPUS=${SLURM_CPUS_PER_TASK:-2}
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
# One Python process for the whole slice: RGI's env sits on Lustre, so start-up is paid once per task where possible.
# --no-sync: concurrent tasks must not race to re-sync the shared venv. Exit 4 = empty slice (range ≠ roster).
uv run --no-sync python -m bacpredict.engine.ref_catalogues.card_rgi run-roster --roster "$ROSTER" \
    --start $((K * CHUNK)) --count "$CHUNK" --out-dir "$OUT_DIR" --rgi-bin "$RGI_BIN" --db "$DB" \
    --threads "$CPUS" --tmp-dir "$WORK/run"
echo "[$(date -Is)] done"
