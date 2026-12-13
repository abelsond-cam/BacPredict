#!/usr/bin/env bash
# SLURM array: Bakta 1.9.4 (engine/genomes/bakta.py) on CHUNK genomes of a roster per task.
#
#   ROSTER     TSV, no header, absolute path: Sample<TAB>contigs path. Task k takes rows k*CHUNK+1 … (k+1)*CHUNK;
#              a task whose slice is empty fails (the --array range does not match the roster).
#   OUT_DIR    <Sample>.bakta.<ext>.gz (KEEP, '+'-joined so sbatch --export can carry it; default
#              gff3+faa+json+txt), the log, and <Sample>.bakta.run.json
#   TOOLS_BIN  bin/ of the engine/genomes `bakta` pixi env — resolve at submit time, never in a task
#   DB         Bakta database v5.1 full ($ROOT/raw/bakta_db/v5.1_full)
#   CHUNK      genomes per task (default 1); EXPECT_SHA: refuse to run if the shared checkout has moved
#   REPO       the checkout to run (default ~/workspace/BacPredict). For a long array, a detached worktree at the
#              submitting SHA with .venv symlinked to the shared env: other agents' pulls then cannot stop it.
#   BAKTA_TMP_BASE  where Bakta's per-task work directory goes, for a cluster without CSD3's /local. Required on
#              Codon; the header's account, partition and --output are overridden on the sbatch command line there.
#
# A genome whose finished run used the same contigs, tool env, flags and database (its run.json) is skipped, so
# a rerun of the same indices only redoes what is missing or stale. Sizing (icelake-himem, 6,760 MB per core):
# 10 cores and 64 GB per task; nuna measured 543 s per Klebsiella genome at 8 threads on this release and database.
#SBATCH --job-name=bakta
#SBATCH --account=FLOTO-PROJECT-K-SL2-CPU
#SBATCH --partition=icelake-himem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/rds/user/dca36/hpc-work/logs/%x_%A_%a.out
#SBATCH --error=/rds/user/dca36/hpc-work/logs/%x_%A_%a.out
set -euo pipefail

: "${ROSTER:?}" "${OUT_DIR:?}" "${TOOLS_BIN:?}" "${DB:?}"
[[ $ROSTER == /* && -r $ROSTER ]] || { echo "ROSTER must be a readable absolute path: $ROSTER"; exit 4; }
REPO=${REPO:-$HOME/workspace/BacPredict}
CHUNK=${CHUNK:-1}
CPUS=${SLURM_CPUS_PER_TASK:-10}
K=${SLURM_ARRAY_TASK_ID:-0}
cd "$REPO"
# $REPO's own code, even when $REPO is a worktree whose .venv is the shared env (its editable install points at the
# main checkout): PYTHONPATH precedes site-packages
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
head=$(git rev-parse HEAD)
if [[ -n "${EXPECT_SHA:-}" && "$head" != "$EXPECT_SHA"* ]]; then
    echo "the shared checkout moved: HEAD ${head:0:7}, this array was submitted at $EXPECT_SHA"; exit 3
fi
# HEAD alone does not pin the code: a modified tracked file leaves HEAD unchanged, so the task would run code at no SHA
# while reporting the submitted one (d75e0d7). Tracked files only: a pinned worktree carries an untracked .venv symlink.
if [[ -n "${EXPECT_SHA:-}" && -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "$PWD is at ${head:0:7} but its tracked files are modified: what would run is at no SHA"; exit 3
fi

# Node-local disk for Bakta's temporary files. BAKTA_TMP_BASE first, so a cluster without CSD3's /local names its
# own scratch: on Codon neither /local nor ~/rds exists, and the CSD3 fallback would create run output under $HOME,
# whose quota is small and which must hold code and dotfiles only.
if [[ -n ${BAKTA_TMP_BASE:-} ]]; then BASE=$BAKTA_TMP_BASE
elif [[ -d /local && -w /local ]]; then BASE=/local
else BASE=$HOME/rds/hpc-work/tmp; fi
[[ -d $BASE && -w $BASE ]] || { echo "temp base $BASE is not a writable directory — set BAKTA_TMP_BASE"; exit 4; }
WORK="$BASE/bakta_${SLURM_ARRAY_JOB_ID:-local}_${K}"
mkdir -p "$WORK" "$OUT_DIR"
trap 'rm -rf "$WORK"' EXIT

echo "[$(date -Is)] host=$(hostname) task=$K chunk=$CHUNK cpus=$CPUS repo=$REPO@${head:0:7} db=$DB"
# mapfile, not `while read < <(sed …)`: a process substitution's failure is invisible to set -e, and read drops a
# final line with no newline
mapfile -t rows < <(sed -n "$((K * CHUNK + 1)),$(((K + 1) * CHUNK))p" "$ROSTER")
if (( ${#rows[@]} == 0 )); then
    echo "task $K: no roster rows at CHUNK=$CHUNK — the array range does not match the roster"; exit 4
fi
fail=0
for row in "${rows[@]}"; do
    IFS=$'\t' read -r sample contigs <<<"$row"
    # --no-sync: concurrent tasks must not race to re-sync the shared venv
    if ! uv run --no-sync python -m bacpredict.engine.genomes.bakta run --contigs "$contigs" --sample "$sample" \
            --out-dir "$OUT_DIR" --tools-bin "$TOOLS_BIN" --db "$DB" --threads "$CPUS" --tmp-dir "$WORK" \
            --keep "${KEEP:-gff3+faa+json+txt}" --skip-existing; then
        echo "FAIL $sample"; fail=$((fail + 1))
    fi
done
echo "[$(date -Is)] done, $fail failed"
[[ $fail -eq 0 ]]
