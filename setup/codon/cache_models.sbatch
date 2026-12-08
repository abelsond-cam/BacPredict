#!/usr/bin/env bash
# Cache the pinned Bacformer and ESM-C snapshots in $HF_HOME (see cache_models.py). CPU job: needs network,
# not a GPU. Run after build_bacpredict_venv.sbatch.
#
#   sbatch setup/codon/cache_models.sbatch
#
#SBATCH --job-name=cache-models
#SBATCH --partition=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/nfs/research/jlees/abelson/hpc_work/logs/%x-%j.out
#SBATCH --error=/nfs/research/jlees/abelson/hpc_work/logs/%x-%j.out
set -euo pipefail
source "$HOME/.bashrc.d/codon_env.sh"
REPO=${REPO:-$HOME/workspace/BacPredict}
"$REPO/.venv/bin/python" "$REPO/setup/codon/cache_models.py"
