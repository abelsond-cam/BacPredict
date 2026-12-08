#!/usr/bin/env bash
# Build BacPredict's venv on EBI Codon from the committed uv.lock, and link it as $REPO/.venv.
#
# The venv lives under $SW (/nfs/research/jlees/abelson/sw): /hps/software/users/jlees is the group's full
# software_jlees fileset (D1, 2026-12-07). Task scripts call $REPO/.venv/bin/python literally, so .venv is a
# symlink to it. No `hpc` extra: RAPIDS is not needed by the PsA work. Runs as a job, not on the login node:
# the sync pulls several GB of wheels, and compute nodes reach PyPI (measured 2026-12-08).
#
#   sbatch setup/codon/build_bacpredict_venv.sbatch
#
#SBATCH --job-name=build-bacpredict-venv
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/nfs/research/jlees/abelson/hpc_work/logs/%x-%j.out
#SBATCH --error=/nfs/research/jlees/abelson/hpc_work/logs/%x-%j.out
set -euo pipefail
source "$HOME/.bashrc.d/codon_env.sh"

REPO=${REPO:-$HOME/workspace/BacPredict}
VENV=${VENV:-$SW/venvs/bacpredict}
# uv.lock resolves torch 2.10.0 (cu128) for every x86_64 Python >= 3.11, the build CSD3's env imported.
PYTHON_VERSION=${PYTHON_VERSION:-3.12}

if [ -e "$REPO/.venv" ] && [ ! -L "$REPO/.venv" ]; then
    echo "ERROR: $REPO/.venv is a real directory; refusing to replace it" >&2
    exit 1
fi
mkdir -p "$(dirname "$VENV")"
cd "$REPO"
echo "repo $(git rev-parse --short HEAD) on $(git branch --show-current); node $(hostname)"

uv python install "$PYTHON_VERSION"
UV_PROJECT_ENVIRONMENT=$VENV uv sync --frozen --python "$PYTHON_VERSION" --group test
ln -sfn "$VENV" "$REPO/.venv"

"$REPO/.venv/bin/python" - <<'PY'
import platform

import torch
import transformers

import bacformer
import bacpredict

print(f"python {platform.python_version()} | torch {torch.__version__} (cuda {torch.version.cuda}) | "
      f"transformers {transformers.__version__} | bacformer {getattr(bacformer, '__version__', '?')} | "
      f"bacpredict from {bacpredict.__file__}")
PY
echo "=== build-bacpredict-venv done: $VENV -> $REPO/.venv ==="
