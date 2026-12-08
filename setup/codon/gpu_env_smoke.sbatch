#!/usr/bin/env bash
# One GPU on EBI Codon: what card it is, that torch reaches it in bf16, and one Bacformer forward pass
# loaded offline from $HF_HOME (run cache_models.sbatch first). No data is read: the genome is synthetic.
#
#   sbatch setup/codon/gpu_env_smoke.sbatch                            # one A100 (one quarter of its node)
#   sbatch --gres=gpu:h200:1 setup/codon/gpu_env_smoke.sbatch          # an H200 instead
#
# ⚠ No --partition. Codon's submit plugin (/etc/slurm/job_submit.lua) REFUSES any partition whose name contains
# "gpu"; asking for a GPU with --gres routes the job itself: short_gpu if -t <= 4 h, else gpu. It also refuses a
# job without -t or without --mem. 12 cores / 100G is one GPU's share of a 48-core / 460 GB A100x4 node.
#
#SBATCH --job-name=gpu-env-smoke
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=100G
#SBATCH --time=00:20:00
#SBATCH --output=/nfs/research/jlees/abelson/hpc_work/logs/%x-%j.out
#SBATCH --error=/nfs/research/jlees/abelson/hpc_work/logs/%x-%j.out
set -euo pipefail
source "$HOME/.bashrc.d/codon_env.sh"
REPO=${REPO:-$HOME/workspace/BacPredict}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # GPU jobs never fetch: weights come from $HF_HOME

echo "host=$(hostname) partition=$SLURM_JOB_PARTITION account=$SLURM_JOB_ACCOUNT CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
scontrol show job "$SLURM_JOB_ID" | grep -oE '(ReqTRES|AllocTRES)=\S+'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$REPO/.venv/bin/python" "$REPO/setup/codon/gpu_env_smoke.py" "$@"
