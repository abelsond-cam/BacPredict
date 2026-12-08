#!/usr/bin/env bash
# What a CPU job on EBI Codon sees: node and allocation, job tmp, whether the profile reached the job,
# BacPredict's venv and roots, which storage it can write, and outbound network. Every check prints; the
# job fails only if the venv or AMR root is wrong. Results are written up in setup/codon/README.md.
#
#   sbatch setup/codon/cpu_env_smoke.sbatch                 # standard
#   sbatch -p datamover setup/codon/cpu_env_smoke.sbatch    # datamover nodes
#
#SBATCH --job-name=cpu-env-smoke
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/nfs/research/jlees/abelson/hpc_work/logs/%x-%j.out
#SBATCH --error=/nfs/research/jlees/abelson/hpc_work/logs/%x-%j.out
set -uo pipefail
section() { printf '\n=== %s ===\n' "$*"; }

section "profile reached the job? (inherited from the submit shell before sourcing)"
for v in SW HF_HOME BACPREDICT_AMR_ROOT SBATCH_ACCOUNT; do echo "$v=${!v:-MISSING}"; done
source "$HOME/.bashrc.d/codon_env.sh"
REPO=${REPO:-$HOME/workspace/BacPredict}

section "node and allocation"
echo "host=$(hostname) partition=$SLURM_JOB_PARTITION account=$SLURM_JOB_ACCOUNT cpus_per_task=$SLURM_CPUS_PER_TASK nproc=$(nproc)"
scontrol show job "$SLURM_JOB_ID" | grep -oE '(ReqTRES|AllocTRES)=\S+'
cg=$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup)
while [ -n "$cg" ] && [ "$cg" != / ]; do
    [ -r "/sys/fs/cgroup$cg/memory.max" ] && echo "cgroup $cg memory.max=$(cat "/sys/fs/cgroup$cg/memory.max")"
    cg=$(dirname "$cg")
done | head -3

section "job tmp (Slurm TmpFS=/slurm)"
echo "TMPDIR=${TMPDIR:-unset}"
for d in /tmp /slurm "${TMPDIR:-/tmp}"; do
    [ -d "$d" ] || { echo "$d: absent"; continue; }
    f=$(mktemp "$d/cpu_env_smoke.XXXX" 2>/dev/null) && { echo "$d: writable $(df -h --output=size,avail,target "$d" | tail -1)"; rm -f "$f"; } \
        || echo "$d: NOT writable"
done
findmnt -no SOURCE,FSTYPE -T /tmp

section "BacPredict venv and roots"
ls -l "$REPO/.venv"
"$REPO/.venv/bin/python" - <<'PY'
import os
import platform

import pandas
import pyarrow
import torch

from bacpredict.engine.config import resolve_amr_root

print(f"python {platform.python_version()} | torch {torch.__version__} | pandas {pandas.__version__} | "
      f"pyarrow {pyarrow.__version__} | torch threads {torch.get_num_threads()}")
root = resolve_amr_root()
print(f"resolve_amr_root() = {root} (exists: {root.exists()})")
assert str(root) == "/nfs/research/jlees/abelson/amr_prediction", "AMR root is not Codon's: profile not applied?"
assert os.environ.get("HF_HOME", "").startswith("/nfs/research/jlees/abelson/"), "HF_HOME not on /nfs"
print("venv + roots: OK")
PY
venv_rc=$?

section "storage: who can write where"
t=$HPC_WORK/tmp/cpu_env_smoke_$SLURM_JOB_ID
mkdir -p "$t" && echo ok > "$t/probe" && [ "$(cat "$t/probe")" = ok ] && echo "HPC_WORK ($HPC_WORK): write+read OK"
rm -rf "$t"
d=$(mktemp -d /hps/nobackup/jlees/.cpu_env_smoke.XXXX 2>/dev/null) && { echo "/hps/nobackup/jlees: writable from a job"; rmdir "$d"; } \
    || echo "/hps/nobackup/jlees: NOT writable from a job"

section "outbound HTTPS from this node"
for u in https://pypi.org https://huggingface.co https://github.com https://conda.anaconda.org; do
    echo "$u $(curl -sS -o /dev/null --max-time 15 -w '%{http_code}' "$u" 2>&1)"
done

section "result"
[ "$venv_rc" -eq 0 ] && echo "CPU SMOKE PASS" || { echo "CPU SMOKE FAIL (venv/roots)"; exit 1; }
