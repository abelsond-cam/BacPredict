# BacPredict on EBI Codon

How to run a CPU job and a GPU job on **EBI Codon** (Slurm 25.11, x86_64, A100/H200/L40S), from scripts that have
been submitted and passed. Cluster reference (login, storage tiers, quotas): `~/.claude/cluster_ebi_codon.md`.
Code moves via git (`git pull` in `~/workspace/BacPredict`), never scp.

## One-time setup (done 2026-12-08)

| what | where |
|---|---|
| profile, sourced by every login shell and job | `~/.bashrc.d/codon_env.sh` (copy in the cluster doc) |
| uv, pixi | `$SW/bin` = `/nfs/research/jlees/abelson/sw/bin` — not `/hps/software`, whose group fileset is full |
| BacPredict venv (Python 3.12.16, torch 2.10.0+cu128, transformers 4.57.6) | `$SW/venvs/bacpredict`, linked as `~/workspace/BacPredict/.venv` |
| pinned Bacformer + ESM-C snapshots | `$HF_HOME` = `/nfs/research/jlees/abelson/hpc_work/cache/hf` |
| logs | `/nfs/research/jlees/abelson/hpc_work/logs` |

To rebuild: `sbatch setup/codon/build_bacpredict_venv.sbatch`, then `sbatch setup/codon/cache_models.sbatch`.
The build takes ~1 min (uv, from the committed `uv.lock`).

## The rules Codon enforces at submission

Codon runs a submit plugin (`/etc/slurm/job_submit.lua`, readable on the login node) that rewrites or refuses
jobs. A CSD3 habit that breaks here is refused at `sbatch`, not later:

- **`-t` and `--mem` (or `--mem-per-cpu`) are mandatory**; `--mem=0` and `--exclusive` are refused.
- **Never name a GPU partition.** Any partition containing `gpu` is refused. Ask for the card with
  `--gres=gpu:<a100|h200|l40s>:N` and the plugin routes the job: `short_gpu` if `-t` ≤ 4 h, else `gpu`.
  A CSD3 header's `--partition=ampere` plus `--gres` is rerouted the same way.
- **CPU jobs:** give `-p standard` (or nothing). The plugin moves ≤ 4 h jobs to `short`, > 7 d to `long`, and ≥ 742,400 MB
  to `bigmem`; `long` and `bigmem` cannot be named. `datamover` (and a few other special partitions) are left as named.
  A CSD3 partition name (`icelake-himem`, `workq`) is refused unless the job is ≤ 4 h.
- **The account is `jlees`.** The profile exports `SBATCH_ACCOUNT=jlees`, which overrides every `#SBATCH
  --account=FLOTO-*` header; a command-line `--account` still wins, so launchers take theirs from env vars.

**Keep GPU jobs at or under 4 h.** Measured 2026-12-08 ~14:15 UTC with `sbatch --test-only`: a 20-min or 3-h A100 job
was due to start at once on `short_gpu`; the same job at 5 h or 6 h was given a start **two days later** on `gpu`.
A 5-h CPU job on `standard` was given ~9 h; under 4 h it started at once on `short`. Size array shards to fit.

## A CPU job: `cpu_env_smoke.sbatch`

```bash
sbatch setup/codon/cpu_env_smoke.sbatch                 # -> short (4 c, 8G, 15 min)
sbatch -p datamover setup/codon/cpu_env_smoke.sbatch    # datamover nodes
```

What it showed (job 49926757, `hl-codon-cn-061`, passed in 6 s):

- The profile reaches the job without sourcing (`--export=ALL` is the default); the script sources it anyway.
- Memory is enforced by cgroup at exactly `--mem` (8 GiB).
- **Job-private `/tmp`:** `TMPDIR=/tmp`, bind-mounted per job from the node's local disk (ext4, ~3.3 TB free), so
  scratch I/O can go there. `/slurm` itself is not writable.
- `resolve_amr_root()` → `/nfs/research/jlees/abelson/amr_prediction`.
- Writable: `$HPC_WORK`, and **`/hps/nobackup/jlees` from a job** (it is read-only on login nodes).
- Outbound HTTPS works from compute and datamover nodes (PyPI, Hugging Face, GitHub, conda).

## A GPU job: `gpu_env_smoke.sbatch`

```bash
sbatch setup/codon/gpu_env_smoke.sbatch                      # one A100: 12 c / 100G, a quarter of its node
sbatch --gres=gpu:h200:1 setup/codon/gpu_env_smoke.sbatch    # one H200
```

It loads Bacformer through `load_bacformer_model` (the pinned revision, **bf16 cast explicitly**, never
`dtype="auto"`) with `HF_HUB_OFFLINE=1`, and runs one forward pass on a synthetic 6,500-protein genome (~*P.
aeruginosa* size). No data is read.

| | A100 (job 49926758, `codon-gpu-006`) | H200 (job 49928432, `codon-gpu-003`) |
|---|---|---|
| card | NVIDIA A100 **80GB** PCIe | NVIDIA H200, 141 GB |
| driver | 580.178.04 | 580.178.04 |
| Bacformer load (offline) | 2.3 s | 2.0 s |
| forward, 6,500 proteins | 0.32 s, peak 0.8 GiB | 0.14 s, peak 0.9 GiB |
| job wall | 57 s | 15 s |

(The matmul TFLOP/s it prints is a sanity check, not a benchmark.)

## Writing a new job script for Codon

Start from these two. In particular:

- `#SBATCH --output/--error` must be literal paths (`/nfs/research/jlees/abelson/hpc_work/logs/%x-%j.out`): sbatch
  reads them before any shell runs. CSD3 headers naming `/rds/user/dca36/hpc-work/logs` lose their logs here; pass
  `-o/-e` on the command line for those.
- `source "$HOME/.bashrc.d/codon_env.sh"` at the top, and call `$REPO/.venv/bin/python`.
- Launchers that build their own `sbatch` line take cluster flags from `BACPREDICT_{GPU,CPU}_{ACCOUNT,PARTITION}` and
  `BACPREDICT_GPU_GRES` with CSD3 defaults (see `apps/pa/scripts/run_pa_attribution.sh`). On Codon the GPU partition
  variable is set but **empty**, which drops `--partition`.
- Print the resource line after every submission, and check `scontrol show job <id> | grep ReqTRES`.
- The training drivers (`engine/finetune/scripts/{finetune_amr_array,score_split_array}.sh`) pass `--test-only` on
  Codon as they are (account and partition are overridden), but their `#SBATCH --output` names CSD3's log directory,
  and their 32 c / 250 G ask is CSD3's whole-GPU allocation, more than half an A100 node here. Fix both before
  retraining on Codon.
