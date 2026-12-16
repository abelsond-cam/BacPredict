#!/usr/bin/env bash
# SLURM GPU array: one Bacformer AMR fine-tune per array task, from a split table (finetune_amr --split-table).
#
# Organism-agnostic and driven by --export (the PsA driver is apps/pa/scripts/train_pa_models.sh). Task i trains the
# i-th drug of DRUGS on <SPLIT_DIR>/<drug>_split.csv and writes <OUT_ROOT>/<drug>/: checkpoints, results.json (the
# holdout and every extra holdout), eval_scores.npz and eval_scores_<split>.npz. One model per drug.
#   TASK            the --task label recorded in results.json: pa_ast, or a cross-species label such as pa_entero_ast
#   DRUGS           colon- or comma-separated; array index i trains DRUGS[i]. Use colons inside sbatch --export,
#                   which itself splits on commas
#   SPLIT_DIR       directory of <drug>_split.csv (engine/splits/build_amr_holdout_splits) and split_manifest.json
#   SPLIT_MANIFEST_MD5  optional: refuse to run (exit 3) if split_manifest.json's md5 is not this. The tables a pending
#                   task reads must be the ones its siblings read: a rebuilt split would make the drugs incomparable
#   EMBEDDINGS_DIR  directory of <Sample>_esm_embeddings.pt (bf16 and fp32 files may mix; the dataset upcasts)
#   OUT_ROOT        models go to <OUT_ROOT>/<drug>. A task refuses (exit 5) if <OUT_ROOT>/<drug>/results.json exists
#   RESUME          optional, set non-empty: this task is one link of a chain (a run longer than the queue's wall,
#                   submitted as several identical jobs joined by --dependency=afterany). A link whose
#                   <OUT_ROOT>/<drug>/results.json exists exits 0 (the run finished in an earlier link); otherwise
#                   it continues from the newest COMPLETE checkpoint (engine/finetune/checkpoints), or starts fresh
#                   when there is none, so link 1 and every later link are the same submission. The split and MIC
#                   tables' md5s are written to <OUT_ROOT>/<drug>/chain_inputs.md5 by the first link and a later
#                   link refuses (exit 3) if either has changed. Never run two links of one run at once
#   N_SAMPLES       optional: 10 is the Stage A/B smoke (a balanced 10 genomes, train = validate = holdout)
#   MIC_OBJECTIVE   optional: 'bce' (default, the incumbent binary loss), 'mse' or 'censored' - train on the MIC
#                   rather than on the R/S call (engine/finetune/mic_trainer). Needs MIC_DIR
#   MIC_DIR         directory of <drug>_mic_intervals.csv (engine/ast_labels/mic_intervals). Set with
#                   MIC_OBJECTIVE=bce it only restricts which cells the incumbent loss sees (the control arm)
#   MIC_CELLS       optional: 'all' (default; bare R/S calls kept as open intervals) or 'mic_only'
#   MIC_SIGMA_LR    optional: learning rate for the drug's log sigma alone (MIC_OBJECTIVE=censored)
#   MIC_SIGMA       optional: the fixed sigma in doubling dilutions; default is the assay scale
#   EXTRA_HOLDOUTS  splits scored beside the holdout (default holdout_st; set it empty for the holdout only)
#   NUNA_PARQUET    optional, with POOL_NODES: the Nuna assignment table the pool mask is built from. It must have
#                   been built on EMBEDDINGS_DIR's store - the shared flat protein index is the only thing tying a
#                   node to a row, and a mismatched store pools neighbouring genes without erroring anywhere.
#   POOL_NODES      optional: pool the genome head over only these Nuna nodes instead of every protein, as node ids
#                   ("1762 3116 2204") or the top N of a ranking ("<per_node_lr_<drug>.csv>:100"). The encoder keeps
#                   the full attention mask. apps/pa/gene_subset_prediction_methods.md.
#   EVAL_EVERY_EPOCH  optional, set non-empty: evaluate and checkpoint once per EPOCH, so PATIENCE counts epochs
#                   rather than evaluations in an EVAL_STEPS window (David, 2026-12-15: early stopping is 12
#                   epochs). EVAL_STEPS is then unused. ⚠ A CHAIN IS UNSAFE WITH THIS SET unless one epoch fits
#                   inside one link's wall: nothing is written until the epoch ends, so a link killed mid-epoch
#                   leaves no checkpoint and the next link restarts from zero, forever. Use LINKS=1 and a wall
#                   that holds the whole run (on Codon that routes to the 30-day `gpu` partition, which queues
#                   longer to start than the <=4 h `short_gpu`)
#   MODEL LR EVAL_STEPS MAX_STEPS MAX_EPOCHS PATIENCE THRESHOLD SEED   optional; defaults are the deployed TB/Kp
#                   settings. The trainer runs min(MAX_STEPS, steps_per_epoch * MAX_EPOCHS) and shapes warmup and the
#                   linear decay on that, so at cross-species scale the 100,000 default is what binds, not MAX_EPOCHS:
#                   a cohort of ~8,600 optimizer steps per epoch reaches 100,000 after 11.6 epochs, and the schedule
#                   it was given is then 11.6 epochs long rather than the 40 every single-species arm ran. Raise
#                   MAX_STEPS to steps_per_epoch * MAX_EPOCHS to keep the schedule the same length in epochs
#   PRECISION       master weights: bf16 (default, the deployed setting) or fp32 (native weights + bf16 AMP)
#   MODEL_REVISION  optional: pin the base model to this hub revision. Unpinned, a run takes whatever refs/main
#                   points at, and the complete-genomes repo's modeling_bacformer.py differs across its revisions
#   FREEZE_LAYERNORM_GAINS  optional, set non-empty: hold every backbone LayerNorm gain at its pretrained value.
#                   The arm that separates "bf16 regularises" from "bf16 is less precise" (finetune_amr)
#   NUM_WORKERS     DataLoader workers (default: the allocation, SLURM_CPUS_PER_TASK)
#   REPO            the checkout to run: a detached worktree at the submitting SHA, .venv symlinked to the shared
#                   env (default ~/workspace/BacPredict); its src/ goes first on PYTHONPATH
#   EXPECT_SHA      optional: refuse to run (exit 3) if REPO's HEAD is not it
#   LOG_ROOT        the per-task working directory's parent (default /rds/user/dca36/hpc-work/logs)
#
# Precision is bf16 master weights (CLAUDE.md §0.2; never dtype="auto"). The wall is 35 h: a ~2,500-genome drug runs
# ~16 min per epoch at ~3 s per step (batch 1 × grad-accum 8), so the 40-epoch cap is ~11 h of training plus the
# validation passes; the QOS gpu1 cap of FLOTO-SL2-GPU is 36 h. A killed run resumes with
# --resume-from-checkpoint <OUT_ROOT>/<drug>/checkpoint-<step> (finetune_amr), not by resubmitting this array ---
# unless it was submitted with RESUME=1, which does exactly that for a chain of links.
# On Codon every #SBATCH resource line below is overridden on the command line (--gres=gpu:a100:1, cores, --mem,
# -t <= 4 h, -o/-e) and LOG_ROOT is set: setup/codon/README.md.
#
#   sbatch --array=0-9 --export=ALL,TASK=pa_ast,DRUGS=ciprofloxacin:ceftazidime:...,SPLIT_DIR=$P/splits,EMBEDDINGS_DIR=$AMR/processed/esm,\
#   OUT_ROOT=$P/models,REPO=$WT,EXPECT_SHA=$(git -C $WT rev-parse HEAD) src/bacpredict/engine/finetune/scripts/finetune_amr_array.sh
#SBATCH --job-name=finetune-amr
#SBATCH --account=FLOTO-SL2-GPU
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=250G
#SBATCH --time=35:00:00
#SBATCH --output=/rds/user/dca36/hpc-work/logs/%x_%A_%a.out
#SBATCH --error=/rds/user/dca36/hpc-work/logs/%x_%A_%a.err
set -euo pipefail

# The job inherits the submitting shell's environment (sbatch --export=ALL). A cclake login node loads spack modules
# whose LD_LIBRARY_PATH points at cascadelake-built libraries; on ampere's AMD CPUs `import torch` then dies with
# "Fatal Python error: Illegal instruction", exit 1, and nothing on stderr unless -X faulthandler is on (jobs 41520932,
# 41525227; engine/embedding/scripts/esm_embeddings_array.sh). The uv env is self-contained: drop the loader paths.
unset LD_LIBRARY_PATH LIBRARY_PATH LD_PRELOAD

# bash writes EVERY here-string and here-document to $TMPDIR, so a full /tmp does not fail a step — it kills the job
# in seconds, before any of this script runs, with "cannot create temp file for here-document". CSD3 icelake nodes
# were found with a full /tmp on 2026-11-22 (cpu-q-116/72/243/531/546/577/578), which failed v2 CheckM2 tasks in 3 s.
# This script uses here-strings below, so it is exposed. A node-local disk is also faster and nobody else's.
if [[ -d /local && -w /local ]]; then export TMPDIR=/local; fi

: "${TASK:?}" "${DRUGS:?one per array index}" "${SPLIT_DIR:?}" "${EMBEDDINGS_DIR:?}" "${OUT_ROOT:?}"
REPO=${REPO:-$HOME/workspace/BacPredict}
export PYTHONUNBUFFERED=1 TRANSFORMERS_VERBOSITY=info
# $REPO's own code, even when $REPO is a worktree whose .venv is the shared env (its editable install points at the
# main checkout): PYTHONPATH precedes site-packages
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
head=$(git -C "$REPO" rev-parse HEAD)
if [[ -n "${EXPECT_SHA:-}" && "$head" != "$EXPECT_SHA"* ]]; then
    echo "the checkout moved: HEAD ${head:0:7}, this array was submitted at $EXPECT_SHA"; exit 3
fi
# HEAD alone does not pin the CODE: editing a file in the pinned worktree leaves HEAD untouched, so a task would run
# something that is at no SHA at all while reporting the submitted one. A pending array is a standing invitation to
# "just patch the worktree" — refuse it, so the only way to change what runs is to resubmit.
if [[ -n "${EXPECT_SHA:-}" ]]; then
    # tracked files only: the worktree legitimately carries an untracked .venv symlink to the shared env
    dirty=$(git -C "$REPO" status --porcelain --untracked-files=no)
    if [[ -n "$dirty" ]]; then
        echo "$REPO is at $EXPECT_SHA but its working tree is modified, so what would run is at no SHA:"
        echo "$dirty" | head -20; exit 3
    fi
fi
if [[ -n "${SPLIT_MANIFEST_MD5:-}" ]]; then
    now=$(md5sum < "$SPLIT_DIR/split_manifest.json" | cut -d' ' -f1)
    [[ $now == "$SPLIT_MANIFEST_MD5" ]] || {
        echo "split tables rebuilt since submit: split_manifest.json md5 $now, submitted with $SPLIT_MANIFEST_MD5"; exit 3; }
fi

IFS=,: read -r -a drugs <<<"$DRUGS"
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
(( TASK_ID < ${#drugs[@]} )) || { echo "array index $TASK_ID has no drug in DRUGS=$DRUGS"; exit 1; }
drug=${drugs[$TASK_ID]}
table=$SPLIT_DIR/${drug}_split.csv
[[ -s $table ]] || { echo "no split table $table"; exit 4; }
out=$OUT_ROOT/$drug
if [[ -n ${RESUME:-} && -e $out/results.json ]]; then
    echo "$out/results.json exists: the run finished in an earlier link, nothing to resume"; exit 0
fi
[[ ! -e $out/results.json ]] || { echo "$out/results.json exists: move the old run aside first"; exit 5; }
# A partially-populated embedding store is the dangerous case: a missing .pt does not fail at submit, it fails
# hours in. Opt-in (one stat per genome, ~1.5 ms warm) because the stores are normally complete; set it when the
# store was just restored or rebuilt. The TB store was moved to RDV on 2026-11-02 and restored from a login node.
if [[ -n "${REQUIRE_ALL_EMBEDDINGS:-}" ]]; then
    # ONE readdir plus an in-memory join -- never one stat per genome. The per-genome form cost 21m54s of a
    # GPU allocation to check 35,635 samples (job 42098950, 2026-11-28): a cold metadata lookup is ~28 ms, so
    # the stats, not the training, were the job. A listing is a single metadata op (~150 ms at 88k entries).
    # Existence is enough: generate_embeddings writes atomically, so a file that is there is a whole one.
    n_missing=$(
        { ls -U "$EMBEDDINGS_DIR" 2>/dev/null; echo "--END-OF-LISTING--"; awk -F, 'NR>1{print $1}' "$table"; } |
        awk -v err=/dev/stderr '
            $0 == "--END-OF-LISTING--" { want = 1; next }
            want == 0 { if (sub(/_esm_embeddings\.pt$/, "")) have[$0] = 1; next }
            !($0 in have) { n++; if (n <= 3) print "missing embedding: " $0 > err }
            END { print n + 0 }'
    )
    (( n_missing == 0 )) || {
        echo "$n_missing of $table's genomes have no .pt in $EMBEDDINGS_DIR — refusing to train a different cohort"
        exit 6; }
fi
workers=${NUM_WORKERS:-${SLURM_CPUS_PER_TASK:-8}}
# the MIC interval table is per drug, like the split table, and must exist before the GPU is held for hours
mic_table=
if [[ -n ${MIC_DIR:-} ]]; then
    mic_table=$MIC_DIR/${drug}_mic_intervals.csv
    [[ -s $mic_table ]] || { echo "no MIC interval table $mic_table"; exit 4; }
fi
# extra holdouts: unset → holdout_st; set but empty → none (the flag with no value)
read -r -a extra <<<"${EXTRA_HOLDOUTS-holdout_st}"

# finetune_amr writes nothing to its working directory that should live in the repo: run from a logs dir
RUN_DIR=${LOG_ROOT:-/rds/user/dca36/hpc-work/logs}/finetune_amr_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${TASK_ID}
mkdir -p "$RUN_DIR" "$OUT_ROOT"
cd "$RUN_DIR"

# A chain link: pin what the run reads, then find where the link before it stopped. A link re-reads the split
# table from disk, so a table rebuilt between links would move the holdout under a model that is already training.
resume=
if [[ -n ${RESUME:-} ]]; then
    pin="split=$(md5sum < "$table" | cut -d' ' -f1) mic=${mic_table:+$(md5sum < "$mic_table" | cut -d' ' -f1)}"
    mkdir -p "$out"
    if [[ -e $out/chain_inputs.md5 ]]; then
        [[ "$(cat "$out/chain_inputs.md5")" == "$pin" ]] || {
            echo "the tables changed since this run's first link: now '$pin', then '$(cat "$out/chain_inputs.md5")'"; exit 3; }
    else
        echo "$pin" > "$out/chain_inputs.md5"
    fi
    resume=$(uv run --project "$REPO" --no-sync python -c '
import logging, sys
from bacpredict.engine.finetune.checkpoints import pick_resume_checkpoint
logging.basicConfig(level=logging.INFO, stream=sys.stderr)
print(pick_resume_checkpoint(sys.argv[1]) or "")' "$out")
    echo "chain link: ${resume:+resuming from $resume}${resume:-no complete checkpoint in $out, starting fresh}"
fi
echo "[$(date -Is)] host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-none} task=$TASK drug=$drug table=$table" \
     "md5=$(md5sum < "$table" | cut -d' ' -f1) out=$out workers=$workers repo=$REPO@${head:0:7}" \
     "${N_SAMPLES:+n_samples=$N_SAMPLES} extra_holdouts=${extra[*]+${extra[*]}}" \
     "${MIC_DIR:+mic_objective=${MIC_OBJECTIVE:-bce} cells=${MIC_CELLS:-all} mic_md5=$(md5sum < "$mic_table" | cut -d' ' -f1)}"
nvidia-smi -L || true

uv run --project "$REPO" --no-sync python -X faulthandler -m bacpredict.engine.finetune.finetune_amr \
    --task "$TASK" --drug "$drug" --split-table "$table" --embeddings-dir "$EMBEDDINGS_DIR" --output-dir "$out" \
    --model-name-or-path "${MODEL:-macwiatrak/bacformer-large-masked-complete-genomes}" \
    --precision "${PRECISION:-bf16}" ${MODEL_REVISION:+--model-revision "$MODEL_REVISION"} \
    ${FREEZE_LAYERNORM_GAINS:+--freeze-layernorm-gains} \
    --lr "${LR:-0.00015}" --batch-size 1 --grad-accumulation-steps 8 --warmup-proportion 0.1 \
    --eval-steps "${EVAL_STEPS:-250}" --max-steps "${MAX_STEPS:-100000}" --max-epochs "${MAX_EPOCHS:-40}" \
    ${EVAL_EVERY_EPOCH:+--eval-every-epoch} \
    --early-stopping-patience "${PATIENCE:-15}" --early-stopping-threshold "${THRESHOLD:-0.005}" \
    --seed "${SEED:-1}" --num-workers "$workers" ${N_SAMPLES:+--n-samples "$N_SAMPLES"} \
    ${MIC_OBJECTIVE:+--mic-objective "$MIC_OBJECTIVE"} ${MIC_DIR:+--mic-table "$mic_table"} \
    ${MIC_CELLS:+--mic-cells "$MIC_CELLS"} ${MIC_SIGMA_LR:+--mic-sigma-lr "$MIC_SIGMA_LR"} \
    ${MIC_SIGMA:+--mic-sigma "$MIC_SIGMA"} ${resume:+--resume-from-checkpoint "$resume"} \
    ${NUNA_PARQUET:+--nuna-parquet "$NUNA_PARQUET"} ${POOL_NODES:+--pool-nodes "$POOL_NODES"} \
    --extra-holdouts ${extra[@]+"${extra[@]}"}
echo "[$(date -Is)] done"
