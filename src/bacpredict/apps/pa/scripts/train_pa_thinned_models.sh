#!/usr/bin/env bash
# PsA fine-tunes on the CPM-THINNED cohort (David, 2026-12-12; PROJECT_STATE §3.11). Train and validate keep one
# genome per call-constrained cluster (engine/splits/thin_population_by_cpm: sketchlib, prune); the holdout is the
# unthinned comparator's, untouched, with its thinned subset (test_thinned) flagged. One stage at a time, from a
# Codon login node, FROM A DETACHED WORKTREE AT THE SHA TO RUN with BacPredict's venv linked as .venv:
#
#   bash src/bacpredict/apps/pa/scripts/train_pa_thinned_models.sh splits        # thinned tables, all ten drugs, each k
#   bash .../train_pa_thinned_models.sh pool           # COHORT=pseudomonadales_enterobacterales only: its source tables
#   bash .../train_pa_thinned_models.sh filter         # ...only: drop rows whose genome can never be embedded
#   bash .../train_pa_thinned_models.sh intervals      # ...only: MIC interval tables, three sources concatenated
#   bash .../train_pa_thinned_models.sh check-splits   # what the trainer will read, and the pairing with the source
#   bash .../train_pa_thinned_models.sh smoke          # Stage A as a TWO-LINK chain, each model type
#   bash .../train_pa_thinned_models.sh overfit        # Stage B, and proof that link 2 resumed
#   bash .../train_pa_thinned_models.sh submit         # Stage C: one chain of 4-hour links per drug x model type x k
#   bash .../train_pa_thinned_models.sh status         # per run: finished, newest checkpoint, live jobs
#   bash .../train_pa_thinned_models.sh collect        # model x subset read-out (engine/finetune/score_thinned_holdout)
#
# COHORT picks the arm (default psaonly):
#   psaonly          source cross_species_psaonly_v2/splits (arm 0's random folds). Comparators, already trained on
#                    the same holdout and NOT re-run: cross_species_psaonly_v2/models (binary) and
#                    psaonly_mic/models/censored_interval (MIC interval).
#   pseudomonadales  source pseudomonadales_random_holdout/splits: the same PsA rows plus Acinetobacter, train-only.
#                    Each species is thinned by its own list. Comparator: the unthinned MIC models there. There is
#                    no unthinned binary Pseudomonadales model.
#   pseudomonadales_enterobacterales
#                    PsA + Acinetobacter + the five Enterobacterales units (salmonella, ecoli_shigella, kpsc,
#                    enterobacter, entero_minor), every species but PsA train-only. Its source tables do not exist
#                    until `pool` builds them (engine/splits/build_amr_holdout_splits, PsA pinned from and asserted
#                    against cross_species_cabbage_v2/splits_all10, i.e. arm 0's rows). `splits` then writes, for
#                    the drugs in ONLY (default the four attribution drugs):
#                      unthinned_balanced/splits        THE NULL: the source, every other species balanced to PsA's
#                                                       train resistance rate (engine/splits/
#                                                       balance_species_to_reference_rate; David, 2026-11-25)
#                      sketchlib_prune_k<k>/splits      thinned (each species by its own list), THEN balanced to
#                                                       thinned-PsA's rate (David, 2026-12-12: thin, then balance)
#                    ⚠ A genome with no assembly to sketch (reads-built, portal-only) has no cluster and is
#                    dropped from the thinned arms; the null keeps it. Training this cohort needs the other
#                    species' embeddings and MIC interval tables, which are not on Codon (check-splits says so).
#
# TWO MODEL TYPES, EACH WITH ITS COMPARATOR'S OWN RECIPE (read from the comparators' results.json, 2026-12-12):
#   binary   BCE on the R/S call. Evaluate every half epoch, patience 30 (= 15 epochs), 40-epoch schedule. Half an
#            epoch and the schedule length are in optimizer steps, so both are recomputed here from the THINNED
#            train size (steps/epoch = ceil(n_train / 8)), exactly as the comparator's driver did from its own.
#   mic      censored_interval: --mic-objective censored --mic-cells all at the default sigma, evaluate every 250
#            steps, patience 15. ⚠ That rule is in steps with no epoch term, so on a thinned (smaller) train set
#            the same 3,750-step patience window spans more epochs (meropenem k 4: ~10 against the comparator's
#            ~6). Kept verbatim; recorded in PROJECT_STATE §3.11 as an assumption David may overrule.
# Both: lr 1.5e-4, bf16, seed 1, batch 1 x accumulation 8, base model pinned to the comparators' revision.
#
# STOPPING picks between those two rules and the one rule (default: comparator for psaonly, epoch12 for the two
# cross-species cohorts):
#   comparator  each model type's own step-based rule above. What arm i (psaonly) was trained under, so its
#               recorded read-out stays reproducible.
#   epoch12     evaluate and checkpoint once an EPOCH, patience 12 epochs, 40-epoch schedule, both model types
#               (David, 2026-12-15: "the early stopping should be 12 epochs. Long."). The comparators' rules are
#               both step windows, so the same window is a different number of epochs on every cohort -- a
#               different training length, not a different dataset. One rule is what makes the arms comparable.
#               ⚠ A CHAIN NEEDS A LINK THAT HOLDS A WHOLE EPOCH. Nothing is written until an epoch ends, so a
#               link killed mid-epoch leaves no checkpoint and the next link starts from zero. `submit` computes
#               each run's hours per epoch at the measured 4.101 s/step and refuses a chain whose LINK_TIME is
#               not at least 1.25x that. Arm iii's longest epoch is ciprofloxacin's null at ~11.6 h, so
#               LINKS=4 LINK_TIME=24:00:00 chains every one of its runs safely and a crash costs one epoch, not
#               the run. On Codon a wall over 4 h routes to the 30-day `gpu` partition, which starts later than
#               `short_gpu` but runs long; LINKS=1 with a wall holding the whole run also works and queues once.
#
# BAND picks which balanced tables the two CROSS-SPECIES cohorts train on (default odds_band2; psaonly has one
# species and is never balanced):
#   odds_band2  THE TABLES OF RECORD. Every species left alone while its resistance ODDS are within [o/2, o*2] of
#               PsA's, and one outside thinned only to the nearer edge; then filtered to genomes that have a
#               protein parquet (PROJECT_STATE §3.11; David, 2026-12-15).
#   balanced    the superseded strict rule (every species at PsA's exact rate), kept for reproducing older sizes.
#
# CHAINS, NOT ONE LONG JOB. Codon starts a GPU job of <= 4 h at once and makes a longer one wait about two days
# (setup/codon/README.md), so each run is LINKS identical 4-hour jobs joined by --dependency=afterany, each resuming
# from the newest complete checkpoint (finetune_amr_array.sh RESUME=1; the trainer restores the optimizer, the
# schedule and the early-stopping counter). A link that finds results.json exits at once. `submit` refuses a run
# that already has a queued or running job, matched on the submission's own --export (OUT_ROOT and DRUGS), and it
# submits each job exactly once: never wrap this script in a retry.
#
# ⚠ THE ACCOUNT HOLDS AT MOST 16 GPUs, 205 CORES AND 2,400 G ACROSS ALL ITS RUNNING GPU JOBS (QOS gpu_queues,
# MaxTRESPerAccount; read 2026-12-12). Every chain here competes with every other GPU job of the account, so the
# ask per link is kept lean (TRAIN_CORES, TRAIN_MEM) and a pending link's reason is usually MaxGRESPerAccount.
#
# Settings: COHORT, KS ("4 6"), MODEL_TYPES ("binary mic"), ONLY (comma-separated drugs for smoke/submit/status/
# collect; default the four attribution drugs), LINKS (4), LINK_TIME (04:00:00), TRAIN_CORES (8), TRAIN_MEM (64G),
# SMOKE_DRUG, SMOKE_K, SMOKE_LINK1_TIME, OVERWRITE=1 (let `splits` replace tables whose content differs: every
# model trained on the old tables is then invalid).
# TRAIN_SEED (1): the training seed. Another value trains the same run again beside the first, in <arm>_seed<N>.
set -euo pipefail

# What the array reads from the environment (sbatch --export=ALL) must come from this driver, not a stale login shell
unset N_SAMPLES MODEL LR EVAL_STEPS MAX_STEPS MAX_EPOCHS PATIENCE THRESHOLD SEED NUM_WORKERS EXTRA_HOLDOUTS \
      TASK DRUGS SPLIT_DIR SPLIT_MANIFEST_MD5 EMBEDDINGS_DIR OUT_ROOT REPO EXPECT_SHA RESUME MODEL_REVISION \
      MIC_OBJECTIVE MIC_DIR MIC_CELLS MIC_SIGMA MIC_SIGMA_LR PRECISION FREEZE_LAYERNORM_GAINS \
      REQUIRE_ALL_EMBEDDINGS EVAL_EVERY_EPOCH

ROOT=${BACPREDICT_AMR_ROOT:?the AMR root (Codon profile: BACPREDICT_AMR_ROOT)}
LOGS=${BACPREDICT_LOGS:?the logs root (Codon profile: BACPREDICT_LOGS)}
HERE=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
PY="$HERE/.venv/bin/python"
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
P=$ROOT/processed
# The gene-subset arm reads esm_with_pseudogenes, the store Nuna's flat index is defined on; every other arm
# reads $P/esm. Overridable rather than forked so the two share one chain, one resume rule and one set of guards.
ESM=${PA_TRAIN_ESM:-$P/esm}
ARRAY=src/bacpredict/engine/finetune/scripts/finetune_amr_array.sh
# the comparators' base model, pinned: an unpinned load takes whatever refs/main points at on the day
MODEL_REVISION=84f85c37a05e55559142b842c1569e265183b554

COHORT=${COHORT:-psaonly}
PSA_THIN=$P/psa_genome_neighbours
T=$P/thinned_random_holdout/$COHORT
ENTERO_UNITS=(salmonella ecoli_shigella kpsc enterobacter entero_minor)
OTHER_SPECIES=()   # the train-only species of the cohort, each thinned by <species>_genome_neighbours' lists
DRUGS_ALL=(amikacin cefepime ceftazidime ciprofloxacin meropenem tobramycin imipenem levofloxacin
           piperacillin-tazobactam aztreonam)
DRUGS=(ciprofloxacin ceftazidime meropenem tobramycin)
if [[ -n ${ONLY:-} ]]; then IFS=, read -r -a DRUGS <<<"$ONLY"; fi
SPLIT_DRUGS=("${DRUGS_ALL[@]}")   # the drugs `splits` writes tables for
case $COHORT in
psaonly)
    SOURCE=$P/cross_species_psaonly_v2/splits
    INTERVALS=$P/psaonly_mic/intervals
    BASE_binary=$P/cross_species_psaonly_v2/models
    BASE_mic=$P/psaonly_mic/models/censored_interval ;;
pseudomonadales)
    SOURCE=$P/pseudomonadales_random_holdout/splits
    INTERVALS=$P/pseudomonadales_random_holdout/intervals
    OTHER_SPECIES=(acinetobacter)
    # BANDED, like arm iii (David, 2026-12-16). As built this arm was never balanced at all, and Acinetobacter sits
    # far from PsA's rate (meropenem 77.6 %R against 43.5): its species-only AUROC was 0.621-0.683, past the 0.66
    # David set when he rejected the band of 3. NO `filter` stage here -- every genome of this cohort was sketched
    # and clustered, and `check-splits` is what proves none of the kept ones lacks an embedding.
    BAND=${BAND:-odds_band2}
    SPLIT_SUFFIX=_${BAND}
    BALANCE=1
    STOPPING=${STOPPING:-epoch12}
    BASE_binary=
    BASE_mic=$P/pseudomonadales_random_holdout/models/censored_interval ;;
pseudomonadales_enterobacterales)
    POOL_OUT=$P/pseudomonadales_enterobacterales_random_holdout/splits            # `pool` writes this
    SOURCE=$P/pseudomonadales_enterobacterales_random_holdout/splits_embeddable   # `filter` writes this
    INTERVALS=$P/pseudomonadales_enterobacterales_random_holdout/intervals
    OTHER_SPECIES=(acinetobacter "${ENTERO_UNITS[@]}")
    SPLIT_DRUGS=("${DRUGS[@]}")   # the other species are thinned for these drugs only
    # THE TABLES OF RECORD (PROJECT_STATE §3.11, David 2026-12-15): odds band 2, and filtered to genomes that have
    # a protein parquet. BAND=balanced gives the superseded strict tables; both were built from the same sources.
    BAND=${BAND:-odds_band2}
    SPLIT_SUFFIX=_${BAND}_embeddable
    NULL_SPLITS=$T/unthinned_${BAND}_embeddable/splits
    BALANCE=1
    STOPPING=${STOPPING:-epoch12}
    BASE_binary=$T/unthinned_${BAND}_embeddable/models/binary
    BASE_mic=$T/unthinned_${BAND}_embeddable/models/censored_interval ;;
*) echo "unknown COHORT $COHORT (psaonly, pseudomonadales, pseudomonadales_enterobacterales)"; exit 2 ;;
esac
SPLIT_SUFFIX=${SPLIT_SUFFIX:-}
# BAND names the directory AND the balancer's rule; they must not drift apart. `balanced` is the strict
# 2026-11-25 rule (every species at the reference's exact rate), which is --odds-band 1, the module's default.
case ${BAND:-balanced} in
odds_band2) BAND_ARGS=(--odds-band 2) ;;
balanced)   BAND_ARGS=() ;;
*) echo "unknown BAND ${BAND} (odds_band2, balanced)"; exit 2 ;;
esac
# ⚠ SEED 0, not 1. Balancing drops genomes at random from the class a species holds in excess, so the seed picks
# WHICH ones; the sizes and rates are the same at any seed. Every balanced table of record was written at seed 0 by
# the band_sizing scripts (`split_manifest.json` says so for all four `*_embeddable` directories), and this driver's
# hard-coded 1 silently produced a different draw of the same size -- 7,093 of arm iii ciprofloxacin's 45,902 train
# genomes swapped for others. Matching the record matters more than the value: the arms must be drawn alike.
BALANCE_SEED=${BALANCE_SEED:-0}
# comparator: each model type's own step-based rule, read from its results.json -- what arm i was trained under.
# epoch12: evaluate once an epoch, patience 12 epochs, 40-epoch schedule (David, 2026-12-15). One rule for both
# model types and every cohort size, which is what makes arms comparable.
STOPPING=${STOPPING:-comparator}
read -r -a K_LIST <<<"${KS:-4 6}"
read -r -a TYPES <<<"${MODEL_TYPES:-binary mic}"
LINKS=${LINKS:-4}
LINK_TIME=${LINK_TIME:-04:00:00}
CORES=${TRAIN_CORES:-8}
MEM=${TRAIN_MEM:-64G}
SMOKE_DRUG=${SMOKE_DRUG:-meropenem}
SMOKE_K=${SMOKE_K:-4}

# A REPEAT AT ANOTHER SEED IS A DIFFERENT RUN, so the seed is part of the path too. Every run of record was trained
# at seed 1, and TRAIN_SEED=1 (the default) leaves every path and every export exactly as it was: the suffix and
# the SEED export appear only for another seed. Without the suffix a second seed would find the first's
# results.json and be skipped as already done -- or, with it removed, be written over it.
TRAIN_SEED=${TRAIN_SEED:-1}
[[ $TRAIN_SEED =~ ^[1-9][0-9]*$ ]] || { echo "TRAIN_SEED must be a positive integer, got '$TRAIN_SEED'" >&2; exit 2; }
SEED_SUFFIX=; [[ $TRAIN_SEED == 1 ]] || SEED_SUFFIX=_seed$TRAIN_SEED
arm_dir() {  # the models directory name of a model type
    # Which genes the head pools is part of what defines a run, exactly as the stopping rule is (below), so it is
    # part of the path: without POOL_ARM a gene-subset run would be written over the whole-genome comparator it is
    # meant to be measured against. Set by apps/pa/scripts/train_pa_gene_subset_models.sh; empty everywhere else.
    case $1 in
    binary) echo "binary${POOL_ARM:+_$POOL_ARM}$SEED_SUFFIX" ;;
    mic)    echo "censored_interval${POOL_ARM:+_$POOL_ARM}$SEED_SUFFIX" ;;
    *) echo "unknown model type $1" >&2; exit 2 ;;
    esac
}
splits_of() { echo "$T/sketchlib_prune_k$1/splits$SPLIT_SUFFIX"; }
# ⚠ THE STOPPING RULE IS PART OF WHAT DEFINES A RUN, so it is part of the path. Without this, arm i's 12-epoch
# runs would be written over its Phase 1c models, which were trained under the comparator's step-window rule and
# whose read-out is already recorded. The comparators themselves (BASE_binary, BASE_mic) keep the plain name.
MODELS_DIR=models; [[ $STOPPING == comparator ]] || MODELS_DIR=models_$STOPPING
models_of() { echo "$T/sketchlib_prune_k$1/$MODELS_DIR/$(arm_dir "$2")"; }
list_args() {  # the thinned list of each species for k = $1. PsA's k 6 lists were written at gamma 0.7, which is
    # the same partition as 0.8 (gamma is inert under prune: PROJECT_STATE §3.11)
    local k=$1 psa
    case $k in
        6) psa="$PSA_THIN/thin_k6/thin_{drug}_sketchlib_prune_k6_g0.7_genomes.csv" ;;
        *) psa="$PSA_THIN/thin/thin_{drug}_sketchlib_prune_k${k}_g0.8_genomes.csv" ;;
    esac
    echo --list "paeruginosa=$psa"
    local sp
    for sp in ${OTHER_SPECIES[@]+"${OTHER_SPECIES[@]}"}; do
        echo --list "$sp=$P/${sp}_genome_neighbours/thin/thin_{drug}_sketchlib_prune_k${k}_g0.8_genomes.csv"
        # a genome with no assembly to sketch has no cluster: it is dropped from train and counted in the manifest
        echo --allow-unlisted "$sp"
    done
}
need_tables() {  # $1 = k, then drugs: the thinned tables, and the interval tables when a MIC model is asked for
    local k=$1 d s; shift
    s=$(splits_of "$k")
    [[ -s $s/split_manifest.json ]] || { echo "no $s/split_manifest.json: run splits first"; exit 1; }
    for d in "$@"; do
        [[ -s $s/${d}_split.csv ]] || { echo "no $s/${d}_split.csv: run splits"; exit 1; }
        [[ " ${TYPES[*]} " != *" mic "* || -s $INTERVALS/${d}_mic_intervals.csv ]] || {
            echo "no $INTERVALS/${d}_mic_intervals.csv"; exit 1; }
    done
}
clean_worktree() {
    [[ -x $PY ]] || { echo "no venv at $PY: link BacPredict's venv as $HERE/.venv"; exit 2; }
    [[ -z "$(git -C "$HERE" status --porcelain --untracked-files=no)" ]] || {
        echo "$HERE has modified tracked files: what would run is at no SHA"; exit 3; }
}
live_jobs_for() {  # $1 = OUT_ROOT, $2 = drug -> ids of this account's unfinished jobs whose --export named both.
    # Matched on the submission line, never the job name: a job from another launcher is named differently and
    # would still be a second writer on the same directory.
    local dump
    dump=$(scontrol show job 2>&1) || { echo "scontrol failed: cannot tell whether $1/$2 has a live job" >&2; exit 1; }
    awk -v RS= -v root="OUT_ROOT=$1," -v drug="DRUGS=$2," '
        !/JobState=(COMPLETED|FAILED|TIMEOUT|CANCELLED|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE)/ &&
        index($0, root) && index($0, drug) { if (match($0, /JobId=[0-9]+/)) print substr($0, RSTART + 6, RLENGTH - 6) }
    ' <<<"$dump"
}
submit_link() {  # sbatch ONCE, leave the id in LAST_JOB, print the resource line read back from Slurm
    local job
    LAST_JOB=$(sbatch --parsable "$@"); LAST_JOB=${LAST_JOB%%;*}
    job=$(scontrol show job "$LAST_JOB")
    echo "JOB $LAST_JOB $(grep -m1 -oE 'JobName=[^ ]+' <<<"$job" | cut -d= -f2) | GPU x$(grep -m1 -oE 'gres/gpu=[0-9]+' <<<"$job" | cut -d= -f2)" \
         "| $(grep -m1 -oE 'ReqTRES=[^ ]+' <<<"$job") | $(grep -m1 -oE 'TimeLimit=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'Partition=[^ ]+' <<<"$job") | $(grep -m1 -oE 'Dependency=[^ ]+' <<<"$job")"
}
steps_per_epoch() {  # $1 = split table -> optimizer steps in one epoch, at batch 1 x accumulation 8
    local n
    n=$("$PY" -c 'import sys
from bacpredict.engine.splits.load_splits import load_splits
print(len(load_splits(sys.argv[1])[1]))' "$1")
    echo $(( (n + 7) / 8 ))
}
recipe() {  # $1 = model type, $2 = split table, $3 = patience override (the smoke's, or empty) -> the --export
    # fragment that sets the stopping rule and the loss
    local spe loss
    case $1 in
    binary) loss="TASK=pa_ast" ;;
    mic)    loss="TASK=pa_mic_ast,MIC_DIR=$INTERVALS,MIC_OBJECTIVE=censored,MIC_CELLS=all" ;;
    *) echo "unknown model type $1" >&2; exit 2 ;;
    esac
    if [[ $STOPPING == epoch12 ]]; then
        # David, 2026-12-15: "the early stopping should be 12 epochs. Long." ONE rule for both model types and
        # every cohort size. The comparators' rules are both step windows, so the same window spans a different
        # number of epochs on every cohort -- the MIC one spans ~6 epochs on the unthinned PsA cohort and ~10 on
        # the k 4 thinned one, which is a different training length, not a different dataset. The schedule stays
        # 40 epochs, as every arm-i run had, so patience is what ends the run and not the ceiling.
        spe=$(steps_per_epoch "$2")
        echo "$loss,EVAL_EVERY_EPOCH=1,PATIENCE=${3:-12},MAX_STEPS=$((spe * 40)),MAX_EPOCHS=40"
        return
    fi
    case $1 in
    binary)
        spe=$(steps_per_epoch "$2")
        echo "$loss,EVAL_STEPS=$((spe / 2)),PATIENCE=${3:-30},MAX_STEPS=$((spe * 40))" ;;
    mic)
        echo "$loss,EVAL_STEPS=250,PATIENCE=${3:-15},MAX_STEPS=100000" ;;
    esac
}
chain() {  # $1 = job name, $2 = OUT_ROOT, $3 = drug, $4 = k, $5 = model type, $6 = links, $7 = link-1 wall,
    # $8 = later links' wall, $9 = "smoke" for the 10-genome smoke. Submits the links and records their ids.
    local name=$1 out_root=$2 drug=$3 k=$4 type=$5 links=$6 wall1=$7 wall=$8 smoke=${9:-}
    local s md5 sha live prev= i exports spe epoch_h
    s=$(splits_of "$k")
    # ⚠ NOT for the smoke: it trains on TEN genomes, so its epoch is seconds, but steps_per_epoch reads the whole
    # split table and would compute the full cohort's epoch -- which refused arm iii's smoke at "epoch ~2.70 h"
    # for a run that takes under a minute. The trainer does not apply the 12-epoch rule to a smoke either
    # (finetune_amr: `eval_every_epoch and split_source != "smoke"`), so there is nothing here to guard.
    if [[ $STOPPING == epoch12 && $links -gt 1 && -z $smoke ]]; then
        # Nothing is written until an epoch ends, so a link killed mid-epoch leaves no checkpoint and the next
        # link restarts from zero -- forever, if the epoch is longer than the wall. A chain IS safe when every
        # epoch finishes inside one link; the margin covers startup, the end-of-epoch evaluation and the
        # checkpoint write. 4.101 s/step measured on Codon's A100 (PROJECT_STATE §3.11).
        spe=$(steps_per_epoch "$s/${drug}_split.csv")
        if ! "$PY" -c "
import sys
h, w = $spe * 4.101 / 3600, sum(x * f for x, f in zip([int(v) for v in '$wall'.split(':')], (1, 1 / 60, 1 / 3600)))
sys.stderr.write(f'  epoch ~{h:.2f} h, link wall {w:.2f} h\n')
sys.exit(0 if w >= h * 1.25 else 1)"; then
            echo "REFUSE $name: an epoch does not fit a $wall link with margin, and STOPPING=epoch12 writes a" >&2
            echo "  checkpoint only at an epoch boundary -- every link would restart from zero. Raise LINK_TIME," >&2
            echo "  or submit LINKS=1 with a wall that holds the whole run." >&2
            exit 2
        fi
    fi
    live=$(live_jobs_for "$out_root" "$drug")
    [[ -z $live ]] || { echo "SKIP $name: job(s) $(tr '\n' ' ' <<<"$live")already queued or running for $out_root/$drug"; return 0; }
    md5=$(md5sum < "$s/split_manifest.json" | cut -d' ' -f1)
    sha=$(git -C "$HERE" rev-parse HEAD)
    # OUT_ROOT and DRUGS first and each followed by a comma: live_jobs_for matches on exactly that
    exports="ALL,OUT_ROOT=$out_root,DRUGS=$drug,RESUME=1,REPO=$HERE,EXPECT_SHA=$sha,SPLIT_DIR=$s,SPLIT_MANIFEST_MD5=$md5"
    exports+=",EMBEDDINGS_DIR=$ESM,LOG_ROOT=$LOGS,MODEL_REVISION=$MODEL_REVISION,REQUIRE_ALL_EMBEDDINGS=1,HF_HUB_OFFLINE=1"
    # The gene-subset arm (apps/pa/scripts/train_pa_gene_subset_models.sh). Absent, nothing changes and the head
    # pools the genome mean exactly as before.
    [[ -n ${POOL_NODES:-} ]] && exports+=",NUNA_PARQUET=$NUNA_PARQUET,POOL_NODES=$POOL_NODES"
    # another seed of the same run (TRAIN_SEED above). At seed 1 nothing is exported and the array's own default holds.
    [[ $TRAIN_SEED == 1 ]] || exports+=",SEED=$TRAIN_SEED"
    # the smoke: 10 genomes, and patience off (on train = validate the AUROC saturates within a few epochs)
    exports+=",NUM_WORKERS=$CORES,$(recipe "$type" "$s/${drug}_split.csv" "${smoke:+1000}")${smoke:+,N_SAMPLES=10}"
    if [[ $STOPPING == epoch12 && -z $smoke ]]; then
        # 4.101 s/step measured on Codon's A100 (PROJECT_STATE §3.11); the run ends at patience, not at 40 epochs
        spe=$(steps_per_epoch "$s/${drug}_split.csv")
        epoch_h=$("$PY" -c "print(f'{$spe * 4.101 / 3600:.1f}')")
        echo "  $drug $type k$k: $spe steps/epoch, ~${epoch_h} h an epoch at 4.101 s/step -- the wall must hold one"
    fi
    mkdir -p "$out_root/$drug" "$LOGS"
    for ((i = 1; i <= links; i++)); do
        submit_link --job-name="$name" --gres="${BACPREDICT_GPU_GRES:-gpu:a100:1}" --cpus-per-task="$CORES" \
            --mem="$MEM" --time="$([[ $i == 1 ]] && echo "$wall1" || echo "$wall")" \
            --account="${BACPREDICT_GPU_ACCOUNT:-jlees}" ${BACPREDICT_GPU_PARTITION:+--partition="$BACPREDICT_GPU_PARTITION"} \
            ${prev:+--dependency=afterany:$prev} -o "$LOGS/%x-%j.out" -e "$LOGS/%x-%j.out" \
            --export="$exports" "$HERE/$ARRAY"
        echo "$LAST_JOB link$i $(date -u +%FT%TZ) $sha" >> "$out_root/$drug/chain_jobs.txt"
        prev=$LAST_JOB
    done
}

cd "$HERE"
case "${1:-}" in
pool)
    # The source tables of the three-order cohort: PsA exactly as arm 0 has it (pinned from the draw arm 0 was cut
    # from, and asserted against it), every other species entirely in train. The same builder call as
    # train_pseudomonadales_random_holdout_models.sh's, with the five Enterobacterales units added.
    [[ $COHORT == pseudomonadales_enterobacterales ]] || { echo "pool is for COHORT=pseudomonadales_enterobacterales"; exit 2; }
    clean_worktree
    pin=$P/cross_species_cabbage_v2/splits_all10
    en=$P/enterobacterales_cabbage_v2
    args=(--species "paeruginosa=$P/paeruginosa_cabbage_v2/binary_ast.csv,$P/pseudomonadales_random_holdout/splits/eligible_paeruginosa.csv,$P/paeruginosa_cabbage_v2/genomes/genome_qc.csv"
          --species "acinetobacter=$P/pseudomonadales_cabbage_v2/labels/binary_ast.csv,$P/pseudomonadales_random_holdout/splits/eligible_acinetobacter.csv,$P/pseudomonadales_cabbage_v2/genomes/genome_qc.csv"
          --all-train acinetobacter)
    for u in "${ENTERO_UNITS[@]}"; do
        args+=(--species "$u=$en/binary_ast.csv,$P/cross_species_cabbage_v2/splits/eligible_$u.csv,$en/genomes/genome_qc.csv"
               --all-train "$u")
    done
    "$PY" -m bacpredict.engine.splits.build_amr_holdout_splits "${args[@]}" \
        --holdout-st paeruginosa=paeruginosa:155 \
        --exclude "$HERE/src/bacpredict/apps/pa/excluded_genomes.tsv" \
        --exclude "$HERE/src/bacpredict/apps/pa/excluded_genomes_cabbage_v2.tsv" \
        --exclude "$HERE/src/bacpredict/apps/entero/excluded_genomes_cabbage_v2.tsv" \
        --groups "$HERE/src/bacpredict/apps/pa/duplicate_isolate_groups.csv" \
        --pin-from "paeruginosa=$pin" --assert-same-as "paeruginosa=$pin" --seed 1 \
        --drugs "${DRUGS_ALL[@]}" --out-dir "$POOL_OUT" ${OVERWRITE:+--overwrite}
    echo "-> $POOL_OUT; now run \`filter\`, then \`intervals\`, then \`splits\`"
    ;;
filter)
    # Drop the rows whose genome has no protein parquet and never will: ~8,500 of the pool are portal-only or
    # reads-built, with no contigs on Codon, so no embedding can ever exist for them. THE ORDER MATTERS -- filter
    # BEFORE balancing, never after. Balancing first spends each species' quota on rows that cannot train, and the
    # surviving rates then miss the band: KPSC came out at 32.4 %R against the 34.0 % on its own table, and the
    # strict arm at 0.508 on the species-only AUROC instead of 0.500 (PROJECT_STATE §3.11).
    [[ -n ${POOL_OUT:-} ]] || { echo "filter is for COHORT=pseudomonadales_enterobacterales"; exit 2; }
    clean_worktree
    "$PY" -m bacpredict.engine.splits.filter_split_tables_to_embeddable \
        --split-dir "$POOL_OUT" --store "$P/protein_sequences" \
        --drugs "${SPLIT_DRUGS[@]}" --out-dir "$SOURCE" ${OVERWRITE:+--overwrite}
    ;;
intervals)
    # ⚠ THREE SOURCES, ONE TABLE PER DRUG, exactly as train_pseudomonadales_random_holdout_models.sh does with two.
    # mic_intervals takes a single --tests parquet and the three groups have separate ones with DIFFERENT
    # breakpoints, each already baked in per row as r_gt_mg_l (mic_intervals reads that in preference to
    # --breakpoints, so no run needs the flag). Every written bound is shifted by -log2(r_gt), so 0 is that
    # species' own R breakpoint -- which is what makes the three groups' rows poolable in one table at all.
    # --species restricts the PsA run only: the other two parquets ARE their groups (Acinetobacter is the whole
    # genus, Enterobacterales the five units), so restricting them would drop most of their genomes.
    [[ -n ${POOL_OUT:-} ]] || { echo "intervals is for COHORT=pseudomonadales_enterobacterales"; exit 2; }
    pa_tests=$P/paeruginosa_cabbage_v2/ast_tests_called.parquet
    ac_tests=$P/pseudomonadales_cabbage_v2/labels/ast_tests_called.parquet
    en_tests=$P/enterobacterales_cabbage_v2/ast_tests_called.parquet
    for f in "$pa_tests" "$ac_tests" "$en_tests"; do [[ -s $f ]] || { echo "no $f"; exit 1; }; done
    [[ -d $SOURCE ]] || { echo "no $SOURCE: run \`pool\` then \`filter\` first"; exit 1; }
    if [[ -z ${OVERWRITE:-} ]]; then
        for d in "${SPLIT_DRUGS[@]}"; do
            [[ ! -e $INTERVALS/${d}_mic_intervals.csv ]] || {
                echo "$INTERVALS/${d}_mic_intervals.csv exists: set OVERWRITE=1 to rebuild (every model trained"
                echo "on the old table is then invalid)"; exit 1; }
        done
    fi
    mkdir -p "$INTERVALS"/by_species/{paeruginosa,acinetobacter,enterobacterales}
    "$PY" -m bacpredict.engine.ast_labels.mic_intervals --tests "$pa_tests" --split-dir "$SOURCE" \
        --species "Pseudomonas aeruginosa" --drugs "${SPLIT_DRUGS[@]}" \
        --out-dir "$INTERVALS/by_species/paeruginosa"
    "$PY" -m bacpredict.engine.ast_labels.mic_intervals --tests "$ac_tests" --split-dir "$SOURCE" \
        --drugs "${SPLIT_DRUGS[@]}" --out-dir "$INTERVALS/by_species/acinetobacter"
    "$PY" -m bacpredict.engine.ast_labels.mic_intervals --tests "$en_tests" --split-dir "$SOURCE" \
        --drugs "${SPLIT_DRUGS[@]}" --out-dir "$INTERVALS/by_species/enterobacterales"
    # concatenate, and REFUSE rather than merge if a Sample came out of two groups: that would mean one genome was
    # typed as each, and a silently de-duplicated row is a label we cannot account for
    "$PY" - "$INTERVALS" "${SPLIT_DRUGS[@]}" <<'EOF'
import itertools
import sys
from pathlib import Path

import pandas as pd

out, *drugs = sys.argv[1:]
out = Path(out)
groups = ("paeruginosa", "acinetobacter", "enterobacterales")
print(f"{'drug':<24}" + "".join(f"{g[:9]:>12}" for g in groups) + f"{'total':>10}")
for d in drugs:
    parts = {}
    for g in groups:
        p = out / "by_species" / g / f"{d}_mic_intervals.csv"
        if not p.is_file():
            sys.exit(f"{p} missing: the {g} mic_intervals run did not write {d}")
        parts[g] = pd.read_csv(p, dtype={"Sample": str})
    cols = {g: list(v.columns) for g, v in parts.items()}
    if len(set(map(tuple, cols.values()))) != 1:
        sys.exit(f"{d}: the interval tables have different columns {cols}")
    for a, b in itertools.combinations(groups, 2):
        both = set(parts[a].Sample) & set(parts[b].Sample)
        if both:
            sys.exit(f"{d}: {len(both)} Sample(s) are in BOTH {a} and {b}, e.g. {sorted(both)[:5]}")
    merged = pd.concat(parts.values(), ignore_index=True).sort_values("Sample").reset_index(drop=True)
    merged.to_csv(out / f"{d}_mic_intervals.csv", index=False, lineterminator="\n")
    print(f"{d:<24}" + "".join(f"{len(parts[g]):>12}" for g in groups) + f"{len(merged):>10}")
print(f"\n-> {out}/<drug>_mic_intervals.csv")
EOF
    ;;
splits)
    clean_worktree
    [[ -s $SOURCE/split_manifest.json ]] || { echo "no $SOURCE/split_manifest.json${NULL_SPLITS:+: run pool first}"; exit 1; }
    if [[ -n ${NULL_SPLITS:-} ]]; then
        echo "=== the null: unthinned, balanced to PsA's rate -> $NULL_SPLITS"
        "$PY" -m bacpredict.engine.splits.balance_species_to_reference_rate --split-dir "$SOURCE" \
            --reference paeruginosa --seed "$BALANCE_SEED" --drugs "${SPLIT_DRUGS[@]}" "${BAND_ARGS[@]}" \
            --out-dir "$NULL_SPLITS" ${OVERWRITE:+--overwrite}
    fi
    for k in "${K_LIST[@]}"; do
        thinned=$(splits_of "$k"); [[ -z ${BALANCE:-} ]] || thinned=$T/sketchlib_prune_k$k/splits_before_balancing
        echo "=== k $k -> $thinned"
        # shellcheck disable=SC2046  # list_args prints one argument per line, none with spaces
        "$PY" -m bacpredict.engine.splits.apply_thinning_to_split_tables --split-dir "$SOURCE" \
            $(list_args "$k") --drugs "${SPLIT_DRUGS[@]}" --out-dir "$thinned" ${OVERWRITE:+--overwrite}
        if [[ -n ${BALANCE:-} ]]; then
            echo "=== k $k, balanced to thinned PsA's rate -> $(splits_of "$k")"
            "$PY" -m bacpredict.engine.splits.balance_species_to_reference_rate --split-dir "$thinned" \
                --reference paeruginosa --seed "$BALANCE_SEED" --drugs "${SPLIT_DRUGS[@]}" "${BAND_ARGS[@]}" \
                --out-dir "$(splits_of "$k")" ${OVERWRITE:+--overwrite}
        fi
    done
    ;;
check-splits)
    for k in "${K_LIST[@]}"; do
        need_tables "$k" "${SPLIT_DRUGS[@]}"
        echo "=== k $k: $(splits_of "$k")"
        "$PY" - "$SOURCE" "$(splits_of "$k")" "$ESM" "$INTERVALS" "${SPLIT_DRUGS[@]}" <<'EOF'
import os, sys
import pandas as pd
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids
source, thinned, esm, intervals, *drugs = sys.argv[1:]
have = {f[: -len("_esm_embeddings.pt")] for f in os.listdir(esm) if f.endswith("_esm_embeddings.pt")}  # one readdir
bad, needed = 0, set()
print(f"{'drug':<24}{'train':>14}{'%R':>12}{'validate':>13}{'holdout':>9}{'thinned':>9}{'hold_st':>9}{'thinned':>9}"
      f"{'no interval':>13}  verdict")
for d in drugs:
    a_lab, a_tr, a_va, a_ho = load_splits(f"{source}/{d}_split.csv")
    b_lab, b_tr, b_va, b_ho = load_splits(f"{thinned}/{d}_split.csv")
    a_st, b_st = (load_split_ids(f"{p}/{d}_split.csv", "holdout_st") for p in (source, thinned))
    t_ho, t_st = (load_thinned_split_ids(f"{thinned}/{d}_split.csv", s) for s in ("holdout", "holdout_st"))
    why = []
    if a_ho != b_ho:
        why.append("holdout is not the source's, genome for genome")
    if a_st != b_st:
        why.append("holdout_st is not the source's")
    if not set(b_tr) <= set(a_tr) or not set(b_va) <= set(a_va):
        why.append("train or validate holds a genome the source's does not")
    if any(a_lab[s] != y for s, y in b_lab.items()):
        why.append("a label differs from the source's")
    if not b_tr or not b_va:
        why.append("train or validate is empty")
    iv = f"{intervals}/{d}_mic_intervals.csv"
    no_iv = len(set(b_tr + b_va + b_ho) - set(pd.read_csv(iv, usecols=["Sample"], dtype=str)["Sample"])) \
        if os.path.exists(iv) else -1
    needed.update(b_tr + b_va + b_ho + b_st)
    bad += bool(why)
    pct = lambda ids, lab: 100 * sum(lab[s] for s in ids) / max(1, len(ids))  # noqa: E731
    print(f"{d:<24}{f'{len(a_tr)}→{len(b_tr)}':>14}{f'{pct(a_tr, a_lab):.1f}→{pct(b_tr, b_lab):.1f}':>12}"
          f"{f'{len(a_va)}→{len(b_va)}':>13}{len(b_ho):>9}{len(t_ho):>9}{len(b_st):>9}{len(t_st):>9}{no_iv:>13}  "
          f"{'ok' if not why else 'FAIL: ' + '; '.join(why)}")
miss = sorted(needed - have)
bad += bool(miss)
print(f"embeddings: {len(needed)} distinct genomes, {len(miss)} without a .pt {miss[:5]}")
print("check-splits: PASS" if not bad else "check-splits: FAIL")
sys.exit(1 if bad else 0)
EOF
    done
    ;;
smoke)
    # Stage A, as a chain of two links, because Stage C is a chain and a chain fails on its SECOND link. Link 1
    # is given a wall too short to finish (the smoke is 200 one-step epochs with a checkpoint each), so it is
    # killed mid-run; link 2 must resume from the newest complete checkpoint and finish.
    clean_worktree
    need_tables "$SMOKE_K" "$SMOKE_DRUG"
    stamp=$(date +%Y%m%d_%H%M%S)
    for type in "${TYPES[@]}"; do
        out_root=$(models_of "$SMOKE_K" "$type")/smoke/$stamp
        chain "thin-smoke-$type" "$out_root" "$SMOKE_DRUG" "$SMOKE_K" "$type" 2 "${SMOKE_LINK1_TIME:-00:05:00}" 01:00:00 smoke
        mkdir -p "$(models_of "$SMOKE_K" "$type")/smoke"
        echo "$out_root/$SMOKE_DRUG" > "$(models_of "$SMOKE_K" "$type")/smoke/LATEST"
        echo "smoke run ($type): $out_root/$SMOKE_DRUG"
    done
    ;;
overfit)
    for type in "${TYPES[@]}"; do
        latest=$(models_of "$SMOKE_K" "$type")/smoke/LATEST
        [[ -s $latest ]] || { echo "no $latest: run smoke first"; exit 1; }
        run=$(cat "$latest")
        echo "=== $type: $run"
        # The censored arm cannot reach ~0: sigma is fixed at 0.5, so a width-1 exact cell floors at
        # -log(Phi(1) - Phi(-1)) = 0.3817 however good mu is. 0.45 is the threshold of record for it
        # (PROJECT_STATE §3.9, train_pa_mic_models.sh); the AUROC >= 0.99 arm is then the real check.
        max_loss=${OVERFIT_MAX_LOSS:-$([[ $type == mic ]] && echo 0.45 || echo 0.1)}
        "$PY" -m bacpredict.engine.finetune.check_overfit "$run" --max-loss "$max_loss"
        # the point of the two links: link 2 must have RESUMED, not found the run finished or started again
        link2=$(awk '$2 == "link2" {print $1}' "$run/chain_jobs.txt" | tail -1)
        log=$(ls "$LOGS"/thin-smoke-"$type"-"$link2".out)
        grep -E "^chain link: resuming from|^Resume: checkpoint-" "$log" || {
            echo "FAIL: link 2 ($log) did not resume: shorten SMOKE_LINK1_TIME and run smoke again"; exit 1; }
    done
    ;;
submit)
    clean_worktree
    for k in "${K_LIST[@]}"; do need_tables "$k" "${DRUGS[@]}"; done
    KS="${K_LIST[*]}" bash "$0" check-splits || { echo "refusing to submit: check-splits fails"; exit 1; }
    for type in "${TYPES[@]}"; do
        for k in "${K_LIST[@]}"; do
            for d in "${DRUGS[@]}"; do
                out_root=$(models_of "$k" "$type")
                if [[ -e $out_root/$d/results.json ]]; then echo "SKIP $type k$k $d: results.json exists"; continue; fi
                chain "thin-${COHORT:0:3}-k$k-${type:0:3}-$d" "$out_root" "$d" "$k" "$type" "$LINKS" "$LINK_TIME" "$LINK_TIME"
            done
        done
    done
    echo "models: $T/sketchlib_prune_k<k>/models/<binary|censored_interval>/<drug>/   logs: $LOGS/thin-*-<job>.out"
    ;;
status)
    printf '%-8s%-4s%-16s%-10s%-18s%s\n' type k drug finished checkpoint "live jobs"
    for type in "${TYPES[@]}"; do
        for k in "${K_LIST[@]}"; do
            for d in "${DRUGS[@]}"; do
                out=$(models_of "$k" "$type")/$d
                done_=no; [[ -e $out/results.json ]] && done_=yes
                ckpt=$(ls -d "$out"/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tail -1 || true)
                printf '%-8s%-4s%-16s%-10s%-18s%s\n' "$type" "$k" "$d" "$done_" "${ckpt:--}" \
                    "$(live_jobs_for "$(models_of "$k" "$type")" "$d" | tr '\n' ' ')"
            done
        done
    done
    ;;
collect)
    for type in "${TYPES[@]}"; do
        base=BASE_$type
        args=()
        [[ -z ${!base} ]] || args+=(--models "unthinned=${!base}")
        for k in "${K_LIST[@]}"; do
            args+=(--models "k$k=$(models_of "$k" "$type")" --thinned-splits "k$k=$(splits_of "$k")")
        done
        echo "=== $type"
        "$PY" -m bacpredict.engine.finetune.score_thinned_holdout "${args[@]}" --drugs "${DRUGS[@]}" \
            --out "$T/readout_$(arm_dir "$type").csv"
    done
    ;;
*)
    sed -n '2,13p' "$0"; exit 2 ;;
esac
