#!/usr/bin/env bash
# Does training on the MIC beat training on the R/S call? The PsA-only MIC arms, one stage at a time, from a
# CSD3 login node:
#
#   …/train_pa_mic_models.sh st-disjoint-splits   # a NEW split design: no ST in two splits (needs SPLITS_DIR)
#   …/train_pa_mic_models.sh check-st-disjoint    # read the guarantee back off the tables that were written
#   bash src/bacpredict/apps/pa/scripts/train_pa_mic_models.sh intervals       # censored-MIC tables -> psaonly_mic/intervals
#   bash src/bacpredict/apps/pa/scripts/train_pa_mic_models.sh check-intervals # what each arm will read, per drug
#   ARRAY_REPO=<worktree> bash …/train_pa_mic_models.sh smoke                  # Stage A: one drug, 10 genomes, one GPU
#   bash src/bacpredict/apps/pa/scripts/train_pa_mic_models.sh check-smoke     # Stage A: every output written
#   bash src/bacpredict/apps/pa/scripts/train_pa_mic_models.sh overfit         # Stage B: the smoke's loss -> ~0
#   ARRAY_REPO=<worktree> bash …/train_pa_mic_models.sh submit                 # Stage C: one GPU array per arm
#   ARRAY_REPO=<worktree> bash …/train_pa_mic_models.sh arm0-validate          # arm 0's validate logits (see below)
#   bash src/bacpredict/apps/pa/scripts/train_pa_mic_models.sh check-arm0-validate  # did it load the right model?
#   bash src/bacpredict/apps/pa/scripts/train_pa_mic_models.sh collect         # every arm x drug, side by side
#
# ---------------------------------------------------------------------------------------------------------
# THE QUESTION. A binary R/S label is a continuous measurement cut at one threshold. Cox's 1957 grouping
# result says dichotomising a Gaussian keeps 2/pi ~ 64 % of its information and ~10 ordered bins keep 97-98 %,
# so the MIC carries more about each genome than the call derived from it. Whether a model trained on it is
# *better at the call* is a different question, and an empirical one — this is the experiment that asks it.
#
# THE ARMS. Four, over five drugs, one seed (David, 2026-11-26: seed-to-seed differences are small next to
# the effect being looked for; five drugs on one seed shows whether it is there). Every arm reads the SAME
# split tables, so no genome changes split and the holdouts are nested.
#
#   arm 0   BCE, every cell                 THE INCUMBENT — already trained, at cross_species_psaonly_v2/models
#   arm 0'  BCE, MIC-bearing cells only     the control: isolates the cohort change from the loss change
#   arm A   least squares on a point MIC    David's hand rule (">= X" -> X, "> X" -> one dilution up), the
#                                           comparator this whole design exists to test censoring against
#   arm B   interval-censored Gaussian      the proposed estimator: every cell, each as the interval the
#                                           assay actually reports, bare R/S calls included as open intervals
#   arm C   interval-censored, mic_only     ARM B'S LOSS ON ARM A'S CELLS (David, 2026-11-28). The mechanism
#                                           control: arm B wins on the common holdout, but it also trains on
#                                           17.9% more cells, because its loss is the only one that can use a
#                                           bare R/S call. C holds the cells fixed at A's and changes only the
#                                           estimator, so C - A is the loss and B - C is the data it unlocks.
#
# ⚠ C IS NOT "EXACT CELLS ONLY", and deliberately so. `--mic-cells` takes `all` or `mic_only`; `mic_only`
# keeps every cell whose interval came from a measured MIC, INCLUDING the one-sided `<=`/`>=` ones, which are
# 18.7-45.4% of PsA tests. Stripping those too would remove the censoring axis -- the very thing this
# experiment tests -- and would answer a narrower question than the one asked. C's cells are exactly A's, so
# C vs A is a clean estimator contrast with the data held fixed.
#
# Arm 0 is NOT re-run. It exists, it was trained by this same trainer from these same tables at this same
# seed, and re-running it would only add noise to the comparison.
#
# WHY arm 0' EXISTS. Dropping the cells with no measured MIC is not a random thinning: 0.6-2.3 points of
# resistant share move with it. Without 0', a difference between arm 0 and arm A/B could be the loss or could
# be the cohort, and nothing in the result would say which.
#
# THE FIVE DRUGS were chosen before any of this was built, on the v1 -> v2 PsA-only AUROCs: moderate-or-poor
# in v1 and moderate-or-good in v2, where there is room to move. Originally excluded: tobramycin
# (0.933 -> 0.941, David's instruction — already excellent) and imipenem (0.884 -> 0.915, already strong).
#
# ⚠ EXTENDED TO ALL TEN (David, 2026-11-28), once arm B won on all four finished drugs: the remaining five
# are tobramycin, imipenem, levofloxacin, piperacillin-tazobactam and aztreonam, run at sigma = 0.5. This
# SUPERSEDES the exclusion above — tobramycin and imipenem are now in, as the hardest cases for the arm to
# improve (little headroom), which is what makes them worth having. Split tables for all ten already exist;
# only the interval tables had to be built. Of the five, aztreonam is the weakest arm-0 drug (0.7552) and
# piperacillin-tazobactam has the worst held-out-ST generalisation (0.5559).
#
# SIGMA. The censored model needs a residual spread for log2 MIC, in doubling dilutions. It is FIXED at 0.4
# during training (David, 2026-11-27) — the PsA MIC assay's own measured analytical reproducibility, not a
# rule of thumb. Essential agreement compares two reads, so their difference carries sqrt(2) x the single-read
# SD; inverting the published PsA rates gives 0.430 at EA >= 90% (AAC 2021, doi:10.1128/aac.00640-21) and
# 0.394 at EA = 92.7% (digital-dispense BMD, PMC8080699), and 0.4 round-trips to 92.3% EA. At it, the latent
# value sits in mu's own dilution cell 78.9% of the time, an adjacent cell 10.6%, two-or-more 0.02%, and a
# one-dilution miss costs 2.01 nats — a real penalty, not a verdict. NB this is ANALYTICAL reproducibility,
# not the model's residual SD, which arm A's validate re-fit measured at 1.74-2.49: holding sigma here is a
# weighting choice, and what is still unexplained is what the re-fit reports.
#
# It is fixed rather than learned because mu and sigma are jointly non-identified by the bare R/S cells,
# which are 20-40% of the data: that pair marched to sigma = 2.5e5 with the NLL flat on the first attempt
# (2026-11-27, quarantined under models/_void_*).
# It is then **re-fitted once, on validate, at the selected checkpoint** (David, 2026-11-26). Fitting it
# on train reads the scale of residuals the weights are already fitted to; fitting it on holdout is leakage.
# Re-fitting one scale parameter on held-out data is temperature scaling, and it provably cannot move AUROC,
# AUPRC or the R/S call — only the calibration. engine/finetune/mic_trainer says why in full.
#
# WHAT IS REPORTED, and why it is not AUROC alone. On known-truth simulation (tests/engine/finetune/
# test_mic_estimator_recovery.py) the point-imputed arm recovers barely half the latent MIC scale and still
# scores an AUROC within 0.03 of the censored arm, while its balanced accuracy falls ~0.1 and its calibration
# error triples. AUROC is rank-only and survives the distortion. So `collect` reports, per arm: AUROC and
# AUPRC; the R/S call (balanced accuracy, sensitivity, specificity); calibration (Brier, ECE) both at the
# validate sigma and at the training one, so the size of the temperature correction is visible; and for the
# MIC arms the censored NLL, interval coverage, and absolute and essential (+-1 dilution) agreement. Essential
# agreement is reported because it is the field's convention and the assay's own reproducibility ceiling
# (ISO 20776-2) — never as the headline.
#
# NOT IN THIS EXPERIMENT, and worth knowing. A censored MIC that straddles the breakpoint is `mic_undecided`:
# it has no binary label, so it is not in the split tables, so it is not here. The censored likelihood could
# use those cells — their interval is informative even when their call is not — but adding them would change
# the cohort and break the pairing with arm 0. `intervals` counts them so the size of that future gain is on
# the record.
#
# CALIBRATION MUST BE DONE THE SAME WAY IN EVERY ARM, or the comparison credits the estimator with it. The
# MIC arms re-fit sigma on validate; a binary arm has no sigma, so it gets the exactly analogous thing — a
# logit temperature fitted on the same split (Guo et al. 2017). Arms 0' A and B save their own validate scores
# as they train. Arm 0 finished before those were saved, so `arm0-validate` scores its surviving checkpoints
# on validate after the fact (engine/finetune/score_split, inference only, nothing written into its run dir).
# Until that has run, arm 0's tempered calibration is reported as NaN — never as its raw number.
#
# Every arm is therefore reported twice: `*_raw` is the model's own probability, `brier`/`ece` are after the
# validate-fitted scale. Neither scale can move AUROC, AUPRC or the R/S call.
#
# Settings: SMOKE_DRUG / SMOKE_ARM, ONLY (comma-separated drugs), ARMS (comma-separated arm names),
# JOB_NAME (the SLURM name for a submit, and the name no_live guards on -- give each arm group its own),
# ARRAY_CONCURRENT (a %N throttle), SMOKE_TIME / TRAIN_TIME (walls), OVERWRITE=1 (rebuild interval tables).
set -euo pipefail

# What the array reads from the environment (sbatch --export=ALL) must come from this driver, not a stale shell
unset N_SAMPLES MODEL LR EVAL_STEPS MAX_STEPS MAX_EPOCHS PATIENCE THRESHOLD SEED NUM_WORKERS EXTRA_HOLDOUTS \
      TASK DRUGS SPLIT_DIR SPLIT_MANIFEST_MD5 EMBEDDINGS_DIR OUT_ROOT REPO EXPECT_SHA MIC_SIGMA \
      MIC_OBJECTIVE MIC_DIR MIC_CELLS MIC_SIGMA_LR

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
HERE=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"

# The split tables and the incumbent arm 0 are the v2 PsA-only run's; nothing here rebuilds either.
BASE=$ROOT/processed/cross_species_psaonly_v2
# EXP_DIR / SPLITS_DIR move the whole experiment onto another split design without forking this driver. The
# ST-DISJOINT re-run (David, 2026-11-29) is exactly that: the same arms, the same intervals, the same trainer,
# over tables where no ST is in two splits. Run it with
#   EXP_DIR=$ROOT/processed/psa_st_disjoint SPLITS_DIR=$ROOT/processed/psa_st_disjoint/splits
# and the `st-disjoint-splits` stage below builds those tables first. Unset, both resolve to the random-split
# experiment that is already on disk, so nothing that ran before changes.
SPLITS=${SPLITS_DIR:-$BASE/splits}
ARM0=$BASE/models
# The MIC intervals come from the CABBAGE v2 test table, which covers 100 % of those split tables (the older
# processed/paeruginosa one covers 35 %, so it is the wrong cohort and would silently drop two thirds of them).
TESTS=$ROOT/processed/paeruginosa_cabbage_v2/ast_tests_called.parquet
# The test tables name species by BINOMIAL; the split tables name the same species by unit ("paeruginosa").
# Passing the unit here selects no rows at all, so the builder refuses a species it cannot find rather than
# writing empty interval tables that would read downstream as drugs with no data.
SPECIES=${SPECIES:-"Pseudomonas aeruginosa"}
ESM=$ROOT/processed/esm
T=${EXP_DIR:-$ROOT/processed/psaonly_mic}
INTERVALS=$T/intervals
MODELS=$T/models
# the ST-disjoint build's inputs: the PsA v2 cohort, and the eligible list the cross-species v2 arm drew from,
# so this re-split covers exactly the genomes the random-split experiment did
PA_LABELS=$ROOT/processed/paeruginosa_cabbage_v2/binary_ast.csv
PA_ELIGIBLE=$ROOT/processed/cross_species_cabbage_v2/splits/eligible_paeruginosa.csv
PA_QC=$ROOT/processed/paeruginosa_cabbage_v2/genomes/genome_qc.csv

PA_DRUGS=(amikacin cefepime ceftazidime ciprofloxacin meropenem)
if [[ -n ${ONLY:-} ]]; then IFS=, read -r -a PA_DRUGS <<<"$ONLY"; fi
# arm name -> "MIC_OBJECTIVE MIC_CELLS": the three arms this driver trains (arm 0 already exists)
declare -A ARM_SPEC=(
    [bce_all_cells]="bce all"               # arm 0 : THE INCUMBENT LOSS ON EVERY CELL -- re-run only where arm 0
                                            #         does not already exist, i.e. on a new split design
    [bce_mic_cells]="bce mic_only"          # arm 0': the incumbent loss, the MIC arms' cohort
    [mse_imputed_point]="mse mic_only"      # arm A : least squares on David's hand-imputed point
    [censored_interval]="censored all"      # arm B : the proposed estimator, every cell
    [censored_interval_sigma04]="censored all"  # arm B': the same estimator at the WITHIN-lab sigma
    [censored_interval_sigma06]="censored all"  # arm B'': the same estimator at a DELIBERATELY LOOSE sigma
    [censored_mic_cells]="censored mic_only"    # arm C : arm B's loss on arm A's cells -- the mechanism control
    [censored_interval_sigma075]="censored all" # arm B''' : sigma well above any assay figure
    [censored_interval_sigma10]="censored all"  # arm B'''': sigma at the old +-1-dilution rule of thumb
)
# arm name -> the fixed sigma to train at, in doubling dilutions. Empty means the default assay scale in
# censored_mic_loss.ASSAY_SIGMA_DILUTIONS (0.5, the between-lab figure for this pooled cohort). The 0.4 arm
# is the within-lab figure, run as its own arm so the choice is settled by measurement, not by argument.
declare -A ARM_SIGMA=([censored_interval_sigma04]=0.4 [censored_interval_sigma06]=0.6 [censored_mic_cells]=0.5
                      [censored_interval_sigma075]=0.75 [censored_interval_sigma10]=1.0)
# THE SIGMA SWEEP, and what it is actually asking (David, 2026-11-28). 0.4 and 0.5 are both defensible
# *measurement* scales -- within-lab and between-lab reproducibility of the MIC assay. 0.5 already beats 0.4
# on 4 of 5 drugs, i.e. looser is better so far, and the model's own residual spread re-fitted on validate is
# 1.8-2.4 dilutions, four times the assay scale. So the open question is which of two things the loss wants:
#   * the BIOLOGY of the measurement -- the optimum sits at 0.5-0.6 and tracks assay reproducibility; or
#   * the PREDICTION VARIABILITY -- it keeps improving towards the residual, saying the weighting should
#     reflect how well the genome can predict the MIC at all, not how well the lab can measure it.
# 0.6 / 0.75 / 1.0 map the curve between those two readings. 1.0 is also the old "+-1 dilution" rule of thumb
# (ASSAY_REPRODUCIBILITY_DILUTIONS), so it doubles as a check on the convention this experiment replaced.
# ⚠ A loose sigma flattens the likelihood until the open-ended bare-call cells outvote the exact ones: the
# exact-vs-bare gradient ratio is 1.8e4 at sigma=0.5, 25 at 1.0 and 2.6 at 2.0. If the curve keeps rising past
# 1.0 that is the mechanism to suspect FIRST -- it would be the bare calls taking over, not a better scale.
ARM_ORDER=(bce_mic_cells mse_imputed_point censored_interval)
if [[ -n ${ARMS:-} ]]; then IFS=, read -r -a ARM_ORDER <<<"$ARMS"; fi
# The SLURM job name for a `submit`, and the name `no_live` guards on. One name for every arm is unreadable
# once more than one arm group is in flight, and it makes the guard coarse: it refuses a submission into a
# DIFFERENT arm's output dirs merely because some other arm is still training. Naming each group separately
# keeps the guard exact -- the collision that matters is caught by the per-arm/per-drug directory check below,
# which is precise -- and lets `squeue` say which group a task belongs to.
JOB_NAME=${JOB_NAME:-pa-mic-finetune}
SMOKE_DRUG=${SMOKE_DRUG:-ciprofloxacin}
SMOKE_ARM=${SMOKE_ARM:-censored_interval}
TASK_LABEL=pa_mic_ast

ARM0_VALIDATE=$T/arm0_validate
ARRAY=src/bacpredict/engine/finetune/scripts/finetune_amr_array.sh
SCORE_ARRAY=src/bacpredict/engine/finetune/scripts/score_split_array.sh
# what the array runs in ARRAY_REPO: it must be this driver's own copy of each (same_array_code)
ARRAY_CODE=("$ARRAY" "$SCORE_ARRAY" src/bacpredict/engine/finetune/score_split.py
            src/bacpredict/engine/finetune/finetune_amr.py src/bacpredict/engine/finetune/datasets.py
            src/bacpredict/engine/finetune/metrics.py
            src/bacpredict/engine/finetune/mic_trainer.py
            src/bacpredict/engine/finetune/censored_mic_loss.py
            src/bacpredict/engine/ast_labels/mic_intervals.py
            src/bacpredict/engine/splits/load_splits.py
            src/bacpredict/engine/splits/subsample.py
            src/bacpredict/engine/config.py)
cd "$HERE"

submit() {  # sbatch, then print the resource line the global rules require (read back from SLURM)
    local id job kind; id=$(sbatch --parsable "$@"); id=${id%%;*}
    job=$(scontrol show job "$id")
    kind=CPU; grep -q 'gres/gpu' <<<"$job" && kind="GPU x$(grep -m1 -oE 'gres/gpu=[0-9]+' <<<"$job" | cut -d= -f2)"
    echo "JOB $id $(grep -m1 -oE 'JobName=[^ ]+' <<<"$job") | $kind | $(grep -m1 -oE 'ReqTRES=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'TimeLimit=[^ ]+' <<<"$job") | $(grep -m1 -oE 'Partition=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'Account=[^ ]+' <<<"$job")"
}

same_array_code() {  # refuse unless the array script and the trainer modules it runs are this checkout's
    local f
    for f in "${ARRAY_CODE[@]}"; do
        cmp -s "$HERE/$f" "$1/$f" || {
            echo "ARRAY_REPO's $1/$f is not this driver's $HERE/$f (differs or missing):"
            echo "check out this driver's SHA in ARRAY_REPO, or run the driver from ARRAY_REPO"; exit 1; }
    done
}

no_live() {  # a failed squeue is not "none live"
    local jobs live
    jobs=$(squeue -u "$USER" -h -o '%j') || { echo "squeue failed: cannot tell whether a $1 job is live"; exit 1; }
    live=$(grep -cx -- "$1" <<<"$jobs" || true)
    (( live == 0 )) || { echo "a $1 job is queued or running: wait for it (or scancel it) first"; exit 1; }
}

need_split_tables() {  # the split tables alone: what a check of the split design itself needs
    local d
    [[ -s $SPLITS/split_manifest.json ]] || { echo "no $SPLITS/split_manifest.json"; exit 1; }
    for d in "$@"; do
        [[ -s $SPLITS/${d}_split.csv ]] || { echo "no $SPLITS/${d}_split.csv"; exit 1; }
    done
}

need_tables() {  # the split tables AND the interval tables, before anything is submitted
    local d
    need_split_tables "$@"
    for d in "$@"; do
        [[ -s $INTERVALS/${d}_mic_intervals.csv ]] || { echo "no $INTERVALS/${d}_mic_intervals.csv: run intervals"; exit 1; }
    done
}

arm_spec() {  # arm name -> "objective cells"; an unknown name is a typo, not an empty arm
    [[ -n ${ARM_SPEC[$1]:-} ]] || { echo "unknown arm '$1'; known: ${!ARM_SPEC[*]}" >&2; exit 1; }
    echo "${ARM_SPEC[$1]}"
}

latest_smoke() {
    [[ -s $MODELS/smoke/LATEST ]] || { echo "no $MODELS/smoke/LATEST: run smoke first" >&2; exit 1; }
    cat "$MODELS/smoke/LATEST"
}

case "${1:-}" in
st-disjoint-splits)
    # THE ST-DISJOINT RE-SPLIT (David, 2026-11-29). The random tables put 91.8 % of holdout and 92.1 % of
    # validate genomes in an ST that is also in train, so holdout AUROC was a within-seen-lineage number and
    # early stopping itself rewarded a model for using lineage. Here no ST is in two splits, validate included.
    #
    # Settled before it was built: validate is ST-disjoint from train too, not just holdout; the draw is
    # stratified by CLONE SIZE and never by the label (resistance rises monotonically with clone size, so a
    # size-blind draw moves prevalence and matching prevalence directly would select the evaluation set on an
    # aggregate of the outcome); no single clone may be more than a third of holdout or validate, which is what
    # keeps ST235 in train; and one partition serves all ten drugs so they stay comparable.
    #
    # ⚠ The seed is 1, this project's default, FIXED IN ADVANCE. Do not shop for a seed: resistance is clonal,
    # so an ST-disjoint holdout's resistant share swings several points with the draw (measured over eight
    # seeds: mean |gap to the cohort| 4.7 points on holdout, worst 16.0). Choosing the seed on that gap would
    # be choosing the evaluation set on the label.
    [[ $SPLITS != "$BASE/splits" ]] || {
        echo "SPLITS_DIR is still the random-split experiment's $SPLITS."
        echo "set EXP_DIR and SPLITS_DIR (see the top of this script) before building a new split design"; exit 1; }
    [[ ! -e $SPLITS/split_manifest.json ]] || {
        echo "$SPLITS/split_manifest.json exists: every model trained on it is invalidated by a rebuild."
        echo "move it aside first if that is really what you mean"; exit 1; }
    for f in "$PA_LABELS" "$PA_ELIGIBLE" "$PA_QC"; do [[ -s $f ]] || { echo "no $f"; exit 1; }; done
    # Steer the holdout toward the STs ARDaP's own data never touched, so our models and the ARDaP catalogue
    # can be compared on genomes it was not tuned on (David, 2026-11-30). This only reorders units WITHIN each
    # size band, so the clone-size profile — the thing the stratification protects — is unchanged, and a
    # barred ST stays usable in validate and train. Both lists come from apps/pa/ardap_st_strata.
    # ARDAP_STS=none builds a plain ST-disjoint split with no preference at all.
    PREFER=${PREFER_HOLDOUT_STS:-$HERE/src/bacpredict/apps/pa/ardap/ardap_clean_sts.tsv}
    BAR=${NO_HOLDOUT_STS:-$HERE/src/bacpredict/apps/pa/ardap/ardap_validation_sts.tsv}
    ardap_args=()
    if [[ ${ARDAP_STS:-} == none ]]; then
        echo "ARDAP_STS=none: no ARDaP preference — the holdout will NOT be steered toward ARDaP-clear STs"
    else
        for f in "$PREFER" "$BAR"; do [[ -s $f ]] || {
            echo "no $f — run apps/pa/ardap_st_strata first, or set ARDAP_STS=none to build without it"; exit 1; }
        done
        ardap_args=(--prefer-holdout-sts "paeruginosa=$PREFER" --no-holdout-sts "paeruginosa=$BAR")
    fi
    mkdir -p "$SPLITS"
    # light: pandas over ~9k genomes and a label sheet. Login-node work.
    uv run --no-sync python -m bacpredict.engine.splits.build_amr_holdout_splits \
        --species "paeruginosa=$PA_LABELS,$PA_ELIGIBLE,$PA_QC" \
        --st-disjoint paeruginosa \
        --exclude "$HERE/src/bacpredict/apps/pa/excluded_genomes.tsv" \
        --exclude "$HERE/src/bacpredict/apps/pa/excluded_genomes_cabbage_v2.tsv" \
        --groups "$HERE/src/bacpredict/apps/pa/duplicate_isolate_groups.csv" \
        "${ardap_args[@]}" \
        --drugs "${PA_DRUGS[@]}" --seed "${SPLIT_SEED:-1}" --out-dir "$SPLITS"
    ;;
check-st-disjoint)
    # The guarantee the whole re-run rests on, read back off the tables that were written rather than trusted
    # from the builder: no ST in two splits, and how far each split's resistant share sits from the cohort's.
    # The split tables are all it reads — it must run before the interval tables exist, not after.
    need_split_tables "${PA_DRUGS[@]}"
    uv run --no-sync python -I - "$SPLITS" "${PA_DRUGS[@]}" <<'EOF'
import sys
from pathlib import Path
import pandas as pd
splits, *drugs = sys.argv[1:]
print(f"{'drug':<24}{'train':>7}{'valid':>7}{'hold':>7}{'%R all':>8}{'%R tr':>7}{'%R va':>7}{'%R ho':>7}"
      f"{'STs ho':>8}  shared STs")
bad = 0
for d in drugs:
    t = pd.read_csv(Path(splits) / f"{d}_split.csv")
    t = t[t.ast_label.isin([0, 1])]
    sts = {s: set(t.loc[t.split == s, "st_key"]) for s in ("train", "validate", "holdout")}
    shared = sorted((sts["holdout"] & sts["train"]) | (sts["validate"] & sts["train"])
                    | (sts["holdout"] & sts["validate"]))
    shared = [k for k in shared if not k.endswith(":-")]
    bad += bool(shared) + bool((t.split == "holdout_st").any())
    r = {s: 100 * t.loc[t.split == s, "ast_label"].mean() for s in sts}
    print(f"{d:<24}{(t.split == 'train').sum():>7}{(t.split == 'validate').sum():>7}"
          f"{(t.split == 'holdout').sum():>7}{100 * t.ast_label.mean():>8.1f}{r['train']:>7.1f}"
          f"{r['validate']:>7.1f}{r['holdout']:>7.1f}{len(sts['holdout']):>8}  "
          f"{'none' if not shared else shared[:5]}")
print("ST-disjoint: PASS" if not bad else "ST-disjoint: FAIL")
sys.exit(1 if bad else 0)
EOF
    ;;
intervals)
    [[ -s $TESTS ]] || { echo "no $TESTS"; exit 1; }
    mkdir -p "$INTERVALS"
    if [[ -z ${OVERWRITE:-} ]]; then
        for d in "${PA_DRUGS[@]}"; do
            [[ ! -e $INTERVALS/${d}_mic_intervals.csv ]] || {
                echo "$INTERVALS/${d}_mic_intervals.csv exists: set OVERWRITE=1 to rebuild (every model trained"
                echo "on the old table is then invalid)"; exit 1; }
        done
    fi
    # light: one parquet filter plus pandas over ~73k test rows. NOT `python -I`, which ignores PYTHONPATH
    uv run --no-sync python -m bacpredict.engine.ast_labels.mic_intervals \
        --tests "$TESTS" --split-dir "$SPLITS" --species "$SPECIES" \
        --drugs "${PA_DRUGS[@]}" --out-dir "$INTERVALS"
    # how many cells the breakpoint-straddling censored MICs would add — not used here (see the header), counted
    uv run --no-sync python - "$TESTS" "${PA_DRUGS[@]}" <<'EOF'
import sys
import pandas as pd
t = pd.read_parquet(sys.argv[1])
t = t[t.drug.isin(sys.argv[2:])]
u = t[t.basis.astype(str) == "mic_undecided"]
print(f"\nnot in this experiment: {len(u)} mic_undecided tests over "
      f"{u.groupby(['Sample', 'drug']).ngroups} (genome, drug) cells — censored MICs that straddle the "
      f"breakpoint, so they have no binary label and are in no split table. The censored likelihood could "
      f"use them; adding them would change the cohort.")
EOF
    ;;
check-intervals)
    need_tables "${PA_DRUGS[@]}"
    # exactly what each array task will read: resolve_split_table -> resolve_mic_cells -> missing_embeddings
    specs=""
    for a in "${ARM_ORDER[@]}"; do
        read -r objective cells <<<"$(arm_spec "$a")"
        specs+="$a:$objective:$cells,"
    done
    uv run --no-sync python - "$SPLITS" "$INTERVALS" "$ESM" "$specs" "${PA_DRUGS[@]}" <<'EOF'
import sys
from bacpredict.engine.finetune.finetune_amr import missing_embeddings, resolve_mic_cells, resolve_split_table
splits, intervals, esm, specs, *drugs = sys.argv[1:]
arms = [spec.split(":") for spec in specs.split(",") if spec.strip()]
bad = 0
print(f"{'drug':<16}{'arm':<20}{'train':>7}{'valid':>7}{'hold':>7}{'%R':>7}{'ST':>5}  missing .pt")
for d in drugs:
    s = resolve_split_table(f"{splits}/{d}_split.csv")
    pct = lambda ids: 100 * sum(s.label_map[i] for i in ids) / len(ids) if ids else float("nan")
    print(f"{d:<16}{'0  (incumbent)':<20}{len(s.train):>7}{len(s.validate):>7}{len(s.holdout):>7}"
          f"{pct(s.holdout):>7.1f}{len(s.extra['holdout_st']):>5}")
    for name, objective, cells in arms:
        f, _, _, _ = resolve_mic_cells(s, f"{intervals}/{d}_mic_intervals.csv", objective, cells)
        miss = missing_embeddings(f.train + f.validate + f.holdout + f.extra["holdout_st"], esm)
        bad += bool(miss)
        print(f"{'':<16}{name:<20}{len(f.train):>7}{len(f.validate):>7}{len(f.holdout):>7}"
              f"{pct(f.holdout):>7.1f}{len(f.extra['holdout_st']):>5}  {len(miss)} {miss[:3]}")
sys.exit(1 if bad else 0)
EOF
    ;;
smoke)
    array_repo=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run (see the header)}
    same_array_code "$array_repo"
    need_tables "$SMOKE_DRUG"
    read -r objective cells <<<"$(arm_spec "$SMOKE_ARM")"
    out_root=$MODELS/smoke/$(date +%Y%m%d_%H%M%S)/$SMOKE_ARM
    md5=$(md5sum < "$SPLITS/split_manifest.json" | cut -d' ' -f1)
    sha=$(git -C "$array_repo" rev-parse HEAD)
    # 200 optimizer steps at a constant LR on a balanced 10 genomes (train = validate = holdout), an evaluation
    # and a checkpoint each epoch: well under an hour, so a tight wall. PATIENCE=1000 turns early stopping off —
    # on train = validate the AUROC saturates within a few epochs and patience 15 would end the run before the
    # loss had fallen, which is the thing Stage B is there to see.
    # ⚠ Do not try to shrink this job's cores or memory. The 10-genome smoke peaks at 16.0 GB (job 41545259)
    # and 26.5 GB (41546555) against the array's 32 cores / 250 GB, so the ask looks absurd — but CSD3's ampere
    # allocates a 1-GPU job ~32 cores and ~250 GB **regardless of what is requested**
    # (~/.claude/cluster_uohpc.md). Passing --cpus-per-task/--mem here is a no-op: measured 2026-11-26, job
    # 42043628 was submitted with 12/96G and `scontrol` still reported cpu=32,mem=250G. The only lever a short
    # GPU job has on this queue is its WALL, which is why SMOKE_TIME is one hour and not the array's 35.
    submit --array=0 --time="${SMOKE_TIME:-01:00:00}" --job-name=pa-mic-finetune-smoke \
        --export="ALL,REPO=$array_repo,EXPECT_SHA=$sha,TASK=$TASK_LABEL,DRUGS=$SMOKE_DRUG,SPLIT_DIR=$SPLITS,SPLIT_MANIFEST_MD5=$md5,EMBEDDINGS_DIR=$ESM,OUT_ROOT=$out_root,N_SAMPLES=10,PATIENCE=1000,MIC_DIR=$INTERVALS,MIC_OBJECTIVE=$objective,MIC_CELLS=$cells,MIC_SIGMA=${ARM_SIGMA[$SMOKE_ARM]:-}" \
        "$array_repo/$ARRAY"
    mkdir -p "$MODELS/smoke"
    echo "$out_root/$SMOKE_DRUG" > "$MODELS/smoke/LATEST"
    echo "smoke run: $out_root/$SMOKE_DRUG (arm $SMOKE_ARM = $objective on $cells cells)"
    ;;
check-smoke)
    run=$(latest_smoke)
    uv run --no-sync python -I - "$run" <<'EOF'
import json, math, sys
from pathlib import Path
import numpy as np
run = Path(sys.argv[1])
res = run / "results.json"
if not res.exists():
    sys.exit(f"no {res}: the smoke has not finished (or failed; read its log)")
r = json.loads(res.read_text())
problems = []
if r["split"]["source"] != "smoke":
    problems.append(f"split.source is {r['split']['source']!r}, not 'smoke'")
if list(r.get("holdouts", {})) != ["holdout", "holdout_st"]:
    problems.append(f"holdouts are {list(r.get('holdouts', {}))}, not ['holdout', 'holdout_st']")
mic = r.get("mic")
if not mic:
    problems.append("no top-level 'mic' block: this run did not go through the MIC path at all")
elif not math.isfinite(mic.get("sigma", float("nan"))):
    problems.append(f"sigma is {mic.get('sigma')}: the validate re-fit did not produce a number")
else:
    print(f"sigma: train {mic['sigma_train']:.4f} -> validate re-fit {mic['sigma']:.4f} "
          f"(at_bound={mic['sigma_validate_fit']['at_bound']}, n={mic['sigma_validate_fit']['n']})")
    print(f"cells: {mic['objective']} on {mic['cells']}; " + ", ".join(
        f"{k} {v['n_before']}->{v['n_after']}" for k, v in mic["by_split"].items()))
for name, block in r.get("holdouts", {}).items():
    npz = run / block["scores"]
    if not npz.exists():
        problems.append(f"no {npz}"); continue
    z = np.load(npz)
    for key in ("mu", "lo", "hi", "sigma"):
        if key not in z:
            problems.append(f"{npz.name}: no '{key}' array (a MIC arm's scores must carry the MIC scale)")
    if len(z["sample_ids"]) != block["n_samples"]:
        problems.append(f"{npz.name}: {len(z['sample_ids'])} rows for n_samples {block['n_samples']}")
    m, mb = block["metrics"], block.get("mic", {})
    if not mb:
        problems.append(f"{name}: no per-holdout 'mic' block")
    else:
        print(f"{name}: n={block['n_samples']} AUROC={m['auroc']:.3f} bal_acc={m['balanced_accuracy']:.3f} "
              f"NLL={mb['censored_nll']:.3f} ECE={mb['calibration']['ece']:.3f} "
              f"coverage={mb['interval_coverage']:.3f} EA={mb['essential_agreement']} scores={npz.name}")
if not list(run.glob("checkpoint-*/config.json")):
    problems.append("no checkpoint-*/config.json")
if not list(run.glob("checkpoint-*/mic_sigma.json")):
    problems.append("no checkpoint-*/mic_sigma.json: sigma would not survive a resume")
if not (run / "trainer_state.json").exists():
    problems.append("no trainer_state.json (the whole run's history, which overfit reads)")
for p in problems:
    print(f"FAIL {p}")
print("Stage A: PASS" if not problems else "Stage A: FAIL")
sys.exit(1 if problems else 0)
EOF
    ;;
overfit)
    run=$(latest_smoke)
    # engine/finetune/check_overfit: the whole run's history (<run>/trainer_state.json), the full schedule run,
    # last train loss <= OVERFIT_MAX_LOSS, train = holdout AUROC >= 0.99.
    #
    # The censored arm cannot reach ~0 and must not be asked to. Its sigma is FIXED at 0.5, so a width-1 exact
    # cell floors at -log(Phi(1) - Phi(-1)) = 0.3817 however perfect mu is, while an open-ended cell floors at
    # 0. An all-exact run is the worst case at 0.3817, so 0.45 clears every achievable floor by 0.07 and still
    # sits far below the 1.74 an unconverged run showed. Going below it would need a shrinking sigma, which is
    # the thing this design removed; what replaces "loss -> 0" as the real check is the AUROC >= 0.99 arm.
    max_loss=${OVERFIT_MAX_LOSS:-}
    if [[ -z $max_loss ]]; then
        read -r overfit_objective _ <<<"$(arm_spec "$SMOKE_ARM")"
        [[ $overfit_objective == censored ]] && max_loss=0.45 || max_loss=0.1
    fi
    uv run --no-sync python -m bacpredict.engine.finetune.check_overfit "$run" --max-loss "$max_loss"
    ;;
submit)
    array_repo=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run (see the header)}
    same_array_code "$array_repo"
    need_tables "${PA_DRUGS[@]}"
    no_live "$JOB_NAME"
    for a in "${ARM_ORDER[@]}"; do
        arm_spec "$a" >/dev/null
        for d in "${PA_DRUGS[@]}"; do
            [[ ! -e $MODELS/$a/$d ]] || { echo "$MODELS/$a/$d exists: move it aside (or set ONLY/ARMS)"; exit 1; }
        done
    done
    md5=$(md5sum < "$SPLITS/split_manifest.json" | cut -d' ' -f1)
    sha=$(git -C "$array_repo" rev-parse HEAD)
    drugs=$(IFS=:; echo "${PA_DRUGS[*]}")
    # One array per arm, not one array over arm x drug: each arm needs its own MIC_OBJECTIVE/MIC_CELLS/OUT_ROOT,
    # and a separate job name per arm is what makes the queue readable.
    #
    # The wall is 18 h. ⚠ It was 12 h, sized against the PsA-only v2 fine-tunes' 4.0-7.2 h per drug, and that
    # estimate was WRONG for these runs. Arms 0'/A actually took 7:38 to 11:35 (`sacct -j 42045861,42045862`),
    # so the slowest came within 25 minutes of the 12 h wall — at a steady 4.7-5.1 s/step across every drug
    # and both objectives, i.e. ~8,800 steps is all that fits in 12 h and they used 5,750-8,250.
    #
    # Arm B keeps the bare R/S calls, so it trains on 14-26% MORE cells per epoch than 0'/A (amikacin
    # 4,030 vs 3,200; meropenem 4,822 vs 4,119). At the same convergence epoch its worst drugs project to
    # ~9,650 steps = ~13.1 h, over the old wall. 18 h covers that with ~37% headroom and is still half the
    # 36 h band that 101 other ampere jobs sat in on 2026-11-27. It is deliberately not 35 h: on 2026-11-24
    # four jobs asking 35 h were given start estimates a day out and the same jobs at 12 h started within
    # five minutes.
    #
    # ⛔ There is NO wall-aware graceful stop — no trap, no signal handler, no deadline check. A job that hits
    # the wall is killed TIMEOUT and writes **no results.json at all**. It resumes from its checkpoint
    # (finetune_amr --resume-from-checkpoint, which preserves the early-stopping counter) rather than
    # restarting, but that is a manual resubmission and another full queue wait. Size the wall; do not rely
    # on the resume.
    for a in "${ARM_ORDER[@]}"; do
        read -r objective cells <<<"$(arm_spec "$a")"
        echo "arm $a: --mic-objective $objective --mic-cells $cells -> $MODELS/$a/<drug>"
        submit --array=0-$((${#PA_DRUGS[@]} - 1))${ARRAY_CONCURRENT:+%$ARRAY_CONCURRENT} \
            --time="${TRAIN_TIME:-18:00:00}" --job-name="$JOB_NAME" \
            --export="ALL,REPO=$array_repo,EXPECT_SHA=$sha,TASK=$TASK_LABEL,DRUGS=$drugs,SPLIT_DIR=$SPLITS,SPLIT_MANIFEST_MD5=$md5,EMBEDDINGS_DIR=$ESM,OUT_ROOT=$MODELS/$a,MIC_DIR=$INTERVALS,MIC_OBJECTIVE=$objective,MIC_CELLS=$cells,MIC_SIGMA=${ARM_SIGMA[$a]:-}" \
            "$array_repo/$ARRAY"
    done
    echo "drugs (array index order): ${PA_DRUGS[*]}"
    echo "arm 0 (the incumbent) is NOT re-run: it is at $ARM0/<drug>/results.json"
    ;;
arm0-validate)
    array_repo=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run (see the header)}
    same_array_code "$array_repo"
    need_tables "${PA_DRUGS[@]}"
    no_live pa-mic-arm0-validate
    for d in "${PA_DRUGS[@]}"; do
        [[ -d $ARM0/$d ]] || { echo "no incumbent run at $ARM0/$d"; exit 1; }
        [[ ! -e $ARM0_VALIDATE/${d}_validate_scores.npz ]] || {
            echo "$ARM0_VALIDATE/${d}_validate_scores.npz exists: move it aside (or set ONLY)"; exit 1; }
    done
    sha=$(git -C "$array_repo" rev-parse HEAD)
    drugs=$(IFS=:; echo "${PA_DRUGS[*]}")
    # Inference over 821-1,203 validate genomes per drug: minutes, so a tight 40 min wall (the array's own).
    # Independent of everything else — it reads only the incumbent's existing checkpoints — so it can run
    # alongside the training arms rather than after them.
    submit --array=0-$((${#PA_DRUGS[@]} - 1)) --job-name=pa-mic-arm0-validate \
        --export="ALL,REPO=$array_repo,EXPECT_SHA=$sha,DRUGS=$drugs,SPLIT_DIR=$SPLITS,CHECKPOINT_ROOT=$ARM0,EMBEDDINGS_DIR=$ESM,OUT_DIR=$ARM0_VALIDATE,SPLIT=validate" \
        "$array_repo/$SCORE_ARRAY"
    echo "drugs (array index order): ${PA_DRUGS[*]}"
    echo "arm 0 validate logits -> $ARM0_VALIDATE/<drug>_validate_scores.npz (the incumbent's own dir is not touched)"
    ;;
check-arm0-validate)
    # An exact reference, free: `best_metric` in a run's trainer_state.json IS its eval_auroc at the selected
    # checkpoint, computed on validate. So re-scoring validate with that checkpoint must reproduce it. If
    # score_split loaded the wrong checkpoint, or loaded it in the wrong dtype (the config says bfloat16 and
    # `torch_dtype="auto"` must honour it), this is where that shows up — not in a calibration number nobody
    # can check.
    uv run --no-sync python -I - "$ARM0" "$ARM0_VALIDATE" "${PA_DRUGS[@]}" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
arm0, scores_dir, *drugs = sys.argv[1:]
bad = 0
print(f"{'drug':<16}{'n':>6}{'AUROC re-scored':>17}{'best_metric':>14}{'diff':>10}  checkpoint")
for d in drugs:
    npz = Path(scores_dir) / f"{d}_validate_scores.npz"
    state = Path(arm0) / d / "trainer_state.json"
    if not npz.exists():
        print(f"{d:<16}  no {npz.name}: the array has not finished (or failed; read its log)"); bad += 1; continue
    z = np.load(npz)
    got = roc_auc_score(z["y_true"], z["y_prob"])
    st = json.loads(state.read_text())
    want = st.get("best_metric")
    ckpt = Path(st.get("best_model_checkpoint") or "?").name
    diff = abs(got - want) if want is not None else float("nan")
    ok = want is not None and diff < 2e-3
    bad += (not ok)
    print(f"{d:<16}{len(z['y_true']):>6}{got:>17.6f}{(want if want is not None else float('nan')):>14.6f}"
          f"{diff:>10.2e}  {ckpt}{'' if ok else '   <-- MISMATCH'}")
    if not np.isfinite(z["score"]).all():
        print(f"{'':<16}  non-finite logits in {npz.name}"); bad += 1
print("arm 0 validate scores: PASS" if not bad else "arm 0 validate scores: FAIL")
sys.exit(1 if bad else 0)
EOF
    ;;
collect)
    # The incumbent arm 0 is a pre-existing run of ANOTHER driver, trained on the random split tables, so it is
    # named here by path. It belongs in the comparison only when this experiment reads those same tables: on a
    # different split design it is a different model on a different holdout, and bce_all_cells is arm 0 instead.
    incumbent=(--arm "0_bce_all_cells=$ARM0" --validate-scores "0_bce_all_cells=$ARM0_VALIDATE")
    [[ $SPLITS == "$BASE/splits" ]] || incumbent=()
    uv run --no-sync python -m bacpredict.apps.pa.collect_mic_arms \
        ${incumbent[@]+"${incumbent[@]}"} \
        $(for a in "${ARM_ORDER[@]}"; do echo --arm "$a=$MODELS/$a"; done) \
        --drugs "${PA_DRUGS[@]}" --intervals-dir "$INTERVALS" --out "$MODELS/mic_arm_metrics.csv"
    ;;
*)
    sed -n '2,8p' "$0"; exit 2 ;;
esac
