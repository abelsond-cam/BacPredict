#!/usr/bin/env bash
# The Pseudomonadales arm: the PsA ST-disjoint holdout, UNCHANGED, with every Acinetobacter genome added to TRAIN.
# One model per drug, one stage at a time, from a CSD3 login node:
#
#   bash src/bacpredict/apps/pa/scripts/train_pseudomonadales_models.sh splits        # -> pseudomonadales_st_disjoint_ardap/splits/
#   bash .../train_pseudomonadales_models.sh check-splits                             # what the trainer will read, per drug
#   ARRAY_REPO=<worktree> bash .../train_pseudomonadales_models.sh smoke              # Stage A: one drug, 10 genomes, one GPU
#   bash .../train_pseudomonadales_models.sh overfit                                  # Stage B: loss -> ~0, AUROC 1
#   ARRAY_REPO=<worktree> bash .../train_pseudomonadales_models.sh submit             # Stage C: GPU array, one task per drug
#   bash .../train_pseudomonadales_models.sh collect                                  # holdout metrics, every drug
#   bash .../train_pseudomonadales_models.sh compare                                  # this arm vs the PsA-only arm, per drug
#
# WHAT THIS ARM IS (David, 2026-12-01: "Run Pseudomonadales with PsA holdout - check it compared to PsA only
# model. This almost doubles the data available."). The question is whether a same-ORDER relative teaches a PsA
# model what an order-away one cannot: Acinetobacter shares PsA's low-permeability outer membrane, its RND efflux
# as the primary intrinsic mechanism and its chromosomal inducible AmpC, none of which Enterobacteriaceae have.
# ~7.3k labelled Acinetobacter genomes against PsA's 9,044 eligible, so the training set nearly doubles.
#
# ⚠ THE HOLDOUT IS NOT THIS ARM'S TO DRAW. It is the ARDaP-steered ST-disjoint draw in
# processed/psa_st_disjoint_ardap/splits (PROJECT_STATE §3.8/§3.9), owned by the cross-species AST agent, which is
# training the PsA-only model on it now. This driver copies that build's PsA arguments verbatim out of its
# manifest -- the same eligible list, the same two exclude files, the same group file, --st-disjoint paeruginosa,
# the same --prefer-holdout-sts / --no-holdout-sts ST lists and the same --seed -- so the PsA rows come out
# identical. It writes to its OWN directory and never into psa_st_disjoint_ardap/.
#
# THE COMPARISON IS A PAIRING, NOT TWO NUMBERS. The scored species' rows must be the PsA-only arm's own, genome
# for genome, or the two AUROCs are not comparable. Two things enforce that and neither is optional:
#   * --all-train acinetobacter      every Acinetobacter genome goes to train, so holdout and validate stay exactly
#                                    PsA's (build_amr_holdout_splits: "the extra species are there to be learned
#                                    from"). We therefore still see only how the model does ON PsA.
#   * --assert-same-as paeruginosa=  checks that BEFORE anything is written, row for row and character for
#                                    character, against the PsA-only arm's own tables. If it fails, the arm is not
#                                    comparable and nothing is written -- that is the point of it. If the upstream
#                                    draw is ever redone, this refuses until this arm is rebuilt from it.
#
# WHY Acinetobacter NEEDS NO --exclude AND NO --groups. Neither file exists for this cohort, and being train-only
# is what makes that safe: duplicate isolates under several accessions, and the 251 genomes MLST cannot type, can
# only ever land in train, where neither can leak into a holdout they are barred from (David, 2026-12-01: "We
# aren't holding out any").
#
# ⚠ DELIBERATELY UNBALANCED (David, 2026-12-01: "Don't wory about the balance. Agree unbalanced first as we are
# now running the holdout and val as PsA only, so we still see only how it does on PsA."). Acinetobacter is 8-45
# points more resistant than PsA on every drug (labels/label_counts.csv against §3.9's PsA rates), so this arm
# shifts the TRAINING prevalence well beyond what the Enterobacterales arm did before it was thinned; the holdout's
# prevalence is untouched, being PsA's own. Any thinning is a SEPARATE, LATER step applied to the written tables,
# exactly as cross_species_cabbage_v2_balanced was derived from splits_all10 -- never a flag here. Do not add one
# without asking: which distribution the estimator trains on is a decision, not an implementation detail.
#
# ⚠ THERE IS NO holdout_st, and the reason is --st-disjoint, NOT the ARDaP ST lists (build_amr_holdout_splits'
# docstring, read: "There is no holdout_st. The whole holdout is held-out STs ... a trainer's holdout_st extra
# holdout is simply empty"). check-splits treats an empty holdout_st as expected, never as a failure. What the two
# ST lists actually do, and neither looks at a label or moves a band target:
#   --no-holdout-sts     bars the ARDaP VALIDATION STs from the holdout; they may still be validate or train
#   --prefer-holdout-sts takes the ARDaP-CLEAN STs into the holdout first WITHIN each clone-size band, so the
#                        holdout holds as many as it can without changing its clone-size profile
# A preferred ST later turning out dirty is NOT a re-split (§3.8): the clean stratum is subtracted at report time.
#
# Training is engine/finetune/scripts/finetune_amr_array.sh, the same trainer, pinning and guards as
# train_pa_models.sh -- read its header for ARRAY_REPO, EXPECT_SHA and the split-manifest md5 pin.
#
# Settings: SMOKE_DRUG (default ciprofloxacin), ONLY (comma-separated subset for submit/collect/compare),
# BASELINE_MODELS (what compare reads as the PsA-only arm), ARRAY_CONCURRENT (a %N throttle),
# SMOKE_TIME (the smoke's wall), TRAIN_TIME (one wall for every drug, overriding the per-drug bands in `submit` --
# the bands exist because a single wall is wrong for a 1.35x drug and a 2.67x one alike), OVERWRITE=1 (let the
# builder replace tables whose content differs: every model trained on the old tables is then invalid).
set -euo pipefail

# What the array reads from the environment (sbatch --export=ALL) must come from this driver, not a stale login shell
unset N_SAMPLES MODEL LR EVAL_STEPS MAX_EPOCHS PATIENCE THRESHOLD SEED NUM_WORKERS EXTRA_HOLDOUTS \
      TASK DRUGS SPLIT_DIR SPLIT_MANIFEST_MD5 EMBEDDINGS_DIR OUT_ROOT REPO EXPECT_SHA

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
HERE=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
# this checkout's code on the login node too, even where .venv's editable install points at another checkout
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
P=$ROOT/processed
ESM=$P/esm

# --- the scored species: every path and flag copied from psa_st_disjoint_ardap/splits' manifest ------------------
PSAONLY=$P/psa_st_disjoint_ardap/splits             # the holdout of record; --assert-same-as reads this
PA_LABELS=$P/paeruginosa_cabbage_v2/binary_ast.csv
PA_ELIGIBLE=$P/cross_species_cabbage_v2/splits/eligible_paeruginosa.csv
PA_QC=$P/paeruginosa_cabbage_v2/genomes/genome_qc.csv
EXCLUDE_PA=$HERE/src/bacpredict/apps/pa/excluded_genomes.tsv
EXCLUDE_PA_V2=$HERE/src/bacpredict/apps/pa/excluded_genomes_cabbage_v2.tsv
GROUP_FILE=$HERE/src/bacpredict/apps/pa/duplicate_isolate_groups.csv
PREFER_STS=$HERE/src/bacpredict/apps/pa/ardap/ardap_clean_sts.tsv
NO_HOLDOUT_STS=$HERE/src/bacpredict/apps/pa/ardap/ardap_validation_sts.tsv
SEED=${SEED:-1}

# --- the added species: train-only ------------------------------------------------------------------------------
AC=$P/pseudomonadales_cabbage_v2
AC_LABELS=$AC/labels/binary_ast.csv
AC_COHORT=$AC/genomes/bakta_annotation_embedding_input_unfiltered.csv
AC_QC=$AC/genomes/genome_qc.csv

T=$P/pseudomonadales_st_disjoint_ardap
SPLITS=$T/splits
AC_ELIGIBLE=$SPLITS/eligible_acinetobacter.csv
MODELS=$T/models
# the PsA-only comparator. Note the ARM level: the arms differ in their LOSS (bce_all_cells vs
# censored_interval), so comparing across it would confound the loss with the extra species. This arm trains with
# the array's default BCE, so bce_all_cells is the one to read (PSA_ST_DISJOINT_HOLDOUT.md §5.4)
BASELINE_MODELS=${BASELINE_MODELS:-$P/psa_st_disjoint_ardap/models/bce_all_cells}
DRUGS_ALL=(amikacin cefepime ceftazidime ciprofloxacin meropenem tobramycin imipenem levofloxacin
           piperacillin-tazobactam aztreonam)
if [[ -n ${ONLY:-} ]]; then IFS=, read -r -a DRUGS_ALL <<<"$ONLY"; fi
SMOKE_DRUG=${SMOKE_DRUG:-ciprofloxacin}
ARRAY=src/bacpredict/engine/finetune/scripts/finetune_amr_array.sh
# what the array runs in ARRAY_REPO: it must be this driver's own copy of each (same_array_code)
ARRAY_CODE=("$ARRAY" src/bacpredict/engine/finetune/finetune_amr.py src/bacpredict/engine/finetune/datasets.py
            src/bacpredict/engine/finetune/metrics.py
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

# same_array_code <array repo>: refuse unless the array script and the trainer modules it runs are this checkout's
same_array_code() {
    local f
    for f in "${ARRAY_CODE[@]}"; do
        cmp -s "$HERE/$f" "$1/$f" || {
            echo "ARRAY_REPO's $1/$f is not this driver's $HERE/$f (differs or missing):"
            echo "check out this driver's SHA in ARRAY_REPO, or run the driver from ARRAY_REPO"; exit 1; }
    done
}

# no_live <job name>: a failed squeue is not "none live"
no_live() {
    local jobs live
    jobs=$(squeue -u "$USER" -h -o '%j') || { echo "squeue failed: cannot tell whether a $1 job is live"; exit 1; }
    live=$(grep -cx -- "$1" <<<"$jobs" || true)
    (( live == 0 )) || { echo "a $1 job is queued or running: wait for it (or scancel it) first"; exit 1; }
}

need_tables() {  # every drug's table and the manifest, before anything is submitted
    local d
    [[ -s $SPLITS/split_manifest.json ]] || { echo "no $SPLITS/split_manifest.json: run splits first"; exit 1; }
    for d in "$@"; do [[ -s $SPLITS/${d}_split.csv ]] || { echo "no $SPLITS/${d}_split.csv: run splits"; exit 1; }; done
}

latest_smoke() {
    [[ -s $MODELS/smoke/LATEST ]] || { echo "no $MODELS/smoke/LATEST: run smoke first" >&2; exit 1; }
    cat "$MODELS/smoke/LATEST"
}

case "${1:-}" in
splits)
    for f in "$PA_LABELS" "$PA_ELIGIBLE" "$PA_QC" "$AC_LABELS" "$AC_COHORT" "$AC_QC" \
             "$EXCLUDE_PA" "$EXCLUDE_PA_V2" "$GROUP_FILE" "$PREFER_STS" "$NO_HOLDOUT_STS"; do
        [[ -s $f ]] || { echo "no $f"; exit 1; }
    done
    [[ -s $PSAONLY/split_manifest.json ]] || {
        echo "no $PSAONLY/split_manifest.json: that draw is the holdout of record and this arm is built onto it"
        exit 1; }
    mkdir -p "$SPLITS"
    # eligible = the Acinetobacter cohort's genomes with a .pt, written only when it changes (its md5 goes into the
    # manifest). Every cohort genome must have one: run build_acinetobacter_embeddings.sh check first if this
    # refuses. NOT `python -I`: that ignores PYTHONPATH, so the import would come from whatever checkout the
    # shared .venv's editable install points at
    uv run --no-sync python - "$AC_COHORT" "$ESM" "$AC_ELIGIBLE" <<'EOF'
import os, sys
from pathlib import Path
import pandas as pd
cohort, esm, out = sys.argv[1:4]
samples = sorted(pd.read_csv(cohort, dtype={"Sample": str})["Sample"])
missing = [s for s in samples if not (Path(esm) / f"{s}_esm_embeddings.pt").exists()]
if missing:
    sys.exit(f"{len(missing)} of {len(samples)} cohort genomes have no .pt in {esm}: {missing[:10]}")
text = "Sample\n" + "".join(f"{s}\n" for s in samples)
if not os.path.exists(out) or open(out).read() != text:
    tmp = f"{out}.{os.getpid()}.part"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, out)
print(f"eligible: {len(samples)} Acinetobacter genomes, each with a .pt -> {out}")
EOF
    uv run --no-sync python -m bacpredict.engine.splits.build_amr_holdout_splits \
        --species "paeruginosa=$PA_LABELS,$PA_ELIGIBLE,$PA_QC" \
        --species "acinetobacter=$AC_LABELS,$AC_ELIGIBLE,$AC_QC" \
        --st-disjoint paeruginosa \
        --all-train acinetobacter \
        --exclude "$EXCLUDE_PA" --exclude "$EXCLUDE_PA_V2" --groups "$GROUP_FILE" \
        --prefer-holdout-sts "paeruginosa=$PREFER_STS" \
        --no-holdout-sts "paeruginosa=$NO_HOLDOUT_STS" \
        --assert-same-as "paeruginosa=$PSAONLY" \
        --seed "$SEED" --drugs "${DRUGS_ALL[@]}" --out-dir "$SPLITS" ${OVERWRITE:+--overwrite}
    ;;
check-splits)
    need_tables "${DRUGS_ALL[@]}"
    # exactly the trainer's own read (resolve_split_table, missing_embeddings), then the two things this arm has to
    # be true for: the scored holdout is PsA ONLY, and every Acinetobacter row is train. An empty holdout_st is
    # expected here (--st-disjoint writes train/validate/holdout only), never a failure
    uv run --no-sync python - "$SPLITS" "$ESM" "${DRUGS_ALL[@]}" <<'EOF'
import sys
import pandas as pd
from bacpredict.engine.finetune.finetune_amr import missing_embeddings, resolve_split_table
splits, esm, *drugs = sys.argv[1:]
bad = 0
# stat each sample ONCE, not once per drug: the 7,423 Acinetobacter genomes are in all ten tables, so the naive
# loop makes ~74k redundant cold stats on Lustre (~28 ms each) and takes tens of minutes. The engine is not at
# fault -- missing_embeddings is called once per training run there (finetune_amr.py:752, read); it takes a
# sample_ids list, so the union across drugs is exactly one call
needed = set()
print(f"{'drug':<24}{'train':>8}{'of which Ac':>13}{'valid':>7}{'hold':>7}{'hold %R':>9}")
for d in drugs:
    t = pd.read_csv(f"{splits}/{d}_split.csv", dtype=str)
    ac = t[t["species"] == "acinetobacter"]
    stray = sorted(set(ac["split"]) - {"train"})
    if stray:
        print(f"FAIL {d}: Acinetobacter rows in {stray} -- comparable only if every one is train")
        bad += 1
    hold = t[t["split"].isin(("holdout", "holdout_st"))]
    non_pa = sorted(set(hold["species"]) - {"paeruginosa"})
    if non_pa:
        print(f"FAIL {d}: holdout holds {non_pa} -- the scored holdout must be PsA's own")
        bad += 1
    s = resolve_split_table(f"{splits}/{d}_split.csv")
    pct = 100 * sum(s.label_map[i] for i in s.holdout) / len(s.holdout) if s.holdout else float("nan")
    needed.update(s.train + s.validate + s.holdout)
    print(f"{d:<24}{len(s.train):>8}{len(ac):>13}{len(s.validate):>7}{len(s.holdout):>7}{pct:>9.1f}")
miss = missing_embeddings(sorted(needed), esm)
bad += bool(miss)
print(f"\nembeddings: {len(needed)} distinct genomes across the ten tables, {len(miss)} without a .pt {miss[:5]}")
print("check-splits: PASS" if not bad else "check-splits: FAIL")
sys.exit(1 if bad else 0)
EOF
    ;;
check-holdout-identical)
    # the pairing, re-read off the written tables rather than trusted from --assert-same-as: this arm's PsA rows
    # must equal the PsA-only arm's, per drug, for every split
    need_tables "${DRUGS_ALL[@]}"
    uv run --no-sync python - "$SPLITS" "$PSAONLY" "${DRUGS_ALL[@]}" <<'EOF'
import sys
import pandas as pd
mine, base, *drugs = sys.argv[1:]
bad = 0
for d in drugs:
    a = pd.read_csv(f"{base}/{d}_split.csv", dtype=str)
    b = pd.read_csv(f"{mine}/{d}_split.csv", dtype=str)
    b = b[b["species"] == "paeruginosa"].reset_index(drop=True)
    a = a[a["species"] == "paeruginosa"].reset_index(drop=True)
    same = a.equals(b)
    bad += not same
    print(f"{d:<24}{'identical' if same else 'DIFFERENT'}  PsA rows {len(a)} vs {len(b)}")
print("holdout pairing: PASS" if not bad else "holdout pairing: FAIL")
sys.exit(1 if bad else 0)
EOF
    ;;
smoke)
    array_repo=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run (see the header)}
    same_array_code "$array_repo"
    need_tables "$SMOKE_DRUG"
    out_root=$MODELS/smoke/$(date +%Y%m%d_%H%M%S)
    md5=$(md5sum < "$SPLITS/split_manifest.json" | cut -d' ' -f1)
    sha=$(git -C "$array_repo" rev-parse HEAD)
    submit --array=0 --time="${SMOKE_TIME:-01:00:00}" --job-name=pseudo-finetune-smoke \
        --export="ALL,REPO=$array_repo,EXPECT_SHA=$sha,TASK=pa_ast,DRUGS=$SMOKE_DRUG,SPLIT_DIR=$SPLITS,SPLIT_MANIFEST_MD5=$md5,EMBEDDINGS_DIR=$ESM,OUT_ROOT=$out_root,N_SAMPLES=10,PATIENCE=1000" \
        "$array_repo/$ARRAY"
    mkdir -p "$MODELS/smoke"
    echo "$out_root/$SMOKE_DRUG" > "$MODELS/smoke/LATEST"
    echo "smoke run: $out_root/$SMOKE_DRUG"
    ;;
overfit)
    uv run --no-sync python -m bacpredict.engine.finetune.check_overfit "$(latest_smoke)" \
        --max-loss "${OVERFIT_MAX_LOSS:-0.1}"
    ;;
submit)
    array_repo=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run (see the header)}
    same_array_code "$array_repo"
    need_tables "${DRUGS_ALL[@]}"
    no_live pseudo-finetune
    for d in "${DRUGS_ALL[@]}"; do
        [[ ! -e $MODELS/$d ]] || { echo "$MODELS/$d exists: move it aside (or set ONLY to the drugs still to run)"; exit 1; }
    done
    md5=$(md5sum < "$SPLITS/split_manifest.json" | cut -d' ' -f1)
    sha=$(git -C "$array_repo" rev-parse HEAD)
    # ⚠ ONE WALL FOR ALL TEN, AND IT IS 33 h. An earlier version of this script banded 20/24/33 h by absolute
    # train size. That banding was retired on 2026-12-01 after measuring the two quantities it rested on, both of
    # which turned out wrong in the same direction:
    #
    #   * s/step was measured on a WARM CACHE. The Stage A smoke's 5.0 s/step (200 steps in 1,000 s, train_runtime
    #     1000.16) is a 10-genome Stage B OVERFIT run: after the first epoch every .pt is in page cache, so it
    #     times a cache, not this cohort streaming cold off Lustre.
    #
    #     ⚠ MEASURE THE STEADY RATE FROM TWO TIME POINTS ON ONE JOB, NEVER FROM ONE. A single (elapsed, steps)
    #     pair divides a ONE-OFF startup -- model load plus the dataset scan, ~900 s on the comparator and more
    #     here, since this arm scans 16,330 genomes -- over however few steps have run, and early on that dwarfs
    #     the rate. One pair on 42329767_0 at 36 min gave 6.5 s/step, which is wrong, and the tell was a
    #     regression across jobs returning a NEGATIVE startup intercept. Differencing two points on the SAME job
    #     cancels startup exactly: 42329767_0 went 268 -> 412 steps in 565 s = 3.92 s/step, 42329767_1 went
    #     271 -> 411 in 565 s = 4.04, neither interval containing an evaluation. That is the steady rate, and it
    #     matches the comparator's own tqdm (4.01-4.06 s/it, flat from step 215 to 375).
    #
    #     EFFECTIVE s/step = steady + eval_runtime/eval_steps. The eval term is this arm's own, and it is the
    #     comparator's exactly: --all-train acinetobacter leaves validate byte-identical to PsA's, verified per
    #     drug (975 amikacin, 1,219 meropenem, ..., 500 levofloxacin), so there is no pooled-validate penalty.
    #     At ~0.164 s per validate genome that is 4.36 (LVX) to 4.83 (MEM) s/step effective.
    #
    #   * EPOCHS ARE NOT WHAT STOPS A RUN, AND THE 40-EPOCH CAP IS NEVER REACHED. max_steps is
    #     (train_n // 8) x 40 -- batch 1, grad-accum 8, hardcoded in finetune_amr_array.sh -- and the engine
    #     prints it: the comparator's amikacin log reads "steps/epoch: 496, max_epochs cap: 40 -> effective
    #     max_steps: 19840 (of requested 100000)". Neither arm gets near 19,840. EARLY STOPPING ends these runs,
    #     and it counts EVALUATIONS, not epochs: patience 15 x eval_steps 250 is a 3,750-STEP budget, with no
    #     epoch term in it at all. The comparator's timed runs (42045861/42045862) converged at 5,750-8,250 steps.
    #
    # So STEPS, not epochs, is the axis on which the two arms have to be matched, and the "more data buys fewer
    # epochs at a fixed wall" worry does not bite: it is a statement about a cap nothing reaches.
    #
    # THE BUDGET IS (wall - startup) / effective_s_per_step. At 33 h, taking startup at a conservative 1,800 s:
    # ~24,200 steps for MEM (the worst drug, 1,339 steps/epoch) rising to ~26,800 for LVX. Two readings of what
    # that has to cover, because it is NOT settled which one governs the best checkpoint:
    #   * step-like -- the comparator's best lands at ~6,900 steps and patience adds 3,750, so ~10,650 total.
    #     MEM headroom 2.3x.
    #   * epoch-like -- the best is about PASSES over the data, so it scales with steps/epoch: the comparator's
    #     ~6,900 steps at 615 steps/epoch is 11.2 epochs, which here is 11.2 x 1,339 = ~15,000 steps, plus the
    #     3,750 patience = ~18,750. MEM headroom 1.29x. Thin but adequate, and this is the pessimistic reading.
    # Patience is genuinely step-like (it counts evaluations); time-to-best plausibly is not. 33 h covers both.
    # MAX_EPOCHS stays 40, untouched, so warmup (10%) and the linear decay keep the same SHAPE as the
    # comparator's and only the truncation point can differ; the headroom is what keeps it out of reach. Wall
    # time is billed as USED, not requested, so the whole cost of the flat 33 h is backfill priority.
    #
    # BAND BY ABSOLUTE TRAIN SIZE IF EVER BANDING AGAIN, NOT BY THE RATIO TO THE COMPARATOR: runtime is
    # steps x s/step and steps_per_epoch tracks the ABSOLUTE number of training genomes, while the ratio says
    # only how much bigger this arm is than the one it is compared against. Levofloxacin makes it concrete --
    # ratio 2.27, which a ratio banding put in the TOP band, on one of the SMALLEST train sets here (6,153),
    # because its PsA-only cohort is small (2,710).
    #
    # There is NO wall-aware graceful stop: a TIMEOUT writes no results.json at all and needs a manual
    # --resume-from-checkpoint plus another full queue wait. That asymmetry -- too long costs queue position,
    # too short costs the entire run -- is why the headroom is 2x and not 1.2x.
    # mem 250G = 32 cores x 8,000 MB, ampere's one-GPU ceiling
    declare -A WALL=(
        [aztreonam]=33:00:00 [tobramycin]=33:00:00 [levofloxacin]=33:00:00
        [piperacillin-tazobactam]=33:00:00 [cefepime]=33:00:00 [ceftazidime]=33:00:00
        [amikacin]=33:00:00 [ciprofloxacin]=33:00:00 [imipenem]=33:00:00 [meropenem]=33:00:00)
    [[ -z ${TRAIN_TIME:-} ]] || for d in "${DRUGS_ALL[@]}"; do WALL[$d]=$TRAIN_TIME; done
    bands=$(for d in "${DRUGS_ALL[@]}"; do echo "${WALL[$d]:?no wall band for $d}"; done | sort -u)
    for wall in $bands; do
        band=(); for d in "${DRUGS_ALL[@]}"; do [[ ${WALL[$d]} == "$wall" ]] && band+=("$d"); done
        drugs=$(IFS=:; echo "${band[*]}")
        submit --array=0-$((${#band[@]} - 1))${ARRAY_CONCURRENT:+%$ARRAY_CONCURRENT} \
            --time="$wall" --job-name=pseudo-finetune \
            --export="ALL,REPO=$array_repo,EXPECT_SHA=$sha,TASK=pa_ast,DRUGS=$drugs,SPLIT_DIR=$SPLITS,SPLIT_MANIFEST_MD5=$md5,EMBEDDINGS_DIR=$ESM,OUT_ROOT=$MODELS" \
            "$array_repo/$ARRAY"
        echo "  wall $wall, drugs (array index order): ${band[*]}"
    done
    echo "models: $MODELS/<drug>/ (split tables md5-pinned: split_manifest.json $md5)"
    ;;
collect)
    uv run --no-sync python -m bacpredict.engine.finetune.collect_holdout_metrics --models-dir "$MODELS" \
        --drugs "${DRUGS_ALL[@]}" --out "$MODELS/holdout_metrics.csv"
    ;;
compare)
    # this arm against the PsA-only arm, per drug, each read from its own results.json. DESCRIPTIVE ONLY: one seed
    # per arm on one holdout draw, and §3.9 measures an ST-disjoint holdout's resistant share moving a mean 4.7
    # points between draws -- so a per-drug difference is a reading, not an effect, and the answer to a marginal
    # one is further seeds, not a wider interval on this one
    uv run --no-sync python - "$MODELS" "$BASELINE_MODELS" "${DRUGS_ALL[@]}" <<'EOF'
import json, sys
from pathlib import Path
mine, base, *drugs = sys.argv[1:]
def auroc(root, d):
    p = Path(root) / d / "results.json"
    if not p.is_file():
        return None
    r = json.loads(p.read_text())
    for block in (r.get("holdout"), r):
        if isinstance(block, dict) and "metrics" in block:
            return block["metrics"].get("auroc")
    return r.get("auroc")
print(f"{'drug':<24}{'PsA-only':>10}{'Pseudo':>10}{'delta':>8}   (holdout AUROC)")
deltas = []
for d in drugs:
    a, b = auroc(base, d), auroc(mine, d)
    if a is None or b is None:
        miss = " ".join(n for n, v in (("PsA-only", a), ("Pseudo", b)) if v is None)
        print(f"{d:<24}{'-' if a is None else f'{a:.3f}':>10}{'-' if b is None else f'{b:.3f}':>10}"
              f"{'':>8}   (no results.json: {miss})")
        continue
    deltas.append(b - a)
    print(f"{d:<24}{a:>10.3f}{b:>10.3f}{b - a:>+8.3f}")
if deltas:
    print(f"\n{len(deltas)} drugs: mean delta {sum(deltas) / len(deltas):+.3f}, "
          f"better on {sum(x > 0 for x in deltas)}, worse on {sum(x < 0 for x in deltas)}")
EOF
    ;;
*)
    sed -n '2,12p' "$0"; exit 2 ;;
esac
