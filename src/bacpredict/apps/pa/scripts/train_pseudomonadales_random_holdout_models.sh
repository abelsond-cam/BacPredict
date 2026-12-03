#!/usr/bin/env bash
# The Pseudomonadales CENSORED-MIC arm on the RANDOM holdout: arm 0's PsA draw, UNCHANGED, with every
# Acinetobacter genome added to TRAIN. One model per drug, one stage at a time, from a CSD3 login node:
#
#   bash src/bacpredict/apps/pa/scripts/train_pseudomonadales_random_holdout_models.sh splits   # -> pseudomonadales_random_holdout/splits/
#   bash .../train_pseudomonadales_random_holdout_models.sh check-splits                        # what the trainer will read, per drug
#   bash .../train_pseudomonadales_random_holdout_models.sh check-holdout-identical             # the pairing, re-read off the tables
#   bash .../train_pseudomonadales_random_holdout_models.sh intervals                           # -> intervals/<drug>_mic_intervals.csv
#   ARRAY_REPO=<worktree> bash .../train_pseudomonadales_random_holdout_models.sh smoke         # Stage A: one drug, 10 genomes, one GPU
#   bash .../train_pseudomonadales_random_holdout_models.sh overfit                             # Stage B: loss -> ~0
#   ARRAY_REPO=<worktree> bash .../train_pseudomonadales_random_holdout_models.sh submit        # Stage C: GPU array, one task per drug
#   bash .../train_pseudomonadales_random_holdout_models.sh collect                             # holdout metrics, every drug
#   bash .../train_pseudomonadales_random_holdout_models.sh compare                             # this arm vs arm B PsA-only, per drug
#
# ⚠ ONE ARM, AND ONLY ONE (David, 2026-12-03: "MIC." / "PRIORITISE ONE MODEL TYPE. Don't try and do
# everything."). That arm is `censored_interval` --- the MIC programme's arm B, `--mic-objective censored
# --mic-cells all` at the DEFAULT sigma (censored_mic_loss.ASSAY_SIGMA_DILUTIONS, 0.5) --- because it is the
# proposed estimator and the one whose PsA-only counterpart is already trained on these exact splits. There is
# NO sigma sweep here and no second arm: train_pa_mic_models.sh owns that sweep, on its own cohort. If a second
# arm is ever wanted on this design, add it there or ask --- do not quietly widen this one.
#
# THE COMPARATOR IS ALREADY TRAINED. train_pa_mic_models.sh has BASE=cross_species_psaonly_v2, so its arms run on
# arm 0's splits --- the same tables this arm pins to --- and psaonly_mic/models/censored_interval/<drug>/ has a
# results.json for all ten drugs. So this arm needs no PsA-only counterpart run: `compare` reads that directly,
# and the contrast is Acinetobacter-in-train against the same estimator, same holdout, same loss.
#
# WHY THIS ARM EXISTS, AND WHY IT IS NOT THE ST-DISJOINT ONE (David, 2026-12-03, from his supervisor): "he is more
# interested in predicting specific genes within the large STs and ... the mechanism of resistance in the STs will
# be quite different. Thus he wouldn't expect great cross learning and is more interested in the best model
# possible for big ST's. Thus the first model we build for PsA with just one holdout ST, and the rest mixed, is
# probably the best to use and build on." The sibling arm --- train_pseudomonadales_models.sh, the ST-disjoint
# draw --- answers the opposite question (does a model transfer to a clone it has never seen) and is the one
# deprioritised by that call. Both remain; this is the one to run first.
#
# ⚠ ITS HEADLINE AUROC IS A WITHIN-SEEN-LINEAGE NUMBER, AND THAT IS DELIBERATE. On arm 0's own tables 88.7 %
# (tobramycin) to 91.8 % (meropenem) of held-out genomes share an ST with train, and arm 0 scores a mean
# AUROC +0.061 / AUPRC +0.106 / bal.acc +0.065 above the same checkpoints on the ST-disjoint holdout
# (apps/pa/ST_DISJOINT_VS_RANDOM_HOLDOUT.md; PROJECT_STATE §3.8). The gap IS the lineage signal. Keeping big
# clones in train and in holdout is the point here --- it is what "the best model possible for big STs" asks for ---
# but no number this arm produces may be reported as across-lineage generalisation. Say which holdout it is on.
#
# ⚠ THE HOLDOUT IS NOT THIS ARM'S TO DRAW. It is arm 0's draw in processed/cross_species_psaonly_v2/splits, the
# PsA rows of the balanced cross-species build, holdout_st = paeruginosa:155. Two flags keep it byte-identical and
# neither is optional:
#   * --pin-from paeruginosa=   every PsA genome takes its split from the earlier build, read at genome level from
#                               the union of that build's ten tables. Nothing about PsA is re-drawn, so no RNG has
#                               to reproduce through arm 0's provenance.
#   * --assert-same-as paeruginosa=   checks the written result against that same build's tables, row for row and
#                               character for character, before anything lands. If it fails, the arm is not
#                               comparable and nothing is written. That is the point of it.
#
# ⚠ BOTH FLAGS POINT AT THE DRAW, NOT AT arm 0, AND THAT IS NOT A WEAKENING. arm 0's own tables cannot serve
# either flag, for two reasons found by running it (2026-12-03):
#   * read_pins refuses a source whose split_manifest.json has no `arguments` block, because it must check the
#     source's n_folds/fold (validate is fold `fold` of `n_folds`, so a pinned validate means nothing under
#     another fold). arm 0's manifest is DERIVED --- keys `source`, `rule`, `drugs` --- as is the balanced build's
#     above it.
#   * arm 0's tables were written by that derivation, not by this builder, so they differ from anything the
#     builder can emit in two ways that never reach a model: ast_label is float-formatted (`1.0`, where
#     format_label writes `1`), and rows whose label is AMBIGUOUS were dropped. Nine such cells exist across the
#     ten drugs --- eight `0.5` and one `0.333...`, i.e. genomes whose AST tests conflict. load_splits keeps only
#     clean 0/1 rows (load_splits.py: "Only clean 0/1 ast_label rows are kept"), so the trainer never sees one
#     either way, and `--assert-same-as arm 0` fails on all nine plus every label string.
# The draw itself is cross_species_cabbage_v2/splits_all10 (n_folds 5, fold 0, seed 1, holdout_sts
# paeruginosa:155, itself pinned from the v1 paeruginosa/splits), it IS builder output, and its PsA rows are
# identical to arm 0's --- verified as the union of each build's ten tables, 9,017 genomes, same st_key and same
# split for every one. So the builder asserts against the draw, exactly; and `check-holdout-identical` then
# verifies the pairing against arm 0 ITSELF through load_splits, which is what the trainer will actually read.
# RUN IT: `submit` runs it for you and refuses on a failure. If either directory is ever rebuilt, this arm is
# invalid until rebuilt too.
# THE ELIGIBLE LIST IS ARM 0's, NOT THE COHORT'S, and that is a deliberate 0.3 % cut: cross_species_cabbage_v2's
# eligible_paeruginosa.csv holds 9,044 genomes, of which 27 appear in no arm-0 table although all 27 carry labels
# (213 label cells across the ten drugs). Were they left in they would be DRAWN, this arm's PsA rows would not
# equal arm 0's, and every comparison --- to arm 0's binary models and to the MIC arms, which share these splits ---
# would stop being a pairing. splits/ therefore writes eligible_paeruginosa.csv as the union of arm 0's own tables.
#
# ⚠ holdout_st (ST155) IS KEPT, AND IT IS NOT A COMPARATOR. --pin-from refuses a pinned holdout_st genome whose ST
# is not in this build's --holdout-st, so reproducing arm 0 requires it. As a MEASURE it was retired on 2026-12-02:
# one sequence type on all ten drugs is one sampling unit and cannot estimate across-lineage variance
# (ST_DISJOINT_VS_RANDOM_HOLDOUT.md). Its eval_scores_holdout_st.npz is written; do not quote it as generalisation.
#
# WHY Acinetobacter IS TRAIN-ONLY (David, 2026-12-03). --all-train acinetobacter sends every Acinetobacter genome
# to train, so holdout and validate stay exactly PsA's and the comparison to arm 0 is a pairing: the only question
# this arm answers is whether Acinetobacter helps the PsA model. The cost is that A. baumannii ST2 --- 4,032
# genomes, by far the largest lineage in the cohort --- is never scored. A split Acinetobacter would measure it,
# and would be a different arm.
#
# WHY Acinetobacter NEEDS NO --exclude AND NO --groups. Neither file exists for this cohort, and being train-only
# is what makes that safe: duplicate isolates under several accessions, and the genomes MLST cannot type, can only
# ever land in train, where neither can leak into a holdout they are barred from.
#
# ⚠ DELIBERATELY UNBALANCED. Acinetobacter is the more resistant cohort on every drug, so this arm shifts the
# TRAINING prevalence; the holdout's is untouched, being PsA's own. Any thinning is a SEPARATE, LATER step applied
# to the written tables --- never a flag here. Do not add one without asking: which distribution the estimator
# trains on is a decision, not an implementation detail.
#
# Training is engine/finetune/scripts/finetune_amr_array.sh, the same trainer, pinning and guards as
# train_pa_models.sh -- read its header for ARRAY_REPO, EXPECT_SHA and the split-manifest md5 pin.
#
# Settings: SMOKE_DRUG (default ciprofloxacin), ONLY (comma-separated subset for submit/collect/compare),
# ARRAY_CONCURRENT (a %N throttle on the array), SMOKE_TIME / TRAIN_TIME (walls), OVERWRITE=1 (let the builder
# replace tables whose content differs: every model trained on the old tables is then invalid).
set -euo pipefail

# What the array reads from the environment (sbatch --export=ALL) must come from this driver, not a stale login shell
unset N_SAMPLES MODEL LR EVAL_STEPS MAX_STEPS MAX_EPOCHS PATIENCE THRESHOLD SEED NUM_WORKERS EXTRA_HOLDOUTS \
      TASK DRUGS SPLIT_DIR SPLIT_MANIFEST_MD5 EMBEDDINGS_DIR OUT_ROOT REPO EXPECT_SHA \
      MIC_OBJECTIVE MIC_DIR MIC_CELLS MIC_SIGMA MIC_SIGMA_LR

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
HERE=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
# this checkout's code on the login node too, even where .venv's editable install points at another checkout
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
P=$ROOT/processed
ESM=$P/esm
SEED=${SEED:-1}

# --- arm 0: the holdout of record this arm is built onto -------------------------------------------------------
ARM0=${ARM0:-$P/cross_species_psaonly_v2/splits}                      # the holdout of record; the pairing is against it
ARM0_PIN=${ARM0_PIN:-$P/cross_species_cabbage_v2/splits_all10}        # --pin-from/--assert-same-as (see header)
HOLDOUT_ST=paeruginosa:155

# --- the one arm: the MIC programme's arm B, on arm 0's splits ---------------------------------------------------
MIC_ARM=censored_interval
MIC_OBJECTIVE=censored
MIC_CELLS=all
# the PsA-only counterpart of exactly this arm, already trained (train_pa_mic_models.sh, BASE=cross_species_psaonly_v2)
BASELINE_MODELS=${BASELINE_MODELS:-$P/psaonly_mic/models/$MIC_ARM}

# --- P. aeruginosa ---------------------------------------------------------------------------------------------
PA_LABELS=$P/paeruginosa_cabbage_v2/binary_ast.csv
PA_QC=$P/paeruginosa_cabbage_v2/genomes/genome_qc.csv
PA_TESTS=$P/paeruginosa_cabbage_v2/ast_tests_called.parquet
PA_SPECIES="Pseudomonas aeruginosa"
EXCLUDE_PA=$HERE/src/bacpredict/apps/pa/excluded_genomes.tsv
EXCLUDE_PA_V2=$HERE/src/bacpredict/apps/pa/excluded_genomes_cabbage_v2.tsv
GROUP_FILE=$HERE/src/bacpredict/apps/pa/duplicate_isolate_groups.csv

# --- Acinetobacter ---------------------------------------------------------------------------------------------
AC=$P/pseudomonadales_cabbage_v2
AC_LABELS=$AC/labels/binary_ast.csv
AC_COHORT=$AC/genomes/bakta_annotation_embedding_input_unfiltered.csv
AC_QC=$AC/genomes/genome_qc.csv
AC_TESTS=$AC/labels/ast_tests_called.parquet

# --- this arm --------------------------------------------------------------------------------------------------
T=$P/pseudomonadales_random_holdout
SPLITS=$T/splits
PA_ELIGIBLE=$SPLITS/eligible_paeruginosa.csv        # arm 0's own union, written by `splits` (see the header)
AC_ELIGIBLE=$SPLITS/eligible_acinetobacter.csv
INTERVALS=$T/intervals
MODELS=$T/models/$MIC_ARM
DRUGS_ALL=(amikacin cefepime ceftazidime ciprofloxacin meropenem tobramycin imipenem levofloxacin
           piperacillin-tazobactam aztreonam)
if [[ -n ${ONLY:-} ]]; then IFS=, read -r -a DRUGS_ALL <<<"$ONLY"; fi
SMOKE_DRUG=${SMOKE_DRUG:-ciprofloxacin}
JOB_NAME=pseudo-mic-ft
TASK_LABEL=pa_mic_ast
ARRAY=src/bacpredict/engine/finetune/scripts/finetune_amr_array.sh
# what the array runs in ARRAY_REPO: it must be this driver's own copy of each (same_array_code)
ARRAY_CODE=("$ARRAY" src/bacpredict/engine/finetune/finetune_amr.py src/bacpredict/engine/finetune/datasets.py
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

# the split tables and the manifest. The stages that run BEFORE intervals use this one
need_split_tables() {
    local d
    [[ -s $SPLITS/split_manifest.json ]] || { echo "no $SPLITS/split_manifest.json: run splits first"; exit 1; }
    for d in "$@"; do [[ -s $SPLITS/${d}_split.csv ]] || { echo "no $SPLITS/${d}_split.csv: run splits"; exit 1; }; done
}

need_tables() {  # the above AND the interval tables: everything the trainer reads
    local d
    need_split_tables "$@"
    for d in "$@"; do
        [[ -s $INTERVALS/${d}_mic_intervals.csv ]] || { echo "no $INTERVALS/${d}_mic_intervals.csv: run intervals"; exit 1; }
    done
}

latest_smoke() {
    [[ -s $MODELS/smoke/LATEST ]] || { echo "no $MODELS/smoke/LATEST: run smoke first" >&2; exit 1; }
    cat "$MODELS/smoke/LATEST"
}

case "${1:-}" in
splits)
    for f in "$PA_LABELS" "$PA_QC" "$AC_LABELS" "$AC_COHORT" "$AC_QC" \
             "$EXCLUDE_PA" "$EXCLUDE_PA_V2" "$GROUP_FILE"; do
        [[ -s $f ]] || { echo "no $f"; exit 1; }
    done
    [[ -s $ARM0/split_manifest.json ]] || {
        echo "no $ARM0/split_manifest.json: arm 0's tables are the holdout of record and this arm asserts against them"
        exit 1; }
    [[ -s $ARM0_PIN/split_manifest.json ]] || {
        echo "no $ARM0_PIN/split_manifest.json: that is the draw this arm pins PsA from (see the header for why it"
        echo "is not $ARM0 itself)"; exit 1; }
    mkdir -p "$SPLITS"
    # Two eligible lists, each written only when it changes (their md5s go into the manifest):
    #   paeruginosa   = the union of arm 0's ten tables, NOT the cohort's eligible list. See the header: the 27
    #                   cohort genomes arm 0 does not hold are labelled, so leaving them in would have them DRAWN
    #                   and would break the pairing.
    #   acinetobacter = the Acinetobacter cohort's genomes, every one of which must have a .pt. Run
    #                   build_acinetobacter_embeddings.sh check first if this refuses.
    # NOT `python -I`: that ignores PYTHONPATH, so the import would come from whatever checkout the shared
    # .venv's editable install points at
    uv run --no-sync python - "$ARM0" "$AC_COHORT" "$ESM" "$PA_ELIGIBLE" "$AC_ELIGIBLE" <<'EOF'
import os, sys
from pathlib import Path
import pandas as pd

arm0, cohort, esm, pa_out, ac_out = sys.argv[1:6]

def write_if_changed(samples, out, what):
    text = "Sample\n" + "".join(f"{s}\n" for s in samples)
    if not os.path.exists(out) or open(out).read() != text:
        tmp = f"{out}.{os.getpid()}.part"
        with open(tmp, "w") as fh:
            fh.write(text)
        os.replace(tmp, out)
    print(f"eligible: {len(samples)} {what} -> {out}")

tables = sorted(Path(arm0).glob("*_split.csv"))
if not tables:
    sys.exit(f"no *_split.csv in {arm0}")
pa = set()
for t in tables:
    pa |= set(pd.read_csv(t, usecols=["Sample"], dtype=str)["Sample"])
write_if_changed(sorted(pa), pa_out, f"P. aeruginosa genomes, the union of arm 0's {len(tables)} tables")

ac = sorted(pd.read_csv(cohort, dtype={"Sample": str})["Sample"])
missing = [s for s in ac if not (Path(esm) / f"{s}_esm_embeddings.pt").exists()]
if missing:
    sys.exit(f"{len(missing)} of {len(ac)} cohort genomes have no .pt in {esm}: {missing[:10]}")
write_if_changed(ac, ac_out, "Acinetobacter genomes, each with a .pt")
EOF
    uv run --no-sync python -m bacpredict.engine.splits.build_amr_holdout_splits \
        --species "paeruginosa=$PA_LABELS,$PA_ELIGIBLE,$PA_QC" \
        --species "acinetobacter=$AC_LABELS,$AC_ELIGIBLE,$AC_QC" \
        --holdout-st "paeruginosa=$HOLDOUT_ST" \
        --all-train acinetobacter \
        --exclude "$EXCLUDE_PA" --exclude "$EXCLUDE_PA_V2" --groups "$GROUP_FILE" \
        --pin-from "paeruginosa=$ARM0_PIN" \
        --assert-same-as "paeruginosa=$ARM0_PIN" \
        --seed "$SEED" --drugs "${DRUGS_ALL[@]}" --out-dir "$SPLITS" ${OVERWRITE:+--overwrite}
    ;;
check-splits)
    need_split_tables "${DRUGS_ALL[@]}"
    # exactly the trainer's own read (resolve_split_table, missing_embeddings), then the three things this arm has
    # to be true for: every Acinetobacter row is train, the scored holdout is PsA ONLY, and holdout_st is a
    # NON-empty block of ST155 alone (unlike the ST-disjoint sibling, where an empty one is correct)
    uv run --no-sync python - "$SPLITS" "$ESM" "$HOLDOUT_ST" "${DRUGS_ALL[@]}" <<'EOF'
import sys
import pandas as pd
from bacpredict.engine.finetune.finetune_amr import missing_embeddings, resolve_split_table
splits, esm, holdout_st, *drugs = sys.argv[1:]
bad = 0
# stat each sample ONCE, not once per drug: the Acinetobacter genomes are in all ten tables, so the naive loop
# makes ~74k redundant cold stats on Lustre (~28 ms each) and takes tens of minutes. The engine is not at fault --
# missing_embeddings is called once per training run there; it takes a sample_ids list, so the union is one call
needed = set()
print(f"{'drug':<24}{'train':>8}{'of which Ac':>13}{'valid':>7}{'hold':>7}{'hold %R':>9}{'hold_st':>9}")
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
    hst = t[t["split"] == "holdout_st"]
    sts = sorted(set(hst["st_key"]))
    if not len(hst) or sts != [holdout_st]:
        print(f"FAIL {d}: holdout_st is {len(hst)} rows with st_key {sts}, expected a non-empty [{holdout_st}]")
        bad += 1
    s = resolve_split_table(f"{splits}/{d}_split.csv")
    pct = 100 * sum(s.label_map[i] for i in s.holdout) / len(s.holdout) if s.holdout else float("nan")
    needed.update(s.train + s.validate + s.holdout)
    print(f"{d:<24}{len(s.train):>8}{len(ac):>13}{len(s.validate):>7}{len(s.holdout):>7}{pct:>9.1f}{len(hst):>9}")
miss = missing_embeddings(sorted(needed), esm)
bad += bool(miss)
print(f"\nembeddings: {len(needed)} distinct genomes across the ten tables, {len(miss)} without a .pt {miss[:5]}")
print("check-splits: PASS" if not bad else "check-splits: FAIL")
sys.exit(1 if bad else 0)
EOF
    ;;
check-holdout-identical)
    # THE PAIRING, AND THE ONE GATE THAT MATTERS. --assert-same-as compared this build against the DRAW; this
    # compares it against arm 0 itself, the arm whose numbers these will sit beside. It reads both through
    # load_splits -- the trainer's own reader, which keeps only clean 0/1 ast_label rows -- so it compares what
    # the model will actually see, not CSV text. That is deliberate: arm 0's tables float-format their labels and
    # have had ambiguous rows dropped, neither of which reaches a model, and a text comparison fails on both while
    # a genuinely moved genome would hide among the noise. It gates `submit`, so it must not itself require the
    # interval tables: those are built after it, from these very splits.
    need_split_tables "${DRUGS_ALL[@]}"
    uv run --no-sync python - "$SPLITS" "$ARM0" "${DRUGS_ALL[@]}" <<'EOF'
import sys
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits
mine, base, *drugs = sys.argv[1:]
bad = 0
print(f"{'drug':<24}{'arm 0':>8}{'here':>8}{'train':>8}{'valid':>7}{'hold':>7}{'hold_st':>9}  verdict")
for d in drugs:
    a_lab, a_tr, a_va, a_ho = load_splits(f"{base}/{d}_split.csv")
    b_lab, b_tr, b_va, b_ho = load_splits(f"{mine}/{d}_split.csv")
    a_st, b_st = (load_split_ids(f"{p}/{d}_split.csv", "holdout_st") for p in (base, mine))
    # this arm adds Acinetobacter to TRAIN only, so train is a superset and the other three must be equal sets.
    # Labels are compared on the genomes both hold, by value: a label that changed is a relabel, not a re-split
    pa = set(a_lab)
    why = []
    if not set(a_tr) <= set(b_tr):
        why.append(f"{len(set(a_tr) - set(b_tr))} of arm 0's train genomes are not train here")
    if set(b_tr) & pa != set(a_tr):
        why.append(f"train holds {len(set(b_tr) & pa - set(a_tr))} PsA genome(s) arm 0 does not")
    for name, x, y in (("validate", a_va, b_va), ("holdout", a_ho, b_ho), ("holdout_st", a_st, b_st)):
        if set(x) != set(y):
            why.append(f"{name} differs by {len(set(x) ^ set(y))} genome(s)")
    moved = [s for s in pa & set(b_lab) if a_lab[s] != b_lab[s]]
    if moved:
        why.append(f"{len(moved)} label(s) differ, e.g. {moved[:3]}")
    bad += bool(why)
    print(f"{d:<24}{len(a_lab):>8}{len(b_lab):>8}{len(b_tr):>8}{len(b_va):>7}{len(b_ho):>7}{len(b_st):>9}  "
          f"{'identical' if not why else 'FAIL: ' + '; '.join(why)}")
print("\nholdout pairing: PASS" if not bad else "\nholdout pairing: FAIL")
sys.exit(1 if bad else 0)
EOF
    ;;
intervals)
    # ⚠ TWO SOURCES, ONE TABLE PER DRUG. mic_intervals takes a single --tests parquet, and the two species have
    # separate ones with DIFFERENT breakpoints (Acinetobacter's are apps/pa/acinetobacter_breakpoints.csv, already
    # baked into its ast_tests_called.parquet as a per-row r_gt_mg_l; mic_intervals.py reads that column in
    # preference to --breakpoints, so neither run needs the flag). So each is built into its own directory and the
    # two are concatenated. The written bounds are in log2 units SHIFTED BY -log2(r_gt), i.e. 0 is that species'
    # own R breakpoint -- which is exactly what makes two species' rows poolable in one table at all.
    # --species restricts the PsA run; the Acinetobacter one is NOT restricted, because its cohort is the whole
    # genus (A. baumannii 40,896 tests, pittii 871, haemolyticus 300, and a tail), not one species.
    need_split_tables "${DRUGS_ALL[@]}"
    for f in "$PA_TESTS" "$AC_TESTS"; do [[ -s $f ]] || { echo "no $f"; exit 1; }; done
    if [[ -z ${OVERWRITE:-} ]]; then
        for d in "${DRUGS_ALL[@]}"; do
            [[ ! -e $INTERVALS/${d}_mic_intervals.csv ]] || {
                echo "$INTERVALS/${d}_mic_intervals.csv exists: set OVERWRITE=1 to rebuild (every model trained"
                echo "on the old table is then invalid)"; exit 1; }
        done
    fi
    mkdir -p "$INTERVALS/by_species/paeruginosa" "$INTERVALS/by_species/acinetobacter"
    uv run --no-sync python -m bacpredict.engine.ast_labels.mic_intervals \
        --tests "$PA_TESTS" --split-dir "$SPLITS" --species "$PA_SPECIES" \
        --drugs "${DRUGS_ALL[@]}" --out-dir "$INTERVALS/by_species/paeruginosa"
    uv run --no-sync python -m bacpredict.engine.ast_labels.mic_intervals \
        --tests "$AC_TESTS" --split-dir "$SPLITS" \
        --drugs "${DRUGS_ALL[@]}" --out-dir "$INTERVALS/by_species/acinetobacter"
    # concatenate, and refuse rather than merge if a Sample came out of both: that would mean one genome was
    # typed as each species, and a silently de-duplicated row is a label we cannot account for
    uv run --no-sync python - "$INTERVALS" "${DRUGS_ALL[@]}" <<'EOF'
import sys
from pathlib import Path
import pandas as pd
out, *drugs = sys.argv[1:]
out = Path(out)
print(f"{'drug':<24}{'PsA':>8}{'Acineto':>9}{'total':>8}")
for d in drugs:
    parts = {}
    for sp in ("paeruginosa", "acinetobacter"):
        p = out / "by_species" / sp / f"{d}_mic_intervals.csv"
        if not p.is_file():
            sys.exit(f"{p} missing: the {sp} mic_intervals run did not write {d}")
        parts[sp] = pd.read_csv(p, dtype={"Sample": str})
    cols = [list(v.columns) for v in parts.values()]
    if cols[0] != cols[1]:
        sys.exit(f"{d}: the two interval tables have different columns {cols}")
    both = set(parts["paeruginosa"].Sample) & set(parts["acinetobacter"].Sample)
    if both:
        sys.exit(f"{d}: {len(both)} Sample(s) are in BOTH species' interval tables, e.g. {sorted(both)[:5]}")
    merged = pd.concat(parts.values(), ignore_index=True).sort_values("Sample").reset_index(drop=True)
    merged.to_csv(out / f"{d}_mic_intervals.csv", index=False, lineterminator="\n")
    print(f"{d:<24}{len(parts['paeruginosa']):>8}{len(parts['acinetobacter']):>9}{len(merged):>8}")
print(f"\n-> {out}/<drug>_mic_intervals.csv")
EOF
    ;;
smoke)
    array_repo=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run (see the header)}
    same_array_code "$array_repo"
    need_tables "$SMOKE_DRUG"
    out_root=$MODELS/smoke/$(date +%Y%m%d_%H%M%S)
    md5=$(md5sum < "$SPLITS/split_manifest.json" | cut -d' ' -f1)
    sha=$(git -C "$array_repo" rev-parse HEAD)
    submit --array=0 --time="${SMOKE_TIME:-01:00:00}" --job-name=$JOB_NAME-smoke \
        --export="ALL,REPO=$array_repo,EXPECT_SHA=$sha,TASK=$TASK_LABEL,DRUGS=$SMOKE_DRUG,SPLIT_DIR=$SPLITS,SPLIT_MANIFEST_MD5=$md5,EMBEDDINGS_DIR=$ESM,OUT_ROOT=$out_root,MIC_DIR=$INTERVALS,MIC_OBJECTIVE=$MIC_OBJECTIVE,MIC_CELLS=$MIC_CELLS,N_SAMPLES=10,PATIENCE=1000" \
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
    # the pairing is the whole premise of this arm, so it gates the submission rather than sitting in a runbook
    bash "$0" check-holdout-identical || { echo "refusing to submit: the PsA rows are not arm 0's"; exit 1; }
    no_live $JOB_NAME
    for d in "${DRUGS_ALL[@]}"; do
        [[ ! -e $MODELS/$d ]] || { echo "$MODELS/$d exists: move it aside (or set ONLY to the drugs still to run)"; exit 1; }
    done
    md5=$(md5sum < "$SPLITS/split_manifest.json" | cut -d' ' -f1)
    sha=$(git -C "$array_repo" rev-parse HEAD)
    # ⚠ ONE WALL FOR ALL TEN, AND IT IS 24 h. The PsA-only counterpart of THIS arm runs at 18 h
    # (train_pa_mic_models.sh), sized on arms 0'/A actually taking 7:38-11:35 at a steady 4.7-5.1 s/step, with
    # arm B's worst drug projected to ~9,650 steps = ~13.1 h. Two things move that here, in opposite directions:
    #
    #   * MORE DATA PER EPOCH, ~2.2x. Its train sets are 4,030-4,822 cells; this arm's are 4,693 (aztreonam) to
    #     10,621 (meropenem) once Acinetobacter is added -- PsA train plus the whole Acinetobacter cohort. With
    #     batch 1 and grad-accum 8 hardcoded, steps/epoch is train_n // 8, so it scales with that directly.
    #
    #   * BUT EARLY STOPPING COUNTS EVALUATIONS, NOT EPOCHS. Patience 15 x eval_steps 250 is a 3,750-STEP budget
    #     with no epoch term in it, and the max_steps cap ((train_n // 8) x 40) is never reached. So whether more
    #     data costs more WALL turns on whether time-to-best is step-like or epoch-like, which is NOT settled:
    #       - step-like  -> best still ~6,900 steps, +3,750 patience = ~10,650 steps = ~14 h. 24 h is 1.7x.
    #       - epoch-like -> best scales with steps/epoch, ~2.2x to ~15,000, +3,750 = ~18,750 = ~25 h. 24 h is
    #         marginally SHORT on the worst drug under the pessimistic reading, and that is the accepted risk.
    #
    # WHY NOT 33 h, WHICH WOULD COVER BOTH. Because it would not run. The MIC driver records four jobs asking
    # 35 h given start estimates a day out while the same jobs at 12 h started within five minutes, and the
    # queue is worse now (ampere: 51 of 74 allocated, 17 in maint, 35 pending jobs above ours at QOS 5000 to our
    # 500). A wall that never starts produces nothing; David's instruction is to get the main results out under
    # exactly this congestion. 24 h is the largest ask that still looks like a schedulable job.
    #
    # ⛔ THE FAILURE MODE IS RECOVERABLE AND THAT IS WHY THIS TRADE IS TAKEABLE. A TIMEOUT writes NO results.json,
    # but finetune_amr --resume-from-checkpoint resumes AND preserves the early-stopping counter, so a drug that
    # overruns costs one resubmission and a queue wait, not the run. Do not rely on it -- but it is the reason
    # 24 h beats 33 h here rather than the other way round.
    # mem 250G = 32 cores x 8,000 MB, ampere's one-GPU ceiling
    wall=${TRAIN_TIME:-24:00:00}
    drugs=$(IFS=:; echo "${DRUGS_ALL[*]}")
    submit --array=0-$((${#DRUGS_ALL[@]} - 1))${ARRAY_CONCURRENT:+%$ARRAY_CONCURRENT} \
        --time="$wall" --job-name=$JOB_NAME \
        --export="ALL,REPO=$array_repo,EXPECT_SHA=$sha,TASK=$TASK_LABEL,DRUGS=$drugs,SPLIT_DIR=$SPLITS,SPLIT_MANIFEST_MD5=$md5,EMBEDDINGS_DIR=$ESM,OUT_ROOT=$MODELS,MIC_DIR=$INTERVALS,MIC_OBJECTIVE=$MIC_OBJECTIVE,MIC_CELLS=$MIC_CELLS" \
        "$array_repo/$ARRAY"
    echo "  arm $MIC_ARM (--mic-objective $MIC_OBJECTIVE --mic-cells $MIC_CELLS, default sigma), wall $wall"
    echo "  drugs (array index order): ${DRUGS_ALL[*]}"
    echo "models: $MODELS/<drug>/ (split tables md5-pinned: split_manifest.json $md5)"
    echo "comparator (already trained, NOT re-run): $BASELINE_MODELS/<drug>/results.json"
    ;;
collect)
    uv run --no-sync python -m bacpredict.engine.finetune.collect_holdout_metrics --models-dir "$MODELS" \
        --drugs "${DRUGS_ALL[@]}" --out "$MODELS/holdout_metrics.csv"
    ;;
compare)
    # this arm against its PsA-only counterpart --- the SAME arm (censored_interval), the SAME holdout, the same
    # loss and sigma --- so the only thing that differs is Acinetobacter in train. Each read from its own
    # results.json. DESCRIPTIVE ONLY: one seed per arm on one holdout draw, so a per-drug difference is a reading,
    # not an effect, and the answer to a marginal one is further seeds, not a wider interval on this one.
    # ⚠ BOTH PANELS ARE THE RANDOM HOLDOUT: ~89-92 % of the genomes scored share an ST with train, so this says
    # whether Acinetobacter helps WITHIN seen lineages --- it says nothing about generalising to an unseen clone.
    # ⚠ AUROC is the R/S read-out of a model trained on the MIC likelihood; the MIC-scale metrics are in each
    # results.json beside it and are what arm B is actually for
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
print(f"{'drug':<24}{'PsA-only':>10}{'Pseudo':>10}{'delta':>8}   (random-holdout AUROC, arm censored_interval)")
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
