#!/usr/bin/env bash
# The Pseudomonadales arm on the RANDOM holdout: arm 0's PsA draw, UNCHANGED, with every Acinetobacter genome
# added to TRAIN. One model per drug, one stage at a time, from a CSD3 login node:
#
#   bash src/bacpredict/apps/pa/scripts/train_pseudomonadales_random_holdout_models.sh splits   # -> pseudomonadales_random_holdout/splits/
#   bash .../train_pseudomonadales_random_holdout_models.sh check-splits                        # what the trainer will read, per drug
#   bash .../train_pseudomonadales_random_holdout_models.sh check-holdout-identical             # the pairing, re-read off the tables
#   ARRAY_REPO=<worktree> bash .../train_pseudomonadales_random_holdout_models.sh smoke         # Stage A: one drug, 10 genomes, one GPU
#   bash .../train_pseudomonadales_random_holdout_models.sh overfit                             # Stage B: loss -> ~0, AUROC 1
#   ARRAY_REPO=<worktree> bash .../train_pseudomonadales_random_holdout_models.sh submit        # Stage C: GPU array, one task per drug
#   bash .../train_pseudomonadales_random_holdout_models.sh collect                             # holdout metrics, every drug
#   bash .../train_pseudomonadales_random_holdout_models.sh compare                             # this arm vs arm 0, per drug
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
unset N_SAMPLES MODEL LR EVAL_STEPS MAX_EPOCHS PATIENCE THRESHOLD SEED NUM_WORKERS EXTRA_HOLDOUTS \
      TASK DRUGS SPLIT_DIR SPLIT_MANIFEST_MD5 EMBEDDINGS_DIR OUT_ROOT REPO EXPECT_SHA

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
HERE=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
# this checkout's code on the login node too, even where .venv's editable install points at another checkout
export PYTHONPATH="$HERE/src${PYTHONPATH:+:$PYTHONPATH}"
P=$ROOT/processed
ESM=$P/esm
SEED=${SEED:-1}

# --- arm 0: the holdout of record this arm is built onto -------------------------------------------------------
ARM0=${ARM0:-$P/cross_species_psaonly_v2/splits}                      # --assert-same-as: the comparator's own tables
ARM0_PIN=${ARM0_PIN:-$P/cross_species_cabbage_v2/splits_all10}        # --pin-from: the draw behind them (see header)
BASELINE_MODELS=${BASELINE_MODELS:-$P/cross_species_psaonly_v2/models}
HOLDOUT_ST=paeruginosa:155

# --- P. aeruginosa ---------------------------------------------------------------------------------------------
PA_LABELS=$P/paeruginosa_cabbage_v2/binary_ast.csv
PA_QC=$P/paeruginosa_cabbage_v2/genomes/genome_qc.csv
EXCLUDE_PA=$HERE/src/bacpredict/apps/pa/excluded_genomes.tsv
EXCLUDE_PA_V2=$HERE/src/bacpredict/apps/pa/excluded_genomes_cabbage_v2.tsv
GROUP_FILE=$HERE/src/bacpredict/apps/pa/duplicate_isolate_groups.csv

# --- Acinetobacter ---------------------------------------------------------------------------------------------
AC=$P/pseudomonadales_cabbage_v2
AC_LABELS=$AC/labels/binary_ast.csv
AC_COHORT=$AC/genomes/bakta_annotation_embedding_input_unfiltered.csv
AC_QC=$AC/genomes/genome_qc.csv

# --- this arm --------------------------------------------------------------------------------------------------
T=$P/pseudomonadales_random_holdout
SPLITS=$T/splits
PA_ELIGIBLE=$SPLITS/eligible_paeruginosa.csv        # arm 0's own union, written by `splits` (see the header)
AC_ELIGIBLE=$SPLITS/eligible_acinetobacter.csv
MODELS=$T/models
DRUGS_ALL=(amikacin cefepime ceftazidime ciprofloxacin meropenem tobramycin imipenem levofloxacin
           piperacillin-tazobactam aztreonam)
if [[ -n ${ONLY:-} ]]; then IFS=, read -r -a DRUGS_ALL <<<"$ONLY"; fi
SMOKE_DRUG=${SMOKE_DRUG:-ciprofloxacin}
JOB_NAME=pseudo-random-ft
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
    need_tables "${DRUGS_ALL[@]}"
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
    # a genuinely moved genome would hide among the noise.
    need_tables "${DRUGS_ALL[@]}"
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
smoke)
    array_repo=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run (see the header)}
    same_array_code "$array_repo"
    need_tables "$SMOKE_DRUG"
    out_root=$MODELS/smoke/$(date +%Y%m%d_%H%M%S)
    md5=$(md5sum < "$SPLITS/split_manifest.json" | cut -d' ' -f1)
    sha=$(git -C "$array_repo" rev-parse HEAD)
    submit --array=0 --time="${SMOKE_TIME:-01:00:00}" --job-name=$JOB_NAME-smoke \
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
    # the pairing is the whole premise of this arm, so it gates the submission rather than sitting in a runbook
    bash "$0" check-holdout-identical || { echo "refusing to submit: the PsA rows are not arm 0's"; exit 1; }
    no_live $JOB_NAME
    for d in "${DRUGS_ALL[@]}"; do
        [[ ! -e $MODELS/$d ]] || { echo "$MODELS/$d exists: move it aside (or set ONLY to the drugs still to run)"; exit 1; }
    done
    md5=$(md5sum < "$SPLITS/split_manifest.json" | cut -d' ' -f1)
    sha=$(git -C "$array_repo" rev-parse HEAD)
    # ⚠ ONE WALL FOR ALL TEN, AND IT IS 33 h --- the ST-disjoint sibling's analysis, which transfers because the
    # TRAIN SETS ARE THE SAME SIZE. Both arms give every Acinetobacter genome to train and keep ~63 % of PsA
    # there; only WHICH PsA genomes differ. The quantities that set the wall, each measured rather than assumed:
    #
    #   * STEADY RATE 3.92-4.04 s/step, from TWO time points on ONE job (42329767_0: 268 -> 412 steps in 565 s;
    #     _1: 271 -> 411 in 565 s), neither interval containing an evaluation. ⚠ NEVER divide elapsed by steps:
    #     one pair divides a ~900 s one-off startup over however few steps have run and gave 6.5 s/step, and the
    #     tell was a regression across jobs returning a NEGATIVE intercept. A Stage A/B smoke is worse still --- it
    #     times a WARM page cache (10 genomes), not this cohort streaming cold off Lustre.
    #     EFFECTIVE s/step = steady + eval_runtime/eval_steps, ~4.4-4.8 here.
    #
    #   * EARLY STOPPING ENDS THESE RUNS, NOT THE EPOCH CAP. max_steps is (train_n // 8) x 40 (batch 1,
    #     grad-accum 8, hardcoded in finetune_amr_array.sh) --- ~19,840 for a comparator drug --- and nothing gets
    #     near it. Patience 15 x eval_steps 250 is a 3,750-STEP budget with no epoch term at all. So STEPS, not
    #     epochs, is the axis the arms are matched on, and "more data buys fewer epochs at a fixed wall" is a
    #     statement about a cap nothing reaches.
    #
    # BUDGET = (wall - startup) / effective. At 33 h with startup a conservative 1,800 s that is ~24,000-27,000
    # steps. Arm 0's best checkpoints land ~6,900 steps; plus patience ~10,650 on the step-like reading, ~18,750
    # on the pessimistic epoch-like one. Covered either way. Wall time is billed as USED, not requested, so the
    # only cost of 33 h is backfill priority --- and a TIMEOUT writes NO results.json at all and needs a manual
    # --resume-from-checkpoint plus another full queue wait. Too long costs queue position; too short costs the
    # entire run. BAND BY ABSOLUTE TRAIN SIZE if ever banding again, never by the ratio to the comparator.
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
            --time="$wall" --job-name=$JOB_NAME \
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
    # this arm against arm 0, per drug, each read from its own results.json. DESCRIPTIVE ONLY: one seed per arm on
    # one holdout draw, so a per-drug difference is a reading, not an effect, and the answer to a marginal one is
    # further seeds, not a wider interval on this one. ⚠ BOTH PANELS ARE THE RANDOM HOLDOUT: ~89-92 % of the
    # genomes scored share an ST with train, so this says whether Acinetobacter helps WITHIN seen lineages --- it
    # says nothing about generalising to an unseen clone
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
print(f"{'drug':<24}{'arm 0':>10}{'Pseudo':>10}{'delta':>8}   (random-holdout AUROC)")
deltas = []
for d in drugs:
    a, b = auroc(base, d), auroc(mine, d)
    if a is None or b is None:
        miss = " ".join(n for n, v in (("arm 0", a), ("Pseudo", b)) if v is None)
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
