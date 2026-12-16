#!/usr/bin/env bash
# Stage A of the gene-subset arm: does pooling only the selected genes beat pooling all ~6,400?
# Frozen ESM-C means through the pinned logistic head — no Bacformer, no GPU. The argument, the cohort
# and the read-outs are apps/pa/gene_subset_prediction_methods.md; state is PROJECT_STATE.md.
#
# Run from a login node, from a detached worktree at the SHA to run (ARRAY_REPO, shared .venv linked):
#
#   ARRAY_REPO=<worktree> bash src/bacpredict/apps/pa/scripts/run_pa_gene_subset_heads.sh <stage>
#
#   gate          Read the split table through load_splits and print every split's size against what
#                 PROJECT_STATE records. Costs seconds; run it first. Exits 1 on a mismatch.
#   rank          CPU: the per-node screen over every node, on THIS cohort's train split, into this
#                 cohort's own linear_heads directory. Delegates to run_pa_node_linear_heads.sh.
#   concat        CPU: mean vs concatenation over the same two named sets (gyrA+gyrB, gyrA+gyrB+parC),
#                 both with the L2 penalty selected on validate. Answers whether the gain from adding a
#                 gene needs the weights tied or only added — concat is the ceiling of any additive use
#                 of a set, so it is what an interaction claim must clear. NOT comparable with `heads`.
#   onehot        CPU: the ARDaP presence/absence comparator over the same gene sets — the catalogue's
#                 calls one-hot, with and without pairwise products. Says whether a continuous ESM
#                 embedding of gyrA/gyrB/parC carries anything the catalogue's calls for those genes
#                 do not. Same penalty rule as `concat`, so its rows read beside that stage's.
#   heads         CPU: the four arms — pool_gyra, pool_fq3, pool_top100, pool_allgenes — each fitted on
#                 train and scored on holdout, test_thinned and holdout_st.
#   collect       Concatenate the arms' tables into one, beside a provenance list.
#
# ⛔ WHY THIS DRIVER SETS PA_HEADS_OUT, AND WHY THAT MATTERS
# run_pa_node_linear_heads.sh writes to $PA_HEADS_OUT/<drug>/<store><_imputed_zero>. That path encodes the
# drug, the store and the absence mode — but NOT the split table. Two cohorts' screens therefore collide at
# one path, and the second silently overwrites the first with a ranking fitted on different genomes. The
# unthinned ciprofloxacin ranking at paeruginosa_cabbage_v2/linear_heads is a verified artifact of record
# (PROJECT_STATE §3.9), so this driver points PA_HEADS_OUT inside the cohort directory and `rank` refuses to
# write into a directory whose existing build summary names a different split table.
#
# The head is the pinned one (segment_amr_lr/fit_lr.LOGREG_KW): standardise, L2 logistic, C=1, lbfgs, no
# class weights. Only the feature set differs between the arms, which is what makes them comparable.
#
# ⚠ Selection and the store. The top-100 set is taken from THIS cohort's `rank` output, by its train
# out-of-fold column, so the holdout never takes part in choosing it. The store must be the one the Nuna
# table was built on — esm_with_pseudogenes for PsA — or every node picks up a neighbouring gene's vector.
#
# Overrides: PA_SPLITS, PA_ESM_DIR, PA_NUNA, PA_DRUG, PA_SUBSET_OUT, PA_TOP_N, PA_SUBSET_LOGS,
# HEADS_TIME, HEADS_MEM, SUBSET_TIME, SUBSET_MEM.
# Cluster: BACPREDICT_{CPU_ACCOUNT,CPU_PARTITION,LOGS} — CSD3's when unset, Codon's from its profile. On
# Codon `-t` and `--mem` are mandatory (a job without either is refused) and anything over 4 h leaves the
# `short` partition, which is the difference between starting now and starting in days.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
HERE=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
ARRAY_REPO=${ARRAY_REPO:-$HERE}
PY="$ARRAY_REPO/.venv/bin/python"

DRUG=${PA_DRUG:-ciprofloxacin}
COHORT_DIR=${PA_COHORT_DIR:-$ROOT/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6}
SPLITS=${PA_SPLITS:-$COHORT_DIR/splits}
SPLIT_TABLE=$SPLITS/${DRUG}_split.csv
ESM=${PA_ESM_DIR:-$ROOT/processed/esm_with_pseudogenes}
NUNA=${PA_NUNA:-$ROOT/processed/paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet}
HEADS_OUT=${PA_HEADS_OUT:-$COHORT_DIR/linear_heads}
SUBSET_OUT=${PA_SUBSET_OUT:-$COHORT_DIR/gene_subset_heads}
RANKING=$HEADS_OUT/$DRUG/esm_imputed_zero/per_node_lr_${DRUG}.csv
TOP_N=${PA_TOP_N:-100}
NAMED_NODES=${PA_NAMED_NODES:-1762 3116 2204}   # gyrA, gyrB, parC (Nuna L7n00) — verified against PAO1
LOGS=${PA_SUBSET_LOGS:-${BACPREDICT_LOGS:-/rds/user/dca36/hpc-work/logs}}
CPU_PARTITION=${BACPREDICT_CPU_PARTITION-icelake-himem}
CPU_FLAGS=(--account="${BACPREDICT_CPU_ACCOUNT:-FLOTO-PROJECT-K-SL2-CPU}"
           ${CPU_PARTITION:+--partition="$CPU_PARTITION"})
SUBSET_TIME=${SUBSET_TIME:-02:00:00}
# The ARDaP comparator reads two parquets and fits a <100-column head: seconds, and nothing like the
# embedding arms' per-genome .pt reads.
HIT_TAGS=${PA_HIT_TAGS:-$ROOT/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9/ardap_hit_tags.parquet}
ARDAP_CALLS=${PA_ARDAP_CALLS:-$ROOT/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9/ardap_calls.parquet}
ONEHOT_TIME=${ONEHOT_TIME:-00:30:00}
ONEHOT_MEM=${ONEHOT_MEM:-16G}
SUBSET_MEM=${SUBSET_MEM:-64G}
SUBSET_CPUS=${SUBSET_CPUS:-8}

read -r -a NAMED_ARR <<<"$NAMED_NODES"
GYRA=${NAMED_ARR[0]}
GYRB=${NAMED_ARR[1]}
PARC=${NAMED_ARR[2]}
GYRA_GYRB="${NAMED_ARR[0]} ${NAMED_ARR[1]}"
FQ3=$(IFS=,; echo "${NAMED_ARR[*]}")
# The penalty grid for the `concat` stage only. Concatenation is len(nodes) times wider than the mean,
# so at a FIXED C the two differ in regularisation as well as in representation and the comparison is
# unattributable. Both sides of that stage therefore select C on validate — never on a read-out.
PENALTY_GRID=${PA_PENALTY_GRID:-0.001 0.01 0.1 1 10 100}

die() { echo "ERROR: $*" >&2; exit 1; }

resource_line() {  # resource_line <jobid> <name> <mem> <cores> <wall> — printed at submit, per CLAUDE.md
    printf 'JOB %s %-22s | CPU    | mem=%-5s | cores=%-3s | wall=%s | %s\n' \
        "$1" "$2" "$3" "$4" "$5" "${CPU_PARTITION:-<plugin routes>}"
}

preflight() {
    [[ -s $SPLIT_TABLE ]] || die "no split table at $SPLIT_TABLE"
    [[ -d $ESM ]] || die "no embedding store at $ESM"
    [[ -s $NUNA ]] || die "no Nuna assignment table at $NUNA"
    [[ -x $PY ]] || die "no interpreter at $PY (link the shared .venv into the worktree)"
    case $ESM in *_with_pseudogenes) ;; *)
        die "$ESM is not the pseudogene-inclusive store the PsA Nuna table was built on — every node would
             read a neighbouring gene's vector. Override PA_ESM_DIR deliberately if that is really intended." ;;
    esac
    mkdir -p "$LOGS"
}

# ---------------------------------------------------------------------------------------- stages

stage_gate() {
    # The split-reader gate. Reads through load_splits and nothing else, and prints what PROJECT_STATE
    # records beside it so a cohort that is not the one intended is visible before any job is submitted.
    preflight
    PYTHONPATH="$ARRAY_REPO/src" "$PY" - "$SPLIT_TABLE" <<'PY'
import sys
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids

table = sys.argv[1]
label_map, train, validate, holdout = load_splits(table)
got = {"train": len(train), "validate": len(validate), "holdout": len(holdout)}
for name, fn, split in (("test_thinned", load_thinned_split_ids, "holdout"),
                        ("holdout_st", load_split_ids, "holdout_st")):
    try:
        got[name] = len(fn(table, split))
    except ValueError as exc:
        got[name] = f"unavailable ({exc})"
# PROJECT_STATE §3.11, k6 thinned PsA-only ciprofloxacin. A different drug or cohort simply prints "--".
expected = {"train": 2429, "validate": 600, "holdout": 1393, "test_thinned": 758, "holdout_st": 123}
print(f"{'split':<14}{'read':>10}{'expected':>12}")
bad = 0
for key, value in got.items():
    want = expected.get(key, "--")
    flag = ""
    if isinstance(value, int) and isinstance(want, int) and value != want:
        flag, bad = "   <-- MISMATCH", bad + 1
    print(f"{key:<14}{value:>10}{str(want):>12}{flag}")
print(f"\nscoreable 0/1 labels: {len(label_map)}")
if bad:
    sys.exit(f"\n{bad} split(s) differ from what PROJECT_STATE §3.11 records. Resolve before running.")
print("\ngate OK")
PY
}

stage_rank() {
    # Every node's own head on this cohort's train split — the ranking the top-100 set is taken from.
    preflight
    local existing=$HEADS_OUT/$DRUG/esm_imputed_zero/per_node_lr_build_summary.json
    if [[ -s $existing ]]; then
        local seen
        seen=$(PYTHONPATH="$ARRAY_REPO/src" "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]))['split_table'])" "$existing")
        [[ $seen == "$SPLIT_TABLE" ]] || die "$HEADS_OUT already holds a screen fitted on
             $seen
        and this run would overwrite it with one fitted on
             $SPLIT_TABLE
        Two cohorts cannot share a linear_heads directory. Set PA_HEADS_OUT."
    fi
    echo "=== per-node screen -> $HEADS_OUT (splits: $SPLIT_TABLE)"
    ARRAY_REPO=$ARRAY_REPO PA_SPLITS=$SPLITS PA_HEADS_OUT=$HEADS_OUT PA_ESM_DIR=$ESM PA_NUNA=$NUNA \
        PA_DRUG=$DRUG HEADS_IMPUTE=1 \
        bash "$ARRAY_REPO/src/bacpredict/apps/pa/scripts/run_pa_node_linear_heads.sh" heads-all esm
}

submit_arm() {  # submit_arm <arm> <selector flags…>
    local arm=$1; shift
    local jid flags
    # Each flag is requoted before it goes into --wrap. `--nodes '1762 3116'` and
    # `--select-c '0.001 0.01 ...'` are ONE argument each, and a bare "$*" would split them on the space
    # inside the wrapped shell — argparse then takes the first token and rejects the rest, which is how
    # these four arms failed the first time they were submitted.
    flags=$(printf '%q ' "$@")
    jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
        --job-name="pa-subset-$arm" --time="$SUBSET_TIME" --mem="$SUBSET_MEM" \
        --cpus-per-task="$SUBSET_CPUS" \
        --output="$LOGS/pa-subset-${arm}_%J.out" --error="$LOGS/pa-subset-${arm}_%J.err" \
        --wrap="cd '$ARRAY_REPO' && ${THREAD_PIN:-} PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
            bacpredict.engine.segment_amr_lr.node_set_mean_lr \
            --split-table '$SPLIT_TABLE' --nuna-parquet '$NUNA' --embed-dir '$ESM' --store-kind esm \
            --out-dir '$SUBSET_OUT' --drug '$DRUG' --arm '$arm' $flags")
    resource_line "$jid" "pa-subset-$arm" "$SUBSET_MEM" "$SUBSET_CPUS" "$SUBSET_TIME"
}

stage_heads() {
    preflight
    [[ -s $RANKING ]] || die "no per-node ranking at $RANKING — run the 'rank' stage first.
        The top-$TOP_N set must come from THIS cohort's train split, not another's."
    mkdir -p "$SUBSET_OUT"
    echo "=== four arms -> $SUBSET_OUT"
    # mem/cores: the pooled features are n x 960 float32 (tens of MB); the cost is the Nuna parquet read and
    # the per-genome .pt reads, so 64G is roughly 2x a generous estimate and the job is short. 2 h keeps it
    # on Codon's `short` routing. pool_allgenes touches every row of every store file and is the slow one.
    submit_arm pool_gyra     --nodes "$GYRA" --denominator fixed
    submit_arm pool_fq3      --nodes "$FQ3" --denominator fixed
    submit_arm pool_top100   --ranking-csv "$RANKING" --top-n "$TOP_N" --denominator fixed present
    submit_arm pool_allgenes --all-nodes
}

submit_onehot() {  # submit_onehot <arm> <flags…> — the ARDaP presence/absence comparator
    local arm=$1; shift
    local jid flags
    flags=$(printf '%q ' "$@")
    jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
        --job-name="pa-onehot-$arm" --time="$ONEHOT_TIME" --mem="$ONEHOT_MEM" \
        --cpus-per-task=1 \
        --output="$LOGS/pa-onehot-${arm}_%J.out" --error="$LOGS/pa-onehot-${arm}_%J.err" \
        --wrap="cd '$ARRAY_REPO' && ${THREAD_PIN:-} PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
            bacpredict.apps.pa.fit_catalogue_onehot_arms \
            --hit-tags '$HIT_TAGS' --calls '$ARDAP_CALLS' --split-table '$SPLIT_TABLE' \
            --out-dir '$SUBSET_OUT' --drug '$DRUG' --arm '$arm' $flags")
    resource_line "$jid" "pa-onehot-$arm" "$ONEHOT_MEM" 1 "$ONEHOT_TIME"
}

stage_onehot() {
    # Does an ESM embedding of gyrA / gyrB / parC carry anything the CATALOGUE'S CALLS for those same
    # genes do not? (David, 2026-12-16.) A one-hot of ARDaP calls says WHICH catalogued change a
    # genome has, and -- with --interactions -- which changes CO-OCCUR. It cannot say how a change
    # alters the protein. The ESM arms can in principle; this is what says whether they do.
    #
    # The gene sets are the ESM arms' gene sets, so the acquired FQ determinants (aac(6')-Ib-cr, qnr)
    # are excluded: they are gene presence, not a change within gyrA/gyrB/parC, and no ESM arm here
    # sees them either. That handicaps these arms against the whole-catalogue head of record on
    # purpose -- the comparison is between representations of the SAME genes.
    #
    # Penalty selected on validate and BLAS threads pinned, exactly as `concat`, so these rows read
    # beside that stage's and not beside the pinned-C arms of `heads`.
    preflight
    [[ -s $HIT_TAGS ]] || die "no ARDaP hit tags at $HIT_TAGS (set PA_HIT_TAGS)"
    [[ -s $ARDAP_CALLS ]] || die "no ARDaP calls table at $ARDAP_CALLS (set PA_ARDAP_CALLS).
        It is read only to prove ARDaP called every genome of the universe: an untagged genome
        becomes a row of zeros, which is a negative if ARDaP ran on it and a fabrication if not."
    mkdir -p "$SUBSET_OUT"
    local THREAD_PIN="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
    echo "=== ARDaP one-hot arms, penalty selected on validate -> $SUBSET_OUT"
    # Each gene ALONE in both representations, because "ESM and the one-hot are equal gene by gene" is a
    # premise a combined result gets read through, and it is not true of every gene: measure it per gene.
    submit_onehot onehot_gyra         --genes gyrA             --select-c "$PENALTY_GRID"
    submit_onehot onehot_gyrb         --genes gyrB             --select-c "$PENALTY_GRID"
    submit_onehot onehot_parc         --genes parC             --select-c "$PENALTY_GRID"
    submit_onehot onehot_gyra_gyrb    --genes gyrA gyrB        --select-c "$PENALTY_GRID"
    submit_onehot onehot_gyra_gyrb_x  --genes gyrA gyrB        --select-c "$PENALTY_GRID" --interactions
    submit_onehot onehot_fq3          --genes gyrA gyrB parC   --select-c "$PENALTY_GRID"
    submit_onehot onehot_fq3_x        --genes gyrA gyrB parC   --select-c "$PENALTY_GRID" --interactions
}

stage_concat() {
    # Does the GAIN from adding a gene need the genes' weights TIED, or only ADDED?
    #
    # A mean over |S| genes is a logit `a.v_1 + a.v_2 + ...` with ONE shared `a`; a concatenation is
    # `a_1.v_1 + a_2.v_2 + ...` and so contains the mean as the special case a_1 = a_2. Concatenation is
    # therefore the CEILING of any additive use of the set — the thing an interaction claim has to clear.
    # Neither has an interaction term, so a mean beating concat is not evidence of one. See
    # apps/pa/gene_subset_prediction_methods.md section 10.1.
    #
    # Both sides select C on validate, because concat is 2-3x wider and a fixed penalty would confound
    # width with representation. That makes these four arms comparable with EACH OTHER and NOT with the
    # pinned-C arms of `heads` — every output row records `c` and `c_selected_on` so the two cannot be
    # mixed up in a table.
    preflight
    mkdir -p "$SUBSET_OUT"
    # ⚠ BLAS threads are pinned for this stage. An lbfgs logistic regression reduces over its threads, so
    # the thread count moves the AUROC: 1/2/4/8 threads spanned 0.0018 on this very cohort. The mean-vs-concat
    # difference may be of that order, so all four arms must share one thread count, and one that is
    # reproducible rather than whatever the allocation happened to give. The `heads` arms are deliberately
    # NOT pinned — they are the numbers already of record, and re-running them under a new thread count
    # would move them.
    local THREAD_PIN="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1"
    echo "=== mean vs concat, penalty selected on validate (BLAS threads pinned to 1) -> $SUBSET_OUT"
    # One gene has nothing to combine, so mean and concat coincide — but it still needs a selected
    # penalty to be read beside the rest of this stage, and beside the one-hot arms.
    submit_arm pool_gyra_selc      --nodes "$GYRA"      --denominator fixed --combine mean   --select-c "$PENALTY_GRID"
    submit_arm pool_gyrb_selc      --nodes "$GYRB"      --denominator fixed --combine mean   --select-c "$PENALTY_GRID"
    submit_arm pool_parc_selc      --nodes "$PARC"      --denominator fixed --combine mean   --select-c "$PENALTY_GRID"
    submit_arm concat_gyra_gyrb    --nodes "$GYRA_GYRB" --denominator fixed --combine concat --select-c "$PENALTY_GRID"
    submit_arm concat_fq3          --nodes "$FQ3"       --denominator fixed --combine concat --select-c "$PENALTY_GRID"
    submit_arm pool_gyra_gyrb_selc --nodes "$GYRA_GYRB" --denominator fixed --combine mean   --select-c "$PENALTY_GRID"
    submit_arm pool_fq3_selc       --nodes "$FQ3"       --denominator fixed --combine mean   --select-c "$PENALTY_GRID"
}

stage_collect() {
    preflight
    PYTHONPATH="$ARRAY_REPO/src" "$PY" - "$SUBSET_OUT" "$DRUG" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

out_dir, drug = Path(sys.argv[1]), sys.argv[2]
tables = sorted(out_dir.glob(f"*_set_mean_lr_{drug}.csv"))
# The ARDaP one-hot arms write the same columns deliberately, so they belong in the same table rather
# than in a second one a reader would have to align by hand.
tables += sorted(out_dir.glob(f"*_catalogue_onehot_{drug}.csv"))
if not tables:
    sys.exit(f"no arm tables in {out_dir}")
frame = pd.concat([pd.read_csv(t) for t in tables], ignore_index=True)
sort_cols = [c for c in ("readout", "c_selected_on", "auroc") if c in frame.columns]
frame = frame.sort_values(sort_cols, ascending=[c != "auroc" for c in sort_cols])
dest = out_dir / f"gene_subset_heads_{drug}.csv"
frame.to_csv(dest, index=False)

provenance = []
manifests = (sorted(out_dir.glob(f"*_set_mean_lr_{drug}_manifest.json"))
             + sorted(out_dir.glob(f"*_catalogue_onehot_{drug}_manifest.json")))
for manifest in manifests:
    m = json.loads(manifest.read_text())
    sel = m.get("selection") or {}
    if "genes" in m:  # a one-hot arm names genes, not nodes
        sel = {"n_selected": len(m["genes"]), "selection": "ardap:" + ",".join(m["genes"])}
    provenance.append({"arm": m["arm"], "n_nodes": sel.get("n_selected"),
                       "selection": sel.get("selection"),
                       "combine": m.get("combine", "onehot_x" if m.get("interactions") else
                                            ("onehot" if "genes" in m else "mean")),
                       "select_c_grid": m.get("select_c_grid"),
                       "store": m.get("store_kind", "ardap_catalogue"),
                       "split_md5": m["split_table_md5"], "git_sha": m["git_sha"]})
pd.DataFrame(provenance).to_csv(out_dir / f"gene_subset_heads_{drug}_provenance.csv", index=False)

print(f"wrote {dest} ({len(frame)} rows) and the provenance list\n")
with pd.option_context("display.width", 200, "display.max_columns", 40):
    # combine / c / c_selected_on are printed deliberately: a selected-C concat row and a pinned-C mean
    # row are not comparable, and a table that does not show which is which invites exactly that read.
    cols = [c for c in ("arm", "readout", "denominator", "combine", "n_selected_nodes", "n_features",
                        "c", "c_selected_on", "n_eval", "auroc", "auprc", "balanced_accuracy")
            if c in frame.columns]
    print(frame[cols].to_string(index=False))
    if "c_selected_on" in frame.columns and frame["c_selected_on"].nunique() > 1:
        print("\n*** This table mixes arms whose penalty was SELECTED on validate with arms at the pinned "
              "C=1. Compare only within one value of c_selected_on. ***")
PY
}

case ${1:-} in
    gate) stage_gate ;;
    rank) stage_rank ;;
    heads) stage_heads ;;
    concat) stage_concat ;;
    onehot) stage_onehot ;;
    collect) stage_collect ;;
    *) echo "usage: $0 {gate|rank|heads|concat|onehot|collect}" >&2; exit 2 ;;
esac
