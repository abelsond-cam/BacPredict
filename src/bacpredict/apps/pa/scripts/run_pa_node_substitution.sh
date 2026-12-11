#!/usr/bin/env bash
# Does the model use gyrA at all? Swap one Nuna node's protein embedding for a donor one and
# re-predict — the *P. aeruginosa* driver. Run from a login node, from a detached worktree at the
# SHA to run (ARRAY_REPO, the shared .venv linked):
#
#   ARRAY_REPO=<worktree> bash src/bacpredict/apps/pa/scripts/run_pa_node_substitution.sh <stage>
#
#   groups            CPU, inline: ARDaP hit tags -> one Sample,group CSV per gene, over the WHOLE
#                     split table. Writes to $GROUPS_DIR. Needs the ARDaP parquets on this machine.
#   smoke <gene>      GPU: SMOKE_N (10) recipients, donor mode A only. Read it before the full run —
#                     it reports s/genome, the donor pool's spread, and the link that was chosen.
#   submit <gene>     GPU: the four donor modes of one gene, as four jobs.
#   check <gene>      every output's row count and status counts, and — the real check — each
#                     genome's base score against the IG run's own bookkeeping. Exits 1 on a
#                     mismatch above $BASE_TOL.
#
# THE FOUR DONOR MODES (one job each). The forward direction alone cannot distinguish "the model
# uses this gene" from "the model ignores it", because both give no change; C is what separates them.
#
#   A  susceptible   mean over every label-0 genome of the split table carrying the node. The plan's
#                    default: hand each genome the copy a susceptible genome carries.
#   B  all           mean over every genome carrying it, S or R — the switch, for comparison.
#   C  converse      mean over the genomes whose ONLY catalogue variant is this gene's canonical one
#                    ($CONVERSE), spliced into every recipient. The stronger direction.
#   D  catalogue-wt  mean over the 'none' group: no catalogue variant AND no untagged variation
#                    either, because `groups` was built with --include-untagged. A is a phenotype
#                    pool and can contain mutants; D is a genotype pool and cannot.
#
# ⚠ The recipients are the IG run's own cohort, read from its bookkeeping CSV, so every genome has an
# IG attribution and a substitution side by side — and so `check` can compare base scores against a
# number produced by a different run of a different method.
#
# Overrides: PA_SUB_OUT, PA_SUB_COHORT, PA_SUB_GROUPS, PA_ESM_DIR, PA_PARQUET_DIR, PA_MODELS,
# PA_NUNA, PA_SPLITS, PA_DRUG, SUB_TIME, SUB_MEM, SUB_CORES, SMOKE_N, BASE_TOL, PA_SUB_LOGS.
# Cluster: BACPREDICT_{GPU,CPU}_{ACCOUNT,PARTITION}, BACPREDICT_GPU_GRES, BACPREDICT_LOGS — CSD3's
# when unset; Codon's profile (~/.bashrc.d/codon_env.sh) sets them. A partition variable set but
# EMPTY drops --partition: Codon's submit plugin refuses any partition named *gpu* and routes a
# --gres job itself (short_gpu if <= 4 h), so keep every GPU job at or under 4 h.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
ESM=${PA_ESM_DIR:-$ROOT/processed/esm_with_pseudogenes}
PARQ=${PA_PARQUET_DIR:-$ROOT/processed/protein_sequences_with_pseudogenes}
MODELS=${PA_MODELS:-$ROOT/processed/cross_species_psaonly_v2/models}
NUNA=${PA_NUNA:-$ROOT/processed/paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet}
SPLITS=${PA_SPLITS:-$ROOT/processed/cross_species_psaonly_v2/splits}
OUT=${PA_SUB_OUT:-$ROOT/processed/paeruginosa_cabbage_v2/substitution}
GROUPS_DIR=${PA_SUB_GROUPS:-$OUT/inputs}
COHORT=${PA_SUB_COHORT:-$OUT/inputs/ciprofloxacin_ig_recipients.csv}
DRUG=${PA_DRUG:-ciprofloxacin}
LOGS=${PA_SUB_LOGS:-${BACPREDICT_LOGS:-/rds/user/dca36/hpc-work/logs}}
SMOKE_N=${SMOKE_N:-10}
BASE_TOL=${BASE_TOL:-0.01}
SUB_TIME=${SUB_TIME:-02:00:00}
SUB_MEM=${SUB_MEM:-64G}
SUB_CORES=${SUB_CORES:-12}
GPU_PARTITION=${BACPREDICT_GPU_PARTITION-ampere}
GPU_FLAGS=(--account="${BACPREDICT_GPU_ACCOUNT:-FLOTO-SL2-GPU}" ${GPU_PARTITION:+--partition="$GPU_PARTITION"}
           --gres="${BACPREDICT_GPU_GRES:-gpu:1}")
TASK=src/bacpredict/apps/pa/scripts/pa_substitution_task.sh
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"

# gene -> Nuna node (L7n00) and the canonical variant the converse run splices in.
#
# The three node ids are NOT a guess. Each was confirmed against PAO1 by genomic coordinate in
# results/IG_attribution/psa/annotation/pao1_stover_node_pa_numbers.csv, in both PAO1-reference
# genomes it covers (SAMN02603714, SAMN31936973), and the mapping is one-to-one in both directions:
#   1762 <-> PA3168 gyrA   2204 <-> PA4964 parC   3116 <-> PA0004 gyrB
# A Nuna node's identity is the id; the gene name here is a label for the output filename only.
node_of() { case $1 in gyrA) echo 1762 ;; parC) echo 2204 ;; gyrB) echo 3116 ;;
    *) echo "unknown gene $1 (expected gyrA, parC or gyrB)" >&2; return 2 ;; esac; }
converse_of() { case $1 in gyrA) echo Thr83Ile ;; parC) echo Ser87Leu ;; gyrB) echo Glu468Asp ;;
    *) echo "unknown gene $1" >&2; return 2 ;; esac; }

pinned() {  # the checkout a job runs from: ARRAY_REPO, clean, with this driver's task script
    local ar=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run}
    git -C "$ar" rev-parse HEAD >/dev/null 2>&1 || { echo "ARRAY_REPO=$ar is not a git checkout" >&2; return 1; }
    [[ -z $(git -C "$ar" status --porcelain --untracked-files=no) ]] || {
        echo "ARRAY_REPO=$ar has modified tracked files: what would run is at no SHA" >&2; return 1; }
    cmp -s "$REPO/$TASK" "$ar/$TASK" || {
        echo "ARRAY_REPO's $TASK is not this driver's: run from ARRAY_REPO" >&2; return 1; }
    echo "$ar"
}

exports() {  # exports <checkout> <gene> <mode> <out dir> [LIMIT=n] — each name written exactly ONCE
    # node and converse are resolved on their OWN lines: inside `local x=$(f)` or a `s+=$(f)` append,
    # a failing f is masked and would export an EMPTY node, caught only after the job had been queued.
    local ar=$1 gene=$2 mode=$3 out=$4 limit=${5-} s node donor= donor_group=
    limit=${limit#LIMIT=}
    node=$(node_of "$gene") || return 2
    case $mode in
        A) donor=susceptible ;;
        B) donor=all ;;
        C) donor=group; donor_group=$(converse_of "$gene") || return 2 ;;
        D) donor=group; donor_group=none ;;
        *) echo "unknown donor mode $mode (expected A, B, C or D)" >&2; return 2 ;;
    esac
    s="ALL,REPO=$ar,EXPECT_SHA=$(git -C "$ar" rev-parse HEAD),ESM=$ESM,PARQ=$PARQ,NUNA=$NUNA"
    s+=",NODE=$node,GENE=$gene,DONOR=$donor,DONOR_GROUP=$donor_group,MODE=$mode"
    s+=",COHORT=$COHORT,SPLIT_TABLE=$SPLITS/${DRUG}_split.csv,GROUPS=$GROUPS_DIR/${gene}_cip_groups.csv"
    s+=",CHECKPOINT=$MODELS/$DRUG,OUT_DIR=$out,LIMIT=$limit"
    printf '%s' "$s"
}

submit() {  # submit <job-name> <export string> <out-pattern> — prints the resource line it asked for
    local name=$1 exp=$2 pattern=$3 id
    mkdir -p "$LOGS"
    id=$(sbatch --parsable --job-name="$name" "${GPU_FLAGS[@]}" --nodes=1 --ntasks=1 \
            --cpus-per-task="$SUB_CORES" --mem="$SUB_MEM" --time="$SUB_TIME" \
            --output="$LOGS/$pattern.out" --error="$LOGS/$pattern.err" \
            --export="$exp" "$TASK")
    scontrol show job "$id" |
        awk -v id="$id" -v n="$name" '/ReqTRES=/{t=$0} /TimeLimit=/{tl=$0} /Partition=/{p=$0} END{
            match(t,/ReqTRES=[^ ]*/); tr=substr(t,RSTART,RLENGTH)
            match(tl,/TimeLimit=[^ ]*/); tm=substr(tl,RSTART,RLENGTH)
            match(p,/Partition=[^ ]*/); pt=substr(p,RSTART,RLENGTH)
            printf "JOB %s %-28s | GPU x1 | %s | %s | %s\n", id, n, tr, tm, pt}'
}

stage=${1:?"usage: run_pa_node_substitution.sh groups|smoke <gene>|submit <gene>|check <gene>"}
case $stage in

groups)
    # ARDaP tags -> Sample,group, over the WHOLE split table. The universe matters: the tag table
    # holds only genomes with some hit, so reading it alone would silently shrink the 'none' group.
    # --include-untagged keeps ARDaP's natural_variation out of 'none', which is what makes mode D a
    # genotype pool rather than "everything we could not classify".
    : "${PA_ARDAP_TAGS:?set PA_ARDAP_TAGS to ardap_hit_tags.parquet}"
    : "${PA_ARDAP_HITS:?set PA_ARDAP_HITS to ardap_hits.parquet}"
    mkdir -p "$GROUPS_DIR"
    for gene in gyrA parC gyrB; do
        "$REPO/.venv/bin/python" -m bacpredict.apps.pa.ardap_variant_groups \
            --hit-tags "$PA_ARDAP_TAGS" --gene "$gene" --drug "$DRUG" \
            --universe "$SPLITS/${DRUG}_split.csv" --include-untagged "$PA_ARDAP_HITS" \
            --out "$GROUPS_DIR/${gene}_cip_groups.csv"
    done
    ;;

smoke)
    gene=${2:?"usage: run_pa_node_substitution.sh smoke gyrA"}
    ar=$(pinned)
    out=$OUT/$DRUG/${gene}_smoke
    submit "pa-sub-smoke-$gene" "$(exports "$ar" "$gene" A "$out" "LIMIT=$SMOKE_N")" \
           "pa-sub-smoke-$gene-%j"
    ;;

submit)
    gene=${2:?"usage: run_pa_node_substitution.sh submit gyrA"}
    ar=$(pinned)
    [[ -s $COHORT ]] || { echo "no recipient cohort at $COHORT" >&2; exit 1; }
    [[ -s $GROUPS_DIR/${gene}_cip_groups.csv ]] || {
        echo "no group table at $GROUPS_DIR/${gene}_cip_groups.csv — run the groups stage" >&2; exit 1; }
    for mode in A B C D; do
        submit "pa-sub-$gene-$mode" "$(exports "$ar" "$gene" "$mode" "$OUT/$DRUG")" \
               "pa-sub-$gene-$mode-%j"
    done
    ;;

check)
    gene=${2:?"usage: run_pa_node_substitution.sh check gyrA"}
    "$REPO/.venv/bin/python" - "$OUT/$DRUG" "$gene" "$COHORT" "$BASE_TOL" <<'PY'
"""Row counts, status counts, and the base score against the IG run's own bookkeeping."""
import json
import sys
from pathlib import Path

import pandas as pd

out_dir, gene, cohort_path, tol = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), float(sys.argv[4])
cohort = pd.read_csv(cohort_path)
cohort["Sample"] = cohort["Sample"].astype(str)
reference = ("base_logit" in cohort.columns)
failed = False

for mode in ("A", "B", "C", "D"):
    path = out_dir / f"{gene}_{mode}_substitution.csv"
    if not path.exists():
        print(f"{gene} {mode}: MISSING {path}")
        failed = True
        continue
    frame = pd.read_csv(path)
    frame["Sample"] = frame["Sample"].astype(str)
    manifest = json.loads((out_dir / f"{gene}_{mode}_substitution_manifest.json").read_text())
    ok = frame[frame["status"] == "ok"]
    print(f"\n== {gene} {mode}: {len(frame)} rows, {len(ok)} scored | donor {manifest['donor_mode']}"
          f"{'/' + str(manifest['donor_group']) if manifest.get('donor_group') else ''}"
          f" from {manifest['n_donors_used']} genomes, pool RMS {manifest['donor_pool_rms']:.3f}"
          f" | link {manifest['link']}")
    print("   status:", frame["status"].value_counts().to_dict())
    if len(frame) != len(cohort):
        print(f"   ROW COUNT {len(frame)} != cohort {len(cohort)}")
        failed = True
    if not ok["base_score"].notna().all():
        print("   NaN base_score")
        failed = True

    if reference:
        merged = ok.merge(cohort[["Sample", "base_logit"]], on="Sample", how="inner")
        if merged.empty:
            print("   no overlap with the IG bookkeeping")
            failed = True
        else:
            diff = (merged["base_score"] - merged["base_logit"]).abs()
            print(f"   base vs IG bookkeeping over {len(merged)} genomes: "
                  f"max |diff| {diff.max():.6f}, median {diff.median():.6f}")
            if diff.max() > tol:
                worst = merged.loc[diff.idxmax()]
                print(f"   BASE SCORE MISMATCH > {tol}: {worst['Sample']} "
                      f"{worst['base_score']:.6f} vs {worst['base_logit']:.6f}")
                failed = True

    by = ok.groupby(["group", "ast_label"]).agg(
        n=("Sample", "size"), median_delta=("delta_score", "median"),
        n_flipped=("prediction_flipped", "sum"))
    print(by.sort_values("n", ascending=False).head(12).to_string())

print("\nVERDICT:", "PROBLEMS ABOVE" if failed else "ALL CHECKS PASSED")
sys.exit(1 if failed else 0)
PY
    ;;

*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
