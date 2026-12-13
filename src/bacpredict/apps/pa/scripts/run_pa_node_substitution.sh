#!/usr/bin/env bash
# Does the model use gyrA at all? Swap one Nuna node's protein embedding for a donor one and
# re-predict — the *P. aeruginosa* driver. Run from a login node, from a detached worktree at the
# SHA to run (ARRAY_REPO, the shared .venv linked):
#
#   ARRAY_REPO=<worktree> bash src/bacpredict/apps/pa/scripts/run_pa_node_substitution.sh <stage>
#
#   groups            CPU, inline: ARDaP hit tags -> one Sample,group CSV per gene, over the WHOLE
#                     split table. Writes to $GROUPS_DIR. Needs the ARDaP parquets on this machine.
#   smoke <gene>      GPU: SMOKE_N (10) recipients, donor mode nohit only. Read it before the full
#                     run — it reports s/genome, the donor pool's spread, and the link chosen.
#   submit <gene>     GPU: the two donor modes of one gene, as two jobs.
#   plan              CPU, inline: the top-N nodes of a per-node head ranking -> the array plan.
#   smoke-nodes       GPU: SMOKE_N recipients for array task 0 only. Read it before submit-nodes.
#   submit-nodes      GPU: the whole plan as ONE array, task_id -> --array index.
#   check-nodes       every plan row's output: row count, statuses, and the shift per recipient
#                     group, with the nodes side by side — which is the only way to read them.
#   check <gene>      every output's row count and status counts, and — the real check — each
#                     genome's base score against the IG run's own bookkeeping. Exits 1 on a
#                     mismatch above $BASE_TOL.
#
# THE TWO DONOR MODES (one job each). A node has two pools of genomes and only two: where ARDaP has
# a catalogue hit, and where it does not (no tag is a no hit — untagged natural variation is not a
# pool of its own). The donor is the mean of one pool, so there are two runs, one per direction. The
# forward direction alone cannot distinguish "the model uses this gene" from "the model ignores it",
# because both give no change; the reverse is what separates them.
#
#   nohit  take the variant OUT: donor = mean over the 'none' pool, into every recipient.
#   hit    put the variant IN:   donor = mean over the 'hit'  pool, into every recipient.
#
# THE NODE ARRAY (plan / submit-nodes) ASKS THE SAME QUESTION OF MANY GENES AT ONCE. Substituting one
# gene answers nothing alone — a shift of 0.4 dilutions means nothing until an uninvolved gene's
# shift is known — so the array runs a determinant and its chromosomal neighbours under one
# treatment, and the comparison between them is the measurement.
#
# ITS WILD TYPE IS THE ESM CONSENSUS OVER THE NODE'S SYNTELOGUES IN SUSCEPTIBLE GENOMES (David,
# 2026-12-12: "The donor pool is calculated by nuna ... we are using nuna to define the syntelogues
# at each of these positions and that tells us how to calculate a wild type from ESM", then "I would
# prefer the wild type to be the ESM consensus over the syntelogue set from the sensitive genomes
# only"). Two different things define it: NUNA says which genes are the same gene — the syntelogue
# set, a statement about the genes with no phenotype in it, which is what makes a donor available
# for all 20 nodes including the 18 no catalogue names — and SUSCEPTIBLE GENOMES say which of those
# copies are wild type, so the consensus is not diluted by the alleles being removed. The engine
# mode is `--donor susceptible`, which under --nuna-node is exactly that pair.
#
# The converse, a pool of RESISTANT genomes, is deliberately unavailable: it would differ by
# everything separating resistant genomes from susceptible ones, lineage above all, not only by a
# determinant. The engine has no such mode and a test pins its absence.
#
# ⚠ donor_pool_rms in each manifest says whether that wild type means anything: a node that is a
# blur of two alleles has a mean that is neither. Nuna also names one real member per node
# (attribution/nuna/node_representative.tsv), which `--donor sample` takes unaveraged.
#
# Recipients are labelled by gyrA's ARDaP groups in EVERY array task — one labelling for all twenty,
# so each node's per-group shift is comparable with the next node's. It labels only; the donor is
# the node's susceptible consensus.
#
# Which specific variants a hit genome carries is NOT a pool. Per-variant signal is measured as
# columns of a design matrix, by apps/pa/fit_catalogue_call_heads.py.
#
# ⚠ The recipients are the IG run's own cohort, read from its bookkeeping CSV, so every genome has an
# IG attribution and a substitution side by side — and so `check` can compare base scores against a
# number produced by a different run of a different method.
#
# Overrides: PA_SUB_OUT, PA_SUB_INPUTS, PA_SUB_COHORT, PA_SUB_GROUPS, PA_ESM_DIR, PA_PARQUET_DIR, PA_MODELS,
# PA_NUNA, PA_SPLITS, PA_DRUG, SUB_TIME, SUB_MEM, SUB_CORES, SMOKE_N, BASE_TOL, PA_SUB_LOGS,
# PA_SUB_PLAN, PA_SUB_RANKING, PA_SUB_LABELS, PA_SUB_TOPN, PA_SUB_DONORS, PA_SUB_ARRAY_LIMIT,
# PA_SUB_JOBNAME.
# Cluster: BACPREDICT_{GPU,CPU}_{ACCOUNT,PARTITION}, BACPREDICT_GPU_GRES, BACPREDICT_LOGS — CSD3's
# when unset; Codon's profile (~/.bashrc.d/codon_env.sh) sets them. A partition variable set but
# EMPTY drops --partition: Codon's submit plugin refuses any partition named *gpu* and routes a
# --gres job itself (short_gpu if <= 4 h), so keep every GPU job at or under 4 h.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
ESM=${PA_ESM_DIR:-$ROOT/processed/esm_with_pseudogenes}
PARQ=${PA_PARQUET_DIR:-$ROOT/processed/protein_sequences_with_pseudogenes}
# ⛔ The CENSORED-MIC arm, not the binary fine-tune. This driver exists to sit beside the IG runs,
# and those attributed the censored-MIC model
# (results/IG_attribution/psa/model_performance/psaonly_mic_censored_interval/ciprofloxacin_results.json
# records its checkpoint_dir). Pointed at cross_species_psaonly_v2/models instead, everything still
# runs — the link silently becomes sigmoid instead of Phi(mu/sigma) — and the only thing that says
# so is `check`/`check-nodes` finding each genome's base score nowhere near the IG bookkeeping's
# base_logit. Measured 2026-12-12 on a 10-genome smoke: max |diff| 4.62.
MODELS=${PA_MODELS:-$ROOT/processed/psaonly_mic/models/censored_interval}
NUNA=${PA_NUNA:-$ROOT/processed/paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet}
SPLITS=${PA_SPLITS:-$ROOT/processed/cross_species_psaonly_v2/splits}
OUT=${PA_SUB_OUT:-$ROOT/processed/paeruginosa_cabbage_v2/substitution}
# The inputs are anchored at the canonical tree, NOT under $OUT. They are built once (the groups
# stage, one scp of the recipient cohort) and read by every run; an output directory is per run.
# Tying the two together meant redirecting the output silently redirected the inputs to a directory
# that does not exist, and the only thing that said so was a GPU task failing after its queue wait.
# Measured 2026-12-13: job 52751918, five hours pending, exit on a missing GROUPS.
INPUTS=${PA_SUB_INPUTS:-$ROOT/processed/paeruginosa_cabbage_v2/substitution/inputs}
GROUPS_DIR=${PA_SUB_GROUPS:-$INPUTS}
COHORT=${PA_SUB_COHORT:-$INPUTS/ciprofloxacin_ig_recipients.csv}
DRUG=${PA_DRUG:-ciprofloxacin}
LOGS=${PA_SUB_LOGS:-${BACPREDICT_LOGS:-/rds/user/dca36/hpc-work/logs}}
PLAN=${PA_SUB_PLAN:-$INPUTS/node_substitution_plan.csv}
RANKING=${PA_SUB_RANKING:-}
LABELS_CSV=${PA_SUB_LABELS:-}
TOPN=${PA_SUB_TOPN:-20}
DONORS=${PA_SUB_DONORS:-nodewt}
ARRAY_LIMIT=${PA_SUB_ARRAY_LIMIT:-8}
# One array per model, so two runs of the same plan sit in the queue together. Without a distinct
# name every task of both reads `pa-sub-nodes` in squeue and the only way to tell them apart is the
# job id, which is exactly what you have lost when you are trying to find out why one is pending.
JOBNAME=${PA_SUB_JOBNAME:-pa-sub-nodes}
SMOKE_N=${SMOKE_N:-10}
BASE_TOL=${BASE_TOL:-0.01}
SUB_TIME=${SUB_TIME:-02:00:00}
SUB_MEM=${SUB_MEM:-64G}
SUB_CORES=${SUB_CORES:-12}
GPU_PARTITION=${BACPREDICT_GPU_PARTITION-ampere}
GPU_FLAGS=(--account="${BACPREDICT_GPU_ACCOUNT:-FLOTO-SL2-GPU}" ${GPU_PARTITION:+--partition="$GPU_PARTITION"}
           --gres="${BACPREDICT_GPU_GRES:-gpu:1}")
TASK=src/bacpredict/apps/pa/scripts/pa_substitution_task.sh

# ⛔ Every inline stage runs python THIS way. The venv has bacpredict installed from the SHARED
# checkout, so a bare `.venv/bin/python -m bacpredict...` imports that checkout's code, not this
# worktree's — which on Codon meant `groups` died with "No module named
# bacpredict.apps.pa.ardap_variant_groups" while the file sat right there. The task script has
# always set PYTHONPATH and checks what it imported; the driver did not.
repo_python() { PYTHONPATH="$REPO/src" "$REPO/.venv/bin/python" "$@"; }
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
    # node is resolved on its OWN line: inside `local x=$(f)` or a `s+=$(f)` append, a failing f is
    # masked and would export an EMPTY node, caught only after the job had been queued.
    local ar=$1 gene=$2 mode=$3 out=$4 limit=${5-} s node donor=group donor_group=
    limit=${limit#LIMIT=}
    node=$(node_of "$gene") || return 2
    case $mode in
        nohit) donor_group=none ;;
        hit)   donor_group=hit ;;
        *) echo "unknown donor mode $mode (expected nohit or hit)" >&2; return 2 ;;
    esac
    s="ALL,REPO=$ar,EXPECT_SHA=$(git -C "$ar" rev-parse HEAD),ESM=$ESM,PARQ=$PARQ,NUNA=$NUNA"
    s+=",NODE=$node,GENE=$gene,DONOR=$donor,DONOR_GROUP=$donor_group,MODE=$mode"
    s+=",COHORT=$COHORT,SPLIT_TABLE=$SPLITS/${DRUG}_split.csv,GROUPS=$GROUPS_DIR/${gene}_cip_groups.csv"
    s+=",CHECKPOINT=$MODELS/$DRUG,OUT_DIR=$out,LIMIT=$limit"
    printf '%s' "$s"
}

submit() {  # submit <checkout> <job-name> <export string> <out-pattern> — prints the resource line asked for
    # The script sbatch stores is read at job START, so it must be ARRAY_REPO's copy, not this driver's:
    # a `git pull` in the checkout the driver was run from would otherwise change a pending job's task
    # script out from under it. pinned() has already checked the two are byte-identical.
    local ar=$1 name=$2 exp=$3 pattern=$4 id
    mkdir -p "$LOGS"
    id=$(sbatch --parsable --job-name="$name" "${GPU_FLAGS[@]}" --nodes=1 --ntasks=1 \
            --cpus-per-task="$SUB_CORES" --mem="$SUB_MEM" --time="$SUB_TIME" \
            --output="$LOGS/$pattern.out" --error="$LOGS/$pattern.err" \
            --export="$exp" "$ar/$TASK")
    scontrol show job "$id" |
        awk -v id="$id" -v n="$name" '/ReqTRES=/{t=$0} /TimeLimit=/{tl=$0} /Partition=/{p=$0} END{
            match(t,/ReqTRES=[^ ]*/); tr=substr(t,RSTART,RLENGTH)
            match(tl,/TimeLimit=[^ ]*/); tm=substr(tl,RSTART,RLENGTH)
            match(p,/Partition=[^ ]*/); pt=substr(p,RSTART,RLENGTH)
            printf "JOB %s %-28s | GPU x1 | %s | %s | %s\n", id, n, tr, tm, pt}'
}

submit_array() {  # submit_array <checkout> <job-name> <export string> <out-pattern> <range>
    # One array, not N jobs: the plan is the record of what each index does, and %ARRAY_LIMIT keeps
    # the GPUs taken at once bounded so this cannot swamp the account the way N jobs would.
    local ar=$1 name=$2 exp=$3 pattern=$4 range=$5 id
    mkdir -p "$LOGS"
    id=$(sbatch --parsable --job-name="$name" "${GPU_FLAGS[@]}" --array="$range%$ARRAY_LIMIT" \
            --nodes=1 --ntasks=1 --cpus-per-task="$SUB_CORES" --mem="$SUB_MEM" --time="$SUB_TIME" \
            --output="$LOGS/$pattern.out" --error="$LOGS/$pattern.err" \
            --export="$exp" "$ar/$TASK")
    scontrol show job "${id%%_*}" | head -40 |
        awk -v id="$id" -v n="$name" -v r="$range" -v c="$ARRAY_LIMIT" '
            /ReqTRES=/{t=$0} /TimeLimit=/{tl=$0} /Partition=/{p=$0} END{
            match(t,/ReqTRES=[^ ]*/); tr=substr(t,RSTART,RLENGTH)
            match(tl,/TimeLimit=[^ ]*/); tm=substr(tl,RSTART,RLENGTH)
            match(p,/Partition=[^ ]*/); pt=substr(p,RSTART,RLENGTH)
            printf "JOB %s %-24s | GPU x1 per task | array %s (%s at once) | %s | %s | %s\n",
                   id, n, r, c, tr, tm, pt}'
}

array_exports() {  # array_exports <checkout> <plan> <out dir> [LIMIT=n] — the plan supplies NODE etc
    local ar=$1 plan=$2 out=$3 limit=${4-} s
    limit=${limit#LIMIT=}
    s="ALL,REPO=$ar,EXPECT_SHA=$(git -C "$ar" rev-parse HEAD),ESM=$ESM,PARQ=$PARQ,NUNA=$NUNA"
    s+=",PLAN=$plan,COHORT=$COHORT,SPLIT_TABLE=$SPLITS/${DRUG}_split.csv"
    s+=",GROUPS=$GROUPS_DIR/gyrA_cip_groups.csv,CHECKPOINT=$MODELS/$DRUG,OUT_DIR=$out,LIMIT=$limit"
    printf '%s' "$s"
}

stage=${1:?"usage: run_pa_node_substitution.sh groups|smoke <gene>|submit <gene>|check <gene>|plan|smoke-nodes|submit-nodes|check-nodes"}
# Every file an array task reads, checked on the submitting host before a slot is taken. A task
# that dies on a missing input has already spent its queue wait, and on a contended account that is
# the expensive part. smoke-nodes checked less than the stage it exists to protect; now both call
# this.
preflight_array_inputs() {
    local missing=0 f
    for f in "$COHORT" "$PLAN" "$GROUPS_DIR/gyrA_cip_groups.csv" "$SPLITS/${DRUG}_split.csv"; do
        [[ -s $f ]] || { echo "missing or empty: $f" >&2; missing=1; }
    done
    [[ -d $MODELS/$DRUG ]] || { echo "no checkpoint directory: $MODELS/$DRUG" >&2; missing=1; }
    [[ $missing -eq 0 ]] || {
        echo "run the groups stage, the plan stage, or set PA_SUB_INPUTS/PA_MODELS" >&2; exit 1; }
}

case $stage in

groups)
    # ARDaP tags -> Sample,group, over the WHOLE split table. The universe matters: the tag table
    # holds only genomes with at least one hit, so reading it alone would silently shrink 'none'.
    : "${PA_ARDAP_TAGS:?set PA_ARDAP_TAGS to ardap_hit_tags.parquet}"
    mkdir -p "$GROUPS_DIR"
    for gene in gyrA parC gyrB; do
        repo_python -m bacpredict.apps.pa.ardap_variant_groups \
            --hit-tags "$PA_ARDAP_TAGS" --gene "$gene" --drug "$DRUG" \
            --universe "$SPLITS/${DRUG}_split.csv" \
            --out "$GROUPS_DIR/${gene}_cip_groups.csv"
    done
    ;;

smoke)
    gene=${2:?"usage: run_pa_node_substitution.sh smoke gyrA"}
    ar=$(pinned)
    out=$OUT/$DRUG/${gene}_smoke
    submit "$ar" "pa-sub-smoke-$gene" "$(exports "$ar" "$gene" nohit "$out" "LIMIT=$SMOKE_N")" \
           "pa-sub-smoke-$gene-%j"
    ;;

submit)
    gene=${2:?"usage: run_pa_node_substitution.sh submit gyrA"}
    ar=$(pinned)
    [[ -s $COHORT ]] || { echo "no recipient cohort at $COHORT" >&2; exit 1; }
    [[ -s $GROUPS_DIR/${gene}_cip_groups.csv ]] || {
        echo "no group table at $GROUPS_DIR/${gene}_cip_groups.csv — run the groups stage" >&2; exit 1; }
    for mode in nohit hit; do
        submit "$ar" "pa-sub-$gene-$mode" "$(exports "$ar" "$gene" "$mode" "$OUT/$DRUG")" \
               "pa-sub-$gene-$mode-%j"
    done
    ;;

check)
    gene=${2:?"usage: run_pa_node_substitution.sh check gyrA"}
    repo_python - "$OUT/$DRUG" "$gene" "$COHORT" "$BASE_TOL" <<'PY'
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

for mode in ("nohit", "hit"):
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

plan)
    : "${RANKING:?set PA_SUB_RANKING to a per_node_lr_<drug>.csv}"
    mkdir -p "$GROUPS_DIR"
    # shellcheck disable=SC2086  # DONORS is a deliberate word list
    repo_python -m bacpredict.apps.pa.build_node_substitution_plan \
        --ranking "$RANKING" --drug "$DRUG" --top-n "$TOPN" \
        ${LABELS_CSV:+--labels "$LABELS_CSV"} --donors $DONORS --out "$PLAN"
    ;;

smoke-nodes)
    ar=$(pinned)
    preflight_array_inputs
    submit_array "$ar" "$JOBNAME-smoke" \
        "$(array_exports "$ar" "$PLAN" "$OUT/$DRUG/nodes_smoke" "LIMIT=$SMOKE_N")" \
        "$JOBNAME-smoke-%A_%a" "0-0"
    ;;

submit-nodes)
    ar=$(pinned)
    preflight_array_inputs
    last=$(( $(tail -n +2 "$PLAN" | wc -l) - 1 ))
    [[ $last -ge 0 ]] || { echo "the plan has no rows" >&2; exit 1; }
    submit_array "$ar" "$JOBNAME" "$(array_exports "$ar" "$PLAN" "$OUT/$DRUG/nodes")" \
        "$JOBNAME-%A_%a" "0-$last"
    ;;

check-nodes)
    [[ -s $PLAN ]] || { echo "no plan at $PLAN" >&2; exit 1; }
    repo_python - "$OUT/$DRUG/nodes" "$PLAN" "$COHORT" "$BASE_TOL" <<'PY'
"""Every plan row's output, read side by side — one node's shift means nothing on its own."""
import json
import sys
from pathlib import Path

import pandas as pd

out_dir, plan_path = Path(sys.argv[1]), Path(sys.argv[2])
cohort_path, tol = Path(sys.argv[3]), float(sys.argv[4])
plan = pd.read_csv(plan_path)
cohort = pd.read_csv(cohort_path)
cohort["Sample"] = cohort["Sample"].astype(str)
reference = "base_logit" in cohort.columns
failed = False
rows = []

for row in plan.itertuples():
    path = out_dir / f"{row.label}_{row.mode}_substitution.csv"
    if not path.exists():
        print(f"task {row.task_id} {row.label} {row.mode}: MISSING {path}")
        failed = True
        continue
    frame = pd.read_csv(path)
    frame["Sample"] = frame["Sample"].astype(str)
    manifest = json.loads((out_dir / f"{row.label}_{row.mode}_substitution_manifest.json").read_text())
    ok = frame[frame["status"] == "ok"]
    if len(frame) != len(cohort):
        print(f"   {row.label} {row.mode}: ROW COUNT {len(frame)} != cohort {len(cohort)}")
        failed = True
    base_gap = float("nan")
    if reference:
        merged = ok.merge(cohort[["Sample", "base_logit"]], on="Sample", how="inner")
        if len(merged):
            base_gap = float((merged["base_score"] - merged["base_logit"]).abs().max())
        if not (base_gap <= tol):
            print(f"   {row.label} {row.mode}: BASE SCORE MISMATCH max |diff| {base_gap}")
            failed = True
    resistant = ok.loc[ok["ast_label"] == 1, "delta_score"]
    susceptible = ok.loc[ok["ast_label"] == 0, "delta_score"]
    rows.append({
        "node": row.node_id, "label": row.label, "mode": row.mode,
        "head_rank": row.head_rank, "head_auroc": row.head_auroc,
        "n_ok": len(ok), "n_donors": manifest["n_donors_used"],
        "pool_rms": round(manifest["donor_pool_rms"], 3),
        "median_delta": round(float(ok["delta_score"].median()), 4),
        "median_delta_R": round(float(resistant.median()), 4) if len(resistant) else None,
        "median_delta_S": round(float(susceptible.median()), 4) if len(susceptible) else None,
        "n_flipped": int(ok["prediction_flipped"].sum()),
        "max_base_gap": round(base_gap, 6),
    })

if rows:
    table = pd.DataFrame(rows).sort_values(["mode", "head_rank"])
    print(table.to_string(index=False))
print("\nVERDICT:", "PROBLEMS ABOVE" if failed else "ALL CHECKS PASSED")
sys.exit(1 if failed else 0)
PY
    ;;

*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
