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
# The two-layer gene head (methods doc section 14) -- one ridge head per gene, then one weight per gene:
#   layer1-scores   CPU: every node above the train-prevalence floor gets its own head, cross-fitted on
#                   train, and writes one logit per genome per node. One job per layer-1 strength C1.
#   layer1-verify   CPU, minutes: rebuild gyrA's and gyrB's heads another way and compare the C1 = 0.01
#                   matrix with them genome by genome. Writes a report beside the matrix.
#   layer2-gate     Seconds, inline: reads that report. The matrix must match the second build per genome,
#                   the second build must return the numbers of record, and the matrix must hold the
#                   genomes and nodes it should. Exits 1 if not.
#   layer2-fit      CPU: the gene weights, ridge and lasso, over four input sets of genes; fitted on
#                   train's out-of-fold logits, with C1 and C2 chosen together on validate.
#   fine-chain      CPU, one command for a drug with nothing yet: every layer-1 strength, then the lasso
#                   over every gene at the fine path density behind them, C1 and C2 chosen on validate.
#                   The per-drug form of `entry-order`, which reads one already-chosen strength.
#   layer2-elastic-net  CPU: the same fit with an elastic net at layer 2 (a mix of ridge and lasso), at each
#                   lasso share of PA_LASSO_SHARES, on the two input sets where ridge and lasso differ.
#   layer2-refits   CPU: two refits that each ask one question of the all-gene lasso. (a) gyrA + gyrB plus
#                   the kept efflux-regulator and quinolone-protection genes: how much of the gain over two
#                   genes do those few loci carry? (b) every gene except the kept determinants of resistance
#                   to other drug classes: does the model need them, or do other genes stand in?
#   layer2-collect  One table of every layered arm, the chosen genes' ranks, and paired bootstraps.
#
# The joint group lasso (methods doc section 14.10) -- every gene's 960 weights fitted together:
#   joint-blocks    CPU: write every in-band node's embedding blocks once (the store the fit reads), then
#                   rebuild six nodes' layer-1 columns from it and compare them with the C1 = 0.01 matrix.
#                   The job fails if they differ: the two models must read the same numbers.
#   joint-fit-small GPU, minutes: the 100-gene input set, with three path points refitted by skglm's dense
#                   solver. The gate for the solver, and the measurement of its cost.
#   joint-fit       GPU: every gene.
#   joint-collect   One table of the joint arms beside the two-layer arms, and paired bootstraps.
#
# Gene stability (methods doc section 15) -- which genes the all-gene lasso keeps for a reason that
# survives the population structure. All three are the layer-2 lasso over every in-band gene:
#   entry-order     CPU, Run A: the same lasso at ten times the path density, so genes enter close to
#                   one at a time and each gene's order of entry is the estimator's own ranking.
#   st-folds        CPU, Run C: layer 1 again with its cross-fit folds grouped by ST, so no genome is
#                   scored by a head that saw another member of its lineage; then the same layer 2.
#   stability-draw  Login node, seconds, Run B: draw the resamples -- each keeps or drops whole STs --
#                   and write one fit-id list per resample.
#   stability       CPU, Run B: one chain per resample, its own layer 1 on its own draw then its own
#                   layer 2. The train genomes a resample did not draw are its zero-shot lineages.
#   stability-collect  How often each gene is among the first 10, 20, 30 and 50 to enter, over the
#                   resamples, beside what the single fit of record said about it.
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
# Overrides: PA_SPLITS, PA_COHORT_DIR, PA_SPECIES, PA_ESM_DIR, PA_NUNA, PA_DRUG, PA_SUBSET_OUT,
# PA_TOP_N, PA_SUBSET_LOGS, PA_JOB_TAG, PA_NODE_STORE (auto|off), PA_NODE_STORE_ROOT,
# HEADS_TIME, HEADS_MEM, SUBSET_TIME, SUBSET_MEM; for the two-layer head PA_LAYERED_OUT, PA_LAYER1_C,
# PA_LAYER1_MIN_PREVALENCE, LAYER1_{TIME,MEM,CPUS}, LAYER2_{TIME,MEM,CPUS}, PA_LAYER2_EXTRA,
# PA_LASSO_SHARES, PA_EFFLUX_QNR_NODES, PA_OTHER_CLASS_NODES; for the joint group lasso PA_JOINT_OUT,
# PA_JOINT_VERIFY_NODES, PA_JOINT_EXTRA, BLOCKS_{TIME,MEM}, JOINT_{TIME,MEM,CPUS}, JOINT_SMALL_TIME,
# JOINT_BUDGET_MIN, JOINT_SMALL_BUDGET_MIN.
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
# A table that pools species -- the pseudomonadales ones -- is read for one species through
# load_splits' own filter, never by filtering the table here, which would be a second reader of the
# holdout. Every stage that touches the table passes this flag, so no run can fit on one cohort and
# score another. Empty (the default) reads the whole table, exactly as before.
SPECIES=${PA_SPECIES:-}
SPECIES_FLAG=${SPECIES:+--species $SPECIES}
# A short tag on every job name and log file. The same drug, strength and store are run on three
# cohorts, and without this they are one name in squeue and one name in the log directory.
JOB_TAG=${PA_JOB_TAG:+-$PA_JOB_TAG}
# The three PsA cohorts this driver is run on. All three draw on the same 7,186-genome PsA set and the
# same two stores; they differ in which genomes are offered to the fit and how the holdout was drawn.
#
#   k6 thinned (the default, and every number PROJECT_STATE §3.11 records)
#     PA_COHORT_DIR=$ROOT/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6
#     4,545 genomes: train 2,429 / validate 600 / holdout 1,393 / test_thinned 758 / ST155 123
#
#   the whole PsA set, random holdout -- the k6 cohort with the thinned-out genomes added back
#     PA_SPLITS=$ROOT/processed/pseudomonadales_random_holdout/splits  PA_SPECIES=paeruginosa
#     PA_SUBSET_OUT=$ROOT/processed/pseudomonadales_random_holdout/gene_subset_heads_paeruginosa
#     7,186 genomes: train 4,524 / validate 1,145 / holdout 1,394 / ST155 123. Its holdout IS the k6
#     holdout (1,393 of 1,394 shared) and its validate contains k6's, so a k6 arm and a whole-set arm
#     are read on the same genomes: the comparison is what thinning costs, nothing else. The table also
#     carries 5,168 acinetobacter train genomes, which PA_SPECIES is what keeps out.
#
#   the whole PsA set, whole-ST holdout -- train, validate and holdout STs mutually disjoint
#     PA_COHORT_DIR=$ROOT/processed/psa_st_disjoint
#     7,186 genomes: train 4,485 (575 STs) / validate 1,181 (170) / holdout 1,520 (216). Only 293 of its
#     holdout are in k6's, so its AUROC is NOT comparable with the other two cohorts' -- it is a
#     different question (a lineage never seen), read on different genomes.
#
# Neither full-cohort table has thinned_keep, so neither reports test_thinned; psa_st_disjoint has no
# holdout_st either. The read-outs a table cannot give are left out, not faked.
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

# The two-layer gene head. One score matrix per layer-1 strength; the first value is the initial run's,
# and it is the one the gate reads because it is the strength the two-gene fit of record used.
# Which per-protein store fills each gene's slot. One knob sets the store, the dirs AND the output
# directory together: a Bacformer run must not be able to overwrite the ESM matrices of record, and it
# cannot, because the variant that chooses the store is the variant that names the directory. `esm` keeps
# every existing path byte-identical.
EMBEDDING_VARIANT=${PA_EMBEDDING_VARIANT:-esm}
BACFORMER=${PA_BACFORMER_DIR:-$ROOT/processed/bacformer_frozen_with_pseudogenes}
case $EMBEDDING_VARIANT in
    esm)           STORE_KIND=esm;       STORE_DIR=$ESM;       EXTRA_FLAGS=""; VARIANT_SUFFIX="" ;;
    bacformer)     STORE_KIND=bacformer; STORE_DIR=$BACFORMER; EXTRA_FLAGS=""; VARIANT_SUFFIX="_bacformer" ;;
    esm_bacformer) STORE_KIND=esm;       STORE_DIR=$ESM
                   EXTRA_FLAGS="--extra-store '$BACFORMER:bacformer'"; VARIANT_SUFFIX="_esm_bacformer" ;;
    *) echo "PA_EMBEDDING_VARIANT must be esm, bacformer or esm_bacformer, not '$EMBEDDING_VARIANT'" >&2
       exit 2 ;;
esac
# The node-major mirrors of those same stores. A layer-1 job used to read every genome's .pt once per
# batch of nodes and keep a few hundred of its ~6,100 proteins: measured on Codon, 96 % of the wall. The
# mirror holds the same vectors laid out by node, so a batch reads only its own rows. `auto` uses them
# when they are there and says so when they are not; `off` scans. They are NOT per cohort or per drug --
# one mirror per per-protein store serves every drug, cohort and strength.
NODE_STORE_ROOT=${PA_NODE_STORE_ROOT:-$ROOT/processed/node_major_paeruginosa}
NODE_STORE_USE=${PA_NODE_STORE:-auto}
if [[ $EMBEDDING_VARIANT == esm_bacformer ]]; then
    NODE_STORE_DIRS=("$NODE_STORE_ROOT/$(basename "$ESM")" "$NODE_STORE_ROOT/$(basename "$BACFORMER")")
else
    NODE_STORE_DIRS=("$NODE_STORE_ROOT/$(basename "$STORE_DIR")")
fi
NODE_STORE_FLAG=""
if [[ $NODE_STORE_USE != off ]]; then
    node_store_missing=0
    for d in "${NODE_STORE_DIRS[@]}"; do [[ -s $d/manifest.json ]] || node_store_missing=1; done
    if (( node_store_missing == 0 )); then
        NODE_STORE_FLAG="--node-store ${NODE_STORE_DIRS[*]}"
    else
        echo "note: no node-major mirror under $NODE_STORE_ROOT for $EMBEDDING_VARIANT -- every genome's" >&2
        echo "      store will be scanned once per batch. Build it with: $0 node-store" >&2
    fi
fi
NODE_STORE_TIME=${NODE_STORE_TIME:-06:00:00}
NODE_STORE_MEM=${NODE_STORE_MEM:-240G}
NODE_STORE_SHARD=${PA_NODE_STORE_SHARD:-5400}
NODE_STORE_PAIRS=${PA_NODE_STORE_PAIRS:-4000000}

LAYERED_OUT=${PA_LAYERED_OUT:-$SUBSET_OUT/layered_gene_head$VARIANT_SUFFIX}
# The concatenated arm's node matrices are twice as wide, so a batch of 500 is twice the memory and the
# fits take longer: half the batch, and more wall. Both stay overridable.
if [[ $EMBEDDING_VARIANT == esm_bacformer ]]; then
    LAYER1_BATCH=${PA_LAYER1_BATCH:-250}
    LAYER1_TIME=${LAYER1_TIME:-06:00:00}
else
    LAYER1_BATCH=${PA_LAYER1_BATCH:-500}
fi
LAYER1_C=${PA_LAYER1_C:-0.01 0.001 0.1 1}
# The floor is measured on TRAIN only. 1 % leaves at least 25 train carriers, about 20 in each fold's fit.
LAYER1_MIN_PREVALENCE=${PA_LAYER1_MIN_PREVALENCE:-0.01}
LAYER1_EXPECTED_NODES=${PA_LAYER1_EXPECTED_NODES:-14007}
# An elastic net's mix: the share of the layer-2 penalty that is lasso (0 would be ridge, 1 lasso).
LASSO_SHARES=${PA_LASSO_SHARES:-0.1 0.5 0.9}
# The refits' gene lists, both read off the all-gene lasso's kept genes at its chosen point (PsA Nuna
# nodes): mexR, nalD, mexZ, qnrVC1 -- and oprD, blaOXA-4, msr(E), the IS6100 transposase.
EFFLUX_QNR_NODES=${PA_EFFLUX_QNR_NODES:-3578 5234 5315 10255}
OTHER_CLASS_NODES=${PA_OTHER_CLASS_NODES:-5396 12215 12578 6262}
LAYER1_TIME=${LAYER1_TIME:-02:00:00}
LAYER1_MEM=${LAYER1_MEM:-160G}
# The concatenated head's weight split: which store the ridge leans on, gene by gene. Two gene groups,
# and the contrast between them is the measurement. The determinants are the cipro arms' own top kept
# genes; the controls are twelve genes the lasso keeps in no arm, each carried by >= 95 % of train with
# an ESM solo AUROC inside [0.48, 0.52] -- where a store can only be carrying something that is not this
# gene's own sequence. They are every such node taken at a fixed stride by node id, so the choice is a
# rule and not a pick.
WEIGHT_SPLIT_DETERMINANTS=${PA_WEIGHT_SPLIT_DETERMINANTS:-1762 3116 2204 5396 3578 5234 5315 6262}
WEIGHT_SPLIT_CONTROLS=${PA_WEIGHT_SPLIT_CONTROLS:-0 159 369 584 826 1080 1408 1800 2259 2731 3335 4083}
WEIGHT_SPLIT_C=${PA_WEIGHT_SPLIT_C:-0.0001 0.001 0.01 0.1}
WEIGHT_SPLIT_PERMUTATION_C=${PA_WEIGHT_SPLIT_PERMUTATION_C:-0.0001 0.001}
WEIGHT_SPLIT_PERMUTATIONS=${PA_WEIGHT_SPLIT_PERMUTATIONS:-5}
WEIGHT_SPLIT_MEM=${WEIGHT_SPLIT_MEM:-200G}
WEIGHT_SPLIT_TIME=${WEIGHT_SPLIT_TIME:-04:00:00}
LAYER1_CPUS=${LAYER1_CPUS:-16}
VERIFY_TIME=${VERIFY_TIME:-00:30:00}
VERIFY_MEM=${VERIFY_MEM:-96G}
# Gene stability: the order of entry, resamples that drop whole lineages, and ST-grouped folds.
STABILITY_OUT=${PA_STABILITY_OUT:-$SUBSET_OUT/gene_stability}
STABILITY_C1=${PA_STABILITY_C1:-0.001}            # the layer-1 strength validate chose for the all-gene lasso
STABILITY_N=${PA_STABILITY_N:-10}                 # resamples; each needs its own layer 1, so this is the cost
STABILITY_SEED=${PA_STABILITY_SEED:-0}            # resample i is seeded STABILITY_SEED + i
STABILITY_KEEP=${PA_STABILITY_KEEP:-0.5}          # how often a lineage is kept, per draw
STABILITY_UNIT=${PA_STABILITY_UNIT:-st_key}       # one unit is one value of this split-table column
FINE_PER_DECADE=${PA_FINE_PER_DECADE:-40}         # C2 values per factor of ten, for the order of entry
LAYER2_TIME=${LAYER2_TIME:-02:00:00}
LAYER2_MEM=${LAYER2_MEM:-32G}
LAYER2_CPUS=${LAYER2_CPUS:-4}
FINE_TIME=${FINE_TIME:-06:00:00}                  # a fine path is ten times the points of the path of record
FINE_MEM=${FINE_MEM:-32G}
DEPENDENCY=()                                     # set by a stage that chains layer 2 behind its layer 1
# Every fit that is compared shares one BLAS thread count: an lbfgs fit's AUROC moves with it.
ONE_THREAD="OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1"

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

# The joint group lasso. Its block store is float32, the precision layer 1 read, so that both models are
# fitted on the same numbers; that is 57 GB of train blocks and 50 GB for the other genomes.
JOINT_OUT=${PA_JOINT_OUT:-$SUBSET_OUT/joint_group_lasso}
JOINT_BLOCKS=$JOINT_OUT/node_blocks_$DRUG
# gyrA, gyrB, parC, then a 76 %, a 21 % and a 1.4 % node (oprD, an IS6100 transposase, msr(E)): the check
# reaches early and late shards and both ends of the prevalence band.
JOINT_VERIFY_NODES=${PA_JOINT_VERIFY_NODES:-$NAMED_NODES 5396 6262 12578}
BLOCKS_TIME=${BLOCKS_TIME:-01:30:00}
BLOCKS_MEM=${BLOCKS_MEM:-96G}
JOINT_TIME=${JOINT_TIME:-04:00:00}
JOINT_SMALL_TIME=${JOINT_SMALL_TIME:-01:00:00}
JOINT_BUDGET_MIN=${JOINT_BUDGET_MIN:-195}
JOINT_SMALL_BUDGET_MIN=${JOINT_SMALL_BUDGET_MIN:-30}
JOINT_MEM=${JOINT_MEM:-64G}
JOINT_CPUS=${JOINT_CPUS:-8}
GPU_PARTITION=${BACPREDICT_GPU_PARTITION-ampere}
GPU_FLAGS=(--account="${BACPREDICT_GPU_ACCOUNT:-FLOTO-SL2-GPU}" ${GPU_PARTITION:+--partition="$GPU_PARTITION"}
           --gres="${BACPREDICT_GPU_GRES:-gpu:1}" --nodes=1 --ntasks=1)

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
    local n_species
    n_species=$(awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "species") c = i; next }
                         c && $c != "" { seen[$c] = 1 }
                         END { k = 0; for (v in seen) k++; print k }' "$SPLIT_TABLE")
    if [[ -z $SPECIES && ${n_species:-0} -gt 1 ]]; then
        die "$SPLIT_TABLE pools $n_species species in every split, and no species was named: every head
             would be fitted across species. Set PA_SPECIES (PA_SPECIES=paeruginosa)."
    fi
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
    PYTHONPATH="$ARRAY_REPO/src" "$PY" - "$SPLIT_TABLE" "$DRUG" "$SPECIES" "$COHORT_DIR" <<'PY'
import sys
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids

table, drug, species, cohort = sys.argv[1], sys.argv[2], sys.argv[3] or None, sys.argv[4]
label_map, train, validate, holdout = load_splits(table, species=species)
got = {"train": len(train), "validate": len(validate), "holdout": len(holdout)}
for name, fn, split in (("test_thinned", load_thinned_split_ids, "holdout"),
                        ("holdout_st", load_split_ids, "holdout_st")):
    try:
        got[name] = len(fn(table, split, species=species))
    except ValueError as exc:
        got[name] = f"unavailable ({exc})"
# PROJECT_STATE §3.11 records the k6 thinned PsA-only cohort for ciprofloxacin, and only for it.
# Another drug of that cohort, or another cohort entirely, has its own sizes, which nothing records yet:
# the gate prints them and compares nothing, because a comparison against ciprofloxacin-on-k6's would
# fail on every line and mean nothing. The cohort is part of the condition, not just the drug -- the k6
# sizes would read as a MISMATCH on every full-cohort run, and as a pass on a k6 run that was meant to
# be a full-cohort one. The condition reads the SPLIT TABLE, which is what decides the cohort:
# PA_SPLITS can be set on its own, and then the cohort directory still names k6 while the genomes are
# another cohort's.
expected = {"train": 2429, "validate": 600, "holdout": 1393, "test_thinned": 758, "holdout_st": 123}
if drug != "ciprofloxacin" or species is not None or "sketchlib_prune_k6" not in table:
    expected = {}
print(f"{'split':<14}{'read':>10}{'expected':>12}")
bad = 0
for key, value in got.items():
    want = expected.get(key, "--")
    flag = ""
    if isinstance(value, int) and isinstance(want, int) and value != want:
        flag, bad = "   <-- MISMATCH", bad + 1
    print(f"{key:<14}{value:>10}{str(want):>12}{flag}")
print(f"\nsplit table: {table}")
print(f"cohort dir: {cohort}")
print(f"species: {species or '(the whole table)'}")
print(f"scoreable 0/1 labels: {len(label_map)}")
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

# ------------------------------------------------------------------- the two-layer gene head

# The writer names its file with Python's "{c:g}", so the strength must be spelled the same way here:
# a literal 0.000001 would look for a file written as c1e-06, and every path built from it would miss.
c_tag() { printf '%g' "$1"; }
layer1_matrix() { echo "$LAYERED_OUT/per_node_cross_fit_logits_${DRUG}_c$(c_tag "$1").npz"; }
# A variant layer 1 at the same strength -- ST-grouped folds, or one resample's draw -- lives beside it
# under its own tag, in the gene-stability directory so the model of record's files are never touched.
stability_matrix() { echo "$STABILITY_OUT/per_node_cross_fit_logits_${DRUG}_c$(c_tag "$STABILITY_C1")_$1.npz"; }
masks_file() { echo "$STABILITY_OUT/st_resample_masks_${DRUG}.csv"; }
fit_ids_file() { echo "$STABILITY_OUT/fit_ids_r$1.txt"; }

stage_layer1_scores() {
    # One job per layer-1 strength. Each cross-fits every node's head on train (five folds, the same folds
    # for every node) and scores validate, holdout and ST155 with the head fitted on all of train.
    preflight
    mkdir -p "$LAYERED_OUT"
    echo "=== layer 1: per-node cross-fitted logits, train prevalence > $LAYER1_MIN_PREVALENCE -> $LAYERED_OUT"
    local c jid
    for c in $LAYER1_C; do
        if [[ -s $(layer1_matrix "$c") ]]; then
            echo "    C1=$c: $(layer1_matrix "$c") exists; not resubmitted"
            continue
        fi
        jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
            --job-name="pa-layer1$VARIANT_SUFFIX$JOB_TAG-c$c" --time="$LAYER1_TIME" --mem="$LAYER1_MEM" \
            --cpus-per-task="$LAYER1_CPUS" \
            --output="$LOGS/pa-layer1${VARIANT_SUFFIX}${JOB_TAG}-c${c}_%J.out" \
            --error="$LOGS/pa-layer1${VARIANT_SUFFIX}${JOB_TAG}-c${c}_%J.err" \
            --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
                bacpredict.engine.segment_amr_lr.write_per_node_cross_fit_scores \
                --split-table '$SPLIT_TABLE' --nuna-assignments '$NUNA' --embed-dir '$STORE_DIR' \
                --store-kind '$STORE_KIND' $EXTRA_FLAGS $SPECIES_FLAG $NODE_STORE_FLAG \
                --store-dtype float32 --out-dir '$LAYERED_OUT' --drug '$DRUG' --c '$c' \
                --min-prevalence '$LAYER1_MIN_PREVALENCE' --n-folds 5 --seed 1 \
                --segment-batch-size '$LAYER1_BATCH' --n-jobs '$LAYER1_CPUS'")
        resource_line "$jid" "pa-layer1$VARIANT_SUFFIX$JOB_TAG-c$c" "$LAYER1_MEM" "$LAYER1_CPUS" "$LAYER1_TIME"
    done
    # mem/wall: the 10 %-floor screen on this cohort (7,729 nodes, 3,822 genomes read, 16 cores) peaked at
    # 69.7 GiB and took 24 min for 16 batches of 500 nodes. This is 29 batches over 4,545 genomes.
}

stage_node_store() {
    # Build the node-major mirror of each per-protein store this variant reads. One job per store, one
    # genome scan per shard. Not per cohort and not per drug: the mirror is keyed to (assignment table,
    # per-protein store) and nothing else, so it is built once and read by every run afterwards.
    preflight
    mkdir -p "$NODE_STORE_ROOT"
    local dir kind jid name
    for i in "${!NODE_STORE_DIRS[@]}"; do
        name=$(basename "${NODE_STORE_DIRS[$i]}")
        if (( i == 0 )); then dir=$STORE_DIR; kind=$STORE_KIND; else dir=$BACFORMER; kind=bacformer; fi
        [[ $EMBEDDING_VARIANT == esm_bacformer && $i == 0 ]] && { dir=$ESM; kind=esm; }
        if [[ -s ${NODE_STORE_DIRS[$i]}/manifest.json ]]; then
            echo "    $name: already built; not resubmitted"
            continue
        fi
        echo "=== node-major mirror of $dir -> $NODE_STORE_ROOT/$name"
        jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
            --job-name="pa-node-store-$name" --time="$NODE_STORE_TIME" --mem="$NODE_STORE_MEM" \
            --cpus-per-task=4 \
            --output="$LOGS/pa-node-store-${name}_%J.out" --error="$LOGS/pa-node-store-${name}_%J.err" \
            --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
                bacpredict.engine.embedding.node_major_store \
                --nuna-assignments '$NUNA' --embed-dir '$dir' --store-kind '$kind' \
                --out-dir '$NODE_STORE_ROOT' --name '$name' \
                --nodes-per-shard '$NODE_STORE_SHARD' --pairs-per-shard '$NODE_STORE_PAIRS'")
        resource_line "$jid" "pa-node-store-$name" "$NODE_STORE_MEM" 4 "$NODE_STORE_TIME"
    done
    # mem/wall: 9,044 genomes x ~12 MB of mmapped store is ~108 GB of mapped pages, and a shard costs
    # about pairs x 960 x 6 bytes while it is assembled -- 23 GB at the 4M-pair budget. The budget, not
    # the node count, is what bounds it: Nuna's low node ids are its core genes, so the first 5,400
    # nodes are nearly 5,400 x every genome (~375 GB, which is how the first build was killed) while
    # the last 5,400 are a few hundred pairs. 55.8M pairs at 4M is ~14 shards, one genome scan each,
    # ~100 s a scan, plus writing 107 GB.
}

stage_weight_split() {
    # Refit a handful of genes' layer-1 heads and report, per store, the weight it carries and the share
    # of the logit it moves -- the only place the concatenated arm can be asked WHICH store it is using,
    # since layer 1 keeps the logit and not the head. Needs two stores: on a single-store variant there
    # is nothing to split.
    preflight
    [[ $EMBEDDING_VARIANT == esm_bacformer ]] || die "weight-split needs two stores in a slot: run it with
        PA_EMBEDDING_VARIANT=esm_bacformer, not '$EMBEDDING_VARIANT'"
    mkdir -p "$LAYERED_OUT"
    local out jid
    out="$LAYERED_OUT/concat_head_weight_split_${DRUG}.csv"
    echo "=== concatenated head weight split, $DRUG -> $out"
    jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
        --job-name="pa-weight-split-$DRUG" --time="$WEIGHT_SPLIT_TIME" --mem="$WEIGHT_SPLIT_MEM" \
        --cpus-per-task=2 \
        --output="$LOGS/pa-weight-split-${DRUG}_%J.out" --error="$LOGS/pa-weight-split-${DRUG}_%J.err" \
        --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
            bacpredict.apps.pa.concat_head_weight_split \
            --split-table '$SPLIT_TABLE' --nuna-assignments '$NUNA' --embed-dir '$STORE_DIR' \
            --store-kind '$STORE_KIND' $EXTRA_FLAGS $SPECIES_FLAG --store-dtype float32 \
            --nodes $WEIGHT_SPLIT_DETERMINANTS $WEIGHT_SPLIT_CONTROLS \
            --c $WEIGHT_SPLIT_C --permutation-c $WEIGHT_SPLIT_PERMUTATION_C \
            --n-permutations '$WEIGHT_SPLIT_PERMUTATIONS' --seed 1 \
            --min-prevalence '$LAYER1_MIN_PREVALENCE' --out-csv '$out'")
    resource_line "$jid" "pa-weight-split-$DRUG" "$WEIGHT_SPLIT_MEM" 2 "$WEIGHT_SPLIT_TIME"
    # Threads pinned and no worker pool: every other layer-1 number of record was fitted single-threaded,
    # and an lbfgs fit only reproduces to ~1e-3 across thread counts. mem: the concatenated store's own
    # 3-node gate peaked at 67.1 GiB on this cohort, and the scan is what costs, not the node count.
}

stage_layer1_verify() {
    # A second build of the two named genes' heads, through the pooled arms' feature path instead of the
    # segment sweep, compared with the first C1's matrix in every scored genome's logit.
    preflight
    local first jid
    first=$(layer1_matrix "${LAYER1_C%% *}")
    [[ -s $first ]] || die "no score matrix at $first -- run layer1-scores first"
    jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
        --job-name="pa-layer1-verify" --time="$VERIFY_TIME" --mem="$VERIFY_MEM" --cpus-per-task=2 \
        --output="$LOGS/pa-layer1-verify_%J.out" --error="$LOGS/pa-layer1-verify_%J.err" \
        --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
            bacpredict.engine.segment_amr_lr.verify_per_node_cross_fit_scores \
            --scores '$first' --split-table '$SPLIT_TABLE' --nuna-assignments '$NUNA' --embed-dir '$ESM' \
            --store-kind esm $SPECIES_FLAG --nodes $GYRA $GYRB")
    resource_line "$jid" "pa-layer1-verify" "$VERIFY_MEM" 2 "$VERIFY_TIME"
    # mem/wall: the same two builds as a one-off ran 1 m 56 s and peaked at 55.6 GB (job 58511545); the
    # Nuna assignment table for the cohort is most of it.
}

stage_layer2_gate() {
    # Three gates, before any new number is trusted. Reads the report layer1-verify wrote; fits nothing.
    preflight
    local first record report
    first=$(layer1_matrix "${LAYER1_C%% *}")
    report=${first%.npz}.verification.json
    record=$SUBSET_OUT/two_gene_decomposition_${DRUG}.csv
    [[ -s $report ]] || die "no verification report at $report -- run layer1-verify first"
    [[ -s $record ]] || die "no two-gene decomposition of record at $record"
    "$PY" - "$report" "$record" "$GYRA" "$GYRB" "$LAYER1_EXPECTED_NODES" <<'PY'
import json
import sys

import pandas as pd

report_path, record_csv, gyra, gyrb, expected_nodes = sys.argv[1:]
gyra, gyrb, expected_nodes = int(gyra), int(gyrb), int(expected_nodes)
report = json.load(open(report_path))
aurocs = pd.DataFrame(report["aurocs"]).set_index(["quantity", "source", "readout"])
record = pd.read_csv(record_csv)
record = record[record["representation"] == "esm"].set_index("readout")
bad = 0


def line(name, got, want, tolerance):
    global bad
    ok = abs(got - want) <= tolerance
    bad += not ok
    places = 0 if tolerance == 0 else 5  # a count is compared exactly and printed whole
    print(f"  {name:<46}{got:>12.{places}f}{want:>12.{places}f}{got - want:>+11.{places}f}"
          f"{'' if ok else '   <-- FAIL'}")


print(f"matrix {report['scores']}\n  C1 = {report['c1']:g}\n")
print("gate 1 -- the matrix equals a second build of the same heads, genome by genome")
print(f"  {'':<46}{'max |diff|':>12}{'tolerance':>12}")
for node in report["nodes"]:
    ok = node["within_tolerance"]
    bad += not ok
    print(f"  logit, node {node['node_id']}, {node['n_scored_genomes_compared']} scored genomes".ljust(48)
          + f"{node['max_abs_logit_difference']:>12.2e}{report['logit_tolerance']:>12.0e}"
          + ("" if ok else "   <-- FAIL")
          + f"   ({node['genomes_lacking_the_node']} lack it, {node['multi_copy_genomes']} carry it twice)")
for fault in report["faults"]:
    print(f"  FAULT: {fault}")

print("\ngate 2 -- that second build, in the record's own arithmetic (float64, each read-out scored as its")
print("          own batch), returns the numbers of record")
print(f"  {'':<46}{'second build':>12}{'of record':>12}{'diff':>11}")
for readout in record.index:
    for name, quantity, column in ((f"node {gyra} alone", f"node {gyra} alone", "auroc_a_solo"),
                                   (f"node {gyrb} alone", f"node {gyrb} alone", "auroc_b_solo"),
                                   ("two-gene fit", "two-gene fit, layer 2 on validate", "auroc_stacked_solo_scores")):
        got = aurocs.loc[(quantity, "second_build_float64_as_the_record", readout), "auroc"]
        line(f"{name}, {readout}", got, record.loc[readout, column], 1e-4)

print("\ngate 3 -- the genomes and nodes the matrix holds")
print(f"  {'':<46}{'matrix':>12}{'expected':>12}{'diff':>11}")
counts = {**report["n_genomes_in_matrix"], **{k: v for k, v in report["n_readout_genomes"].items()
                                              if k not in report["n_genomes_in_matrix"]}}
for name, want in {"train": 2429, "validate": 600, "holdout": 1393, "test_thinned": 758, "holdout_st": 123}.items():
    line(f"genomes, {name}", counts.get(name, 0), want, 0)
line("nodes above the train-prevalence floor", report["n_nodes_in_matrix"], expected_nodes, 0)
line("layer-1 fits that hit the iteration cap", report["n_fits_hit_iteration_cap"], 0, 0)

print("\nfor information, not a gate -- the same heads' AUROC from each computation. Where they differ the")
print("logits do not: genomes with one allele tie only to float precision, and AUROC counts the last bit.")
print("ties_at_4_places rounds the logits first, and is the column that does not move.")
show = aurocs.reset_index()
show = show[show["quantity"].str.startswith("node")]
wide = show.pivot_table(index=["quantity", "readout"], columns="source",
                        values=["auroc", "auroc_ties_at_4_places", "n_distinct_scores"], sort=False)
with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
    print(wide.to_string())
if bad:
    sys.exit(f"\n{bad} gate line(s) failed. No layered number is to be trusted until they pass.")
print("\nall three gates pass")
PY
}

submit_layer2() {  # submit_layer2 <penalty> <input-set name> <selector flags...>
    local penalty=$1 name=$2; shift 2
    submit_layer2_arm "${penalty}_$name" "$penalty" "$@"
}

submit_layer2_arm() {  # submit_layer2_arm <arm> <penalty> <selector and other flags...>
    local arm=$1 penalty=$2; shift 2
    local jid flags matrices c
    matrices=""
    for c in $LAYER1_C; do matrices+=" '$(layer1_matrix "$c")'"; done
    flags=$(printf '%q ' "$@")
    jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
        --job-name="pa-layer2$JOB_TAG-$arm" --time="$LAYER2_TIME" --mem="$LAYER2_MEM" \
        --cpus-per-task="$LAYER2_CPUS" \
        --output="$LOGS/pa-layer2${JOB_TAG}-${arm}_%J.out" --error="$LOGS/pa-layer2${JOB_TAG}-${arm}_%J.err" \
        "${DEPENDENCY[@]}" \
        --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
            bacpredict.engine.segment_amr_lr.fit_layered_gene_head \
            --scores $matrices --split-table '$SPLIT_TABLE' --out-dir '$LAYERED_OUT' --drug '$DRUG' \
            --arm '$arm' --penalty '$penalty' --report-nodes $NAMED_NODES --n-jobs '$LAYER2_CPUS' \
            $SPECIES_FLAG \
            ${PA_LAYER2_EXTRA:-} $flags")
    resource_line "$jid" "pa-layer2$JOB_TAG-$arm" "$LAYER2_MEM" "$LAYER2_CPUS" "$LAYER2_TIME"
}

# --------------------------------------------------------------------------------------------------
# Gene stability: which of the genes the all-gene lasso keeps does it keep for a reason that survives
# the population structure. Three runs, all on the layer-2 lasso over every in-band gene.
# --------------------------------------------------------------------------------------------------

submit_layer2_on() {  # submit_layer2_on <arm> <score matrix> <extra flags...>
    local arm=$1 matrix=$2; shift 2
    local jid flags=""
    # printf applies its format once even with no arguments, so an empty "$@" would yield a quoted empty
    # string -- which --cross-check-solvers, taking nargs="*", then swallows as its value.
    (( $# > 0 )) && flags=$(printf '%q ' "$@")
    jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
        --job-name="pa-stab-$arm" --time="$FINE_TIME" --mem="$FINE_MEM" --cpus-per-task=2 \
        --output="$LOGS/pa-stab-${arm}_%J.out" --error="$LOGS/pa-stab-${arm}_%J.err" \
        "${DEPENDENCY[@]}" \
        --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
            bacpredict.engine.segment_amr_lr.fit_layered_gene_head \
            --scores '$matrix' --split-table '$SPLIT_TABLE' --out-dir '$STABILITY_OUT' --drug '$DRUG' \
            --arm '$arm' --penalty lasso --all-nodes --report-nodes $NAMED_NODES $SPECIES_FLAG \
            --values-per-decade '$FINE_PER_DECADE' --cross-check-solvers liblinear $flags")
    resource_line "$jid" "pa-stab-$arm" "$FINE_MEM" 2 "$FINE_TIME"
    LAST_JID=$jid
}

stage_entry_order() {
    # Run A. The lasso of record's own ranking: at ten times the path density genes enter close to one at
    # a time, so the C2 at which each first takes a weight is an order the estimator chose, not a reading
    # of weights it settled on once every gene was in. No new layer 1.
    preflight
    mkdir -p "$STABILITY_OUT"
    local matrix; matrix=$(layer1_matrix "$STABILITY_C1")
    [[ -s $matrix ]] || die "no layer-1 matrix at $matrix -- run layer1-scores first"
    echo "=== Run A: the order of entry, $FINE_PER_DECADE C2 values per decade -> $STABILITY_OUT"
    DEPENDENCY=()
    submit_layer2_on "lasso_allgenes_fine" "$matrix"
    # wall: the path of record is 25 points and took minutes; this is about ten times that.
}

stage_st_folds() {
    # Run C. The same model with layer 1's cross-fit folds grouped by ST, so no train genome is scored by
    # a head that saw another member of its own lineage. Everything else is the run of record.
    preflight
    mkdir -p "$STABILITY_OUT"
    echo "=== Run C: layer 1 at C1=$STABILITY_C1 with folds grouped by $STABILITY_UNIT -> $STABILITY_OUT"
    local matrix jid; matrix=$(stability_matrix stfolds)
    if [[ -s $matrix ]]; then
        echo "    $matrix exists; layer 1 not resubmitted"
        DEPENDENCY=()
    else
        jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
            --job-name="pa-stab-l1-stfolds" --time="$LAYER1_TIME" --mem="$LAYER1_MEM" \
            --cpus-per-task="$LAYER1_CPUS" \
            --output="$LOGS/pa-stab-l1-stfolds_%J.out" --error="$LOGS/pa-stab-l1-stfolds_%J.err" \
            --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
                bacpredict.engine.segment_amr_lr.write_per_node_cross_fit_scores \
                --split-table '$SPLIT_TABLE' --nuna-assignments '$NUNA' --embed-dir '$ESM' --store-kind esm \
                --store-dtype float32 --out-dir '$STABILITY_OUT' --drug '$DRUG' --c '$STABILITY_C1' \
                --min-prevalence '$LAYER1_MIN_PREVALENCE' --n-folds 5 --seed 1 \
                --fold-group-column '$STABILITY_UNIT' --tag stfolds \
                --segment-batch-size 500 --n-jobs '$LAYER1_CPUS'")
        resource_line "$jid" "pa-stab-l1-stfolds" "$LAYER1_MEM" "$LAYER1_CPUS" "$LAYER1_TIME"
        DEPENDENCY=(--dependency="afterok:$jid")
    fi
    submit_layer2_on "lasso_allgenes_stfolds" "$matrix"
    DEPENDENCY=()
}

stage_stability_draw() {
    # Run B, first half. Draw the resamples and write one fit-id list per resample for layer 1 to read.
    preflight
    mkdir -p "$STABILITY_OUT"
    echo "=== Run B: drawing $STABILITY_N resamples of whole $STABILITY_UNIT units -> $(masks_file)"
    env $ONE_THREAD PYTHONPATH="$ARRAY_REPO/src" "$PY" \
        -m bacpredict.engine.segment_amr_lr.st_resampling \
        --split-table "$SPLIT_TABLE" --out-dir "$STABILITY_OUT" --drug "$DRUG" \
        --n-resamples "$STABILITY_N" --seed "$STABILITY_SEED" \
        --keep-probability "$STABILITY_KEEP" --unit-column "$STABILITY_UNIT" || die "the draw failed"
    local i
    for ((i = 0; i < STABILITY_N; i++)); do
        [[ -s $(fit_ids_file "$i") ]] || die "the draw wrote no fit-id list at $(fit_ids_file "$i")"
    done
    echo "    wrote $STABILITY_N fit-id lists; now run: $0 stability"
    # The draw is seconds of CPU on the login node: it reads one split table and writes small text files.
}

stage_stability() {
    # Run B, second half. One chain per resample: its own layer 1 (its draw, ST-grouped folds) then its
    # own layer-2 lasso over every gene at the fine path density, so the order of entry is comparable.
    preflight
    [[ -s $(masks_file) ]] || die "no resample masks at $(masks_file) -- run stability-draw first"
    echo "=== Run B: $STABILITY_N resamples, each its own layer 1 then layer 2 -> $STABILITY_OUT"
    local i tag matrix jid
    for ((i = 0; i < STABILITY_N; i++)); do
        tag="r$i"
        matrix=$(stability_matrix "$tag")
        [[ -s $(fit_ids_file "$i") ]] || die "no fit-id list at $(fit_ids_file "$i")"
        if [[ -s $matrix ]]; then
            echo "    resample $i: $matrix exists; layer 1 not resubmitted"
            DEPENDENCY=()
        else
            jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
                --job-name="pa-stab-l1-$tag" --time="$LAYER1_TIME" --mem="$LAYER1_MEM" \
                --cpus-per-task="$LAYER1_CPUS" \
                --output="$LOGS/pa-stab-l1-${tag}_%J.out" --error="$LOGS/pa-stab-l1-${tag}_%J.err" \
                --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
                    bacpredict.engine.segment_amr_lr.write_per_node_cross_fit_scores \
                    --split-table '$SPLIT_TABLE' --nuna-assignments '$NUNA' --embed-dir '$ESM' \
                    --store-kind esm --store-dtype float32 --out-dir '$STABILITY_OUT' --drug '$DRUG' \
                    --c '$STABILITY_C1' --min-prevalence '$LAYER1_MIN_PREVALENCE' --n-folds 5 --seed 1 \
                    --fit-ids-file '$(fit_ids_file "$i")' --fold-group-column '$STABILITY_UNIT' \
                    --tag '$tag' --segment-batch-size 500 --n-jobs '$LAYER1_CPUS'")
            resource_line "$jid" "pa-stab-l1-$tag" "$LAYER1_MEM" "$LAYER1_CPUS" "$LAYER1_TIME"
            DEPENDENCY=(--dependency="afterok:$jid")
        fi
        submit_layer2_on "lasso_allgenes_$tag" "$matrix"
    done
    DEPENDENCY=()
    # mem/wall: a resample fits on about half of train, so its layer 1 is lighter than the 30 min and
    # 80 GiB of the full run at this strength; the request is left at the full run's, which is safe.
}

stage_stability_collect() {
    # How often each gene is among the first 10, 20, 30 and 50 to enter, over the resamples, beside what
    # the single fit of record said about it.
    preflight
    local i entry readout missing
    entry=(); readout=(); missing=0
    for ((i = 0; i < STABILITY_N; i++)); do
        local e="$STABILITY_OUT/lasso_allgenes_r${i}_layered_gene_head_entry_order_${DRUG}.csv"
        local r="$STABILITY_OUT/lasso_allgenes_r${i}_layered_gene_head_${DRUG}.csv"
        if [[ -s $e ]]; then
            entry+=("$i=$e")
            [[ -s $r ]] && readout+=("$i=$r")
        else
            echo "    resample $i has no order of entry yet ($e)"
            missing=$((missing + 1))
        fi
    done
    (( ${#entry[@]} > 0 )) || die "no resample has finished: nothing to count"
    (( missing == 0 )) || die "$missing of $STABILITY_N resamples are unfinished; a short count would \
read as the whole experiment. Wait for them, or set PA_STABILITY_N to what has finished."
    echo "=== counting ${#entry[@]} resamples -> $STABILITY_OUT"
    local readout_flag=(); (( ${#readout[@]} > 0 )) && readout_flag=(--readout "${readout[@]}")
    env $ONE_THREAD PYTHONPATH="$ARRAY_REPO/src" "$PY" \
        -m bacpredict.engine.segment_amr_lr.collect_gene_stability \
        --entry-order "${entry[@]}" "${readout_flag[@]}" \
        --reference-weights "$LAYERED_OUT/lasso_allgenes_layered_gene_head_weights_${DRUG}.csv" \
        --out-dir "$STABILITY_OUT" --drug "$DRUG" || die "the count failed"
}

stage_layer2_fit() {
    # Two penalties x four input sets of genes. Every arm reads all the layer-1 matrices, fits its C2 path
    # on each, and lets validate choose C1 and C2 together. The read-outs are reported, never consulted.
    preflight
    [[ -s $RANKING ]] || die "no per-node ranking at $RANKING -- the top-$TOP_N input set is taken from it"
    require_layer1_matrices
    echo "=== layer 2 over C1 in {$LAYER1_C} -> $LAYERED_OUT"
    local penalty check
    for penalty in ridge lasso; do
        # The lasso of record is skglm's; each chosen point is refitted by other solvers. saga is exact but
        # needs minutes a point on every gene, so it cross-checks the three sets it can afford.
        check=()
        [[ $penalty == lasso ]] && check=(--cross-check-solvers saga liblinear)
        submit_layer2 "$penalty" gyra_gyrb --nodes "$GYRA" "$GYRB" "${check[@]}"
        submit_layer2 "$penalty" fq3       --nodes "$GYRA" "$GYRB" "$PARC" "${check[@]}"
        submit_layer2 "$penalty" "top$TOP_N" --ranking-csv "$RANKING" --top-n "$TOP_N" "${check[@]}"
        [[ $penalty == lasso ]] && check=(--cross-check-solvers liblinear)
        submit_layer2 "$penalty" allgenes  --all-nodes "${check[@]}"
    done
    # mem/cores: a matrix is 255 MB and each of the four workers holds one as float64 with its train copy,
    # about 2 GB. wall: on a synthetic matrix of the real size the ridge path took 37 s and the lasso path
    # 5 min per C1; real gene scores are more correlated, so this is padded, and 2 h still routes to short.
}

stage_fine_chain() {
    # One command for a drug that has nothing yet: every layer-1 strength, then the fine all-gene lasso
    # behind them. The lasso is `entry-order` (Run A) generalised -- Run A read one matrix because six
    # strengths had already been fitted for ciprofloxacin and validate had chosen among them. Here C1 and
    # C2 are chosen together on validate, as the plan's layer-2 arms do, and the path is ten times as
    # dense, so genes enter close to one at a time and the order of entry is the estimator's own ranking.
    preflight
    mkdir -p "$LAYERED_OUT"
    echo "=== $DRUG: layer 1 over C1 in {$LAYER1_C}, then the fine all-gene lasso -> $LAYERED_OUT"
    local c jid after=()
    for c in $LAYER1_C; do
        if [[ -s $(layer1_matrix "$c") ]]; then
            echo "    C1=$c: $(layer1_matrix "$c") exists; not resubmitted"
            continue
        fi
        jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
            --job-name="pa-l1$VARIANT_SUFFIX$JOB_TAG-$DRUG-c$c" --time="$LAYER1_TIME" --mem="$LAYER1_MEM" \
            --cpus-per-task="$LAYER1_CPUS" \
            --output="$LOGS/pa-l1${VARIANT_SUFFIX}${JOB_TAG}-${DRUG}-c${c}_%J.out" \
            --error="$LOGS/pa-l1${VARIANT_SUFFIX}${JOB_TAG}-${DRUG}-c${c}_%J.err" \
            --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
                bacpredict.engine.segment_amr_lr.write_per_node_cross_fit_scores \
                --split-table '$SPLIT_TABLE' --nuna-assignments '$NUNA' --embed-dir '$STORE_DIR' \
                --store-kind '$STORE_KIND' $EXTRA_FLAGS $SPECIES_FLAG $NODE_STORE_FLAG \
                --store-dtype float32 --out-dir '$LAYERED_OUT' --drug '$DRUG' --c '$c' \
                --min-prevalence '$LAYER1_MIN_PREVALENCE' --n-folds 5 --seed 1 \
                --segment-batch-size '$LAYER1_BATCH' --n-jobs '$LAYER1_CPUS'")
        resource_line "$jid" "pa-l1$VARIANT_SUFFIX$JOB_TAG-$DRUG-c$c" "$LAYER1_MEM" "$LAYER1_CPUS" "$LAYER1_TIME"
        after+=("$jid")
    done
    DEPENDENCY=()
    (( ${#after[@]} > 0 )) && DEPENDENCY=(--dependency="afterok:$(IFS=:; echo "${after[*]}")")
    # The fine path is ten times the points of the path of record, so it takes the fine job's wall.
    LAYER2_TIME=$FINE_TIME
    LAYER2_MEM=$FINE_MEM
    submit_layer2_arm lasso_allgenes_fine lasso --all-nodes \
        --values-per-decade "$FINE_PER_DECADE" --cross-check-solvers liblinear
    DEPENDENCY=()
}

require_layer1_matrices() {
    local c
    for c in $LAYER1_C; do
        [[ -s $(layer1_matrix "$c") ]] || die "no score matrix for C1=$c at $(layer1_matrix "$c").
        Run layer1-scores, or set PA_LAYER1_C to the strengths that exist."
    done
}

stage_layer2_elastic_net() {
    # The plan's Addendum B: run where ridge and lasso disagree, which is the 100-gene and all-gene input
    # sets. The path starts at the mix's own all-zero point. saga can cross-check 100 genes; over every gene
    # it cannot be afforded, and the solver-free optimality check written with every arm stands in.
    preflight
    [[ -s $RANKING ]] || die "no per-node ranking at $RANKING -- the top-$TOP_N input set is taken from it"
    require_layer1_matrices
    echo "=== layer 2, elastic net at lasso shares {$LASSO_SHARES}, over C1 in {$LAYER1_C} -> $LAYERED_OUT"
    local share tag
    for share in $LASSO_SHARES; do
        tag=enet$(awk -v s="$share" 'BEGIN { printf "%02.0f", s * 100 }')
        submit_layer2_arm "${tag}_top$TOP_N" elastic_net --lasso-share "$share" \
            --ranking-csv "$RANKING" --top-n "$TOP_N" --cross-check-solvers saga
        submit_layer2_arm "${tag}_allgenes" elastic_net --lasso-share "$share" --all-nodes --cross-check-solvers
    done
}

stage_layer2_refits() {
    preflight
    require_layer1_matrices
    echo "=== layer 2, two refits of the all-gene lasso's question, over C1 in {$LAYER1_C} -> $LAYERED_OUT"
    local efflux other
    read -r -a efflux <<<"$EFFLUX_QNR_NODES"
    read -r -a other <<<"$OTHER_CLASS_NODES"
    submit_layer2 ridge gyra_gyrb_efflux_qnr --nodes "$GYRA" "$GYRB" "${efflux[@]}"
    submit_layer2 lasso gyra_gyrb_efflux_qnr --nodes "$GYRA" "$GYRB" "${efflux[@]}" \
        --cross-check-solvers saga liblinear
    submit_layer2 lasso allgenes_without_other_class --all-nodes --exclude-nodes "${other[@]}" \
        --cross-check-solvers liblinear
}

stage_joint_blocks() {
    preflight
    local first jid
    first=$(layer1_matrix "${LAYER1_C%% *}")
    [[ -s $first ]] || die "no score matrix at $first -- the block store is verified against it"
    mkdir -p "$JOINT_OUT"
    echo "=== joint group lasso: node blocks, train prevalence > $LAYER1_MIN_PREVALENCE -> $JOINT_BLOCKS"
    # shellcheck disable=SC2086
    jid=$(sbatch --parsable "${CPU_FLAGS[@]}" \
        --job-name="pa-joint-blocks" --time="$BLOCKS_TIME" --mem="$BLOCKS_MEM" --cpus-per-task=2 \
        --output="$LOGS/pa-joint-blocks_%J.out" --error="$LOGS/pa-joint-blocks_%J.err" \
        --wrap="cd '$ARRAY_REPO' && $ONE_THREAD PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
            bacpredict.engine.segment_amr_lr.write_node_block_store \
            --split-table '$SPLIT_TABLE' --nuna-assignments '$NUNA' --embed-dir '$ESM' --store-kind esm \
            --store-dtype float32 --out-dir '$JOINT_OUT' --drug '$DRUG' \
            --min-prevalence '$LAYER1_MIN_PREVALENCE' --segment-batch-size 500 \
            --verify-against-scores '$first' --verify-nodes $JOINT_VERIFY_NODES")
    resource_line "$jid" "pa-joint-blocks" "$BLOCKS_MEM" 2 "$BLOCKS_TIME"
    # mem: measured. The first build asked for 64 GB and its peak sat at that request (64.0 GiB), so this
    # asks for half as much again. wall: it took 36 min; 29 scans of the store at about a minute each, plus
    # 107 GB written.
}

submit_joint() {  # submit_joint <arm> <wall> <flags...>
    local arm=$1 wall=$2; shift 2
    local jid flags job
    [[ -s $JOINT_BLOCKS/manifest.json ]] || die "no block store at $JOINT_BLOCKS -- run joint-blocks first"
    "$PY" - "$JOINT_BLOCKS/verification.json" <<'PY' || die "the block store has not passed its check against layer 1"
import json, sys
sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)
PY
    flags=$(printf '%q ' "$@")
    jid=$(sbatch --parsable "${GPU_FLAGS[@]}" \
        --job-name="pa-$arm" --time="$wall" --mem="$JOINT_MEM" --cpus-per-task="$JOINT_CPUS" \
        --output="$LOGS/pa-${arm}_%J.out" --error="$LOGS/pa-${arm}_%J.err" \
        --wrap="cd '$ARRAY_REPO' && PYTHONPATH='$ARRAY_REPO/src' '$PY' -m \
            bacpredict.engine.segment_amr_lr.fit_joint_group_lasso \
            --block-store '$JOINT_BLOCKS' --split-table '$SPLIT_TABLE' --out-dir '$JOINT_OUT' --drug '$DRUG' \
            --arm '$arm' --report-nodes $NAMED_NODES ${PA_JOINT_EXTRA:-} $flags")
    jid=${jid%%;*}
    job=$(scontrol show job "$jid")
    echo "JOB $jid pa-$arm | GPU x1 | $(grep -m1 -oE 'ReqTRES=[^ ]+' <<<"$job") | wall=$wall" \
         "| $(grep -m1 -oE 'Partition=[^ ]+' <<<"$job")"
}

stage_joint_fit_small() {
    preflight
    [[ -s $RANKING ]] || die "no per-node ranking at $RANKING -- the top-$TOP_N input set is taken from it"
    echo "=== joint group lasso, the $TOP_N-gene input set, with skglm's dense solver as reference -> $JOINT_OUT"
    submit_joint "joint_top$TOP_N" "$JOINT_SMALL_TIME" --ranking-csv "$RANKING" --top-n "$TOP_N" \
        --reference-points 3 --time-budget-minutes "$JOINT_SMALL_BUDGET_MIN"
    # mem: 100 genes are 0.9 GB of blocks; the reference fit holds the dense matrix in float64, 1.9 GB.
}

stage_joint_fit() {
    preflight
    echo "=== joint group lasso, every gene -> $JOINT_OUT"
    submit_joint joint_allgenes "$JOINT_TIME" --all-nodes --time-budget-minutes "$JOINT_BUDGET_MIN"
    # mem: the 57 GB of train blocks go to the GPU a shard at a time (2 GB each), so the host holds one
    # shard and, per kept gene, 8 MB of the other genomes' blocks. wall: 4 h is the most that still
    # routes to short_gpu. The path stops on validate; if it has not by JOINT_BUDGET_MIN minutes of
    # fitting it ends there with the points it has, which leaves the rest of the wall to write them.
}

stage_joint_collect() {
    preflight
    env PYTHONPATH="$ARRAY_REPO/src" "$PY" - "$JOINT_OUT" "$LAYERED_OUT" "$SUBSET_OUT" "$DRUG" <<'PY'
import sys
from pathlib import Path

import pandas as pd

from bacpredict.engine.segment_amr_lr.paired_arm_bootstrap import paired_auroc_difference

joint_dir, layered_dir, subset_dir, drug = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
tables = sorted(joint_dir.glob(f"*_joint_group_lasso_{drug}.csv"))
if not tables:
    sys.exit(f"no joint arm tables in {joint_dir}")
frame = pd.concat([pd.read_csv(t) for t in tables], ignore_index=True)
frame.to_csv(joint_dir / f"all_arms_joint_group_lasso_table_{drug}.csv", index=False)
show = pd.option_context("display.width", 220, "display.max_columns", 40, "display.float_format", "{:.4f}".format)
with show:
    print("=== each joint arm at the lambda validate chose\n")
    print(frame[["arm", "n_nodes", "lam_over_lam_max", "n_genes_kept", "readout", "n_eval", "validate_auroc",
                 "auroc", "auroc_ties_at_4_places", "auprc", "balanced_accuracy", "sensitivity", "specificity",
                 "converged", "optimality_violation", "n_path_points", "path_stopped_because"]].to_string(index=False))
    for arm in frame["arm"].unique():
        path = pd.read_csv(joint_dir / f"{arm}_joint_group_lasso_path_{drug}.csv")
        print(f"\n=== {arm}: the path (validate chooses; the read-outs are report only)\n")
        print(path.drop(columns=["arm"]).to_string(index=False))

    # Paired on the genomes both arms scored. The two-layer arm on the same input set is the comparison
    # of record; gyrA alone and the two-gene and all-gene two-layer lassos place it on the same ladder.
    layered = pd.read_csv(layered_dir / f"all_arms_layered_gene_head_table_{drug}.csv")
    c1_of = dict(layered[layered["c1_chosen"]].drop_duplicates("arm")[["arm", "c1"]].itertuples(index=False))
    boot = []
    for arm in frame["arm"].unique():
        mine = joint_dir / f"{arm}_joint_group_lasso_scores_{drug}.npz"
        input_set = arm.split("_", 1)[1]
        others = {"gyrA alone (pool_gyra_selc)": subset_dir / f"pool_gyra_selc_set_mean_scores_{drug}.npz"}
        for other in dict.fromkeys([f"lasso_{input_set}", f"ridge_{input_set}", "lasso_gyra_gyrb", "lasso_allgenes"]):
            if other in c1_of:
                others[other] = layered_dir / f"{other}_layered_gene_head_scores_{drug}_c{c1_of[other]:g}.npz"
        for label, other in others.items():
            if not other.exists():
                print(f"(no scores at {other}; bootstrap against {label} skipped)")
                continue
            for readout in ("holdout", "test_thinned", "holdout_st"):
                try:
                    boot.append({"arm": arm, "minus": label, **paired_auroc_difference(mine, other, readout)})
                except (KeyError, ValueError) as exc:
                    print(f"(bootstrap of {arm} against {label} on {readout} skipped: {exc})")
    if boot:
        boot = pd.DataFrame(boot)
        boot.to_csv(joint_dir / f"all_arms_joint_group_lasso_paired_bootstrap_{drug}.csv", index=False)
        print("\n=== paired bootstrap of the AUROC difference (joint arm minus comparator)\n")
        print(boot.to_string(index=False))
PY
}

stage_layer2_collect() {
    preflight
    # shellcheck disable=SC2086
    env $ONE_THREAD PYTHONPATH="$ARRAY_REPO/src" "$PY" - "$LAYERED_OUT" "$SUBSET_OUT" "$DRUG" $NAMED_NODES <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

from bacpredict.engine.segment_amr_lr.paired_arm_bootstrap import paired_auroc_difference

out_dir, subset_dir, drug = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
named = [int(n) for n in sys.argv[4:]]
tables = sorted(t for t in out_dir.glob(f"*_layered_gene_head_{drug}.csv"))
if not tables:
    sys.exit(f"no layered arm tables in {out_dir}")
frame = pd.concat([pd.read_csv(t) for t in tables], ignore_index=True)
for column in ("lasso_share", "optimality_violation"):  # absent from an arm fitted before they were written
    if column not in frame:
        frame[column] = float("nan")
frame.to_csv(out_dir / f"all_arms_layered_gene_head_table_{drug}.csv", index=False)
chosen = frame[frame["c1_chosen"]]
show = pd.option_context("display.width", 220, "display.max_columns", 40, "display.float_format", "{:.4f}".format)

with show:
    print("=== each arm at the C1 and C2 validate chose\n")
    print(chosen[["arm", "lasso_share", "n_nodes", "c1", "c2", "n_genes_kept", "readout", "n_eval",
                  "validate_auroc", "auroc",
                  "auroc_ties_at_4_places", "n_distinct_scores", "auprc", "balanced_accuracy", "sensitivity",
                  "specificity"]].to_string(index=False))
    print("\n=== holdout AUROC by layer-1 strength (each C1 at its own best C2; * = the C1 validate chose)\n")
    by_c1 = frame[frame["readout"] == "holdout"].assign(
        cell=lambda d: d["auroc"].map("{:.4f}".format) + d["c1_chosen"].map({True: "*", False: " "}))
    print(by_c1.pivot(index="arm", columns="c1", values="cell").to_string())
    print("\n=== validate AUROC by layer-1 strength -- what the choice was made on\n")
    print(frame[frame["readout"] == "holdout"].pivot(index="arm", columns="c1", values="validate_auroc").to_string())
    flags = chosen.drop_duplicates("arm")[["arm", "converged", "optimality_violation", "n_path_points",
                                           "path_stopped_early", "path_extended_strong", "path_extended_weak",
                                           "best_is_at_a_path_end", "no_model_beats_chance"]
                                          + [c for c in chosen.columns if c.startswith("cross_check_")]]
    print("\n=== path and solver checks at the chosen point\n")
    print(flags.to_string(index=False))

    rows = []
    for manifest in sorted(out_dir.glob(f"*_layered_gene_head_{drug}_manifest.json")):
        m = json.loads(manifest.read_text())
        for r in m["reported_nodes"]:
            if r["c1"] == m["c1_chosen"] and r["node_id"] in named:
                rows.append({"arm": m["arm"], "n_nodes": m["n_nodes"], **r})
    if rows:
        print("\n=== the named genes at the chosen point (rank is by |weight| x train sd of the gene's logit)\n")
        print(pd.DataFrame(rows).to_string(index=False))

    # Paired on the genomes both arms scored. Every arm: against gyrA alone, against the two-gene arm (of
    # its own penalty where that exists, else the lasso's), and against the all-gene lasso. An arm that is
    # not ridge: against ridge on the same input set. An elastic net: against the lasso on the same input
    # set too. The interval covers the draw of held-out genomes only, never the fit.
    c1_of = dict(chosen.drop_duplicates("arm")[["arm", "c1"]].itertuples(index=False))
    penalty_of = dict(chosen.drop_duplicates("arm")[["arm", "penalty"]].itertuples(index=False))

    def scores_of(name):
        return out_dir / f"{name}_layered_gene_head_scores_{drug}_c{c1_of[name]:g}.npz"

    boot = []
    for arm in c1_of:
        mine = scores_of(arm)
        prefix, input_set = arm.split("_", 1)
        others = {"gyrA alone (pool_gyra_selc)": subset_dir / f"pool_gyra_selc_set_mean_scores_{drug}.npz"}
        wanted = [f"{prefix}_gyra_gyrb" if f"{prefix}_gyra_gyrb" in c1_of else "lasso_gyra_gyrb"]
        if penalty_of[arm] != "ridge":
            wanted.append(f"ridge_{input_set}")
        if penalty_of[arm] == "elastic_net":
            wanted.append(f"lasso_{input_set}")
        wanted.append("lasso_allgenes")
        for other_arm in wanted:
            if other_arm != arm and other_arm in c1_of:
                others[other_arm] = scores_of(other_arm)
        for label, other in others.items():
            if not other.exists():
                print(f"(no scores at {other}; bootstrap against {label} skipped)")
                continue
            for readout in ("holdout", "test_thinned", "holdout_st"):
                try:
                    boot.append({"arm": arm, "minus": label, **paired_auroc_difference(mine, other, readout)})
                except (KeyError, ValueError) as exc:  # a read-out one arm lacks, or two different genome sets
                    print(f"(bootstrap of {arm} against {label} on {readout} skipped: {exc})")
    if boot:
        boot = pd.DataFrame(boot)
        boot.to_csv(out_dir / f"all_arms_layered_gene_head_paired_bootstrap_{drug}.csv", index=False)
        print("\n=== paired bootstrap of the AUROC difference (arm minus comparator)\n")
        print(boot.to_string(index=False))
print(f"\nwrote {out_dir / f'all_arms_layered_gene_head_table_{drug}.csv'} ({len(frame)} rows)")
PY
}

case ${1:-} in
    gate) stage_gate ;;
    rank) stage_rank ;;
    heads) stage_heads ;;
    concat) stage_concat ;;
    onehot) stage_onehot ;;
    collect) stage_collect ;;
    layer1-scores) stage_layer1_scores ;;
    layer1-verify) stage_layer1_verify ;;
    node-store) stage_node_store ;;
    weight-split) stage_weight_split ;;
    layer2-gate) stage_layer2_gate ;;
    layer2-fit) stage_layer2_fit ;;
    fine-chain) stage_fine_chain ;;
    layer2-elastic-net) stage_layer2_elastic_net ;;
    layer2-refits) stage_layer2_refits ;;
    layer2-collect) stage_layer2_collect ;;
    entry-order) stage_entry_order ;;
    st-folds) stage_st_folds ;;
    stability-draw) stage_stability_draw ;;
    stability) stage_stability ;;
    stability-collect) stage_stability_collect ;;
    joint-blocks) stage_joint_blocks ;;
    joint-fit-small) stage_joint_fit_small ;;
    joint-fit) stage_joint_fit ;;
    joint-collect) stage_joint_collect ;;
    *) echo "usage: $0 {gate|rank|heads|concat|onehot|collect|node-store|layer1-scores|layer1-verify|weight-split|layer2-gate|\
layer2-fit|fine-chain|layer2-elastic-net|layer2-refits|layer2-collect|joint-blocks|joint-fit-small|joint-fit|\
joint-collect|entry-order|st-folds|stability-draw|stability|stability-collect}" >&2
       exit 2 ;;
esac
