#!/usr/bin/env bash
# Stage B of the gene-subset arm: does fine-tuning through Bacformer help, once the head pools only the genes a
# Nuna screen selected? The whole genome goes through the encoder with full attention — each gene is still read in
# genomic context — and only what the genome head averages changes. The argument and the read-outs are
# apps/pa/gene_subset_prediction_methods.md; state and numbers are PROJECT_STATE.md §3.11.
#
# ⛔ THIS SCRIPT TRAINS NOTHING ITSELF. It sets one arm's environment and delegates to
# train_pa_thinned_models.sh, so Stage B inherits that driver's chain machinery unchanged: the four-hour links
# joined by afterany, the resume that restores the optimizer and the early-stopping counter, the refusal to submit
# a run that already has a live job, the epoch-fits-the-link check, the pinned SHA and split-manifest md5. A
# forked copy of that logic would be a second thing to keep correct, and the first chained run to lose a
# checkpoint would be the one that proved it.
#
#   ARRAY_REPO=<worktree> bash src/bacpredict/apps/pa/scripts/train_pa_gene_subset_models.sh <stage> [arm…]
#
#   arms          print each arm's node set and where it would be written; submits nothing
#   smoke         Stage A per root CLAUDE.md §0.2 — a TWO-LINK chain on ten genomes, per arm. ⚠ Run it: a smoke
#                 that passed on the stock path proves nothing about the pool-mask path, which is new code on
#                 every batch.
#   overfit       Stage B — loss to ~0 on the tiny set, and proof that link 2 resumed
#   submit        Stage C — one chain per arm
#   status        per arm: finished, newest checkpoint, live jobs
#
#   TRAIN_SEED=2 … submit pool_gyra pool_gyra_gyrb     the same arms at another training seed, written beside the
#                 first (…/binary_<arm>_seed2/). One seed per arm cannot tell an arm effect from run-to-run
#                 spread, and the validate AUROC of these runs moves by up to 0.06 between epochs.
#
# THE ARMS, and why they are these four (Stage A's numbers, PROJECT_STATE §3.11):
#   pool_gyra     gyrA alone. Frozen ESM 0.8372 holdout. Unlikely to gain from fine-tuning — one token's
#                 contextualised row — but it is the cleanest test of whether the mechanism helps at all.
#   pool_gyra_gyrb  gyrA + gyrB. Frozen 0.8775 holdout — the best Stage A arm, and the one that made the
#                 three-gene set look informative: gyrA+parC is 0.8394, barely above gyrA's 0.8372. gyrB
#                 is rank 3,783 of 7,729 alone (0.5478), so this pairing is not what either gene's solo
#                 AUROC predicts. David, 2026-12-16: fine-tune it.
#   pool_fq3      gyrA, gyrB, parC. Frozen 0.8763 — within noise of gyrA+gyrB, so parC adds nothing here.
#                 Kept because it is the set the plan named, and because parC is a catalogue determinant
#                 whose contribution the fine-tune may yet find where the frozen mean cannot.
#   pool_top100   the top 100 of THIS cohort's train out-of-fold ranking. Frozen 0.8441 — worse than three genes.
#                 Excludes gyrB (rank 3,783 of 7,729 on ESM), so it is not nested inside pool_fq3.
# Each is read against its own Stage A arm. There is no whole-genome GPU arm: David, 2026-12-16, deferred the
# matched with-pseudogenes re-train to publication, so Stage A's pool_allgenes is the whole-genome comparator.
#
# ⚠ THE STORE. Nuna's flat protein index is defined on esm_with_pseudogenes, and the thinned fine-tunes read
# $P/esm. Reading the wrong one makes every node pick up a neighbouring gene's vector, and nothing downstream
# errors — the run simply trains on the wrong genes and reports a plausible AUROC. This script pins the store and
# refuses to run against one whose name does not say it carries pseudogenes; the trainer's own per-genome length
# check is the second line of defence, and the one that holds on any organism.
#
# ⚠ WHAT THE POOLING RESTRICTION DOES NOT DO. The encoder keeps full attention, so gyrA's output row still carries
# its neighbours: B-i is not "gyrA alone". Frozen Bacformer ranks loci, not genes (19 of its top 20 nodes lie
# within 5 PAO1 PA numbers of a determinant). The read-outs that can see this are test_thinned and the zero-shot
# ST, not the random holdout.
set -euo pipefail

HERE=${ARRAY_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}
ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
P=$ROOT/processed
K=$P/thinned_random_holdout/psaonly/sketchlib_prune_k6

DRUG=${PA_DRUG:-ciprofloxacin}
ESM=${PA_ESM_DIR:-$P/esm_with_pseudogenes}
NUNA=${PA_NUNA:-$P/paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet}
RANKING=${PA_RANKING:-$K/linear_heads/$DRUG/esm_imputed_zero/per_node_lr_$DRUG.csv}
TOP_N=${PA_TOP_N:-100}
# gyrA 1762, gyrB 3116, parC 2204 — verified against PAO1 by coordinate, one-to-one in both directions
# (results/IG_attribution/psa/annotation/pao1_stover_node_pa_numbers.csv). Re-verify the same way before
# trusting any new id: a node id is only meaningful against the build it was read from.
GYRA=${PA_GYRA:-1762}
GYRA_GYRB=${PA_GYRA_GYRB:-1762 3116}
FQ3=${PA_FQ3:-1762 3116 2204}

DRIVER=$HERE/src/bacpredict/apps/pa/scripts/train_pa_thinned_models.sh

die() { echo "ERROR: $*" >&2; exit 2; }

nodes_of() {  # nodes_of <arm> -> the --pool-nodes spec
    case $1 in
    pool_gyra)      echo "$GYRA" ;;
    pool_gyra_gyrb) echo "$GYRA_GYRB" ;;
    pool_fq3)       echo "$FQ3" ;;
    pool_top100)    echo "$RANKING:$TOP_N" ;;
    *) die "unknown arm $1 (pool_gyra | pool_gyra_gyrb | pool_fq3 | pool_top100)" ;;
    esac
}

preflight() {
    [[ -x $DRIVER || -f $DRIVER ]] || die "no train_pa_thinned_models.sh at $DRIVER"
    [[ -d $ESM ]] || die "no embedding store at $ESM"
    # Nuna's flat index is defined on the with-pseudogenes store. The name check is cheap and catches the one
    # mistake that produces no error anywhere else; the trainer's per-genome length check is the real guard.
    [[ $(basename "$ESM") == *_with_pseudogenes ]] || die \
        "refusing to pool nodes against $(basename "$ESM"): Nuna's flat index is defined on the with-pseudogenes
        store, and every node would read a neighbouring gene's vector with nothing erroring. Set PA_ESM_DIR
        deliberately if this really is the right store."
    [[ -s $NUNA ]] || die "no Nuna assignment table at $NUNA"
    [[ -s $K/splits/${DRUG}_split.csv ]] || die "no k6 split table at $K/splits/${DRUG}_split.csv"
}

run_arm() {  # run_arm <arm> <stage…>
    local arm=$1; shift
    local spec; spec=$(nodes_of "$arm")
    echo "=== $arm: pooling $spec"
    # POOL_ARM puts the arm in the models path, so a subset run can never be written over the whole-genome
    # comparator; PA_TRAIN_ESM swaps the store for this arm only. STOPPING=epoch12 and the binary model type are
    # the rules of record (David, 2026-12-15), so only the pooled gene set differs between the arms.
    # ⚠ The smoke has its own cohort variables (SMOKE_K, SMOKE_DRUG), and they default to k 4 / meropenem.
    # Pinned here to this arm's own cohort: a smoke that exercised a different split table than Stage C will
    # would be testing the pool-mask path against genomes the arm never trains on.
    POOL_ARM=$arm POOL_NODES=$spec NUNA_PARQUET=$NUNA PA_TRAIN_ESM=$ESM \
    COHORT=psaonly STOPPING=${STOPPING:-epoch12} KS=${KS:-6} ONLY=${ONLY:-$DRUG} MODEL_TYPES=${MODEL_TYPES:-binary} \
    SMOKE_K=${SMOKE_K:-6} SMOKE_DRUG=${SMOKE_DRUG:-$DRUG} \
        bash "$DRIVER" "$@"
}

ARMS=(pool_gyra pool_gyra_gyrb pool_fq3 pool_top100)
stage=${1:-}; shift || true
[[ $# -gt 0 ]] && ARMS=("$@")

case $stage in
arms)
    preflight
    echo "store   $ESM"
    echo "nuna    $NUNA"
    echo "splits  $K/splits/${DRUG}_split.csv"
    echo "ranking $RANKING"
    for a in "${ARMS[@]}"; do
        printf '%-15s nodes %-40s -> %s\n' "$a" "$(nodes_of "$a")" \
            "$K/models_${STOPPING:-epoch12}/binary_$a$([[ ${TRAIN_SEED:-1} == 1 ]] || echo "_seed$TRAIN_SEED")/$DRUG"
    done
    echo
    echo "Nothing submitted. 'smoke' first — the pool-mask path is new code on every batch, and a smoke that"
    echo "passed on the stock path proves nothing about it."
    ;;
smoke|overfit|submit|status)
    preflight
    for a in "${ARMS[@]}"; do run_arm "$a" "$stage"; done
    ;;
*)
    sed -n '2,45p' "${BASH_SOURCE[0]}"
    exit 1
    ;;
esac
