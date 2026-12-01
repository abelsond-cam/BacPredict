#!/usr/bin/env bash
# Step E of PROJECT_STATE §3.9: ARDaP's rule (A1) and its hits one-hot (A2) on a deployed split design, under the
# EUCAST labels of record and the CLSI M100-Ed32 relabel, each paired genome for genome with a fine-tune.
#
#   DESIGN=<name> SPLITS=<dir of <drug>_split.csv> MODELS=<dir of <drug>/eval_scores*.npz> \
#       bash src/bacpredict/apps/pa/scripts/score_ardap_arms.sh
#
# e.g. rung 2 (random holdout + ST155 holdout_st), the design the CARD ceiling (§3.10) was read on:
#   DESIGN=psaonly_v2 SPLITS=$AMR/processed/cross_species_psaonly_v2/splits \
#   MODELS=$AMR/processed/cross_species_psaonly_v2/models bash …/score_ardap_arms.sh
#
# Writes $ARDAP/arms_$DESIGN/{eucast,clsi}/ (arms + per-genome scores) and comparison_{eucast,clsi}.csv beside them.
# STRATA (an ST→stratum table; default the checked-in apps/pa/ardap/ardap_st_strata.tsv) adds stratum:* groups; ST621 is always its own group.
# Light (8 drugs × 2 label sets of small logistic fits) — inline on a CSD3 login node.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
: "${DESIGN:?name the split design (used in the output dir)}" "${SPLITS:?}" "${MODELS:?}"
V2=$ROOT/processed/paeruginosa_cabbage_v2
ARDAP=$V2/ardap/db_8f113a9
CLSI=$V2/labels_clsi_m100_ed32
OUT=$ARDAP/arms_$DESIGN

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"
# the strata the holdout was drawn against, checked in by apps/pa/ardap_st_strata (STRATA=none: no strata groups)
STRATA=${STRATA:-$REPO/src/bacpredict/apps/pa/ardap/ardap_st_strata.tsv}
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH} UV_NO_SYNC=1
where=$(uv run --no-sync python -c "import bacpredict; print(bacpredict.__file__)")
[[ $where == "$REPO/src/"* ]] || { echo "bacpredict imports from $where, not $REPO/src"; exit 1; }
[[ -s $CLSI/label_provenance.csv ]] || { echo "no CLSI labels at $CLSI (build_pa_ast_labels_clsi.sh build)"; exit 1; }

strata=()
[[ $STRATA == none ]] || strata=(--st-strata "$STRATA")
for labels in eucast clsi; do
    uv run --no-sync python -m bacpredict.apps.pa.ardap_determinant_lr --ardap-dir "$ARDAP" --split-dir "$SPLITS" \
        --labels "$labels" --clsi-dir "$CLSI" --out-dir "$OUT"
    uv run --no-sync python -m bacpredict.apps.pa.compare_ardap_to_finetune --arms-dir "$OUT/$labels" \
        --labels "$labels" --models-dir "$MODELS" --split-dir "$SPLITS" --ardap-calls "$ARDAP/ardap_calls.parquet" \
        "${strata[@]}" --out "$OUT/comparison_$labels.csv"
done
git rev-parse HEAD > "$OUT/CODE_SHA"
echo "wrote $OUT"
