#!/usr/bin/env bash
# The P. aeruginosa CABBAGE v2 labels re-derived against CLSI M100-Ed32 (2022) instead of EUCAST v15 — the standard
# ARDaP's catalogue was built against (Madden et al. 2024: "reclassified ... using the CLSI M100S-Ed32:2022
# guidelines"). A SENSITIVITY label set for the ARDaP comparison (PROJECT_STATE §3.9; David, 2026-12-01: "score on
# both and report if ARDaP does substantially better on one"). The labels of record stay EUCAST v15; nothing trains on
# these.
#
#   bash src/bacpredict/apps/pa/scripts/build_pa_ast_labels_clsi.sh build             # CLSI labels -> labels_clsi_m100_ed32/
#   bash src/bacpredict/apps/pa/scripts/build_pa_ast_labels_clsi.sh reproduce-eucast  # same build, EUCAST table, scratch dir
#   bash src/bacpredict/apps/pa/scripts/build_pa_ast_labels_clsi.sh compare           # flips + ARDaP under each standard
#
# THE ONLY DIFFERENCE IS THE BREAKPOINT TABLE. Same inputs as build_pa_ast_labels_cabbage_v2.sh (the CABBAGE v2
# phenotype parquet and the AMR-GNN tests it already wrote — not rebuilt), same rule, same flags; `compare` refuses
# unless both manifests name identical inputs by md5, and `reproduce-eucast` rebuilds the labels of record with
# today's code so a code change cannot pass for a standard change.
#
# THE TABLE (apps/pa/clsi_m100_ed32_paeruginosa_breakpoints.csv). CLSI M100-Ed32 Table 2B-1 MIC breakpoints for
# P. aeruginosa, read from the AMR R package's clinical_breakpoints (WHONET-derived; github.com/msberends/AMR,
# data-raw/datasets/clinical_breakpoints.txt @ eb9a9c2, rows guideline "CLSI 2022", mo B_PSDMN_AERG, method MIC).
# CLSI calls R at MIC >= R and our rule is R iff MIC > r_gt_mg_l, so r_gt_mg_l = R/2: on the doubling ladder the two
# are the same, and for an off-ladder (E-test half-step) value it equals rounding up to the ladder first, as CLSI
# reads gradient strips. CLSI "I" is therefore SUSCEPTIBLE — the same treatment as EUCAST's I in the labels of record
# and as ARDaP's own I call (David, 2026-12-01: "Count I as S - that is standard").
#
# ⚠ It is not "MEM moves and the rest stay". With I counted S, CLSI's R boundary is LATER than EUCAST's on six of the
# eight drugs (AMK 64 vs >16, TOB 16 vs >2, CIP 2 vs >0.5, TZP 128 vs >16, CAZ and FEP 32 vs >8), identical on IPM
# (8 vs >4), and earlier only on MEM (8 vs >8). Tests with no MIC keep the source's own call under both standards.
#
# Light (pandas over ~73k tests) — inline on a CSD3 login node.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
PORTAL=$ROOT/raw/ebi_amr_portal/2026-07
V2=$ROOT/processed/ebi_amr_portal/cabbage_v2_20261121/phenotype.parquet
OUT=$ROOT/processed/paeruginosa_cabbage_v2          # the labels of record (EUCAST v15)
CLSI_OUT=$OUT/labels_clsi_m100_ed32
DRUGS=amikacin,tobramycin,ciprofloxacin,meropenem,imipenem,piperacillin-tazobactam,ceftazidime,cefepime
SPLITS=$ROOT/processed/cross_species_psaonly_v2/splits
ARDAP=$OUT/ardap/db_8f113a9/ardap_calls.parquet
REPRO=${REPRO_DIR:-/rds/user/$USER/hpc-work/tmp/pa_labels_eucast_reproduced}

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"
# Run THIS checkout's code. A CSD3 worktree's .venv is the shared checkout's, whose editable install points at
# ~/workspace/BacPredict/src — without this the labels would be built by whatever that checkout holds.
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH} UV_NO_SYNC=1
where=$(uv run --no-sync python -c "import bacpredict; print(bacpredict.__file__)")
[[ $where == "$REPO/src/"* ]] || { echo "bacpredict imports from $where, not $REPO/src"; exit 1; }
CLSI_TABLE=$REPO/src/bacpredict/apps/pa/clsi_m100_ed32_paeruginosa_breakpoints.csv
EUCAST_TABLE=$REPO/src/bacpredict/engine/ast_labels/eucast_v15_breakpoints.csv
for f in "$V2" "$OUT/amr_gnn_tests.csv" "$PORTAL/genotype.parquet"; do
    [[ -s $f ]] || { echo "missing input $f (run build_pa_ast_labels_cabbage_v2.sh first)"; exit 1; }
done

build() {  # $1 table, $2 output dir
    uv run --no-sync python -m bacpredict.engine.ast_labels.build_binary_ast_labels \
        --phenotype "$V2" --portal-source cabbage_v2 --genotype "$PORTAL/genotype.parquet" \
        --species "Pseudomonas aeruginosa" --drugs "$DRUGS" --extra-tests "$OUT/amr_gnn_tests.csv" \
        --unitless-mic-as-mg-l --breakpoints "$1" --output-dir "$2"
}

case ${1:-} in
build)
    mkdir -p "$CLSI_OUT"
    build "$CLSI_TABLE" "$CLSI_OUT" ;;
reproduce-eucast)
    mkdir -p "$REPRO"
    build "$EUCAST_TABLE" "$REPRO"
    echo "rebuilt with the EUCAST table into $REPRO; \`compare\` reads it, then delete it" ;;
compare)
    extra=()
    [[ -s $REPRO/label_provenance.csv ]] && extra=(--eucast-rebuild-dir "$REPRO")
    uv run --no-sync python -m bacpredict.apps.pa.compare_label_standards \
        --eucast-dir "$OUT" --clsi-dir "$CLSI_OUT" --split-dir "$SPLITS" --ardap-calls "$ARDAP" \
        --out-dir "$CLSI_OUT/comparison" "${extra[@]}" ;;
*)
    sed -n '2,30p' "$0"; exit 2 ;;
esac
