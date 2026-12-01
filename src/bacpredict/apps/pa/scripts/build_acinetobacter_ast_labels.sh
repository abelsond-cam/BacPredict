#!/usr/bin/env bash
# The Acinetobacter AST labels for the Pseudomonadales arm: every Acinetobacter test in CABBAGE v2 on the ten PsA
# drugs, called against apps/pa/acinetobacter_breakpoints.csv.
#
#   bash src/bacpredict/apps/pa/scripts/build_acinetobacter_ast_labels.sh    # -> processed/pseudomonadales_cabbage_v2/labels/
#
# THE BREAKPOINTS (David, 2026-12-01: "find published cutoffs ... CLSI M100 or other. If not aztreonam, we should
# just use PsA for the ones we don't"). One genus-rank row per drug, in this order of precedence:
#   1. EUCAST v15 Acinetobacter spp. where EUCAST gives one: imipenem, meropenem, ciprofloxacin, levofloxacin,
#      amikacin, tobramycin. EUCAST first because the labels of record for PsA are EUCAST v15. The two
#      aminoglycosides take EUCAST's urinary-origin value, its systemic one being bracketed -- the same convention
#      the engine's PsA rows use.
#   2. CLSI M100-Ed35 (2025) Table 2B-2 Acinetobacter spp. where EUCAST declines: piperacillin-tazobactam,
#      ceftazidime, cefepime. CLSI calls R at MIC >= R and the engine's rule is R iff MIC > r_gt, so r_gt = R/2
#      (identical on the doubling ladder), and CLSI "I" is susceptible -- as for the CLSI PsA sensitivity labels.
#      The Ed32 (2022) values are the same for these three.
#   3. PsA's own EUCAST v15 value where neither standard has an Acinetobacter breakpoint: aztreonam only. No
#      EUCAST or CLSI edition 2011-2026 in the source gives one.
# Every value was read from the AMR R package's WHONET-derived clinical_breakpoints (github.com/msberends/AMR,
# data-raw/datasets/clinical_breakpoints.txt @ eb9a9c2; the `source_row` column is the key of the row used), which
# reproduces all ten of the engine's hand-transcribed EUCAST v15 Pseudomonas rows exactly.
#
# WHAT THIS DECIDES. A breakpoint now exists for every (Acinetobacter, drug) pair, so (a) every MIC is called and
# (b) a bare R/S call becomes an interval at that breakpoint, rather than being dropped. The interval tables'
# origin for an Acinetobacter test is therefore its own breakpoint above (the per-row r_gt_mg_l this writes into
# ast_tests_called.parquet), not PsA's -- except aztreonam, where the two coincide.
#
# Written to labels/, not to the cohort folder itself: build_binary_ast_labels writes cohort.csv, and
# pseudomonadales_cabbage_v2/cohort.csv is the genome build's (taken straight from the phenotype table, because
# the labels could not be built first). Light (pandas over the Acinetobacter tests) -- inline on a CSD3 login node.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
PORTAL=$ROOT/raw/ebi_amr_portal/2026-07
V2=$ROOT/processed/ebi_amr_portal/cabbage_v2_20261121/phenotype.parquet
OUT=${OUT:-$ROOT/processed/pseudomonadales_cabbage_v2/labels}
DRUGS=ciprofloxacin,ceftazidime,meropenem,tobramycin,amikacin,imipenem,piperacillin-tazobactam,aztreonam,levofloxacin,cefepime

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"
TABLE=$REPO/src/bacpredict/apps/pa/acinetobacter_breakpoints.csv
[[ -s $V2 ]] || { echo "no $V2 (the shared CABBAGE v2 phenotype table; build_pa_ast_labels_cabbage_v2.sh writes it)"; exit 1; }
[[ ! -e $OUT/binary_ast.csv || -n ${OVERWRITE:-} ]] || {
    echo "$OUT/binary_ast.csv exists: set OVERWRITE=1 to rebuild (every split and interval table built on it is then"
    echo "invalid)"; exit 1; }
mkdir -p "$OUT"

uv run --no-sync python -m bacpredict.engine.ast_labels.build_binary_ast_labels \
    --phenotype "$V2" \
    --portal-source cabbage_v2 \
    --genotype "$PORTAL/genotype.parquet" \
    --genus Acinetobacter \
    --drugs "$DRUGS" \
    --breakpoints "$TABLE" \
    --unitless-mic-as-mg-l \
    --output-dir "$OUT"
