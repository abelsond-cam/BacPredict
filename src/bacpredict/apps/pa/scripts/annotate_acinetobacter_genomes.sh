#!/usr/bin/env bash
# Bakta 1.9.4 on the Acinetobacter cohort's genomes passing the non-species QC (build_acinetobacter_genomes.sh;
# PROJECT_STATE §3.8) — BakRep's GFF3 where BakRep holds the genome on our ATB contigs, our run of the same release, flags, env and
# database otherwise, as every other cohort's annotation. Stages and mechanics:
# engine/genomes/scripts/annotate_genomes_reusing_built.sh.
#
#   ARRAY_REPO=<detached worktree> bash src/bacpredict/apps/pa/scripts/annotate_acinetobacter_genomes.sh <stage> …
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
P=$ROOT/processed
export ROOT T=$P/pseudomonadales_cabbage_v2 JOB=v2-acineto
# collate runs in report mode (a genus cohort, 24 species), so its pass set is embedding_input_unfiltered.csv, as
# v2's Enterobacterales (annotate_entero_genomes_cabbage_v2.sh)
export COHORT_DEFAULT=embedding_input_unfiltered.csv
# the cohort reuses no genome (reused_genomes.csv is empty: Acinetobacter is disjoint from every owner manifest), so no
# owner's Bakta job can be writing one of its genomes' files
export OWNER_BAKTA_JOBS=
# the fingerprint of record every cohort's own Bakta runs match (§3.6's PsA runs): one annotation across cohorts
export REF_RUN_ROSTER=$P/paeruginosa/genomes/bakta/run_roster_with_refused.tsv
export BAKREP_EXPORT=$ROOT/raw/bakrep/v2_export_20250612/bakrep-export.tsv.gz
exec bash "$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)/src/bacpredict/engine/genomes/scripts/annotate_genomes_reusing_built.sh" "$@"
