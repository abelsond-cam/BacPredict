#!/usr/bin/env bash
# ESM-C embeddings of the Acinetobacter cohort's genomes (build_acinetobacter_genomes.sh; PROJECT_STATE §3.8), as every
# other cohort's: the same extractor, settings, array and checks, into the shared flat per-BioSample stores. The cohort
# is genomes/bakta_annotation_embedding_input_unfiltered.csv (annotate_acinetobacter_genomes.sh collate of the
# non-species QC pass set; collate runs in report mode). Stages and mechanics:
# engine/embedding/scripts/build_embeddings_reusing_built.sh.
#
#   ARRAY_REPO=<detached worktree> [ANNOTATION=…] bash src/bacpredict/apps/pa/scripts/build_acinetobacter_embeddings.sh <stage>
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
export ROOT T=$ROOT/processed/pseudomonadales_cabbage_v2 JOB=v2-acineto
export LINK_GENUS=  # no existing store of Acinetobacter ESM-C embeddings to reuse
export ANNOTATION=${ANNOTATION:-bakta_annotation_embedding_input_unfiltered.csv}
exec bash "$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)/src/bacpredict/engine/embedding/scripts/build_embeddings_reusing_built.sh" "$@"
