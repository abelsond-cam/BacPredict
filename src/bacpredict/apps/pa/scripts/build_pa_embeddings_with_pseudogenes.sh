#!/usr/bin/env bash
# A second protein + ESM-C store of the P. aeruginosa CABBAGE v2 cohort (PROJECT_STATE §3.7) that KEEPS Bakta's
# pseudogenes (pseudo=True CDS: the fragment ORFs of a frameshifted or truncated gene). Every earlier store skipped
# them, so a frameshifted oprD had no embedding row; David reversed that on 2026-11-29 (PROJECT_STATE §6). This store
# sits beside the shared one and never writes into it:
#
#   processed/protein_sequences_with_pseudogenes/<Sample>_protein_sequences.parquet
#   processed/esm_with_pseudogenes/<Sample>_esm_embeddings.pt
#
# Every cohort genome is extracted and embedded afresh here — none is "reused" from another cohort, because no other
# store holds pseudogene-inclusive proteins. The rung-2 PsA models are NOT retrained on it: they are scored on it, to
# measure how far the change of input moves them, before any attribution is read off it.
#
# Stages and mechanics: engine/embedding/scripts/build_embeddings_reusing_built.sh (proteins, check-proteins, submit,
# check), with --include-pseudogenes on the extractor and n_cds (not n_cds - n_pseudo) as each parquet's count.
#
#   ARRAY_REPO=<detached worktree> bash src/bacpredict/apps/pa/scripts/build_pa_embeddings_with_pseudogenes.sh <stage>
#
# One cohort only. With REUSED_GENOMES=none the driver has no cross-cohort guard, so a second cohort's list could
# name a v2 genome and two arrays would write one .pt (99 of the 102 ARDaP validation isolates are v2 BioSamples,
# PROJECT_STATE §3.9). Adding other genomes (PAO1, the 3 validation isolates outside v2) needs that guard first.
# T and JOB are fixed here, not taken from the environment: JOB keys the live-job guards and the check-proteins pass
# marker, and the first store's (v2-pa) would hand this store its pass.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
T=$ROOT/processed/paeruginosa_cabbage_v2
export ROOT T
export JOB=v2-pa-pseudo
export LINK_GENUS=  # no other store of pseudogene-inclusive embeddings to reuse
export PROTEIN_STORE=$ROOT/processed/protein_sequences_with_pseudogenes
export ESM_STORE=$ROOT/processed/esm_with_pseudogenes
export SAMPLES_FILE=$T/genomes/esm_samples_to_embed_with_pseudogenes.txt
export REUSED_GENOMES=none
export INCLUDE_PSEUDOGENES=1
mkdir -p "$PROTEIN_STORE" "$ESM_STORE"
exec bash "$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)/src/bacpredict/engine/embedding/scripts/build_embeddings_reusing_built.sh" "$@"
