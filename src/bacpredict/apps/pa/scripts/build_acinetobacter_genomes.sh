#!/usr/bin/env bash
# Build the Acinetobacter genomes that complete the ORDER Pseudomonadales beside P. aeruginosa:
# contigs (ATB -> portal assembly -> shovill from reads), BakRep/Bakta annotation, QC, then ESM-C.
#
#   bash src/bacpredict/apps/pa/scripts/build_acinetobacter_genomes.sh plan      # genome_manifest.csv (ENA queries)
#   ARRAY_REPO=<worktree> bash .../build_acinetobacter_genomes.sh smoke          # sizes the arrays
#   ARRAY_REPO=<worktree> bash .../build_acinetobacter_genomes.sh submit         # contigs
#   bash .../build_acinetobacter_genomes.sh refs                                 # the skani panel's genomes (login node)
#   ... then qc skani / collate, annotate_acinetobacter_genomes.sh, build_acinetobacter_embeddings.sh
#
# WHY THIS COHORT. P. aeruginosa's nearest well-sampled relative is NOT E. coli. Acinetobacter sits in
# Moraxellaceae, inside PsA's own order (Pseudomonadales; NCBI now splits it as Moraxellales), while every
# Enterobacteriaceae genome is an ORDER away. The two share the traits that make PsA hard to predict and that
# Enterobacteriaceae do not have: a low-permeability outer membrane (relative OM permeability ~1-8% for PsA,
# ~1-5% for A. baumannii), RND efflux as the PRIMARY intrinsic mechanism rather than an accessory one
# (Mex* / Ade*), and a chromosomal inducible AmpC (PDC / ADC). The consequence for us is measurable: on PsA,
# carbapenemase genes alone predict at 53.1% accuracy and AMRFinderPlus/ResFinder reach 57%/63% balanced
# accuracy, against 86% for a tool that models chromosomal mutations. Enterobacteriaceae teach a model
# "find the acquired gene"; PsA and Acinetobacter both demand "read the chromosomal state".
# HYPOTHESIS, not a result: Acinetobacter should therefore help PsA MORE PER GENOME than Enterobacteriaceae
# does -- 7,522 genomes against 116,938. The arm this builds is what tests that.
#
# THE COHORT. processed/pseudomonadales_cabbage_v2/cohort.csv, written straight from CABBAGE v2's
# phenotype.parquet: every Acinetobacter BioSample with a test on any of the ten PsA drugs. 7,522 genomes,
# 6,215 with an assembly accession and 1,307 reads-only; none with neither route.
#
# ⚠ DELIBERATELY NOT BUILT FROM LABELS. The usual path runs build_binary_ast_labels first and takes its
# cohort.csv, but that needs a breakpoint, and EUCAST v15 has NO Acinetobacter row at any rank -- not species,
# genus, family or order -- so resolve_r_gt returns NaN and every Acinetobacter test would be dropped before
# the cohort existed. Genomes, contigs, annotation and embeddings do not depend on any of that, so they are
# built first and the labelling question is settled separately. See PROJECT_STATE §3.8.
#
# ⚠ TWO THINGS THAT STILL NEED A DECISION before the labels/intervals can be built:
#   1. THE ORIGIN. The interval tables express log2 MIC in dilutions FROM the R breakpoint, so 0 is the
#      breakpoint and P(R) = Phi(mu/sigma). With no Acinetobacter breakpoint there is no origin. The proposed
#      fix is to separate the two ideas the code currently conflates: the ORIGIN is a modelling convention and
#      should be per-DRUG and shared (use Pseudomonas's), while the BREAKPOINT is a clinical fact and stays
#      per-species. PsA's own numbers are then unchanged and mu > 0 simply stops meaning "resistant" for the
#      added species -- which costs nothing, because R/S is only ever evaluated on PsA.
#   2. THE BARE CALLS. A bare R/S has no MIC, so it can only become an interval if a breakpoint is ASSERTED
#      for Acinetobacter -- a clinical claim EUCAST declines to make for ceftazidime, cefepime, aztreonam and
#      piperacillin-tazobactam. Dropping them costs 11,303 of A. baumannii's 22,972 labels (49.2%); keeping
#      the MIC-bearing 11,669 costs no claim at all.
#
# ⚠ SPECIES QC. REFS is apps/pa/acinetobacter_species_reference_panel.tsv (a DRAFT: one NCBI reference genome per
#   species the cohort names, 24), fetched by the `refs` stage below. It replaced Enterobacterales' panel, which held
#   no Acinetobacter reference and so could only have reported "unknown". The cohort reuses no built genome, so
#   collate does not hold it to an owner's panel (reuse_built_genomes.collate_inputs). SPECIES_MODE=report: the
#   crosstab is a report, no genome is dropped on species, and the pass set is embedding_input_unfiltered.csv.
#
# ⚠ A KNOWN GAP IN THIS SCRIPT'S SETTINGS, safe to fix later but not silent:
#   * SCHEME_BY_GENUS uses the PASTEUR MLST scheme (abaumannii_2), not Oxford (abaumannii). Pasteur is the
#     one used for international-clone epidemiology and avoids Oxford's known gdhB paralogue problem. ST is
#     not needed to embed a genome; it is needed for any held-out-lineage split, so check this before one.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
P=$ROOT/processed
E=$P/enterobacterales/genomes
REPO=$(cd "$(dirname "$0")" && git rev-parse --show-toplevel)
export ROOT T=$P/pseudomonadales_cabbage_v2 JOB=v2-acineto

# Every manifest that already owns rows in the shared per-BioSample stores, so a genome built once is never
# rebuilt over. Acinetobacter is disjoint from all of them, so nothing will match -- the check is what proves it.
export OWNER_MANIFESTS="$P/paeruginosa/genomes/genome_manifest.csv $E/genome_manifest.csv \
$P/paeruginosa_cabbage_v2/genomes/genome_manifest.csv $P/enterobacterales_cabbage_v2/genomes/genome_manifest.csv"
export REUSE_SHARD_DIRS=$E/shards
reports=()
for pair in checkm2_list.tsv:checkm2 checkm2_list_topup.tsv:topup/checkm2; do
    list=$E/qc/${pair%%:*}; dir=$E/qc/${pair#*:}
    [[ -s $list ]] || continue
    for ((k = 0; k < ($(wc -l < "$list") + 1999) / 2000; k++)); do
        f=$(printf '%s/checkm2_quality_report_%05d.tsv' "$dir" "$k")
        [[ -s $f ]] || { echo "CheckM2 report missing: $f"; exit 1; }
        reports+=("$f")
    done
done
export REUSE_CHECKM2="${reports[*]}"
export REUSE_SKANI=$E/qc/skani_dist.tsv
export REUSE_GENOME_QC=$E/genome_qc.csv
export SCHEME_BY_GENUS=Acinetobacter=abaumannii_2
export SCHEME_BY_SPECIES=""
# A. baumannii complete genomes run ~3.9 Mbp; the chromosome alone is ~3.8. This sets shovill --gsize and the
# read-depth test for the 1,307 reads-only genomes, where a wrong size mis-states depth by 15-40%.
export GENOME_SIZE=3.9e6
export GENOME_SIZES=Acinetobacter=3.9e6
export GENOME_SIZES_BY_SPECIES=""
# the skani species panel: species<TAB>reference path, from the DRAFT panel's first two columns
REFDIR=$ROOT/raw/reference_genomes  # shared with Enterobacterales' and PsA's references, one <accession>.fna.gz each
PANEL=$REPO/src/bacpredict/apps/pa/acinetobacter_species_reference_panel.tsv
panel() { grep -v '^#' "$PANEL" | tail -n +2 | cut -f1,2; }
if [[ ${1:-} == refs ]]; then
    # the panel's reference genomes, as build_entero_genomes.sh refs fetches its own; skipped where already on disk
    mkdir -p "$REFDIR"
    panel | cut -f2 | sort -u | while read -r acc; do
        [[ -s "$REFDIR/$acc.fna.gz" ]] && continue
        tmp=$(mktemp -d)
        curl -fsSL --retry 5 -o "$tmp/ds.zip" \
            "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/$acc/download?include_annotation_type=GENOME_FASTA"
        unzip -p "$tmp/ds.zip" '*.fna' | gzip > "$REFDIR/$acc.fna.gz.part"
        mv "$REFDIR/$acc.fna.gz.part" "$REFDIR/$acc.fna.gz"
        rm -rf "$tmp"
        echo "$acc → $REFDIR/$acc.fna.gz"
    done
    n=$(panel | wc -l); have=0
    while IFS=$'\t' read -r sp acc; do [[ -s "$REFDIR/$acc.fna.gz" ]] && have=$((have + 1)); done < <(panel)
    echo "panel: $have of $n references on disk in $REFDIR"
    (( have == n )); exit
fi
REFS=$(panel | while IFS=$'\t' read -r sp acc; do printf '%s\t%s\n' "$sp" "$REFDIR/$acc.fna.gz"; done)
export REFS
export READ_FALLBACK_PLATFORMS=DNBSEQ,BGISEQ
export SPECIES_MODE=report
export ATB_INDEX=$ROOT/raw/allthebacteria/assemblies_list_20261115
exec bash "$REPO/src/bacpredict/engine/genomes/scripts/build_genomes_reusing_built.sh" "$@"
