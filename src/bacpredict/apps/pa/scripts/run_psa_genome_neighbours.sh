#!/usr/bin/env bash
# PsA genome neighbours: does a held-out genome's nearest training genome share its R/S call, and how well do calls
# agree inside CPM clusters of genomes (David, 2026-12-11). Run from a login node, from a detached worktree at the
# SHA to run, with BacPredict's venv linked as .venv:
#
#   bash src/bacpredict/apps/pa/scripts/run_psa_genome_neighbours.sh <stage>
#
#   sketch        CPU job: every cohort assembly out of its Bakta GFF3, sketched by pp-sketchlib, all pairs compared
#                 → $OUT/sketchlib/sketchlib_dists.npz. Installs the sketchlib pixi env first if it is absent.
#   concordance   CPU job: the eight-arm nearest-neighbour concordance for $DRUG → $OUT/concordance_$DRUG.csv.
#                 Needs the sketch and both Bacformer means dirs (Nuna's
#                 setup/codon/build_genome_means_by_penetrance.sbatch, run once per penetrance cut, writing
#                 $OUT/bacformer_means at > 99 % and $OUT/bacformer_means_p95 at >= 95 %).
#   cpm-sweep     CPU job: CPM on the k-nearest graph, $MEASURES, k = $KS, γ = $GAMMAS, graded on $DRUG. It writes
#                 cpm_sweep_$DRUG.csv under $SWEEP_OUT_DIR, so a sweep at other k keeps its own directory and
#                 leaves the recorded one alone.
#   call-switch   CPU job: $DRUG's graph cut where the call switches, at K and GAMMA → the thinned genome list.
#   thin          CPU job: the call constraint on $DRUG's called genomes — rules $RULES (prune is the rule of
#                 record, none the baseline, halt the Nuna walk rule, kept selectable) over
#                 k = $KS at γ = $GAMMAS, both measures → $OUT/thin/thin_$DRUG.csv and a kept-genome list each.
#
# The cohort is every genome with a clean call in any of $SPLITS's tables; held-out and train are $DRUG's table's.
# Overrides: PSA_SPLITS, PSA_GFF_DIR, PSA_NEIGHBOURS_OUT, MEANS, MEANS_P95, DRUG, MEASURES, RULES, KS, GAMMAS,
# SWEEP_OUT_DIR, THIN_OUT_DIR, K, GAMMA, MEASURE.
# Cluster: BACPREDICT_CPU_{ACCOUNT,PARTITION}, BACPREDICT_LOGS — Codon's profile sets them.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:?the AMR root (Codon profile: BACPREDICT_AMR_ROOT)}
SPLITS=${PSA_SPLITS:-$ROOT/processed/pseudomonadales_st_disjoint_ardap/splits}
GFF_DIR=${PSA_GFF_DIR:-$ROOT/raw/bakta}
OUT=${PSA_NEIGHBOURS_OUT:-$ROOT/processed/psa_genome_neighbours}
MEANS=${MEANS:-$OUT/bacformer_means}
MEANS_P95=${MEANS_P95:-$OUT/bacformer_means_p95}
DRUG=${DRUG:-meropenem}
LOGS=${BACPREDICT_LOGS:?the logs root (Codon profile: BACPREDICT_LOGS)}
CPU_PARTITION=${BACPREDICT_CPU_PARTITION-standard}
# Inside the job $0 is Slurm's spooled copy of this script, so the worktree is passed in, never derived there.
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
PY="$REPO/.venv/bin/python"
SKETCH_MANIFEST="$REPO/src/bacpredict/engine/genomes/sketchlib/pixi.toml"

stage=${1:?usage: $0 <sketch|concordance|cpm-sweep|call-switch|thin>}

if [[ ${2:-} != --run ]]; then
    [[ -x $PY ]] || { echo "no venv at $PY — link BacPredict's venv as $REPO/.venv"; exit 2; }
    [[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]] || { echo "$REPO has modified tracked files"; exit 3; }
    sha=$(git -C "$REPO" rev-parse --short HEAD)
    case $stage in
        sketch)
            pixi install --manifest-path "$SKETCH_MANIFEST" >/dev/null
            SKETCHLIB_BIN="$(pixi run --manifest-path "$SKETCH_MANIFEST" -- printenv CONDA_PREFIX)/bin"
            [[ -x $SKETCHLIB_BIN/sketchlib ]] || { echo "no sketchlib in $SKETCHLIB_BIN"; exit 2; }
            export SKETCHLIB_BIN
            res=(--cpus-per-task=32 --mem=64G --time=03:00:00) ;;  # ~1 h estimated: extract, sketch, 40.7 M pairs
        concordance|cpm-sweep|call-switch|thin)
            res=(--cpus-per-task=8 --mem=32G --time=01:00:00) ;;   # minutes; two 9,017² float64 matrices
        *) echo "unknown stage $stage"; exit 2 ;;
    esac
    mkdir -p "$LOGS"
    job=$(sbatch --parsable --job-name="psa-neighbours-$stage" "${res[@]}" \
        --account="${BACPREDICT_CPU_ACCOUNT:-jlees}" ${CPU_PARTITION:+--partition="$CPU_PARTITION"} \
        -o "$LOGS/%x-%j.out" -e "$LOGS/%x-%j.out" --export=ALL,EXPECT_SHA="$sha",REPO="$REPO" "$0" "$stage" --run)
    printf 'JOB %s psa-neighbours-%s | CPU | %s | %s | %s | %s | %s\n' "$job" "$stage" "${res[1]}" "${res[0]}" \
        "${res[2]}" "${CPU_PARTITION:-auto}" "$(scontrol show job "$job" 2>/dev/null | grep -oE 'ReqTRES=\S+' || true)"
    echo "    log: $LOGS/psa-neighbours-$stage-$job.out   code: $REPO @ $sha"
    exit 0
fi

# ---- inside the job ------------------------------------------------------------------------------------------
source "$HOME/.bashrc.d/codon_env.sh" 2>/dev/null || true
head=$(git -C "$REPO" rev-parse --short HEAD)
[[ $head == "${EXPECT_SHA:-$head}" ]] || { echo "the worktree moved: $head, submitted at $EXPECT_SHA"; exit 3; }
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
CPUS=${SLURM_CPUS_PER_TASK:-1}
echo "=== $stage $(hostname) $(date -u +%FT%TZ) bacpredict=$head cpus=$CPUS ==="
mkdir -p "$OUT"
case $stage in
    sketch)
        WORK="${TMPDIR:-/tmp}/psa_sketch_${SLURM_JOB_ID:-local}"
        trap 'rm -rf "$WORK"' EXIT
        /usr/bin/time -v "$PY" -m bacpredict.engine.genomes.sketch_assemblies --split-dir "$SPLITS" \
            --species paeruginosa --gff-dir "$GFF_DIR" --sketchlib-bin "${SKETCHLIB_BIN:?}" --work-dir "$WORK" \
            --out "$OUT/sketchlib" --cpus "$CPUS" ;;
    concordance)
        /usr/bin/time -v "$PY" -m bacpredict.engine.splits.nearest_neighbour_call_concordance \
            --split-table "$SPLITS/${DRUG}_split.csv" --species paeruginosa \
            --sketch-npz "$OUT/sketchlib/sketchlib_dists.npz" \
            --means-dir "bacformer=$MEANS" --means-dir "bacformer_p95=$MEANS_P95" \
            --out "$OUT/concordance_${DRUG}.csv" ;;
    cpm-sweep)
        /usr/bin/time -v "$PY" -m bacpredict.engine.splits.genome_knn_cpm sweep --split-dir "$SPLITS" --drug "$DRUG" \
            --species paeruginosa --sketch-npz "$OUT/sketchlib/sketchlib_dists.npz" --means-dir "$MEANS" \
            --measures "${MEASURES:-bacformer,sketchlib}" \
            --k "${KS:-15,30}" --gamma "${GAMMAS:-0.8,0.85,0.9,0.95}" --out-dir "${SWEEP_OUT_DIR:-$OUT/cpm}" ;;
    call-switch)
        /usr/bin/time -v "$PY" -m bacpredict.engine.splits.genome_knn_cpm call-switch --split-dir "$SPLITS" \
            --drug "$DRUG" --species paeruginosa --sketch-npz "$OUT/sketchlib/sketchlib_dists.npz" \
            --means-dir "$MEANS" --measure "${MEASURE:-bacformer}" --k "${K:?}" --gamma "${GAMMA:?}" \
            --out-dir "$OUT/call_switch" ;;
    thin)
        /usr/bin/time -v "$PY" -m bacpredict.engine.splits.thin_population_by_cpm --split-dir "$SPLITS" \
            --drug "$DRUG" --species paeruginosa --sketch-npz "$OUT/sketchlib/sketchlib_dists.npz" \
            --means-dir "$MEANS" --measures "${MEASURES:-bacformer,sketchlib}" --rules "${RULES:-none,prune}" \
            --k "${KS:-3,5,10}" --gamma "${GAMMAS:-0.8}" --out-dir "${THIN_OUT_DIR:-$OUT/thin}" ;;
esac
