#!/usr/bin/env bash
# What each sampling tier took out of the PsA training sets, and what it left (David, 2026-12-16). Run from a
# login node, from a detached worktree at the SHA to run, with BacPredict's venv linked as .venv:
#
#   bash src/bacpredict/apps/pa/scripts/run_psa_sampling_bias.sh <stage>
#
#   composition   login node, pandas only: the R/S rate within each species and within each PsA lineage, for
#                 every cell of $CELLS, and the step-by-step change along each ladder of $LADDERS
#                 → $OUT/composition/{by_species,by_st,st_summary,tier_deltas}.csv
#   lookups       CPU job: the three lookup baselines on the PsA holdout of each cell of $LOOKUP_CELLS —
#                 nearest training genome by sketchlib, the ST label alone, and the within-ST shuffle null
#                 ($SHUFFLES draws) → $OUT/lookups/<cell>_<drug>_lookup_summary.csv and _shuffle_draws.csv
#   appendix      CPU job: the eight-arm sketchlib-vs-Bacformer concordance (total / core / accessory for each)
#                 on the random-holdout PsA tables, one job per drug → $NEIGHBOURS/concordance_random_<drug>.csv
#
# A cell is one cohort at one tier: a directory of <drug>_split.csv. The three tiers are (i) every sample,
# (ii) balanced at species level to an odds band of 2 about PsA's rate, (iii) that, thinned to one genome per
# CPM cluster at k 6. The three arms are the cohorts they are built on: PsA alone, Pseudomonadales, and the
# three orders. Balancing never drops a PsA genome (PsA is the reference it balances towards), so the PsA
# rows of tier (i) and tier (ii) are the same genomes — which is why the lookup stage reads a shorter list of
# cells than the composition stage does.
#
# Overrides: CELLS, LADDERS, LOOKUP_CELLS (LABEL=DIR and LABEL=A,B,... lists, newline- or space-separated),
# DRUGS, SPECIES, SHUFFLES, SEED, ARM, OUT, NEIGHBOURS, MEANS, MEANS_P95, DRUG (appendix: one drug a job),
# CPUS, MEM, WALL. Cluster: BACPREDICT_CPU_{ACCOUNT,PARTITION}, BACPREDICT_LOGS — Codon's profile sets them.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:?the AMR root (Codon profile: BACPREDICT_AMR_ROOT)}
P=$ROOT/processed
T=$P/thinned_random_holdout
W=${HPC_WORK:-${BACPREDICT_HPC_WORK:-/nfs/research/jlees/abelson/hpc_work}}
OUT=${OUT:-$P/psa_sampling_bias}
NEIGHBOURS=${NEIGHBOURS:-$P/psa_genome_neighbours}
MEANS=${MEANS:-$NEIGHBOURS/bacformer_means}
MEANS_P95=${MEANS_P95:-$NEIGHBOURS/bacformer_means_p95}
SPECIES=${SPECIES:-paeruginosa}
DRUGS=${DRUGS:-ciprofloxacin ceftazidime meropenem tobramycin}
SHUFFLES=${SHUFFLES:-200}
SEED=${SEED:-0}
NN_ARM=${ARM:-a}
LOGS=${BACPREDICT_LOGS:?the logs root (Codon profile: BACPREDICT_LOGS)}
CPU_PARTITION=${BACPREDICT_CPU_PARTITION-standard}
REPO=${REPO:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)}
PY="$REPO/.venv/bin/python"

# The nine cells. Arm i has no tier (ii) of its own: one species, so there is nothing to balance against.
# Arm iii's tier (i) is the embeddable table, because tiers (ii) and (iii) are built from it (filter, then
# thin, then balance); the unfiltered one is carried as iii/tier1_raw so the filter's own cost is visible.
# ⚠ ii/tier2 is in scratch: it was never written into the processed tree, and never verified by the
# independent route the others went through.
CELLS=${CELLS:-"
i/tier1=$P/cross_species_psaonly_v2/splits
i/tier3=$T/psaonly/sketchlib_prune_k6/splits
ii/tier1=$P/pseudomonadales_random_holdout/splits
ii/tier2=$W/armii_odds_band2/unthinned
ii/tier3=$T/pseudomonadales/sketchlib_prune_k6/splits_odds_band2
iii/tier1_raw=$P/pseudomonadales_enterobacterales_random_holdout/splits
iii/tier1=$P/pseudomonadales_enterobacterales_random_holdout/splits_embeddable
iii/tier2=$T/pseudomonadales_enterobacterales/unthinned_odds_band2_embeddable/splits
iii/tier3=$T/pseudomonadales_enterobacterales/sketchlib_prune_k6/splits_odds_band2_embeddable
"}
LADDERS=${LADDERS:-"
arm i=i/tier1,i/tier3
arm ii=ii/tier1,ii/tier2,ii/tier3
arm iii=iii/tier1,iii/tier2,iii/tier3
arm iii embeddable filter=iii/tier1_raw,iii/tier1
"}
# The lookup stage scores the PsA holdout against the PsA train set, so it reads only the cells whose PsA
# rows differ: tier (ii) is tier (i)'s PsA genomes exactly, in both arms, and is skipped rather than rerun.
LOOKUP_CELLS=${LOOKUP_CELLS:-"
i/tier1=$P/cross_species_psaonly_v2/splits
i/tier3=$T/psaonly/sketchlib_prune_k6/splits
iii/tier1=$P/pseudomonadales_enterobacterales_random_holdout/splits_embeddable
iii/tier3=$T/pseudomonadales_enterobacterales/sketchlib_prune_k6/splits_odds_band2_embeddable
"}
# The holdout is left unthinned so a thinned model is scored on the genomes its unthinned comparator was,
# which means it still holds near-clones of itself. Each cell is therefore scored a second time on the
# thinned test set — the holdout rows this table's thinning would itself have kept — so that the test
# genomes stay fixed while the training set changes. Written with a _thintest label.
LOOKUP_KEEP=${LOOKUP_KEEP:-"
i/tier1=$T/psaonly/sketchlib_prune_k6/splits
i/tier3=$T/psaonly/sketchlib_prune_k6/splits
iii/tier1=$T/pseudomonadales_enterobacterales/sketchlib_prune_k6/splits_odds_band2_embeddable
iii/tier3=$T/pseudomonadales_enterobacterales/sketchlib_prune_k6/splits_odds_band2_embeddable
"}

stage=${1:?usage: $0 <composition|lookups|appendix>}

if [[ ${2:-} != --run ]]; then
    [[ -x $PY ]] || { echo "no venv at $PY — link BacPredict's venv as $REPO/.venv"; exit 2; }
    [[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]] || { echo "$REPO has modified tracked files"; exit 3; }
    sha=$(git -C "$REPO" rev-parse --short HEAD)
    if [[ $stage == composition ]]; then
        # pandas over at most 111,594 rows a table: seconds, one process. The login node is the right place.
        export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
        args=()
        while read -r line; do [[ -n $line ]] && args+=(--cell "$line"); done <<< "$(tr ' ' '\n' <<< "$CELLS" | grep .)"
        while IFS= read -r line; do [[ -n $line ]] && args+=(--ladder "$line"); done <<< "$(grep . <<< "$LADDERS")"
        for d in $DRUGS; do args+=(--drug "$d"); done
        echo "composition on this login node: $REPO @ $sha"
        exec "$PY" -m bacpredict.engine.splits.split_composition "${args[@]}" \
            --st-species "$SPECIES" --out-dir "$OUT/composition"
    fi
    case $stage in
        lookups)  res=(--cpus-per-task=8 --mem=32G --time=01:00:00) ;;  # two 9,017^2 float64 squareforms
        appendix) res=(--cpus-per-task=8 --mem=32G --time=01:00:00) ;;  # the same, plus the Bacformer means
        *) echo "unknown stage $stage"; exit 2 ;;
    esac
    res=(--cpus-per-task="${CPUS:-${res[0]#*=}}" --mem="${MEM:-${res[1]#*=}}" --time="${WALL:-${res[2]#*=}}")
    mkdir -p "$LOGS"
    name="psa-sampling-bias-$stage${DRUG:+-$DRUG}"
    job=$(sbatch --parsable --job-name="$name" "${res[@]}" \
        --account="${BACPREDICT_CPU_ACCOUNT:-jlees}" ${CPU_PARTITION:+--partition="$CPU_PARTITION"} \
        -o "$LOGS/%x-%j.out" -e "$LOGS/%x-%j.out" --export=ALL,EXPECT_SHA="$sha",REPO="$REPO" "$0" "$stage" --run)
    printf 'JOB %s %s | CPU | %s | %s | %s | %s | %s\n' "$job" "$name" "${res[1]}" "${res[0]}" "${res[2]}" \
        "${CPU_PARTITION:-auto}" "$(scontrol show job "$job" 2>/dev/null | grep -oE 'ReqTRES=\S+' || true)"
    echo "    log: $LOGS/$name-$job.out   code: $REPO @ $sha"
    exit 0
fi

# ---- inside the job ------------------------------------------------------------------------------------------
source "$HOME/.bashrc.d/codon_env.sh" 2>/dev/null || true
head=$(git -C "$REPO" rev-parse --short HEAD)
[[ $head == "${EXPECT_SHA:-$head}" ]] || { echo "the worktree moved: $head, submitted at $EXPECT_SHA"; exit 3; }
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
echo "=== $stage $(hostname) $(date -u +%FT%TZ) bacpredict=$head cpus=${SLURM_CPUS_PER_TASK:-1} ==="
mkdir -p "$OUT"
case $stage in
    lookups)
        while read -r spec; do
            [[ -z $spec ]] && continue
            label=${spec%%=*}; dir=${spec#*=}
            keep_dir=$(grep -m1 "^${label}=" <<< "$(tr ' ' '\n' <<< "$LOOKUP_KEEP" | grep .)" || true)
            keep_dir=${keep_dir#*=}
            for drug in $DRUGS; do
                echo "--- $label $drug"
                /usr/bin/time -v "$PY" -m bacpredict.engine.splits.lookup_baselines \
                    --split-table "$dir/${drug}_split.csv" --species "$SPECIES" \
                    --label "${label//\//_}_${drug}" --sketch-npz "$NEIGHBOURS/sketchlib/sketchlib_dists.npz" \
                    --arm "$NN_ARM" --n-shuffles "$SHUFFLES" --seed "$SEED" --out-dir "$OUT/lookups"
                [[ -n $keep_dir ]] || continue
                echo "--- $label $drug on the thinned test set"
                /usr/bin/time -v "$PY" -m bacpredict.engine.splits.lookup_baselines \
                    --split-table "$dir/${drug}_split.csv" --species "$SPECIES" \
                    --label "${label//\//_}_thintest_${drug}" \
                    --sketch-npz "$NEIGHBOURS/sketchlib/sketchlib_dists.npz" \
                    --holdout-keep-from "$keep_dir/${drug}_split.csv" \
                    --arm "$NN_ARM" --n-shuffles "$SHUFFLES" --seed "$SEED" --out-dir "$OUT/lookups"
            done
        done <<< "$(tr ' ' '\n' <<< "$LOOKUP_CELLS" | grep .)"
        "$PY" - "$OUT/lookups" <<'PYEOF'
import sys, pathlib, pandas as pd
d = pathlib.Path(sys.argv[1])
f = sorted(d.glob("*_lookup_summary.csv"))
pd.concat([pd.read_csv(x) for x in f], ignore_index=True).to_csv(d / "all_lookup_summary.csv", index=False)
print(f"combined {len(f)} summaries -> {d/'all_lookup_summary.csv'}")
PYEOF
        ;;
    appendix)
        drug=${DRUG:?appendix runs one drug a job: set DRUG}
        /usr/bin/time -v "$PY" -m bacpredict.engine.splits.nearest_neighbour_call_concordance \
            --split-table "$P/cross_species_psaonly_v2/splits/${drug}_split.csv" --species "$SPECIES" \
            --sketch-npz "$NEIGHBOURS/sketchlib/sketchlib_dists.npz" \
            --means-dir "bacformer=$MEANS" --means-dir "bacformer_p95=$MEANS_P95" \
            --out "$NEIGHBOURS/concordance_random_${drug}.csv" ;;
    *) echo "unknown stage $stage"; exit 2 ;;
esac
echo "=== done $(date -u +%FT%TZ) ==="
