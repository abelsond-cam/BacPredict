#!/usr/bin/env bash
# P4 of PROJECT_STATE §3.9: does the pseudogene-inclusive store move the rung-2 PsA fine-tunes? Their checkpoints
# never saw a pseudogene row, so the attributions read on the new store describe the deployed models only if their
# scores barely move. Inference only — nothing is retrained.
#
#   ARRAY_REPO=<detached worktree> bash src/bacpredict/apps/pa/scripts/rescore_rung2_with_pseudogenes.sh submit
#   bash src/bacpredict/apps/pa/scripts/rescore_rung2_with_pseudogenes.sh compare
#
# BOTH stores are re-scored by the same code at the same SHA (engine/finetune/scripts/score_split_array.sh, which
# keeps the logit), so a per-genome difference is the store's and nothing else's: the recorded eval_scores.npz hold
# no logits and were written by the trainer. The re-score of the store WITHOUT pseudogenes must reproduce the
# recorded probabilities — `compare` reports how closely — which is what makes it a fair stand-in for them.
#
# 8 drugs × {holdout, holdout_st} × {without, with pseudogenes} = 4 arrays of 8 one-GPU tasks, minutes each.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
P=$ROOT/processed
RUNG2=$P/cross_species_psaonly_v2
OUT=$P/paeruginosa_cabbage_v2/attribution/rung2_rescore
DRUGS=amikacin:tobramycin:ciprofloxacin:meropenem:imipenem:piperacillin-tazobactam:ceftazidime:cefepime
declare -A STORE=([without_pseudogenes]=$P/esm [with_pseudogenes]=$P/esm_with_pseudogenes)

REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH} UV_NO_SYNC=1

case ${1:-} in
submit)
    ar=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run}
    sha=$(git -C "$ar" rev-parse HEAD)
    [[ -z $(git -C "$ar" status --porcelain --untracked-files=no) ]] || { echo "$ar has modified files"; exit 1; }
    if squeue -h -u "$USER" -o %j | grep -q '^pa-rung2-rescore'; then echo "a rescore array is live"; exit 1; fi
    n=$(tr : '\n' <<<"$DRUGS" | wc -l)
    for store in "${!STORE[@]}"; do
        for split in holdout holdout_st; do
            od=$OUT/$store/$split
            if compgen -G "$od/*_scores.npz" >/dev/null; then echo "$od already holds scores: move them aside"; exit 1; fi
            mkdir -p "$od"
            id=$(sbatch --parsable --array=0-$((n - 1)) --job-name="pa-rung2-rescore-${store%%_*}-$split" \
                --export="ALL,REPO=$ar,EXPECT_SHA=$sha,DRUGS=$DRUGS,SPLIT_DIR=$RUNG2/splits,CHECKPOINT_ROOT=$RUNG2/models,EMBEDDINGS_DIR=${STORE[$store]},OUT_DIR=$od,SPLIT=$split" \
                "$ar/src/bacpredict/engine/finetune/scripts/score_split_array.sh")
            id=${id%%;*}
            tres=$(scontrol show job "${id}_0" 2>/dev/null | grep -o 'ReqTRES=[^ ]*' | head -1 || true)
            echo "JOB $id pa-rung2-rescore-${store%%_*}-$split | GPU x1 per task, $n tasks | $tres | wall=00:40:00 | ampere (score_split_array.sh's own: inference, minutes per drug)"
        done
    done
    echo "code: $ar @ ${sha:0:7}" ;;
compare)
    uv run --no-sync python -m bacpredict.apps.pa.compare_store_rescores --recorded "$RUNG2/models" \
        --rescore-dir "$OUT" --protein-store-comparison \
        "$P/paeruginosa_cabbage_v2/genomes/protein_store_comparison_with_pseudogenes.csv" \
        --out-dir "$OUT/comparison" ;;
*)
    sed -n '2,15p' "$0"; exit 2 ;;
esac
