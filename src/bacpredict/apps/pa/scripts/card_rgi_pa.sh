#!/usr/bin/env bash
# CARD (RGI) on the CABBAGE v2 P. aeruginosa cohort, and the CARD catalogue ceiling on the v2 PsA-only split tables.
# One stage at a time, from a CSD3 login node, in a detached worktree whose .venv is the shared env:
#
#   bash src/bacpredict/apps/pa/scripts/card_rgi_pa.sh setup    # pixi env (RGI 6.0.8); CARD's latest release,
#                                                               #  loaded once into raw/card/v<release>/localDB
#   bash src/bacpredict/apps/pa/scripts/card_rgi_pa.sh smoke    # one CPU task, the first SMOKE_N roster genomes
#   bash src/bacpredict/apps/pa/scripts/card_rgi_pa.sh submit   # the CPU array over the whole cohort (CHUNK per task)
#   bash src/bacpredict/apps/pa/scripts/card_rgi_pa.sh collate  # CPU job: card_rgi/rgi_calls.parquet (exit 1, and
#                                                               #  problems.csv, if any genome lacks a current run)
#   bash src/bacpredict/apps/pa/scripts/card_rgi_pa.sh ceiling  # CPU job: the CARD one-hot ceiling per drug, then
#                                                               #  ft_vs_card_ceiling.csv against the v2 PsA-only models
#
# The cohort is genomes/bakta_annotation.csv (9,044 QC-pass genomes, every one with contigs and contigs_md5). RGI
# reads the contigs, not Bakta's genes, so the catalogue does not depend on the annotation. The ceiling is scored on
# processed/cross_species_psaonly_v2/splits (read-only here): fit on train, scored on holdout and on holdout_st —
# the same genomes the v2 PsA-only fine-tunes are scored on.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
T=$ROOT/processed/paeruginosa_cabbage_v2
COHORT=$T/genomes/bakta_annotation.csv
RUNS=$T/card_rgi                                  # roster, collated calls, manifest
SPLITS=${SPLITS:-$ROOT/processed/cross_species_psaonly_v2/splits}
CEILING=${CEILING:-$T/card_ceiling_psaonly_v2}
MODELS=${MODELS:-$ROOT/processed/cross_species_psaonly_v2/models}   # the fine-tunes the ceiling is compared with (read-only)
CARD_ROOT=$ROOT/raw/card
LOGS=/rds/user/dca36/hpc-work/logs
ENV_DIR=$REPO/src/bacpredict/engine/ref_catalogues
cd "$REPO"
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}" UV_NO_SYNC=1

card_db() {  # the CARD release to use: $CARD_DB, else the newest loaded under raw/card
    if [[ -n "${CARD_DB:-}" ]]; then echo "$CARD_DB"; return; fi
    local d; d=$(ls -d "$CARD_ROOT"/v* 2>/dev/null | sort -V | tail -1)
    [[ -n $d && -s $d/card_version.txt ]] || { echo "no loaded CARD release under $CARD_ROOT: run setup" >&2; exit 1; }
    echo "$d"
}
rgi_bin() { echo "$(cd "$ENV_DIR" && pixi run -- printenv CONDA_PREFIX)/bin"; }
per_sample_dir() { echo "$ROOT/processed/card_rgi/v$(cat "$(card_db)/card_version.txt")"; }

submit() {  # sbatch, then print the resource line the global rules require (read back from SLURM)
    local id job; id=$(sbatch --parsable "$@"); id=${id%%;*}
    job=$(scontrol show job "$id")
    echo "JOB $id $(grep -m1 -oE 'JobName=[^ ]+' <<<"$job") | CPU | $(grep -m1 -oE 'ReqTRES=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'TimeLimit=[^ ]+' <<<"$job") | $(grep -m1 -oE 'Partition=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'Account=[^ ]+' <<<"$job")"
}

roster() {  # Sample<TAB>contigs, sorted, every cohort genome once
    mkdir -p "$RUNS"
    uv run --project "$REPO" python -I - "$COHORT" "$RUNS/roster.tsv" <<'EOF'
import sys
import pandas as pd
c = pd.read_csv(sys.argv[1], dtype={"Sample": str}, usecols=["Sample", "sr_assembly_file"])
assert c["Sample"].is_unique and c["sr_assembly_file"].notna().all()
c.sort_values("Sample").to_csv(sys.argv[2], sep="\t", header=False, index=False)
print(f"roster: {len(c)} genomes")
EOF
}

case "${1:-}" in
setup)
    (cd "$ENV_DIR" && pixi install)
    echo "rgi: $("$(rgi_bin)/rgi" main --version 2>&1 | tail -1)"
    mkdir -p "$CARD_ROOT"
    stage=$(mktemp -d "$CARD_ROOT/.download_XXXXXX")
    # CARD's own "latest" link; the release is read from the data, not trusted from the URL
    curl -fsSL -o "$stage/card-data.tar.bz2" https://card.mcmaster.ca/latest/data
    tar -xjf "$stage/card-data.tar.bz2" -C "$stage"
    (cd "$stage" && "$(rgi_bin)/rgi" load --card_json "$stage/card.json" --local)
    ver=$(cd "$stage" && "$(rgi_bin)/rgi" database --version --local | tail -1 | tr -d '[:space:]')
    [[ $ver =~ ^[0-9]+(\.[0-9]+)+$ ]] || { echo "unexpected CARD version '$ver'"; exit 1; }
    dest=$CARD_ROOT/v$ver
    [[ -e $dest ]] && { echo "CARD $ver already at $dest; leaving it, removing the new download"; rm -rf "$stage"; exit 0; }
    echo "$ver" > "$stage/card_version.txt"
    { echo "CARD release $ver, from https://card.mcmaster.ca/latest/data on $(date -Is)"
      echo "card-data.tar.bz2 md5 $(md5sum < "$stage/card-data.tar.bz2" | cut -d' ' -f1)"
      echo "card.json md5 $(md5sum < "$stage/card.json" | cut -d' ' -f1)"
      echo "loaded with: rgi load --card_json card.json --local  (rgi $("$(rgi_bin)/rgi" main --version 2>&1 | tail -1))"
    } > "$stage/README.txt"
    mv "$stage" "$dest"
    cat "$dest/README.txt"
    ;;
smoke)
    db=$(card_db); roster
    head -n "${SMOKE_N:-3}" "$RUNS/roster.tsv" > "$RUNS/roster_smoke.tsv"
    run_dir=$LOGS/card_rgi_pa_smoke_$(date +%Y%m%d_%H%M%S); mkdir -p "$run_dir"
    submit --array=0 --time=00:45:00 --job-name=card-rgi-smoke \
        --output="$run_dir/%x_%A_%a.out" --error="$run_dir/%x_%A_%a.out" \
        --export=ALL,REPO=$REPO,ROSTER=$RUNS/roster_smoke.tsv,OUT_DIR=$(per_sample_dir),RGI_BIN=$(rgi_bin),DB=$db,CHUNK=${SMOKE_N:-3},EXPECT_SHA=$(git rev-parse HEAD) \
        "$REPO/src/bacpredict/engine/ref_catalogues/scripts/run_card_rgi_array.sh"
    echo "logs: $run_dir"
    ;;
submit)
    db=$(card_db); roster
    chunk=${CHUNK:-20}
    n=$(( ($(wc -l < "$RUNS/roster.tsv") + chunk - 1) / chunk ))
    run_dir=$LOGS/card_rgi_pa_$(date +%Y%m%d_%H%M%S); mkdir -p "$run_dir"
    # Smoke (job 42202010): ~245 s per genome, ~2 min cold start per task, ~1 core used, MaxRSS 1.2 GB. 20 genomes
    # ≈ 85 min, so a 2 h 15 min wall (~1.6×). MAX_PARALLEL bounds how many tasks cold-read RGI's env from Lustre at once.
    submit --array=0-$((n - 1))%${MAX_PARALLEL:-150} --time="${TIME:-02:15:00}" --cpus-per-task=2 --mem=6G \
        --job-name=card-rgi-pa \
        --output="$run_dir/%x_%A_%a.out" --error="$run_dir/%x_%A_%a.out" \
        --export=ALL,REPO=$REPO,ROSTER=$RUNS/roster.tsv,OUT_DIR=$(per_sample_dir),RGI_BIN=$(rgi_bin),DB=$db,CHUNK=$chunk,EXPECT_SHA=$(git rev-parse HEAD) \
        "$REPO/src/bacpredict/engine/ref_catalogues/scripts/run_card_rgi_array.sh"
    echo "$n tasks of $chunk genomes; logs: $run_dir"
    ;;
collate)
    db=$(card_db)
    run_dir=$LOGS/card_rgi_pa_collate_$(date +%Y%m%d_%H%M%S); mkdir -p "$run_dir"
    submit --account=FLOTO-PROJECT-K-SL2-CPU --partition=icelake-himem --cpus-per-task=16 --mem=48G \
        --time=00:30:00 --job-name=card-rgi-pa-collate --chdir="$run_dir" \
        --output="$run_dir/%x_%j.out" --error="$run_dir/%x_%j.out" \
        --wrap="cd $REPO && echo repo=$REPO@\$(git rev-parse --short HEAD) && PYTHONPATH=$REPO/src UV_NO_SYNC=1 \
uv run --project $REPO python -m bacpredict.engine.ref_catalogues.card_rgi collate --cohort $COHORT \
--rgi-dir $(per_sample_dir) --db $db --rgi-bin $(rgi_bin) --out-dir $RUNS --workers 16"
    echo "logs: $run_dir"
    ;;
ceiling)
    [[ -s $RUNS/rgi_calls.parquet ]] || { echo "run collate first"; exit 1; }
    run_dir=$LOGS/card_rgi_pa_ceiling_$(date +%Y%m%d_%H%M%S); mkdir -p "$run_dir"
    submit --account=FLOTO-PROJECT-K-SL2-CPU --partition=icelake-himem --cpus-per-task=8 --mem=32G \
        --time=00:45:00 --job-name=card-rgi-pa-ceiling --chdir="$run_dir" \
        --output="$run_dir/%x_%j.out" --error="$run_dir/%x_%j.out" \
        --wrap="cd $REPO && echo repo=$REPO@\$(git rev-parse --short HEAD) && PYTHONPATH=$REPO/src UV_NO_SYNC=1 \
uv run --project $REPO python -m bacpredict.engine.ref_catalogues.card_rgi_ceiling --calls-dir $RUNS \
--splits-dir $SPLITS --out-dir $CEILING && PYTHONPATH=$REPO/src UV_NO_SYNC=1 \
uv run --project $REPO python -m bacpredict.apps.pa.compare_card_ceiling_to_ft --ceiling-dir $CEILING \
--models-dir $MODELS --out $CEILING/ft_vs_card_ceiling.csv"
    echo "logs: $run_dir"
    ;;
*)
    sed -n '2,10p' "$0"; exit 2 ;;
esac
