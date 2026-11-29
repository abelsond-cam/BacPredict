#!/usr/bin/env bash
# ARDaP (Madden et al. 2024, Genome Med 16:78) catalogue calls for the P. aeruginosa CABBAGE v2 cohort, PROJECT_STATE
# §3.9. From a CSD3 login node, run from a detached worktree at the SHA to run (ARRAY_REPO, the shared .venv linked):
#
#   ARRAY_REPO=<worktree> bash src/bacpredict/apps/pa/scripts/run_ardap_catalogue_calls.sh <stage>
#
#   smoke    one CPU job: ARDaP's PAO1 control reads, the PAO1 reference as an assembly, and 10 cohort genomes (5
#            BakRep, 5 our own Bakta run). Measures wall and peak RSS per genome (trace.txt) and whether apptainer runs
#            on a compute node. Its outputs are the parser's fixtures. (Ran: neither PAO1 control is called clean —
#            PROJECT_STATE §3.9.)
#   plan     write the batch lists for the whole cohort (batch_<NNNN>.tsv, ARDAP_PER_BATCH genomes each, Sample order)
#   submit   CPU array over the batches with no finished tar (ARDAP_ARRAY=<indices> to submit only those, e.g. one
#            canary batch first)
#   check    every cohort genome has a call table with every catalogue drug (reads the tars, writes missing.csv)
#   concordance   20 genomes we assembled ourselves (source shovill; 10 from Illumina reads, 10 from DNBSEQ), run on
#            the ENA reads they were assembled from
#            (fetched onto the node, md5-checked), into RUN_read_concordance: their calls set against the same
#            genomes' assembly-mode calls in RUN say whether synthetic reads from contigs fake or hide a hit
#
# Each task (ardap_batch_task.sh) runs ARDaP's Nextflow with the local executor inside its own allocation, all work
# on node-local /local, and writes ONE raw/batch_<NNNN>.tar.gz — no Nextflow head on a login node, no per-genome
# directories on RDS. Every genome goes through ARDaP's assembly mode (synthetic 30× reads from the contigs).
#
# Output (RUN, default $AMR/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9; the smoke's beside it, _smoke):
#   batches/batch_<NNNN>.tsv  raw/batch_<NNNN>.tar.gz  missing.csv
# Overrides: ARDAP_DIR (the install), COHORT (Sample, sr_assembly_file), MANIFEST (fastq URLs), RUN_DIR,
# ARDAP_PER_BATCH, and the task shape ARDAP_{CPUS,MEM,TIME,PARTITION}, ARDAP_CONCURRENT.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
ARDAP=${ARDAP_DIR:-$ROOT/tools/ardap/5790e0f_db8f113a9}
NF=$ROOT/tools/ardap/nextflow
COHORT=${COHORT:-$ROOT/processed/paeruginosa_cabbage_v2/genomes/bakta_annotation.csv}
RUN=${RUN_DIR:-$ROOT/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9}
SMOKE=${RUN}_smoke
READS=${RUN}_read_concordance
MANIFEST=${MANIFEST:-$ROOT/processed/paeruginosa_cabbage_v2/genomes/genome_manifest.csv}
PER_BATCH=${ARDAP_PER_BATCH:-100}
LOGS=${ARDAP_LOGS:-/rds/user/dca36/hpc-work/logs}
ACCOUNT=FLOTO-PROJECT-K-SL2-CPU
TASK=src/bacpredict/apps/pa/scripts/ardap_batch_task.sh
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"

[[ -f $ARDAP/INSTALL_COMPLETE ]] || { echo "no finished ARDaP install at $ARDAP: run install_ardap.sh"; exit 1; }
[[ -s $COHORT ]] || { echo "no cohort table at $COHORT"; exit 1; }

pinned() {  # the checkout a task runs from: ARRAY_REPO, clean, with this driver's task script
    local ar=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run}
    git -C "$ar" rev-parse HEAD >/dev/null 2>&1 || { echo "ARRAY_REPO=$ar is not a git checkout" >&2; return 1; }
    [[ -z $(git -C "$ar" status --porcelain --untracked-files=no) ]] || {
        echo "ARRAY_REPO=$ar has modified tracked files: what would run is at no SHA" >&2; return 1; }
    cmp -s "$REPO/$TASK" "$ar/$TASK" || { echo "ARRAY_REPO's $TASK is not this driver's: run from ARRAY_REPO" >&2
                                          return 1; }
    echo "$ar"
}
submit() {  # sbatch, then the resource line the global rules require (read back from SLURM)
    local id job; id=$(sbatch --parsable "$@"); id=${id%%;*}
    job=$(scontrol show job "$id")
    echo "JOB $id $(grep -m1 -oE 'JobName=[^ ]+' <<<"$job") | CPU | $(grep -m1 -oE 'ReqTRES=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'TimeLimit=[^ ]+' <<<"$job") | $(grep -m1 -oE 'Partition=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'Account=[^ ]+' <<<"$job")"
}
live() {  # how many of my queued or running jobs have a name matching ERE $1 (a failed squeue exits)
    local jobs; jobs=$(squeue -u "$USER" -h -o '%j') || { echo "squeue failed" >&2; exit 1; }
    grep -cE "$1" <<<"$jobs" || true
}

# write_batches <run dir> <python>: the batch lists, from the cohort table (argv 1), the install (argv 2), the
# manifest (argv 5)
write_batches() {
    mkdir -p "$1/batches"
    uv run --no-sync python -I -c "$2" "$COHORT" "$ARDAP" "$1/batches" "$PER_BATCH" "$MANIFEST"
}
PLAN='
import sys
from pathlib import Path
import pandas as pd
cohort, ardap, out, per = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
df = pd.read_csv(cohort, dtype={"Sample": str}, usecols=["Sample", "sr_assembly_file"]).sort_values("Sample")
if not df["Sample"].is_unique or df.isna().any().any():
    sys.exit(f"{cohort}: Sample must be unique, every row needs contigs")
if any(out.glob("batch_*.tsv")):
    sys.exit(f"{out} already holds batch lists: they pin which genome is in which tar; remove them to re-plan")
rows = pd.DataFrame({"Sample": df["Sample"], "kind": "assembly", "path1": df["sr_assembly_file"], "path2": ""})
for i, start in enumerate(range(0, len(rows), per)):
    rows.iloc[start:start + per].to_csv(out / f"batch_{i:04d}.tsv", sep="\t", index=False)
print(f"{len(rows)} genomes in {i + 1} batches of <= {per} → {out}")'
SMOKE_PLAN='
import sys
from pathlib import Path
import pandas as pd
cohort, ardap, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
df = pd.read_csv(cohort, dtype={"Sample": str}, usecols=["Sample", "sr_assembly_file", "origin"])
pick = pd.concat([g.sample(5, random_state=1) for _, g in df.groupby("origin", sort=True)])
db = ardap / "Databases" / "Pseudomonas_aeruginosa_pao1"
rows = [("PAO1_control_reads", "reads", db / "Pa_PAO1_control_1.fastq.gz", db / "Pa_PAO1_control_2.fastq.gz"),
        ("PAO1_reference_assembly", "assembly", db / "Pa_PAO1.fasta", "")]
rows += [(s, "assembly", p, "") for s, p in zip(pick["Sample"], pick["sr_assembly_file"])]
pd.DataFrame(rows, columns=["Sample", "kind", "path1", "path2"]).to_csv(out / "batch_0000.tsv", sep="\t", index=False)
print(pick[["Sample", "origin"]].to_string(index=False))'
READS_PLAN='
import sys
from pathlib import Path
import pandas as pd
cohort, out, manifest = sys.argv[1], Path(sys.argv[3]), sys.argv[5]
df = pd.read_csv(cohort, dtype={"Sample": str}, usecols=["Sample"])
m = pd.read_csv(manifest, dtype=str, usecols=["Sample", "source", "fastq_urls", "fastq_bytes", "reads_platform"])
m = m[m["Sample"].isin(df["Sample"]) & m["source"].eq("shovill") & m["fastq_urls"].notna()].sort_values("Sample")
print(f"{len(m)} shovill genomes by platform: {m.reads_platform.value_counts().to_dict()}")
for i, platform in enumerate(["ILLUMINA", "DNBSEQ"]):  # one batch of 10 per platform: ~35 GB of reads on the node
    pick = m[m["reads_platform"].eq(platform)].sample(10, random_state=1).sort_values("Sample")
    gb = pick["fastq_bytes"].map(lambda s: sum(int(x) for x in s.split(";")) / 1e9)
    pd.DataFrame({"Sample": pick["Sample"], "kind": "ena", "path1": manifest, "path2": ""}).to_csv(
        out / f"batch_{i:04d}.tsv", sep="\t", index=False)
    print(f"batch_{i:04d}: 10 {platform}, {gb.sum():.0f} GB of reads (max {gb.max():.1f} GB a genome)")'

case "${1:-}" in
smoke)
    ar=$(pinned) || exit 1
    n=$(live '^ardap-smoke$'); (( n == 0 )) || { echo "an ardap-smoke job is queued or running"; exit 1; }
    [[ -s $SMOKE/batches/batch_0000.tsv ]] || write_batches "$SMOKE" "$SMOKE_PLAN"
    run_dir=$LOGS/ardap_smoke_$(date +%Y%m%d_%H%M%S); mkdir -p "$run_dir"
    # 12 genomes on 32 cores (ARDaP's alignment and GATK steps take 4 each, so ~8 at once). No measurement yet: 4 h
    # covers ~1 h a genome at that concurrency; 100G is under icelake's 3,380 MB a core × 32
    submit --account=$ACCOUNT --partition=${ARDAP_PARTITION:-icelake} --cpus-per-task=${ARDAP_CPUS:-32} \
        --mem=${ARDAP_MEM:-100G} --time=${ARDAP_TIME:-04:00:00} --job-name=ardap-smoke --chdir="$run_dir" \
        --output="$run_dir/%x_%j.out" --error="$run_dir/%x_%j.out" \
        --export="ALL,REPO=$ar,EXPECT_SHA=$(git -C "$ar" rev-parse HEAD),ARDAP=$ARDAP,NF=$NF,BATCHES=$SMOKE/batches,RAW=$SMOKE/raw,BATCH_INDEX=0" \
        "$ar/$TASK"
    echo "batch: $SMOKE/batches/batch_0000.tsv → $SMOKE/raw/batch_0000.tar.gz; logs: $run_dir"
    ;;
plan)
    write_batches "$RUN" "$PLAN"
    ;;
submit)
    ar=$(pinned) || exit 1
    n=$(live '^ardap-calls$'); (( n == 0 )) || { echo "an ardap-calls array is queued or running"; exit 1; }
    compgen -G "$RUN/batches/batch_*.tsv" >/dev/null || { echo "no batch lists in $RUN/batches: run plan"; exit 1; }
    todo=()
    for f in "$RUN"/batches/batch_*.tsv; do
        i=${f##*/batch_}; i=${i%.tsv}
        [[ -s $RUN/raw/batch_$i.tar.gz ]] || todo+=("$((10#$i))")
    done
    (( ${#todo[@]} )) || { echo "every batch has its tar: run check"; exit 0; }
    # Measured in the smoke (trace.txt): 12 genomes in 4 min 18 s wall on 32 cores, ~7 CPU-min a genome, peak RSS
    # 2.4 GB in one process (~9 at once). 100 genomes ≈ 25-35 min, so 1 h (~2×: a short job, cheap to resubmit)
    run_dir=$LOGS/ardap_calls_$(date +%Y%m%d_%H%M%S); mkdir -p "$run_dir"
    submit --account=$ACCOUNT --partition=${ARDAP_PARTITION:-icelake} --cpus-per-task=${ARDAP_CPUS:-32} \
        --mem=${ARDAP_MEM:-100G} --time=${ARDAP_TIME:-01:00:00} --job-name=ardap-calls --chdir="$run_dir" \
        --array="${ARDAP_ARRAY:-$(IFS=,; echo "${todo[*]}")}%${ARDAP_CONCURRENT:-40}" \
        --output="$run_dir/%x_%A_%a.out" --error="$run_dir/%x_%A_%a.out" \
        --export="ALL,REPO=$ar,EXPECT_SHA=$(git -C "$ar" rev-parse HEAD),ARDAP=$ARDAP,NF=$NF,BATCHES=$RUN/batches,RAW=$RUN/raw" \
        "$ar/$TASK"
    echo "batches ${ARDAP_ARRAY:-${#todo[@]} without a finished tar} → $RUN/raw; logs: $run_dir"
    ;;
concordance)
    ar=$(pinned) || exit 1
    n=$(live '^ardap-reads$'); (( n == 0 )) || { echo "an ardap-reads array is queued or running"; exit 1; }
    [[ -s $MANIFEST ]] || { echo "no genome manifest at $MANIFEST"; exit 1; }
    compgen -G "$READS/batches/batch_*.tsv" >/dev/null || write_batches "$READS" "$READS_PLAN"
    todo=()
    for f in "$READS"/batches/batch_*.tsv; do
        i=${f##*/batch_}; i=${i%.tsv}
        [[ -s $READS/raw/batch_$i.tar.gz ]] || todo+=("$((10#$i))")
    done
    (( ${#todo[@]} )) || { echo "every batch has its tar: run check $READS"; exit 0; }
    run_dir=$LOGS/ardap_reads_$(date +%Y%m%d_%H%M%S); mkdir -p "$run_dir"
    # 10 genomes a task, real reads at ~25-120× (the smoke's synthetic reads were 30×): ~35 GB to fetch, then
    # alignment at up to 4× the smoke's ~1 min a genome. Estimate ~45 min; 2 h
    submit --account=$ACCOUNT --partition=${ARDAP_PARTITION:-icelake} --cpus-per-task=${ARDAP_CPUS:-32} \
        --mem=${ARDAP_MEM:-100G} --time=${ARDAP_TIME:-02:00:00} --job-name=ardap-reads --chdir="$run_dir" \
        --array="$(IFS=,; echo "${todo[*]}")" \
        --output="$run_dir/%x_%A_%a.out" --error="$run_dir/%x_%A_%a.out" \
        --export="ALL,REPO=$ar,EXPECT_SHA=$(git -C "$ar" rev-parse HEAD),ARDAP=$ARDAP,NF=$NF,BATCHES=$READS/batches,RAW=$READS/raw" \
        "$ar/$TASK"
    echo "${#todo[@]} batches → $READS/raw; logs: $run_dir"
    ;;
check)
    dir=${2:-$RUN}
    uv run --no-sync python -I - "$dir" "$ARDAP" <<'EOF'
import io
import sys
import tarfile
from pathlib import Path

import pandas as pd

run, ardap = Path(sys.argv[1]), Path(sys.argv[2])
want = pd.concat([pd.read_csv(f, sep="\t", dtype=str) for f in sorted((run / "batches").glob("batch_*.tsv"))])
seen, n_drugs = {}, set()
for tar in sorted((run / "raw").glob("batch_*.tar.gz")):
    with tarfile.open(tar) as t:
        for m in t.getmembers():
            if m.name.endswith("/patientDrugSusceptibilityData.csv"):
                calls = pd.read_csv(io.BytesIO(t.extractfile(m).read()))
                seen[m.name.split("/")[-2]] = len(calls)
                n_drugs.add(len(calls))
missing = want[~want["Sample"].isin(seen)]
short = {s: n for s, n in seen.items() if n < max(n_drugs, default=0)}
missing.to_csv(run / "missing.csv", index=False)
incomplete = sorted(p.name for p in (run / "raw").glob("batch_*.incomplete.tgz"))
print(f"{run}: {len(want)} genomes listed, {len(seen)} with a call table ({sorted(n_drugs)} drug rows), "
      f"{len(missing)} missing (missing.csv), {len(short)} with fewer drug rows than the rest; "
      f"{len(incomplete)} batches ended incomplete (not counted above; inspect, then rename to accept): {incomplete}")
sys.exit(0 if missing.empty and not short else 1)
EOF
    ;;
*)
    sed -n '2,27p' "$0"; exit 2 ;;
esac
