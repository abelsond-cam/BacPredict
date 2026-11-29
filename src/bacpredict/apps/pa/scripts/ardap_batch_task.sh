#!/usr/bin/env bash
# One SLURM task of the ARDaP catalogue calls: one batch of genomes through ARDaP (Nextflow, local executor, inside
# this allocation), everything on node-local disk, ONE tar.gz of the per-genome outputs written back. Submitted by
# run_ardap_catalogue_calls.sh, which exports:
#   REPO, EXPECT_SHA   the checkout this was submitted from and its SHA (refuses to run if it moved)
#   ARDAP              the install (tools/ardap/<code>_db<db>/: main.nf, ardap.sif, PROVENANCE.txt)
#   NF                 the pixi project holding Nextflow (tools/ardap/nextflow)
#   BATCHES, RAW       the batch lists (batch_<NNNN>.tsv: Sample, kind, path1, path2) and where the tars go
#   BATCH_INDEX        the batch, when not an array task (the smoke)
#
# A batch row is an assembly (kind=assembly, path1 = contigs, gzipped or not) or a read pair (kind=reads, path1/path2
# = FASTQ R1/R2). ARDaP's assembly mode synthesises 30× 2×150 bp reads from the contigs (art_illumina) and runs them
# through the same alignment → GATK → catalogue queries as real reads.
#
# What is kept, per genome, in raw/batch_<NNNN>.tar.gz under <Sample>/:
#   <Sample>.AbR_output.final.txt              every catalogue hit (gene|variant|...|drug tags|weights)
#   <Sample>_resfinder.txt                     ResFinder's phenotype table
#   patientDrugSusceptibilityData.csv          ARDaP's own per-drug call (ID,Class,Drug,Status,Level,Details) — it is
#                                              no declared output of VariantCalling, so that process runs with
#                                              scratch=false and the file is read from its work directory
#   <Sample>.{Function_lost_list,deletion_summary,duplication_summary}.txt   the gene-loss / coverage evidence
# plus trace.txt (Nextflow: per process wall, CPU, peak RSS), nextflow.log and PROVENANCE.txt for the batch.
# BAMs and VCFs are not kept (~300 MB a genome); they are re-derivable from the install and the contigs.
set -euo pipefail

: "${REPO:?}" "${EXPECT_SHA:?}" "${ARDAP:?}" "${NF:?}" "${BATCHES:?}" "${RAW:?}"
idx=${SLURM_ARRAY_TASK_ID:-${BATCH_INDEX:?}}
id=$(printf '%04d' "$idx")
list=$BATCHES/batch_$id.tsv
out=$RAW/batch_$id.tar.gz
[[ -s $list ]] || { echo "no batch list $list"; exit 4; }
if [[ -s $out ]]; then echo "batch $id already done: $out"; exit 0; fi
h=$(git -C "$REPO" rev-parse HEAD)
[[ $h == "$EXPECT_SHA" ]] || { echo "$REPO moved: $h, submitted at $EXPECT_SHA"; exit 3; }
[[ -f $ARDAP/INSTALL_COMPLETE ]] || { echo "no finished ARDaP install at $ARDAP"; exit 4; }

# node-local working tree; removed however the task ends
base=/local
[[ -d $base && -w $base ]] || base=${TMPDIR:-/tmp}
W=$(mktemp -d "$base/ardap_${SLURM_JOB_ID:-nojob}_${id}_XXXXXX")
trap 'rm -rf "$W"' EXIT
mkdir -p "$W"/{tmp,assemblies,reads,launch,keep}
export TMPDIR=$W/tmp NXF_TEMP=$W/tmp APPTAINER_TMPDIR=$W/tmp APPTAINER_CACHEDIR=$W/tmp
export NXF_HOME=$NF/nxf_home NXF_OPTS="-Xms1g -Xmx4g"
free_gb=$(df -Pk "$base" | awk 'NR == 2 { print int($4 / 1048576) }')
echo "batch $id: $(($(wc -l < "$list") - 1)) genomes; node $(hostname); work $W ($free_gb GB free); repo $REPO@$h"
(( free_gb >= 100 )) || { echo "only $free_gb GB free on $base: need >= 100 for a batch"; exit 5; }

# stage inputs: an assembly decompressed to assemblies/<Sample>.fasta (ARDaP's id is the file's base name), a read
# pair copied to reads/<Sample>_{1,2}.fastq.gz (copied, not linked: the container sees $W, not every RDS path)
n_asm=0 n_reads=0
while IFS=$'\t' read -r sample kind p1 p2; do
    case $kind in
        assembly) zcat -f -- "$p1" > "$W/assemblies/$sample.fasta"; n_asm=$((n_asm + 1)) ;;
        reads) cp -- "$p1" "$W/reads/${sample}_1.fastq.gz"; cp -- "$p2" "$W/reads/${sample}_2.fastq.gz"
               n_reads=$((n_reads + 1)) ;;
        *) echo "batch $id: unknown kind '$kind' for $sample"; exit 4 ;;
    esac
done < <(tail -n +2 "$list")

cpus=${SLURM_CPUS_PER_TASK:-$(nproc)}
mem_mb=${SLURM_MEM_PER_NODE:-32768}
cat > "$W/batch.config" <<EOF
// the batch's own settings over ARDaP's nextflow.config (nothing in the install is edited)
executor {
    name   = 'local'
    cpus   = $cpus
    memory = '$((mem_mb - 6144)) MB'   // ~6 GB left to the Nextflow head and the shell
}
cleanup = false                         // the work tree is node-local and removed with \$W; harvested first
process {
    withName: 'VariantCalling' {
        scratch = false                 // so patientDrugSusceptibilityData.csv is left in its work directory
    }
}
EOF

cd "$W/launch"
args=(--species Pseudomonas_aeruginosa --sif "$ARDAP/ardap.sif" --executor local)
if (( n_asm > 0 )); then args+=(--assemblies true --assembly_loc "$W/assemblies/*.fasta"); fi
args+=(--fastq "$W/reads/*_{1,2}.fastq.gz")
start=$SECONDS
set +e
pixi run --frozen --manifest-path "$NF/pixi.toml" nextflow -log "$W/keep/nextflow.log" run "$ARDAP/main.nf" \
    -c "$W/batch.config" -w "$W/work" -with-trace "$W/keep/trace.txt" "${args[@]}"
rc=$?
set -e
echo "batch $id: nextflow exit $rc after $((SECONDS - start)) s"

# harvest: per genome, what the catalogue call rests on (a genome whose processes failed every retry has nothing
# here; check reports it as missing)
while IFS=$'\t' read -r sample _; do
    d=$W/keep/$sample
    mkdir -p "$d"
    cp -- "$W/launch/Outputs/AbR_reports/$sample.AbR_output.final.txt" "$d/" 2>/dev/null || true
    cp -- "$W/launch/Outputs/Resfinder/${sample}_resfinder.txt" "$d/" 2>/dev/null || true
done < <(tail -n +2 "$list")
# VariantCalling's work directory for each genome holds its call table and the gene-loss evidence; only the attempt
# that succeeded (ARDaP retries a failed process up to three times, and a failed attempt's directory stays)
while IFS= read -r f; do
    wd=$(dirname "$f")
    [[ $(cat "$wd/.exitcode" 2>/dev/null) == 0 ]] || continue
    sample=$(awk -F, 'NR == 2 { print $1; exit }' "$f")
    [[ -n $sample && -d $W/keep/$sample ]] || continue
    cp -- "$f" "$W/keep/$sample/"
    for x in Function_lost_list deletion_summary duplication_summary; do
        cp -- "$wd/$sample.$x.txt" "$W/keep/$sample/" 2>/dev/null || true
    done
done < <(find "$W/work" -name patientDrugSusceptibilityData.csv -not -path '*/Reports/*')
{
    echo "batch:     $id ($list)"
    echo "repo:      $REPO @ $h"
    echo "nextflow:  exit $rc, $((SECONDS - start)) s, $cpus cpus, ${mem_mb} MB"
    echo "node:      $(hostname)"
    echo "--- ARDaP install"
    cat "$ARDAP/PROVENANCE.txt"
} > "$W/keep/PROVENANCE.txt"
cp -- "$list" "$W/keep/batch.tsv"

mkdir -p "$RAW"
tar -czf "$out.part" -C "$W/keep" .
mv -f "$out.part" "$out"
n_called=$(find "$W/keep" -name patientDrugSusceptibilityData.csv | wc -l)
echo "batch $id: $n_called of $(($(wc -l < "$list") - 1)) genomes with a call table → $out"
