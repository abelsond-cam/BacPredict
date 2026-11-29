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
# A batch row is an assembly (kind=assembly, path1 = contigs, gzipped or not), a read pair on disk (kind=reads,
# path1/path2 = FASTQ R1/R2), or a read pair fetched from ENA onto the node (kind=ena, path1 = the genome manifest
# holding the sample's fastq URLs, md5s and sizes: apps/pa/stage_ena_reads.py, with the checkout's .venv python).
# ARDaP's assembly mode synthesises 30× 2×150 bp reads from the contigs (art_illumina) and runs them through the same
# alignment → GATK → catalogue queries as real reads.
#
# What is kept, per genome, in raw/batch_<NNNN>.tar.gz under <Sample>/:
#   <Sample>.AbR_output.final.txt              every catalogue hit (gene|variant|...|drug tags|weights)
#   <Sample>_resfinder.txt                     ResFinder's phenotype table
#   patientDrugSusceptibilityData.csv          ARDaP's own per-drug call (ID,Class,Drug,Status,Level,Details) — it is
#                                              no declared output of VariantCalling, so that process runs with
#                                              scratch=false and the file is read from its work directory
#   <Sample>.{Function_lost_list,deletion_summary,duplication_summary}.txt   the gene-loss / coverage evidence
# plus trace.txt (Nextflow: per process wall, CPU, peak RSS), nextflow.log and PROVENANCE.txt for the batch, and
# _failed/: the stderr tail of every process attempt that did not succeed. BAMs and VCFs are not kept (~300 MB a
# genome); they are re-derivable from the install and the contigs.
#
# A genome's outputs are harvested only from the VariantCalling attempt Nextflow's trace marks COMPLETED, and only if
# its PASS and snpEff-annotated VCFs each have a #CHROM header: ARDaP's VariantCalling.sh has no `set -e`, so a failed
# GATK filter or snpEff step leaves empty VCFs and an all-Sensitive call table behind exit 0.
# The batch is done — raw/batch_<NNNN>.tar.gz, exit 0 — only when Nextflow exited 0 and every listed genome was
# harvested. Otherwise the same contents go to raw/batch_<NNNN>.incomplete.tgz and the task exits 7: submit re-queues
# the batch, and after inspecting it, renaming the .incomplete.tgz to .tar.gz accepts it (check then lists the
# genomes it lacks).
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
cpus=${SLURM_CPUS_PER_TASK:-$(nproc)}
mem_mb=${SLURM_MEM_PER_NODE:-32768}
# ARDaP's alignment and GATK processes take 4 cpus and 4 GB × attempt (16 GB at the 4th): below this a retry can ask
# the local executor for more than it has
(( cpus >= 4 && mem_mb - 6144 >= 16384 )) || { echo "cpus=$cpus mem=${mem_mb} MB: need >= 4 cpus, >= 22 GB"; exit 4; }

# stage inputs: an assembly decompressed to assemblies/<Sample>.fasta (ARDaP's id is the file's base name), a read
# pair to reads/<Sample>_{1,2}.fastq.gz (copied, not linked: the container sees $W, not every RDS path). A genome
# that cannot be staged is left out — the batch then ends incomplete — rather than blocking the rest of it.
n_asm=0 n_reads=0
while IFS=$'\t' read -r sample kind p1 p2; do
    case $kind in
        assembly) if zcat -f -- "$p1" > "$W/assemblies/$sample.fasta"; then n_asm=$((n_asm + 1))
                  else echo "batch $id: could not stage $sample ($p1)"; rm -f "$W/assemblies/$sample.fasta"; fi ;;
        reads) if cp -- "$p1" "$W/reads/${sample}_1.fastq.gz" && cp -- "$p2" "$W/reads/${sample}_2.fastq.gz"; then
                   n_reads=$((n_reads + 1))
               else echo "batch $id: could not stage $sample ($p1, $p2)"; rm -f "$W/reads/${sample}"_[12].fastq.gz; fi ;;
        # (run from $REPO/src, so `-m` imports this checkout's package before the venv's editable one; not -I,
        # which would drop that path)
        ena) if (cd "$REPO/src" && "$REPO/.venv/bin/python" -m bacpredict.apps.pa.stage_ena_reads \
                    --manifest "$p1" --sample "$sample" --out "$W/reads"); then n_reads=$((n_reads + 1))
             else echo "batch $id: could not fetch $sample's reads"
                  rm -rf "$W/reads/${sample}"_[12].fastq.gz "$W/reads/.download_$sample"; fi ;;
        *) echo "batch $id: unknown kind '$kind' for $sample"; exit 4 ;;
    esac
done < <(tail -n +2 "$list")
(( n_asm + n_reads > 0 )) || { echo "batch $id: nothing could be staged"; exit 6; }

# Java (GATK, Picard, snpEff) ignores TMPDIR and writes to java.io.tmpdir=/tmp, the node's own /tmp; Python in the
# container would write .pyc files into the install. Nextflow starts each process with an empty environment, so both
# settings are passed through by name.
export JAVA_TOOL_OPTIONS="-Djava.io.tmpdir=$W/tmp" PYTHONDONTWRITEBYTECODE=1 NXF_DISABLE_CHECK_LATEST=true
cat > "$W/batch.config" <<EOF
// the batch's own settings over ARDaP's nextflow.config (nothing in the install is edited)
executor {
    name   = 'local'
    cpus   = $cpus
    memory = '$((mem_mb - 6144)) MB'   // ~6 GB left to the Nextflow head and the shell
}
cleanup = false                         // the work tree is node-local and removed with \$W; harvested first
singularity {
    envWhitelist = 'JAVA_TOOL_OPTIONS,PYTHONDONTWRITEBYTECODE'
}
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
    -ansi-log false -c "$W/batch.config" -w "$W/work" -with-trace "$W/keep/trace.txt" "${args[@]}"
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
# VariantCalling's work directory for each genome holds its call table and the gene-loss evidence. Only from the
# attempt the trace marks COMPLETED (ARDaP retries a failed process up to three times; a failed attempt's directory
# stays, and one that exited 0 without its declared outputs is failed too) whose VCFs are not empty.
trace_hashes() {  # the trace's hash ("ab/cdef12") of every row whose process name starts with $1 and status is $2
    awk -F'\t' -v proc="$1" -v want="$2" 'NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; next }
        index($col["name"], proc) == 1 && $col["status"] == want { print $col["hash"] }' "$W/keep/trace.txt"
}
completed=$(trace_hashes VariantCalling COMPLETED 2>/dev/null || true)
n_empty_vcf=0
while IFS= read -r f; do
    wd=$(dirname "$f")
    rel=${wd#"$W/work/"}
    grep -qxF -- "${rel:0:9}" <<<"$completed" || continue
    sample=$(awk -F, 'NR == 2 { print $1; exit }' "$f")
    [[ -n $sample && -d $W/keep/$sample ]] || continue
    ok=1
    for v in PASS.snps PASS.indels PASS.snps.annotated PASS.indels.annotated; do
        grep -q '^#CHROM' "$wd/$sample.$v.vcf" 2>/dev/null || ok=0
    done
    if (( ! ok )); then
        echo "batch $id: $sample's VariantCalling exited 0 with an empty VCF: not harvested"
        n_empty_vcf=$((n_empty_vcf + 1)); mkdir -p "$W/keep/_failed"
        tail -n 200 "$wd/.command.err" > "$W/keep/_failed/VariantCalling_${sample}_empty_vcf.err" 2>/dev/null || true
        continue
    fi
    cp -- "$f" "$W/keep/$sample/"
    for x in Function_lost_list deletion_summary duplication_summary; do
        cp -- "$wd/$sample.$x.txt" "$W/keep/$sample/" 2>/dev/null || true
    done
done < <(find "$W/work" -name patientDrugSusceptibilityData.csv -not -path '*/Reports/*')
# every attempt that did not succeed: the tail of its stderr, named by process and work-dir hash
while IFS= read -r ec; do
    wd=$(dirname "$ec")
    [[ $(cat "$ec") == 0 ]] && continue
    mkdir -p "$W/keep/_failed"
    name=$(grep -m1 -oE '^# NEXTFLOW TASK: .*' "$wd/.command.run" 2>/dev/null | cut -c18- | tr -c 'A-Za-z0-9_.\n-' _)
    tail -n 200 "$wd/.command.err" > "$W/keep/_failed/${name:-task}_$(basename "$wd").err" 2>/dev/null || true
done < <(find "$W/work" -name .exitcode)
{
    echo "batch:     $id ($list)"
    echo "repo:      $REPO @ $h"
    echo "nextflow:  exit $rc, $((SECONDS - start)) s, $cpus cpus, ${mem_mb} MB"
    echo "java tmp:  $(grep -l 'Picked up JAVA_TOOL_OPTIONS' "$W"/work/*/*/.command.err 2>/dev/null | wc -l) process(es) took $W/tmp"
    echo "node:      $(hostname)"
    echo "--- ARDaP install"
    cat "$ARDAP/PROVENANCE.txt"
} > "$W/keep/PROVENANCE.txt"
cp -- "$list" "$W/keep/batch.tsv"

n_listed=$(($(wc -l < "$list") - 1))
n_called=$(find "$W/keep" -name patientDrugSusceptibilityData.csv | wc -l)
mkdir -p "$RAW"
if (( rc == 0 && n_called == n_listed )); then dest=$out; else dest=$RAW/batch_$id.incomplete.tgz; fi
tar -czf "$dest.part" -C "$W/keep" .
mv -f "$dest.part" "$dest"
[[ $dest == "$out" ]] && rm -f "$RAW/batch_$id.incomplete.tgz"
echo "batch $id: $n_called of $n_listed genomes with a call table ($n_empty_vcf with empty VCFs), nextflow exit $rc → $dest"
[[ $dest == "$out" ]] || exit 7
