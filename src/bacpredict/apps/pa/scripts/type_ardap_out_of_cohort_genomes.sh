#!/usr/bin/env bash
# MLST-type the ARDaP-seen P. aeruginosa BioSamples our AST cohort does NOT hold.
#
# ardap_st_strata.py can only see ARDaP's reach through cohort genomes, so the ST set it calls "ARDaP-seen" is a
# LOWER bound and its `clean` list — the STs we prefer into the ST-disjoint holdout — is an UPPER bound: an ST can
# look clean here while one of ARDaP's own isolates carries it. 722 of the 2,038 BioSamples ARDaP's studies name are
# outside our cohort and therefore have no ST (ardap_seen_samples.csv, in_cohort=False). Typing them closes the gap,
# and the holdout has to be drawn on the closed list because --prefer-holdout-sts acts at draw time: a preferred ST
# that turns out dirty cannot be swapped out afterwards without re-splitting and retraining (David, 2026-11-30).
#
# The genomes are typed, not built: Prodigal runs because build_genomes always runs it, but nothing downstream reads
# its GFFs. They are NOT cohort genomes, so contigs and GFFs go to their own store, never the shared one.
#
#   bash src/bacpredict/apps/pa/scripts/type_ardap_out_of_cohort_genomes.sh cohort   # the 722 -> cohort.csv
#   bash src/bacpredict/apps/pa/scripts/type_ardap_out_of_cohort_genomes.sh plan     # genome_manifest.csv (ENA, ~2 min)
#   bash src/bacpredict/apps/pa/scripts/type_ardap_out_of_cohort_genomes.sh smoke    # 2 genomes per source
#   bash src/bacpredict/apps/pa/scripts/type_ardap_out_of_cohort_genomes.sh submit [download|shovill]
#   bash src/bacpredict/apps/pa/scripts/type_ardap_out_of_cohort_genomes.sh status
#   bash src/bacpredict/apps/pa/scripts/type_ardap_out_of_cohort_genomes.sh collate  # -> ardap_out_of_cohort_sts.tsv
#
# ARRAY_REPO=<detached worktree> pins the code the array runs, as the cohort builds do.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }

REPO=$(git -C "$(cd "$(dirname "$0")" && pwd)" rev-parse --show-toplevel)
ARRAY_REPO=${ARRAY_REPO:-$REPO}
ARRAY=$REPO/src/bacpredict/engine/genomes/scripts/build_genomes_array.sh

A=$ROOT/processed/paeruginosa_cabbage_v2/ardap
SEEN=$A/ardap_seen/ardap_seen_samples.csv
T=$A/ardap_out_of_cohort                 # this run's own tables
STORE=$ROOT/raw/ardap_out_of_cohort      # its own contigs/ + prodigal/ — never the shared cohort store
M=$T/genome_manifest.csv
ATB_INDEX=$ROOT/raw/allthebacteria/assemblies_list_20261115
GENOME_SIZE=6.6e6
MIN_DEPTH=10
SCHEME=paeruginosa
cd "$REPO"
mkdir -p "$T" "$STORE"
# --no-sync: a detached worktree cannot resolve the relative editable deps, and must not re-solve the
# shared venv anyway (other agents run against it)
PY="uv run --no-sync python"

submit() {  # sbatch, then print the resource line the global rules require, read back from SLURM
    local id job; id=$(sbatch --parsable "$@"); id=${id%%;*}
    job=$(scontrol show job "$id")
    echo "JOB $id $(grep -m1 -oE 'JobName=[^ ]+' <<<"$job") | CPU | $(grep -m1 -oE 'ReqTRES=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'TimeLimit=[^ ]+' <<<"$job") | $(grep -m1 -oE 'Partition=[^ ]+' <<<"$job")"
}
chunks() { $PY -m bacpredict.engine.genomes.build_genomes --manifest "$M" --sources "$1" --chunk-size "$2" --count-chunks; }
tools_bin() { echo "$(cd "$REPO/src/bacpredict/engine/genomes" && pixi run -- printenv CONDA_PREFIX)/bin"; }
array_sha() { git -C "$ARRAY_REPO" rev-parse HEAD; }

case "${1:-}" in
cohort)
    $PY -I - "$SEEN" "$T/cohort.csv" "$T/gca_versions.tsv" <<'PY'
import json
import pathlib
import re
import subprocess
import sys

import pandas as pd

NCBI = "https://api.ncbi.nlm.nih.gov/datasets/v2alpha/genome/accession/{acc}/dataset_report"


def versioned(accessions: list[str], cache_path) -> dict[str, str]:
    """Unversioned ``GCA_000791105`` -> the accession NCBI actually serves, ``GCA_000791105.1``.

    ARDaP's tables carry a few assembly accessions with no version. plan_genome_sources refuses them
    (the FTP path is built from the versioned accession), and they are exactly the genomes with no ATB
    assembly and no usable reads, so dropping them would silently leave their STs out of the answer.
    curl, not urllib: the uv-managed CPython on CSD3 has no CA bundle.
    """
    cache = pathlib.Path(cache_path)
    known = dict(line.split("\t") for line in cache.read_text().splitlines() if "\t" in line) if cache.exists() \
        else {}
    for acc in accessions:
        if acc in known:
            continue
        out = subprocess.run(["curl", "-sS", "-A", "bacpredict-research-client", "--max-time", "60", "--retry", "3",
                              NCBI.format(acc=acc)], capture_output=True, text=True, check=True).stdout
        reports = json.loads(out).get("reports", []) if out.strip() else []
        known[acc] = reports[0]["accession"] if reports else ""
        print(f"  {acc} -> {known[acc] or 'NOT FOUND at NCBI'}")
    cache.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(known.items())))
    return known

seen = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
out = seen[seen["in_cohort"] != "True"].copy()
# plan_genome_sources' cohort contract: it keys on Sample, keeps n_drugs_labelled > 0, reads assembly_genotype
# (the portal's ERZ — these genomes have none), assembly_phenotype (the GenBank accession --ncbi-fallback uses)
# and species (genome size). reads_accession is the BioSample: ENA's filereport returns every run of a sample.
cohort = pd.DataFrame({
    "Sample": out["Sample"], "species": "Pseudomonas aeruginosa", "sources": "ardap_out_of_cohort",
    "assembly_phenotype": out["assembly"], "reads_accession": out["Sample"], "study": out["bioprojects"],
    "assembly_genotype": "", "genome_route": "assembly", "n_drugs_labelled": 1,
    "ardap_global": out["global"], "ardap_validation": out["validation"],
}).sort_values("Sample")
assert cohort["Sample"].is_unique, "a BioSample is listed twice"

acc = cohort["assembly_phenotype"]
unversioned = sorted({a for a in acc if a.startswith("GCA_") and not re.search(r"\.\d+$", a)})
if unversioned:
    print(f"resolving {len(unversioned)} unversioned GenBank accession(s) at NCBI:")
    resolved = versioned(unversioned, sys.argv[3])
    cohort["assembly_phenotype"] = [resolved.get(a, a) for a in acc]
cohort.to_csv(sys.argv[2], index=False)
print(f"{len(cohort)} out-of-cohort ARDaP BioSamples -> {sys.argv[2]}")
print(f"  with a GenBank assembly: {(cohort.assembly_phenotype != '').sum()}")
print(f"  ARDaP global / validation: {(cohort.ardap_global == 'True').sum()} / "
      f"{(cohort.ardap_validation == 'True').sum()}")
PY
    ;;
plan)
    $PY -m bacpredict.engine.genomes.plan_genome_sources \
        --cohort "$T/cohort.csv" --atb-index "$ATB_INDEX"/*.csv.gz \
        --genome-size "$GENOME_SIZE" --min-depth "$MIN_DEPTH" \
        --fallback-read-platforms DNBSEQ,BGISEQ \
        --ncbi-fallback --ncbi-cache "$T/ncbi_assembly_dirs.tsv" \
        --ena-cache "$T/ena_filereport_cache.tsv" --out "$M"
    # no --prefer-reads: an ATB assembly types as well as a shovill one and costs a download instead of an hour
    $PY -I -c "
import pandas as pd, sys
m = pd.read_csv(sys.argv[1], dtype=str)
print(m.groupby('source').size().to_string())
d = m[m.source.eq('drop')]
print(f'\n{len(d)} will not be typed:'); print(d.groupby('drop_reason').size().to_string() if len(d) else '')" "$M"
    ;;
smoke)
    $PY -I -c "
import pandas as pd, sys
m = pd.read_csv(sys.argv[1], dtype=str)
m[m.source.ne('drop')].groupby('source').head(2).to_csv(sys.argv[2], index=False)" "$M" "$T/genome_manifest_smoke.csv"
    common="MANIFEST=$T/genome_manifest_smoke.csv,OUT_ROOT=$STORE,SHARD_DIR=$T/shards_smoke,MLST_SCHEME=$SCHEME"
    common="$common,GENOME_SIZE=$GENOME_SIZE,TOOLS_BIN=$(tools_bin),REPO=$ARRAY_REPO,EXPECT_SHA=$(array_sha)"
    submit --array=0 --cpus-per-task=6 --time=00:30:00 --job-name=ardap-type-smoke-download \
        --export=ALL,"$common",SOURCES=atb+portal_gff+ncbi_gca,CHUNK=6 "$ARRAY"
    submit --array=0-1 --cpus-per-task=8 --time=03:00:00 --job-name=ardap-type-smoke-shovill \
        --export=ALL,"$common",SOURCES=shovill,CHUNK=1 "$ARRAY"
    ;;
submit)
    common="MANIFEST=$M,OUT_ROOT=$STORE,SHARD_DIR=$T/shards,MLST_SCHEME=$SCHEME"
    common="$common,GENOME_SIZE=$GENOME_SIZE,TOOLS_BIN=$(tools_bin),REPO=$ARRAY_REPO,EXPECT_SHA=$(array_sha)"
    if [[ "${2:-all}" == all || "${2:-}" == download ]]; then
        n=$(chunks atb,portal_gff,ncbi_gca 40)
        submit --array=0-$((n - 1))%20 --cpus-per-task=8 --time=01:00:00 --job-name=ardap-type-download \
            --export=ALL,"$common",SOURCES=atb+portal_gff+ncbi_gca,CHUNK=40 "$ARRAY"
    fi
    if [[ "${2:-all}" == all || "${2:-}" == shovill ]]; then
        n=$(chunks shovill 1)
        [[ $n -gt 0 ]] && submit --array=0-$((n - 1))%30 --cpus-per-task=8 --time=03:00:00 \
            --job-name=ardap-type-shovill --export=ALL,"$common",SOURCES=shovill,CHUNK=1 "$ARRAY"
    fi
    ;;
status)
    $PY -I -c "
import pandas as pd, sys, pathlib
sh = sorted(pathlib.Path(sys.argv[1]).glob('*.tsv'))
m = pd.read_csv(sys.argv[2], dtype=str)
want = int(m.source.ne('drop').sum())
if not sh:
    print(f'no shards yet; {want} genomes to type'); raise SystemExit
d = pd.concat([pd.read_csv(f, sep='\t', dtype=str) for f in sh], ignore_index=True).drop_duplicates('Sample', keep='last')
print(f'{len(sh)} shard file(s), {len(d)} of {want} genomes')
print(d.status.str.split(':').str[0].value_counts().to_string())" "$T/shards" "$M"
    ;;
collate)
    $PY -I - "$T/shards" "$M" "$T/cohort.csv" "$T" <<'PY'
import pathlib
import sys

import pandas as pd

shard_dir, manifest, cohort_csv, out_dir = (pathlib.Path(p) for p in sys.argv[1:5])
shards = sorted(shard_dir.glob("*.tsv"))
if not shards:
    raise SystemExit(f"no shard files in {shard_dir}")
d = pd.concat([pd.read_csv(f, sep="\t", dtype=str) for f in shards], ignore_index=True)
d = d.drop_duplicates("Sample", keep="last")
m = pd.read_csv(manifest, dtype=str)
cohort = pd.read_csv(cohort_csv, dtype=str, keep_default_na=False)

missing = sorted(set(m.loc[m.source.ne("drop"), "Sample"]) - set(d.Sample))
if missing:
    print(f"WARNING: {len(missing)} planned genomes have no shard row: {missing[:5]}")
qc = d.merge(cohort[["Sample", "ardap_global", "ardap_validation"]], on="Sample", how="left")
qc.to_csv(out_dir / "ardap_out_of_cohort_qc.csv", index=False)

ok = qc[qc.status.eq("ok")].copy()
# the SAME keying build_amr_holdout_splits uses: <scheme>:<st>, '-' for either when absent
clean = lambda s: s.fillna("").astype(str).str.strip().replace("", "-")  # noqa: E731
ok["st_key"] = clean(ok["mlst_scheme"]) + ":" + clean(ok["st"])
typed = ok[~ok.st_key.str.endswith(":-")]
g = typed.groupby("st_key").agg(
    n_genomes=("Sample", "size"),
    n_global=("ardap_global", lambda s: int((s == "True").sum())),
    n_validation=("ardap_validation", lambda s: int((s == "True").sum())),
).reset_index().sort_values(["n_genomes", "st_key"], ascending=[False, True])
out = out_dir / "ardap_out_of_cohort_sts.tsv"
out.write_text(
    "# STs of the ARDaP-seen BioSamples our cohort does not hold — written by "
    "type_ardap_out_of_cohort_genomes.sh collate\n"
    "# read by bacpredict.apps.pa.ardap_st_strata --out-of-cohort-sts\n"
    + g.to_csv(sep="\t", index=False, lineterminator="\n"))

planned = int(m.source.ne("drop").sum())
print(f"{len(qc)} shard rows; {len(ok)} built ok of {planned} planned ({len(m) - planned} never planned)")
print(f"{len(typed)} carry an ST, {len(ok) - len(typed)} came back untyped (novel or incomplete)")
print(f"{len(g)} distinct STs -> {out}")
print(f"  global {int(g.n_global.sum())} genomes, validation-only {int(g.n_validation.sum())}")
print(g.head(15).to_string(index=False))
PY
    ;;
*)
    sed -n '2,20p' "$0"; exit 1 ;;
esac
