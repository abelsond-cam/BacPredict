r"""Fetch a cohort's published assemblies to ``<out-dir>/<Sample>.fna.gz``, exactly as ``build_genomes`` names them.

For putting a cohort's contigs on a cluster that does not hold them, when all that is wanted is the assembly
(sketching, or as the input to a later annotation): no gene calling, no typing, no tools environment. The contigs
stage is :mod:`bacpredict.engine.genomes.build_genomes`'s own — the same download and md5 check per source, the
same ``>{Sample}.contig{k:05d} orig=… src=…`` renaming — so a staged file holds the same records as the one that
module wrote elsewhere.

Sources staged: ``atb`` (AllTheBacteria's S3 object), ``ncbi_gca`` (the GenBank ``_genomic.fna.gz``) and
``portal_gff`` (the ``##FASTA`` section of the EBI AMR Portal's annotation). A ``shovill`` genome was assembled
from reads and has no published assembly: it is reported ``not_staged`` and never fetched here.

``--reused`` takes a ``reused_genomes.csv`` (:mod:`bacpredict.engine.genomes.reuse_built_genomes`), whose rows
name a source but carry no URL because another cohort's manifest owns them. Its ``atb`` rows are staged from the
AllTheBacteria URL the sample name fixes, without an md5; its other rows are ``not_staged``.

``--qc`` (a ``genome_qc.csv``) is the integrity check that covers every source: a staged assembly is ``ok`` only
if its contig count and total length equal the ones recorded when that genome was first built. Without it a
genome is ``ok`` once its download verified and parsed.

One row per wanted genome goes to ``--report``: ``Sample, source, status, n_contigs, total_length, seconds``.
``status`` is ``ok``, ``exists`` (already there from the same source, not re-read), ``not_staged:<why>`` or
``fail:<why>`` — a failure is a row, never a gap.

Usage::

    python -m bacpredict.engine.genomes.stage_assemblies --manifest $G/genome_manifest.csv \
        --samples $SPLITS/eligible_acinetobacter.csv --qc $G/genome_qc.csv \
        --out-dir $AMR/raw/contigs --report $G/staged_assemblies.tsv --workers 16
"""

from __future__ import annotations

import argparse
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from bacpredict.engine.genomes.build_genomes import (
    NCBI_CURL_LIMITS,
    assembly_stats,
    contigs_from_portal_gff,
    contigs_source,
    download,
    ncbi_md5,
    read_fasta,
    write_renamed_contigs,
)
from bacpredict.engine.genomes.plan_genome_sources import ATB_URL

STAGED_SOURCES = ("atb", "ncbi_gca", "portal_gff")
REPORT_COLUMNS = ("Sample", "source", "status", "n_contigs", "total_length", "seconds")


def read_plan(manifests: list[Path], reused: list[Path], samples: list[str] | None) -> pd.DataFrame:
    """One row per wanted genome: its source and the URLs that source needs.

    A genome named by two inputs is refused, as is a wanted genome none of them names.
    """
    frames = [pd.read_csv(m, dtype=str, keep_default_na=False) for m in manifests]
    for path in reused:
        d = pd.read_csv(path, dtype=str, keep_default_na=False)[["Sample", "source"]]
        d["atb_url"] = [ATB_URL.format(sample=s) if src == "atb" else ""
                        for s, src in zip(d["Sample"], d["source"], strict=True)]  # fmt: skip
        d["reused"] = "1"
        frames.append(d)
    plan = pd.concat(frames, ignore_index=True).fillna("")
    twice = plan.loc[plan["Sample"].duplicated(), "Sample"]
    if len(twice):
        raise ValueError(f"{len(twice)} genome(s) are named by more than one manifest, e.g. {twice.iloc[:3].tolist()}")
    if samples is not None:
        unknown = sorted(set(samples) - set(plan["Sample"]))
        if unknown:
            raise ValueError(f"{len(unknown)} wanted genome(s) are in no manifest, e.g. {unknown[:3]}")
        plan = plan[plan["Sample"].isin(set(samples))]
    return plan.sort_values("Sample").reset_index(drop=True)


def fetch_records(row: dict, work: Path) -> list[tuple[str, str]]:
    """Download one genome's assembly from its source and parse it (``build_genomes.build_one``'s contigs stage)."""
    source = row["source"]
    if source == "atb":
        dest = work / f"{row['Sample']}.fa.gz"
        download(row["atb_url"], dest, md5=row.get("atb_md5"), nbytes=row.get("atb_bytes"))
        return read_fasta(dest)
    if source == "ncbi_gca":
        dest, md5s = work / "genomic.fna.gz", work / "md5checksums.txt"
        download(row["ncbi_md5_url"], md5s, curl_opts=NCBI_CURL_LIMITS)
        download(row["ncbi_url"], dest, md5=ncbi_md5(md5s, row["ncbi_url"]), curl_opts=NCBI_CURL_LIMITS)
        return read_fasta(dest)
    if source == "portal_gff":
        dest = work / "annotations.gff.gz"
        download(row["portal_url"], dest)
        return contigs_from_portal_gff(dest)
    raise ValueError(f"source {source!r} is not staged")


def stage_one(job: tuple[dict, str, dict | None]) -> dict:
    """Stage one genome; never raises — a failure becomes its status."""
    row, out_dir, expected = job
    t0, sample, source = time.time(), row["Sample"], row["source"]
    res = dict.fromkeys(REPORT_COLUMNS)
    res.update(Sample=sample, source=source)
    out = Path(out_dir) / f"{sample}.fna.gz"
    url = {"atb": "atb_url", "ncbi_gca": "ncbi_url", "portal_gff": "portal_url"}.get(source)
    if url is None:
        res["status"] = f"not_staged:{source} has no published assembly"
    elif not row.get(url):
        res["status"] = f"not_staged:no {url} (the manifest that owns this genome is not here)"
    elif out.exists() and contigs_source(out) == source:
        res["status"] = "exists"
    else:
        try:
            with tempfile.TemporaryDirectory(prefix=f"{sample}_") as work:
                records = fetch_records(row, Path(work))
            if not records:
                raise ValueError("the assembly has no sequences")
            stats = assembly_stats(records)
            res.update(n_contigs=stats["n_contigs"], total_length=stats["total_length"])
            if expected is not None and (stats["n_contigs"], stats["total_length"]) != (
                expected["n_contigs"], expected["total_length"]
            ):  # fmt: skip
                raise ValueError(f"not the assembly first built: {stats['n_contigs']} contigs / "
                                 f"{stats['total_length']} bp, recorded {expected['n_contigs']} / "
                                 f"{expected['total_length']}")  # fmt: skip
            write_renamed_contigs(records, sample, out, source)
            res["status"] = "ok"
        except Exception as e:  # noqa: BLE001 — one genome's failure must not end the pool; it is reported
            res["status"] = f"fail:{type(e).__name__}: {str(e)[:200]}"
    res["seconds"] = round(time.time() - t0, 1)
    return res


def expected_stats(qc: Path | None) -> dict[str, dict]:
    """``Sample -> {n_contigs, total_length}`` from a ``genome_qc.csv``, for the genomes it has both for."""
    if qc is None:
        return {}
    d = pd.read_csv(qc, usecols=["Sample", "n_contigs", "total_length"], dtype=str, keep_default_na=False)
    d = d[d["n_contigs"].str.len().gt(0) & d["total_length"].str.len().gt(0)]
    return {s: {"n_contigs": int(float(n)), "total_length": int(float(t))}
            for s, n, t in zip(d["Sample"], d["n_contigs"], d["total_length"], strict=True)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    """Stage every wanted genome and write the report; exit 1 if any failed."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", action="append", default=[], type=Path, help="a genome_manifest.csv")
    ap.add_argument("--reused", action="append", default=[], type=Path, help="a reused_genomes.csv")
    ap.add_argument("--samples", type=Path, default=None, help="CSV with a Sample column: stage only these")
    ap.add_argument("--sources", default=",".join(STAGED_SOURCES), help="stage only these sources")
    ap.add_argument("--qc", type=Path, default=None, help="genome_qc.csv: the contig count and length to match")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if not args.manifest and not args.reused:
        ap.error("give at least one --manifest or --reused")

    wanted = None if args.samples is None else pd.read_csv(args.samples, dtype=str)["Sample"].tolist()
    plan = read_plan(args.manifest, args.reused, wanted)
    sources = set(args.sources.split(","))
    expected = expected_stats(args.qc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = plan.to_dict("records")
    todo = [r for r in rows if r["source"] in sources]
    print(f"{len(rows)} wanted genomes, by source {plan['source'].value_counts().to_dict()}; "
          f"staging sources {sorted(sources)}: {len(todo)}", flush=True)  # fmt: skip
    jobs = [(r, str(args.out_dir), expected.get(r["Sample"])) for r in todo]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        done = list(pool.map(stage_one, jobs, chunksize=4))
    done += [{**dict.fromkeys(REPORT_COLUMNS), "Sample": r["Sample"], "source": r["source"],
              "status": f"not_staged:source {r['source']} not asked for"} for r in rows if r["source"] not in sources]  # fmt: skip
    report = pd.DataFrame(done, columns=list(REPORT_COLUMNS)).sort_values("Sample")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.report, sep="\t", index=False)
    kind = report["status"].str.split(":").str[0]
    print(pd.crosstab(report["source"], kind).to_string(), flush=True)
    failed = report[kind == "fail"]
    if len(failed):
        print(failed["status"].str.slice(0, 90).value_counts().head(10).to_string(), flush=True)
    print(f"-> {args.report}")
    return 1 if len(failed) else 0


if __name__ == "__main__":
    raise SystemExit(main())
