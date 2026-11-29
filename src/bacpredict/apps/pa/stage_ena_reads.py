"""Stage one genome's ENA read pair for ARDaP's read mode (PROJECT_STATE §3.9, the read-vs-assembly concordance).

ARDaP calls every cohort genome from its contigs, through reads it synthesises from them (assembly mode). A
fragmented assembly could fake a gene loss there, so a sample of the genomes we assembled ourselves (``source`` =
shovill) is also run on the reads they were assembled from. This fetches those reads, by the genome manifest's own
URLs, md5s and sizes (``engine.genomes.build_genomes.fetch_paired_fastq``: runs pooled per mate), to
``<out>/<Sample>_{1,2}.fastq.gz``, the names ARDaP's ``--fastq`` glob reads a sample's id from.

    python -m bacpredict.apps.pa.stage_ena_reads --manifest genomes/genome_manifest.csv --sample S --out reads/
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

from bacpredict.engine.genomes.build_genomes import fetch_paired_fastq


def stage(manifest: Path, sample: str, out: Path) -> tuple[Path, Path]:
    """Download ``sample``'s reads into ``out`` as ``<sample>_1.fastq.gz`` and ``<sample>_2.fastq.gz``."""
    m = pd.read_csv(manifest, dtype=str, usecols=["Sample", "fastq_urls", "fastq_bytes", "fastq_md5"])
    row = m.loc[m["Sample"].eq(sample)]
    if len(row) != 1:
        raise ValueError(f"{manifest}: {len(row)} rows for {sample}, expected 1")
    work = out / f".download_{sample}"
    work.mkdir(parents=True)
    pooled = fetch_paired_fastq(row.iloc[0], work)
    dest = (out / f"{sample}_1.fastq.gz", out / f"{sample}_2.fastq.gz")
    for mate, d in zip(("R1", "R2"), dest, strict=True):
        shutil.move(pooled[mate], d)
    shutil.rmtree(work)
    return dest


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path, required=True, help="genome_manifest.csv (fastq_urls/_bytes/_md5)")
    ap.add_argument("--sample", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    r1, r2 = stage(a.manifest, a.sample, a.out)
    print(f"{a.sample}: {r1.stat().st_size + r2.stat().st_size} bytes → {r1.parent}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
