"""CARD's Resistance Gene Identifier (RGI) over a genome cohort: one run per genome, then one calls table.

This is the catalogue that the CARD ceiling (:mod:`bacpredict.engine.ref_catalogues.card_rgi_ceiling`) one-hot
encodes, for an organism with no Kleborate. It is CARD's own tool on the genome's contigs, so it does not depend on
the annotation: RGI calls genes itself (Prodigal, inside RGI) and aligns them to CARD.

RGI is run with its defaults except the input type: ``--input_type contig``, BLAST, Perfect and Strict hits only
(no ``--include_loose``, no ``--include_nudge``). Its model types matter downstream:

- **protein homolog** — the gene is present (acquired or intrinsic; RGI does not say which);
- **protein variant** and **protein overexpression** — a chromosomal gene carrying a CARD-curated resistance
  mutation (``SNPs_in_Best_Hit_ARO``), e.g. *gyrA* T83I, or *nalC*/*nalD*/*mexR* mutations that derepress efflux;
- **rRNA gene variant** — the same, for rRNA.

Subcommands:

``run``
    One genome. Decompresses the contigs to a node-local work directory, runs ``rgi main`` there against a copy of
    the loaded CARD ``localDB``, and writes ``<Sample>.rgi.txt.gz`` (RGI's tab-separated report) and
    ``<Sample>.rgi.run.json`` (contigs md5, CARD and RGI versions, flags, hit count, seconds). A genome whose
    ``run.json`` already records the same contigs, CARD release, RGI version and flags is skipped.
``collate``
    Every cohort genome must have a current run; any that does not is listed in ``problems.csv`` and the command
    exits 1 without writing a table. Otherwise it writes ``rgi_calls.parquet`` (one row per hit, ``Sample``
    first), ``rgi_genomes.csv`` (one row per genome, including genomes with no hit) and ``manifest.json``.

A genome with no hit is a valid result, which is why ``rgi_genomes.csv`` exists: the ceiling refuses any genome
absent from it rather than reading absence from the calls table as "carries no determinant".
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# RGI's defaults except the input type: BLAST, Perfect + Strict only (no loose, no nudge). Part of every run's
# fingerprint, so changing them re-runs every genome.
RGI_FLAGS: tuple[str, ...] = ("--input_type", "contig", "--alignment_tool", "BLAST", "--clean")

# RGI's report columns kept in the collated table. The sequences (Predicted_DNA, Predicted_Protein,
# CARD_Protein_Sequence) stay in the per-genome reports, which are kept.
KEEP_COLUMNS: tuple[str, ...] = (
    "ORF_ID", "Contig", "Start", "Stop", "Orientation", "Cut_Off", "Pass_Bitscore", "Best_Hit_Bitscore",
    "Best_Hit_ARO", "Best_Identities", "ARO", "Model_type", "SNPs_in_Best_Hit_ARO", "Other_SNPs", "Drug Class",
    "Resistance Mechanism", "AMR Gene Family", "Percentage Length of Reference Sequence", "Model_ID", "Nudged",
    "Note", "Antibiotic",
)
_FLOAT_COLUMNS = ("Best_Identities", "Percentage Length of Reference Sequence", "Best_Hit_Bitscore", "Pass_Bitscore")
CARD_VERSION_FILE = "card_version.txt"


def md5(path: Path) -> str:
    """md5 of a file's bytes, as ``engine.genomes`` computes ``contigs_md5`` (so the two compare)."""
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache
def card_version(db: Path) -> str:
    """The CARD release loaded into ``db/localDB``, as recorded by the setup stage in ``db/card_version.txt``."""
    f = Path(db) / CARD_VERSION_FILE
    if not f.is_file():
        raise FileNotFoundError(f"{f} missing: the setup stage writes the loaded CARD release there")
    return f.read_text().strip()


@lru_cache
def rgi_version(rgi_bin: Path) -> str:
    """The installed RGI's version, from the env's ``conda-meta`` record.

    Not ``rgi main --version``: RGI's import from an env on Lustre takes ~2 min cold (~12 s warm), measured on CSD3.
    """
    recs = sorted((Path(rgi_bin).parent / "conda-meta").glob("rgi-[0-9]*.json"))
    if len(recs) != 1:
        raise FileNotFoundError(f"expected one rgi conda-meta record beside {rgi_bin}, found {len(recs)}")
    return json.loads(recs[0].read_text())["version"]


def _paths(out_dir: Path, sample: str) -> tuple[Path, Path]:
    return Path(out_dir) / f"{sample}.rgi.txt.gz", Path(out_dir) / f"{sample}.rgi.run.json"


def _fingerprint(contigs_md5: str, card: str, rgi: str) -> dict:
    return {"contigs_md5": contigs_md5, "card_version": card, "rgi_version": rgi, "flags": list(RGI_FLAGS)}


def is_current(run_json: Path, report: Path, fingerprint: dict) -> bool:
    """True if ``run_json`` exists, its report exists, and it records exactly ``fingerprint``."""
    if not (run_json.is_file() and report.is_file()):
        return False
    rec = json.loads(run_json.read_text())
    return all(rec.get(k) == v for k, v in fingerprint.items())


def run_one(sample: str, contigs: Path, *, out_dir: Path, rgi_bin: Path, db: Path, threads: int, tmp_dir: Path,
            skip_existing: bool = True) -> str:
    """RGI on one genome's contigs → ``<Sample>.rgi.txt.gz`` + ``<Sample>.rgi.run.json``. Returns the outcome."""
    t_start = time.monotonic()
    contigs, out_dir, tmp_dir = Path(contigs), Path(out_dir), Path(tmp_dir)
    report, run_json = _paths(out_dir, sample)
    fp = _fingerprint(md5(contigs), card_version(db), rgi_version(rgi_bin))
    if skip_existing and is_current(run_json, report, fp):
        logger.info("%s: current run exists, skipped", sample)
        return "skipped"

    # RGI's --local reads ./localDB, so it runs in a work directory holding a private copy of the loaded database
    # (copied once per work directory). Concurrent tasks never share one, so none can race to rebuild its BLAST db.
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_db = tmp_dir / "localDB"
    if not local_db.is_dir():
        shutil.copytree(Path(db) / "localDB", local_db)
    fna = tmp_dir / f"{sample}.fna"
    with gzip.open(contigs, "rb") as src, open(fna, "wb") as dst:
        shutil.copyfileobj(src, dst)

    t0 = time.monotonic()
    cmd = [str(Path(rgi_bin) / "rgi"), "main", "--input_sequence", str(fna), "--output_file", str(tmp_dir / sample),
           *RGI_FLAGS, "-n", str(threads), "--local"]
    # RGI finds makeblastdb, blastp, diamond and prodigal on PATH, so its env's bin/ goes first
    env = {**os.environ, "PATH": f"{rgi_bin}{os.pathsep}{os.environ.get('PATH', '')}"}
    proc = subprocess.run(cmd, cwd=tmp_dir, capture_output=True, text=True, env=env)
    seconds = time.monotonic() - t0
    txt = tmp_dir / f"{sample}.txt"
    if proc.returncode != 0 or not txt.is_file():
        sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
        raise RuntimeError(f"{sample}: rgi main exited {proc.returncode}" + ("" if txt.is_file() else ", no report"))
    n_hits = sum(1 for _ in open(txt)) - 1

    out_dir.mkdir(parents=True, exist_ok=True)
    part = report.with_suffix(".gz.part")
    with open(txt, "rb") as src, gzip.open(part, "wb") as dst:
        shutil.copyfileobj(src, dst)
    part.replace(report)
    rec = {"sample": sample, "contigs": str(contigs), **fp, "n_hits": n_hits, "seconds": round(seconds, 1),
           "threads": threads, "finished": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    run_json.write_text(json.dumps(rec, indent=1) + "\n")
    for f in tmp_dir.glob(f"{sample}*"):
        f.unlink()
    logger.info("%s: %d hits; rgi %.0f s, preparation %.0f s, total %.0f s", sample, n_hits, seconds,
                t0 - t_start, time.monotonic() - t_start)
    return "ran"


def run_roster(roster: Path, start: int, count: int, **kw) -> int:
    """:func:`run_one` on rows ``[start, start + count)`` of a ``Sample<TAB>contigs`` roster. Returns the exit status.

    One process per array task, so the Python start-up and the version lookups are paid once per task, not per
    genome. A genome that fails is logged and counted; the rest still run. An empty slice is an error (the array
    range does not match the roster).
    """
    rows = pd.read_csv(roster, sep="\t", header=None, names=["Sample", "contigs"], dtype=str)
    rows = rows.iloc[start:start + count]
    if rows.empty:
        logger.error("no roster rows at start=%d count=%d: the array range does not match the roster", start, count)
        return 4
    failed = []
    for s, c in zip(rows["Sample"], rows["contigs"], strict=True):
        try:
            run_one(s, Path(c), **kw)
        except Exception:  # one genome's failure must not stop the task's other genomes
            logger.exception("FAIL %s", s)
            failed.append(s)
    logger.info("task done: %d genomes, %d failed %s", len(rows), len(failed), failed)
    return 1 if failed else 0


def read_report(report: Path) -> pd.DataFrame:
    """One RGI ``.txt(.gz)`` report → the :data:`KEEP_COLUMNS` frame (strings, floats where numeric)."""
    with gzip.open(report, "rt") if str(report).endswith(".gz") else open(report) as fh:
        df = pd.read_csv(io.StringIO(fh.read()), sep="\t", dtype=str, keep_default_na=False)
    missing = [c for c in KEEP_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{report}: RGI report lacks column(s) {missing}")
    df = df[list(KEEP_COLUMNS)].copy()
    for c in _FLOAT_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _collate_one(args: tuple[str, str, Path, dict]) -> tuple[str, str | None, pd.DataFrame | None, dict | None]:
    """(sample, problem or None, hits, run record) for one cohort genome."""
    sample, contigs_md5, rgi_dir, expect = args
    report, run_json = _paths(rgi_dir, sample)
    if not run_json.is_file() or not report.is_file():
        return sample, "no run", None, None
    rec = json.loads(run_json.read_text())
    want = {"contigs_md5": contigs_md5, **expect}
    stale = [k for k, v in want.items() if rec.get(k) != v]
    if stale:
        return sample, "stale: " + ",".join(stale), None, rec
    hits = read_report(report)
    if len(hits) != rec.get("n_hits"):
        return sample, f"report has {len(hits)} rows, run.json says {rec.get('n_hits')}", None, rec
    hits.insert(0, "Sample", sample)
    return sample, None, hits, rec


def collate(cohort: Path, rgi_dir: Path, db: Path, rgi_bin: Path, out_dir: Path, workers: int = 16) -> int:
    """Check every cohort genome has a current run, then write the calls table. Returns the exit status."""
    c = pd.read_csv(cohort, dtype={"Sample": str}, usecols=["Sample", "contigs_md5"])
    if not c["Sample"].is_unique:
        raise ValueError(f"{cohort}: repeated Sample")
    expect = {"card_version": card_version(db), "rgi_version": rgi_version(rgi_bin), "flags": list(RGI_FLAGS)}
    jobs = [(s, m, Path(rgi_dir), expect) for s, m in zip(c["Sample"], c["contigs_md5"], strict=True)]
    with Pool(workers) as pool:
        results = pool.map(_collate_one, jobs, chunksize=64)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    problems = [{"Sample": s, "problem": p} for s, p, _, _ in results if p is not None]
    if problems:
        pd.DataFrame(problems).to_csv(out_dir / "problems.csv", index=False)
        logger.error("%d of %d cohort genomes lack a current RGI run — see %s/problems.csv (no table written)",
                     len(problems), len(c), out_dir)
        return 1
    (out_dir / "problems.csv").unlink(missing_ok=True)
    calls = pd.concat([h for _, _, h, _ in results], ignore_index=True)
    genomes = pd.DataFrame([{"Sample": s, "n_hits": r["n_hits"], "seconds": r["seconds"]}
                            for s, _, _, r in results])
    calls.to_parquet(out_dir / "rgi_calls.parquet", index=False)
    genomes.to_csv(out_dir / "rgi_genomes.csv", index=False)
    manifest = {
        "cohort": str(cohort), "cohort_md5": md5(Path(cohort)), "rgi_dir": str(rgi_dir), **expect,
        "n_genomes": len(genomes), "n_genomes_with_hits": int((genomes["n_hits"] > 0).sum()), "n_hits": len(calls),
        "rgi_calls_md5": md5(out_dir / "rgi_calls.parquet"),
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    logger.info("collated %d genomes, %d hits → %s", len(genomes), len(calls), out_dir)
    return 0


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="RGI on one genome")
    r.add_argument("--sample", required=True)
    r.add_argument("--contigs", type=Path, required=True)
    r.add_argument("--out-dir", type=Path, required=True)
    r.add_argument("--rgi-bin", type=Path, required=True, help="bin/ of the engine/ref_catalogues pixi env")
    r.add_argument("--db", type=Path, required=True, help="dir holding localDB/ (rgi load --local) + card_version.txt")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--tmp-dir", type=Path, required=True)
    r.add_argument("--no-skip-existing", action="store_true")
    rr = sub.add_parser("run-roster", help="RGI on rows [start, start+count) of a roster, in one process")
    rr.add_argument("--roster", type=Path, required=True, help="TSV, no header: Sample<TAB>contigs")
    rr.add_argument("--start", type=int, required=True, help="0-based first row")
    rr.add_argument("--count", type=int, required=True)
    for arg in ("--out-dir", "--rgi-bin", "--db", "--tmp-dir"):
        rr.add_argument(arg, type=Path, required=True)
    rr.add_argument("--threads", type=int, default=8)
    c = sub.add_parser("collate", help="check every cohort genome has a current run, then write the calls table")
    c.add_argument("--cohort", type=Path, required=True, help="CSV with Sample, contigs_md5 (bakta_annotation.csv)")
    c.add_argument("--rgi-dir", type=Path, required=True)
    c.add_argument("--db", type=Path, required=True)
    c.add_argument("--rgi-bin", type=Path, required=True)
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--workers", type=int, default=16)
    a = p.parse_args(argv)
    if a.cmd == "run":
        run_one(a.sample, a.contigs, out_dir=a.out_dir, rgi_bin=a.rgi_bin, db=a.db, threads=a.threads,
                tmp_dir=a.tmp_dir, skip_existing=not a.no_skip_existing)
    elif a.cmd == "run-roster":
        sys.exit(run_roster(a.roster, a.start, a.count, out_dir=a.out_dir, rgi_bin=a.rgi_bin, db=a.db,
                            threads=a.threads, tmp_dir=a.tmp_dir))
    else:
        sys.exit(collate(a.cohort, a.rgi_dir, a.db, a.rgi_bin, a.out_dir, a.workers))


if __name__ == "__main__":
    main()
