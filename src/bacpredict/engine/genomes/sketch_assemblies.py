r"""Core and accessory distances between every pair of a cohort's assemblies, from pp-sketchlib.

The assemblies come from one of two places. ``--gff-dir``: each genome's Bakta GFF3, whose ``##FASTA`` section
holds the contigs (:func:`bacpredict.engine.genomes.bakta.gff3_fasta`), written to a job-local work directory.
``--contigs-dir``: ``<Sample>.fna.gz`` as :mod:`bacpredict.engine.genomes.build_genomes` and
:mod:`bacpredict.engine.genomes.stage_assemblies` write them, read by sketchlib where they are. They are sketched
and compared all-against-all. pp-sketchlib fits log Jaccard index against k: core distance = 1 − exp(slope),
accessory = 1 − exp(intercept) (Lees et al. 2019, PopPUNK). A pair it cannot fit gets (1, 1); their count is
reported.

Settings are PopPUNK's except the sketch size: k = 15, 19, 23, 27, 31; random matches corrected
(``add random`` then ``--adj-random``, as PopPUNK does); sketch size 100,000 rather than 10,000, so that pairs
a few tens of SNPs apart are told apart instead of tying at zero.

Output, in ``--out``:

* ``sketchlib_dists.npz`` — ``samples`` (the order of both arrays), ``core`` and ``accessory`` as float32
  condensed vectors in ``scipy.spatial.distance.pdist`` order;
* ``sketchlib_summary.json`` — counts, settings and the tool version.

The cohort is every genome with a clean call in any of ``--split-dir``'s split tables for ``--species``
(:func:`bacpredict.engine.splits.nearest_neighbour_call_concordance.cohort_samples`). A cohort genome with no
assembly file is an error, unless ``--allow-missing``: the rest are then sketched and the missing ones are
written to ``missing_samples.txt`` and counted in the summary. Whatever reads the distances must then say what
it does with a genome that has none.

Example
-------
::

    python -m bacpredict.engine.genomes.sketch_assemblies --split-dir $SPLITS --species paeruginosa \
        --gff-dir $AMR/raw/bakta --sketchlib-bin $ENV/bin --work-dir $TMPDIR/sketch --out $OUT --cpus 32
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bacpredict.engine.genomes.bakta import gff3_fasta
from bacpredict.engine.splits.nearest_neighbour_call_concordance import cohort_samples

#: Sketch settings (module docstring says why).
KMERS = "15,31,4"
SKETCH_SIZE = 100_000


def write_assembly(gff: Path, fasta: Path) -> int:
    """Write the contigs in ``gff``'s ``##FASTA`` section to ``fasta``; return the number of bases."""
    contigs = gff3_fasta(gff)
    if not contigs:
        raise ValueError(f"{gff}: no ##FASTA section")
    with open(fasta, "w") as fh:
        for name, seq in contigs.items():
            fh.write(f">{name}\n{seq}\n")
    return sum(len(s) for s in contigs.values())


def _write_one(args: tuple[str, str, str]) -> tuple[str, int]:
    sample, gff, fasta = args
    return sample, write_assembly(Path(gff), Path(fasta))


def assembly_files(samples: list[str], directory: Path, suffix: str) -> tuple[dict[str, Path], list[str]]:
    """``{Sample: <directory>/<Sample><suffix>}`` for the samples that have one, and those that do not.

    One directory listing, never a stat per genome.
    """
    present = set(os.listdir(directory))
    found = {s: directory / f"{s}{suffix}" for s in samples if f"{s}{suffix}" in present}
    return found, [s for s in samples if s not in found]


def read_query_dist(prefix: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """``sketchlib query dist <db> -o <prefix>``'s output → ``(samples, core, accessory)``.

    The ``.pkl`` holds ``[rList, qList, self]``; for a self query its ``.npy`` rows are pairs ``(i, j > i)`` in
    row-major order (``pp_sketch.__main__.iterDistRows``), which is ``pdist``'s condensed order over ``rList``.
    """
    with open(f"{prefix}.pkl", "rb") as fh:
        r_list, q_list, is_self = pickle.load(fh)
    if not is_self or list(r_list) != list(q_list):
        raise ValueError(f"{prefix}: not a self query")
    dist = np.load(f"{prefix}.npy")
    n = len(r_list)
    if dist.shape != (n * (n - 1) // 2, 2):
        raise ValueError(f"{prefix}: {dist.shape} rows for {n} samples")
    return list(r_list), dist[:, 0].astype(np.float32), dist[:, 1].astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    """Extract, sketch, compare, and write the condensed distances."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", required=True, type=Path)
    ap.add_argument("--species", default=None)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gff-dir", type=Path, help="holds <Sample>.bakta.gff3.gz")
    src.add_argument("--contigs-dir", type=Path, help="holds <Sample>.fna.gz")
    ap.add_argument("--allow-missing", action="store_true", help="sketch the genomes that have an assembly file")
    ap.add_argument("--sketchlib-bin", required=True, type=Path, help="bin/ of the sketchlib pixi env")
    ap.add_argument("--work-dir", required=True, type=Path, help="job-local scratch for FASTA and the sketch db")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cpus", type=int, default=1)
    ap.add_argument("--kmers", default=KMERS)
    ap.add_argument("--sketch-size", type=int, default=SKETCH_SIZE)
    args = ap.parse_args(argv)

    cohort = cohort_samples(args.split_dir, args.species)
    directory, suffix = (args.gff_dir, ".bakta.gff3.gz") if args.gff_dir else (args.contigs_dir, ".fna.gz")
    files, missing = assembly_files(cohort, directory, suffix)
    if missing and not args.allow_missing:
        raise FileNotFoundError(f"{len(missing)} of {len(cohort)} cohort genomes have no <Sample>{suffix} in "
                                f"{directory}, e.g. {missing[:3]}")  # fmt: skip
    samples = [s for s in cohort if s in files]
    print(f"{len(samples)} of {len(cohort)} cohort genomes have an assembly in {directory}", flush=True)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    rfile = args.work_dir / "rfile.txt"
    if args.gff_dir:
        fasta_dir = args.work_dir / "fasta"
        fasta_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(s, str(files[s]), str(fasta_dir / f"{s}.fa")) for s in samples]
        with ProcessPoolExecutor(max_workers=args.cpus) as pool:
            lengths = dict(pool.map(_write_one, jobs, chunksize=16))
        rfile.write_text("".join(f"{s}\t{f}\n" for s, _, f in jobs))
        print(f"wrote {len(jobs)} assemblies, {min(lengths.values()):,}–{max(lengths.values()):,} bp", flush=True)
    else:
        rfile.write_text("".join(f"{s}\t{files[s]}\n" for s in samples))

    exe = str(args.sketchlib_bin / "sketchlib")
    db, dists = args.work_dir / "db", args.work_dir / "dists"
    cpus = str(args.cpus)
    for cmd in (
        [exe, "sketch", "-l", str(rfile), "-o", str(db), "-s", str(args.sketch_size), "-k", args.kmers, "--cpus", cpus],
        [exe, "add", "random", str(db), "--cpus", cpus],
        [exe, "query", "dist", str(db), "-o", str(dists), "--adj-random", "--cpus", cpus],
    ):
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    names, core, acc = read_query_dist(dists)
    if sorted(names) != sorted(samples):
        raise ValueError("the sketch database does not hold exactly the cohort")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "missing_samples.txt").write_text("".join(f"{s}\n" for s in missing))
    np.savez(args.out / "sketchlib_dists.npz", samples=np.asarray(names), core=core, accessory=acc)
    version = subprocess.run([exe, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    summary = {
        "n_samples": len(names),
        "n_cohort": len(cohort),
        "n_missing_assembly": len(missing),
        "n_pairs": int(len(core)),
        "n_pairs_unfit": int(((core == 1) & (acc == 1)).sum()),
        "n_pairs_core_zero": int((core == 0).sum()),
        "n_pairs_both_zero": int(((core == 0) & (acc == 0)).sum()),
        "core_max": float(core.max()),
        "accessory_max": float(acc.max()),
        "kmers": args.kmers,
        "sketch_size": args.sketch_size,
        "random_correction": True,
        "sketchlib_version": version,
        "split_dir": str(args.split_dir),
        "species": args.species,
        "assembly_dir": str(directory),
    }
    (args.out / "sketchlib_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
