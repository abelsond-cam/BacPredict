"""Compare a pseudogene-inclusive protein store with the store built without pseudogenes, genome by genome.

The two stores hold the same genomes extracted from the same Bakta GFF3 and contigs; the second keeps the CDS Bakta
marks ``pseudo=True`` (PROJECT_STATE §6, 2026-11-29). If nothing else changed, each genome's new protein list is its
old one with exactly ``n_pseudo`` proteins inserted, every old protein still there, unchanged and in the same order.
That is what this checks — more than ``check_cohort_store``'s count, which a store with the right number of wrong
proteins would pass. Per genome (both parquets' ``protein_sequence``, contigs then proteins, flattened in order)::

    delta_ok    len(new) - len(old) == n_pseudo (the cohort table's Bakta count)
    subseq_ok   old is an order-preserving subsequence of new (every intact protein kept, same order, same sequence)

A genome failing either is written with the first old protein that could not be matched. Genomes whose old parquet
was built by another cohort (``--reused``, e.g. §3.6's) are labelled, since a different extractor setting there (e.g.
ambiguous codons) is a difference of setting, not of pseudogenes.

    python -m bacpredict.engine.embedding.compare_protein_stores --cohort genomes/bakta_annotation.csv
        --old-dir processed/protein_sequences --new-dir processed/protein_sequences_with_pseudogenes
        --reused genomes/reused_genomes.csv --report compare.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import pyarrow.parquet as papq

SUFFIX = "_protein_sequences.parquet"


def proteins(parquet: Path) -> list[str]:
    """Row 0's proteins, contigs in order then proteins in order (what the embedder reads, flat_index order)."""
    col = papq.read_table(parquet, columns=["protein_sequence"]).column(0).slice(0, 1)
    return [p for chunk in col.chunks for p in chunk.flatten().flatten().to_pylist()]


def first_unmatched(old: list[str], new: list[str]) -> int | None:
    """Index of the first old protein the greedy in-order match cannot place in new, or None if old ⊑ new."""
    j = 0
    for i, p in enumerate(old):
        while j < len(new) and new[j] != p:
            j += 1
        if j == len(new):
            return i
        j += 1
    return None


def compare_one(task: tuple[str, int, str, str]) -> dict:
    """One genome → its counts and the two checks (errors are reported as the row's status, not raised)."""
    sample, n_pseudo, old_dir, new_dir = task
    row = {"Sample": sample, "n_pseudo": n_pseudo, "n_old": None, "n_new": None, "delta_ok": False,
           "subseq_ok": False, "first_unmatched_old_index": None, "status": "ok"}
    try:
        old = proteins(Path(old_dir) / f"{sample}{SUFFIX}")
        new = proteins(Path(new_dir) / f"{sample}{SUFFIX}")
    except Exception as e:  # noqa: BLE001 (a missing or unreadable parquet is this genome's finding)
        row["status"] = f"error: {type(e).__name__}: {e}"
        return row
    k = first_unmatched(old, new)
    row.update(n_old=len(old), n_new=len(new), delta_ok=len(new) - len(old) == n_pseudo, subseq_ok=k is None,
               first_unmatched_old_index=k)
    return row


def main(argv: list[str] | None = None) -> int:
    """CLI; returns 0 only if every genome passes both checks."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", type=Path, required=True, help="Sample, n_pseudo (the Bakta collate table)")
    ap.add_argument("--old-dir", type=Path, required=True, help="the store built without pseudogenes")
    ap.add_argument("--new-dir", type=Path, required=True, help="the pseudogene-inclusive store")
    ap.add_argument("--reused", type=Path, default=None, help="CSV with a Sample column: old parquets another "
                    "cohort built (labelled in the report)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args(argv)

    cohort = pd.read_csv(a.cohort, dtype={"Sample": str}, usecols=["Sample", "n_pseudo"])
    if cohort["Sample"].duplicated().any() or cohort.isna().any().any():
        sys.exit(f"{a.cohort}: Sample must be unique and every row needs n_pseudo")
    tasks = [(s, int(n), str(a.old_dir), str(a.new_dir)) for s, n in cohort.itertuples(index=False)]
    with Pool(a.workers) as pool:
        rows = pool.map(compare_one, tasks, chunksize=32)
    report = pd.DataFrame(rows)
    reused = set()
    if a.reused is not None:
        reused = set(pd.read_csv(a.reused, dtype=str, usecols=["Sample"])["Sample"])
    report["old_built_by"] = report["Sample"].map(lambda s: "another cohort" if s in reused else "this cohort")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(a.report, index=False)

    ok = report["status"].eq("ok") & report["delta_ok"] & report["subseq_ok"]
    print(f"{len(report)} genomes; pass both: {int(ok.sum())}; report {a.report}")
    for built_by, g in report.groupby("old_built_by"):
        g_ok = g["status"].eq("ok")
        print(f"  old built by {built_by}: {len(g)} genomes, errors {int((~g_ok).sum())}, "
              f"delta != n_pseudo {int((g_ok & ~g['delta_ok']).sum())}, "
              f"old not a subsequence of new {int((g_ok & ~g['subseq_ok']).sum())}")
    added = (report["n_new"] - report["n_old"]).sum()
    print(f"proteins added: {int(added)}; n_pseudo summed: {int(report['n_pseudo'].sum())}")
    return 0 if ok.all() else 1


if __name__ == "__main__":
    sys.exit(main())
