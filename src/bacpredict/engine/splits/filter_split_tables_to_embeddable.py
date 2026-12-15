r"""Drop a split table's rows for genomes that have no embedding and never will.

A cross-species cohort is assembled from a genome manifest, so it names genomes that were never embedded: on
Codon the portal and reads-built sets have no contigs at all, so no protein parquet and no ``.pt`` can be built
for them. Left in a split table those rows reach the trainer, which opens a missing file at run time. This module
removes them, before anything downstream reads the table.

**Run it before thinning and before balancing, not after.** Balancing draws a fixed number of genomes from each
species; if rows that cannot train are still in the pool, the draw spends its quota on them and the surviving
rates miss their target (measured on the arm-iii null, PROJECT_STATE §3.11). Thinning has the same problem one
step earlier, though in practice a thinned list is already clean, because sketching needed an assembly.

A genome counts as embeddable when ``<store>/<Sample><suffix>`` exists. The default suffix is the protein
parquet's, which is the earliest artifact that proves the whole chain can run; pass the ``.pt`` suffix instead to
require the embedding itself, once a store is complete.

Every row of a dropped genome goes, whatever its split and whether or not it is scoreable: the table's promise
afterwards is that each row it still holds names a genome a trainer can open. The surviving rows keep the source
table's text, cell for cell, and its order, so ``load_splits`` on the output returns a subset of the source's
every split. ⚠ A drop in **holdout** changes what a model is scored on, so the manifest records the per-split
counts and :func:`filter_split_table` refuses a table that would lose more than ``--max-holdout-loss`` of either
holdout; the default of 0 means a cohort whose holdout is not fully embeddable has to be looked at, not filtered
past.

Usage::

    python -m bacpredict.engine.splits.filter_split_tables_to_embeddable --split-dir $POOLED/splits \
        --store $AMR/processed/protein_sequences --drugs meropenem ciprofloxacin \
        --out-dir $POOLED/splits_embeddable
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from bacpredict.engine.splits.apply_thinning_to_split_tables import MANIFEST_NAME, _atomic_write, _git_sha, _md5

PROTEIN_SUFFIX = "_protein_sequences.parquet"
RULE = (
    "a row stays only if {store}/<Sample>{suffix} exists, whatever its split and whether or not it is scoreable; "
    "the surviving rows keep the source table's text and order"
)


def embeddable_samples(store: Path, suffix: str) -> set[str]:
    """Every ``Sample`` the store holds a ``<Sample><suffix>`` for, read with one listing of the directory."""
    if not store.is_dir():
        raise ValueError(f"{store} is not a directory, so nothing in it can be read as an embedding store")
    return {p.name[: -len(suffix)] for p in store.iterdir() if p.name.endswith(suffix)}


def filter_split_table(
    table_path: Path, have: set[str], max_holdout_loss: int = 0
) -> tuple[pd.DataFrame, dict]:
    """One drug's table with every unembeddable genome's row removed, and what went per split and species.

    Parameters
    ----------
    table_path
        The source ``<drug>_split.csv``.
    have
        The samples the store holds, from :func:`embeddable_samples`.
    max_holdout_loss
        The most rows either holdout may lose before this refuses the table. 0, the default, means a holdout that
        is not fully embeddable is an error: what a model is scored on is not something to change in passing.

    Returns
    -------
    table
        The surviving rows, as text, in the source's order.
    report
        ``split -> {n_before, n_after, dropped, by_species}``, over every row, scoreable or not.
    """
    raw = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    for column in ("Sample", "split"):
        if column not in raw.columns:
            raise ValueError(f"{table_path} has no {column} column")
    if raw["Sample"].duplicated().any():
        raise ValueError(f"{table_path} repeats a Sample, e.g. {raw.loc[raw['Sample'].duplicated(), 'Sample'].iloc[0]}")
    keep = raw["Sample"].isin(have)
    species = raw["species"] if "species" in raw.columns else pd.Series("-", index=raw.index)

    report: dict = {}
    for split, rows in raw.groupby("split", sort=True):
        gone = ~keep.loc[rows.index]
        by_species = {str(sp): int(n) for sp, n in species.loc[rows.index][gone].value_counts().items()}
        report[str(split)] = {"n_before": len(rows), "n_after": int(len(rows) - gone.sum()),
                              "dropped": int(gone.sum()), "by_species": dict(sorted(by_species.items()))}  # fmt: skip
    over = {s: r["dropped"] for s, r in report.items() if s.startswith("holdout") and r["dropped"] > max_holdout_loss}
    if over:
        raise ValueError(f"{table_path.name}: {over} holdout rows have no embedding, over the limit of "
                         f"{max_holdout_loss}; a model's scored set is not something to change in passing. Raise "
                         "--max-holdout-loss deliberately, or embed those genomes")  # fmt: skip
    return raw.loc[keep].reset_index(drop=True), report


def main(argv: list[str] | None = None) -> int:
    """Filter every drug's table and write them with a manifest that pins each table's md5."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", required=True, type=Path, help="source <drug>_split.csv tables")
    ap.add_argument("--store", required=True, type=Path, help="the directory a genome's artifact lives in")
    ap.add_argument("--suffix", default=PROTEIN_SUFFIX, help=f"what follows the Sample; default {PROTEIN_SUFFIX}")
    ap.add_argument("--drugs", nargs="+", required=True)
    ap.add_argument("--max-holdout-loss", type=int, default=0,
                    help="the most rows either holdout may lose before this refuses; default 0")  # fmt: skip
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true", help="replace tables whose content differs")
    args = ap.parse_args(argv)

    have = embeddable_samples(args.store, args.suffix)
    print(f"{args.store}: {len(have):,} genomes with a {args.suffix}", flush=True)

    texts, tables = {}, {}
    for drug in args.drugs:
        src = args.split_dir / f"{drug}_split.csv"
        out, report = filter_split_table(src, have, args.max_holdout_loss)
        texts[drug] = out.to_csv(index=False, lineterminator="\n")
        tables[drug] = {"path": f"{drug}_split.csv", "md5": hashlib.md5(texts[drug].encode()).hexdigest(),
                        "source_md5": _md5(src), "n_rows": len(out), "splits": report}  # fmt: skip
        for split, rep in sorted(report.items()):
            line = "  ".join(f"{sp} {n}" for sp, n in rep["by_species"].items()) or "nothing dropped"
            print(f"{drug:<24}{split:<11}{rep['n_before']:>8,} -> {rep['n_after']:>8,}   {line}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = {d: args.out_dir / f"{d}_split.csv" for d in args.drugs if (args.out_dir / f"{d}_split.csv").exists()}
    differs = [d for d, p in existing.items() if p.read_text() != texts[d]]
    if differs and not args.overwrite:
        raise SystemExit(f"{args.out_dir} holds different tables for {differs}: pass --overwrite to replace them "
                         "(every model trained on the old tables is then invalid)")  # fmt: skip
    if len(existing) == len(args.drugs) and not differs and (args.out_dir / MANIFEST_NAME).exists():
        print(f"{args.out_dir}: all {len(args.drugs)} tables already there and identical; nothing written")
        return 0
    for drug, text in texts.items():
        _atomic_write(args.out_dir / f"{drug}_split.csv", text)
    source_manifest = args.split_dir / MANIFEST_NAME
    manifest = {
        "source": {"split_dir": str(args.split_dir.resolve()),
                   "manifest_md5": _md5(source_manifest) if source_manifest.exists() else None},
        "rule": RULE.format(store=args.store.resolve(), suffix=args.suffix),
        "store": {"path": str(args.store.resolve()), "suffix": args.suffix, "n_genomes": len(have)},
        "max_holdout_loss": args.max_holdout_loss,
        "drugs": args.drugs,
        "git_sha": _git_sha(),
        "tables": tables,
    }  # fmt: skip
    _atomic_write(args.out_dir / MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")
    print(f"-> {args.out_dir}/<drug>_split.csv and {MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
