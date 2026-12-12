r"""Thin every species of a split table to a reference species' resistance rate, split by split.

The rule of record for a cross-species cohort (David, 2026-11-25; PROJECT_STATE §3.9): for each drug the target
resistance rate is the reference species' own, and every other species is thinned to it by dropping genomes at
random from whichever class it holds in excess. Strict: a species above the target loses resistant genomes rather
than being left above. A species that cannot reach the target collapses by itself (one with no resistant genome
keeps nothing), and because every species left ends at one rate, species identity no longer predicts the label.

- **Per split.** Each split's target is the reference's rate among its own scoreable rows of that split. A species
  that is train-only is therefore balanced to the reference's *train* rate.
- **The reference is never thinned**, so its train, validate and holdout stay exactly the source table's.
- **Sizes.** The scarcer class is kept whole; the class in excess keeps ``round(n_other * odds)`` genomes, the
  odds being the reference's S:R (or R:S). This reproduces all 190 (drug, split, species) sizes recorded in
  ``cross_species_cabbage_v2/splits_all10_balanced/split_manifest.json`` (checked 2026-12-13).
- **Selection.** Random, one generator per (drug, split, species) seeded from ``(seed, sha256)`` of those three
  names; the genomes of the class in excess are sorted by ``Sample`` before the draw, so a table's row order
  never changes which genomes stay. ⚠ The builder that wrote the 2026-11-25 tables was never committed, so this
  module reproduces their sizes and their rule, not their draw.

The surviving rows keep the source table's text, cell for cell, and its order, and rows that are not scoreable
(no clean 0/1 call) are left where they are: ``load_splits`` never reads them. A ``thinned_keep`` column, if the
source is a thinned table, is carried through — so "thin, then balance" is this module run on
:mod:`bacpredict.engine.splits.apply_thinning_to_split_tables`' output.

Usage::

    python -m bacpredict.engine.splits.balance_species_to_reference_rate --split-dir $POOLED/splits \
        --reference paeruginosa --drugs meropenem ciprofloxacin --out-dir $POOLED/splits_balanced
"""

from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.splits.apply_thinning_to_split_tables import MANIFEST_NAME, _atomic_write, _git_sha, _md5
from bacpredict.engine.splits.load_splits import _read_clean_rows

RULE = (
    "every species other than the reference is thinned to the reference's resistance rate, split by split, by "
    "dropping genomes at random from the class it holds in excess; the reference is never thinned"
)
SELECTION = (
    "random; the class in excess is sorted by Sample and permuted by a generator seeded from "
    "(seed, sha256('drug\\x1fsplit\\x1fspecies')); the first n are kept"
)


def kept_counts(n_r: int, n_s: int, ref_r: int, ref_s: int) -> tuple[int, int]:
    """``(resistant kept, susceptible kept)`` for a species thinned to the rate ``ref_r / (ref_r + ref_s)``.

    The scarcer class is kept whole; the class in excess keeps ``round`` of the other class times the reference's
    odds (exact rational arithmetic, ties to even). A species already at the rate keeps everything.
    """
    if n_r * ref_s < n_s * ref_r:  # below the target rate: susceptible genomes are in excess
        return n_r, round(Fraction(n_r * ref_s, ref_r))
    if n_r * ref_s > n_s * ref_r:  # above it: resistant genomes are in excess
        return round(Fraction(n_s * ref_r, ref_s)), n_s
    return n_r, n_s


def _draw(samples: np.ndarray, n: int, seed: int, drug: str, split: str, species: str) -> np.ndarray:
    """``n`` of ``samples``, by the (drug, split, species) generator; independent of the order they come in."""
    key = "\x1f".join((drug, split, species)).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(key).digest(), "big")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), entropy]))
    return rng.permutation(np.sort(samples))[:n]


def balance_split_table(table_path: Path, drug: str, reference: str, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """One drug's table with every other species thinned to ``reference``'s rate, and what was done per split.

    Returns
    -------
    table
        The source's surviving rows, as text, in the source's order.
    report
        ``split -> {target_pct_R, units: {species -> {n_before, n_R_before, n_after, n_R_after, thinned}}}``,
        over scoreable rows.
    """
    raw = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    if "species" not in raw.columns:
        raise ValueError(f"{table_path} has no species column; there is nothing to balance between")
    if raw["Sample"].duplicated().any():
        raise ValueError(f"{table_path} repeats a Sample, e.g. {raw.loc[raw['Sample'].duplicated(), 'Sample'].iloc[0]}")
    clean = _read_clean_rows(table_path)  # the one reader's scoreable rows; its index is the row's position
    species = clean["species"].astype(str)
    if reference not in set(species):
        raise ValueError(f"{table_path.name}: the reference species {reference!r} has no scoreable row; "
                         f"the table has {sorted(set(species))}")  # fmt: skip
    label = clean["ast_label"].astype(int)

    drop = pd.Series(False, index=raw.index)
    report: dict = {}
    for split, rows in clean.groupby("split", sort=True):
        y, sp = label.loc[rows.index], species.loc[rows.index]
        ref = y[sp == reference]
        if not len(ref):
            raise ValueError(f"{table_path.name}: {sorted(set(sp))} have {split} rows but {reference} has none, "
                             "so that split has no target rate")  # fmt: skip
        ref_r, ref_s = int(ref.sum()), int((ref == 0).sum())
        units: dict = {reference: {"n_before": len(ref), "n_R_before": ref_r, "n_after": len(ref),
                                   "n_R_after": ref_r, "thinned": "none (reference)"}}  # fmt: skip
        for unit in sorted(set(sp) - {reference}):
            yu = y[sp == unit]
            n_r, n_s = int(yu.sum()), int((yu == 0).sum())
            keep_r, keep_s = kept_counts(n_r, n_s, ref_r, ref_s)
            for cls, n, keep in ((1, n_r, keep_r), (0, n_s, keep_s)):
                if keep < n:
                    idx = yu.index[yu == cls]
                    stay = set(_draw(rows.loc[idx, "Sample"].to_numpy(), keep, seed, drug, split, unit))
                    drop.loc[idx] = ~rows.loc[idx, "Sample"].isin(stay).to_numpy()
            units[unit] = {"n_before": n_r + n_s, "n_R_before": n_r, "n_after": keep_r + keep_s, "n_R_after": keep_r,
                           "thinned": "R" if keep_r < n_r else "S" if keep_s < n_s else "none"}  # fmt: skip
        report[split] = {"target_pct_R": round(100 * ref_r / (ref_r + ref_s), 3), "units": units}
    return raw.loc[~drop].reset_index(drop=True), report


def main(argv: list[str] | None = None) -> int:
    """Balance every drug's table and write them with a manifest that pins each table's md5."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", required=True, type=Path, help="source <drug>_split.csv tables")
    ap.add_argument("--reference", required=True, help="the species whose rate is the target; never thinned")
    ap.add_argument("--drugs", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true", help="replace tables whose content differs")
    args = ap.parse_args(argv)

    texts, tables = {}, {}
    for drug in args.drugs:
        src = args.split_dir / f"{drug}_split.csv"
        out, report = balance_split_table(src, drug, args.reference, args.seed)
        texts[drug] = out.to_csv(index=False, lineterminator="\n")
        tables[drug] = {"path": f"{drug}_split.csv", "md5": hashlib.md5(texts[drug].encode()).hexdigest(),
                        "source_md5": _md5(src), "n_rows": len(out), "splits": report}  # fmt: skip
        for split, rep in report.items():
            line = "  ".join(f"{u} {c['n_before']}→{c['n_after']}" for u, c in rep["units"].items())
            print(f"{drug:<24}{split:<11}target {rep['target_pct_R']:6.2f} %R  {line}", flush=True)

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
        "rule": RULE,
        "selection": SELECTION,
        "reference_unit": args.reference,
        "seed": args.seed,
        "drugs": args.drugs,
        "git_sha": _git_sha(),
        "tables": tables,
    }  # fmt: skip
    _atomic_write(args.out_dir / MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")
    print(f"-> {args.out_dir}/<drug>_split.csv and {MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
