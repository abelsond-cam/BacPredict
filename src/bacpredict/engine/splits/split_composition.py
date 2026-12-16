r"""What a cohort is made of: the R/S rate within each species, and within each lineage of one species.

A sampling tier is a claim about composition — that it has taken some imbalance out of the training set.
This module measures the composition itself, so the claim can be checked rather than asserted. It reads a
set of **cells** (a cell is one directory of ``<drug>_split.csv`` tables: one cohort at one tier) and writes,
per cell and drug:

``by_species.csv``
    per species and split: rows, scoreable rows, R, S, %R and the odds ``R/S``. Balancing acts on exactly
    this quantity, so this is the table that says what it did.

``by_st.csv``
    the same per ``st_key``, for the one species named by ``--st-species``. Neither balancing (which acts
    per species) nor CPM thinning (which acts per cluster) is constrained within a lineage, so this is
    where any residual imbalance has to show.

``st_summary.csv``
    one row per cell, drug and split, condensing ``by_st.csv``: how many lineages are ≥ 90 %R or ≤ 10 %R and
    how many genomes they hold, the largest lineage's share of the split, and the spread of per-ST %R
    weighted by lineage size.

``tier_deltas.csv``
    for each ladder given with ``--ladder``, the step from one cell to the next: rows before and after, rows
    removed, and %R before and after — per species, and per lineage of ``--st-species``. "What balancing
    did" and "what thinning did" are separate rows, never one stacked change.

Everything is read through :mod:`bacpredict.engine.splits.load_splits` — split membership from
:func:`load_splits` and :func:`load_split_ids`, species and ``st_key`` from
:func:`load_split_annotation` — so this module never decides for itself which genomes are held out.
Only clean 0/1 rows are counted, which is what "scoreable" means throughout; a cell's raw row count is
reported beside it.

Nothing here is organism-specific: ``--st-species`` names whichever species carries the lineage column, and
a table with no ``species`` column is read as one species named by ``--single-species``.

Example
-------
::

    python -m bacpredict.engine.splits.split_composition \
        --cell "i/tier1=$P/cross_species_psaonly_v2/splits" \
        --cell "i/tier3=$P/thinned_random_holdout/psaonly/sketchlib_prune_k6/splits" \
        --ladder "arm i=i/tier1,i/tier3" \
        --drug ciprofloxacin --st-species paeruginosa --out-dir $OUT/composition
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.splits.load_splits import (
    load_split_annotation,
    load_split_ids,
    load_splits,
    load_thinned_split_ids,
)

logger = logging.getLogger(__name__)

#: The column a cross-species table keys its lineage on.
ST_COLUMN = "st_key"
#: An ``st_key`` ending in this is a genome the MLST scheme could not type. It is not a lineage, and it is
#: never pooled with one: it is counted on its own line.
UNTYPED_SUFFIX = ":-"
#: A derived view of ``holdout``: its rows a CPM thinning would itself have kept (``thinned_keep``).
THINNED_HOLDOUT = "holdout_thinned"
#: The ``%R`` thresholds at which a lineage is reported as effectively single-call.
PURE_R_PCT, PURE_S_PCT = 90.0, 10.0


def _rate(n_r: int, n_s: int) -> tuple[float, float]:
    """``(pct_R, odds)`` for a count of R and S, both ``nan`` when nothing is scoreable."""
    n = n_r + n_s
    if n == 0:
        return float("nan"), float("nan")
    return 100.0 * n_r / n, (n_r / n_s if n_s else float("inf"))


def read_cell(split_table: str | Path, *, st_species: str | None, single_species: str) -> pd.DataFrame:
    """One drug's table of a cell → one row per scoreable genome: ``Sample, split, species, st_key, label``.

    Split membership and labels come from :func:`load_splits` plus :func:`load_split_ids` for ``holdout_st``,
    so every row carries the split that reader assigns it and no other. Where the table carries
    ``thinned_keep``, its kept holdout rows are **repeated** under the derived split
    :data:`THINNED_HOLDOUT` — the test set as it would be if the holdout had been thinned too. It is a view
    of ``holdout``, not a fourth split: never add the two together. ``species`` falls back to
    ``single_species`` on a table with no ``species`` column; ``st_key`` is read only for ``st_species``
    and is the empty string elsewhere.
    """
    split_table = Path(split_table)
    label_map, train_ids, validate_ids, holdout_ids = load_splits(split_table)
    ids_by_split = {
        "train": train_ids,
        "validate": validate_ids,
        "holdout": holdout_ids,
        "holdout_st": load_split_ids(split_table, "holdout_st"),
    }
    try:
        species_map = load_split_annotation(split_table, "species")
    except ValueError:
        species_map = {}
    st_map: dict[str, str] = {}
    if st_species is not None and species_map:
        try:
            st_map = load_split_annotation(split_table, ST_COLUMN, species=st_species)
        except ValueError as exc:  # no st_key column, or no rows of that species
            logger.info("no %s for %s in %s (%s)", ST_COLUMN, st_species, split_table.name, exc)

    rows = []
    for split, ids in ids_by_split.items():
        for s in ids:
            rows.append(
                {
                    "Sample": s,
                    "split": split,
                    "species": species_map.get(s, single_species),
                    ST_COLUMN: st_map.get(s, ""),
                    "label": label_map[s],
                }
            )
    out = pd.DataFrame(rows, columns=["Sample", "split", "species", ST_COLUMN, "label"])
    if not out.empty and out["Sample"].duplicated().any():
        dup = out.loc[out["Sample"].duplicated(), "Sample"].tolist()[:5]
        raise ValueError(f"{split_table}: {len(dup)}+ genomes are in more than one split, e.g. {dup}")

    # A derived view, not a split: the holdout rows a CPM thinning would itself have kept. It repeats rows
    # already present under ``holdout``, so it is added after the one-split-per-genome check and a consumer
    # must pick either ``holdout`` or this, never sum the two.
    try:
        keep = set(load_thinned_split_ids(split_table, "holdout"))
    except ValueError:
        keep = set()
    if keep:
        extra = out[(out["split"] == "holdout") & (out["Sample"].isin(keep))].copy()
        extra["split"] = THINNED_HOLDOUT
        out = pd.concat([out, extra], ignore_index=True)
    return out


def _counts(g: pd.DataFrame) -> dict[str, float | int]:
    n_r = int((g["label"] == 1).sum())
    n_s = int((g["label"] == 0).sum())
    pct, odds = _rate(n_r, n_s)
    return {"n_scoreable": len(g), "n_R": n_r, "n_S": n_s, "pct_R": pct, "odds_R_S": odds}


def by_species(cell: str, drug: str, rows: pd.DataFrame) -> pd.DataFrame:
    """Per species and split: counts, %R and odds (``cell``/``drug`` carried through as columns)."""
    out = []
    for (split, species), g in rows.groupby(["split", "species"], sort=True):
        out.append({"cell": cell, "drug": drug, "split": split, "species": species, **_counts(g)})
    return pd.DataFrame(out)


def by_st(cell: str, drug: str, rows: pd.DataFrame, st_species: str) -> pd.DataFrame:
    """Per ``st_key`` and split, within ``st_species``: counts, %R and the lineage's share of the split.

    Untyped genomes keep their own ``st_key`` row (so they are visible and countable) and are flagged
    ``untyped``; every summary below excludes them from the lineage statistics.
    """
    sub = rows[(rows["species"] == st_species) & (rows[ST_COLUMN] != "")]
    out = []
    for split, g in sub.groupby("split", sort=True):
        n_split = len(g)
        for st, gs in g.groupby(ST_COLUMN, sort=True):
            out.append(
                {
                    "cell": cell, "drug": drug, "split": split, "species": st_species, ST_COLUMN: st,
                    "untyped": bool(str(st).endswith(UNTYPED_SUFFIX)),
                    "share_of_split": len(gs) / n_split if n_split else float("nan"),
                    **_counts(gs),
                }
            )
    return pd.DataFrame(out)


def st_summary(st_table: pd.DataFrame) -> pd.DataFrame:
    """Condense :func:`by_st` to one row per cell, drug and split — the spread of lineage-level imbalance."""
    out = []
    for (cell, drug, split), g in st_table.groupby(["cell", "drug", "split"], sort=True):
        typed = g[~g["untyped"]]
        unt = g[g["untyped"]]
        n_genomes = int(typed["n_scoreable"].sum())
        pure_r = typed[typed["pct_R"] >= PURE_R_PCT]
        pure_s = typed[typed["pct_R"] <= PURE_S_PCT]
        # the spread of per-ST %R as a genome sees it: each lineage weighted by how many genomes it holds
        if n_genomes:
            order = typed.sort_values("pct_R")
            cum = np.cumsum(order["n_scoreable"].to_numpy()) / n_genomes
            q = {p: float(np.interp(p, cum, order["pct_R"].to_numpy())) for p in (0.10, 0.25, 0.50, 0.75, 0.90)}
        else:
            q = dict.fromkeys((0.10, 0.25, 0.50, 0.75, 0.90), float("nan"))
        out.append(
            {
                "cell": cell, "drug": drug, "split": split,
                "n_st": int(len(typed)), "n_genomes_typed": n_genomes,
                "n_untyped_genomes": int(unt["n_scoreable"].sum()),
                "n_st_pure_R": int(len(pure_r)), "n_genomes_in_pure_R_st": int(pure_r["n_scoreable"].sum()),
                "n_st_pure_S": int(len(pure_s)), "n_genomes_in_pure_S_st": int(pure_s["n_scoreable"].sum()),
                "share_genomes_in_pure_st": (
                    (int(pure_r["n_scoreable"].sum()) + int(pure_s["n_scoreable"].sum())) / n_genomes
                    if n_genomes else float("nan")
                ),
                "largest_st": typed.loc[typed["n_scoreable"].idxmax(), ST_COLUMN] if len(typed) else "",
                "largest_st_share": float(typed["n_scoreable"].max() / n_genomes) if n_genomes else float("nan"),
                "pct_R_p10": q[0.10], "pct_R_q1": q[0.25], "pct_R_median": q[0.50],
                "pct_R_q3": q[0.75], "pct_R_p90": q[0.90],
                "pct_R_iqr": q[0.75] - q[0.25], "pct_R_p10_p90": q[0.90] - q[0.10],
                "pct_R_overall": _rate(int(typed["n_R"].sum()), int(typed["n_S"].sum()))[0],
            }
        )
    return pd.DataFrame(out)


def tier_deltas(label: str, ladder: list[str], tables: dict[str, pd.DataFrame], key: str) -> pd.DataFrame:
    """Step-by-step change along a ladder of cells: rows removed and %R before/after, per group ``key``.

    ``key`` is ``species`` or :data:`ST_COLUMN`. Each row is one step (cell *n* → cell *n+1*) of one group
    in one split, so balancing and thinning never appear as a single stacked change. A group present in one
    cell and absent from the other is reported with zeroes on the side it is missing from, never dropped.
    """
    out = []
    for a, b in zip(ladder[:-1], ladder[1:], strict=False):
        ta, tb = tables[a], tables[b]
        cols = ["drug", "split", key]
        m = ta.merge(tb, on=cols, how="outer", suffixes=("_before", "_after"))
        for c in ["n_scoreable", "n_R", "n_S"]:
            m[f"{c}_before"] = m[f"{c}_before"].fillna(0).astype(int)
            m[f"{c}_after"] = m[f"{c}_after"].fillna(0).astype(int)
        m["removed"] = m["n_scoreable_before"] - m["n_scoreable_after"]
        m["removed_R"] = m["n_R_before"] - m["n_R_after"]
        m["removed_S"] = m["n_S_before"] - m["n_S_after"]
        m["pct_R_delta"] = m["pct_R_after"] - m["pct_R_before"]
        m.insert(0, "ladder", label)
        m.insert(1, "step", f"{a} -> {b}")
        out.append(m[["ladder", "step", *cols, "n_scoreable_before", "n_scoreable_after", "removed",
                      "removed_R", "removed_S", "pct_R_before", "pct_R_after", "pct_R_delta",
                      "odds_R_S_before", "odds_R_S_after"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _parse_kv(values: list[str], what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for v in values:
        key, sep, rest = str(v).partition("=")
        if not sep:
            raise ValueError(f"--{what} {v!r} is not LABEL=VALUE")
        key = key.strip()
        if key in out:
            raise ValueError(f"--{what} {key!r} given twice")
        out[key] = rest.strip()
    return out


def run(
    cells: dict[str, Path],
    drugs: list[str],
    *,
    st_species: str | None,
    single_species: str,
    ladders: dict[str, list[str]],
    out_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Write the four tables for every cell and drug, and return them."""
    sp_rows, st_rows = [], []
    for cell, d in cells.items():
        for drug in drugs:
            table = Path(d) / f"{drug}_split.csv"
            if not table.exists():
                raise FileNotFoundError(f"cell {cell!r} has no {table.name}: {table}")
            rows = read_cell(table, st_species=st_species, single_species=single_species)
            sp_rows.append(by_species(cell, drug, rows))
            if st_species is not None:
                st_rows.append(by_st(cell, drug, rows, st_species))
            logger.info("%s %s: %d scoreable genomes over %d splits", cell, drug, len(rows),
                        rows["split"].nunique())

    species_table = pd.concat(sp_rows, ignore_index=True)
    st_table = pd.concat(st_rows, ignore_index=True) if st_rows else pd.DataFrame()
    summary = st_summary(st_table) if not st_table.empty else pd.DataFrame()

    deltas = []
    for label, ladder in ladders.items():
        unknown = [c for c in ladder if c not in cells]
        if unknown:
            raise ValueError(f"--ladder {label!r} names cells that were not given: {unknown}")
        per_cell_sp = {c: species_table[species_table["cell"] == c].drop(columns="cell") for c in ladder}
        deltas.append(tier_deltas(label, ladder, per_cell_sp, "species"))
        if not st_table.empty:
            per_cell_st = {
                c: st_table[(st_table["cell"] == c) & (st_table["species"] == st_species)]
                .drop(columns=["cell", "species", "untyped", "share_of_split"])
                for c in ladder
            }
            d = tier_deltas(label, ladder, per_cell_st, ST_COLUMN)
            d.insert(2, "species", st_species)
            deltas.append(d)
    delta_table = pd.concat(deltas, ignore_index=True) if deltas else pd.DataFrame()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {"by_species": species_table, "by_st": st_table, "st_summary": summary,
               "tier_deltas": delta_table}
    for name, t in written.items():
        if not t.empty:
            t.to_csv(out_dir / f"{name}.csv", index=False)
            logger.info("wrote %s (%d rows)", out_dir / f"{name}.csv", len(t))
    return written


def main(argv: list[str] | None = None) -> int:
    """Measure the composition of every cell given, and the change along every ladder."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cell", action="append", required=True, metavar="LABEL=SPLIT_DIR",
                    help="a cohort at a tier: a directory of <drug>_split.csv. Repeatable.")
    ap.add_argument("--drug", action="append", required=True)
    ap.add_argument("--st-species", default=None,
                    help=f"the species whose {ST_COLUMN} is broken out; omit for species-level only")
    ap.add_argument("--single-species", default="all",
                    help="the species name to use for a table with no species column")
    ap.add_argument("--ladder", action="append", default=[], metavar="LABEL=CELL,CELL,...",
                    help="an ordered ladder of cell labels to difference. Repeatable.")
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cells = {k: Path(v) for k, v in _parse_kv(args.cell, "cell").items()}
    ladders = {k: [c.strip() for c in v.split(",")] for k, v in _parse_kv(args.ladder, "ladder").items()}
    written = run(cells, args.drug, st_species=args.st_species, single_species=args.single_species,
                  ladders=ladders, out_dir=args.out_dir)

    sp = written["by_species"]
    for drug in args.drug:
        t = sp[(sp["drug"] == drug) & (sp["split"] == "train")]
        if t.empty:
            continue
        print(f"\n== {drug}, train ==")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(t.pivot_table(index="species", columns="cell", values="pct_R").round(1).to_string())
    if not written["st_summary"].empty:
        s = written["st_summary"]
        print("\n== lineage spread, train ==")
        with pd.option_context("display.width", 220, "display.max_columns", 30):
            print(s[s["split"] == "train"][
                ["cell", "drug", "n_st", "n_genomes_typed", "share_genomes_in_pure_st",
                 "largest_st_share", "pct_R_iqr", "pct_R_overall"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
