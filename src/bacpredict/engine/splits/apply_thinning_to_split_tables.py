r"""Apply a thinned genome list to a drug's split table: thin train and validate, leave the holdouts whole.

:mod:`bacpredict.engine.splits.thin_population_by_cpm` clusters one drug's called genomes (every split together)
and marks one representative per cluster (``keep == 1``). This module turns that list into a split table a
trainer can read (David, 2026-12-12):

- a **train** or **validate** genome stays only if it is its cluster's representative;
- **holdout** and **holdout_st** rows all stay, so the model is scored on exactly the genomes its unthinned
  comparator was;
- every row gains a ``thinned_keep`` column (1 for a representative, else 0). On the holdout rows it marks
  ``test_thinned`` — what the holdout would be under the same thinning — read with
  :func:`bacpredict.engine.splits.load_splits.load_thinned_split_ids`.

The surviving rows keep the source table's text, cell for cell, and its order. So ``load_splits`` on the output
returns the source's holdout unchanged and a subset of its train and validate.

One list per species, each named by a pattern holding ``{drug}``. A species of the table with no list is refused,
as is a list that does not cover exactly that species' scoreable genomes with exactly their calls: a list built
from another cohort or another label set would thin the wrong genomes silently. ``--allow-unlisted SPECIES`` is the
one exception, for a train-only species some of whose genomes could not be clustered (no assembly to sketch):
those genomes are dropped, counted in the manifest, and refused if any sits outside train.

⚠ The clusters were drawn over every split, holdout calls included, so the holdout's calls influence which train
genomes are dropped. That cost was accepted with the design (PROJECT_STATE §3.11).

Usage::

    python -m bacpredict.engine.splits.apply_thinning_to_split_tables --split-dir $ARM0/splits \
        --list "paeruginosa=$THIN/thin_{drug}_sketchlib_prune_k4_g0.8_genomes.csv" \
        --drugs meropenem ciprofloxacin --out-dir $OUT/sketchlib_prune_k4/splits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pandas as pd

from bacpredict.engine.splits.load_splits import THINNED_KEEP_COLUMN, _read_clean_rows

MANIFEST_NAME = "split_manifest.json"
THINNED_SPLITS = ("train", "validate")  # the splits a non-representative genome is removed from
RULE = (
    "a train or validate genome is kept only if it is its cluster's representative (keep == 1) in its species' "
    "thinned list; holdout and holdout_st rows are all kept; thinned_keep flags the representatives in every split"
)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                                      stderr=subprocess.DEVNULL)  # fmt: skip
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return out.decode().strip()


def read_thinned_list(path: Path) -> pd.DataFrame:
    """A ``thin_population_by_cpm`` genome list, checked: 0/1 ``keep`` and exactly one representative a cluster."""
    lst = pd.read_csv(path, dtype={"Sample": str})
    missing = [c for c in ("Sample", "cluster", "call", "keep") if c not in lst.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s) {missing}; has {list(lst.columns)}")
    if lst["Sample"].duplicated().any():
        raise ValueError(f"{path} lists a genome twice, e.g. {lst.loc[lst['Sample'].duplicated(), 'Sample'].iloc[0]}")
    if not lst["keep"].isin([0, 1]).all():
        raise ValueError(f"{path}: keep must be 0 or 1")
    per_cluster = lst.groupby("cluster")["keep"].sum()
    if not (per_cluster == 1).all():
        bad = per_cluster[per_cluster != 1]
        raise ValueError(f"{path}: {len(bad)} cluster(s) do not have exactly one representative, e.g. cluster "
                         f"{bad.index[0]} has {int(bad.iloc[0])}")  # fmt: skip
    return lst


def thin_split_table(
    table_path: Path,
    lists: dict[str, pd.DataFrame],
    allow_unlisted: frozenset[str] = frozenset(),
) -> tuple[pd.DataFrame, dict, dict[str, int]]:
    """The thinned table for one drug, its per-species, per-split counts, and the unlisted genomes dropped.

    Parameters
    ----------
    table_path
        The source ``<drug>_split.csv``. It must have a ``species`` column and no repeated ``Sample``.
    lists
        ``species -> thinned list`` (:func:`read_thinned_list`), one for every species in the table.
    allow_unlisted
        Species whose scoreable genomes may be absent from their list. Those genomes are dropped; they must all
        be train rows.

    Returns
    -------
    table
        The source's surviving rows, as text, with ``thinned_keep`` appended.
    counts
        ``species -> split -> {n_source, n_table, n_thinned_keep, n_resistant_*}`` over the scoreable rows that
        are in the list.
    unlisted
        ``species -> genomes dropped for being absent from the list``, for each species in ``allow_unlisted``.
    """
    raw = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    if "species" not in raw.columns:
        raise ValueError(f"{table_path} has no species column; a thinned list is applied per species")
    if THINNED_KEEP_COLUMN in raw.columns:
        raise ValueError(f"{table_path} already has a {THINNED_KEEP_COLUMN} column: it is a thinned table")
    if raw["Sample"].duplicated().any():
        raise ValueError(f"{table_path} repeats a Sample, e.g. {raw.loc[raw['Sample'].duplicated(), 'Sample'].iloc[0]}")
    clean = _read_clean_rows(table_path)  # the one reader's scoreable rows; its index is the row's position
    scoreable = raw.index.isin(clean.index)
    label = clean["ast_label"].astype(int)

    species_present = sorted(raw.loc[scoreable, "species"].unique())
    no_list = [s for s in species_present if s not in lists]
    if no_list:
        raise ValueError(f"{table_path.name}: no thinned list for species {no_list}; refusing to leave one unthinned")

    keep = pd.Series(0, index=raw.index, dtype=int)
    drop = pd.Series(False, index=raw.index)
    counts: dict = {}
    n_unlisted: dict[str, int] = {}
    for sp in species_present:
        rows = clean[clean["species"].astype(str) == sp]
        lst = lists[sp].set_index("Sample")
        stray = sorted(set(lst.index) - set(rows["Sample"]))
        if stray:
            raise ValueError(f"{table_path.name}: {len(stray)} genome(s) of the {sp} list are not scoreable {sp} rows "
                             f"of the table, e.g. {stray[:3]}")  # fmt: skip
        listed = rows["Sample"].isin(lst.index)
        unlisted = rows[~listed]
        if len(unlisted) and sp not in allow_unlisted:
            raise ValueError(f"{table_path.name}: {len(unlisted)} scoreable {sp} genome(s) are not in its thinned "
                             f"list, e.g. {unlisted['Sample'].iloc[:3].tolist()}")  # fmt: skip
        outside_train = unlisted[unlisted["split"] != "train"]
        if len(outside_train):
            raise ValueError(f"{table_path.name}: {len(outside_train)} unlisted {sp} genome(s) are not train rows, "
                             f"e.g. {outside_train['Sample'].iloc[:3].tolist()}; only train rows may be dropped")  # fmt: skip
        rows = rows[listed]
        call = lst.loc[rows["Sample"], "call"].to_numpy().astype(int)
        differ = rows["Sample"].to_numpy()[call != label.loc[rows.index].to_numpy()]
        if len(differ):
            raise ValueError(f"{table_path.name}: {len(differ)} {sp} genome(s) have a different call in the thinned "
                             f"list than in the table, e.g. {differ[:3].tolist()}")  # fmt: skip
        keep.loc[rows.index] = lst.loc[rows["Sample"], "keep"].to_numpy().astype(int)
        drop.loc[rows.index] = rows["split"].isin(THINNED_SPLITS).to_numpy() & (keep.loc[rows.index] == 0).to_numpy()
        drop.loc[unlisted.index] = True

        counts[sp] = {}
        for split, grp in rows.groupby("split", sort=True):
            y, kept = label.loc[grp.index], keep.loc[grp.index] == 1
            stays = ~drop.loc[grp.index]
            counts[sp][split] = {
                "n_source": len(grp), "n_table": int(stays.sum()), "n_thinned_keep": int(kept.sum()),
                "n_resistant_source": int(y.sum()), "n_resistant_table": int(y[stays].sum()),
                "n_resistant_thinned_keep": int(y[kept].sum()),
            }  # fmt: skip
        if sp in allow_unlisted:
            n_unlisted[sp] = len(unlisted)

    out = raw.loc[~drop].copy()
    out[THINNED_KEEP_COLUMN] = keep.loc[out.index].astype(str)
    return out.reset_index(drop=True), counts, n_unlisted


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    tmp.write_text(text)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    """Thin every drug's table and write them with a manifest that pins each table's md5."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", required=True, type=Path, help="source <drug>_split.csv tables")
    ap.add_argument("--list", action="append", required=True, metavar="SPECIES=PATTERN", dest="lists",
                    help="thinned list per species; the pattern holds {drug}")  # fmt: skip
    ap.add_argument("--allow-unlisted", action="append", default=[], metavar="SPECIES",
                    help="a train-only species whose unlisted genomes are dropped")  # fmt: skip
    ap.add_argument("--drugs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true", help="replace tables whose content differs")
    args = ap.parse_args(argv)

    patterns = dict(item.split("=", 1) for item in args.lists)
    for sp, pattern in patterns.items():
        if "{drug}" not in pattern:
            raise SystemExit(f"--list {sp}={pattern}: the pattern must hold {{drug}}")
    allow = frozenset(args.allow_unlisted)

    texts, tables = {}, {}
    for drug in args.drugs:
        src = args.split_dir / f"{drug}_split.csv"
        paths = {sp: Path(pattern.format(drug=drug)) for sp, pattern in patterns.items()}
        out, counts, n_unlisted = thin_split_table(
            src, {sp: read_thinned_list(p) for sp, p in paths.items()}, allow
        )
        texts[drug] = out.to_csv(index=False, lineterminator="\n")
        tables[drug] = {
            "path": f"{drug}_split.csv", "md5": hashlib.md5(texts[drug].encode()).hexdigest(),
            "source_md5": _md5(src), "lists": {sp: {"path": str(p), "md5": _md5(p)} for sp, p in paths.items()},
            "counts": counts, "n_unlisted_dropped": n_unlisted,
        }  # fmt: skip
        for sp, by_split in counts.items():
            line = "  ".join(f"{s} {c['n_source']}→{c['n_table']} (keep {c['n_thinned_keep']})"
                             for s, c in by_split.items())  # fmt: skip
            gone = f"  unlisted dropped {n_unlisted[sp]}" if sp in n_unlisted else ""
            print(f"{drug:<24}{sp:<16}{line}{gone}", flush=True)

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
        "lists": patterns,
        "allow_unlisted": sorted(allow),
        "drugs": args.drugs,
        "git_sha": _git_sha(),
        "tables": tables,
    }  # fmt: skip
    _atomic_write(args.out_dir / MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")
    print(f"-> {args.out_dir}/<drug>_split.csv and {MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
