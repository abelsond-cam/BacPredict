r"""Build the multi-species AMR split tables: an exact-ST zero-shot holdout beside a random holdout.

Writes one ``<drug>_split.csv`` per drug into ``--out-dir``, plus ``split_manifest.json``. The tables are read
by :func:`bacpredict.engine.splits.load_splits.load_splits` (``train``/``validate``/``holdout``) and
:func:`~bacpredict.engine.splits.load_splits.load_split_ids` (``holdout_st``) and by nothing else.

**Table.** Columns ``Sample, species, st_key, ast_label, split``, sorted by ``species`` then ``Sample``.

- ``species`` is the ``--species`` NAME (the species folder: ``paeruginosa``, ``enterobacterales``).
- ``st_key`` is ``<mlst_scheme>:<st>`` from the QC table. An untyped genome is ``<scheme>:-``, and a genome with
  no scheme is ``-:-``. ST numbers collide across schemes, so an ST is never keyed on ``st`` alone.
- ``ast_label`` is the label sheet's value, written as ``0``/``1`` or the fraction (``0.5``). A fractional label
  means conflicting tests: it keeps its row, but ``load_splits`` never scores it.
- ``split`` is one of ``train``, ``validate``, ``holdout``, ``holdout_st``.
- A drug's table holds every eligible genome with a label for that drug, and nothing else.

**Eligible** = listed in the species' eligible-genomes CSV (for PsA, ``genomes/bakta_annotation.csv``: annotated
and embedded) and not in any ``--exclude`` file.

**Label sheet** = ``binary_ast.csv`` as :mod:`bacpredict.engine.ast_labels.build_binary_ast_labels` writes it: the
genome key is its index column, headed ``phenotype-BioSample_ID``, then one column per drug. A sheet keyed
``Sample`` is accepted too. If it has both columns, they must agree on every row.

**Assignment is per genome and per species, never per drug.** For each species:

1. Genomes whose ``st_key`` is one of that species' ``--holdout-st`` → ``holdout_st``. Membership is the exact ST
   (David, 2026-11-20), so a single-locus variant stays in the random pool.
2. The rest are shuffled, as units: a ``--groups`` group (one isolate under several BioSamples) is one unit, so its
   genomes always share a split. Units are taken in shuffled order into ``holdout`` until it holds at least
   ``floor(holdout_fraction × genomes)`` genomes (exactly that many when no group is drawn). The remaining units are cut into ``n_folds`` folds
   (``numpy.array_split``): fold ``--fold`` → ``validate``, the others → ``train``.
3. The permutation comes from one RNG per species, seeded from ``(seed, sha256(species name))``. Units are sorted
   by key before shuffling, so input row order does not matter.

Each drug's table is that one assignment restricted to the genomes labelled for the drug. A genome's split is the
same in every drug's table, and ``--fold`` never moves a genome into or out of ``holdout``.

**Arms.** An arm is one run of this builder over one or more species. A cross-species arm is the union of its
species' assignments. Because each species has its own RNG and its own inputs, a species' rows are the same in
every arm that contains it. ``--assert-same-as NAME=<other arm dir>`` checks that before anything is written: this
arm's NAME rows must equal the NAME rows of the other arm's table, row for row and character for character, for
every drug, or nothing is written. Build the PsA-only arm first, then the PsA + Enterobacterales arm with
``--assert-same-as paeruginosa=<PsA-only dir>``.

**Pinning** (``--pin-from NAME=<earlier arm dir>``) is for a second experiment over a larger cohort of the same
species — CABBAGE v2 against §3.6 — whose held-out set must contain the first's, where ``--assert-same-as`` (equal
rows) cannot hold. The earlier build's split is read **per genome, from the union of all its tables** (never per
drug: a genome in one drug's table and not another's would otherwise be pinned for one drug and drawn for the other)
and kept for every genome both builds hold; only the rest are drawn. A unit takes its pinned member's split; a
pinned ``holdout_st`` genome needs its ST in this build's ``--holdout-st``. The holdout target is computed over
pinned and new genomes together, so pinned ``holdout`` genomes count toward it and the draw tops it up. The earlier
build must have the same ``--n-folds`` and ``--fold`` (its ``validate`` is that fold). With pins the holdout is a
**mixture** — the earlier build's draw plus a top-up from genomes it never had — not a plain draw of this cohort;
the manifest records each split's pinned and new counts and each stratum's realised holdout rate (equal rates: a
proportional stratified sample), names every earlier held-out genome this build lacks (excluded, or not eligible
here), and lists pinned genomes whose ST differs between the builds (also logged).

**ST-disjoint mode** (``--st-disjoint NAME``) replaces step 2 for that species: the unit of assignment is the
**lineage unit** (one ST, merged with any ST a ``--groups`` group spans), so **no ST is in two splits** and every
held-out and validated genome belongs to a clone the weights never saw. The random draw above does not do this —
on the PsA v2 tables 91.8 % of holdout and 92.1 % of validate genomes shared an ST with train, so holdout AUROC was
a within-seen-lineage number and early stopping itself rewarded a model for using lineage. Units are stratified by
**size band** (:data:`ST_SIZE_BANDS`), never by label: resistance rises monotonically with clone size (26.5 % R in
PsA singleton STs to 73.6 % in ST235), so a size-blind draw would move prevalence, and matching prevalence directly
would select the evaluation set on an aggregate of the outcome. ``--max-st-share`` (default 1/3) bars any unit
larger than that share of a destination's target, which is what keeps the big clones in train. **There is no**
``holdout_st``: the whole holdout is held-out STs. ``--validate-fraction`` defaults to ``(1 - holdout_fraction) /
n_folds``, the random draw's own share, so only the unit of assignment differs between the two modes. Untyped
genomes, and any unit a group ties to one, go to ``train`` — nothing can certify an untyped genome's lineage as
unseen.

``--all-train NAME`` puts every one of that species' genomes in ``train``. It is for a cross-species arm scored on
one species: the extra species are there to be learned from, so holdout and validate stay exactly the scored
species', and the arm is comparable to the single-species one genome for genome.

A cross-species table pools its species in every split. To score one species, read it with
``load_splits(path, species=NAME)`` / ``load_split_ids(path, split, species=NAME)``, which return exactly that
species' own arm. Never filter the ``species`` column outside the reader.

**Fails loudly on:** a Sample duplicated in any input, or eligible in two species; an eligible genome missing from
its QC table; a label sheet with no key column, or with ``Sample`` and ``phenotype-BioSample_ID`` disagreeing; a
drug column missing from a label sheet, or a label outside 0–1; a held-out ST with no eligible
genomes, or an untyped one; a group spanning a held-out ST and not, or two species; a pin source without a
manifest, with another ``n_folds``/``fold``, or giving a genome two splits; a unit pinned to two splits, or pinned
against this build's held-out STs; an empty
``train``/``validate``/``holdout`` for a species; and output tables that already exist with different content
(``--overwrite`` replaces them) or a ``*_split.csv`` in ``--out-dir`` for a drug not in ``--drugs``.

``split_manifest.json`` records the arguments, every input path with its md5, the git SHA, numpy and pandas
versions, per-species genome counts (eligible, excluded, held-out ST, per split, groups used), each table's md5,
and per drug × species × split the rows, scoreable (0/1) rows and resistant rows.

Example (the PsA-only arm; a CSD3 login node is enough)::

    uv run python -m bacpredict.engine.splits.build_amr_holdout_splits \
      --species paeruginosa=$AMR/processed/paeruginosa/binary_ast.csv,$AMR/processed/paeruginosa/genomes/bakta_annotation.csv,$AMR/processed/paeruginosa/genomes/genome_qc.csv \
      --holdout-st paeruginosa=paeruginosa:235 \
      --exclude src/bacpredict/apps/pa/excluded_genomes.tsv \
      --groups src/bacpredict/apps/pa/duplicate_isolate_groups.csv \
      --drugs ciprofloxacin ceftazidime meropenem tobramycin amikacin imipenem piperacillin-tazobactam \
              aztreonam levofloxacin cefepime \
      --out-dir $AMR/processed/paeruginosa/splits
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.ast_labels.build_binary_ast_labels import ID_COL as LABEL_ID_ALIAS
from bacpredict.engine.splits.load_splits import SPLIT_VALUES

logger = logging.getLogger(__name__)

TABLE_COLUMNS = ("Sample", "species", "st_key", "ast_label", "split")
TABLE_SUFFIX = "_split.csv"
MANIFEST_NAME = "split_manifest.json"
UNTYPED = "-"


@dataclass(frozen=True)
class SpeciesInputs:
    """One species' three input tables (``--species NAME=<labels>,<eligible>,<qc>``)."""

    name: str
    labels: Path
    eligible: Path
    qc: Path


# --------------------------------------------------------------------------------------------- parsing helpers


def _split_name_spec(spec: str, flag: str) -> tuple[str, list[str]]:
    """``NAME=a,b,c`` → ``(NAME, [a, b, c])``; refuses an empty name or value."""
    name, sep, rest = spec.partition("=")
    values = [v.strip() for v in rest.split(",") if v.strip()]
    if not sep or not name.strip() or not values:
        raise ValueError(f"{flag} {spec!r}: expected NAME=<value>[,<value>…]")
    return name.strip(), values


def parse_species_spec(spec: str) -> SpeciesInputs:
    """Parse ``NAME=<labels csv>,<eligible genomes csv>,<qc csv>``."""
    name, paths = _split_name_spec(spec, "--species")
    if len(paths) != 3:
        raise ValueError(f"--species {spec!r}: expected NAME=<labels csv>,<eligible genomes csv>,<qc csv>")
    return SpeciesInputs(name, Path(paths[0]), Path(paths[1]), Path(paths[2]))


def parse_holdout_st_specs(specs: Iterable[str]) -> dict[str, list[str]]:
    """Parse repeatable ``NAME=<scheme:st>[,…]`` into ``{NAME: [st_key, …]}``."""
    out: dict[str, list[str]] = {}
    for spec in specs:
        name, keys = _split_name_spec(spec, "--holdout-st")
        for key in keys:
            scheme, sep, st = key.partition(":")
            if not sep or not scheme or not st:
                raise ValueError(f"--holdout-st {spec!r}: {key!r} is not <scheme>:<st>")
        out.setdefault(name, []).extend(keys)
    return out


def st_key(scheme: object, st: object) -> str:
    """``<scheme>:<st>``, with ``-`` for a missing scheme or ST."""
    def _clean(v: object) -> str:
        s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
        return s or UNTYPED

    return f"{_clean(scheme)}:{_clean(st)}"


def _st_keys(scheme: pd.Series, st: pd.Series) -> list[str]:
    """Vectorised :func:`st_key` over string columns (read with ``keep_default_na=False``: blank, never NaN)."""
    s = scheme.astype(str).str.strip().replace("", UNTYPED)
    t = st.astype(str).str.strip().replace("", UNTYPED)
    return (s + ":" + t).tolist()


def species_rng(seed: int, species: str) -> np.random.Generator:
    """The species' own RNG, from ``(seed, sha256(species))``; adding another species never changes it."""
    name_entropy = int.from_bytes(hashlib.sha256(species.encode("utf-8")).digest(), "big")
    return np.random.default_rng(np.random.SeedSequence([int(seed), name_entropy]))


# ------------------------------------------------------------------------------------------------- input readers


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_keyed(path: Path, columns: Sequence[str], *, sep: str = ",", what: str) -> pd.DataFrame:
    """Read ``columns`` of a table as strings, refusing a missing column or a duplicated ``Sample``."""
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, low_memory=False)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"{what} {path} is missing column(s) {missing}; has {list(df.columns)[:20]}")
    df = df[list(columns)].copy()
    df["Sample"] = df["Sample"].str.strip()
    if (df["Sample"] == "").any():
        raise ValueError(f"{what} {path} has a row with an empty Sample")
    dup = df.loc[df["Sample"].duplicated(), "Sample"].unique().tolist()
    if dup:
        raise ValueError(f"{what} {path}: Sample duplicated: {dup[:10]}{' …' if len(dup) > 10 else ''}")
    return df


def read_st_list(path: Path) -> list[str]:
    """``st_key`` values from a one-per-line list, or from the ``st_key`` column of a CSV/TSV with a header.

    The two forms exist so one builder run can write a reviewable table (``st_key`` beside why it is there)
    and the plain list the splitter consumes, and either can be passed here without a conversion step.
    """
    text = path.read_text()
    head = text.split("\n", 1)[0]
    if "st_key" in head and ("\t" in head or "," in head):
        sep = "\t" if "\t" in head else ","
        df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
        values = df["st_key"].tolist()
    else:
        values = [ln.strip() for ln in text.splitlines()]
    keys = [v for v in (x.strip() for x in values) if v and not v.startswith("#") and v != "st_key"]
    bad = [k for k in keys if ":" not in k]
    if bad:
        raise ValueError(f"{path}: {len(bad)} value(s) are not <scheme>:<st>: {bad[:5]}")
    return list(dict.fromkeys(keys))


def read_sample_map(paths: Iterable[Path], value_column: str, *, sep: str, what: str) -> dict[str, str]:
    """``Sample -> value`` over one or more files; a Sample in two files is refused like one listed twice."""
    out: dict[str, str] = {}
    for path in paths:
        df = _read_keyed(Path(path), ["Sample", value_column], sep=sep, what=what)
        clash = sorted(set(df["Sample"]) & set(out))
        if clash:
            raise ValueError(f"{what} {path}: Sample already listed in an earlier file: {clash[:10]}")
        if (df[value_column].str.strip() == "").any():
            raise ValueError(f"{what} {path} has a row with an empty {value_column}")
        out.update(zip(df["Sample"], df[value_column].str.strip(), strict=True))
    return out


def read_labels(path: Path, drugs: Sequence[str]) -> pd.DataFrame:
    """The label sheet's ``drugs`` columns as floats, indexed by ``Sample``; NaN = not labelled.

    The genome key is ``Sample`` or, as :mod:`~bacpredict.engine.ast_labels.build_binary_ast_labels` writes it,
    ``phenotype-BioSample_ID`` (:data:`LABEL_ID_ALIAS`), the alias every other label reader accepts. A sheet with
    neither is refused, and so is one with both whose values differ on any row.
    """
    df = pd.read_csv(path, dtype={"Sample": str, LABEL_ID_ALIAS: str}, low_memory=False)
    has_sample, has_alias = "Sample" in df.columns, LABEL_ID_ALIAS in df.columns
    if not has_sample and not has_alias:
        raise ValueError(f"label sheet {path} has neither a Sample nor a {LABEL_ID_ALIAS} column; "
                         f"has {list(df.columns)[:20]}")
    missing = [d for d in drugs if d not in df.columns]
    if missing:
        raise ValueError(f"label sheet {path} is missing drug column(s) {missing}")
    if has_alias:
        alias = df[LABEL_ID_ALIAS].astype(str).str.strip()
        if has_sample:
            differ = df["Sample"].astype(str).str.strip() != alias
            if differ.any():
                pairs = list(zip(df.loc[differ, "Sample"], alias[differ], strict=True))[:5]
                raise ValueError(f"label sheet {path}: Sample and {LABEL_ID_ALIAS} disagree on {int(differ.sum())} "
                                 f"row(s), e.g. {pairs}")
        df["Sample"] = alias
    df["Sample"] = df["Sample"].astype(str).str.strip()
    dup = df.loc[df["Sample"].duplicated(), "Sample"].unique().tolist()
    if dup:
        raise ValueError(f"label sheet {path}: Sample duplicated: {dup[:10]}")
    labels = df.set_index("Sample")[list(drugs)].apply(pd.to_numeric, errors="raise").astype(float)
    rows, cols = np.nonzero(((labels < 0) | (labels > 1)).to_numpy())
    if len(rows):
        examples = [(labels.index[r], labels.columns[c], labels.iat[r, c]) for r, c in zip(rows[:5], cols[:5], strict=True)]
        raise ValueError(f"label sheet {path}: {len(rows)} label(s) outside 0–1, e.g. {examples}")
    return labels


def read_pins(other_dir: Path, species: str, *, n_folds: int, fold: int) -> tuple[dict[str, str], dict[str, str], dict]:
    """``(Sample -> split, Sample -> st_key, info)`` for ``species`` in an earlier build's tables, at genome level.

    Read from the **union of every** ``*_split.csv`` in ``other_dir``, never one drug's table at a time: the
    tables are label-restricted, so a genome labelled for one drug and not another is in one table only, and pinning
    per drug would pin it for the first and draw it afresh for the second — holdout for one drug, train for another,
    in one build, which no per-table check would see. A genome with two splits (or two ``st_key``) across the source
    tables is refused. So is a source whose ``split_manifest.json`` is missing or was built with another
    ``n_folds``/``fold``: ``validate`` is fold ``fold`` of ``n_folds``, so a pinned ``validate`` means nothing under
    another fold.
    """
    other_dir = Path(other_dir)
    manifest_path = other_dir / MANIFEST_NAME
    if not manifest_path.exists():
        raise ValueError(f"--pin-from {species}={other_dir}: no {MANIFEST_NAME} there")
    args = json.loads(manifest_path.read_text()).get("arguments", {})
    if (args.get("n_folds"), args.get("fold")) != (n_folds, fold):
        raise ValueError(f"--pin-from {species}={other_dir}: built with n_folds={args.get('n_folds')} "
                         f"fold={args.get('fold')}, this build n_folds={n_folds} fold={fold}")
    paths = sorted(other_dir.glob(f"*{TABLE_SUFFIX}"))
    if not paths:
        raise ValueError(f"--pin-from {species}={other_dir}: no *{TABLE_SUFFIX} there")
    rows = []
    for path in paths:
        t = pd.read_csv(path, dtype=str, keep_default_na=False)
        if tuple(t.columns) != TABLE_COLUMNS:
            raise ValueError(f"{path}: columns {list(t.columns)}, expected {list(TABLE_COLUMNS)}")
        rows.append(t.loc[t["species"] == species, ["Sample", "st_key", "split"]])
    union = pd.concat(rows, ignore_index=True).drop_duplicates()
    if union.empty:
        raise ValueError(f"--pin-from {species}={other_dir}: no {species} rows in its tables")
    two = union.loc[union["Sample"].duplicated(keep=False)].sort_values("Sample")
    if len(two):
        raise ValueError(f"--pin-from {species}={other_dir}: {two['Sample'].nunique()} genome(s) have two splits or "
                         f"two st_keys across its tables, e.g. {two.head(6).to_dict('records')}")
    info = {
        "dir": str(other_dir.resolve()),
        "manifest_md5": _md5(manifest_path),
        "tables": {p.name: _md5(p) for p in paths},
        "n_source": len(union),
        "source_splits": {s: int((union["split"] == s).sum()) for s in SPLIT_VALUES},
        "source_holdout_fraction": args.get("holdout_fraction"),
    }
    return (dict(zip(union["Sample"], union["split"], strict=True)),
            dict(zip(union["Sample"], union["st_key"], strict=True)), info)


def format_label(value: float) -> str:
    """``0``/``1`` for a whole label, else the shortest float repr (``0.5``): fixed per value, whatever the dtype."""
    v = float(value)
    return str(int(v)) if v.is_integer() else repr(v)


# ------------------------------------------------------------------------------------------- genome assignment


def assign_species_genomes(
    species: str,
    st_keys: Mapping[str, str],
    *,
    holdout_sts: Iterable[str] = (),
    groups: Mapping[str, str] | None = None,
    holdout_fraction: float = 0.2,
    n_folds: int = 5,
    fold: int = 0,
    seed: int = 1,
    pinned: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Assign one species' eligible genomes to splits → ``DataFrame(Sample, species, st_key, split, pinned)``.

    Parameters
    ----------
    species : str
        The species name; with ``seed`` it seeds this species' RNG (:func:`species_rng`).
    st_keys : Mapping[str, str]
        ``Sample -> st_key`` for exactly the species' eligible genomes.
    holdout_sts : Iterable[str]
        ``st_key`` values held out whole (``holdout_st``). Each must have at least one genome and be typed.
    groups : Mapping[str, str], optional
        ``Sample -> group``; genomes of one group share a split. Members not in ``st_keys`` are ignored.
    holdout_fraction, n_folds, fold, seed
        Random holdout fraction (of the genomes not in a held-out ST), folds over the rest, the fold that is
        ``validate``, and the seed.
    pinned : Mapping[str, str], optional
        ``Sample -> split`` fixed by an earlier build (:func:`read_pins`); members not in ``st_keys`` are ignored.
        A unit with a pinned member takes that split whole (a unit pinned to two splits is refused), and a pinned
        ``holdout_st`` must be, and a pinned other split must not be, in ``holdout_sts``. Only unpinned units are
        drawn: the holdout target stays ``floor(holdout_fraction × genomes not in a held-out ST)``, pinned and new
        together, so pinned ``holdout`` genomes count toward it and the draw only tops it up; the rest of the
        unpinned units are cut into folds as without pins. With no pins the assignment is exactly the unpinned one.

    Returns
    -------
    pd.DataFrame
        One row per genome in ``st_keys``, sorted by ``Sample``; ``pinned`` is whether the genome's split came from
        ``pinned``: its own pin, or, outside a held-out ST, its unit's.
    """
    groups = groups or {}
    pinned = {s: v for s, v in (pinned or {}).items() if s in st_keys}
    bad = sorted({v for v in pinned.values() if v not in SPLIT_VALUES})
    if bad:
        raise ValueError(f"{species}: pinned split value(s) {bad} are not among {SPLIT_VALUES}")
    held = list(dict.fromkeys(holdout_sts))
    present = set(st_keys.values())
    for key in held:
        if key.endswith(f":{UNTYPED}"):
            raise ValueError(f"{species}: held-out ST {key!r} is untyped, which is not an ST")
        if key not in present:
            raise ValueError(f"{species}: held-out ST {key!r} has no eligible genomes")
    held_set = set(held)

    members: dict[str, list[str]] = {}
    for sample in sorted(st_keys):
        group = groups.get(sample)
        members.setdefault(f"group:{group}" if group is not None else f"sample:{sample}", []).append(sample)

    split_of: dict[str, str] = {}
    pool: list[str] = []
    pinned_units: list[str] = []
    for key in sorted(members):
        in_held = {st_keys[s] in held_set for s in members[key]}
        if in_held == {True, False}:
            detail = {s: st_keys[s] for s in members[key]}
            raise ValueError(f"{species}: {key} spans a held-out ST and not: {detail}")
        pins = {pinned[s] for s in members[key] if s in pinned}
        if len(pins) > 1:
            detail = {s: pinned.get(s) for s in members[key]}
            raise ValueError(f"{species}: {key} is pinned to more than one split: {detail}")
        if True in in_held:
            if pins and pins != {"holdout_st"}:
                detail = {s: st_keys[s] for s in members[key]}
                raise ValueError(f"{species}: {key} is in a held-out ST here but pinned to {sorted(pins)}: {detail}")
            split_of.update(dict.fromkeys(members[key], "holdout_st"))
        elif pins:
            (pin,) = pins
            if pin == "holdout_st":
                raise ValueError(f"{species}: {key} was held out by ST in the pinned build, but its ST "
                                 f"{sorted({st_keys[s] for s in members[key]})} is not held out here: pass the "
                                 "pinned build's --holdout-st too, or this build trains on the lineage it held out")
            split_of.update(dict.fromkeys(members[key], pin))
            pinned_units.append(key)
        else:
            pool.append(key)

    order = [pool[i] for i in species_rng(seed, species).permutation(len(pool))]
    n_pool = sum(len(members[k]) for k in pool) + sum(len(members[k]) for k in pinned_units)
    target = int(np.floor(holdout_fraction * n_pool + 1e-9))
    # pinned holdout genomes count toward the target: the draw only tops the holdout up to it
    taken = sum(len(members[k]) for k in pinned_units if split_of[members[k][0]] == "holdout")
    if taken > target:
        logger.warning("%s: %d pinned holdout genomes exceed the target %d (%.2f of %d): nothing is drawn into it",
                       species, taken, target, holdout_fraction, n_pool)
    n_units = 0
    while n_units < len(order) and taken < target:
        split_of.update(dict.fromkeys(members[order[n_units]], "holdout"))
        taken += len(members[order[n_units]])
        n_units += 1
    rest = order[n_units:]
    for f, chunk in enumerate(np.array_split(np.arange(len(rest)), n_folds)):
        name = "validate" if f == fold else "train"
        for j in chunk:
            split_of.update(dict.fromkeys(members[rest[j]], name))

    out = pd.DataFrame({"Sample": sorted(st_keys)})
    out["species"] = species
    out["st_key"] = out["Sample"].map(st_keys)
    out["split"] = out["Sample"].map(split_of)
    in_pinned_unit = {s for k in pinned_units for s in members[k]} | {s for s in pinned if split_of[s] == "holdout_st"}
    out["pinned"] = out["Sample"].isin(in_pinned_unit)
    moved = sorted(s for s, v in pinned.items() if split_of[s] != v)
    if moved:  # cannot happen by construction; the pin is the point of the option, so it is checked, not assumed
        raise AssertionError(f"{species}: pinned genomes moved: {[(s, pinned[s], split_of[s]) for s in moved[:10]]}")
    empty = [s for s in ("train", "validate", "holdout") if not (out["split"] == s).any()]
    if empty:
        raise ValueError(f"{species}: no genomes in {empty} ({len(out)} eligible) — too few genomes for this split")
    return out


# ------------------------------------------------------------------------------ ST-disjoint assignment

#: Upper bounds of the ST size bands the ST-disjoint draw stratifies on, in genomes per lineage unit:
#: singletons, 2-5, 6-20, 21-100, 101-400, 401+. Resistance rises monotonically with clone size in PsA
#: (26.5 % R in singleton STs to 73.6 % in ST235), so a draw that ignores size would select the evaluation
#: set on an aggregate of the label. Stratifying on the band controls that without ever reading the label.
ST_SIZE_BANDS = (1, 5, 20, 100, 400)
ST_DISJOINT_DESTINATIONS = ("holdout", "validate", "train")


def _band_of(size: int, bands: Sequence[int] = ST_SIZE_BANDS) -> int:
    """The index of the size band a lineage unit of ``size`` genomes falls in (``len(bands)`` is the top band)."""
    for i, upper in enumerate(bands):
        if size <= upper:
            return i
    return len(bands)


def _band_label(i: int, bands: Sequence[int] = ST_SIZE_BANDS) -> str:
    """``'1'``, ``'2-5'``, … , ``'401+'`` — the band's genome-count range, for the manifest."""
    lo = 1 if i == 0 else bands[i - 1] + 1
    return f"{lo}" if i < len(bands) and lo == bands[i] else (f"{lo}-{bands[i]}" if i < len(bands) else f"{lo}+")


def lineage_units(
    st_keys: Mapping[str, str], groups: Mapping[str, str] | None = None
) -> tuple[dict[str, list[str]], dict[str, bool]]:
    """Partition genomes into lineage units → ``({unit key: [Sample, …]}, {unit key: certifiable})``.

    A unit is one ST, except that a duplicate-isolate ``--groups`` group never spans units: a group joining two
    STs merges them, so a unit is a connected component of (genome -- ST, genome -- group). That is what keeps
    "no ST appears in two splits" and "a group's genomes share a split" true at the same time.

    ``certifiable`` is whether every genome in the unit is typed. An untyped genome has no ST, so nothing can
    say its lineage is unseen; a unit holding one can only be trained on (:func:`assign_species_genomes_st_disjoint`).
    """
    groups = groups or {}
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            parent[hi] = lo

    node_of = {s: (f"unt:{s}" if k.endswith(f":{UNTYPED}") else f"st:{k}") for s, k in st_keys.items()}
    for sample in sorted(st_keys):
        find(node_of[sample])
        group = groups.get(sample)
        if group is not None:
            union(node_of[sample], f"grp:{group}")
    units: dict[str, list[str]] = {}
    for sample in sorted(st_keys):
        units.setdefault(find(node_of[sample]), []).append(sample)
    certifiable = {
        u: all(not st_keys[s].endswith(f":{UNTYPED}") for s in members) for u, members in units.items()
    }
    return units, certifiable


def assign_species_genomes_st_disjoint(
    species: str,
    st_keys: Mapping[str, str],
    *,
    groups: Mapping[str, str] | None = None,
    holdout_fraction: float = 0.2,
    validate_fraction: float = 0.16,
    max_st_share: float = 1.0 / 3.0,
    size_bands: Sequence[int] = ST_SIZE_BANDS,
    seed: int = 1,
    prefer_holdout_sts: Iterable[str] = (),
    no_holdout_sts: Iterable[str] = (),
) -> tuple[pd.DataFrame, dict]:
    """Assign one species' genomes so that **no ST is in two splits** → ``(DataFrame, report)``.

    The random assignment this replaces draws genomes, so a holdout genome's own clone is almost always in
    train: measured on the PsA v2 tables, 91.8 % of holdout and 92.1 % of validate genomes shared an ST with
    train. Holdout AUROC was therefore a within-seen-lineage number, and — because validate overlapped too —
    early stopping itself selected for a model that uses lineage. Here the **unit of assignment is the lineage
    unit** (:func:`lineage_units`), so every held-out and every validated genome belongs to a clone the weights
    have never seen, and the question "does this model generalise to a new lineage?" is the one being scored.

    **Stratified by size band, never by label** (David, 2026-11-29). Units are banded by genome count
    (:data:`ST_SIZE_BANDS`) and each band is filled into the three destinations in proportion, so the holdout
    holds singletons, small and mid-size clones at the cohort's own rates. Resistance tracks clone size, so
    this controls the prevalence drift that a size-blind draw would introduce — *without* matching prevalence
    directly, which would be selecting the evaluation set on an aggregate of the outcome.

    **Big clones stay in train.** A unit may enter a destination only if it is at most ``max_st_share`` of that
    destination's genome target, so no single clone can dominate holdout or validate (David, 2026-11-29: a
    lumpy evaluation set is a worse measurement than a slightly smaller one). At the defaults that bars any
    unit above a third of the holdout — in PsA v2 that is ST235 (n=671), which is what "keep the big STs in
    train" means in practice. Nothing names an ST: the rule is a size rule.

    **There is no ``holdout_st``.** The whole holdout is held-out STs, so a separate exact-ST split would be a
    random subset of the same thing. Tables from this mode carry ``train``/``validate``/``holdout`` only, and
    a trainer's ``holdout_st`` extra holdout is simply empty.

    Parameters
    ----------
    species : str
        Species name; with ``seed`` it seeds this species' RNG (:func:`species_rng`), as in the random draw.
    st_keys : Mapping[str, str]
        ``Sample -> st_key`` for exactly this species' eligible genomes.
    groups : Mapping[str, str], optional
        ``Sample -> group``; a group's genomes share a split (it merges the STs it spans into one unit).
    holdout_fraction, validate_fraction : float
        Genome share of the whole species going to ``holdout`` and to ``validate``; the rest is ``train``.
        They are targets, not exact counts — a unit is indivisible, so the realised shares land near them.
    max_st_share : float
        The most of ``holdout``'s (or ``validate``'s) genome target one lineage unit may be.
    size_bands : Sequence[int]
        Upper bounds of the size bands stratified on.
    seed : int
        Seeds this species' RNG.
    prefer_holdout_sts : Iterable[str]
        ``st_key`` values taken into ``holdout`` **first**, within each size band, up to that band's holdout
        target — so the holdout holds as many of them as it can without changing its clone-size profile. A unit
        counts as preferred only if *every* ST in it is listed. This is how a holdout is made to contain a
        named sub-population (for PsA: the STs no ARDaP study touched, so a model-versus-catalogue comparison
        can be read off a stratum of the holdout that the catalogue was never tuned on) without giving up the
        size stratification that keeps the holdout representative.
    no_holdout_sts : Iterable[str]
        ``st_key`` values barred from ``holdout`` altogether; they may still be ``validate`` or ``train``. A
        unit is barred if *any* ST in it is listed. Both directions are deliberately conservative: a unit must
        be wholly preferred to be preferred, and is barred on one member alone.

    Returns
    -------
    assignment : pd.DataFrame
        ``Sample, species, st_key, split, pinned`` sorted by ``Sample`` (``pinned`` is always ``False``: this
        mode does not pin).
    report : dict
        The manifest's record of the draw — per split the genomes, units, STs and the largest unit's share;
        per band the per-split genome counts; the units the cap kept out of holdout or validate; and the
        untyped genomes forced to train.
    """
    groups = dict(groups or {})
    if not 0 < holdout_fraction < 1 or not 0 < validate_fraction < 1:
        raise ValueError(f"holdout_fraction and validate_fraction must be in (0, 1), got "
                         f"{holdout_fraction} and {validate_fraction}")
    if holdout_fraction + validate_fraction >= 1:
        raise ValueError(f"holdout_fraction + validate_fraction must leave a train set, got "
                         f"{holdout_fraction} + {validate_fraction}")
    if not 0 < max_st_share <= 1:
        raise ValueError(f"max_st_share must be in (0, 1], got {max_st_share}")
    if not st_keys:
        raise ValueError(f"{species}: no eligible genomes")

    units, certifiable = lineage_units(st_keys, groups)
    prefer_set, bar_set = set(prefer_holdout_sts), set(no_holdout_sts)
    unknown = sorted((prefer_set | bar_set) - set(st_keys.values()))
    if unknown:
        logger.warning("%s: %d ST(s) named by --prefer-holdout-sts/--no-holdout-sts have no eligible genome "
                       "here: %s", species, len(unknown), unknown[:10])
    unit_sts = {u: {st_keys[m] for m in members} for u, members in units.items()}
    # conservative in both directions: wholly preferred to be preferred, barred on one member alone
    preferred = {u for u, keys in unit_sts.items() if prefer_set and keys <= prefer_set}
    barred_by_name = {u for u, keys in unit_sts.items() if keys & bar_set}
    n_total = len(st_keys)
    target = {"holdout": holdout_fraction * n_total, "validate": validate_fraction * n_total}
    target["train"] = n_total - target["holdout"] - target["validate"]
    band_of = {u: _band_of(len(m), size_bands) for u, m in units.items()}

    # A unit too big for a destination, or holding an untyped genome, can only be trained on. The genomes a
    # destination needs must therefore come out of the units that CAN go there, at a higher within-pool rate
    # than the cohort fraction — otherwise the capped band's genomes are simply lost from the holdout and it
    # lands well under the fraction asked for (measured on the synthetic clonal fixture: 11.2 % for a 20 % ask).
    # `barred` grows only in the re-draw below.
    barred: dict[str, set[str]] = {"holdout": set(), "validate": set()}
    for attempt in range(1, len(units) + 2):
        cap = {d: max_st_share * target[d] for d in ("holdout", "validate")}
        admits = {d: {u for u in units if certifiable[u] and len(units[u]) <= cap[d] and u not in barred[d]}
                  for d in ("holdout", "validate")}
        admits["holdout"] -= barred_by_name
        pool_n = {d: sum(len(units[u]) for u in admits[d]) for d in ("holdout", "validate")}
        for d in ("holdout", "validate"):
            if pool_n[d] < target[d]:
                raise ValueError(
                    f"{species}: {d} needs {target[d]:.0f} genomes but only {pool_n[d]} sit in lineage units "
                    f"small enough for it (max_st_share {max_st_share:.3f} of {target[d]:.0f} = "
                    f"{cap[d]:.0f} genomes). Raise --max-st-share, lower the fraction, or accept that this "
                    "cohort is too clonal to hold out this much of it one whole lineage at a time.")
        rate = {d: target[d] / pool_n[d] for d in ("holdout", "validate")}

        rng = species_rng(seed, species)
        split_of = {}
        assigned = dict.fromkeys(ST_DISJOINT_DESTINATIONS, 0.0)
        band_rows = []
        for band in sorted({band_of[u] for u in units}):
            unit_keys = sorted(u for u in units if band_of[u] == band)
            order = [unit_keys[i] for i in rng.permutation(len(unit_keys))]
            band_n = sum(len(units[u]) for u in order)
            # each band gives each destination its own share of the band's ADMISSIBLE genomes, so every band
            # that can be held out is represented in the holdout at one common rate
            band_target = {d: rate[d] * sum(len(units[u]) for u in order if u in admits[d])
                           for d in ("holdout", "validate")}
            band_target["train"] = band_n - band_target["holdout"] - band_target["validate"]
            band_assigned = dict.fromkeys(ST_DISJOINT_DESTINATIONS, 0.0)
            placed: set[str] = set()
            # preferred units take holdout's share of this band first, so the holdout holds as many of them as
            # it can WITHOUT changing its clone-size profile: the band target is the same either way
            for unit in order:
                if unit not in preferred or unit not in admits["holdout"]:
                    continue
                if band_assigned["holdout"] >= band_target["holdout"]:
                    break
                split_of.update(dict.fromkeys(units[unit], "holdout"))
                band_assigned["holdout"] += len(units[unit])
                assigned["holdout"] += len(units[unit])
                placed.add(unit)
            for unit in order:
                if unit in placed:
                    continue
                allowed = ["train"] + [d for d in ("holdout", "validate") if unit in admits[d]]
                # the destination furthest below its share of this band, in units of that share
                dest = max(allowed, key=lambda d: ((band_target[d] - band_assigned[d]) / band_target[d]
                                                   if band_target[d] > 0 else -1.0,
                                                   -ST_DISJOINT_DESTINATIONS.index(d)))
                split_of.update(dict.fromkeys(units[unit], dest))
                band_assigned[dest] += len(units[unit])
                assigned[dest] += len(units[unit])
            band_rows.append({"band": _band_label(band, size_bands), "n_units": len(order), "n_genomes": band_n,
                              **{d: int(band_assigned[d]) for d in ST_DISJOINT_DESTINATIONS},
                              "n_preferred_genomes": sum(len(units[u]) for u in order if u in preferred),
                              "holdout_preferred": sum(len(units[u]) for u in placed)})

        # The cap is a promise about the split that was WRITTEN, not about the target it aimed at: a draw can
        # land under its target and leave the largest unit over the share. Bar that unit and draw again.
        over = {}
        for d in ("holdout", "validate"):
            in_d = [u for u in units if split_of[units[u][0]] == d]
            if in_d and assigned[d] > 0:
                big = max(in_d, key=lambda u: (len(units[u]), u))
                if len(units[big]) > max_st_share * assigned[d]:
                    over[d] = big
        if not over:
            break
        for d, u in over.items():
            barred[d].add(u)
        logger.info("%s: re-drawing (%d): %s", species, attempt,
                    ", ".join(f"{len(units[u])}-genome unit is over {max_st_share:.3f} of a realised {d} of "
                              f"{assigned[d]:.0f}" for d, u in over.items()))
    else:  # pragma: no cover - the loop bars one more unit each pass, so it cannot run out
        raise AssertionError(f"{species}: the max_st_share re-draw did not converge")

    out = pd.DataFrame({"Sample": sorted(st_keys)})
    out["species"] = species
    out["st_key"] = out["Sample"].map(st_keys)
    out["split"] = out["Sample"].map(split_of)
    out["pinned"] = False
    if out["split"].isna().any():
        raise AssertionError(f"{species}: {int(out['split'].isna().sum())} genomes were never assigned")

    # the guarantee, checked rather than assumed: an ST (and a group) is in exactly one split
    sts_by_split = {d: set(out.loc[out["split"] == d, "st_key"]) for d in ST_DISJOINT_DESTINATIONS}
    for a, b in (("holdout", "validate"), ("holdout", "train"), ("validate", "train")):
        shared = sorted((sts_by_split[a] & sts_by_split[b]) - {f"{UNTYPED}:{UNTYPED}"})
        shared = [k for k in shared if not k.endswith(f":{UNTYPED}")]
        if shared:
            raise AssertionError(f"{species}: ST(s) in both {a} and {b}: {shared[:10]}")
    spanning = {g: sorted(v) for g, v in
                {groups[s]: {split_of[t] for t in st_keys if groups.get(t) == groups[s]}
                 for s in st_keys if s in groups}.items() if len(v) > 1}
    if spanning:
        raise AssertionError(f"{species}: group(s) span splits: {spanning}")
    empty = [d for d in ST_DISJOINT_DESTINATIONS if not (out["split"] == d).any()]
    if empty:
        raise ValueError(f"{species}: no genomes in {empty} ({n_total} eligible) — too few lineages for this split")

    def _split_report(d: str) -> dict:
        rows = out[out["split"] == d]
        sizes = sorted((len(units[u]) for u in units if split_of[units[u][0]] == d), reverse=True)
        return {"n_genomes": len(rows), "n_units": len(sizes), "n_st_keys": int(rows["st_key"].nunique()),
                "target_n": round(target[d], 1), "largest_unit_n": sizes[0] if sizes else 0,
                "largest_unit_share": round(sizes[0] / len(rows), 4) if sizes and len(rows) else 0.0}

    report = {
        "mode": "st_disjoint",
        "parameters": {"holdout_fraction": holdout_fraction, "validate_fraction": validate_fraction,
                       "max_st_share": max_st_share, "size_bands": list(size_bands), "seed": seed},
        "splits": {d: _split_report(d) for d in ST_DISJOINT_DESTINATIONS},
        "by_size_band": band_rows,
        "n_units": len(units),
        "n_units_with_untyped": sum(1 for u in units if not certifiable[u]),
        "n_untyped_genomes": sum(1 for k in st_keys.values() if k.endswith(f":{UNTYPED}")),
        "capped_units": [{"unit": u, "n_genomes": len(units[u]),
                          "blocked_from": [d for d in ("holdout", "validate") if u not in admits[d]],
                          "st_keys": sorted({st_keys[t] for t in units[u]})}
                         for u in sorted(units, key=lambda k: (-len(units[k]), k))
                         if certifiable[u] and any(u not in admits[d] for d in ("holdout", "validate"))][:200],
        "n_capped_units": sum(1 for u in units if certifiable[u]
                              and any(u not in admits[d] for d in ("holdout", "validate"))),
        "n_redraws": attempt - 1,
        "pool_n": pool_n,
    }
    return out, report


def assign_species_genomes_all_train(species: str, st_keys: Mapping[str, str]) -> pd.DataFrame:
    """Put every one of a species' genomes in ``train`` (``--all-train NAME``).

    For a cross-species arm whose evaluation is one species': the extra species are there to be learned from,
    not to be scored, so they contribute every labelled genome to train and none to validate or holdout. The
    holdout and validate sets then stay exactly the scored species', which is what makes such an arm
    comparable to the single-species one.
    """
    out = pd.DataFrame({"Sample": sorted(st_keys)})
    out["species"] = species
    out["st_key"] = out["Sample"].map(st_keys)
    out["split"] = "train"
    out["pinned"] = False
    return out


def drug_tables(assignment: pd.DataFrame, labels: pd.DataFrame, drugs: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Restrict one species' assignment to each drug's labelled genomes → ``{drug: table}`` (TABLE_COLUMNS)."""
    out: dict[str, pd.DataFrame] = {}
    for drug in drugs:
        y = assignment["Sample"].map(labels[drug])
        rows = assignment[y.notna()].copy()
        rows["ast_label"] = y[y.notna()].map(format_label)
        out[drug] = rows[list(TABLE_COLUMNS)].reset_index(drop=True)
    return out


def _pin_report(assignment: pd.DataFrame, pins: Mapping[str, str], pin_st: Mapping[str, str], info: dict,
                exclusions: Mapping[str, str]) -> dict:
    """What a pinned build kept, drew and lost: the manifest's record of the holdout's pinned/new mixture."""
    here = set(assignment["Sample"])
    st_here = dict(zip(assignment["Sample"], assignment["st_key"], strict=True))
    not_here: dict[str, dict] = {}
    for split in SPLIT_VALUES:
        gone = sorted(s for s, v in pins.items() if v == split and s not in here)
        excluded = [s for s in gone if s in exclusions]
        absent = [s for s in gone if s not in exclusions]
        entry = {"n_excluded": len(excluded), "n_absent": len(absent)}
        if split in ("holdout", "holdout_st"):  # a held-out genome lost to the comparison is named, not counted
            entry.update(excluded=excluded, absent=absent)
        not_here[split] = entry
    changed = sorted(s for s in pins if s in here and st_here[s] != pin_st[s])
    if changed:  # the held-ST cases already raised: these moved between two STs neither build holds out
        logger.warning("%d pinned genomes have another st_key here than in the pinned build — the two builds "
                       "disagree about their lineage — e.g. %s", len(changed),
                       [(s, pin_st[s], st_here[s]) for s in changed[:5]])
    mix = {split: {"pinned": int(((assignment["split"] == split) & assignment["pinned"]).sum()),
                   "new": int(((assignment["split"] == split) & ~assignment["pinned"]).sum())} for split in SPLIT_VALUES}
    # the realised holdout rate of each stratum (genomes outside a held-out ST): equal rates make the holdout a
    # proportional stratified sample; a source built at another holdout_fraction would make them differ
    rates = {}
    for stratum in ("pinned", "new"):
        n_random = sum(mix[s][stratum] for s in ("train", "validate", "holdout"))
        rates[stratum] = round(mix["holdout"][stratum] / n_random, 4) if n_random else None
    lost = {k: v for k, v in not_here.items() if k in ("holdout", "holdout_st") and (v["n_excluded"] or v["n_absent"])}
    if lost:
        logger.warning("pinned held-out genomes not in this build (excluded or not eligible): %s", lost)
    return {**info, "n_pinned_here": sum(s in here for s in pins), "splits_pinned_vs_new": mix,
            "holdout_rate_by_stratum": rates, "source_not_here": not_here, "n_st_key_changed": len(changed),
            "st_key_changed": changed[:50]}


# ---------------------------------------------------------------------------------------------------- the arm


def build_arm(
    species_inputs: Sequence[SpeciesInputs],
    drugs: Sequence[str],
    *,
    holdout_sts: Mapping[str, Sequence[str]] | None = None,
    exclusions: Mapping[str, str] | None = None,
    groups: Mapping[str, str] | None = None,
    holdout_fraction: float = 0.2,
    n_folds: int = 5,
    fold: int = 0,
    seed: int = 1,
    pin_from: Mapping[str, Path] | None = None,
    st_disjoint: Iterable[str] = (),
    all_train: Iterable[str] = (),
    validate_fraction: float | None = None,
    max_st_share: float = 1.0 / 3.0,
    size_bands: Sequence[int] = ST_SIZE_BANDS,
    prefer_holdout_sts: Mapping[str, Sequence[str]] | None = None,
    no_holdout_sts: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Build every drug's table for one arm → ``({drug: table}, report)``. Writes nothing.

    Tables are sorted by ``species`` then ``Sample``. ``report`` holds the per-species genome counts and the per
    drug × species × split counts that go into ``split_manifest.json``. ``pin_from`` (``{species: earlier arm's
    dir}``) keeps that build's split for every genome both hold (:func:`read_pins`, :func:`assign_species_genomes`);
    the report then records, per species, the pinned-vs-new count of each split and every source genome not here.

    ``st_disjoint`` names species assigned by :func:`assign_species_genomes_st_disjoint` instead — no ST in two
    splits, stratified by clone size, with no ``holdout_st`` — and ``all_train`` species put every genome in
    ``train`` (:func:`assign_species_genomes_all_train`). A species may be in at most one of ``st_disjoint``,
    ``all_train`` and ``pin_from``/``holdout_sts``. ``validate_fraction`` is the ST-disjoint validate share and
    defaults to the random draw's own, ``(1 - holdout_fraction) / n_folds``, so the two modes split a cohort into
    the same proportions and only the unit of assignment differs.
    """
    holdout_sts = dict(holdout_sts or {})
    exclusions = dict(exclusions or {})
    groups = dict(groups or {})
    names = [s.name for s in species_inputs]
    if not names:
        raise ValueError("at least one --species is required")
    if len(set(names)) != len(names):
        raise ValueError(f"a species is given twice: {names}")
    unknown = sorted(set(holdout_sts) - set(names))
    if unknown:
        raise ValueError(f"--holdout-st names species not given with --species: {unknown}")
    pin_from = dict(pin_from or {})
    unknown = sorted(set(pin_from) - set(names))
    if unknown:
        raise ValueError(f"--pin-from names species not given with --species: {unknown}")
    if not drugs or len(set(drugs)) != len(drugs):
        raise ValueError(f"--drugs must be non-empty and unique: {list(drugs)}")
    if not 0 < holdout_fraction < 1:
        raise ValueError(f"holdout_fraction must be in (0, 1), got {holdout_fraction}")
    if n_folds < 2 or not 0 <= fold < n_folds:
        raise ValueError(f"need n_folds >= 2 and 0 <= fold < n_folds, got n_folds={n_folds} fold={fold}")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    st_disjoint, all_train = set(st_disjoint), set(all_train)
    for flag, chosen in (("--st-disjoint", st_disjoint), ("--all-train", all_train)):
        unknown = sorted(chosen - set(names))
        if unknown:
            raise ValueError(f"{flag} names species not given with --species: {unknown}")
    both = sorted(st_disjoint & all_train)
    if both:
        raise ValueError(f"species in both --st-disjoint and --all-train: {both}")
    clash = sorted((st_disjoint | all_train) & (set(holdout_sts) | set(pin_from)))
    if clash:
        raise ValueError(f"--st-disjoint/--all-train species cannot also take --holdout-st or --pin-from: {clash}"
                         " (the ST-disjoint holdout IS the held-out STs; an all-train species has no holdout)")
    if validate_fraction is None:
        validate_fraction = (1.0 - holdout_fraction) / n_folds
    prefer_holdout_sts = dict(prefer_holdout_sts or {})
    no_holdout_sts = dict(no_holdout_sts or {})
    for flag, given in (("--prefer-holdout-sts", prefer_holdout_sts), ("--no-holdout-sts", no_holdout_sts)):
        stray = sorted(set(given) - st_disjoint)
        if stray:
            raise ValueError(f"{flag} names species that are not --st-disjoint: {stray} "
                             "(both only steer the ST-disjoint draw)")

    eligible_of: dict[str, dict[str, str]] = {}  # species -> {Sample: st_key}
    report: dict = {"species": {}, "counts": {d: {} for d in drugs}}
    seen: dict[str, str] = {}
    for inp in sorted(species_inputs, key=lambda s: s.name):
        listed = _read_keyed(inp.eligible, ["Sample"], what="eligible genomes")["Sample"].tolist()
        clash = sorted(s for s in listed if s in seen)
        if clash:
            raise ValueError(f"Sample eligible in two species ({inp.name} and {seen[clash[0]]}): {clash[:10]}")
        seen.update(dict.fromkeys(listed, inp.name))
        excluded = sorted(s for s in listed if s in exclusions)
        eligible = [s for s in listed if s not in exclusions]
        qc = _read_keyed(inp.qc, ["Sample", "mlst_scheme", "st"], what="QC table").set_index("Sample")
        no_qc = sorted(set(eligible) - set(qc.index))
        if no_qc:
            raise ValueError(f"{inp.name}: {len(no_qc)} eligible genomes have no QC row: {no_qc[:10]}")
        sub_qc = qc.loc[eligible]
        keys = dict(zip(eligible, _st_keys(sub_qc["mlst_scheme"], sub_qc["st"]), strict=True))
        eligible_of[inp.name] = keys
        report["species"][inp.name] = {
            "n_eligible_listed": len(listed),
            "n_excluded": len(excluded),
            "excluded": excluded,
            "n_eligible": len(eligible),
            "n_untyped": sum(k.endswith(f":{UNTYPED}") for k in keys.values()),
            "holdout_sts": {k: sum(v == k for v in keys.values()) for k in holdout_sts.get(inp.name, [])},
        }

    # A group is one isolate: its eligible members must sit in one species (then one split, below).
    group_species: dict[str, set[str]] = {}
    for sample, group in groups.items():
        if sample in seen and sample not in exclusions:
            group_species.setdefault(group, set()).add(seen[sample])
    spanning = {g: sorted(s) for g, s in group_species.items() if len(s) > 1}
    if spanning:
        raise ValueError(f"group(s) span species: {spanning}")
    unmatched = sorted(set(exclusions) - set(seen))
    if unmatched:
        logger.warning("%d excluded Sample(s) are not eligible in any species (nothing to exclude): %s",
                       len(unmatched), unmatched[:10])
    report["excluded_not_eligible"] = unmatched

    tables_by_species: dict[str, dict[str, pd.DataFrame]] = {}
    for inp in sorted(species_inputs, key=lambda s: s.name):
        keys = eligible_of[inp.name]
        pins: dict[str, str] = {}
        if inp.name in pin_from:
            pins, pin_st, pin_info = read_pins(pin_from[inp.name], inp.name, n_folds=n_folds, fold=fold)
            if pin_info["source_holdout_fraction"] != holdout_fraction:
                logger.warning("%s: the pinned build's holdout_fraction is %s, this build's %s: its holdout stays at its "
                               "own rate and the new genomes make up the rest, so the holdout is not a proportional "
                               "sample (holdout_rate_by_stratum in the manifest)", inp.name,
                               pin_info["source_holdout_fraction"], holdout_fraction)
        if inp.name in all_train:
            assignment = assign_species_genomes_all_train(inp.name, keys)
        elif inp.name in st_disjoint:
            assignment, st_report = assign_species_genomes_st_disjoint(
                inp.name, keys, groups=groups, holdout_fraction=holdout_fraction,
                validate_fraction=validate_fraction, max_st_share=max_st_share, size_bands=size_bands, seed=seed,
                prefer_holdout_sts=prefer_holdout_sts.get(inp.name, ()),
                no_holdout_sts=no_holdout_sts.get(inp.name, ()),
            )
            report["species"][inp.name]["st_disjoint"] = st_report
        else:
            assignment = assign_species_genomes(
                inp.name, keys, holdout_sts=holdout_sts.get(inp.name, ()), groups=groups,
                holdout_fraction=holdout_fraction, n_folds=n_folds, fold=fold, seed=seed, pinned=pins,
            )
        if inp.name in pin_from:
            report["species"][inp.name]["pinned_from"] = _pin_report(assignment, pins, pin_st, pin_info, exclusions)
        labels = read_labels(inp.labels, drugs)
        tables_by_species[inp.name] = drug_tables(assignment, labels, drugs)
        used: dict[str, list[str]] = {}
        for s in sorted(set(keys) & set(groups)):
            used.setdefault(groups[s], []).append(s)
        rep = report["species"][inp.name]
        rep["groups"] = dict(sorted(used.items()))
        rep["genome_splits"] = {s: int((assignment["split"] == s).sum()) for s in SPLIT_VALUES}
        for drug in drugs:
            labelled = set(labels.index[labels[drug].notna()])
            table = tables_by_species[inp.name][drug]
            y = table["ast_label"].astype(float)
            report["counts"][drug][inp.name] = {
                "n_labelled_not_eligible": len(labelled - set(keys)),
                **{s: {"n": int((table["split"] == s).sum()),
                       "n_scoreable": int(((table["split"] == s) & y.isin([0.0, 1.0])).sum()),
                       "n_R": int(((table["split"] == s) & (y == 1.0)).sum())} for s in SPLIT_VALUES},
            }

    tables = {
        drug: pd.concat([tables_by_species[n][drug] for n in sorted(tables_by_species)], ignore_index=True)
        for drug in drugs
    }
    # an --all-train species has no validate or holdout of its own, so the arm's are checked over the union
    for drug, table in tables.items():
        empty = [v for v in ("train", "validate", "holdout") if not (table["split"] == v).any()]
        if empty:
            raise ValueError(f"{drug}: the arm has no {empty} rows at all ({len(table)} rows over "
                             f"{sorted(set(table['species']))}) — every scored species is --all-train?")
    return tables, report


def render_table(table: pd.DataFrame) -> str:
    """The exact CSV text written for a table (newline line ends, every field already a string)."""
    return table[list(TABLE_COLUMNS)].to_csv(index=False, lineterminator="\n")


def assert_same_as(tables: Mapping[str, pd.DataFrame], species: str, other_dir: Path) -> None:
    """Refuse unless ``species``' rows equal its rows in ``other_dir``'s table, for every drug in ``tables``."""
    other_dir = Path(other_dir)
    for drug, table in tables.items():
        path = other_dir / f"{drug}{TABLE_SUFFIX}"
        if not path.exists():
            raise ValueError(f"--assert-same-as {species}={other_dir}: no {path.name} there")
        theirs = pd.read_csv(path, dtype=str, keep_default_na=False)
        if tuple(theirs.columns) != TABLE_COLUMNS:
            raise ValueError(f"{path}: columns {list(theirs.columns)}, expected {list(TABLE_COLUMNS)}")
        ours = pd.read_csv(io.StringIO(render_table(table)), dtype=str, keep_default_na=False)
        theirs = theirs[theirs["species"] == species].reset_index(drop=True)
        ours = ours[ours["species"] == species].reset_index(drop=True)
        if not ours.equals(theirs):
            diff = ours.merge(theirs, how="outer", indicator=True)
            diff = diff[diff["_merge"] != "both"].head(5).to_dict("records")
            raise ValueError(
                f"{drug}: {species} rows differ from {path} ({len(ours)} here vs {len(theirs)} there); "
                f"first differences: {diff}"
            )
        logger.info("%s: %d %s rows equal %s", drug, len(ours), species, path)


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.part")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_arm(out_dir: Path, tables: Mapping[str, pd.DataFrame], manifest: dict, *, overwrite: bool = False) -> None:
    """Write ``<drug>_split.csv`` for every table, then ``split_manifest.json`` (with each table's md5).

    Refuses (writing nothing) if a table exists with different content and ``overwrite`` is false: a new split
    invalidates every model and read-out built on the old one. Always refuses a ``*_split.csv`` already in
    ``out_dir`` for a drug not in ``tables``, which would otherwise sit there looking current.
    """
    out_dir = Path(out_dir)
    rendered = {drug: render_table(t) for drug, t in tables.items()}
    if out_dir.exists():
        foreign = sorted(p.name for p in out_dir.glob(f"*{TABLE_SUFFIX}") if p.name[: -len(TABLE_SUFFIX)] not in tables)
        if foreign:
            raise FileExistsError(f"{out_dir} holds split tables for drugs not in this run: {foreign}")
        changed = [d for d, text in rendered.items()
                   if (out_dir / f"{d}{TABLE_SUFFIX}").exists() and (out_dir / f"{d}{TABLE_SUFFIX}").read_text() != text]
        if changed and not overwrite:
            raise FileExistsError(f"{out_dir}: existing split tables differ for {changed}; a new split invalidates "
                                  "every model trained on the old one — pass --overwrite only if that is intended")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {**manifest, "tables": {}}
    for drug, text in rendered.items():
        path = out_dir / f"{drug}{TABLE_SUFFIX}"
        _atomic_write(path, text)
        manifest["tables"][drug] = {"path": path.name, "md5": hashlib.md5(text.encode()).hexdigest(),
                                    "n_rows": len(tables[drug])}
    _atomic_write(out_dir / MANIFEST_NAME, json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    logger.info("wrote %d split tables + %s -> %s", len(rendered), MANIFEST_NAME, out_dir)


def _counts_frame(report: dict) -> pd.DataFrame:
    rows = [{"drug": d, "species": sp, **{s: c[s]["n"] for s in SPLIT_VALUES}}
            for d, by_sp in report["counts"].items() for sp, c in by_sp.items()]
    return pd.DataFrame(rows)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: build one arm's split tables (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--species", action="append", required=True, metavar="NAME=LABELS,ELIGIBLE,QC",
                    help="repeatable: label sheet (Sample or phenotype-BioSample_ID, + drug columns), eligible "
                         "genomes (Sample), QC table (Sample, mlst_scheme, st)")
    ap.add_argument("--holdout-st", action="append", default=[], metavar="NAME=SCHEME:ST[,…]",
                    help="repeatable: STs of species NAME held out whole (exact ST)")
    ap.add_argument("--exclude", action="append", type=Path, default=[], metavar="TSV",
                    help="repeatable: TSV with Sample, reason; these genomes are not eligible")
    ap.add_argument("--groups", action="append", type=Path, default=[], metavar="CSV",
                    help="repeatable: CSV with Sample, group; a group's genomes share a split")
    ap.add_argument("--drugs", nargs="+", required=True, help="drug label columns (space- or comma-separated)")
    ap.add_argument("--holdout-fraction", type=float, default=0.2)
    ap.add_argument("--st-disjoint", action="append", default=[], metavar="NAME",
                    help="repeatable: assign species NAME so that no ST is in two splits (stratified by clone "
                         "size, big clones held in train, no holdout_st) instead of drawing genomes at random")
    ap.add_argument("--all-train", action="append", default=[], metavar="NAME",
                    help="repeatable: every genome of species NAME goes to train — the extra species of a "
                         "cross-species arm scored on another species' holdout")
    ap.add_argument("--validate-fraction", type=float, default=None,
                    help="--st-disjoint only: validate's genome share (default (1 - holdout_fraction)/n_folds, "
                         "the random draw's own, so the two modes give the same proportions)")
    ap.add_argument("--prefer-holdout-sts", action="append", default=[], metavar="NAME=FILE",
                    help="repeatable, --st-disjoint only: a file of st_key values (one per line, or an st_key "
                         "column) taken into holdout first within each size band — the holdout holds as many "
                         "of them as it can without changing its clone-size profile")
    ap.add_argument("--no-holdout-sts", action="append", default=[], metavar="NAME=FILE",
                    help="repeatable, --st-disjoint only: a file of st_key values barred from holdout; they "
                         "may still be validate or train")
    ap.add_argument("--max-st-share", type=float, default=1.0 / 3.0,
                    help="--st-disjoint only: the most of holdout's (or validate's) genome target that one "
                         "lineage unit may be; this is what keeps the big clones in train")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold", type=int, default=0, help="the fold that becomes validate")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--assert-same-as", action="append", default=[], metavar="NAME=DIR",
                    help="repeatable: refuse unless species NAME's rows equal those in DIR's tables, every drug")
    ap.add_argument("--pin-from", action="append", default=[], metavar="NAME=DIR",
                    help="repeatable: keep DIR's split for every species-NAME genome both builds hold (read at genome "
                         "level from all of DIR's tables) and draw only the rest; DIR must share --n-folds/--fold")
    ap.add_argument("--overwrite", action="store_true", help="replace existing tables whose content differs")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    species = [parse_species_spec(s) for s in args.species]
    drugs = [d.strip() for item in args.drugs for d in item.split(",") if d.strip()]
    holdout_sts = parse_holdout_st_specs(args.holdout_st)
    same_as = []
    for spec in args.assert_same_as:
        name, dirs = _split_name_spec(spec, "--assert-same-as")
        if len(dirs) != 1 or name not in {s.name for s in species}:
            raise SystemExit(f"--assert-same-as {spec!r}: expected NAME=DIR with NAME one of the --species")
        same_as.append((name, Path(dirs[0])))

    pin_from: dict[str, Path] = {}
    for spec in args.pin_from:
        name, dirs = _split_name_spec(spec, "--pin-from")
        if len(dirs) != 1 or name not in {s.name for s in species} or name in pin_from:
            raise SystemExit(f"--pin-from {spec!r}: expected NAME=DIR, NAME one of the --species, once each")
        pin_from[name] = Path(dirs[0])

    st_lists: dict[str, dict[str, Sequence[str]]] = {"prefer": {}, "bar": {}}
    st_list_paths: dict[str, dict[str, Path]] = {"prefer": {}, "bar": {}}
    for which, specs in (("prefer", args.prefer_holdout_sts), ("bar", args.no_holdout_sts)):
        flag = "--prefer-holdout-sts" if which == "prefer" else "--no-holdout-sts"
        for spec in specs:
            name, files = _split_name_spec(spec, flag)
            if len(files) != 1 or name not in {sp.name for sp in species} or name in st_lists[which]:
                raise SystemExit(f"{flag} {spec!r}: expected NAME=FILE, NAME one of the --species, once each")
            st_lists[which][name] = read_st_list(Path(files[0]))
            st_list_paths[which][name] = Path(files[0])

    exclusions = read_sample_map(args.exclude, "reason", sep="\t", what="exclusions")
    groups = read_sample_map(args.groups, "group", sep=",", what="groups")
    tables, report = build_arm(species, drugs, holdout_sts=holdout_sts, exclusions=exclusions, groups=groups,
                               holdout_fraction=args.holdout_fraction, n_folds=args.n_folds, fold=args.fold,
                               seed=args.seed, pin_from=pin_from, st_disjoint=args.st_disjoint,
                               all_train=args.all_train, validate_fraction=args.validate_fraction,
                               max_st_share=args.max_st_share, prefer_holdout_sts=st_lists["prefer"],
                               no_holdout_sts=st_lists["bar"])
    for name, other in same_as:
        assert_same_as(tables, name, other)

    inputs = [{"role": role, "species": s.name, "path": str(p.resolve()), "md5": _md5(p)}
              for s in species for role, p in (("labels", s.labels), ("eligible", s.eligible), ("qc", s.qc))]
    inputs += [{"role": "exclude", "path": str(p.resolve()), "md5": _md5(p)} for p in args.exclude]
    inputs += [{"role": "groups", "path": str(p.resolve()), "md5": _md5(p)} for p in args.groups]
    inputs += [{"role": f"{role}_holdout_sts", "species": name, "path": str(q.resolve()), "md5": _md5(q),
                "n_st_keys": len(st_lists[which][name])}
               for which, role in (("prefer", "prefer"), ("bar", "no"))
               for name, q in st_list_paths[which].items()]
    manifest = {
        "builder": "bacpredict.engine.splits.build_amr_holdout_splits",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "argv": list(sys.argv if argv is None else argv),
        "arguments": {
            "species": [s.name for s in species], "drugs": drugs, "holdout_sts": holdout_sts,
            "holdout_fraction": args.holdout_fraction, "n_folds": args.n_folds, "fold": args.fold,
            "st_disjoint": sorted(set(args.st_disjoint)), "all_train": sorted(set(args.all_train)),
            "validate_fraction": args.validate_fraction, "max_st_share": args.max_st_share,
            "prefer_holdout_sts": {n: len(v) for n, v in st_lists["prefer"].items()},
            "no_holdout_sts": {n: len(v) for n, v in st_lists["bar"].items()},
            "seed": args.seed, "assert_same_as": {n: str(d.resolve()) for n, d in same_as},
            "pin_from": {n: str(d.resolve()) for n, d in pin_from.items()},
        },
        "versions": {"numpy": np.__version__, "pandas": pd.__version__},
        "columns": list(TABLE_COLUMNS),
        "inputs": inputs,
        **report,
    }
    write_arm(args.out_dir, tables, manifest, overwrite=args.overwrite)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(_counts_frame(report).to_string(index=False))
    for name, rep in report["species"].items():
        print(f"{name}: genomes {rep['genome_splits']}; held-out STs {rep['holdout_sts']}; "
              f"excluded {rep['n_excluded']}; groups {len(rep['groups'])}")
        if "st_disjoint" in rep:
            sd = rep["st_disjoint"]
            for d, b in sd["splits"].items():
                print(f"{name}: {d:<9} {b['n_genomes']:>6} genomes (target {b['target_n']:.0f}) in "
                      f"{b['n_units']:>4} lineage units / {b['n_st_keys']:>4} STs; largest unit "
                      f"{b['largest_unit_n']} = {b['largest_unit_share']:.1%} of it")
            print(f"{name}: by clone size " + " | ".join(
                f"{r['band']}: {r['holdout']}/{r['validate']}/{r['train']}" for r in sd["by_size_band"])
                  + "  (holdout/validate/train genomes)")
            print(f"{name}: {sd['n_capped_units']} unit(s) too large for holdout or validate (max_st_share "
                  f"{sd['parameters']['max_st_share']:.3f}); {sd['n_untyped_genomes']} untyped genomes and "
                  f"{sd['n_units_with_untyped']} unit(s) holding one are in train")
        if "pinned_from" in rep:
            pf = rep["pinned_from"]
            print(f"{name}: pinned from {pf['dir']}: {pf['n_pinned_here']} of {pf['n_source']} source genomes here; "
                  f"pinned/new by split {pf['splits_pinned_vs_new']}; source genomes not here "
                  f"{ {k: (v['n_excluded'], v['n_absent']) for k, v in pf['source_not_here'].items()} } "
                  "(excluded, absent)")


if __name__ == "__main__":
    main()
