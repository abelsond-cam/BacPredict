"""How much of the phenotype the ARDaP catalogue itself explains — our normal method, on its calls.

Every embedding read-out (the per-node linear heads, the fine-tune, substitution) is only
interesting against what the catalogue already achieves. This measures that with **the same
estimator**, so the comparison is between feature sets and nothing else: one-hot the catalogue calls
and fit the pinned head (``fit_lr.LOGREG_KW`` — standardise, L2 logistic, ``C=1``, lbfgs, no class
weights) through :func:`bacpredict.engine.segment_amr_lr.fit_lr.fit_one_segment`, the identical
function the per-node screen calls. Selection number: 5-fold out-of-fold AUROC on ``train``.
Reported number: the full-train fit scored on ``holdout``.

The design matrix
-----------------
One column per **catalogue call** — a ``(gene, variant)`` pair ARDaP tags for this drug at the
chosen effect — named ``gyrA:Thr83Ile``. A genome's cell is 1 when ARDaP tagged that exact call in
it, 0 otherwise. So *gyrA* gets a 1/0 at each of its point-mutation spots, *parC* likewise, and a
genome with no hit anywhere is a row of zeros.

An **acquired gene has no variant**: the call is the gene itself, so it is named ``rmtF:present``.
ResFinder names every acquired gene behind the drug in one field with their accessions
(``aac(6')-Il (aac(6')-Il_U13880), rmtF (rmtF_JQ808129)``), which
:func:`bacpredict.apps.pa.ardap_calls_report.split_resfinder` splits into one gene each — the same
features ``apps/pa/ardap_determinant_lr``'s A2 arm builds. ⚠ Taking that field whole instead would
make every *combination* its own column, shared by nobody, and would score near chance for the
aminoglycosides while the table still looked healthy.

Three scopes come out of one run, each a subset of those columns:

=============  ========================================================================
``variant``    one column on its own — one specific mutation, e.g. *gyrA* Thr83Ile
``gene``       every column of one gene — all mutations in *gyrA*
``all``        every column — the whole catalogue for this drug
=============  ========================================================================

**No missing values arise here.** Every genome of the split table gets a row, and a genome ARDaP
never tagged is zeros, not absent — unlike a per-node embedding head, where a genome lacking the
node has no vector at all and the carrier-only fit silently changes which genomes the AUROC is
computed over. That difference is the reason this file exists as the comparator.

⚠ **This is not a ceiling.** It is what *this* catalogue, at *this* effect filter, achieves on
*these* genomes with *this* head. A better catalogue would score higher, and a gene may carry signal
the catalogue does not describe.

⚠ **A one-column head is monotone in its column**, so a ``variant`` scope AUROC equals that
variant's plain indicator AUROC. That is the point: it is the same number, produced by the same code
path as every multi-column head, rather than by a second implementation that could drift.

Reproduce
---------
::

    python -m bacpredict.apps.pa.fit_catalogue_call_heads \
        --hit-tags results/IG_attribution/psa/ardap/inputs/ardap_hit_tags.parquet \
        --drug ciprofloxacin \
        --split-table results/IG_attribution/psa/inputs/splits/ciprofloxacin_split.csv \
        --out results/linear_heads/psa/ciprofloxacin/catalogue_call_head_auroc.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.apps.pa.ardap_calls_report import DRUGS, split_resfinder
from bacpredict.engine.segment_amr_lr.fit_lr import fit_one_segment
from bacpredict.engine.splits.load_splits import load_splits

logger = logging.getLogger(__name__)

#: Separator between gene and variant in a feature column name.
CALL_SEP = ":"

#: The variant part of a call that is a gene being present rather than a change within one. An acquired
#: ResFinder gene has no variant: the call IS the gene. Dropping those rows for want of a variant would
#: silently delete the dominant mechanism for the aminoglycosides and much of the beta-lactams.
PRESENT = "present"

#: Which of ARDaP's direction tags become features. **The standard is all three** (David, 2026-12-11).
#: A tag is ``<DRUG><direction>`` — ``CIPr``, ``CAZi``, ``TOBs`` — so this says which determinants may be
#: columns, not how any genome is called: the head is fitted, and an ``s`` column is free to take a
#: negative coefficient. ``i`` is where the difference lies (``s`` moves nothing above 0.007 on any drug):
#: on ceftazidime the 16 ``i`` determinants, led by ampD loss, are worth 0.067 of holdout AUROC.
EFFECTS = ("r", "i", "s")

#: Scope names, in output order.
SCOPES = ("variant", "gene", "all")


def catalogue_call_matrix(
    tags: pd.DataFrame,
    drug: str,
    universe: list[str],
    *,
    effects: tuple[str, ...] = EFFECTS,
    genes: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """One-hot the catalogue calls: genomes x ``gene:variant``, 1 where ARDaP tagged that call.

    Parameters
    ----------
    tags : pandas.DataFrame
        ARDaP hit tags: ``Sample``, ``gene``, ``variant``, ``drug``, ``effect``.
    drug : str
        Our drug name; mapped to ARDaP's abbreviation through
        :data:`bacpredict.apps.pa.ardap_calls_report.DRUGS`.
    universe : list of str
        Every genome that gets a row, in this order. A genome absent from ``tags`` is a row of
        zeros — the tag table holds only genomes with at least one hit, so the universe is what
        stops the zero class from silently shrinking.
    effects : tuple of str, optional
        Which direction tags may become columns. Default :data:`EFFECTS`, all three.
    genes : tuple of str, optional
        Restrict to these genes (case-insensitive). Default: every gene tagged for the drug.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``Sample`` in ``universe`` order; float columns named ``gene:variant``, sorted.

    Raises
    ------
    KeyError
        If ``drug`` is not one of the ARDaP drugs.
    """
    if drug not in DRUGS:
        raise KeyError(f"unknown drug {drug!r}; expected one of {sorted(DRUGS)}")
    abbr = DRUGS[drug]

    hits = tags[(tags["drug"].astype(str) == abbr) & (tags["effect"].astype(str).isin(effects))].copy()
    hits["gene"] = hits["gene"].fillna("").astype(str)
    hits["variant"] = hits["variant"].fillna("").astype(str)
    hits["Sample"] = hits["Sample"].astype(str)
    # ResFinder files every acquired gene behind the drug in ONE field, accessions and all
    # ("aac(6')-Il (aac(6')-Il_U13880), rmtF (rmtF_JQ808129)"). Taken whole, each combination of genes is its
    # own column carried by a handful of genomes, and nothing is shared between them; split into one row per
    # gene, which is what `ardap_determinant_lr`'s A2 arm already does, so the two are on the same features.
    if "source" in hits.columns:
        hits = split_resfinder(hits)
        hits["gene"] = hits["gene"].fillna("").astype(str).str.strip()
    if genes is not None:
        wanted = {g.casefold() for g in genes}
        hits = hits[hits["gene"].str.casefold().isin(wanted)]
    hits = hits[hits["gene"].str.len() > 0]

    variant = hits["variant"].str.strip()
    hits["call"] = hits["gene"] + CALL_SEP + variant.where(variant.str.len() > 0, PRESENT)
    hits = hits.drop_duplicates(["Sample", "call"])
    columns = sorted(hits["call"].unique())
    matrix = pd.DataFrame(0.0, index=pd.Index(universe, name="Sample"), columns=columns)
    if columns:
        present = hits[hits["Sample"].isin(set(universe))]
        if len(present):
            # .loc with paired lists would need an aligned reindex; build positionally instead.
            row_of = {s: i for i, s in enumerate(universe)}
            col_of = {c: i for i, c in enumerate(columns)}
            values = matrix.to_numpy()
            values[[row_of[s] for s in present["Sample"]], [col_of[c] for c in present["call"]]] = 1.0
            matrix = pd.DataFrame(values, index=matrix.index, columns=columns)
    return matrix


def feature_sets(columns: list[str], *, scopes: tuple[str, ...] = SCOPES) -> list[tuple[str, str, list[str]]]:
    """Enumerate ``(scope, name, columns)`` — one specific call, one gene's calls, every call.

    Parameters
    ----------
    columns : list of str
        Column names of the design matrix (``gene:variant``).
    scopes : tuple of str, optional
        Which of :data:`SCOPES` to emit.

    Returns
    -------
    list of tuple
        ``(scope, feature_set name, member columns)``, variants first, then genes, then ``all``.
    """
    sets: list[tuple[str, str, list[str]]] = []
    if "variant" in scopes:
        sets += [("variant", c, [c]) for c in columns]
    if "gene" in scopes:
        by_gene: dict[str, list[str]] = {}
        for c in columns:
            by_gene.setdefault(c.split(CALL_SEP, 1)[0], []).append(c)
        sets += [("gene", g, cols) for g, cols in sorted(by_gene.items())]
    if "all" in scopes and columns:
        sets.append(("all", "all_calls", list(columns)))
    return sets


def score_feature_sets(
    matrix: pd.DataFrame,
    label_map: dict[str, int],
    train_ids: list[str],
    holdout_ids: list[str],
    sets: list[tuple[str, str, list[str]]],
    *,
    n_folds: int = 5,
    seed: int = 1,
) -> pd.DataFrame:
    """Fit the pinned head on each feature set; out-of-fold AUROC on train, AUROC on holdout.

    Parameters
    ----------
    matrix : pandas.DataFrame
        The one-hot design matrix, indexed by Sample.
    label_map : dict
        ``Sample -> 0/1`` from :func:`bacpredict.engine.splits.load_splits.load_splits`.
    train_ids, holdout_ids : list of str
        The split table's own ids. The fit set is ``train``; ``holdout`` is scored once.
    sets : list of tuple
        From :func:`feature_sets`.
    n_folds : int, optional
        Folds of the out-of-fold selection AUROC. Default 5.
    seed : int, optional
        Fold seed. Default 1.

    Returns
    -------
    pandas.DataFrame
        One row per feature set: ``scope``, ``feature_set``, ``n_features``, ``n_train``,
        ``n_train_resistant``, ``n_carriers_train``, ``oof_auroc``, ``n_holdout``,
        ``n_holdout_resistant``, ``n_carriers_holdout``, ``holdout_auroc``, ``status``.
    """
    ids = [s for s in list(train_ids) + list(holdout_ids) if s in label_map and s in matrix.index]
    eval_ids = set(holdout_ids)
    y = np.array([label_map[s] for s in ids], dtype=int)
    block = matrix.loc[ids]
    in_train = np.array([s not in eval_ids for s in ids], dtype=bool)

    rows = []
    for scope, name, cols in sets:
        x = block[cols].to_numpy(dtype=np.float32)
        carriers = x.max(axis=1) > 0
        fitted = fit_one_segment(ids, x, y, n_folds=n_folds, seed=seed, eval_ids=eval_ids)
        rows.append({
            "scope": scope,
            "feature_set": name,
            "n_features": len(cols),
            "n_train": int(in_train.sum()),
            "n_train_resistant": int(y[in_train].sum()),
            "n_carriers_train": int(carriers[in_train].sum()),
            "oof_auroc": float(fitted["auroc"]) if fitted else float("nan"),
            "n_holdout": int((~in_train).sum()),
            "n_holdout_resistant": int(y[~in_train].sum()),
            "n_carriers_holdout": int(carriers[~in_train].sum()),
            "holdout_auroc": float(fitted["eval_auroc"]) if fitted else float("nan"),
            "status": "ok" if fitted else "single_class_train",
        })
    frame = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(SCOPES)}
    return frame.sort_values(["scope", "holdout_auroc"],
                             key=lambda c: c.map(order) if c.name == "scope" else c,
                             ascending=[True, False]).reset_index(drop=True)


def main() -> None:
    """CLI entry point — write the catalogue-call head table for one drug."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hit-tags", type=Path, required=True, help="ardap_hit_tags.parquet.")
    parser.add_argument("--drug", required=True, choices=sorted(DRUGS), help="Our drug name.")
    parser.add_argument("--split-table", type=Path, required=True,
                        help="<drug>_split.csv — read through load_splits, the one holdout authority.")
    parser.add_argument("--species", default=None, help="Species filter of the split table, if it has one.")
    parser.add_argument("--genes", nargs="+", default=None,
                        help="Restrict the matrix to these genes. Default: every gene tagged for the drug.")
    parser.add_argument("--effect", nargs="+", default=list(EFFECTS),
                        help="Which direction tags may become columns. Default r i s, the standard. "
                             "Pass 'r' for resistance determinants alone.")
    parser.add_argument("--n-folds", type=int, default=5, help="Folds of the out-of-fold AUROC. Default 5.")
    parser.add_argument("--seed", type=int, default=1, help="Fold seed. Default 1.")
    parser.add_argument("--out", type=Path, required=True, help="Where the AUROC table is written.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    label_map, train_ids, _validate_ids, holdout_ids = load_splits(args.split_table, species=args.species)
    universe = [s for s in list(train_ids) + list(holdout_ids) if s in label_map]
    tags = pd.read_parquet(args.hit_tags)
    matrix = catalogue_call_matrix(tags, args.drug, universe,
                                   effects=tuple(args.effect),
                                   genes=tuple(args.genes) if args.genes else None)
    sets = feature_sets(list(matrix.columns))
    frame = score_feature_sets(matrix, label_map, train_ids, holdout_ids, sets,
                               n_folds=args.n_folds, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    manifest = {
        "analysis": "fit_catalogue_call_heads",
        "hit_tags": str(args.hit_tags),
        "drug": args.drug,
        "ardap_drug_code": DRUGS[args.drug],
        "effects": args.effect,
        "genes": args.genes,
        "split_table": str(args.split_table),
        "species": args.species,
        "head": "StandardScaler -> LogisticRegression(C=1, lbfgs, no class_weight)",
        "selection_metric": f"{args.n_folds}-fold out-of-fold AUROC on train",
        "reported_metric": "full-train fit scored on holdout",
        "seed": args.seed,
        "n_calls": int(matrix.shape[1]),
        "n_train": int(len([s for s in train_ids if s in label_map])),
        "n_holdout": int(len([s for s in holdout_ids if s in label_map])),
        "n_feature_sets": len(sets),
    }
    args.out.with_name(f"{args.out.stem}_manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("wrote %s (%d calls, %d feature sets)", args.out, matrix.shape[1], len(sets))
    for scope in SCOPES:
        block = frame[frame["scope"] == scope].head(6)
        if len(block):
            logger.info("\n%s", block.to_string(index=False))


if __name__ == "__main__":
    main()
