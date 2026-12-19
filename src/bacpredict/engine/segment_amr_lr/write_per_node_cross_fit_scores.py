"""Layer 1 of the two-layer gene head: one ridge head per Nuna node, written out as a score matrix.

For every node carried by more than ``--min-prevalence`` of the **train** genomes, fit that gene's own
logistic head on its zero-imputed embedding and write one logit per genome:

* a **train** genome's logit is *out-of-fold* — from a head fitted on the other folds of train, so no head
  has seen the genome it scores;
* every other genome's (validate, holdout, ``holdout_st``) is from the head fitted on all of train.

The result is ``logit[genome, node]``, the only input the second layer needs
(:mod:`bacpredict.engine.segment_amr_lr.fit_layered_gene_head`). The per-node screen
(:mod:`.per_segment_lr`) fits the same heads on the same folds and keeps only their AUROCs; this keeps the
scores, at a penalty the caller names. Design and argument:
``apps/pa/gene_subset_prediction_methods.md`` §14.

Three things this module is careful about:

* **The floor is measured on train only.** ``sweep_core_prevalence`` counts carriers over the fit genomes
  and never over a scored one, so validate and the holdouts take no part in choosing which genes enter.
* **Every node gets the same folds.** All nodes are fitted over the same genomes in the same order, and
  the folds depend only on the labels, that order and the seed — so row *i* is held out of every column's
  head at once, which is what makes the columns usable side by side.
* **The splits come from the one reader.** ``load_splits`` / ``load_split_ids``, never a filter by hand.

Output (``<out_dir>/per_node_cross_fit_logits_<drug>_c<C>.npz`` and a ``.manifest.json`` beside it)::

    logit             float32 [n_genomes, n_nodes]
    node_ids          int64   [n_nodes]      ascending
    sample_ids        str     [n_genomes]    train first, in split-table order
    split             str     [n_genomes]    train | validate | holdout | holdout_st
    label             int8    [n_genomes]
    n_train_carriers  int32   [n_nodes]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from bacpredict.engine.embedding.node_major_store import MultiNodeMajorStore
from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
from bacpredict.engine.embedding.segment_embedding_extractor import collect_core_subset, sweep_core_prevalence
from bacpredict.engine.embedding.segment_locator import EMBEDDING_STORES, NunaNodeLocator
from bacpredict.engine.segment_amr_lr.fit_lr import LOGREG_KW, cross_fit_segment_logits, zero_imputed_matrix
from bacpredict.engine.segment_amr_lr.node_set_mean_lr import _git_sha, _md5
from bacpredict.engine.segment_amr_lr.st_resampling import unit_of_genome
from bacpredict.engine.splits.load_splits import load_split_annotation, load_split_ids, load_splits

logger = logging.getLogger(__name__)

#: The splits whose genomes are scored by the full-fit head and never fitted on, in output order.
SCORED_SPLITS = ("validate", "holdout", "holdout_st")


def scores_path(out_dir: Path, drug: str, c: float, tag: str | None = None) -> Path:
    """Where the score matrix for one layer-1 penalty is written.

    ``tag`` names a variant that is the same cohort at the same ``c`` but a different layer 1 — a
    resample's fit set, or ST-grouped folds — so it cannot share a file with the run of record.
    """
    stem = f"per_node_cross_fit_logits_{drug}_c{c:g}"
    return Path(out_dir) / f"{stem}_{tag}.npz" if tag else Path(out_dir) / f"{stem}.npz"


@dataclass
class SweptBand:
    """One split table's genomes, and the nodes its train genomes carry in a prevalence band."""

    label_map: dict[str, int]
    split_of: dict[str, str]
    sweep_ids: list[str]
    locator: NunaNodeLocator
    nuna_summary: dict
    nodes: list[str]
    carriers: dict[str, int]
    n_nodes_seen_in_train: int


def sweep_train_band(
    *,
    split_table: Path,
    nuna_assignments: Path,
    embed_dir: Path,
    min_prevalence: float,
    max_prevalence: float = 1.0,
    store_kind: str = "esm",
    extra_stores: tuple[tuple[Path, str], ...] = (),
    species: str | None = None,
    nodes: list[int] | None = None,
) -> SweptBand:
    """Read the splits through the one reader and find the nodes in the train-prevalence band.

    ``sweep_ids`` is train first, then the scored splits in :data:`SCORED_SPLITS` order. ``nodes`` is the
    band's node keys in ascending order, or exactly the named ``nodes`` when given (each must be carried
    single-copy by some train genome). Shared by layer 1 and by the node block store, so both admit the
    same nodes over the same genomes.
    """
    label_map, train_ids, validate_ids, holdout_ids = load_splits(split_table, species=species)
    by_split = {"train": train_ids, "validate": validate_ids, "holdout": holdout_ids,
                "holdout_st": load_split_ids(split_table, "holdout_st", species=species)}
    split_of: dict[str, str] = {}
    for name, ids in by_split.items():
        for s in ids:
            if s in split_of:
                raise ValueError(f"{s} is in both {split_of[s]!r} and {name!r} of {split_table}")
            split_of[s] = name
    scored_ids = [s for name in SCORED_SPLITS for s in by_split[name]]
    sweep_ids = [*train_ids, *scored_ids]

    assignments = load_nuna_assignments(nuna_assignments, genomes=sweep_ids)
    locator = NunaNodeLocator(embed_dir=Path(embed_dir), assignments=assignments, store_kind=store_kind,
                              extra_stores=tuple(extra_stores))
    core, prevalence = sweep_core_prevalence(
        locator, sweep_ids, eval_ids=set(scored_ids), min_prevalence=min_prevalence,
        max_prevalence=max_prevalence, id_column="node_id",
    )
    carriers = dict(zip(prevalence["node_id"].astype(str), prevalence["n_single_copy"].astype(int), strict=True))
    if nodes is not None:
        requested = {str(n) for n in nodes}
        missing = sorted(requested - set(carriers), key=int)
        if missing:
            raise ValueError(f"nodes carried single-copy by no train genome: {missing[:10]}")
        core = requested
    core_sorted = sorted(core, key=int)
    if not core_sorted:
        raise ValueError(f"no node in the train-prevalence band ({min_prevalence}, {max_prevalence}]")
    return SweptBand(label_map=label_map, split_of=split_of, sweep_ids=sweep_ids, locator=locator,
                     nuna_summary=assignments.summary(), nodes=core_sorted, carriers=carriers,
                     n_nodes_seen_in_train=int(len(prevalence)))


def _cross_fit_one_node(
    present_ids: list[str],
    x_present: np.ndarray,
    read_ids: list[str],
    y_fit: np.ndarray,
    is_fit: np.ndarray,
    *,
    c: float,
    n_folds: int,
    seed: int,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int] | None:
    """One node's logit for every read genome: out-of-fold where fitted, full-fit elsewhere."""
    x = zero_imputed_matrix(present_ids, x_present, read_ids, x_present.shape[1])
    out = cross_fit_segment_logits(x[is_fit], y_fit, x[~is_fit], c=c, n_folds=n_folds, seed=seed,
                                   groups=groups)
    if out is None:
        return None
    logit = np.empty(len(read_ids), dtype=np.float32)
    logit[is_fit] = out["oof_logit"]
    logit[~is_fit] = out["score_logit"]
    return logit, out["n_fits"], out["n_hit_iteration_cap"]


def run(
    *,
    split_table: Path,
    nuna_assignments: Path,
    embed_dir: Path,
    out_dir: Path,
    drug: str,
    c: float,
    min_prevalence: float,
    n_folds: int,
    seed: int,
    max_prevalence: float = 1.0,
    store_kind: str = "esm",
    extra_stores: tuple[tuple[Path, str], ...] = (),
    store_dtype: str = "float32",
    segment_batch_size: int = 500,
    n_jobs: int = 1,
    species: str | None = None,
    nodes: list[int] | None = None,
    fit_ids: list[str] | None = None,
    fold_group_column: str | None = None,
    tag: str | None = None,
    node_store: list[Path] | None = None,
) -> dict:
    """Cross-fit every in-band node's head and write the score matrix.

    Parameters
    ----------
    split_table, nuna_assignments, embed_dir
        The drug's split table, the Nuna assignment parquet, and the per-protein store it indexes.
    out_dir, drug
        Where the matrix goes and the drug that names it.
    c
        Inverse ridge strength of every node's head (layer 1's C).
    min_prevalence, max_prevalence
        The single-copy prevalence band ``(min, max]`` over the **train** genomes.
    n_folds, seed
        Cross-fit folds and the fold-assignment seed.
    store_kind, store_dtype
        Which per-protein store the vectors come from, and the precision they are held at.
    node_store
        Node-major mirrors of the same per-protein stores, in column order
        (:mod:`bacpredict.engine.embedding.node_major_store`). Given these, a batch's vectors are read
        from the mirror instead of by scanning every genome's file, which is the same numbers and about
        twenty times less wall. The mirrors must be the ones built from ``embed_dir`` and the extra
        stores, in that order; the manifest records which were read.
    extra_stores
        Further ``(embed_dir, store_kind)`` stores concatenated onto the first, so a node's vector is
        the gene's vector in every store end to end. ``(..., "bacformer")`` beside an ESM ``embed_dir``
        is the 1,920-column ESM-plus-Bacformer arm. A genome any store misaligns on is skipped whole.
    segment_batch_size
        Nodes materialised at once: one scan of the genomes per batch, only that batch's matrices held.
    n_jobs
        Worker processes for the per-node fits.
    species
        Keep only this species' rows of the split table, as :func:`load_splits` does.
    nodes
        Fit exactly these nodes instead of the band (a small run or a test); they must still be carried
        single-copy by some train genome.
    fit_ids
        Fit on exactly these train genomes instead of all of them — one resample's draw. Must be a subset
        of train. The train genomes left out are fitted on by nothing and scored by the full-fit head, as
        the read-outs are, and are written with the split name ``train_heldout``: that resample's
        zero-shot lineages. The prevalence band is still measured over **all** of train, so every
        resample admits the same nodes and their selection frequencies are comparable.
    fold_group_column
        A column of the split table, ``st_key`` above all. Given, no value of it spans two cross-fit
        folds, so no genome is scored by a head that saw another member of its lineage; an untyped
        genome is a group of its own. ``None`` keeps the ungrouped folds of the run of record.
    tag
        Names the output file where this is a variant of the run of record at the same ``c``.

    Returns
    -------
    dict
        The manifest, also written beside the matrix.
    """
    out_dir = Path(out_dir)
    dest = scores_path(out_dir, drug, c, tag)
    manifest_path = dest.with_suffix(".manifest.json")
    split_md5 = _md5(Path(split_table))
    if manifest_path.exists():
        seen = json.loads(manifest_path.read_text()).get("split_table_md5")
        if seen != split_md5:
            raise ValueError(
                f"{dest} was written from a split table with md5 {seen}, not {split_md5} ({split_table}). "
                "Two cohorts cannot share an output directory: give this one its own."
            )

    band = sweep_train_band(
        split_table=split_table, nuna_assignments=nuna_assignments, embed_dir=embed_dir,
        min_prevalence=min_prevalence, max_prevalence=max_prevalence, store_kind=store_kind,
        extra_stores=tuple(extra_stores), species=species, nodes=nodes,
    )
    label_map, split_of, sweep_ids, locator = band.label_map, band.split_of, band.sweep_ids, band.locator
    core_sorted, carriers = band.nodes, band.carriers

    # A resample fits on part of train. The rest of train becomes `train_heldout`: scored by the full-fit
    # head like a read-out, never fitted on. The band above was still measured over ALL of train, so every
    # resample offers layer 2 the same genes and their selection frequencies share one denominator.
    train_ids = [s for s in sweep_ids if split_of[s] == "train"]
    if fit_ids is not None:
        fit_set = set(fit_ids)
        not_train = sorted(fit_set - set(train_ids))
        if not_train:
            raise ValueError(f"{len(not_train)} genomes to fit on are not train genomes of {split_table} "
                             f"(e.g. {not_train[:5]})")
        if not fit_set:
            raise ValueError("an empty fit set")
        split_of = {s: ("train_heldout" if split_of[s] == "train" and s not in fit_set else split_of[s])
                    for s in split_of}
    unit_of: dict[str, str] | None = None
    if fold_group_column is not None:
        annotation = load_split_annotation(split_table, fold_group_column, species=species)
        unit_of = unit_of_genome(annotation, train_ids)
    logger.info("layer 1: %d nodes to fit (band (%s, %s] over train, or named), C=%s, %d folds, seed %d, "
                "%d of %d train genomes fitted on, folds grouped by %s",
                len(core_sorted), min_prevalence, max_prevalence, c, n_folds, seed,
                len(fit_ids) if fit_ids is not None else len(train_ids), len(train_ids),
                fold_group_column or "nothing")

    mirrors = MultiNodeMajorStore.open(list(node_store)) if node_store else None
    if mirrors is not None:
        # The mirror already knows which genomes it could read, so read_ids is settled before the first
        # batch instead of being discovered by it. Everything downstream is unchanged.
        mirror_read_ids = mirrors.readable(sweep_ids)
        logger.info("layer 1: reading %d node-major mirrors (%d columns) for %d of %d genomes",
                    len(mirrors.stores), mirrors.dim, len(mirror_read_ids), len(sweep_ids))

    def collect(subset: set[str]) -> tuple[dict[str, tuple[list[str], np.ndarray]], list[str]]:
        """One batch's nodes: from the mirrors where there are any, else by scanning every genome."""
        if mirrors is not None:
            return mirrors.collect(subset, mirror_read_ids), mirror_read_ids
        return collect_core_subset(locator, sweep_ids, subset, store_dtype=store_dtype)

    n_batches = math.ceil(len(core_sorted) / segment_batch_size)
    read_ids: list[str] = []
    is_fit = np.empty(0, dtype=bool)
    y_fit = np.empty(0, dtype=int)
    fold_groups: np.ndarray | None = None
    columns: dict[str, np.ndarray] = {}
    n_fits = n_capped = 0
    embedding_width = 0
    for bi in range(n_batches):
        subset = set(core_sorted[bi * segment_batch_size : (bi + 1) * segment_batch_size])
        matrices, batch_read_ids = collect(subset)
        for _ids, _x in matrices.values():  # the stores' widths laid end to end; the same in every batch
            width = int(np.asarray(_x).shape[1])
            if embedding_width and width != embedding_width:
                raise RuntimeError(f"a node's vector is {width} wide, not {embedding_width}: the stores "
                                   "disagree on width, so a column means a different thing per node")
            embedding_width = width
        if not read_ids:  # identical across batches: every readable swept genome, in sweep order
            read_ids = batch_read_ids
            is_fit = np.array([split_of[s] == "train" for s in read_ids], dtype=bool)
            y_fit = np.array([label_map[s] for s in read_ids], dtype=int)[is_fit]
            if unit_of is not None:
                fold_groups = np.array([unit_of[s] for s, f in zip(read_ids, is_fit, strict=True) if f],
                                       dtype=object)
        elif batch_read_ids != read_ids:
            raise RuntimeError("the readable genomes changed between two scans of the same store")
        keys = sorted(matrices, key=int)
        results = Parallel(n_jobs=n_jobs)(
            delayed(_cross_fit_one_node)(
                matrices[k][0], matrices[k][1], read_ids, y_fit, is_fit, c=c, n_folds=n_folds, seed=seed,
                groups=fold_groups)
            for k in keys
        )
        for k, res in zip(keys, results, strict=True):
            if res is None:
                continue
            columns[k], fits, capped = res
            n_fits += fits
            n_capped += capped
        logger.info("layer 1 batch %d/%d: %d nodes fitted (%d/%d cumulative)",
                    bi + 1, n_batches, len(keys), len(columns), len(core_sorted))
        del matrices, results

    node_order = sorted(columns, key=int)
    if not node_order:
        raise RuntimeError("no node could be fitted: the train labels are single-class or too few to fold")
    logit = np.column_stack([columns[k] for k in node_order]).astype(np.float32)
    if not np.isfinite(logit).all():
        raise RuntimeError("non-finite logits in the score matrix")
    splits = np.array([split_of[s] for s in read_ids])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        dest,
        logit=logit,
        node_ids=np.array([int(k) for k in node_order], dtype=np.int64),
        sample_ids=np.array(read_ids, dtype=str),
        split=splits.astype(str),
        label=np.array([label_map[s] for s in read_ids], dtype=np.int8),
        n_train_carriers=np.array([carriers[k] for k in node_order], dtype=np.int32),
    )
    manifest = {
        "analysis": "write_per_node_cross_fit_scores",
        "drug": drug,
        "scores": str(dest),
        "split_table": str(split_table),
        "split_table_md5": split_md5,
        "species": species,
        "nuna": band.nuna_summary,
        "embed_dir": str(embed_dir),
        "store_kind": store_kind,
        # Every store's kind in column order, and the width they come to. One element is the plain arm;
        # ["esm", "bacformer"] at 1,920 columns is the concatenated arm. A reader that compares two
        # matrices must compare these, not just the drug and C: they are what makes the arms different.
        "store_kinds": list(locator.store_kinds),
        "extra_stores": [[str(d), k] for d, k in extra_stores],
        "node_store": [str(d) for d in node_store] if node_store else None,
        "embedding_width": int(embedding_width),
        "store_dtype": store_dtype,
        "c": c,
        "head": f"StandardScaler + LogisticRegression(ridge, {LOGREG_KW['solver']}, "
                f"max_iter={LOGREG_KW['max_iter']}), logit incl. intercept",
        "n_folds": n_folds,
        "seed": seed,
        "min_prevalence": min_prevalence,
        "max_prevalence": max_prevalence,
        "prevalence_measured_on": "train",
        "named_nodes": sorted(int(n) for n in nodes) if nodes is not None else None,
        "n_nodes_seen_in_train": band.n_nodes_seen_in_train,
        "n_nodes_fitted": len(node_order),
        "n_genomes_swept": len(sweep_ids),
        "n_genomes_read": len(read_ids),
        "n_genomes_unreadable": len(sweep_ids) - len(read_ids),
        "n_by_split": {name: int((splits == name).sum())
                       for name in ("train", "train_heldout", *SCORED_SPLITS)},
        "out_of_fold_rows": "train",
        "tag": tag,
        "fit_ids_given": fit_ids is not None,
        "n_train_fitted_on": int(is_fit.sum()),
        "n_train_held_out": int((splits == "train_heldout").sum()),
        "fold_group_column": fold_group_column,
        "n_fold_groups": None if fold_groups is None else int(len(set(fold_groups.tolist()))),
        "n_fits": n_fits,
        "n_fits_hit_iteration_cap": n_capped,
        "git_sha": _git_sha(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("wrote %s: %d genomes x %d nodes; %d of %d fits hit the iteration cap",
                dest, logit.shape[0], logit.shape[1], n_capped, n_fits)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """CLI. The statistical settings have no defaults: an unset one would make two runs incomparable."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--split-table", type=Path, required=True)
    p.add_argument("--nuna-assignments", type=Path, required=True)
    p.add_argument("--embed-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drug", required=True)
    p.add_argument("--c", type=float, required=True, help="Inverse ridge strength of every node's head.")
    p.add_argument("--min-prevalence", type=float, required=True,
                   help="Fit nodes carried single-copy by MORE than this share of the train genomes.")
    p.add_argument("--max-prevalence", type=float, default=1.0)
    p.add_argument("--n-folds", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--store-kind", choices=["esm", "baclm", "bacformer"], default="esm")
    p.add_argument("--extra-store", action="append", default=[], metavar="DIR:KIND",
                   help="Another per-protein store whose columns are concatenated onto --embed-dir's, "
                        "repeatable and applied in order: '/path/to/bacformer_frozen:bacformer' beside an "
                        "ESM --embed-dir gives the 1,920-column arm. Every store must index the same flat "
                        "protein order; a genome any of them misaligns on is skipped whole.")
    p.add_argument("--store-dtype", default="float32")
    p.add_argument("--segment-batch-size", type=int, default=500)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--species", default=None)
    p.add_argument("--fit-ids-file", type=Path, default=None,
                   help="One train Sample per line: fit on exactly these. The rest of train is scored, "
                        "never fitted on, and written as train_heldout.")
    p.add_argument("--fold-group-column", default=None,
                   help="A split-table column (st_key) no value of which may span two cross-fit folds.")
    p.add_argument("--tag", default=None, help="Names the output file where this is a variant at the same C.")
    p.add_argument("--nodes", type=int, nargs="*", default=None,
                   help="Fit exactly these node ids instead of the prevalence band.")
    p.add_argument("--node-store", type=Path, nargs="*", default=None,
                   help="Node-major mirrors of --embed-dir and each --extra-store, in that column order. "
                        "Read the vectors from these instead of scanning every genome's file: the same "
                        "numbers, about twenty times less wall. Built by "
                        "bacpredict.engine.embedding.node_major_store.")
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    extra_stores = []
    for spec in args.extra_store:
        directory, _, kind = spec.rpartition(":")
        if not directory or kind not in EMBEDDING_STORES:
            raise SystemExit(f"--extra-store {spec!r} is not DIR:KIND with KIND in "
                             f"{sorted(EMBEDDING_STORES)}")
        extra_stores.append((Path(directory), kind))
    run(
        split_table=args.split_table, nuna_assignments=args.nuna_assignments, embed_dir=args.embed_dir,
        out_dir=args.out_dir, drug=args.drug, c=args.c, min_prevalence=args.min_prevalence,
        max_prevalence=args.max_prevalence, n_folds=args.n_folds, seed=args.seed, store_kind=args.store_kind,
        extra_stores=tuple(extra_stores), store_dtype=args.store_dtype, segment_batch_size=args.segment_batch_size, n_jobs=args.n_jobs,
        species=args.species, nodes=args.nodes or None,
        fit_ids=(args.fit_ids_file.read_text().split() if args.fit_ids_file else None),
        fold_group_column=args.fold_group_column, tag=args.tag, node_store=args.node_store or None,
    )


if __name__ == "__main__":
    # Under ``python -m`` this file is ``__main__``, and joblib ships a function defined there to its workers
    # by value: every name the function uses is then looked up in the worker's own ``__main__``, which is
    # not this module (scipy's ``expit`` was not found there, and every fit died). Run the importable copy,
    # whose functions are shipped by name.
    from bacpredict.engine.segment_amr_lr import write_per_node_cross_fit_scores as _importable

    _importable.main()
