r"""One logistic head on the MEAN of a chosen SET of Nuna nodes — the gene-subset arm.

:mod:`bacpredict.engine.segment_amr_lr.per_segment_lr` fits one head per node and ranks them. This
module fits **one head on one set of nodes**, pooled to a single vector per genome, and asks a
different question: *does restricting what is pooled recover signal that a whole-genome mean buries?*

A Bacformer genome head averages every protein in the genome — about 6,400 in *P. aeruginosa* — so a
determinant enters at a weight of roughly 1/6,400 with the rest contributing variance that is not
about the drug. The arms here shrink that denominator: one gene, three genes, the top hundred, and
the whole genome as the comparator. The argument, the cohort and the read-outs are
``apps/pa/gene_subset_prediction_methods.md``; **state and results live only in PROJECT_STATE.md.**

A gene is a **Nuna node**, never an annotation symbol: a node is a set of syntelogues (homology *and*
genomic context) carrying at most one gene per genome, so "the same gene" means the same thing in
every assembly. The assignment table is read by
:mod:`bacpredict.engine.embedding.nuna_assignments`, whose ``flat_index`` is the protein's position
in the genome's flat protein order and therefore row *i* of the per-protein store. ⛔ **That shared
index is the whole contract**, and the store it was built on is part of it: a Nuna table built on a
pseudogene-inclusive store, read against a store without them, gives every node a neighbouring
gene's vector and raises no error. :func:`~bacpredict.engine.embedding.segment_locator.read_embedding_rows`
is what catches it — it returns ``None`` unless the store's real-protein row count is exactly the
assignment's protein count, so a misaligned genome is skipped and counted, never read.

Absence, and the denominator
----------------------------
For node set ``S`` and genome ``g``, over ``present(g) = S ∩ nodes(g)``:

* ``fixed`` (the default) — ``Σ v_n / |S|``. An absent gene contributes a zero vector and pulls the
  mean toward the origin, so **presence/absence is encoded** beside sequence variation. This is the
  set-valued form of the ``impute_absent_zero`` mode that is already the ranking mode of record.
* ``present`` — ``Σ v_n / |present(g)|``. Sequence variance only, blind to presence. A genome
  carrying none of ``S`` has no vector at all under this rule and is given the zero vector, which is
  the only defined choice and is counted in ``n_empty``.

At ``|S| = 1`` the two coincide, except that an absent genome gets a zero vector rather than being
dropped. The two differ materially only when ``S`` holds accessory genes.

``--all-nodes`` pools every protein of the genome. That is the mask-normalised genome mean — exactly
what the Bacformer genome head computes — so its denominator is always the genome's own protein
count and ``--denominator`` does not apply to it.

One vector per node per genome
------------------------------
Nuna nodes are syntelogues, so a node holds at most one gene per genome and the fast path (sum the
selected rows) is exact. The slow path exists anyway: where a genome does carry a node twice, that
node's copies are **averaged into one vector first**, so every present node contributes exactly one
vector to the sum and a duplicated gene cannot outvote the others. Which path ran is recorded.

What is fitted
--------------
The pinned probe head, unchanged: ``StandardScaler`` on train plus
``LogisticRegression(C=1, lbfgs, L2)`` — :data:`~bacpredict.engine.segment_amr_lr.fit_lr.LOGREG_KW`,
through :func:`~bacpredict.engine.segment_amr_lr.fit_lr.fit_score_step`. **Only the feature set
differs** from the per-node screen and from the catalogue-call heads, which is what makes the arms
comparable to each other. Every read-out is a separate call on the same features, so the three fits
are identical (lbfgs on identical data is deterministic); re-fitting costs seconds and keeps the
shared function used verbatim rather than reimplemented.

Splits are read **only** through :mod:`bacpredict.engine.splits.load_splits` — ``load_splits`` for
train/validate/holdout, ``load_thinned_split_ids`` for ``test_thinned``, ``load_split_ids`` for
``holdout_st``. Nothing here resolves a holdout any other way.

Examples
--------
::

    # gyrA alone, on the k6-thinned ciprofloxacin cohort
    python -m bacpredict.engine.segment_amr_lr.node_set_mean_lr \
        --split-table "$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/splits/ciprofloxacin_split.csv" \
        --nuna-parquet "$AMR/processed/paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet" \
        --embed-dir "$AMR/processed/esm_with_pseudogenes" --store-kind esm \
        --drug ciprofloxacin --arm pool_gyra --nodes 1762 \
        --out-dir "$AMR/processed/.../gene_subset_heads"

    # the top 100 of a per-node ranking, both denominators
    … --arm pool_top100 --ranking-csv per_node_lr_ciprofloxacin.csv --top-n 100 \
      --denominator fixed present
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.embedding.nuna_assignments import NunaAssignments, load_nuna_assignments
from bacpredict.engine.embedding.segment_locator import read_embedding_rows
from bacpredict.engine.segment_amr_lr.fit_lr import LOGREG_KW, fit_score_step
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids

logger = logging.getLogger(__name__)

#: Denominator rules. ``fixed`` divides by ``|S|`` (absence encoded); ``present`` by the number of
#: selected nodes the genome actually carries (variance only).
DENOMINATORS = ("fixed", "present")
COMBINES = ("mean", "concat")

#: The read-outs every arm is scored on, as ``name -> (split_value, thinned_only)``. ``holdout`` is the
#: whole held-out set; ``test_thinned`` is the cluster-disjoint subset of it; ``holdout_st`` is the
#: lineage held out of training whole.
READOUTS: dict[str, tuple[str, bool]] = {
    "holdout": ("holdout", False),
    "test_thinned": ("holdout", True),
    "holdout_st": ("holdout_st", False),
}


@dataclass
class SetMeanFeatures:
    """Per-genome pooled vectors for one node set, with the bookkeeping that says they can be trusted.

    Attributes
    ----------
    frame
        ``Sample``-indexed ``[n_genomes, dim]`` float32 features.
    n_selected
        ``|S|`` — the size of the node set asked for (the ``fixed`` denominator).
    present_counts
        ``Sample -> |present(g)|``, how many of the set the genome carried.
    n_empty
        Genomes carrying none of the set; their vector is zero under either denominator.
    unreadable
        ``Sample -> reason`` for every genome skipped: no assignment row, or a store whose row count
        did not match the assignment (the flat-order guard). Never silently dropped.
    multi_copy_genomes
        Genomes where some selected node appeared more than once, so the averaging path ran.
    """

    frame: pd.DataFrame
    n_selected: int
    present_counts: dict[str, int] = field(default_factory=dict)
    n_empty: int = 0
    unreadable: dict[str, str] = field(default_factory=dict)
    multi_copy_genomes: int = 0


def _pool_one_genome(
    node_ids: np.ndarray, emb: np.ndarray, selected: np.ndarray
) -> tuple[np.ndarray, int, bool]:
    """Pool one genome's selected rows → ``(summed_vector, n_present_nodes, used_averaging_path)``.

    The sum is over **one vector per present node**. Where a node occurs once — which is every node of
    a syntelogue assignment — that is just the sum of the selected rows. Where it occurs more than
    once, its copies are averaged first so a duplicated gene contributes the same weight as any other.
    """
    sel = np.isin(node_ids, selected)
    n_rows = int(sel.sum())
    if n_rows == 0:
        return np.zeros(emb.shape[1], dtype=np.float64), 0, False
    present = np.unique(node_ids[sel])
    if len(present) == n_rows:  # one row per node: the exact fast path
        return emb[sel].sum(axis=0, dtype=np.float64), n_rows, False
    total = np.zeros(emb.shape[1], dtype=np.float64)
    for node in present:
        total += emb[node_ids == node].mean(axis=0, dtype=np.float64)
    return total, len(present), True


def _concat_one_genome(node_ids: np.ndarray, emb: np.ndarray, selected: np.ndarray) -> tuple[np.ndarray, int]:
    """Lay one genome's selected nodes side by side → ``(block_vector, n_present_nodes)``.

    One ``dim``-wide block per node of ``selected``, **in that array's order**, so column *j* means the
    same gene in every genome — the whole point of concatenating rather than pooling. A node the genome
    does not carry leaves its block zero, which is the same absence convention the ``fixed`` denominator
    uses; a node carried more than once contributes the mean of its copies, as in :func:`_pool_one_genome`.
    """
    dim = emb.shape[1]
    block = np.zeros(len(selected) * dim, dtype=np.float64)
    n_present = 0
    for position, node in enumerate(selected):
        rows = emb[node_ids == node]
        if len(rows) == 0:
            continue
        block[position * dim:(position + 1) * dim] = rows.mean(axis=0, dtype=np.float64)
        n_present += 1
    return block, n_present


def build_set_mean_features(
    sample_ids: list[str],
    assignments: NunaAssignments,
    embed_dir: Path,
    *,
    store_kind: str,
    nodes: list[int] | None,
    denominator: str,
    combine: str = "mean",
) -> SetMeanFeatures:
    """Build each genome's feature row from its selected node vectors.

    ``combine="mean"`` (the default, and every arm of record) averages them into one ``dim``-wide row.
    ``combine="concat"`` lays them side by side instead, ``len(nodes) * dim`` wide.

    ⚠ **The two answer different questions.** A mean is additive with the genes' weights *tied*: its
    logit is ``a·v_1 + a·v_2 + …`` for one shared ``a``. A concatenation frees them — ``a_1·v_1 +
    a_2·v_2 + …`` — and so **contains the mean as the special case** ``a_1 = a_2 = …``. Concatenation
    is therefore the ceiling of any *additive* use of a gene set, which is what makes it the comparison
    an interaction claim has to clear. Neither has an interaction term: both are linear in each gene.
    See ``apps/pa/gene_subset_prediction_methods.md`` §10.1.

    ⚠ It is also ``len(nodes)`` times wider, so at a fixed penalty it can lose to the mean through
    variance alone. Read the two at a matched penalty, or at one selected on validate (``select_c`` in
    :func:`run`), before concluding that tying the weights helped.

    ``nodes=None`` means every protein of the genome — the mask-normalised genome mean, the comparator
    arm — and then ``denominator`` and ``combine`` are ignored, because the genome mean has only one
    definition.
    """
    if combine not in COMBINES:
        raise ValueError(f"combine must be one of {COMBINES}; got {combine!r}")
    if denominator not in DENOMINATORS:
        raise ValueError(f"denominator must be one of {DENOMINATORS}; got {denominator!r}")
    selected = np.asarray(sorted(set(nodes)), dtype=np.int64) if nodes is not None else None
    n_selected = len(selected) if selected is not None else 0

    rows: dict[str, np.ndarray] = {}
    present_counts: dict[str, int] = {}
    unreadable: dict[str, str] = {}
    n_empty = 0
    multi_copy = 0
    for sid in sample_ids:
        node_ids = assignments.node_ids(sid)
        if node_ids is None:
            unreadable[sid] = "no assignment rows"
            continue
        emb = read_embedding_rows(sid, embed_dir, store_kind=store_kind, n_expected=len(node_ids))
        if emb is None:
            # Missing store, or a row count that is not the assignment's: a flat-order break. Skipping is
            # the only safe response — reading it anyway would shift every node by the difference.
            unreadable[sid] = "store missing or row count != assignment protein count"
            continue
        if selected is None:
            rows[sid] = emb.mean(axis=0, dtype=np.float64).astype(np.float32)
            present_counts[sid] = int(emb.shape[0])
            continue
        if combine == "concat":
            block, n_present = _concat_one_genome(node_ids, emb, selected)
            present_counts[sid] = n_present
            n_empty += int(n_present == 0)
            rows[sid] = block.astype(np.float32)
            continue
        total, n_present, averaged = _pool_one_genome(node_ids, emb, selected)
        multi_copy += int(averaged)
        present_counts[sid] = n_present
        if n_present == 0:
            n_empty += 1
            rows[sid] = np.zeros(emb.shape[1], dtype=np.float32)
            continue
        divisor = n_selected if denominator == "fixed" else n_present
        rows[sid] = (total / divisor).astype(np.float32)

    if not rows:
        raise RuntimeError(f"no genome yielded a pooled vector (skipped {len(unreadable)}); check the store and table")
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "Sample"
    frame.columns = [f"d{i}" for i in range(frame.shape[1])]
    return SetMeanFeatures(
        frame=frame, n_selected=n_selected, present_counts=present_counts,
        n_empty=n_empty, unreadable=unreadable, multi_copy_genomes=multi_copy,
    )


def resolve_nodes(
    *, nodes: list[int] | None, ranking_csv: Path | None, top_n: int | None, drug: str, all_nodes: bool
) -> tuple[list[int] | None, dict]:
    """The node set, plus the provenance of how it was chosen.

    Either an explicit list, or the top *N* of a per-node ranking table by its train out-of-fold AUROC
    column (``lr_auroc_<drug>``) — the column fitted on train alone, never the held-out one, so the
    selection never sees the holdout.
    """
    if all_nodes:
        return None, {"selection": "all_nodes", "n_selected": None}
    if nodes:
        return sorted(set(nodes)), {"selection": "explicit", "n_selected": len(set(nodes))}
    if ranking_csv is None or top_n is None:
        raise ValueError("give --nodes, or --ranking-csv with --top-n, or --all-nodes")
    table = pd.read_csv(ranking_csv)
    column = f"lr_auroc_{drug}"
    if column not in table.columns:
        raise ValueError(f"{ranking_csv} has no {column!r} column (the train out-of-fold AUROC to rank on)")
    if "node_id" not in table.columns:
        raise ValueError(f"{ranking_csv} has no 'node_id' column")
    ranked = table.sort_values(column, ascending=False).head(top_n)
    if len(ranked) < top_n:
        raise ValueError(f"{ranking_csv} holds {len(ranked)} rows, fewer than --top-n {top_n}")
    chosen = sorted({int(n) for n in ranked["node_id"]})
    return chosen, {
        "selection": "top_n_of_ranking",
        "n_selected": len(chosen),
        "ranking_csv": str(ranking_csv),
        "ranking_md5": _md5(ranking_csv),
        "rank_column": column,
        "score_at_rank_1": float(ranked[column].iloc[0]),
        "score_at_rank_n": float(ranked[column].iloc[-1]),
    }


def _md5(path: Path) -> str:
    """md5 of a file, for the manifest."""
    h = hashlib.md5()  # a provenance fingerprint, not a security primitive
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    """The repo's HEAD, or ``unknown`` outside a checkout."""
    try:
        return subprocess.run(  # fixed argv, no shell
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run(
    *,
    split_table: Path,
    nuna_parquet: Path,
    embed_dir: Path,
    out_dir: Path,
    drug: str,
    arm: str,
    store_kind: str = "esm",
    nodes: list[int] | None = None,
    ranking_csv: Path | None = None,
    top_n: int | None = None,
    all_nodes: bool = False,
    denominators: tuple[str, ...] = ("fixed",),
    species: str | None = None,
    combine: str = "mean",
    select_c: tuple[float, ...] | None = None,
) -> pd.DataFrame:
    """Fit one arm's head on every denominator, score it on every read-out, and write the tables.

    Returns the long result frame (one row per denominator × read-out), which is also written to
    ``<out_dir>/<arm>_set_mean_lr_<drug>.csv`` beside a manifest and per-sample scores.
    """
    chosen, selection = resolve_nodes(
        nodes=nodes, ranking_csv=ranking_csv, top_n=top_n, drug=drug, all_nodes=all_nodes
    )
    label_map, train_ids, validate_ids, holdout_ids = load_splits(split_table, species=species)
    readout_ids: dict[str, list[str]] = {}
    for name, (split_value, thinned_only) in READOUTS.items():
        try:
            ids = (
                load_thinned_split_ids(split_table, split_value, species=species)
                if thinned_only
                else load_split_ids(split_table, split_value, species=species)
            )
        except ValueError as exc:  # an unthinned table has no thinned_keep; holdout_st may be absent
            logger.warning("read-out %s unavailable: %s", name, exc)
            continue
        if ids:
            readout_ids[name] = ids
    logger.info(
        "splits: train %d, validate %d, holdout %d; read-outs %s",
        len(train_ids), len(validate_ids), len(holdout_ids),
        {k: len(v) for k, v in readout_ids.items()},
    )

    universe = sorted({*train_ids, *validate_ids, *holdout_ids, *(s for ids in readout_ids.values() for s in ids)})
    assignments = load_nuna_assignments(nuna_parquet, genomes=universe)
    logger.info(
        "nuna: %d rows over %d genomes, %d excluded for a broken flat index",
        assignments.n_rows_read, len(assignments.node_ids_by_genome), len(assignments.excluded),
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    scores: dict[str, np.ndarray] = {}
    feature_notes: dict[str, dict] = {}
    for denominator in denominators:
        if all_nodes and denominator != denominators[0]:
            continue  # the genome mean has one definition; a second denominator would repeat it
        # The comparator arm has no node set and no denominator choice, so reporting "fixed" or
        # "present" would name a rule that did not run, and a node count of 0 would read as "no genes"
        # when it means "all of them". Report both as what they are.
        reported_denominator = "genome_mean" if all_nodes else denominator
        reported_n_nodes = None if all_nodes else len(chosen or ())
        feats = build_set_mean_features(
            universe, assignments, Path(embed_dir), store_kind=store_kind,
            nodes=chosen, denominator=denominator, combine=combine,
        )
        counts = np.array(list(feats.present_counts.values()))
        feature_notes[reported_denominator] = {
            "n_genomes_pooled": int(len(feats.frame)),
            "n_unreadable": len(feats.unreadable),
            "n_empty": feats.n_empty,
            "multi_copy_genomes": feats.multi_copy_genomes,
            "present_min": int(counts.min()) if len(counts) else 0,
            "present_median": float(np.median(counts)) if len(counts) else 0.0,
            "dim": int(feats.frame.shape[1]),
        }
        logger.info("features (%s): %s", reported_denominator, feature_notes[reported_denominator])
        # The penalty, when the caller asked for one to be chosen. Selected on VALIDATE — never on a
        # read-out — so the holdout takes no part in it, exactly as the node set does not.
        chosen_c = None
        if select_c:
            scored = []
            for candidate in select_c:
                probe = fit_score_step(
                    feats.frame, kind="numeric", standardise=True, label_map=label_map,
                    train_ids=train_ids, validate_ids=validate_ids, evaluate_ids=validate_ids, c=candidate,
                )
                scored.append((probe.get("metrics", {}).get("auroc", float("nan")), candidate))
            chosen_c = max(scored, key=lambda pair: (pair[0] if pair[0] == pair[0] else -1.0))[1]
            logger.info("penalty chosen on validate: C=%s from %s", chosen_c,
                        [(round(a, 4), c) for a, c in scored])
        for readout, ids in readout_ids.items():
            step = fit_score_step(
                feats.frame, kind="numeric", standardise=True, label_map=label_map,
                train_ids=train_ids, validate_ids=validate_ids, evaluate_ids=ids, c=chosen_c,
            )
            if "error" in step:
                logger.warning("arm %s / %s / %s: %s", arm, denominator, readout, step["error"])
                records.append({"arm": arm, "drug": drug, "store": store_kind,
                                "denominator": reported_denominator,
                                "readout": readout, "error": step["error"]})
                continue
            metrics, op = step["metrics"], step["operating_point"] or {}
            records.append({
                "arm": arm, "drug": drug, "store": store_kind, "denominator": reported_denominator,
                "combine": combine if not all_nodes else "mean",
                "c": chosen_c if chosen_c is not None else LOGREG_KW["C"],
                "c_selected_on": "validate" if chosen_c is not None else "pinned",
                "n_features": step["n_features"],
                "readout": readout, "n_selected_nodes": reported_n_nodes,
                "n_train": step["n_train"], "n_validate": step["n_validate"], "n_eval": step["n_evaluate"],
                "n_eval_pos": int(sum(step["eval_labels"].values())),
                "auroc": metrics.get("auroc"), "auprc": metrics.get("auprc"),
                "balanced_accuracy": op.get("balanced_accuracy"),
                "sensitivity": op.get("sensitivity"), "specificity": op.get("specificity"),
                "threshold": op.get("threshold"), "threshold_selected_on": op.get("selected_on"),
                "n_empty_genomes": feats.n_empty, "n_unreadable_genomes": len(feats.unreadable),
            })
            key = f"{reported_denominator}__{readout}"
            scores[f"{key}__ids"] = np.array(list(step["eval_probs"]), dtype=object).astype(str)
            scores[f"{key}__prob"] = np.array(list(step["eval_probs"].values()), dtype=float)
            scores[f"{key}__label"] = np.array(list(step["eval_labels"].values()), dtype=int)

    result = pd.DataFrame.from_records(records)
    result.to_csv(out_dir / f"{arm}_set_mean_lr_{drug}.csv", index=False)
    np.savez_compressed(out_dir / f"{arm}_set_mean_scores_{drug}.npz", **scores)
    manifest = {
        "arm": arm, "drug": drug, "store_kind": store_kind, "embed_dir": str(embed_dir),
        "split_table": str(split_table), "split_table_md5": _md5(Path(split_table)),
        "nuna_parquet": str(nuna_parquet), "species": species,
        "selection": selection, "node_ids": chosen, "denominators": list(denominators),
        "combine": combine,
        "select_c_grid": list(select_c) if select_c else None,
        "features": feature_notes,
        "splits": {"train": len(train_ids), "validate": len(validate_ids),
                   **{k: len(v) for k, v in readout_ids.items()}},
        "nuna_excluded_genomes": assignments.excluded,
        "head": "StandardScaler + LogisticRegression(C=1, lbfgs, L2) — segment_amr_lr.fit_lr.LOGREG_KW",
        "git_sha": _git_sha(),
    }
    (out_dir / f"{arm}_set_mean_lr_{drug}_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return result


def build_parser() -> argparse.ArgumentParser:
    """CLI for one arm of the gene-subset screen."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-table", type=Path, required=True,
                   help="The drug's <drug>_split.csv. Read only through engine.splits.load_splits.")
    p.add_argument("--nuna-parquet", type=Path, required=True,
                   help="Nuna assignment table. Its flat_index must be the order of --embed-dir's store.")
    p.add_argument("--embed-dir", type=Path, required=True,
                   help="Per-protein store. ⚠ Must be the store the Nuna table was built on.")
    p.add_argument("--store-kind", default="esm", choices=("esm", "bacformer", "baclm"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drug", required=True)
    p.add_argument("--arm", required=True, help="Name for what this pools, e.g. pool_gyra (never 'arm i').")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--nodes", type=lambda s: [int(x) for x in s.replace(",", " ").split()],
                   help="Explicit node ids, comma- or space-separated.")
    g.add_argument("--ranking-csv", type=Path, help="A per-node ranking table to take the top --top-n from.")
    g.add_argument("--all-nodes", action="store_true",
                   help="Pool every protein: the mask-normalised genome mean, the comparator arm.")
    p.add_argument("--top-n", type=int, help="With --ranking-csv: how many of the top to take.")
    p.add_argument("--denominator", nargs="+", default=["fixed"], choices=DENOMINATORS,
                   help="fixed: divide by |S|, so absence is encoded (default). present: by what the genome carries.")
    p.add_argument("--species", default=None, help="Read only this species' rows from a multi-species table.")
    p.add_argument("--combine", default="mean", choices=COMBINES,
                   help="mean: average the selected nodes into one row (every arm of record). concat: lay them "
                        "side by side, len(nodes) x dim wide — the ceiling of any additive use of the set.")
    p.add_argument("--select-c", type=lambda s: tuple(float(x) for x in s.replace(",", " ").split()), default=None,
                   help="Choose the L2 penalty from this grid by VALIDATE AUROC instead of the pinned C=1. Use it "
                        "only where the comparison is about the penalty: a selected C is not comparable with the "
                        "pinned arms. The chosen value is recorded in every output row.")
    return p


def main() -> None:
    """Run one arm from the command line."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    args = build_parser().parse_args()
    result = run(
        split_table=args.split_table, nuna_parquet=args.nuna_parquet, embed_dir=args.embed_dir,
        out_dir=args.out_dir, drug=args.drug, arm=args.arm, store_kind=args.store_kind,
        nodes=args.nodes, ranking_csv=args.ranking_csv, top_n=args.top_n, all_nodes=args.all_nodes,
        denominators=tuple(args.denominator), species=args.species,
        combine=args.combine, select_c=args.select_c,
    )
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()
