"""Check a layer-1 score matrix, genome by genome, against a second build of the same heads.

:mod:`.write_per_node_cross_fit_scores` reaches each node's vectors through the batched segment sweep. This
module reaches them another way — :func:`.node_set_mean_lr.build_set_mean_features`, the path the pooled
arms of record use — fits the same head on train, and compares **logits per genome**, not AUROCs.

Why per genome
--------------
An AUROC comparison was the first design of this check, and it cannot do the job. Genomes that carry the
same allele of a gene get the same score, and "the same" survives only to floating-point precision: the
last bit of a logit depends on the float width of the fit and even on where the genome's row sat in the
batch. AUROC counts a difference in the last bit as a full ordering. So where a read-out is small and
clonal the AUROC of one head moves with nothing but arithmetic — *gyrA* alone on the 123 ST155 genomes
(five to seven distinct scores) read 0.9100 and 0.9148 from two float32 computations whose logits agreed
to 5e-6, and 0.9054 from the float64 fit of record, which itself reads 0.9100 once its scores are rounded.
Float width is not even needed: one float64 fit scored on the same genomes reads 0.9054 when the read-out's
rows are multiplied as their own batch and 0.9101 when they are multiplied together with the rest.
A tolerance on AUROC is therefore either too loose to catch a real fault or too tight to pass a correct
matrix; a tolerance on the logits is neither.

What is checked, and what is reported
-------------------------------------
* **Checked:** for every named node, every scored genome (validate, holdout, ``holdout_st``): the matrix's
  logit equals the second build's float32 logit within :data:`LOGIT_TOLERANCE`. Also that the matrix's
  ``split`` and ``label`` columns are the split table's. A failure exits 1.
* **Reported, not checked:** each node's AUROC per read-out from the matrix, from the second build in
  float32, and from the second build in float64 twice over: every genome scored in one batch, and each
  read-out scored as its own batch with ``transform(x) @ coef`` — the arithmetic of
  ``apps/pa/decompose_two_gene_arm.py``, which is what it takes to return the heads of record to the last
  place. Each comes with its number of distinct scores, and again with the logits rounded to four places
  so that scores within arithmetic of each other tie; that last column is the one that does not move.
  With exactly two nodes, also the two-gene fit in the configuration of record: layer 2 on validate,
  standardised, the pinned ``C``.

Train rows are out-of-fold in the matrix and are not compared here; that they equal the per-node screen's
out-of-fold scores is held by the unit tests.

⚠ The two builds differ in one rule. The sweep gives a vector only to genomes carrying a node **once**; a
genome carrying it twice is treated as lacking it. The second build averages the copies. A node with
multi-copy carriers therefore fails this check on those genomes — correctly: it is a real difference in
what the gene's vector is, and the count of such genomes is in the report.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
from bacpredict.engine.segment_amr_lr.fit_layered_gene_head import load_score_matrix, read_readout_ids
from bacpredict.engine.segment_amr_lr.fit_lr import LOGREG_KW
from bacpredict.engine.segment_amr_lr.node_set_mean_lr import build_set_mean_features
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits

logger = logging.getLogger(__name__)

#: Largest per-genome difference in logit two correct float32 builds may show. Measured: 5e-6.
LOGIT_TOLERANCE = 1e-4
#: Logits are rounded to this many places for the tie-robust AUROC: far coarser than float noise (1e-6),
#: far finer than the difference between two alleles.
TIE_DECIMALS = 4


def _auroc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def _fit(frame: pd.DataFrame, train_ids: list[str], y_train: np.ndarray, c: float, dtype):
    """The layer-1 head on one node's vectors at one float width → ``(scaler, model)``."""
    x_train = frame.loc[train_ids].to_numpy(dtype)
    scaler = StandardScaler().fit(x_train)
    return scaler, LogisticRegression(**{**LOGREG_KW, "C": c}).fit(scaler.transform(x_train), y_train)


def _score_one_batch(frame: pd.DataFrame, fitted, dtype) -> pd.Series:
    """A logit for every genome of ``frame``, all of them through one matrix product."""
    scaler, model = fitted
    return pd.Series(model.decision_function(scaler.transform(frame.to_numpy(dtype))).astype(float), index=frame.index)


def _score_as_the_record_did(frame: pd.DataFrame, ids: list[str], fitted) -> np.ndarray:
    """These genomes as their own batch, without the intercept: ``decompose_two_gene_arm``'s arithmetic."""
    scaler, model = fitted
    return scaler.transform(frame.loc[ids].to_numpy(float)) @ model.coef_.ravel()


def run(
    *,
    scores: Path,
    split_table: Path,
    nuna_assignments: Path,
    embed_dir: Path,
    nodes: list[int],
    store_kind: str = "esm",
    species: str | None = None,
) -> dict:
    """Compare the matrix's columns for ``nodes`` with a second build, and write the report beside it.

    Returns the report (also written to ``<scores>.verification.json`` and ``.verification.csv``); its
    ``passed`` is ``False`` if any scored genome's logit is outside :data:`LOGIT_TOLERANCE` or the matrix
    disagrees with the split table.
    """
    matrix = load_score_matrix(scores)
    label_map, train_ids, validate_ids, holdout_ids = load_splits(split_table, species=species)
    readout_ids = read_readout_ids(split_table, species)
    by_split = {"train": train_ids, "validate": validate_ids, "holdout": holdout_ids,
                "holdout_st": load_split_ids(split_table, "holdout_st", species=species)}
    split_of = {s: name for name, ids in by_split.items() for s in ids}

    in_table = [s for s in matrix.sample_ids if s in split_of]
    faults = []
    if len(in_table) != len(matrix.sample_ids):
        faults.append(f"{len(matrix.sample_ids) - len(in_table)} genomes of the matrix are not in the split table")
    elif not np.array_equal(matrix.split, [split_of[s] for s in matrix.sample_ids]):
        faults.append("the matrix's split column is not the split table's")
    elif not np.array_equal(matrix.label, [label_map[s] for s in matrix.sample_ids]):
        faults.append("the matrix's labels are not the split table's")
    missing = {name: len(set(ids) - set(matrix.sample_ids)) for name, ids in by_split.items()}
    column = {int(n): i for i, n in enumerate(matrix.node_ids)}
    absent = [n for n in nodes if n not in column]
    if absent:
        raise ValueError(f"nodes {absent} are not in {matrix.path.name}")

    everyone = [s for s in matrix.sample_ids if s in split_of]
    train_in = [s for s in train_ids if s in set(everyone)]
    y_train = np.array([label_map[s] for s in train_in], dtype=int)
    scored = [s for s in everyone if split_of[s] != "train"]
    row = {s: i for i, s in enumerate(matrix.sample_ids)}
    assignments = load_nuna_assignments(nuna_assignments, genomes=everyone)

    def y(ids: list[str]) -> np.ndarray:
        return np.array([label_map[s] for s in ids], dtype=int)

    rows, fits64, frames, node_reports = [], {}, {}, []
    for node in nodes:
        feats = build_set_mean_features(everyone, assignments, Path(embed_dir), store_kind=store_kind,
                                        nodes=[node], denominator="fixed")
        built = [s for s in everyone if s in feats.frame.index]
        frame = feats.frame.loc[built]
        s32 = _score_one_batch(frame, _fit(frame, train_in, y_train, matrix.c1, np.float32), np.float32)
        fits64[node], frames[node] = _fit(frame, train_in, y_train, matrix.c1, np.float64), frame
        s64 = _score_one_batch(frame, fits64[node], np.float64)
        mine = pd.Series(matrix.logit[[row[s] for s in built], column[node]].astype(float), index=built)
        scored_here = [s for s in scored if s in frame.index]
        gap = (mine.loc[scored_here] - s32.loc[scored_here]).abs()
        worst = float(gap.max())
        node_reports.append({
            "node_id": node, "max_abs_logit_difference": worst, "n_scored_genomes_compared": len(scored_here),
            "worst_genome": str(gap.idxmax()), "within_tolerance": bool(worst <= LOGIT_TOLERANCE),
            "genomes_lacking_the_node": int(feats.n_empty), "multi_copy_genomes": int(feats.multi_copy_genomes),
            "genomes_the_second_build_could_not_read": len(everyone) - len(built),
        })
        if worst > LOGIT_TOLERANCE:
            faults.append(f"node {node}: a scored genome's logit differs by {worst:.3g} from the second build")
        for readout, ids in readout_ids.items():
            ids = [s for s in ids if s in frame.index]
            as_record = pd.Series(_score_as_the_record_did(frame, ids, fits64[node]), index=ids)
            for source, series in (("matrix", mine), ("second_build_float32", s32),
                                   ("second_build_float64_one_batch", s64),
                                   ("second_build_float64_as_the_record", as_record)):
                values = series.loc[ids].to_numpy()
                rows.append({"quantity": f"node {node} alone", "readout": readout, "source": source,
                             "n": len(ids), "auroc": _auroc(y(ids), values),
                             "auroc_ties_at_4_places": _auroc(y(ids), np.round(values, TIE_DECIMALS)),
                             "n_distinct_scores": int(len(np.unique(values)))})

    if len(nodes) == 2:  # the configuration of record: layer 2 on validate, standardised, the pinned C
        def stacked(ids: list[str]) -> tuple[list[str], np.ndarray]:
            ids = [s for s in ids if all(s in frames[n].index for n in nodes)]
            return ids, np.column_stack([_score_as_the_record_did(frames[n], ids, fits64[n]) for n in nodes])

        va, x_va = stacked(validate_ids)
        scaler = StandardScaler().fit(x_va)
        model = LogisticRegression(**LOGREG_KW).fit(scaler.transform(x_va), y(va))
        for readout, ids in readout_ids.items():
            ids, x = stacked(ids)
            values = scaler.transform(x) @ model.coef_.ravel()
            rows.append({"quantity": "two-gene fit, layer 2 on validate", "readout": readout,
                         "source": "second_build_float64_as_the_record", "n": len(ids),
                         "auroc": _auroc(y(ids), values),
                         "auroc_ties_at_4_places": _auroc(y(ids), np.round(values, TIE_DECIMALS)),
                         "n_distinct_scores": int(len(np.unique(values)))})

    table = pd.DataFrame(rows)
    report = {
        "analysis": "verify_per_node_cross_fit_scores", "scores": str(matrix.path), "c1": matrix.c1,
        "logit_tolerance": LOGIT_TOLERANCE, "passed": not faults, "faults": faults, "nodes": node_reports,
        "n_nodes_in_matrix": len(matrix.node_ids),
        "n_genomes_in_matrix": {name: int((matrix.split == name).sum()) for name in by_split},
        "n_genomes_of_the_split_table_missing_from_the_matrix": missing,
        "n_readout_genomes": {name: len(ids) for name, ids in readout_ids.items()},
        "n_fits_hit_iteration_cap": matrix.manifest.get("n_fits_hit_iteration_cap"),
        "aurocs": table.to_dict(orient="records"),
    }
    matrix.path.with_suffix(".verification.json").write_text(json.dumps(report, indent=2))
    table.to_csv(matrix.path.with_suffix(".verification.csv"), index=False)
    return report


def build_parser() -> argparse.ArgumentParser:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scores", type=Path, required=True, help="A layer-1 score matrix (.npz).")
    p.add_argument("--split-table", type=Path, required=True)
    p.add_argument("--nuna-assignments", type=Path, required=True)
    p.add_argument("--embed-dir", type=Path, required=True)
    p.add_argument("--nodes", type=int, nargs="+", required=True, help="Nodes to rebuild and compare.")
    p.add_argument("--store-kind", choices=["esm", "baclm", "bacformer"], default="esm")
    p.add_argument("--species", default=None)
    return p


def main() -> None:
    """CLI entry point. Exits 1 when the matrix and the second build disagree."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    report = run(scores=args.scores, split_table=args.split_table, nuna_assignments=args.nuna_assignments,
                 embed_dir=args.embed_dir, nodes=args.nodes, store_kind=args.store_kind, species=args.species)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.5f}".format):
        print(pd.DataFrame(report["nodes"]).to_string(index=False))
        print()
        print(pd.DataFrame(report["aurocs"]).to_string(index=False))
    if not report["passed"]:
        raise SystemExit("FAILED: " + "; ".join(report["faults"]))
    print(f"\nevery scored genome's logit is within {LOGIT_TOLERANCE:g} of the second build")


if __name__ == "__main__":
    main()
