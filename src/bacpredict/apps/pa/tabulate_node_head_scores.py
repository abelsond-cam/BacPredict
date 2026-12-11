"""Where named nodes rank among all per-node linear heads, in the two strata that mean different things.

A head's AUROC on its own says little: the question is whether *this* gene stands out among the
genes around it. That needs a stratum, and the two available ones answer different questions:

================================  =============================================================
**core** (prevalence > 0.99)      among genes every genome has. The honest comparison for a
                                  point-mutation determinant, where carriage is universal and
                                  only the allele differs.
**all fitted** (> min prevalence) among every gene common enough to fit. Includes accessory
                                  genes, whose head is fitted on *their carriers only* — a much
                                  smaller, and often lineage-skewed, set of genomes. A high rank
                                  here is not comparable to a high rank in core.
================================  =============================================================

⚠ **Rank is reported in both, never one.** A node that is first in core and 29th overall is the same
number read two ways, and quoting only the flattering one is how a screen gets oversold. The
accompanying ``n_train``/``n_eval`` columns are what make the difference legible: a core node's head
is fitted on thousands of genomes, an accessory node's on a few hundred.

⚠ **Nothing here is causal.** These are rankings of how linearly readable a drug label is from one
gene's embedding. A gene can rank highly because it carries the determinant, or because it tracks
the lineage that carries it. Separating those is what the substitution counterfactual is for.

What it writes
--------------
``<out>`` — one row per (store, node): the two AUROCs, both ranks in both strata, the stratum sizes,
and any display name joined from ``--names``. ``<out>_strata.csv`` — the size and AUROC quantiles of
each stratum, so a rank can be read against the distribution it came from rather than against
intuition.

Reproduce
---------
::

    python -m bacpredict.apps.pa.tabulate_node_head_scores \
        --heads esm=results/linear_heads/psa/ciprofloxacin/esm/per_node_lr_ciprofloxacin.csv \
                bacformer_frozen=.../bacformer_frozen/per_node_lr_ciprofloxacin.csv \
        --drug ciprofloxacin --nodes 1762 2204 3116 \
        --names gyrA=1762 parC=2204 gyrB=3116 \
        --core-prevalence 0.99 \
        --indicator-auroc .../gyrA_parC_gyrB_genotypes_by_split_indicator_auroc.csv \
        --out results/linear_heads/psa/ciprofloxacin/named_node_ranks.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

#: Quantiles reported for each stratum, so a rank is read against a distribution.
QUANTILES = (0.5, 0.9, 0.99, 1.0)


def rank_within(frame: pd.DataFrame, column: str, node_id: int) -> int | None:
    """1-based rank of ``node_id`` by ``column``, descending, ties sharing the best rank.

    ``method="min"`` rather than ``"average"``: a tie is a tie, and a fractional rank reads as a
    precision the measurement does not have.

    Parameters
    ----------
    frame : pandas.DataFrame
        The stratum, with a ``node_id`` column.
    column : str
        The score column.
    node_id : int
        The node to find.

    Returns
    -------
    int or None
        The rank, or ``None`` when the node is not in this stratum.
    """
    if node_id not in set(frame["node_id"]):
        return None
    ranks = frame[column].rank(ascending=False, method="min")
    return int(ranks[frame["node_id"] == node_id].iloc[0])


def strata(frame: pd.DataFrame, core_prevalence: float) -> dict[str, pd.DataFrame]:
    """``{"core": ..., "all_fitted": ...}`` — the two strata a rank may be quoted in."""
    return {"core": frame[frame["prevalence"] > core_prevalence], "all_fitted": frame}


def node_ranks(frame: pd.DataFrame, nodes: list[int], oof_col: str, eval_col: str,
               core_prevalence: float) -> pd.DataFrame:
    """One row per node: both AUROCs, and both ranks in both strata.

    Parameters
    ----------
    frame : pandas.DataFrame
        An all-node ranking table (``node_id``, ``prevalence``, the two AUROC columns, counts).
    nodes : list of int
        The nodes to report.
    oof_col, eval_col : str
        The out-of-fold and holdout AUROC column names.
    core_prevalence : float
        The core threshold, exclusive.

    Returns
    -------
    pandas.DataFrame
        One row per node of ``nodes`` that is present in ``frame``.
    """
    blocks = strata(frame, core_prevalence)
    rows = []
    for node_id in nodes:
        match = frame[frame["node_id"] == node_id]
        if match.empty:
            logger.warning("node %s is not in this heads table", node_id)
            continue
        row = match.iloc[0]
        record = {
            "node_id": node_id,
            "prevalence": float(row["prevalence"]),
            "oof_auroc": float(row[oof_col]),
            "holdout_auroc": float(row[eval_col]),
            "n_train": int(row["n_train"]), "n_eval": int(row["n_eval"]),
        }
        for name, block in blocks.items():
            record[f"n_{name}"] = len(block)
            record[f"rank_oof_{name}"] = rank_within(block, oof_col, node_id)
            record[f"rank_holdout_{name}"] = rank_within(block, eval_col, node_id)
        rows.append(record)
    return pd.DataFrame(rows)


def stratum_summary(frame: pd.DataFrame, oof_col: str, eval_col: str, core_prevalence: float) -> pd.DataFrame:
    """Size and AUROC quantiles of each stratum — the distribution a rank is read against."""
    rows = []
    for name, block in strata(frame, core_prevalence).items():
        row = {"stratum": name, "n_nodes": len(block)}
        for label, col in (("oof", oof_col), ("holdout", eval_col)):
            for q in QUANTILES:
                row[f"{label}_q{int(q * 100)}"] = round(float(block[col].quantile(q)), 4) if len(block) else None
        rows.append(row)
    return pd.DataFrame(rows)


def parse_pair(spec: str, what: str) -> tuple[str, str]:
    """``key=value`` -> ``(key, value)``; anything else is refused rather than half-parsed."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"--{what} takes key=value, got {spec!r}")
    key, _, value = spec.partition("=")
    return key, value


def main() -> None:
    """CLI entry point — write the named nodes' ranks in both strata, for every heads table given."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True,
                        help="store=path all-node ranking CSVs, e.g. esm=.../per_node_lr_<drug>.csv.")
    parser.add_argument("--drug", required=True, help="Drug name, for the AUROC column names.")
    parser.add_argument("--nodes", nargs="+", type=int, required=True, help="Node ids to report.")
    parser.add_argument("--names", nargs="*", default=[],
                        help="gene=node display labels, joined for readability only — a node's "
                             "identity is its id.")
    parser.add_argument("--core-prevalence", type=float, default=0.99,
                        help="Exclusive lower bound of the core stratum. Default 0.99.")
    parser.add_argument("--indicator-auroc", type=Path, default=None,
                        help="The catalogue indicator's AUROC table, joined by gene for comparison.")
    parser.add_argument("--model-auroc", type=float, default=None,
                        help="The whole model's holdout AUROC, recorded in the manifest for context.")
    parser.add_argument("--out", type=Path, required=True, help="Where the rank table is written.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    oof_col, eval_col = f"lr_auroc_{args.drug}", f"eval_auroc_{args.drug}"
    name_of = {int(node): gene for gene, node in (parse_pair(s, "names") for s in args.names)}

    tables, summaries = [], []
    for spec in args.heads:
        store, path = parse_pair(spec, "heads")
        frame = pd.read_csv(path)
        missing = [c for c in ("node_id", "prevalence", oof_col, eval_col) if c not in frame.columns]
        if missing:
            raise ValueError(f"{path} lacks {missing} (drug {args.drug!r}: are the columns for another drug?)")
        ranks = node_ranks(frame, args.nodes, oof_col, eval_col, args.core_prevalence)
        ranks.insert(0, "store", store)
        ranks.insert(1, "gene", ranks["node_id"].map(name_of).fillna(""))
        tables.append(ranks)
        summary = stratum_summary(frame, oof_col, eval_col, args.core_prevalence)
        summary.insert(0, "store", store)
        summaries.append(summary)

    table = pd.concat(tables, ignore_index=True)
    if args.indicator_auroc is not None:
        indicator = pd.read_csv(args.indicator_auroc)
        holdout = indicator[indicator["split"] == "holdout"][["gene", "auroc"]]
        table = table.merge(holdout.rename(columns={"auroc": "indicator_holdout_auroc"}), on="gene", how="left")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    summary = pd.concat(summaries, ignore_index=True)
    summary_path = args.out.with_name(f"{args.out.stem}_strata.csv")
    summary.to_csv(summary_path, index=False)
    args.out.with_name(f"{args.out.stem}_manifest.json").write_text(json.dumps({
        "analysis": "tabulate_node_head_scores",
        "drug": args.drug,
        "heads": dict(parse_pair(s, "heads") for s in args.heads),
        "core_prevalence": args.core_prevalence,
        "indicator_auroc": str(args.indicator_auroc) if args.indicator_auroc else None,
        "model_holdout_auroc": args.model_auroc,
    }, indent=2))

    logger.info("wrote %s and %s\n%s", args.out, summary_path, table.to_string(index=False))
    logger.info("strata:\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
