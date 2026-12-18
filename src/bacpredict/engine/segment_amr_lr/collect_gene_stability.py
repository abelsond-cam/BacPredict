"""How often each gene is chosen first, over resamples that each drop whole lineages.

One fit names 97 genes. It cannot say which of them it would name again, and the lasso's own behaviour is
the reason to ask: among correlated genes it keeps one somewhat arbitrarily, so a list read gene by gene
says more than the estimator does. Refitting over resamples that hold out **whole lineages**
(:mod:`.st_resampling`) answers a narrower question that the estimator can answer — how often a gene is
among the first to enter when the population is drawn again — and a gene that only marks a lineage cannot
score well on it, because its lineage is out of half the draws.

Reads each resample's order of entry (``<arm>_layered_gene_head_entry_order_<drug>.csv``, written by
:mod:`.fit_layered_gene_head`) and writes:

* ``gene_selection_frequency_<drug>.csv`` — one row per gene: how often it entered at all, and how often
  within the first 10, 20, 30 and 50 genes, out of the resamples fitted; its best, median and mean entry
  rank over the resamples it entered in; and, where a reference weight table is given, whether the single
  fit of record kept it and where it ranked there.
* ``gene_stability_readouts_<drug>.csv`` — each resample's read-outs, the held-out lineages among them.

Every resample is offered the same genes (the prevalence band is measured over all of train, whichever
genomes a resample fits on), so one denominator serves every gene and the frequencies are comparable.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.segment_amr_lr.node_set_mean_lr import _git_sha

logger = logging.getLogger(__name__)

#: Cut-offs the frequency is reported at: "among the first N genes to enter".
TOP_N = (10, 20, 30, 50)


def frequency_path(out_dir: Path, drug: str) -> Path:
    """Where the selection-frequency table is written."""
    return Path(out_dir) / f"gene_selection_frequency_{drug}.csv"


def readouts_path(out_dir: Path, drug: str) -> Path:
    """Where the per-resample read-outs are written."""
    return Path(out_dir) / f"gene_stability_readouts_{drug}.csv"


def selection_frequency(entry_orders: dict[int, pd.DataFrame], top_n: tuple[int, ...] = TOP_N) -> pd.DataFrame:
    """One row per gene: how often it was among the first ``n`` to enter, over the resamples.

    Parameters
    ----------
    entry_orders
        ``resample index -> that resample's order of entry``, each as
        :func:`~.fit_layered_gene_head.entry_order` writes it, cut to the chosen ``C1``.
    top_n
        The cut-offs reported, each "among the first this many genes to enter".

    Notes
    -----
    A gene that never enters a resample's path counts against it: it is in the denominator of every
    cut-off, with no rank. The denominator is the number of resamples, the same for every gene.
    """
    if not entry_orders:
        raise ValueError("no resample to count over")
    n_resamples = len(entry_orders)
    ranks: dict[int, list[int]] = {}
    for frame in entry_orders.values():
        if frame.empty:
            continue
        if not frame["node_id"].is_unique:
            raise ValueError("an order of entry holds a gene twice: it was not cut to one C1")
        for node, rank in zip(frame["node_id"], frame["entry_rank"], strict=True):
            ranks.setdefault(int(node), []).append(int(rank))
    rows = []
    for node, got in sorted(ranks.items()):
        arr = np.array(got)
        rows.append({
            "node_id": node,
            "n_resamples": n_resamples,
            "n_entered": len(arr),
            "frequency_entered": len(arr) / n_resamples,
            **{f"n_in_top_{n}": int((arr <= n).sum()) for n in top_n},
            **{f"frequency_top_{n}": float((arr <= n).sum()) / n_resamples for n in top_n},
            "best_entry_rank": int(arr.min()),
            "median_entry_rank": float(np.median(arr)),
            "mean_entry_rank": float(arr.mean()),
        })
    frame = pd.DataFrame.from_records(rows)
    by = f"frequency_top_{top_n[0]}" if top_n else "frequency_entered"
    return frame.sort_values([by, "median_entry_rank"], ascending=[False, True]).reset_index(drop=True)


def add_reference(frequency: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Add what the single fit of record said about each gene, for a side-by-side read."""
    chosen = weights[weights["c1_chosen"]] if "c1_chosen" in weights.columns else weights
    keep = ["node_id", "kept", "rank_by_abs_weight_x_sd", "weight", "n_train_carriers"]
    have = [c for c in keep if c in chosen.columns]
    reference = chosen[have].rename(columns={
        "kept": "kept_by_the_single_fit", "rank_by_abs_weight_x_sd": "rank_in_the_single_fit",
        "weight": "weight_in_the_single_fit",
    })
    return frequency.merge(reference, on="node_id", how="outer").sort_values(
        [c for c in (f"frequency_top_{TOP_N[0]}", "median_entry_rank") if c in frequency.columns],
        ascending=[False, True],
    ).reset_index(drop=True)


def _entry_at_chosen_c1(path: Path) -> pd.DataFrame:
    """One resample's order of entry at the C1 its own validate chose."""
    frame = pd.read_csv(path)
    if "c1_chosen" in frame.columns:
        frame = frame[frame["c1_chosen"]]
    return frame.reset_index(drop=True)


def run(*, entry_orders: dict[int, Path], readouts: dict[int, Path] | None, out_dir: Path, drug: str,
        reference_weights: Path | None = None, top_n: tuple[int, ...] = TOP_N) -> dict:
    """Read every resample's order of entry and read-outs, and write the two tables and a manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    orders = {i: _entry_at_chosen_c1(Path(p)) for i, p in sorted(entry_orders.items())}
    frequency = selection_frequency(orders, top_n)
    if reference_weights is not None:
        frequency = add_reference(frequency, pd.read_csv(Path(reference_weights)))
    frequency.to_csv(frequency_path(out_dir, drug), index=False)

    rows = []
    for i, path in sorted((readouts or {}).items()):
        frame = pd.read_csv(Path(path))
        rows.append(frame.assign(resample=i))
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(readouts_path(out_dir, drug), index=False)

    manifest = {
        "analysis": "collect_gene_stability",
        "drug": drug,
        "n_resamples": len(orders),
        "resamples": {str(i): str(p) for i, p in sorted(entry_orders.items())},
        "top_n": list(top_n),
        "reference_weights": str(reference_weights) if reference_weights else None,
        "n_genes_ever_entered": int(len(frequency.dropna(subset=["n_entered"]))) if len(frequency) else 0,
        "frequency_table": str(frequency_path(out_dir, drug)),
        "readouts_table": str(readouts_path(out_dir, drug)) if rows else None,
        "git_sha": _git_sha(),
    }
    (out_dir / f"gene_selection_frequency_{drug}_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str))
    logger.info("counted %d resamples; %d genes entered at least one path", len(orders),
                manifest["n_genes_ever_entered"])
    return manifest


def _indexed(paths: list[str]) -> dict[int, Path]:
    """``index=path`` pairs from the CLI, so a missing resample cannot shift the others' numbering."""
    out: dict[int, Path] = {}
    for item in paths:
        index, _, path = item.partition("=")
        if not path:
            raise ValueError(f"give each resample as <index>=<path>; got {item!r}")
        out[int(index)] = Path(path)
    return out


def build_parser() -> argparse.ArgumentParser:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entry-order", nargs="+", required=True, metavar="INDEX=PATH",
                   help="Each resample's order-of-entry CSV, as <resample index>=<path>.")
    p.add_argument("--readout", nargs="*", default=[], metavar="INDEX=PATH",
                   help="Each resample's read-out CSV, as <resample index>=<path>.")
    p.add_argument("--reference-weights", type=Path, default=None,
                   help="The single fit of record's weight table, to report beside the frequencies.")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drug", required=True)
    p.add_argument("--top-n", type=int, nargs="+", default=list(TOP_N))
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    run(entry_orders=_indexed(args.entry_order), readouts=_indexed(args.readout) if args.readout else None,
        out_dir=args.out_dir, drug=args.drug, reference_weights=args.reference_weights,
        top_n=tuple(args.top_n))


if __name__ == "__main__":  # pragma: no cover - the `-m` entry point
    from bacpredict.engine.segment_amr_lr import collect_gene_stability

    collect_gene_stability.main()
