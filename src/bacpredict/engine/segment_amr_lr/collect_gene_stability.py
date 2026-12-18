"""How often each gene is chosen first, over resamples that each drop whole lineages.

One fit names 97 genes. It cannot say which of them it would name again, and the lasso's own behaviour is
the reason to ask: among correlated genes it keeps one somewhat arbitrarily, so a list read gene by gene
says more than the estimator does. Refitting over resamples that hold out **whole lineages**
(:mod:`.st_resampling`) answers a narrower question that the estimator can answer — how often a gene is
among the first to enter when the population is drawn again — and a gene that only marks a lineage cannot
score well on it, because its lineage is out of half the draws.

Reads each resample's order of entry (``<arm>_layered_gene_head_entry_order_<drug>.csv``, written by
:mod:`.fit_layered_gene_head`) and writes:

* ``gene_selection_frequency_<drug>.csv`` — one row per gene: its summed rank over the resamples (the
  table's order), how often it entered at all, and how often within the first 10, 20, 30 and 50 genes,
  out of the resamples fitted; its best, median and mean entry rank over the resamples it entered in;
  and, where a reference weight table is given, whether the single fit of record kept it and where it
  ranked there.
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

#: Where a rank stops counting, for the capped sum. A gene that enters a resample's path at rank 300 and
#: one that enters at 900 are both far from the genes a reader would call important, and an uncapped sum
#: would none the less separate them by 600 — enough to decide the order of the genes near the top. The
#: capped sum asks only "how near the top, in each resample", which is the question the cut-offs ask.
RANK_CAP = 50


def frequency_path(out_dir: Path, drug: str) -> Path:
    """Where the selection-frequency table is written."""
    return Path(out_dir) / f"gene_selection_frequency_{drug}.csv"


def readouts_path(out_dir: Path, drug: str) -> Path:
    """Where the per-resample read-outs are written."""
    return Path(out_dir) / f"gene_stability_readouts_{drug}.csv"


#: The column the table is ordered by, smallest first.
ORDER_BY = "sum_of_ranks"


def selection_frequency(entry_orders: dict[int, pd.DataFrame], top_n: tuple[int, ...] = TOP_N,
                        rank_cap: int = RANK_CAP) -> pd.DataFrame:
    """One row per gene: its summed rank over the resamples, and how often it was among the first ``n``.

    Parameters
    ----------
    entry_orders
        ``resample index -> that resample's order of entry``, each as
        :func:`~.fit_layered_gene_head.entry_order` writes it, cut to the chosen ``C1``.
    top_n
        The cut-offs reported, each "among the first this many genes to enter".
    rank_cap
        Where a rank stops counting, for ``sum_of_capped_ranks``.

    Notes
    -----
    A gene that never enters a resample's path counts against it: it is in the denominator of every
    cut-off, with no rank. The denominator is the number of resamples, the same for every gene.

    **Two summed ranks, because neither alone is the answer.** A frequency at one cut-off cannot order
    the genes — a gene that is 11th in all ten resamples scores zero at the first ten and reads as less
    stable than a gene that reached the first ten once. Summing ranks orders them, but needs a rank for
    a gene a resample never admitted:

    * ``sum_of_ranks`` gives it that resample's last rank plus one, so missing a resample costs about as
      much as entering it last. This is the literal sum: it rewards entering every path, wherever.
    * ``sum_of_capped_ranks`` counts every rank beyond ``rank_cap`` as ``rank_cap``, a missing resample
      included, so it asks only how near the top a gene gets. This is the one to read for "which genes
      are consistently near the front"; where the two disagree, a gene owes its place to deep ranks.

    Both are smallest-is-best, and the table is ordered by ``sum_of_ranks``.
    """
    if not entry_orders:
        raise ValueError("no resample to count over")
    n_resamples = len(entry_orders)
    ranks: dict[int, dict[int, int]] = {}
    absent_rank: dict[int, int] = {}
    for i, frame in entry_orders.items():
        # A gene this resample never admitted is ranked just behind the last gene it did admit.
        absent_rank[i] = len(frame) + 1
        if frame.empty:
            continue
        if not frame["node_id"].is_unique:
            raise ValueError("an order of entry holds a gene twice: it was not cut to one C1")
        for node, rank in zip(frame["node_id"], frame["entry_rank"], strict=True):
            ranks.setdefault(int(node), {})[i] = int(rank)
    rows = []
    for node, by_resample in sorted(ranks.items()):
        arr = np.array(sorted(by_resample.values()))
        missed = [i for i in entry_orders if i not in by_resample]
        rows.append({
            "node_id": node,
            "sum_of_ranks": int(arr.sum() + sum(absent_rank[i] for i in missed)),
            "sum_of_capped_ranks": int(np.minimum(arr, rank_cap).sum() + rank_cap * len(missed)),
            "rank_cap": rank_cap,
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
    return _ordered(frame)


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    """Smallest summed rank first, the capped sum breaking a tie; genes with no rank at all last."""
    by = [c for c in (ORDER_BY, "sum_of_capped_ranks", "median_entry_rank") if c in frame.columns]
    if not by:
        return frame.reset_index(drop=True)
    out = frame.sort_values(by, ascending=True, na_position="last").reset_index(drop=True)
    place = out[ORDER_BY].notna().cumsum().where(out[ORDER_BY].notna()) if ORDER_BY in out.columns else None
    if place is not None:
        out.insert(1, "rank_by_sum_of_ranks", place.astype("Int64"))
    return out


def add_reference(frequency: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Add what the single fit of record said about each gene, for a side-by-side read."""
    chosen = weights[weights["c1_chosen"]] if "c1_chosen" in weights.columns else weights
    keep = ["node_id", "kept", "rank_by_abs_weight_x_sd", "weight", "n_train_carriers"]
    have = [c for c in keep if c in chosen.columns]
    reference = chosen[have].rename(columns={
        "kept": "kept_by_the_single_fit", "rank_by_abs_weight_x_sd": "rank_in_the_single_fit",
        "weight": "weight_in_the_single_fit",
    })
    merged = frequency.merge(reference, on="node_id", how="outer")
    if "rank_by_sum_of_ranks" in merged.columns:  # recomputed over the merged rows, so it stays 1..n
        merged = merged.drop(columns="rank_by_sum_of_ranks")
    return _ordered(merged)


def _entry_at_chosen_c1(path: Path) -> pd.DataFrame:
    """One resample's order of entry at the C1 its own validate chose."""
    frame = pd.read_csv(path)
    if "c1_chosen" in frame.columns:
        frame = frame[frame["c1_chosen"]]
    return frame.reset_index(drop=True)


def run(*, entry_orders: dict[int, Path], readouts: dict[int, Path] | None, out_dir: Path, drug: str,
        reference_weights: Path | None = None, top_n: tuple[int, ...] = TOP_N,
        rank_cap: int = RANK_CAP) -> dict:
    """Read every resample's order of entry and read-outs, and write the two tables and a manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    orders = {i: _entry_at_chosen_c1(Path(p)) for i, p in sorted(entry_orders.items())}
    frequency = selection_frequency(orders, top_n, rank_cap)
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
        "rank_cap": rank_cap,
        "ordered_by": ORDER_BY,
        "absent_rank_per_resample": {str(i): int(len(f) + 1) for i, f in sorted(orders.items())},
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
    p.add_argument("--rank-cap", type=int, default=RANK_CAP,
                   help="Where a rank stops counting, for the capped sum of ranks.")
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    run(entry_orders=_indexed(args.entry_order), readouts=_indexed(args.readout) if args.readout else None,
        out_dir=args.out_dir, drug=args.drug, reference_weights=args.reference_weights,
        top_n=tuple(args.top_n), rank_cap=args.rank_cap)


if __name__ == "__main__":  # pragma: no cover - the `-m` entry point
    from bacpredict.engine.segment_amr_lr import collect_gene_stability

    collect_gene_stability.main()
