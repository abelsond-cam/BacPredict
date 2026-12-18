"""Where one embedding slot beats another, measured against distance along the chromosome.

Two runs of the two-layer gene head differ only in what fills each gene's slot — ESM-C in one,
frozen contextualised Bacformer in the other.  Each run's weight table carries, per Nuna node, the
out-of-fold training AUROC of that gene's own layer-1 head (``solo_train_out_of_fold_auroc``).  The
*gain* is the second run's value minus the first's.

A contextual embedding can lift a gene's slot in two ways, and they have different consequences:

- **globally**, if every slot inherits a summary of the whole genome, in which case a near-chance
  gene becomes a proxy for whatever that summary carries; and
- **locally**, if a determinant's signal reaches the slots beside it on the chromosome.

PAO1 locus tags are numbered along the chromosome, so ``|PA number difference|`` is a distance in
genes.  Binning the gain by distance to the nearest *signal locus* separates the two terms: the
far bin measures the global lift, and what the near bins hold above it is the local one.

Signal loci are taken from the baseline run's own top-ranked kept genes, so no external catalogue
enters the measurement.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: ``(lowest distance, highest distance, label)``, in genes along the chromosome.
DISTANCE_BINS: tuple[tuple[int, int, str], ...] = (
    (0, 0, "the gene itself"),
    (1, 2, "1-2 genes away"),
    (3, 5, "3-5"),
    (6, 20, "6-20"),
    (21, 10**9, "more than 20"),
)

SOLO = "solo_train_out_of_fold_auroc"
RANK = "rank_by_abs_weight_x_sd"


@dataclass(frozen=True)
class SlotGain:
    """One drug's comparison: the per-node table, the bin summary, and the signal loci used."""

    nodes: pd.DataFrame
    bins: pd.DataFrame
    signal_pa_numbers: np.ndarray


def read_chosen_weights(path: Path) -> pd.DataFrame:
    """The weight table's chosen-C₁ rows.

    The file holds one block per C₁ offered; only the block the run chose on validate describes the
    model.  Reading the first rows instead silently takes the strongest penalty in the grid.
    """
    table = pd.read_csv(path)
    for column in ("c1_chosen", "node_id", SOLO, "kept", RANK):
        if column not in table.columns:
            raise ValueError(f"{path.name} has no '{column}' column")
    chosen = table[table["c1_chosen"].astype(bool)]
    if chosen.empty:
        raise ValueError(f"{path.name} marks no C1 as chosen")
    return chosen.copy()


def pa_numbers(pao1_nodes: Path) -> pd.DataFrame:
    """Node id → PAO1 locus number, one row per node.

    A node may map to several PAO1 loci; the first is taken, which is what makes this a distance in
    genes and not an exact coordinate.
    """
    table = pd.read_csv(pao1_nodes)
    table = table.dropna(subset=["node_id"]).groupby("node_id", as_index=False).first()
    table["pa_num"] = pd.to_numeric(table["pa"].str.extract(r"PA(\d+)", expand=False), errors="coerce")
    return table[["node_id", "pa", "pa_num"]]


def compare_slots(baseline: pd.DataFrame, other: pd.DataFrame, loci: pd.DataFrame,
                  *, top_signal: int = 20) -> SlotGain:
    """Gain of ``other`` over ``baseline``, per node, binned by distance to a signal locus."""
    merged = (
        baseline[["node_id", SOLO, "kept", RANK]]
        .rename(columns={SOLO: "baseline_solo", "kept": "baseline_kept", RANK: "baseline_rank"})
        .merge(other[["node_id", SOLO, "kept", RANK]]
               .rename(columns={SOLO: "other_solo", "kept": "other_kept", RANK: "other_rank"}),
               on="node_id")
        .merge(loci, on="node_id", how="left")
    )
    if merged.empty:
        raise ValueError("the two weight tables share no node")
    merged["gain"] = merged["other_solo"] - merged["baseline_solo"]

    signal = merged[merged["baseline_kept"].astype(bool) & (merged["baseline_rank"] <= top_signal)]
    signal_pa = signal["pa_num"].dropna().to_numpy()
    if signal_pa.size == 0:
        raise ValueError(f"none of the baseline's top {top_signal} genes carries a PA number")

    placed = merged.dropna(subset=["pa_num"]).copy()
    placed["distance"] = np.abs(placed["pa_num"].to_numpy()[:, None] - signal_pa[None, :]).min(axis=1)
    placed["distance"] = placed["distance"].astype(int)

    rows = []
    for low, high, label in DISTANCE_BINS:
        part = placed[(placed["distance"] >= low) & (placed["distance"] <= high)]
        if part.empty:
            continue
        rows.append({"bin": label, "n_nodes": len(part), "mean_gain": part["gain"].mean(),
                     "median_gain": part["gain"].median(),
                     "share_gain_over_0.05": float((part["gain"] > 0.05).mean()),
                     "n_kept_by_other": int(part["other_kept"].astype(bool).sum())})
    return SlotGain(nodes=placed, bins=pd.DataFrame(rows), signal_pa_numbers=signal_pa)


def newly_kept_neighbours(result: SlotGain, *, within: int = 5) -> pd.DataFrame:
    """Genes the other slot keeps and the baseline does not, lying within ``within`` of a signal locus."""
    nodes = result.nodes
    near = nodes[(nodes["distance"] >= 1) & (nodes["distance"] <= within)
                 & nodes["other_kept"].astype(bool) & ~nodes["baseline_kept"].astype(bool)]
    return near.sort_values("other_rank")


def main(argv: list[str] | None = None) -> None:
    """Print the bin summary and the newly kept neighbours for one drug."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-weights", type=Path, required=True,
                        help="weight table of the run the gain is measured against (ESM)")
    parser.add_argument("--other-weights", type=Path, required=True,
                        help="weight table of the run being judged (Bacformer, or the concatenation)")
    parser.add_argument("--pao1-nodes", type=Path, required=True,
                        help="CSV mapping node_id to a PAO1 locus tag, with columns node_id and pa")
    parser.add_argument("--top-signal", type=int, default=20,
                        help="how many of the baseline's kept genes define the signal loci")
    parser.add_argument("--out-csv", type=Path, default=None, help="write the per-node table here")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = compare_slots(read_chosen_weights(args.baseline_weights),
                           read_chosen_weights(args.other_weights),
                           pa_numbers(args.pao1_nodes), top_signal=args.top_signal)
    logger.info("%d signal loci; %d nodes carry a PA number and are placed on the chromosome",
                result.signal_pa_numbers.size, len(result.nodes))
    print(result.bins.to_string(index=False))
    near = newly_kept_neighbours(result)
    print(f"\n{len(near)} genes the other slot newly keeps within 5 of a signal locus:")
    print(near[["other_rank", "pa", "distance", "other_solo", "baseline_solo", "gain"]]
          .head(20).to_string(index=False))
    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        result.nodes.to_csv(args.out_csv, index=False)
        logger.info("wrote %s", args.out_csv)


if __name__ == "__main__":
    main()
