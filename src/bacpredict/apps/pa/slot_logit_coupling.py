"""How alike one slot's genes look to layer 2, and how much of that is lineage.

Layer 2 of the two-layer gene head sees one number per gene: that gene's own out-of-fold logit.
It can only separate genes whose numbers differ.  Two properties of a slot therefore decide what
layer 2 can do with it, and neither is visible in any single gene's AUROC:

- **coupling** — how strongly two genes' logit columns move together.  A lasso over near-collinear
  columns keeps more genes and chooses among them arbitrarily, so high coupling is a selection
  problem even when every individual head is good; and
- **the lineage share** — how much of a column's variance lies *between* lineage units rather than
  within them.  A column that is mostly between-lineage is a clone label wearing a gene's name.

Coupling is reported for genes one PAO1 locus apart and for random pairs drawn from the same
nodes.  The random-pair figure is the global term: what any two genes share.  What the adjacent
figure holds above it is the local term, the part that is about being neighbours.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SlotCoupling:
    """One slot's summary: lineage share per node, and |r| for adjacent and random gene pairs."""

    lineage_r2: np.ndarray
    adjacent_abs_r: np.ndarray
    random_abs_r: np.ndarray
    n_nodes: int
    n_train: int
    n_lineage_units: int

    def summary(self) -> dict[str, float]:
        """The medians the comparison is read from, plus the mean and p90 of the lineage share."""
        return {
            "lineage_r2_median": float(np.nanmedian(self.lineage_r2)),
            "lineage_r2_mean": float(np.nanmean(self.lineage_r2)),
            "lineage_r2_p90": float(np.nanpercentile(self.lineage_r2, 90)),
            "adjacent_abs_r_median": float(np.median(self.adjacent_abs_r)),
            "random_abs_r_median": float(np.median(self.random_abs_r)),
            "local_term": float(np.median(self.adjacent_abs_r) - np.median(self.random_abs_r)),
        }


def lineage_variance_share(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """One-way ANOVA R² of every column of ``x`` against ``groups``.

    A column with no variance has no share to report and comes back as NaN rather than 0, which
    would read as "nothing to do with lineage" when the truth is that nothing was measured.
    """
    if x.shape[0] != groups.shape[0]:
        raise ValueError(f"{x.shape[0]} rows against {groups.shape[0]} group labels")
    codes, _ = pd.factorize(groups)
    counts = np.bincount(codes).astype(np.float64)
    sums = np.zeros((counts.size, x.shape[1]), dtype=np.float64)
    np.add.at(sums, codes, x)
    grand = x.mean(axis=0)
    ss_between = (counts[:, None] * (sums / counts[:, None] - grand) ** 2).sum(axis=0)
    ss_total = ((x - grand) ** 2).sum(axis=0)
    return np.where(ss_total > 0, ss_between / np.where(ss_total > 0, ss_total, 1.0), np.nan)


def _standardise(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def logit_spectrum(x: np.ndarray) -> dict[str, float]:
    """How concentrated a slot's logit variance is, over the standardised columns.

    Pairwise |r| cannot tell one shared direction from many.  A single direction running through
    every column raises every pair's correlation, yet a lasso can absorb it in one gene and work
    with what is left; a slot whose structure is genuinely low-dimensional has less left to work
    with.  ``pcs_to_90`` and ``effective_rank`` (the exponential of the spectrum's entropy) measure
    the second thing, and ``pc1_share`` the first.
    """
    z = _standardise(x)
    eigenvalues = np.clip(np.linalg.eigvalsh(z @ z.T / z.shape[1])[::-1], 0.0, None)
    total = eigenvalues.sum()
    if total <= 0:
        raise ValueError("every column is flat, so there is no spectrum to report")
    fraction = eigenvalues / total
    nonzero = fraction[fraction > 0]
    return {"pc1_share": float(fraction[0]),
            "pc1_to_5_share": float(fraction[:5].sum()),
            "pcs_to_90": float(np.searchsorted(np.cumsum(fraction), 0.90) + 1),
            "effective_rank": float(np.exp(-(nonzero * np.log(nonzero)).sum()))}


def pair_correlations(x: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """|Pearson r| between the column pairs ``(left[i], right[i])`` of ``x``."""
    z = _standardise(x)
    return np.abs((z[:, left] * z[:, right]).mean(axis=0))


def adjacent_column_pairs(node_ids: np.ndarray, loci: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Column indices of the node pairs that sit one PAO1 locus apart.

    Nodes with no locus number are left out: an unplaced node has no neighbour to be adjacent to.
    """
    pos = (pd.DataFrame({"node_id": node_ids, "col": np.arange(node_ids.size)})
           .merge(loci.dropna(subset=["pa_num"]), on="node_id")
           .sort_values("pa_num")
           .reset_index(drop=True))
    step = pos["pa_num"].diff().eq(1.0).to_numpy()
    cols = pos["col"].to_numpy()
    at = np.flatnonzero(step)
    return cols[at - 1], cols[at]


def measure_slot(logit: np.ndarray, node_ids: np.ndarray, groups: np.ndarray, loci: pd.DataFrame,
                 *, seed: int = 0) -> SlotCoupling:
    """Lineage share and pair coupling for one slot's train logits."""
    left, right = adjacent_column_pairs(node_ids, loci)
    if left.size == 0:
        raise ValueError("no two nodes sit one PAO1 locus apart")
    rng = np.random.default_rng(seed)
    placed = np.union1d(left, right)
    a, b = (rng.choice(placed, size=left.size) for _ in range(2))
    keep = a != b
    return SlotCoupling(
        lineage_r2=lineage_variance_share(logit, groups),
        adjacent_abs_r=pair_correlations(logit, left, right),
        random_abs_r=pair_correlations(logit, a[keep], b[keep]),
        n_nodes=int(node_ids.size), n_train=int(logit.shape[0]),
        n_lineage_units=int(pd.factorize(groups)[1].size))


def read_train_logits(score_npz: Path, split_table: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(train logits, node ids, lineage unit per train genome)`` from a score matrix."""
    d = np.load(score_npz)
    rows = d["split"].astype(str) == "train"
    st = pd.read_csv(split_table).set_index("Sample")["st_key"].astype(str)
    groups = st.reindex(pd.Index(d["sample_ids"].astype(str)[rows])).to_numpy()
    if pd.isna(groups).any():
        raise ValueError(f"{score_npz.name} holds train genomes the split table does not type")
    return d["logit"][rows].astype(np.float64), d["node_ids"], groups


def main(argv: list[str] | None = None) -> None:
    """Print the summary for each slot's score matrix, in the order given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True,
                        help="one layer-1 score matrix per slot, at the same C1")
    parser.add_argument("--split-table", type=Path, required=True)
    parser.add_argument("--pao1-nodes", type=Path, required=True,
                        help="CSV mapping node_id to a PAO1 locus tag, with columns node_id and pa")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spectrum", action="store_true",
                        help="also report how concentrated the logit variance is")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    loci = pd.read_csv(args.pao1_nodes)[["node_id", "pa"]].dropna(subset=["node_id"])
    loci["pa_num"] = pd.to_numeric(loci["pa"].str.extract(r"PA(\d+)", expand=False), errors="coerce")
    loci = loci.dropna(subset=["pa_num"]).groupby("node_id", as_index=False).first()

    rows = []
    for path in args.scores:
        logit, node_ids, groups = read_train_logits(path, args.split_table)
        result = measure_slot(logit, node_ids, groups, loci, seed=args.seed)
        logger.info("%s: %d nodes, %d train genomes, %d lineage units",
                    path.name, result.n_nodes, result.n_train, result.n_lineage_units)
        row = {"scores": path.name, **result.summary()}
        if args.spectrum:
            row |= logit_spectrum(logit)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
