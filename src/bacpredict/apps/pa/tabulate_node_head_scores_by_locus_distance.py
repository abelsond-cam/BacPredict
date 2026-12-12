"""How a per-node head's score depends on the node's distance along the chromosome from a determinant.

Why this exists
---------------
Reading the two zero-imputed per-node head runs side by side, the ciprofloxacin ranking of
**frozen, never-fine-tuned Bacformer** vectors is not a ranking of genes at all: its top nodes are
the *chromosomal neighbours* of the determinants, and the determinant itself is not the top member
of its own locus. The same genes read from their **ESM-C** vectors sit at background. This module
turns that observation into three measured quantities, so it can be quoted from a file instead of
from an agent's arithmetic:

1. **A global floor.** The median head AUROC over *every* node, per store. If one store's median is
   far above the other's, then every gene's vector in that store carries genome-level signal,
   whatever gene it is.
2. **Spatial autocorrelation.** The correlation between a node's AUROC and the mean AUROC of its
   chromosomal neighbours, computed **away from** the anchor loci so the anchors cannot create it.
3. **A local peak.** Median AUROC and median rank by distance band from the nearest anchor, per
   store. A store that reads each gene independently shows a peak only at distance 0.

⚠ **Distance is counted in PAO1 PA numbers, not in base pairs or in Nuna node ids.** PA numbers run
along the PAO1 chromosome in order, so ``|PA(a) - PA(b)|`` is a gene-count distance. A node with no
GenBank CDS has no PA number and is excluded from every distance statistic (it is still counted in
the global floor). Nodes are matched to PA numbers through the Stover PAO1 genome; see
``results/IG_attribution/psa/annotation/map_nodes_to_pao1_stover_pa_numbers.log``.

⚠ **Nothing here is causal, and nothing here is a test.** These are descriptive statistics of how
linearly readable one drug label is from one gene's vector, arranged by chromosomal position. No
null is fitted and no p-value is produced: what a departure from the floor *means* is a question for
the reader, not for this module.

⚠ **Read the anchors as given, not as discovered.** The anchor loci are passed in on the command
line. Choosing them after looking at the ranking and then reporting enrichment around them would be
circular; the honest use is to pass the catalogue's determinants for the drug, fixed in advance.

What it writes, into ``--out-dir``
----------------------------------
``node_head_scores_by_locus_distance.csv``
    One row per (store, distance band): node count, median and quartile AUROC, median rank.
``determinant_neighbourhood_node_ranks.csv``
    One row per node within ``--within`` PA numbers of an anchor: its PA number, the nearest anchor
    and the signed distance, and each store's AUROC and rank. This is the table behind the claim.
``node_head_score_distribution.csv``
    One row per store: AUROC quantiles over all nodes, over core nodes only, and over the nodes
    further than ``--far`` from every anchor; the count at or above ``--high``; and the spatial
    autocorrelation of 2 above.
``node_head_scores_by_locus_distance_manifest.json``
    Inputs, anchors, band edges, and every count, so the tables can be checked against their source.

Reproduce
---------
::

    python -m bacpredict.apps.pa.tabulate_node_head_scores_by_locus_distance \
        --heads esm=results/linear_heads/psa/ciprofloxacin/esm_imputed_zero/per_node_lr_ciprofloxacin.csv \
                bacformer_frozen=results/linear_heads/psa/ciprofloxacin/bacformer_frozen_imputed_zero/per_node_lr_ciprofloxacin.csv \
        --drug ciprofloxacin \
        --pa-numbers results/IG_attribution/psa/annotation/pao1_stover_node_pa_numbers.csv \
        --names results/IG_attribution/psa/annotation/pa9k_locus_names.csv \
        --anchors gyrA=PA3168 parC=PA4964 mexZ=PA2020 oprD=PA0958 \
        --out-dir results/linear_heads/psa/ciprofloxacin
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

#: Distance bands, in PA-number units: ``(low, high, label)``, both inclusive.
DISTANCE_BANDS: tuple[tuple[int, int, str], ...] = (
    (0, 0, "0 (the anchor gene)"),
    (1, 1, "1"),
    (2, 3, "2-3"),
    (4, 5, "4-5"),
    (6, 10, "6-10"),
    (11, 20, "11-20"),
    (21, 50, "21-50"),
    (51, 10**9, ">50"),
)

_PA_RE = re.compile(r"^PA(\d+(?:\.\d+)?)$")


def pa_number(label: str) -> float:
    """Return the chromosomal index of a PAO1 ``PAxxxx`` locus tag.

    PAO1 numbers genes in chromosomal order, and genes added to the annotation after the original
    numbering carry a decimal suffix (``PA0195.1`` sits between ``PA0195`` and ``PA0196``), so the
    index is a float and a distance of 1.0 is "one original gene apart", not "one annotated CDS".

    Parameters
    ----------
    label : str
        A PAO1 locus tag such as ``"PA3168"`` or ``"PA0195.1"``.

    Returns
    -------
    float
        The numeric part, which orders genes along the PAO1 chromosome.

    Raises
    ------
    ValueError
        If `label` is not a ``PAxxxx`` tag.
    """
    match = _PA_RE.match(label.strip())
    if match is None:
        raise ValueError(f"not a PAO1 locus tag: {label!r}")
    return float(match.group(1))


def load_pa_numbers(path: Path) -> pd.Series:
    """Map each Nuna node id to its PAO1 PA number.

    Parameters
    ----------
    path : Path
        ``pao1_stover_node_pa_numbers.csv``, which has one row per PAO1 gene with ``node_id`` and
        ``pa`` columns. Rows without a node id, and duplicate node ids, are dropped.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``node_id``, with ``pa_number`` (float, chromosomal order) and ``pa`` (the tag).
    """
    frame = pd.read_csv(path, usecols=["node_id", "pa"]).dropna(subset=["node_id", "pa"])
    frame["node_id"] = frame["node_id"].astype(int)
    frame = frame.drop_duplicates("node_id")
    frame["pa_number"] = [pa_number(value) for value in frame["pa"]]
    return frame.set_index("node_id")[["pa_number", "pa"]]


def load_heads(spec: list[str], drug: str) -> pd.DataFrame:
    """Read one ``per_node_lr_<drug>.csv`` per store and rank its nodes.

    Parameters
    ----------
    spec : list of str
        ``store=path`` strings, one per store.
    drug : str
        The drug whose columns to read; names the ``eval_auroc_<drug>`` column.

    Returns
    -------
    pandas.DataFrame
        Columns ``store``, ``node_id``, ``prevalence``, ``auroc``, ``rank``, ``impute_mode``.
        ``rank`` is 1 for the highest holdout AUROC within that store.

    Raises
    ------
    ValueError
        If a spec is not ``store=path``, or two stores do not cover the same node ids.
    """
    frames = []
    for item in spec:
        store, _, path = item.partition("=")
        if not store or not path:
            raise ValueError(f"--heads wants store=path, got {item!r}")
        table = pd.read_csv(path)
        frame = pd.DataFrame(
            {
                "store": store,
                "node_id": table["node_id"].astype(int),
                "prevalence": table["prevalence"],
                "auroc": table[f"eval_auroc_{drug}"],
                "impute_mode": table.get("impute_mode", pd.Series(["unknown"] * len(table))),
            }
        )
        frame = frame.sort_values("auroc", ascending=False).reset_index(drop=True)
        frame["rank"] = np.arange(1, len(frame) + 1)
        frames.append(frame)
    stores = [set(f["node_id"]) for f in frames]
    if any(s != stores[0] for s in stores[1:]):
        raise ValueError("the stores do not cover the same node ids; the ranks would not be comparable")
    return pd.concat(frames, ignore_index=True)


def nearest_anchor(pa_numbers: pd.DataFrame, anchors: dict[str, float]) -> pd.DataFrame:
    """For each node with a PA number, the nearest anchor and the signed distance to it.

    Parameters
    ----------
    pa_numbers : pandas.DataFrame
        Node id → ``pa_number`` and ``pa``, as from :func:`load_pa_numbers`.
    anchors : dict
        Anchor name → PA number.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``node_id``, with ``pa_number``, ``nearest_anchor``, ``signed_distance`` (node
        minus anchor, so negative is upstream in PA order) and ``distance``.
    """
    names = list(anchors)
    positions = np.array([anchors[name] for name in names], dtype=float)
    values = pa_numbers["pa_number"].to_numpy(dtype=float)
    offsets = values[:, None] - positions[None, :]
    which = np.abs(offsets).argmin(axis=1)
    rows = np.arange(len(values))
    return pd.DataFrame(
        {
            "pa_number": values,
            "pa": pa_numbers["pa"].to_numpy(),
            "nearest_anchor": [names[i] for i in which],
            "signed_distance": offsets[rows, which].round(2),
            "distance": np.abs(offsets[rows, which]).round(2),
        },
        index=pa_numbers.index,
    )


def spatial_autocorrelation(positions: np.ndarray, values: np.ndarray, window: int) -> tuple[float, int]:
    """Correlate each node's value with the mean of its chromosomal neighbours.

    Parameters
    ----------
    positions : numpy.ndarray
        PA numbers, one per node.
    values : numpy.ndarray
        The value to correlate, one per node, aligned to `positions`.
    window : int
        Neighbours are the nodes within this many PA numbers, the node itself excluded.

    Returns
    -------
    tuple
        ``(r, n)`` — Pearson r, and how many nodes had at least one neighbour. ``r`` is NaN if
        fewer than three nodes qualify, or if either side has no variance.
    """
    neighbour_mean = np.full(len(values), np.nan)
    for index in range(len(values)):
        mask = np.abs(positions - positions[index]) <= window
        mask[index] = False
        if mask.any():
            neighbour_mean[index] = values[mask].mean()
    usable = ~np.isnan(neighbour_mean)
    if usable.sum() < 3:
        return float("nan"), int(usable.sum())
    left, right = values[usable], neighbour_mean[usable]
    if left.std() == 0 or right.std() == 0:
        return float("nan"), int(usable.sum())
    return float(np.corrcoef(left, right)[0, 1]), int(usable.sum())


def band_table(heads: pd.DataFrame) -> pd.DataFrame:
    """Median AUROC and median rank per (store, distance band).

    Parameters
    ----------
    heads : pandas.DataFrame
        As from :func:`load_heads`, already joined to a ``distance`` column.

    Returns
    -------
    pandas.DataFrame
        One row per store and band, in band order.
    """
    rows = []
    for store, group in heads.groupby("store", sort=True):
        for low, high, label in DISTANCE_BANDS:
            chunk = group[(group["distance"] >= low) & (group["distance"] <= high)]
            if chunk.empty:
                continue
            rows.append(
                {
                    "store": store,
                    "distance_band": label,
                    "band_low": low,
                    "band_high": min(float(high), float(group["distance"].max())),
                    "n_nodes": len(chunk),
                    "auroc_q25": round(float(chunk["auroc"].quantile(0.25)), 4),
                    "auroc_median": round(float(chunk["auroc"].median()), 4),
                    "auroc_q75": round(float(chunk["auroc"].quantile(0.75)), 4),
                    "auroc_max": round(float(chunk["auroc"].max()), 4),
                    "rank_median": int(chunk["rank"].median()),
                    "rank_best": int(chunk["rank"].min()),
                }
            )
    return pd.DataFrame(rows)


def distribution_table(heads: pd.DataFrame, far: int, high: float, core_prevalence: float, window: int) -> pd.DataFrame:
    """AUROC quantiles, the count above a threshold, and the spatial autocorrelation, per store.

    Parameters
    ----------
    heads : pandas.DataFrame
        As from :func:`load_heads`, joined to ``distance`` (NaN where the node has no PA number).
    far : int
        Nodes further than this many PA numbers from every anchor form the background set.
    high : float
        The AUROC threshold whose count is reported.
    core_prevalence : float
        Nodes above this prevalence form the core set, which cannot be read by presence/absence.
    window : int
        Passed to :func:`spatial_autocorrelation`.

    Returns
    -------
    pandas.DataFrame
        One row per store.
    """
    rows = []
    for store, group in heads.groupby("store", sort=True):
        background = group[group["distance"] > far].dropna(subset=["pa_number"])
        core = group[group["prevalence"] > core_prevalence]
        ordered = background.sort_values("pa_number")
        r_value, n_used = spatial_autocorrelation(
            ordered["pa_number"].to_numpy(dtype=float), ordered["auroc"].to_numpy(dtype=float), window
        )
        rows.append(
            {
                "store": store,
                "n_nodes": len(group),
                "auroc_p5": round(float(group["auroc"].quantile(0.05)), 4),
                "auroc_median": round(float(group["auroc"].median()), 4),
                "auroc_p75": round(float(group["auroc"].quantile(0.75)), 4),
                "auroc_p95": round(float(group["auroc"].quantile(0.95)), 4),
                "auroc_max": round(float(group["auroc"].max()), 4),
                "n_core": len(core),
                "core_auroc_median": round(float(core["auroc"].median()), 4),
                "n_background": len(background),
                "background_auroc_median": round(float(background["auroc"].median()), 4),
                f"n_at_or_above_{high}": int((group["auroc"] >= high).sum()),
                "spatial_autocorrelation_r": None if np.isnan(r_value) else round(r_value, 3),
                "spatial_autocorrelation_n": n_used,
                "spatial_autocorrelation_window_pa": window,
            }
        )
    return pd.DataFrame(rows)


def neighbourhood_table(heads: pd.DataFrame, within: int, names: pd.DataFrame | None) -> pd.DataFrame:
    """One row per node within `within` PA numbers of an anchor, with every store's score.

    Parameters
    ----------
    heads : pandas.DataFrame
        As from :func:`load_heads`, joined to the anchor columns.
    within : int
        The PA-number radius.
    names : pandas.DataFrame, optional
        ``pa9k_locus_names.csv``; its ``display_name`` is joined when given.

    Returns
    -------
    pandas.DataFrame
        Ordered by anchor, then by signed distance, so each locus reads along the chromosome.
    """
    near = heads[heads["distance"] <= within]
    wide = near.pivot_table(index="node_id", columns="store", values=["auroc", "rank"])
    wide.columns = [f"{store}_{field}" for field, store in wide.columns]
    meta = (
        near[["node_id", "pa_number", "pa", "nearest_anchor", "signed_distance", "distance", "prevalence"]]
        .drop_duplicates("node_id")
        .set_index("node_id")
    )
    out = meta.join(wide)
    if names is not None:
        out = out.join(names.set_index("node_id")[["display_name", "prevalence_band"]])
    return out.reset_index().sort_values(["nearest_anchor", "signed_distance"])


def main(argv: list[str] | None = None) -> None:
    """Build the three tables and the manifest.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heads", nargs="+", required=True, help="store=path/to/per_node_lr_<drug>.csv")
    parser.add_argument("--drug", required=True)
    parser.add_argument("--pa-numbers", type=Path, required=True)
    parser.add_argument("--names", type=Path, default=None)
    parser.add_argument("--anchors", nargs="+", required=True, help="name=PAxxxx, fixed in advance")
    parser.add_argument("--within", type=int, default=5, help="radius of the neighbourhood table")
    parser.add_argument("--far", type=int, default=20, help="background = further than this from every anchor")
    parser.add_argument("--high", type=float, default=0.70, help="the AUROC threshold whose count is reported")
    parser.add_argument("--core-prevalence", type=float, default=0.99)
    parser.add_argument("--window", type=int, default=3, help="PA radius for the spatial autocorrelation")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    anchors: dict[str, float] = {}
    anchor_labels: dict[str, str] = {}
    for item in args.anchors:
        name, _, label = item.partition("=")
        if not name or not label:
            raise ValueError(f"--anchors wants name=PAxxxx, got {item!r}")
        anchors[name] = pa_number(label)
        anchor_labels[name] = label

    heads = load_heads(args.heads, args.drug)
    pa_numbers = load_pa_numbers(args.pa_numbers)
    anchored = nearest_anchor(pa_numbers, anchors)
    heads = heads.merge(anchored, left_on="node_id", right_index=True, how="left")
    names = pd.read_csv(args.names) if args.names is not None else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bands = band_table(heads.dropna(subset=["distance"]))
    bands.to_csv(args.out_dir / "node_head_scores_by_locus_distance.csv", index=False)
    neighbours = neighbourhood_table(heads.dropna(subset=["distance"]), args.within, names)
    neighbours.to_csv(args.out_dir / "determinant_neighbourhood_node_ranks.csv", index=False)
    distribution = distribution_table(heads, args.far, args.high, args.core_prevalence, args.window)
    distribution.to_csv(args.out_dir / "node_head_score_distribution.csv", index=False)

    with_pa = heads.dropna(subset=["pa_number"])
    per_store = len(heads) // heads["store"].nunique()
    manifest = {
        "analysis": "node_head_scores_by_locus_distance",
        "drug": args.drug,
        "heads": {item.partition("=")[0]: item.partition("=")[2] for item in args.heads},
        "impute_modes": sorted(set(heads["impute_mode"].astype(str))),
        "pa_numbers": str(args.pa_numbers),
        "names": None if args.names is None else str(args.names),
        "anchors": dict(anchor_labels),
        "within_pa": args.within,
        "far_pa": args.far,
        "high_auroc": args.high,
        "core_prevalence": args.core_prevalence,
        "autocorrelation_window_pa": args.window,
        "n_nodes_per_store": per_store,
        "n_nodes_with_pa_number": len(with_pa) // heads["store"].nunique(),
        "n_nodes_within_pa": int(len(neighbours)),
        "distance_bands": [label for _, _, label in DISTANCE_BANDS],
    }
    (args.out_dir / "node_head_scores_by_locus_distance_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(bands.to_string(index=False))
    print()
    print(distribution.to_string(index=False))


if __name__ == "__main__":
    main()
