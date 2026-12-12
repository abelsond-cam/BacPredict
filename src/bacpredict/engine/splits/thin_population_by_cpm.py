r"""Thin a cohort to one genome per CPM cluster, with the clusters constrained to hold a single R/S call.

The unconstrained sweep (:mod:`genome_knn_cpm`) clusters genomes on a mutual k-nearest graph and then asks how
well calls agree inside the clusters. This module adds the constraint David asked for on 2026-12-12: **an edge
to a genome with a different call is not allowed**, so a cluster cannot straddle a phenotype boundary and
within-cluster concordance is 1 by construction. What is then informative is how many clusters survive, how
much of the cohort that keeps, and whether the clusters still differ from their neighbours.

**The node set is one drug's called genomes**, not the whole cohort: the thinned list is per-drug, so a genome
without a call for the drug cannot be kept or dropped by it. Every rule below runs on that same node set, so
the rows compare; they do **not** compare with `genome_knn_cpm sweep`, which clusters all 9,017 cohort genomes.

**The three rules** (``--rules``), applied to each genome's ``k`` nearest under the measure:

``none``
    No constraint. The baseline, on the called genomes only.
``prune``
    Every neighbour with a different call is dropped, and the rest of the ``k`` are kept. A genome therefore
    still links to a concordant neighbour that lies beyond a discordant one.
``halt``
    The genome takes its neighbours in ascending distance and **stops at the first with a different call**,
    dropping that neighbour and every one after it. This is Nuna's ρ-walk rule
    (``nuna.tl.cluster.rho_walk``, ``edge_rule="mutual"``) with "ρ stays under the ceiling" replaced by "the
    call does not change": each walk is independent, and an edge forms where both ends accepted the other.

``prune`` and ``halt`` differ only when a discordant genome sorts ahead of a concordant one: ``prune`` reaches
across a phenotype boundary to a more distant concordant genome, ``halt`` treats the boundary as the edge of
the cluster. **``prune`` is the rule of record** (David, 2026-12-12, having seen both); ``halt`` is kept
selectable because it is the Nuna rule and the comparison is on file.

After the edges, everything is the sweep's machinery unchanged — mutual k-nearest, unweighted CPM
(``leidenalg`` ``CPMVertexPartition``, unit node sizes, ``n_iterations=-1``, seed 0), the same within and
neighbour concordance, the same medoid keep rule — imported from :mod:`genome_knn_cpm` rather than rewritten,
so a row here and a row there are the same estimator.

Outputs, under ``--out-dir``:

* ``thin_<drug>.csv`` — one block of rows per (measure, rule, k, γ): clusters, reduction, within and neighbour
  concordance overall and by cluster size, largest cluster, edges kept and edges dropped by the rule.
* ``thin_<drug>_<measure>_<rule>_k<k>_g<γ>_genomes.csv`` — per genome: its cluster, its call, and whether it is
  the cluster's medoid, which is the genome the thinned training set would keep.

Example
-------
::

    python -m bacpredict.engine.splits.thin_population_by_cpm --split-dir $SPLITS --drug meropenem \
        --species paeruginosa --sketch-npz $OUT/sketchlib/sketchlib_dists.npz --means-dir $OUT/bacformer_means \
        --measures bacformer,sketchlib --rules none,prune,halt --k 3,5,10 --gamma 0.8 --out-dir $OUT/thin
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.splits.genome_knn_cpm import (
    MEASURES,
    _drug_calls,
    cluster_concordance,
    cpm_labels,
    knn_indices,
    medoids,
    mutual_edges,
)
from bacpredict.engine.splits.nearest_neighbour_call_concordance import cohort_samples, load_sources

#: The edge rules, in the order they are reported.
RULES = ("none", "prune", "halt")


def accept_matrix(ind: np.ndarray, calls: np.ndarray, rule: str) -> np.ndarray | None:
    """``[n, k]`` True for each neighbour a genome offers an edge to under ``rule``; ``None`` for no constraint.

    Parameters
    ----------
    ind
        ``[n, k]`` neighbour indices, nearest first.
    calls
        ``[n]`` of 0/1. Every node must have a call: the graph is built over one drug's called genomes.
    rule
        One of :data:`RULES`.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {', '.join(RULES)}, got {rule!r}")
    if rule == "none":
        return None
    if np.isnan(np.asarray(calls, dtype=float)).any():
        raise ValueError("a constrained graph needs a call for every node")
    same = calls[ind] == calls[:, None]
    return same if rule == "prune" else np.cumprod(same, axis=1).astype(bool)


def thin(
    samples: list[str],
    D: np.ndarray,
    calls: np.ndarray,
    rules: list[str],
    ks: list[int],
    gammas: list[float],
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[tuple[str, int, float], np.ndarray]]:
    """One block of :func:`cluster_concordance` rows per (rule, k, γ), and that block's cluster labels.

    Returns
    -------
    table
        The rows, with ``reduction``, ``largest_cluster``, ``n_edges`` and ``n_edges_dropped`` added.
    labels
        ``(rule, k, γ) -> [n]`` cluster label per genome, for writing the thinned lists.
    """
    out, label_map = [], {}
    for k in ks:
        ind = knn_indices(D, k)
        n_unconstrained = len(mutual_edges(ind))
        for rule in rules:
            edges = mutual_edges(ind, accept_matrix(ind, calls, rule))
            for gamma in gammas:
                labels = cpm_labels(len(samples), edges, gamma, seed=seed)
                t = cluster_concordance(labels, calls, D)
                t.insert(0, "gamma", gamma)
                t.insert(0, "k", k)
                t.insert(0, "rule", rule)
                t["reduction"] = 1 - len(np.unique(labels)) / len(samples)
                t["largest_cluster"] = int(np.bincount(labels).max())
                t["n_edges"] = len(edges)
                t["n_edges_dropped"] = n_unconstrained - len(edges)
                out.append(t)
                label_map[(rule, k, gamma)] = labels
    return pd.concat(out, ignore_index=True), label_map


def main(argv: list[str] | None = None) -> int:
    """Run the rules × k × γ grid for one drug and write the tables and the thinned genome lists."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", required=True, type=Path)
    ap.add_argument("--drug", required=True)
    ap.add_argument("--species", default=None)
    ap.add_argument("--sketch-npz", type=Path, default=None)
    ap.add_argument("--means-dir", type=Path, default=None)
    ap.add_argument("--measures", default="bacformer,sketchlib")
    ap.add_argument("--rules", default="none,prune")  # prune is the rule of record; halt stays selectable
    ap.add_argument("--k", default="3,5,10")
    ap.add_argument("--gamma", default="0.8")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args(argv)

    sources = load_sources(args.sketch_npz, args.means_dir)
    names = args.measures.split(",")
    rules = args.rules.split(",")
    ks = [int(x) for x in args.k.split(",")]
    gammas = [float(x) for x in args.gamma.split(",")]
    split_table = args.split_dir / f"{args.drug}_split.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # one node set for every measure and rule, so the rows compare: this drug's called genomes
    cohort = cohort_samples(args.split_dir, args.species)
    have = set(cohort).intersection(*(sources[MEASURES[m][0]].samples for m in names))
    called = _drug_calls(split_table, args.species, cohort)
    samples = [s for s, y in zip(cohort, called, strict=True) if s in have and not np.isnan(y)]
    calls = _drug_calls(split_table, args.species, samples)
    print(f"{len(samples)} genomes with a {args.drug} call, in every measure, of {len(cohort)} in the cohort; "
          f"{int((calls == 1).sum())} R, {int((calls == 0).sum())} S", flush=True)  # fmt: skip

    tables = []
    for m in names:
        source, measure = MEASURES[m]
        D = sources[source].distance(measure, samples, samples)
        t, labels = thin(samples, D, calls, rules, ks, gammas, seed=args.seed)
        t.insert(0, "measure", m)
        tables.append(t)
        for (rule, k, gamma), lab in labels.items():
            pd.DataFrame(
                {"Sample": samples, "cluster": lab, "call": calls.astype(int), "keep": medoids(lab, D)}
            ).to_csv(args.out_dir / f"thin_{args.drug}_{m}_{rule}_k{k}_g{gamma}_genomes.csv", index=False)
    table = pd.concat(tables, ignore_index=True)
    table.insert(0, "drug", args.drug)
    table.to_csv(args.out_dir / f"thin_{args.drug}.csv", index=False)
    with pd.option_context("display.width", 240, "display.max_rows", 500):
        print(table[table["cluster_size"] == "all"].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
