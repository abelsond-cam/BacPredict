"""CPM clusters of genomes on a k-nearest-neighbour graph, and how well R/S calls agree inside them.

The aim (David, 2026-12-11) is to thin a clonal cohort to one genome per cluster, by 10–50 % and aiming low,
choosing how hard to thin from how well calls agree within clusters and differ between neighbouring ones.

**Graph.** Each genome is linked to its ``k`` nearest under a distance (Bacformer mean cosine, or sketchlib
core + accessory); a link is kept when both genomes list each other. Links are unweighted, so CPM's γ is the
share of a cluster's possible links that must be present (Nuna's binary-edge CPM, ``leidenalg``
``CPMVertexPartition``, unit node sizes, iterated to stability, seed 0). A cluster cannot exceed about k/γ + 1.

**Two runs.**

* ``sweep`` clusters every genome of the cohort without reference to calls, at each ``k`` and γ, and grades the
  partition against one drug's calls.
* ``call-switch`` builds one drug's graph over its called genomes only: each genome walks its ``k`` neighbours
  nearest first and stops at the first with a different call; a link is kept when both genomes accept each
  other. Every cluster then holds one call. It writes the thinned genome list (one medoid per cluster).

**Within-cluster concordance**, per called genome with at least one other called genome in its cluster: 1 if its
call is the majority call of the *other* called members, ½ on a tie, 0 otherwise. Leaving the genome out of its
own majority keeps a two-genome cluster from agreeing with itself. **Neighbour concordance**, for the same
genomes: the same score against the called members of the cluster holding its nearest called genome outside
its own cluster. Both are reported overall and by cluster size.

Calls come from :func:`load_splits` (every split: thinning precedes the split, which is redrawn after it).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.splits.load_splits import load_splits
from bacpredict.engine.splits.nearest_neighbour_call_concordance import cohort_samples, load_sources

#: measure name -> (source, measure within the source); the two whole-genome measures of Step 2.
MEASURES = {"bacformer": ("bacformer", "all"), "sketchlib": ("sketchlib", "core_accessory")}

#: Cluster-size bins (genomes) for the by-size rows: (label, lo, hi) inclusive.
SIZE_BINS = (("2", 2, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-20", 11, 20), ("21+", 21, 10**9))


def knn_indices(D: np.ndarray, k: int) -> np.ndarray:
    """``[n, k]`` indices of each row's ``k`` nearest, self excluded, ties broken by index."""
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1, kind="stable")[:, :k]


def mutual_edges(ind: np.ndarray, accept: np.ndarray | None = None) -> np.ndarray:
    """``[M, 2]`` pairs ``i < j`` where each lists (and, with ``accept``, accepts) the other."""
    n, k = ind.shape
    src = np.repeat(np.arange(n), k)
    dst = ind.ravel()
    if accept is not None:
        keep = accept.ravel()
        src, dst = src[keep], dst[keep]
    fwd = src.astype(np.int64) * n + dst
    both = np.intersect1d(fwd, dst.astype(np.int64) * n + src)
    i, j = both // n, both % n
    lo = i < j
    return np.column_stack([i[lo], j[lo]])


def call_switch_accept(ind: np.ndarray, calls: np.ndarray) -> np.ndarray:
    """``[n, k]`` True for each neighbour a genome accepts: those before the first with a different call."""
    same = calls[ind] == calls[:, None]
    return np.cumprod(same, axis=1).astype(bool)


def cpm_labels(n: int, edges: np.ndarray, gamma: float, seed: int = 0) -> np.ndarray:
    """Unweighted CPM partition of ``n`` nodes → a dense label per node."""
    import igraph as ig
    import leidenalg as la

    g = ig.Graph(n=n, edges=[tuple(e) for e in edges.tolist()])
    part = la.find_partition(g, la.CPMVertexPartition, resolution_parameter=gamma, n_iterations=-1, seed=seed)
    return np.asarray(part.membership, dtype=np.int64)


def medoids(labels: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Per genome, True for its cluster's medoid (smallest summed distance to the cluster; lowest index on a tie)."""
    keep = np.zeros(len(labels), dtype=bool)
    for c in np.unique(labels):
        m = np.flatnonzero(labels == c)
        keep[m[np.argmin(D[np.ix_(m, m)].sum(axis=1))]] = True
    return keep


def _majority_score(call: np.ndarray, n_r: np.ndarray, n_s: np.ndarray) -> np.ndarray:
    mine = np.where(call == 1, n_r, n_s)
    other = np.where(call == 1, n_s, n_r)
    return np.where(mine > other, 1.0, np.where(mine == other, 0.5, 0.0))


def cluster_concordance(labels: np.ndarray, calls: np.ndarray, D: np.ndarray) -> pd.DataFrame:
    """Rows ``all`` and one per size bin: clusters, genomes, scored genomes, within and neighbour concordance.

    ``calls`` is 0/1 with NaN for a genome without a call.
    """
    called = ~np.isnan(calls)
    _, lab = np.unique(labels, return_inverse=True)
    n_clusters = lab.max() + 1
    size = np.bincount(lab, minlength=n_clusters)
    c = calls[called].astype(int)
    lab_c = lab[called]
    n_r = np.bincount(lab_c, weights=(c == 1), minlength=n_clusters)
    n_s = np.bincount(lab_c, weights=(c == 0), minlength=n_clusters)

    # within: the other called members of my cluster
    r_other = n_r[lab_c] - (c == 1)
    s_other = n_s[lab_c] - (c == 0)
    scored = (r_other + s_other) > 0
    within = _majority_score(c, r_other, s_other)

    # neighbour: the cluster of my nearest called genome outside my own cluster
    Dc = D[np.ix_(called, called)].copy()
    Dc[lab_c[:, None] == lab_c[None, :]] = np.inf
    has_out = np.isfinite(Dc).any(axis=1)
    nb = lab_c[np.argmin(Dc, axis=1)]
    neighbour = np.where(has_out, _majority_score(c, n_r[nb], n_s[nb]), np.nan)

    rows = []
    gsize = size[lab_c]
    for name, lo, hi in (("all", 2, 10**9), *SIZE_BINS):
        in_bin = (size >= lo) & (size <= hi)
        g = scored & (gsize >= lo) & (gsize <= hi)
        rows.append(
            {
                "cluster_size": name,
                "n_clusters": int(in_bin.sum()) if name != "all" else int(n_clusters),
                "n_genomes": int(size[in_bin].sum()) if name != "all" else int(len(labels)),
                "n_scored": int(g.sum()),
                "within_concordance": within[g].mean() if g.any() else np.nan,
                "neighbour_concordance": np.nanmean(neighbour[g]) if g.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _drug_calls(split_table: Path, species: str | None, samples: list[str]) -> np.ndarray:
    label_map = load_splits(split_table, species=species)[0]
    return np.array([label_map.get(s, np.nan) for s in samples], dtype=float)


def sweep(samples, D, calls, ks, gammas, seed=0) -> pd.DataFrame:
    """One block of :func:`cluster_concordance` rows per ``(k, γ)``, with the reduction from one per cluster."""
    out = []
    for k in ks:
        edges = mutual_edges(knn_indices(D, k))
        for gamma in gammas:
            labels = cpm_labels(len(samples), edges, gamma, seed=seed)
            t = cluster_concordance(labels, calls, D)
            n_clusters = len(np.unique(labels))
            t.insert(0, "gamma", gamma)
            t.insert(0, "k", k)
            t["reduction"] = 1 - n_clusters / len(samples)
            t["largest_cluster"] = int(np.bincount(labels).max())
            t["n_edges"] = len(edges)
            out.append(t)
    return pd.concat(out, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    """``sweep`` (call-blind clusters, graded) or ``call-switch`` (one drug, clusters of one call)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sweep", "call-switch"):
        p = sub.add_parser(name)
        p.add_argument("--split-dir", required=True, type=Path)
        p.add_argument("--drug", required=True)
        p.add_argument("--species", default=None)
        p.add_argument("--sketch-npz", type=Path, default=None)
        p.add_argument("--means-dir", type=Path, default=None)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out-dir", required=True, type=Path)
    s = sub.choices["sweep"]
    s.add_argument("--measures", default="bacformer,sketchlib")
    s.add_argument("--k", default="15,30")
    s.add_argument("--gamma", default="0.8,0.85,0.9,0.95")
    w = sub.choices["call-switch"]
    w.add_argument("--measure", default="bacformer", choices=list(MEASURES))
    w.add_argument("--k", type=int, required=True)
    w.add_argument("--gamma", type=float, required=True)
    args = ap.parse_args(argv)

    sources = load_sources(args.sketch_npz, args.means_dir)
    split_table = args.split_dir / f"{args.drug}_split.csv"
    cohort = cohort_samples(args.split_dir, args.species)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.cmd == "sweep":
        names = args.measures.split(",")
        # every measure on the same genomes, so the rows compare
        have = set(cohort).intersection(*(sources[MEASURES[m][0]].samples for m in names))
        samples = [s for s in cohort if s in have]
        calls = _drug_calls(split_table, args.species, samples)
        print(f"{len(samples)} of {len(cohort)} cohort genomes in every measure; {int((~np.isnan(calls)).sum())} "
              f"with a {args.drug} call", flush=True)  # fmt: skip
        tables = []
        for m in names:
            source, measure = MEASURES[m]
            D = sources[source].distance(measure, samples, samples)
            t = sweep(samples, D, calls, [int(x) for x in args.k.split(",")],
                      [float(x) for x in args.gamma.split(",")], seed=args.seed)  # fmt: skip
            t.insert(0, "measure", m)
            tables.append(t)
        table = pd.concat(tables, ignore_index=True)
        table.insert(0, "drug", args.drug)
        table.to_csv(args.out_dir / f"cpm_sweep_{args.drug}.csv", index=False)
        with pd.option_context("display.width", 220, "display.max_rows", 500):
            print(table[table["cluster_size"] == "all"].round(3).to_string(index=False))
        return 0

    source, measure = MEASURES[args.measure]
    have = set(sources[source].samples)
    calls_all = _drug_calls(split_table, args.species, cohort)
    samples = [s for s, y in zip(cohort, calls_all, strict=True) if s in have and not np.isnan(y)]
    calls = _drug_calls(split_table, args.species, samples)
    D = sources[source].distance(measure, samples, samples)
    ind = knn_indices(D, args.k)
    edges = mutual_edges(ind, call_switch_accept(ind, calls))
    labels = cpm_labels(len(samples), edges, args.gamma, seed=args.seed)
    t = cluster_concordance(labels, calls, D)
    n_clusters = len(np.unique(labels))
    t.insert(0, "gamma", args.gamma)
    t.insert(0, "k", args.k)
    t.insert(0, "measure", args.measure)
    t.insert(0, "drug", args.drug)
    t["reduction"] = 1 - n_clusters / len(samples)
    t["largest_cluster"] = int(np.bincount(labels).max())
    stem = f"call_switch_{args.drug}_{args.measure}_k{args.k}_g{args.gamma}"
    t.to_csv(args.out_dir / f"{stem}.csv", index=False)
    pd.DataFrame({"Sample": samples, "cluster": labels, "call": calls.astype(int), "keep": medoids(labels, D)}).to_csv(
        args.out_dir / f"{stem}_genomes.csv", index=False
    )
    print(t.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
