"""Every genome's per-protein vectors, written once laid out by Nuna node instead of by genome.

The per-protein stores are **genome-major**: one ``.pt`` per genome holding all ~6,100 of its proteins.
Every consumer that wants *one gene across all genomes* — layer 1 of the two-layer gene head, the per-node
screen, the joint group lasso — therefore reads every genome's whole file and throws away all but the
handful of proteins it wanted, and it does that **once per batch of nodes**. Measured on Codon, a
concatenated-slot layer-1 job spent 125 s per batch scanning and 0.22 s per node fitting: the arithmetic
was 4 % of the wall and the other 96 % was reading, converting and tupling 6,101 proteins per genome, 56
times over.

This module writes the transpose once. A node's carriers are contiguous, so a consumer reads exactly the
rows it asked for and never opens a genome file at all.

What it is **not**: it holds no labels, no splits, no drug and no cohort. It is a second physical layout of
the same numbers, keyed by (Nuna assignment table, per-protein store). One store therefore serves every
drug, every cohort, every penalty and every future cohort drawn from the same genomes — which is the point,
since a C1 sweep over three cohorts and ten drugs is 300 jobs that each used to rescan the whole store.

Precision
---------
The per-protein stores hold **bfloat16**, which the reader widens to float32. bfloat16 *is* the top 16 bits
of the float32, so the blocks are written as those bits (``uint16``) and widened back by a shift: exact, and
half the bytes of a float32 mirror (107 GB against 214 GB per store, over 9,044 PsA genomes). :func:`build`
refuses a store whose values are not bfloat16-derived rather than quietly rounding them — see
:func:`bf16_bits`.

Layout, under ``<out_dir>/<name>/``::

    blocks_<shard>.npy   uint16 [pairs, dim]   bfloat16 bit patterns, node-major, nodes ascending
    index.npz            what each row is (below)
    manifest.json

``index.npz``::

    node_ids       int64 [n_nodes]        ascending
    shard_of_node  int32 [n_nodes]
    n_pairs        int64 [n_nodes]        genomes carrying the node, single-copy
    pair_genome    int32 [sum n_pairs]    row into sample_ids, in the blocks' order
    sample_ids     str   [n_genomes]      the genomes whose store could be read, in build order
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bacpredict.engine.embedding.nuna_assignments import NunaAssignments, load_nuna_assignments
from bacpredict.engine.embedding.segment_embedding_extractor import collect_core_subset
from bacpredict.engine.embedding.segment_locator import NunaNodeLocator

logger = logging.getLogger(__name__)


def _shard_path(directory: Path, shard: int) -> Path:
    return Path(directory) / f"blocks_{shard:03d}.npy"


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 rows → their bfloat16 bit patterns, refusing any value that is not already bfloat16.

    A bfloat16 widened to float32 has 16 zero low bits, so dropping them is lossless and reversible. A
    value with a low bit set did not come from a bfloat16 store, and truncating it would silently round
    every embedding in the mirror — so it raises instead. This is the one place the mirror could differ
    from the store it mirrors, and it is checked on every row, not sampled.
    """
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    if (bits & np.uint32(0xFFFF)).any():
        raise ValueError(
            "an embedding value is not bfloat16-derived (its low 16 float32 bits are not zero), so the "
            "uint16 mirror would round it. Write this store with store_dtype float32 instead."
        )
    return (bits >> np.uint32(16)).astype(np.uint16)


def widen(bits: np.ndarray) -> np.ndarray:
    """bfloat16 bit patterns → float32, exactly: the bits go back into the top half of the word."""
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _shard_nodes(node_keys: list[str], assignments: NunaAssignments, sweep_ids: list[str], *,
                 nodes_per_shard: int, pairs_per_shard: int) -> list[list[str]]:
    """Pack the nodes into shards under both caps, keeping them in ascending node order.

    The carrier counts come from the assignment table alone — no ``.pt`` is opened — so this is free
    beside the scans it sizes. A node whose own carriers exceed ``pairs_per_shard`` gets a shard to
    itself rather than being split, because a node's rows must stay contiguous for the reader.
    """
    counts: dict[str, int] = {}
    for sid in sweep_ids:
        ids = assignments.node_ids(sid)
        if ids is None:
            continue
        for node in np.unique(ids):
            key = str(node)
            counts[key] = counts.get(key, 0) + 1
    shards: list[list[str]] = []
    current: list[str] = []
    pairs = 0
    for key in node_keys:
        n = counts.get(key, 0)
        if current and (len(current) >= nodes_per_shard or pairs + n > pairs_per_shard):
            shards.append(current)
            current, pairs = [], 0
        current.append(key)
        pairs += n
    if current:
        shards.append(current)
    return shards


def build(
    *,
    nuna_assignments: Path,
    embed_dir: Path,
    out_dir: Path,
    name: str,
    store_kind: str = "esm",
    genomes: list[str] | None = None,
    nodes: list[int] | None = None,
    nodes_per_shard: int = 5400,
    pairs_per_shard: int = 4_000_000,
) -> dict:
    """Write the node-major mirror of one per-protein store.

    One genome scan per shard, holding only that shard's blocks: the shard size is what bounds peak RAM,
    and nothing else about the build depends on it. Nodes are written in ascending id, and a node's
    carriers in the order the genomes were scanned, so the layout is reproducible from the manifest alone.

    Parameters
    ----------
    nuna_assignments, embed_dir, store_kind
        The assignment table, and the per-protein store it indexes.
    out_dir, name
        The mirror goes to ``<out_dir>/<name>``.
    genomes
        The genomes to mirror. ``None`` takes every genome in the assignment table.
    nodes
        The nodes to mirror. ``None`` takes every node any mirrored genome carries — the full mirror, which
        is what makes it floor-free and so reusable at any prevalence cut.
    nodes_per_shard
        The most nodes in one shard file.
    pairs_per_shard
        The most (genome, node) pairs in one shard file, and what actually bounds the build's memory:
        a shard costs about ``pairs x dim x 6`` bytes while it is assembled (the scan's float32, which
        is dropped node by node, plus the bfloat16 block being filled). **Node count does not bound
        it** — Nuna's low node ids are its core genes, so a shard of the first 5,400 nodes is nearly
        5,400 x every genome, while a shard of the last 5,400 is a few hundred pairs. Sizing by nodes
        alone is what made the first build ask for about 375 GB on shard 1 and get killed.

    Returns
    -------
    dict
        The manifest, also written into the store.
    """
    directory = Path(out_dir) / name
    assignments = load_nuna_assignments(Path(nuna_assignments), genomes=genomes)
    sweep_ids = list(assignments.genomes) if genomes is None else [str(g) for g in genomes]
    locator = NunaNodeLocator(embed_dir=Path(embed_dir), assignments=assignments, store_kind=store_kind)

    if nodes is None:
        seen: set[str] = set()
        for sid in sweep_ids:
            ids = locator.discover_ids(sid)
            if ids:
                seen.update(ids)
        node_keys = sorted(seen, key=int)
    else:
        node_keys = sorted({str(n) for n in nodes}, key=int)
    if not node_keys:
        raise ValueError("no node to mirror: the assignment table covers none of these genomes")

    directory.mkdir(parents=True, exist_ok=True)
    shards = _shard_nodes(node_keys, assignments, sweep_ids, nodes_per_shard=nodes_per_shard,
                          pairs_per_shard=pairs_per_shard)
    n_shards = len(shards)
    logger.info("node-major mirror: %d genomes, %d nodes in %d shards (at most %d nodes and %d pairs "
                "each) -> %s", len(sweep_ids), len(node_keys), n_shards, nodes_per_shard,
                pairs_per_shard, directory)

    read_ids: list[str] = []
    row_of: dict[str, int] = {}
    kept_nodes: list[int] = []
    shard_of_node: list[int] = []
    n_pairs: list[int] = []
    pair_genome: list[np.ndarray] = []
    dim = 0
    for shard, keys in enumerate(shards):
        matrices, batch_read_ids = collect_core_subset(locator, sweep_ids, set(keys), store_dtype="float32")
        if not read_ids:  # identical across shards: every readable genome, in scan order
            read_ids = batch_read_ids
            row_of = {s: i for i, s in enumerate(read_ids)}
        elif batch_read_ids != read_ids:
            raise RuntimeError("the readable genomes changed between two scans of the same store")
        # A node no readable genome carries is not in the mirror, and is not an error.
        here = [key for key in keys if key in matrices]
        dim = int(matrices[here[0]][1].shape[1]) if here and not dim else dim
        # Filled a node at a time and the float32 dropped as it goes, so the shard is never held twice.
        blocks = np.empty((sum(len(matrices[key][0]) for key in here), dim), dtype=np.uint16)
        at = 0
        for key in here:
            present_ids, x = matrices.pop(key)
            rows = np.array([row_of[s] for s in present_ids], dtype=np.int32)
            if len(np.unique(rows)) != len(rows):
                raise RuntimeError(f"node {key}: a genome is listed twice among its carriers")
            if int(x.shape[1]) != dim:
                raise RuntimeError(f"node {key}: {x.shape[1]} columns, not {dim} — the store changed width")
            blocks[at : at + len(rows)] = bf16_bits(x)
            at += len(rows)
            kept_nodes.append(int(key))
            shard_of_node.append(shard)
            n_pairs.append(len(rows))
            pair_genome.append(rows)
        np.save(_shard_path(directory, shard), blocks)
        logger.info("mirror shard %d/%d: %d nodes, %d blocks, %.2f GB", shard + 1, n_shards, len(here),
                    len(blocks), blocks.nbytes / 1e9)
        del matrices, blocks

    np.savez(
        directory / "index.npz",
        node_ids=np.array(kept_nodes, dtype=np.int64),
        shard_of_node=np.array(shard_of_node, dtype=np.int32),
        n_pairs=np.array(n_pairs, dtype=np.int64),
        pair_genome=(np.concatenate(pair_genome) if pair_genome else np.empty(0, dtype=np.int32)),
        sample_ids=np.array(read_ids, dtype=str),
    )
    manifest = {
        "analysis": "node_major_store",
        "store": str(directory),
        "nuna": assignments.summary(),
        "embed_dir": str(Path(embed_dir)),
        "store_kind": store_kind,
        "dtype": "uint16 (bfloat16 bit patterns; widen() returns float32)",
        "dim": dim,
        "n_nodes": len(kept_nodes),
        "n_shards": n_shards,
        "nodes_per_shard": nodes_per_shard,
        "pairs_per_shard": pairs_per_shard,
        "n_genomes_read": len(read_ids),
        "n_genomes_unreadable": len(sweep_ids) - len(read_ids),
        "n_pairs": int(sum(n_pairs)),
        "bytes": int(sum(n_pairs)) * dim * 2,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("wrote %s: %d nodes, %d genomes, %d blocks (%.1f GB)", directory, len(kept_nodes),
                len(read_ids), sum(n_pairs), manifest["bytes"] / 1e9)
    return manifest


@dataclass
class NodeMajorStore:
    """One mirror opened for reading: the index in memory, the blocks left on disk until asked for."""

    directory: Path
    manifest: dict
    node_ids: np.ndarray
    shard_of_node: np.ndarray
    n_pairs: np.ndarray
    first_row: np.ndarray
    first_row_in_shard: np.ndarray
    pair_genome: np.ndarray
    sample_ids: np.ndarray

    @classmethod
    def open(cls, directory: Path) -> NodeMajorStore:
        """Read the index and manifest of the mirror at ``directory``."""
        directory = Path(directory)
        z = np.load(directory / "index.npz")
        node_ids = z["node_ids"].astype(np.int64)
        shard_of_node = z["shard_of_node"].astype(np.int64)
        if len(node_ids) and ((np.diff(node_ids) <= 0).any() or (np.diff(shard_of_node) < 0).any()):
            raise ValueError(f"{directory}: the index is not node-major (nodes and shards must ascend)")
        n_pairs = z["n_pairs"].astype(np.int64)
        first_row = np.concatenate([[0], np.cumsum(n_pairs)[:-1]]).astype(np.int64) if len(n_pairs) \
            else np.empty(0, dtype=np.int64)
        # Where a node's rows start inside its own shard file, not inside the whole mirror.
        first_of_shard = np.searchsorted(shard_of_node, np.arange(int(shard_of_node.max()) + 1)) \
            if len(shard_of_node) else np.empty(0, dtype=np.int64)
        in_shard = first_row - first_row[first_of_shard][shard_of_node] if len(n_pairs) \
            else np.empty(0, dtype=np.int64)
        return cls(directory=directory, manifest=json.loads((directory / "manifest.json").read_text()),
                   node_ids=node_ids, shard_of_node=shard_of_node, n_pairs=n_pairs, first_row=first_row,
                   first_row_in_shard=in_shard, pair_genome=z["pair_genome"].astype(np.int64),
                   sample_ids=z["sample_ids"].astype(str))

    @property
    def dim(self) -> int:
        """The embedding width."""
        return int(self.manifest["dim"])

    def _positions(self, read_ids: list[str]) -> np.ndarray:
        """For every store row, its index in ``read_ids``, or −1 for a genome this caller does not want."""
        where = {s: i for i, s in enumerate(read_ids)}
        return np.array([where.get(s, -1) for s in self.sample_ids], dtype=np.int64)

    def readable(self, sample_ids: list[str]) -> list[str]:
        """Those of ``sample_ids`` the mirror holds, in the caller's order — the caller's ``read_ids``."""
        have = set(self.sample_ids.tolist())
        return [s for s in sample_ids if s in have]

    def collect(
        self, nodes: set[str] | list[str], read_ids: list[str]
    ) -> dict[str, tuple[list[str], np.ndarray]]:
        """``{node key: (carrier ids in read_ids order, X[m, dim] float32)}``, from the mirror.

        What ``collect_core_subset`` returns for the same nodes and genomes, read from the mirror instead
        of from every genome's file. A node no wanted genome carries is left out, as the scan leaves it
        out. Reads one shard at a time, and only the rows it wants from it.
        """
        wanted = {str(n) for n in nodes}
        column_of = {int(n): i for i, n in enumerate(self.node_ids)}
        columns = np.array(sorted(column_of[int(n)] for n in wanted if int(n) in column_of), dtype=np.int64)
        position = self._positions(read_ids)
        out: dict[str, tuple[list[str], np.ndarray]] = {}
        if not len(columns):
            return out
        for shard in np.unique(self.shard_of_node[columns]):
            here = columns[self.shard_of_node[columns] == shard]
            picks = np.concatenate([np.arange(self.first_row_in_shard[c], self.first_row_in_shard[c]
                                              + self.n_pairs[c]) for c in here])
            blocks = np.load(_shard_path(self.directory, int(shard)), mmap_mode="r")[picks]
            at = 0
            for c in here:
                n = int(self.n_pairs[c])
                genome = self.pair_genome[self.first_row[c] : self.first_row[c] + n]
                pos = position[genome]
                keep = pos >= 0
                at_end = at + n
                if keep.any():
                    order = np.argsort(pos[keep], kind="stable")
                    rows = blocks[at:at_end][keep][order]
                    ids = [read_ids[i] for i in pos[keep][order]]
                    out[str(int(self.node_ids[c]))] = (ids, widen(rows))
                at = at_end
        return out


@dataclass
class MultiNodeMajorStore:
    """Several mirrors read as one: a node's vector is every mirror's columns laid end to end, in order.

    The concatenated slot (ESM then frozen Bacformer) is two mirrors, not a third one on disk. A genome any
    mirror cannot offer is dropped from all of them, exactly as ``NunaNodeLocator`` skips a genome whole
    when one of its stores misaligns — a half-width vector would be silently wrong rather than absent.
    """

    stores: tuple[NodeMajorStore, ...]

    @classmethod
    def open(cls, directories: list[Path]) -> MultiNodeMajorStore:
        """Open each mirror in column order."""
        if not directories:
            raise ValueError("no mirror to open")
        return cls(stores=tuple(NodeMajorStore.open(Path(d)) for d in directories))

    @property
    def dim(self) -> int:
        """The width of the concatenated vector."""
        return sum(s.dim for s in self.stores)

    def readable(self, sample_ids: list[str]) -> list[str]:
        """Those of ``sample_ids`` **every** mirror holds, in the caller's order."""
        ids = list(sample_ids)
        for store in self.stores:
            ids = store.readable(ids)
        return ids

    def collect(
        self, nodes: set[str] | list[str], read_ids: list[str]
    ) -> dict[str, tuple[list[str], np.ndarray]]:
        """As :meth:`NodeMajorStore.collect`, with the mirrors' columns laid end to end.

        A node is returned only where every mirror offers it for the same genomes; ``read_ids`` is already
        the intersection, so a disagreement here is a corrupt mirror and raises rather than silently
        narrowing a node to the genomes one of them happens to have.
        """
        if len(self.stores) == 1:
            return self.stores[0].collect(nodes, read_ids)
        per_store = [s.collect(nodes, read_ids) for s in self.stores]
        shared = set(per_store[0])
        for got in per_store[1:]:
            shared &= set(got)
        out: dict[str, tuple[list[str], np.ndarray]] = {}
        for key in shared:
            ids = per_store[0][key][0]
            for got in per_store[1:]:
                if got[key][0] != ids:
                    raise RuntimeError(f"node {key}: the mirrors disagree on which genomes carry it")
            out[key] = (ids, np.hstack([got[key][1] for got in per_store]))
        return out


def main(argv: list[str] | None = None) -> None:
    """Build one mirror."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nuna-assignments", type=Path, required=True)
    p.add_argument("--embed-dir", type=Path, required=True)
    p.add_argument("--store-kind", default="esm", choices=["esm", "baclm", "bacformer"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--name", required=True, help="the mirror's directory name under --out-dir")
    p.add_argument("--nodes-per-shard", type=int, default=5400)
    p.add_argument("--pairs-per-shard", type=int, default=4_000_000)
    p.add_argument("--genomes-from", type=Path, default=None,
                   help="a text file of genome ids, one per line; the whole table when omitted")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    genomes = None
    if args.genomes_from is not None:
        genomes = [line.strip() for line in args.genomes_from.read_text().splitlines() if line.strip()]
    manifest = build(nuna_assignments=args.nuna_assignments, embed_dir=args.embed_dir, out_dir=args.out_dir,
                     name=args.name, store_kind=args.store_kind, genomes=genomes,
                     nodes_per_shard=args.nodes_per_shard, pairs_per_shard=args.pairs_per_shard)
    print(json.dumps(manifest, indent=2, default=str))


if __name__ == "__main__":
    main()
