"""Write every in-band Nuna node's embedding blocks once, for the joint group lasso.

The joint group lasso (:mod:`.fit_joint_group_lasso`) fits every gene's 960 weights together, so it needs
every gene's embedding for every genome at once. Held as a genomes x nodes x 960 array that is 131 GB for
the train genomes alone, and more than half of it is zeros: a genome carries about 6,100 of the 14,007
nodes. This module writes only the blocks that exist, node by node, and :class:`NodeBlockStore` reads
them back.

The nodes, the genomes and the vectors are the ones layer 1 of the two-layer gene head read
(:func:`.write_per_node_cross_fit_scores.sweep_train_band` and ``collect_core_subset``): the same
train-prevalence floor measured on train only, the same single-copy rule, the same store and precision.
So the two models are fitted on the same numbers, which is what makes their comparison one of estimators.
:func:`verify_against_scores` holds the store to that: it rebuilds named nodes' layer-1 columns from the
blocks and compares them, genome by genome, with a score matrix layer 1 wrote.

Layout, under ``<out_dir>/node_blocks_<drug>/``::

    train_blocks_<shard>.npy   float32 [pairs, dim]   one row per (node, train genome) that carries it
    other_blocks_<shard>.npy   float32 [pairs, dim]   the same for validate, holdout and holdout_st genomes
    index.npz                  what each row is (below)
    manifest.json

Rows are node-major: every row of one node is contiguous, nodes ascend, and a shard holds one batch of
nodes. ``index.npz``::

    node_ids            int64 [n_nodes]     ascending
    shard_of_node       int32 [n_nodes]
    n_train_pairs       int64 [n_nodes]     train genomes that carry the node (equals layer 1's count)
    n_other_pairs       int64 [n_nodes]
    train_pair_genome   int32 [sum n_train_pairs]   row into sample_ids, in the blocks' order
    other_pair_genome   int32 [sum n_other_pairs]
    sample_ids, split, label                [n_genomes]   train first, in split-table order
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bacpredict.engine.embedding.segment_embedding_extractor import collect_core_subset
from bacpredict.engine.segment_amr_lr.fit_lr import cross_fit_segment_logits
from bacpredict.engine.segment_amr_lr.node_set_mean_lr import _git_sha, _md5
from bacpredict.engine.segment_amr_lr.write_per_node_cross_fit_scores import SCORED_SPLITS, sweep_train_band

logger = logging.getLogger(__name__)

KINDS = ("train", "other")


def store_dir(out_dir: Path, drug: str) -> Path:
    """Where one drug's block store is written."""
    return Path(out_dir) / f"node_blocks_{drug}"


def _shard_path(directory: Path, kind: str, shard: int) -> Path:
    return directory / f"{kind}_blocks_{shard:03d}.npy"


def run(
    *,
    split_table: Path,
    nuna_assignments: Path,
    embed_dir: Path,
    out_dir: Path,
    drug: str,
    min_prevalence: float,
    max_prevalence: float = 1.0,
    store_kind: str = "esm",
    store_dtype: str = "float32",
    segment_batch_size: int = 500,
    species: str | None = None,
    nodes: list[int] | None = None,
) -> dict:
    """Write the block store for every node in the train-prevalence band.

    Parameters
    ----------
    split_table, nuna_assignments, embed_dir
        The drug's split table, the Nuna assignment parquet, and the per-protein store it indexes.
    out_dir, drug
        The store goes to ``<out_dir>/node_blocks_<drug>``.
    min_prevalence, max_prevalence
        The single-copy prevalence band ``(min, max]`` over the **train** genomes.
    store_kind, store_dtype
        Which per-protein store the vectors come from, and the precision they are written at.
    segment_batch_size
        Nodes per shard: one scan of the genomes per shard, only that shard's blocks held.
    species
        Keep only this species' rows of the split table, as ``load_splits`` does.
    nodes
        Write exactly these nodes instead of the band (a small run or a test).

    Returns
    -------
    dict
        The manifest, also written into the store.
    """
    directory = store_dir(out_dir, drug)
    manifest_path = directory / "manifest.json"
    split_md5 = _md5(Path(split_table))
    if manifest_path.exists():
        seen = json.loads(manifest_path.read_text()).get("split_table_md5")
        if seen != split_md5:
            raise ValueError(
                f"{directory} was written from a split table with md5 {seen}, not {split_md5} ({split_table}). "
                "Two cohorts cannot share a block store: give this one its own directory."
            )
    band = sweep_train_band(
        split_table=split_table, nuna_assignments=nuna_assignments, embed_dir=embed_dir,
        min_prevalence=min_prevalence, max_prevalence=max_prevalence, store_kind=store_kind, species=species,
        nodes=nodes,
    )
    directory.mkdir(parents=True, exist_ok=True)
    n_shards = math.ceil(len(band.nodes) / segment_batch_size)
    logger.info("block store: %d nodes in %d shards -> %s", len(band.nodes), n_shards, directory)

    read_ids: list[str] = []
    row_of: dict[str, int] = {}
    is_train = np.empty(0, dtype=bool)
    node_ids: list[int] = []
    shard_of_node: list[int] = []
    counts: dict[str, list[int]] = {kind: [] for kind in KINDS}
    pair_genome: dict[str, list[np.ndarray]] = {kind: [] for kind in KINDS}
    dim = None
    for shard in range(n_shards):
        keys = band.nodes[shard * segment_batch_size : (shard + 1) * segment_batch_size]
        matrices, batch_read_ids = collect_core_subset(band.locator, band.sweep_ids, set(keys),
                                                       store_dtype=store_dtype)
        if not read_ids:  # identical across shards: every readable swept genome, in sweep order
            read_ids = batch_read_ids
            row_of = {s: i for i, s in enumerate(read_ids)}
            is_train = np.array([band.split_of[s] == "train" for s in read_ids], dtype=bool)
        elif batch_read_ids != read_ids:
            raise RuntimeError("the readable genomes changed between two scans of the same store")
        parts: dict[str, list[np.ndarray]] = {kind: [] for kind in KINDS}
        for key in keys:  # ascending, so rows are node-major across the whole store
            if key not in matrices:
                raise RuntimeError(f"node {key} is in the train band but no genome returned its vector")
            present_ids, x = matrices[key]
            rows = np.array([row_of[s] for s in present_ids], dtype=np.int32)
            if len(set(rows.tolist())) != len(rows):
                raise RuntimeError(f"node {key}: a genome is listed twice among its carriers")
            train = is_train[rows]
            if int(train.sum()) != band.carriers[key]:
                raise RuntimeError(f"node {key}: {int(train.sum())} train carriers were read, but the "
                                   f"prevalence sweep counted {band.carriers[key]}")
            dim = x.shape[1] if dim is None else dim
            node_ids.append(int(key))
            shard_of_node.append(shard)
            for kind, mask in (("train", train), ("other", ~train)):
                parts[kind].append(x[mask])
                pair_genome[kind].append(rows[mask])
                counts[kind].append(int(mask.sum()))
        for kind in KINDS:
            blocks = np.vstack(parts[kind]) if parts[kind] else np.empty((0, dim), dtype=store_dtype)
            if not np.isfinite(blocks).all():
                raise RuntimeError(f"non-finite embedding values in shard {shard} ({kind})")
            np.save(_shard_path(directory, kind, shard), blocks.astype(store_dtype, copy=False))
        logger.info("block store shard %d/%d: %d nodes, %d train and %d other blocks", shard + 1, n_shards,
                    len(keys), sum(len(p) for p in parts["train"]), sum(len(p) for p in parts["other"]))
        del matrices, parts

    splits = np.array([band.split_of[s] for s in read_ids])
    np.savez(
        directory / "index.npz",
        node_ids=np.array(node_ids, dtype=np.int64),
        shard_of_node=np.array(shard_of_node, dtype=np.int32),
        n_train_pairs=np.array(counts["train"], dtype=np.int64),
        n_other_pairs=np.array(counts["other"], dtype=np.int64),
        train_pair_genome=np.concatenate(pair_genome["train"]).astype(np.int32),
        other_pair_genome=np.concatenate(pair_genome["other"]).astype(np.int32),
        sample_ids=np.array(read_ids, dtype=str),
        split=splits.astype(str),
        label=np.array([band.label_map[s] for s in read_ids], dtype=np.int8),
    )
    n_pairs = {kind: int(sum(counts[kind])) for kind in KINDS}
    itemsize = np.dtype(store_dtype).itemsize
    manifest = {
        "analysis": "write_node_block_store",
        "drug": drug,
        "store": str(directory),
        "split_table": str(split_table),
        "split_table_md5": split_md5,
        "species": species,
        "nuna": band.nuna_summary,
        "embed_dir": str(embed_dir),
        "store_kind": store_kind,
        "store_dtype": store_dtype,
        "dim": int(dim),
        "min_prevalence": min_prevalence,
        "max_prevalence": max_prevalence,
        "prevalence_measured_on": "train",
        "named_nodes": sorted(int(n) for n in nodes) if nodes is not None else None,
        "n_nodes": len(node_ids),
        "n_shards": n_shards,
        "nodes_per_shard": segment_batch_size,
        "n_genomes_read": len(read_ids),
        "n_genomes_unreadable": len(band.sweep_ids) - len(read_ids),
        "n_by_split": {name: int((splits == name).sum()) for name in ("train", *SCORED_SPLITS)},
        "n_pairs": n_pairs,
        "bytes": {kind: n_pairs[kind] * int(dim) * itemsize for kind in KINDS},
        "git_sha": _git_sha(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("wrote %s: %d nodes, %d train and %d other blocks", directory, len(node_ids),
                n_pairs["train"], n_pairs["other"])
    return manifest


@dataclass
class NodeBlockStore:
    """A block store opened for reading: the index in memory, the blocks left on disk until asked for."""

    directory: Path
    manifest: dict
    node_ids: np.ndarray
    shard_of_node: np.ndarray
    n_pairs: dict[str, np.ndarray]
    pair_genome: dict[str, np.ndarray]
    first_row: dict[str, np.ndarray]
    first_row_in_shard: dict[str, np.ndarray]
    sample_ids: np.ndarray
    split: np.ndarray
    label: np.ndarray

    @classmethod
    def open(cls, directory: Path) -> NodeBlockStore:
        """Read the index and the manifest of the store at ``directory``."""
        directory = Path(directory)
        z = np.load(directory / "index.npz")
        shard_of_node = z["shard_of_node"].astype(int)
        if (np.diff(z["node_ids"]) <= 0).any() or (np.diff(shard_of_node) < 0).any():
            raise ValueError(f"{directory}: the index is not node-major (nodes and shards must ascend)")
        n_pairs = {"train": z["n_train_pairs"].astype(np.int64), "other": z["n_other_pairs"].astype(np.int64)}
        first_node_of_shard = np.searchsorted(shard_of_node, np.arange(shard_of_node.max() + 1))
        first_row, first_row_in_shard = {}, {}
        for kind in KINDS:
            first_row[kind] = np.concatenate([[0], np.cumsum(n_pairs[kind])[:-1]]).astype(np.int64)
            first_row_in_shard[kind] = first_row[kind] - first_row[kind][first_node_of_shard][shard_of_node]
        return cls(
            directory=directory, manifest=json.loads((directory / "manifest.json").read_text()),
            node_ids=z["node_ids"].astype(np.int64), shard_of_node=shard_of_node, n_pairs=n_pairs,
            pair_genome={"train": z["train_pair_genome"].astype(np.int64),
                         "other": z["other_pair_genome"].astype(np.int64)},
            first_row=first_row, first_row_in_shard=first_row_in_shard,
            sample_ids=z["sample_ids"].astype(str), split=z["split"].astype(str), label=z["label"].astype(int),
        )

    @property
    def dim(self) -> int:
        """The embedding width."""
        return int(self.manifest["dim"])

    def columns_of(self, nodes: list[int]) -> np.ndarray:
        """Index into ``node_ids`` of each of ``nodes``, in that order. Raises on a node the store lacks."""
        where = {int(n): i for i, n in enumerate(self.node_ids)}
        absent = [n for n in nodes if int(n) not in where]
        if absent:
            raise ValueError(f"{len(absent)} nodes are not in the block store at {self.directory} "
                             f"(e.g. {absent[:5]}): they are below its train-prevalence floor")
        return np.array([where[int(n)] for n in nodes], dtype=int)

    def read_node(self, kind: str, column: int) -> tuple[np.ndarray, np.ndarray]:
        """One node's blocks ``[n_pairs, dim]`` and the genome row (into ``sample_ids``) of each."""
        n = int(self.n_pairs[kind][column])
        blocks = np.load(_shard_path(self.directory, kind, int(self.shard_of_node[column])), mmap_mode="r")
        start, first = int(self.first_row_in_shard[kind][column]), int(self.first_row[kind][column])
        return np.array(blocks[start : start + n]), self.pair_genome[kind][first : first + n]

    def iter_shards(
        self, kind: str, columns: np.ndarray | None = None
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield, per shard, ``(blocks, genome row of each block, position in columns of each block)``.

        ``columns`` of ``None`` is every node. A shard none of whose nodes is wanted is not opened; one all
        of whose nodes are wanted is read whole. Blocks keep the store's order: node-major, nodes ascending.
        """
        columns = np.arange(len(self.node_ids)) if columns is None else np.asarray(columns, dtype=int)
        position = np.full(len(self.node_ids), -1, dtype=np.int64)
        position[columns] = np.arange(len(columns))
        n, first, in_shard = self.n_pairs[kind], self.first_row[kind], self.first_row_in_shard[kind]
        for shard in np.unique(self.shard_of_node[columns]):
            members = np.flatnonzero(self.shard_of_node == shard)
            wanted = members[position[members] >= 0]
            path = _shard_path(self.directory, kind, int(shard))
            if len(wanted) == len(members):
                out = np.load(path)  # read whole, into memory
                genome = self.pair_genome[kind][first[members[0]] : first[members[0]] + len(out)]
            else:
                picks = np.concatenate([np.arange(in_shard[c], in_shard[c] + n[c]) for c in wanted])
                out = np.load(path, mmap_mode="r")[picks]  # a copy of the wanted rows only
                genome = self.pair_genome[kind][first[members[0]] + picks]
            yield out, genome, np.repeat(position[wanted], n[wanted])


def verify_against_scores(directory: Path, scores: Path, nodes: list[int], *, tolerance: float = 1e-4) -> dict:
    """Rebuild named nodes' layer-1 columns from the store and compare them with a layer-1 score matrix.

    For each node its zero-imputed matrix is put back together from the train and the other blocks, the
    head layer 1 fits is fitted on it (same function, same penalty, folds and seed, read from the matrix's
    manifest), and every genome's logit is compared with the matrix's. A block on the wrong genome, on the
    wrong node, or with the wrong values moves a logit; agreement within ``tolerance`` for every genome is
    what "the two models read the same numbers" means. Returns the report, also written into the store.
    """
    store = NodeBlockStore.open(directory)
    scores = Path(scores)
    z = np.load(scores)
    theirs = json.loads(scores.with_suffix(".manifest.json").read_text())
    if theirs.get("split_table_md5") != store.manifest.get("split_table_md5"):
        raise ValueError(f"{scores.name} and {store.directory} were written from different split tables")
    if not np.array_equal(z["sample_ids"].astype(str), store.sample_ids):
        raise ValueError(f"{scores.name} and {store.directory} do not hold the same genomes in the same order")
    column_in_matrix = {int(n): i for i, n in enumerate(z["node_ids"])}
    is_fit = store.split == "train"
    rows = []
    for node in nodes:
        column = int(store.columns_of([node])[0])
        x = np.zeros((len(store.sample_ids), store.dim), dtype=np.float32)
        placed = np.zeros(len(store.sample_ids), dtype=int)
        for kind in KINDS:
            blocks, genome = store.read_node(kind, column)
            x[genome] = blocks
            placed[genome] += 1
        out = cross_fit_segment_logits(x[is_fit], store.label[is_fit], x[~is_fit], c=float(theirs["c"]),
                                       n_folds=int(theirs["n_folds"]), seed=int(theirs["seed"]))
        mine = np.empty(len(x))
        mine[is_fit], mine[~is_fit] = out["oof_logit"], out["score_logit"]
        difference = np.abs(mine - z["logit"][:, column_in_matrix[int(node)]])
        rows.append({
            "node_id": int(node), "shard": int(store.shard_of_node[column]),
            "n_train_carriers_in_store": int(store.n_pairs["train"][column]),
            "n_train_carriers_in_matrix": int(z["n_train_carriers"][column_in_matrix[int(node)]]),
            "n_other_carriers_in_store": int(store.n_pairs["other"][column]),
            "a_genome_holds_two_blocks": bool((placed > 1).any()),
            "max_abs_logit_difference": float(difference.max()),
            "n_genomes_beyond_tolerance": int((difference > tolerance).sum()),
        })
    report = {
        "analysis": "verify_node_block_store", "store": str(store.directory), "scores": str(scores),
        "c": float(theirs["c"]), "tolerance": tolerance, "nodes": rows,
        "passed": all(r["n_genomes_beyond_tolerance"] == 0 and not r["a_genome_holds_two_blocks"]
                      and r["n_train_carriers_in_store"] == r["n_train_carriers_in_matrix"] for r in rows),
        "git_sha": _git_sha(),
    }
    (store.directory / "verification.json").write_text(json.dumps(report, indent=2))
    return report


def build_parser() -> argparse.ArgumentParser:
    """CLI. The floor has no default: an unset one would make two stores incomparable."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--split-table", type=Path, required=True)
    p.add_argument("--nuna-assignments", type=Path, required=True)
    p.add_argument("--embed-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drug", required=True)
    p.add_argument("--min-prevalence", type=float, required=True,
                   help="Write nodes carried single-copy by MORE than this share of the train genomes.")
    p.add_argument("--max-prevalence", type=float, default=1.0)
    p.add_argument("--store-kind", choices=["esm", "baclm", "bacformer"], default="esm")
    p.add_argument("--store-dtype", default="float32")
    p.add_argument("--segment-batch-size", type=int, default=500)
    p.add_argument("--species", default=None)
    p.add_argument("--nodes", type=int, nargs="*", default=None,
                   help="Write exactly these node ids instead of the prevalence band.")
    p.add_argument("--verify-against-scores", type=Path, default=None,
                   help="A layer-1 score matrix: rebuild --verify-nodes' columns from the store and compare.")
    p.add_argument("--verify-nodes", type=int, nargs="*", default=None)
    p.add_argument("--verify-only", action="store_true", help="The store exists: verify it and write nothing else.")
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    if not args.verify_only:
        run(
            split_table=args.split_table, nuna_assignments=args.nuna_assignments, embed_dir=args.embed_dir,
            out_dir=args.out_dir, drug=args.drug, min_prevalence=args.min_prevalence,
            max_prevalence=args.max_prevalence, store_kind=args.store_kind, store_dtype=args.store_dtype,
            segment_batch_size=args.segment_batch_size, species=args.species, nodes=args.nodes or None,
        )
    if args.verify_against_scores is not None:
        report = verify_against_scores(store_dir(args.out_dir, args.drug), args.verify_against_scores,
                                       args.verify_nodes or [])
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit("the block store does not reproduce the layer-1 matrix: do not fit on it")


if __name__ == "__main__":
    main()
