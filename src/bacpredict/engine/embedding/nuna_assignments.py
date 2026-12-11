"""The one reader of a Nuna assignment table: which gene family (*node*) each protein of a genome belongs to.

Nuna types genes by homology **and genomic context**, so a node is a set of *syntelogues*: at most one gene
per genome per node. That is what makes a node a usable unit for a per-gene screen across genomes — unlike a
Bakta symbol, which is an annotation label and can name different things in different assemblies, and unlike
a CD-HIT/BLAST cluster, which can hold several paralogues of one genome.

What the table is
-----------------
One row per protein per genome, with at least::

    genome_id      the BioSample, matching <Sample>_esm_embeddings.pt / _protein_sequences.parquet
    flat_index     the protein's position in that genome's flat protein order, 0-based
    node_id        the Nuna node the protein was assigned to

``flat_index`` is the same ordering as
:func:`bacpredict.engine.gene_lr.locate_gene.flatten_proteins`, the parquet's CDS order, and row *i* of an
embedding store. **That shared index is the whole contract**: if it slips by one, every node's vectors come
from the neighbouring gene and nothing downstream would notice.

What this module guarantees
---------------------------
A genome is admitted only if its rows are a complete, gapless ``0 … n-1`` cover of its proteins. A genome
with a gap, a duplicate index or an out-of-range index is **excluded and counted** (see
:attr:`NunaAssignments.excluded`), never silently half-read. Multi-copy nodes are *not* an error — they are
counted and left for the sweep's single-copy gate to drop, which is where every other segment type handles
them. (Measured on ``nuna_assignments_L7n00.parquet``, 2026-12-11: 9,044 genomes, 55,784,461 rows,
69,512 nodes, zero genomes with a broken index, zero multi-copy nodes.)

Reproduce
---------
::

    from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments

    a = load_nuna_assignments("nuna_assignments_L7n00.parquet", genomes=train_ids + holdout_ids)
    a.node_ids("SAMD00497498")   # int32 array, one node id per protein, in flat order
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

#: The three columns this reader needs. A table may carry more (representative genome/flat index, an
#: is_representative flag); they are provenance for the Nuna build and are deliberately not read here.
REQUIRED_COLUMNS = ("genome_id", "flat_index", "node_id")


@dataclass
class NunaAssignments:
    """Per genome, the Nuna node of every protein, indexed by flat protein order.

    Attributes
    ----------
    node_ids_by_genome
        ``genome_id -> int32 array``; element *i* is the node of the genome's *i*-th protein.
    path
        The table this was read from, for the manifest.
    n_rows_read
        Rows read from the table (before any genome was excluded).
    excluded
        ``genome_id -> reason`` for every genome dropped because its flat index was not a gapless
        ``0 … n-1`` cover. Carried rather than raised so one bad genome cannot stop a cohort sweep.
    n_multi_copy_genomes
        Genomes carrying some node more than once. Not an error: the sweep's single-copy gate drops those
        (node, genome) pairs, exactly as it does for every other segment type.
    """

    node_ids_by_genome: dict[str, np.ndarray]
    path: str = ""
    n_rows_read: int = 0
    excluded: dict[str, str] = field(default_factory=dict)
    n_multi_copy_genomes: int = 0

    def node_ids(self, genome_id: str) -> np.ndarray | None:
        """The genome's node ids in flat protein order, or ``None`` if it is not in the table."""
        return self.node_ids_by_genome.get(str(genome_id))

    @property
    def genomes(self) -> list[str]:
        """Every genome the table covers, sorted."""
        return sorted(self.node_ids_by_genome)

    @property
    def n_nodes(self) -> int:
        """Distinct nodes across the covered genomes."""
        if not self.node_ids_by_genome:
            return 0
        return int(np.unique(np.concatenate(list(self.node_ids_by_genome.values()))).size)

    def summary(self) -> dict:
        """A manifest block: what was read, what was covered, what was excluded."""
        lengths = [len(v) for v in self.node_ids_by_genome.values()]
        return {
            "nuna_assignments": self.path,
            "n_rows_read": int(self.n_rows_read),
            "n_genomes": len(self.node_ids_by_genome),
            "n_proteins_min": int(min(lengths)) if lengths else 0,
            "n_proteins_max": int(max(lengths)) if lengths else 0,
            "n_excluded_genomes": len(self.excluded),
            "excluded_genomes": dict(sorted(self.excluded.items())[:20]),
            "n_multi_copy_genomes": int(self.n_multi_copy_genomes),
        }


def load_nuna_assignments(path: str | Path, *, genomes: Iterable[str] | None = None) -> NunaAssignments:
    """Read a Nuna assignment table into per-genome node-id arrays, in flat protein order.

    Parameters
    ----------
    path
        The assignment parquet. Must hold :data:`REQUIRED_COLUMNS`; any other column is ignored.
    genomes
        Keep only these genomes. Filtering here rather than afterwards is what keeps a cohort-sized read
        off the whole 9,044-genome table's footprint. ``None`` keeps every genome.

    Returns
    -------
    NunaAssignments
        Node ids per genome, plus the counts a manifest needs.

    Raises
    ------
    ValueError
        If the table lacks a required column, or (with ``genomes``) covers none of them.

    Notes
    -----
    ``genome_id`` is dictionary-encoded before anything is materialised: 55.8 M rows of Python strings is
    several GB and was measured killing a login-node process, while the integer codes are 223 MB.
    """
    import pyarrow.parquet as pq

    path = Path(path)
    schema = pq.read_schema(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in schema.names]
    if missing:
        raise ValueError(f"{path} lacks {missing}; a Nuna assignment table needs {list(REQUIRED_COLUMNS)}")

    table = pq.read_table(path, columns=list(REQUIRED_COLUMNS))
    n_rows_read = table.num_rows
    encoded = table.column("genome_id").combine_chunks().dictionary_encode()
    names = [str(x) for x in encoded.dictionary]
    codes = np.asarray(encoded.indices).astype(np.int64)
    flat = np.asarray(table.column("flat_index").combine_chunks()).astype(np.int64)
    nodes = np.asarray(table.column("node_id").combine_chunks()).astype(np.int32)
    del table, encoded

    if genomes is not None:
        wanted = {str(g) for g in genomes}
        keep_code = np.array([n in wanted for n in names], dtype=bool)
        if not keep_code.any():
            raise ValueError(f"{path} covers none of the {len(wanted)} requested genomes")
        mask = keep_code[codes]
        codes, flat, nodes = codes[mask], flat[mask], nodes[mask]
        del mask

    order = np.lexsort((flat, codes))
    codes, flat, nodes = codes[order], flat[order], nodes[order]
    del order
    uniq, starts, counts = np.unique(codes, return_index=True, return_counts=True)

    by_genome: dict[str, np.ndarray] = {}
    excluded: dict[str, str] = {}
    n_multi_copy = 0
    for code, start, count in zip(uniq, starts, counts, strict=True):
        name = names[int(code)]
        block_flat = flat[start : start + count]
        # A gapless 0..n-1 cover. Sorted already, so equality with arange catches gaps, duplicates and
        # out-of-range indices in one comparison — any of which would misalign every row that follows.
        if block_flat[0] != 0 or block_flat[-1] != count - 1 or not np.array_equal(
            block_flat, np.arange(count, dtype=block_flat.dtype)
        ):
            excluded[name] = f"flat_index is not a gapless 0..{count - 1} cover of its {count} rows"
            continue
        block_nodes = nodes[start : start + count]
        if np.unique(block_nodes).size != count:
            n_multi_copy += 1
        by_genome[name] = block_nodes.copy()

    if excluded:
        logger.warning("nuna_assignments: excluded %d genomes with a broken flat index (e.g. %s)",
                       len(excluded), sorted(excluded)[:3])
    if n_multi_copy:
        logger.info("nuna_assignments: %d genomes carry some node more than once "
                    "(left to the sweep's single-copy gate)", n_multi_copy)
    logger.info("nuna_assignments: %d genomes, %d rows from %s", len(by_genome), n_rows_read, path)
    return NunaAssignments(
        node_ids_by_genome=by_genome, path=str(path.resolve()), n_rows_read=int(n_rows_read),
        excluded=excluded, n_multi_copy_genomes=n_multi_copy,
    )
