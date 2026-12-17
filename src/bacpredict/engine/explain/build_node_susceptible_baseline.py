r"""CPU — one wild-type reference vector per Nuna node, averaged over susceptible genomes only.

What this is for
----------------
Integrated gradients measures a genome *against a baseline*, and the baseline is the question.
:mod:`~bacpredict.engine.explain.build_cohort_mean_protein` builds **one** vector, copied into every
slot, so a gene's attribution answers "what does having this protein here rather than a generic
average protein contribute?" For a core determinant that is close to meaningless: we do not want
``gyrA``-versus-average-protein, we want **mutant ``gyrA`` versus wild-type ``gyrA``**.

This module builds the second reference. Nuna says which proteins across genomes are the same gene
(a node is a set of syntelogues, at most one per genome); the phenotype labels say which copies are
wild type. So a node's reference vector is

    mean of the ESM vectors of that node's syntelogues, over susceptible genomes only

— exactly the donor :mod:`~bacpredict.engine.explain.substitute_wt_protein` uses for one named gene,
computed here for **every** node in one pass, so a whole genome can be given a per-slot baseline.

Why this does not cost more to attribute
----------------------------------------
IG's baseline is a tensor the same shape as the input, ``[1, n_proteins, width]``; nothing requires
every slot to hold the same vector. Each slot travels from its own baseline to its own value along
one shared path, so a per-gene baseline is still **one** run of ``n_steps`` forward-backward passes
on the whole genome, not one run per gene. Verified on a toy with this architecture's shape
(LayerNorm first, attention mixing the slots, masked mean → LayerNorm → linear): a per-slot baseline
cost the same wall time as a broadcast vector and kept completeness to 2.0e-07.

What completeness then means
----------------------------
``sum(attr) == f(genome) - f(baseline)``, and with this baseline the right-hand side is *this
genome's alleles against a susceptible reference* — the quantity substitution measures one gene at a
time. So IG and substitution become the same question at two granularities, and their numbers are
directly comparable.

Which nodes get a reference, and what the rest get
--------------------------------------------------
A node is usable only if it has enough susceptible carriers to average. Measured on the 7,183
labelled ciprofloxacin genomes (2,716 susceptible) over ``nuna_assignments_L7n00.parquet``:

===================================  ==========  ===================  ==============
susceptible donors required          nodes kept  median slot cover    worst genome
===================================  ==========  ===================  ==============
1 (fraction gate alone)                  40,068              1.00000         0.92811
5                                        19,505              0.99915         0.85910
**20** (the rule of record)              14,602              0.99657         0.79297
50                                       11,769              0.99121         0.74492
===================================  ==========  ===================  ==============

So requiring 20 donors still leaves the median genome a real consensus on **99.7 %** of its protein
slots. ``gyrA`` (node 1762) has 2,710 susceptible donors of 7,172 carriers, ``parC`` 2,705,
``gyrB`` 2,696.

This module writes the consensus and the donor count for **every** node and applies no gate: the
gate is a parameter of the attribution run, so changing it never means rebuilding this artifact.

⚠ What a slot below the gate gets is a separate decision, made where the baseline tensor is
assembled, not here. See :mod:`~bacpredict.engine.explain.gene_attribution`.

The donor bank
--------------
``--bank-size`` additionally stores that many *individual* susceptible donor vectors per gate-passing
node, drawn deterministically from a seed. GradientSHAP needs these rather than the mean: it is an
expectation over donors, which is not the donor mean, because the model is not linear in its input.
At 20 donors over the ~14.6k nodes that pass a 20-donor gate the bank is about 1.1 GB.

Examples
--------
Build the ciprofloxacin wild-type reference for *P. aeruginosa*, with a 20-donor bank::

    python -m bacpredict.engine.explain.build_node_susceptible_baseline \\
        --organism pa \\
        --nuna-assignments "$AMR/processed/paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet" \\
        --split-table "$AMR/processed/cross_species_psaonly_v2/splits/ciprofloxacin_split.csv" \\
        --esm-dir "$AMR/processed/esm_with_pseudogenes" \\
        --bank-size 20 --bank-min-donors 20 \\
        --out "$AMR/processed/paeruginosa_cabbage_v2/attribution/node_susceptible_ciprofloxacin.pt"
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bacpredict.engine.config import store_paths
from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
from bacpredict.engine.explain.attribution_config import SUBSTITUTION_GATE_MIN_DONORS
from bacpredict.engine.explain.build_cohort_mean_protein import protein_embeddings_of
from bacpredict.engine.splits.load_splits import load_splits

logger = logging.getLogger(__name__)

SUSCEPTIBLE = 0


def carrier_counts(
    assignments,
    labelled: list[str],
    donors: list[str],
) -> pd.DataFrame:
    """Count, per node, its carriers among labelled genomes and among the donor genomes.

    All three counts are over *genomes*, not proteins. ``n_carriers`` and ``n_donor_carriers`` count a
    genome once however many copies it holds; ``n_single_copy_donors`` counts only the donors that
    will actually contribute a vector, because a genome carrying a node twice is dropped by the
    single-copy gate rather than averaged in. **Gate on the third**: the first two over-promise on a
    node whose carriers are mostly paralogous. (On ``nuna_assignments_L7n00.parquet`` no node is
    multi-copy anywhere, so the three agree there — but nothing in the format guarantees that.)

    Parameters
    ----------
    assignments : bacpredict.engine.embedding.nuna_assignments.NunaAssignments
        The loaded node table.
    labelled : list of str
        Every genome with a clean 0/1 label — the denominator of the fraction gate.
    donors : list of str
        The susceptible genomes the reference is averaged over.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``node_id``, with ``n_carriers``, ``n_donor_carriers`` and ``n_single_copy_donors``.
    """
    donor_set = set(donors)
    carriers: dict[int, int] = {}
    donor_carriers: dict[int, int] = {}
    single_copy: dict[int, int] = {}
    for genome in labelled:
        nodes = assignments.node_ids(genome)
        if nodes is None:
            continue
        is_donor = genome in donor_set
        unique, repeats = np.unique(nodes, return_counts=True)
        for node, repeat in zip(unique, repeats, strict=True):
            key = int(node)
            carriers[key] = carriers.get(key, 0) + 1
            if is_donor:
                donor_carriers[key] = donor_carriers.get(key, 0) + 1
                if repeat == 1:
                    single_copy[key] = single_copy.get(key, 0) + 1
    frame = pd.DataFrame({"n_carriers": pd.Series(carriers)})
    for name, source in (("n_donor_carriers", donor_carriers), ("n_single_copy_donors", single_copy)):
        frame[name] = pd.Series(source, dtype="int64").reindex(frame.index).fillna(0).astype("int64")
    frame.index.name = "node_id"
    return frame.sort_index()


def choose_bank_donors(
    assignments,
    donors: list[str],
    nodes: np.ndarray,
    bank_size: int,
    seed: int,
) -> dict[int, list[str]]:
    """Pick, deterministically, which susceptible genomes supply each node's individual donor vectors.

    Chosen up front rather than reservoir-sampled during the embedding pass, so the choice is
    reproducible from ``(assignments, donors, nodes, bank_size, seed)`` alone and is recorded in the
    manifest.

    Parameters
    ----------
    assignments : bacpredict.engine.embedding.nuna_assignments.NunaAssignments
        The loaded node table.
    donors : list of str
        Susceptible genomes, in table order.
    nodes : numpy.ndarray
        The node ids to bank.
    bank_size : int
        How many donors per node.
    seed : int
        Seed for the choice.

    Returns
    -------
    dict
        ``node_id -> list of sample ids``, each at most ``bank_size`` long.
    """
    wanted = {int(n) for n in nodes}
    per_node: dict[int, list[str]] = {node: [] for node in wanted}
    for genome in donors:
        node_ids = assignments.node_ids(genome)
        if node_ids is None:
            continue
        unique, counts = np.unique(node_ids, return_counts=True)
        for node in unique[counts == 1]:
            key = int(node)
            if key in per_node:
                per_node[key].append(genome)
    rng = np.random.default_rng(seed)
    chosen: dict[int, list[str]] = {}
    for node, samples in per_node.items():
        if not samples:
            continue
        take = min(bank_size, len(samples))
        picked = rng.choice(len(samples), size=take, replace=False)
        chosen[node] = [samples[int(i)] for i in sorted(picked)]
    return chosen


def accumulate(
    donors: list[str],
    assignments,
    esm_dir: Path,
    esm_suffix: str,
    node_index: dict[int, int],
    width: int,
    bank_for: dict[int, list[str]] | None = None,
    bank_size: int = 0,
) -> tuple[torch.Tensor, np.ndarray, torch.Tensor | None, np.ndarray | None]:
    """One pass over the donor stores, summing each node's vectors and filling the donor bank.

    Accumulates in float64 for the same reason :func:`cohort_mean_protein` does: this vector is the
    origin every attribution is measured from. A genome contributes to a node only if it carries
    **exactly one** copy — averaging a paralogue in would blur the reference.

    Parameters
    ----------
    donors : list of str
        Susceptible genomes to average.
    assignments : bacpredict.engine.embedding.nuna_assignments.NunaAssignments
        The loaded node table.
    esm_dir : pathlib.Path
        The embedding store directory.
    esm_suffix : str
        Store filename suffix.
    node_index : dict
        ``node_id -> row`` in the output matrices.
    width : int
        Embedding width.
    bank_for : dict, optional
        ``node_id -> sample ids`` from :func:`choose_bank_donors`. ``None`` writes no bank.
    bank_size : int, default 0
        Donors per banked node.

    Returns
    -------
    totals : torch.Tensor
        ``[n_nodes, width]`` float64 sums.
    counts : numpy.ndarray
        ``[n_nodes]`` how many single-copy donor vectors each sum holds.
    bank : torch.Tensor or None
        ``[n_banked, bank_size, width]`` float32, NaN where a slot was never filled.
    bank_nodes : numpy.ndarray or None
        The node id of each bank row.

    Raises
    ------
    ValueError
        If not one donor store could be read.
    """
    n_nodes = len(node_index)
    totals = torch.zeros((n_nodes, width), dtype=torch.float64)
    counts = np.zeros(n_nodes, dtype=np.int64)

    bank = bank_nodes = bank_row = None
    want: dict[str, list[tuple[int, int]]] = {}
    if bank_for and bank_size > 0:
        bank_nodes = np.array(sorted(bank_for), dtype=np.int64)
        bank_row = {int(node): row for row, node in enumerate(bank_nodes)}
        bank = torch.full((len(bank_nodes), bank_size, width), float("nan"), dtype=torch.float32)
        for node, samples in bank_for.items():
            for slot, sample in enumerate(samples[:bank_size]):
                want.setdefault(sample, []).append((bank_row[int(node)], slot))

    n_read = 0
    for position, genome in enumerate(donors):
        path = Path(esm_dir) / f"{genome}{esm_suffix}"
        node_ids = assignments.node_ids(genome)
        if node_ids is None or not path.exists():
            continue
        embeddings = protein_embeddings_of(torch.load(path, map_location="cpu", weights_only=False))
        if embeddings.shape[0] != node_ids.shape[0]:
            logger.warning(
                "%s: store has %d proteins, nuna has %d rows — skipped",
                genome, embeddings.shape[0], node_ids.shape[0],
            )
            continue
        n_read += 1
        unique, inverse, repeats = np.unique(node_ids, return_inverse=True, return_counts=True)
        single = repeats[inverse] == 1
        rows = np.array([node_index.get(int(n), -1) for n in node_ids], dtype=np.int64)
        keep = single & (rows >= 0)
        if keep.any():
            index = torch.from_numpy(rows[keep])
            totals.index_add_(0, index, embeddings[torch.from_numpy(np.flatnonzero(keep))].double())
            np.add.at(counts, rows[keep], 1)
        for row, slot in want.get(genome, ()):
            node = int(bank_nodes[row])
            where = np.flatnonzero((node_ids == node) & single)
            if where.size == 1:
                bank[row, slot] = embeddings[int(where[0])].float()
        if position % 100 == 0:
            logger.info("%d/%d donor genomes read", position, len(donors))
    if n_read == 0:
        raise ValueError("no donor genome store could be read; every node reference would be undefined")
    logger.info("read %d of %d donor genomes", n_read, len(donors))
    return totals, counts, bank, bank_nodes


def main(argv: list[str] | None = None) -> None:
    """CLI: build and write the per-node susceptible reference, its counts and a manifest."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--organism", required=True, choices=("tb", "kp", "pa"), help="Organism key.")
    parser.add_argument("--nuna-assignments", type=Path, required=True, help="Nuna assignment parquet.")
    parser.add_argument("--split-table", type=Path, required=True,
                        help="The drug's <drug>_split.csv — the only reader of labels and splits.")
    parser.add_argument("--split-species", default=None, help="Keep only this species' rows of the split table.")
    parser.add_argument("--donor-splits", nargs="+", default=["train", "validate", "holdout"],
                        choices=("train", "validate", "holdout"),
                        help="Which splits the susceptible donors are drawn from.")
    parser.add_argument("--esm-dir", type=Path, default=None, help="Override the ESM store directory.")
    parser.add_argument("--esm-suffix", default="_esm_embeddings.pt", help="Store filename suffix.")
    parser.add_argument("--bank-size", type=int, default=0,
                        help="Individual donor vectors to store per node, for GradientSHAP. 0 writes no bank.")
    parser.add_argument("--bank-min-donors", type=int, default=SUBSTITUTION_GATE_MIN_DONORS,
                        help="Only bank nodes with at least this many single-copy susceptible donors.")
    parser.add_argument("--bank-seed", type=int, default=1, help="Seed for the donor choice.")
    parser.add_argument("--out", type=Path, required=True, help="Where to write the reference .pt.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s - %(message)s")

    esm_dir = args.esm_dir or store_paths(args.organism).esm_dir
    label_map, train_ids, validate_ids, holdout_ids = load_splits(args.split_table, species=args.split_species)
    by_split = {"train": train_ids, "validate": validate_ids, "holdout": holdout_ids}
    pool = [sample for name in args.donor_splits for sample in by_split[name]]
    labelled = [sample for samples in by_split.values() for sample in samples]
    donors = [sample for sample in pool if label_map.get(sample) == SUSCEPTIBLE]
    logger.info("labelled %d, donor pool %d, susceptible donors %d", len(labelled), len(pool), len(donors))

    assignments = load_nuna_assignments(args.nuna_assignments, genomes=sorted(set(labelled)))
    counts_frame = carrier_counts(assignments, labelled, donors)
    node_ids = counts_frame.index.to_numpy(dtype=np.int64)
    node_index = {int(node): row for row, node in enumerate(node_ids)}
    logger.info("%d nodes seen in labelled genomes", len(node_ids))

    bank_for = None
    if args.bank_size > 0:
        eligible = node_ids[counts_frame.n_single_copy_donors.to_numpy() >= args.bank_min_donors]
        logger.info("banking %d nodes with >= %d susceptible carriers", len(eligible), args.bank_min_donors)
        bank_for = choose_bank_donors(assignments, donors, eligible, args.bank_size, args.bank_seed)

    first = protein_embeddings_of(
        torch.load(Path(esm_dir) / f"{donors[0]}{args.esm_suffix}", map_location="cpu", weights_only=False))
    width = int(first.shape[1])

    totals, counts, bank, bank_nodes = accumulate(
        donors, assignments, Path(esm_dir), args.esm_suffix, node_index, width,
        bank_for=bank_for, bank_size=args.bank_size,
    )
    consensus = torch.full((len(node_ids), width), float("nan"), dtype=torch.float32)
    has = counts > 0
    consensus[torch.from_numpy(np.flatnonzero(has))] = (
        totals[torch.from_numpy(np.flatnonzero(has))] / torch.from_numpy(counts[has]).unsqueeze(1)
    ).float()

    payload = {
        "node_ids": torch.from_numpy(node_ids),
        "consensus": consensus,
        "n_donors": torch.from_numpy(counts),
        "n_carriers": torch.from_numpy(counts_frame.n_carriers.to_numpy(dtype=np.int64)),
        "n_donor_carriers": torch.from_numpy(counts_frame.n_donor_carriers.to_numpy(dtype=np.int64)),
        "n_single_copy_donors": torch.from_numpy(counts_frame.n_single_copy_donors.to_numpy(dtype=np.int64)),
        "width": width,
    }
    if bank is not None:
        payload["donor_bank"] = bank
        payload["bank_node_ids"] = torch.from_numpy(bank_nodes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)

    manifest = {
        "organism": args.organism,
        "esm_dir": str(Path(esm_dir).resolve()),
        "esm_suffix": args.esm_suffix,
        "nuna_assignments": str(Path(args.nuna_assignments).resolve()),
        "split_table": str(Path(args.split_table).resolve()),
        "split_species": args.split_species,
        "donor_splits": list(args.donor_splits),
        "n_labelled": len(labelled),
        "n_donors_pool": len(donors),
        "n_nodes": int(len(node_ids)),
        "n_nodes_with_reference": int(has.sum()),
        "width": width,
        "nuna_summary": assignments.summary(),
        "bank_size": args.bank_size,
        "bank_min_donors": args.bank_min_donors if args.bank_size > 0 else None,
        "bank_seed": args.bank_seed if args.bank_size > 0 else None,
        "n_nodes_banked": int(len(bank_nodes)) if bank_nodes is not None else 0,
    }
    args.out.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
    logger.info("wrote %s (%d nodes, %d with a reference)", args.out, len(node_ids), int(has.sum()))


if __name__ == "__main__":
    main()
