"""Tests for the node-major mirror: that it is the genome-major store's numbers, exactly, read faster.

The mirror exists only to replace ``collect_core_subset``, so the test that matters is the equivalence
one: build a real little ESM store (bfloat16, as every real store is), scan it the old way, read it the
new way, and require the same carriers in the same order with the same values. Everything else here is
about the ways that equivalence could be broken quietly — a shard boundary, a genome the caller does not
want, a mirror that rounds, two mirrors that disagree.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("pandas")

import pandas as pd
import torch

from bacpredict.engine.embedding.node_major_store import (
    MultiNodeMajorStore,
    NodeMajorStore,
    bf16_bits,
    build,
    widen,
)
from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
from bacpredict.engine.embedding.segment_embedding_extractor import collect_core_subset
from bacpredict.engine.embedding.segment_locator import NunaNodeLocator

DIM = 8
N_GENOMES = 12


def _cohort(tmp_path: Path, *, seed: int = 0, dirname: str = "esm", dim: int = DIM,
            float32: bool = False) -> dict:
    """A small per-protein store and the Nuna table that indexes it.

    Node 100 is in every genome, 200 in every second, 300 only in the last three, and each genome has a
    private node of its own — so the mirror has both core and rare nodes and a node per genome that only
    one genome carries.
    """
    rng = np.random.default_rng(seed)
    embed_dir = tmp_path / dirname
    embed_dir.mkdir(parents=True, exist_ok=True)
    ids, vectors, rows = [], {}, []
    for gi in range(N_GENOMES):
        g = f"G{gi:02d}"
        ids.append(g)
        nodes = [100]
        if gi % 2 == 0:
            nodes.append(200)
        if gi >= N_GENOMES - 3:
            nodes.append(300)
        nodes.append(1000 + gi)
        vecs = rng.normal(size=(len(nodes), dim)).astype(np.float32)
        tensor = torch.from_numpy(vecs) if float32 else torch.from_numpy(vecs).to(torch.bfloat16)
        torch.save({"protein_embeddings": tensor.unsqueeze(0),
                    "attention_mask": torch.ones(1, len(nodes)),
                    "contig_ids": torch.zeros(1, len(nodes))},
                   embed_dir / f"{g}_esm_embeddings.pt")
        # what the reader will hand back: the bfloat16 value widened, not the float32 we drew
        kept = vecs if float32 else tensor.float().numpy()
        vectors[g] = dict(zip(nodes, kept, strict=True))
        rows += [(g, flat, node) for flat, node in enumerate(nodes)]
    nuna = tmp_path / f"nuna_{dirname}.parquet"
    pd.DataFrame(rows, columns=["genome_id", "flat_index", "node_id"]).to_parquet(nuna)
    return {"ids": ids, "vectors": vectors, "embed_dir": embed_dir, "nuna": nuna}


def _scan(cohort: dict, nodes: set[str], read_ids: list[str]) -> dict:
    """The old way: one full genome scan through ``collect_core_subset``."""
    assignments = load_nuna_assignments(cohort["nuna"], genomes=read_ids)
    locator = NunaNodeLocator(embed_dir=cohort["embed_dir"], assignments=assignments, store_kind="esm")
    matrices, _read = collect_core_subset(locator, read_ids, nodes, store_dtype="float32")
    return matrices


# --------------------------------------------------------------------------- precision


def test_bf16_bits_and_widen_are_an_exact_round_trip_on_bfloat16_values():
    values = torch.from_numpy(np.random.default_rng(0).normal(size=(5, 4)).astype(np.float32))
    widened = values.to(torch.bfloat16).float().numpy()
    np.testing.assert_array_equal(widen(bf16_bits(widened)), widened)


def test_bf16_bits_refuses_a_value_that_is_not_bfloat16_derived():
    not_bf16 = np.array([[1.0000001, 2.0]], dtype=np.float32)
    assert (not_bf16.view(np.uint32) & 0xFFFF).any(), "the fixture must have a low bit set"
    with pytest.raises(ValueError, match="not bfloat16-derived"):
        bf16_bits(not_bf16)


def test_building_from_a_float32_store_refuses_rather_than_rounding_every_embedding(tmp_path: Path):
    cohort = _cohort(tmp_path, float32=True)
    with pytest.raises(ValueError, match="not bfloat16-derived"):
        build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
              name="esm", genomes=cohort["ids"])


# --------------------------------------------------------------------------- the equivalence


@pytest.mark.parametrize("nodes_per_shard", [1, 2, 100])
def test_the_mirror_returns_what_a_full_genome_scan_returns_whatever_the_shard_size(
    tmp_path: Path, nodes_per_shard: int
):
    cohort = _cohort(tmp_path)
    build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
          name="esm", genomes=cohort["ids"], nodes_per_shard=nodes_per_shard)
    store = NodeMajorStore.open(tmp_path / "m" / "esm")

    wanted = {"100", "200", "300"}
    theirs = _scan(cohort, wanted, cohort["ids"])
    mine = store.collect(wanted, cohort["ids"])
    assert set(mine) == set(theirs)
    for key in theirs:
        their_ids, their_x = theirs[key]
        my_ids, my_x = mine[key]
        assert my_ids == their_ids, f"node {key}: different carriers, or a different order"
        np.testing.assert_array_equal(my_x, their_x)
        assert my_x.dtype == np.float32


def test_a_shard_is_bounded_by_its_pairs_not_its_nodes_and_still_mirrors_the_scan(tmp_path: Path):
    """Node count does not bound a shard's memory: a core node is every genome, a rare one is three.

    The fixture's 33 pairs sit in 15 nodes, and node 100 alone holds 12 of them. A budget of 13 pairs
    must therefore cut the shards somewhere other than on a node boundary of its own choosing, and the
    mirror must still return exactly what the full scan returns.
    """
    cohort = _cohort(tmp_path)
    manifest = build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
                     name="esm", genomes=cohort["ids"], nodes_per_shard=100, pairs_per_shard=13)
    assert manifest["n_shards"] > 1, "a 13-pair budget over 33 pairs must need more than one shard"

    store = NodeMajorStore.open(tmp_path / "m" / "esm")
    for shard in np.unique(store.shard_of_node):
        pairs = int(store.n_pairs[store.shard_of_node == shard].sum())
        nodes_here = store.node_ids[store.shard_of_node == shard]
        assert pairs <= 13 or len(nodes_here) == 1, f"shard {shard}: {pairs} pairs over budget"

    wanted = {"100", "200", "300"}
    theirs = _scan(cohort, wanted, cohort["ids"])
    mine = store.collect(wanted, cohort["ids"])
    assert set(mine) == set(theirs)
    for key in theirs:
        assert mine[key][0] == theirs[key][0]
        np.testing.assert_array_equal(mine[key][1], theirs[key][1])


def test_a_node_whose_carriers_exceed_the_budget_gets_a_shard_of_its_own(tmp_path: Path):
    """A node's rows must stay contiguous for the reader, so an over-budget node is never split."""
    cohort = _cohort(tmp_path)
    build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
          name="esm", genomes=cohort["ids"], nodes_per_shard=100, pairs_per_shard=5)
    store = NodeMajorStore.open(tmp_path / "m" / "esm")

    core = int(np.flatnonzero(store.node_ids == 100)[0])
    assert int(store.n_pairs[core]) == len(cohort["ids"]), "node 100 is in every genome"
    assert (store.shard_of_node == store.shard_of_node[core]).sum() == 1, "it must be alone in its shard"

    theirs = _scan(cohort, {"100"}, cohort["ids"])
    mine = store.collect({"100"}, cohort["ids"])
    np.testing.assert_array_equal(mine["100"][1], theirs["100"][1])


def test_no_genome_list_mirrors_every_genome_the_assignment_table_covers(tmp_path: Path):
    """``genomes=None`` is the production call: it must take the table's own genomes, in sorted order."""
    cohort = _cohort(tmp_path)
    manifest = build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
                     name="esm", nodes_per_shard=2)
    assert manifest["n_genomes_read"] == len(cohort["ids"])

    store = NodeMajorStore.open(tmp_path / "m" / "esm")
    assert list(store.sample_ids) == sorted(cohort["ids"])

    wanted = {"100", "200", "300"}
    theirs = _scan(cohort, wanted, cohort["ids"])
    mine = store.collect(wanted, cohort["ids"])
    assert set(mine) == set(theirs)
    for key in theirs:
        np.testing.assert_array_equal(mine[key][1], theirs[key][1])


def test_every_genome_node_pair_is_in_the_mirror_exactly_once_with_its_own_vector(tmp_path: Path):
    cohort = _cohort(tmp_path)
    manifest = build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
                     name="esm", genomes=cohort["ids"], nodes_per_shard=2)
    store = NodeMajorStore.open(tmp_path / "m" / "esm")

    expected = sum(len(v) for v in cohort["vectors"].values())
    assert manifest["n_pairs"] == expected and manifest["dim"] == DIM
    assert manifest["n_genomes_read"] == N_GENOMES and manifest["n_genomes_unreadable"] == 0
    assert list(store.node_ids) == sorted({n for v in cohort["vectors"].values() for n in v})
    every = store.collect([str(n) for n in store.node_ids], cohort["ids"])
    seen = 0
    for key, (ids, x) in every.items():
        for g, row in zip(ids, x, strict=True):
            np.testing.assert_array_equal(row, cohort["vectors"][g][int(key)])
            seen += 1
    assert seen == expected


def test_a_caller_that_wants_some_genomes_gets_them_in_its_own_order_and_no_others(tmp_path: Path):
    cohort = _cohort(tmp_path)
    build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
          name="esm", genomes=cohort["ids"], nodes_per_shard=2)
    store = NodeMajorStore.open(tmp_path / "m" / "esm")

    subset = [cohort["ids"][i] for i in (7, 2, 4)]  # deliberately not the build order
    got = store.collect({"100"}, subset)
    ids, x = got["100"]
    assert ids == subset, "carriers come back in the caller's order, not the mirror's"
    for g, row in zip(ids, x, strict=True):
        np.testing.assert_array_equal(row, cohort["vectors"][g][100])
    assert store.readable([*subset, "NOT_A_GENOME"]) == subset


def test_a_node_no_wanted_genome_carries_is_absent_rather_than_empty(tmp_path: Path):
    cohort = _cohort(tmp_path)
    build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
          name="esm", genomes=cohort["ids"], nodes_per_shard=2)
    store = NodeMajorStore.open(tmp_path / "m" / "esm")

    early = cohort["ids"][:4]  # node 300 is in the last three genomes only
    got = store.collect({"100", "300"}, early)
    assert set(got) == {"100"}
    assert store.collect({"999999"}, early) == {}, "a node the mirror never held"


def test_reading_one_node_at_a_time_matches_reading_them_all_across_shard_boundaries(tmp_path: Path):
    cohort = _cohort(tmp_path)
    build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
          name="esm", genomes=cohort["ids"], nodes_per_shard=2)
    store = NodeMajorStore.open(tmp_path / "m" / "esm")

    keys = [str(n) for n in store.node_ids]
    whole = store.collect(keys, cohort["ids"])
    for key in keys:
        one = store.collect({key}, cohort["ids"])[key]
        assert one[0] == whole[key][0]
        np.testing.assert_array_equal(one[1], whole[key][1])


def test_the_index_must_be_node_major(tmp_path: Path):
    cohort = _cohort(tmp_path)
    build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
          name="esm", genomes=cohort["ids"], nodes_per_shard=2)
    directory = tmp_path / "m" / "esm"
    z = dict(np.load(directory / "index.npz"))
    z["node_ids"] = z["node_ids"][::-1]
    np.savez(directory / "index.npz", **z)
    with pytest.raises(ValueError, match="not node-major"):
        NodeMajorStore.open(directory)


# --------------------------------------------------------------------------- two mirrors as one slot


def test_two_mirrors_read_as_one_slot_lay_their_columns_end_to_end_in_order(tmp_path: Path):
    first = _cohort(tmp_path, seed=0, dirname="esm", dim=DIM)
    second = _cohort(tmp_path, seed=1, dirname="bac", dim=DIM + 2)
    for cohort, name in ((first, "esm"), (second, "bac")):
        build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
              name=name, genomes=cohort["ids"], nodes_per_shard=2)
    both = MultiNodeMajorStore.open([tmp_path / "m" / "esm", tmp_path / "m" / "bac"])

    assert both.dim == DIM + (DIM + 2)
    got = both.collect({"100"}, first["ids"])
    ids, x = got["100"]
    assert ids == first["ids"] and x.shape == (N_GENOMES, both.dim)
    for i, g in enumerate(ids):
        np.testing.assert_array_equal(x[i, :DIM], first["vectors"][g][100])
        np.testing.assert_array_equal(x[i, DIM:], second["vectors"][g][100])


def test_a_genome_only_one_mirror_holds_is_dropped_from_the_slot_entirely(tmp_path: Path):
    first = _cohort(tmp_path, seed=0, dirname="esm")
    second = _cohort(tmp_path, seed=1, dirname="bac")
    build(nuna_assignments=first["nuna"], embed_dir=first["embed_dir"], out_dir=tmp_path / "m",
          name="esm", genomes=first["ids"], nodes_per_shard=100)
    build(nuna_assignments=second["nuna"], embed_dir=second["embed_dir"], out_dir=tmp_path / "m",
          name="bac", genomes=second["ids"][:-2], nodes_per_shard=100)
    both = MultiNodeMajorStore.open([tmp_path / "m" / "esm", tmp_path / "m" / "bac"])

    read_ids = both.readable(first["ids"])
    assert read_ids == first["ids"][:-2], "a genome either mirror lacks is in neither half"
    ids, x = both.collect({"100"}, read_ids)["100"]
    assert ids == read_ids and x.shape[0] == len(read_ids)


def test_a_single_mirror_opened_as_a_slot_is_the_mirror_itself(tmp_path: Path):
    cohort = _cohort(tmp_path)
    build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], out_dir=tmp_path / "m",
          name="esm", genomes=cohort["ids"], nodes_per_shard=2)
    one = MultiNodeMajorStore.open([tmp_path / "m" / "esm"])
    direct = NodeMajorStore.open(tmp_path / "m" / "esm")
    assert one.dim == direct.dim
    a, b = one.collect({"200"}, cohort["ids"]), direct.collect({"200"}, cohort["ids"])
    assert a["200"][0] == b["200"][0]
    np.testing.assert_array_equal(a["200"][1], b["200"][1])
