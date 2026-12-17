"""Tests for the node block store: what is written, that it reads back, and that it is layer 1's numbers.

A small cohort is written to disk as a real ESM store and a real Nuna table (the layer-1 tests' builder),
the store is written through the real sweep, and every block is held against the vector the test wrote.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pytest.importorskip("pandas")

from tests.engine.segment_amr_lr.test_write_per_node_cross_fit_scores import (
    ACCESSORY_NODE,
    DIM,
    DRUG,
    NOISE_NODE,
    SIGNAL_NODE,
    SPLIT_SIZES,
    _build_cohort,
)

from bacpredict.engine.segment_amr_lr import write_node_block_store as blocks
from bacpredict.engine.segment_amr_lr import write_per_node_cross_fit_scores as layer1

IN_BAND = sorted([NOISE_NODE, SIGNAL_NODE, ACCESSORY_NODE])


def _write(cohort: dict, out_dir: Path, **kw) -> dict:
    settings = {"min_prevalence": 0.10, "segment_batch_size": 2}
    settings.update(kw)
    return blocks.run(split_table=cohort["split_table"], nuna_assignments=cohort["nuna"],
                      embed_dir=cohort["embed_dir"], out_dir=out_dir, drug=DRUG, **settings)


def test_every_block_is_the_vector_of_its_genome_and_node_and_nothing_else_is_written(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    manifest = _write(cohort, tmp_path / "out")
    store = blocks.NodeBlockStore.open(blocks.store_dir(tmp_path / "out", DRUG))

    assert list(store.node_ids) == IN_BAND and store.dim == DIM
    assert list(store.sample_ids) == cohort["ids"], "train, validate, holdout, holdout_st, in table order"
    assert list(store.split) == [cohort["split_of"][g] for g in cohort["ids"]]
    assert list(store.label) == [cohort["label_map"][g] for g in cohort["ids"]]
    assert manifest["n_shards"] == 2 and manifest["n_by_split"] == SPLIT_SIZES
    for column, node in enumerate(IN_BAND):
        carriers = {g for g in cohort["ids"] if node in cohort["vectors"][g]}
        seen = set()
        for kind in blocks.KINDS:
            values, genome = store.read_node(kind, column)
            for row, g in zip(values, store.sample_ids[genome], strict=True):
                np.testing.assert_array_equal(row, cohort["vectors"][g][node])
                assert (cohort["split_of"][g] == "train") == (kind == "train")
                seen.add(g)
        assert seen == carriers, "every carrier once, no one else"
    assert manifest["n_pairs"]["train"] == sum(
        node in cohort["vectors"][g] for g in cohort["ids"] if cohort["split_of"][g] == "train" for node in IN_BAND)


def test_reading_by_shard_gives_the_same_blocks_as_reading_by_node_whole_or_in_part(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _write(cohort, tmp_path / "out")
    store = blocks.NodeBlockStore.open(blocks.store_dir(tmp_path / "out", DRUG))
    for columns in (None, np.array([0, 2]), np.array([1]), np.array([2])):
        wanted = np.arange(3) if columns is None else columns
        for kind in blocks.KINDS:
            parts = list(store.iter_shards(kind, columns))
            values = np.vstack([p[0] for p in parts])
            genome = np.concatenate([p[1] for p in parts])
            position = np.concatenate([p[2] for p in parts])
            assert (np.diff(position) >= 0).all(), "node-major"
            for at, column in enumerate(wanted):
                by_node, by_node_genome = store.read_node(kind, int(column))
                np.testing.assert_array_equal(values[position == at], by_node)
                np.testing.assert_array_equal(genome[position == at], by_node_genome)
    with pytest.raises(ValueError, match="below its train-prevalence floor"):
        store.columns_of([SIGNAL_NODE, 987654])


def test_the_store_reproduces_layer_1s_matrix_and_a_misplaced_block_is_caught(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _write(cohort, tmp_path / "out")
    layer1.run(split_table=cohort["split_table"], nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"],
               out_dir=tmp_path / "scores", drug=DRUG, c=0.1, min_prevalence=0.10, n_folds=5, seed=1,
               segment_batch_size=2)
    scores = layer1.scores_path(tmp_path / "scores", DRUG, 0.1)
    directory = blocks.store_dir(tmp_path / "out", DRUG)
    report = blocks.verify_against_scores(directory, scores, IN_BAND)
    assert report["passed"]
    assert max(r["max_abs_logit_difference"] for r in report["nodes"]) < 1e-5
    assert json.loads((directory / "verification.json").read_text())["passed"]

    # Two genomes' blocks of the signal node change places: every count still agrees, only the values moved.
    index = dict(np.load(directory / "index.npz"))
    store = blocks.NodeBlockStore.open(directory)
    column = int(store.columns_of([SIGNAL_NODE])[0])
    first = int(store.first_row["train"][column])
    labels = store.label[index["train_pair_genome"][first : first + 6]]
    a, b = first + int(np.flatnonzero(labels == 0)[0]), first + int(np.flatnonzero(labels == 1)[0])
    index["train_pair_genome"][[a, b]] = index["train_pair_genome"][[b, a]]
    np.savez(directory / "index.npz", **index)
    broken = blocks.verify_against_scores(directory, scores, IN_BAND)
    assert not broken["passed"]
    by_node = {r["node_id"]: r for r in broken["nodes"]}
    assert by_node[SIGNAL_NODE]["n_genomes_beyond_tolerance"] > 0
    assert by_node[NOISE_NODE]["n_genomes_beyond_tolerance"] == 0, "the other nodes are untouched"


def test_a_store_is_not_overwritten_from_another_split_table(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _write(cohort, tmp_path / "out")
    text = cohort["split_table"].read_text().replace("TR00,0,train", "TR00,1,train")
    cohort["split_table"].write_text(text)
    with pytest.raises(ValueError, match="Two cohorts cannot share a block store"):
        _write(cohort, tmp_path / "out")
