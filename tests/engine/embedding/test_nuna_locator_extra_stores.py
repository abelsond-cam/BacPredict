"""A node's vector may be the gene's vector in several stores, laid end to end.

The concatenated arm fills each gene's slot with ESM's 960 columns followed by frozen Bacformer's
960. Every store indexes the same flat protein order, so row *i* is the same protein in each — and a
genome any one store misaligns on must be skipped whole, because a half-width vector would be
silently wrong rather than absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from bacpredict.engine.embedding.segment_locator import NunaNodeLocator


class FakeAssignments:
    """The node id of every protein of a genome, in flat order."""

    def __init__(self, by_genome: dict[str, list[int]]) -> None:
        self._by_genome = by_genome

    def node_ids(self, sample_id: str) -> list[int] | None:
        return self._by_genome.get(str(sample_id))


def _write_plain_store(directory: Path, sample_id: str, suffix: str, rows: np.ndarray) -> None:
    """A plain ``[n_cds, dim]`` store, the layout baclm and the frozen Bacformer writer use."""
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({"protein_embeddings": torch.tensor(rows, dtype=torch.float32)},
               directory / f"{sample_id}{suffix}")


def _write_esm_store(directory: Path, sample_id: str, rows: np.ndarray) -> None:
    """An ESM store: a leading batch dim and an attention mask, as the real one has."""
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"protein_embeddings": torch.tensor(rows, dtype=torch.float32)[None, ...],
         "attention_mask": torch.ones(1, rows.shape[0], dtype=torch.long)},
        directory / f"{sample_id}_esm_embeddings.pt",
    )


@pytest.fixture
def two_stores(tmp_path: Path):
    """One genome, three proteins, in an ESM store and a frozen-Bacformer store of different widths."""
    esm = np.arange(12, dtype=np.float32).reshape(3, 4)          # 4 columns
    bacformer = 100 + np.arange(6, dtype=np.float32).reshape(3, 2)  # 2 columns
    _write_esm_store(tmp_path / "esm", "G1", esm)
    _write_plain_store(tmp_path / "bf", "G1", "_bacformer_embeddings.pt", bacformer)
    assignments = FakeAssignments({"G1": [7, 8, 9]})
    return tmp_path, assignments, esm, bacformer


def test_one_store_is_unchanged(two_stores) -> None:
    """No extra store: exactly the vectors of the arm of record, and the kinds say so."""
    tmp_path, assignments, esm, _ = two_stores
    locator = NunaNodeLocator(embed_dir=tmp_path / "esm", assignments=assignments, store_kind="esm")
    sid, records = locator.records("G1")
    assert sid == "G1"
    assert [node for node, _ in records] == ["7", "8", "9"]
    for i, (_, vector) in enumerate(records):
        np.testing.assert_array_equal(vector, esm[i])
    assert locator.store_kinds == ("esm",)


def test_the_second_store_is_appended_in_order(two_stores) -> None:
    """ESM's columns first, then Bacformer's — a node's vector is their widths added."""
    tmp_path, assignments, esm, bacformer = two_stores
    locator = NunaNodeLocator(
        embed_dir=tmp_path / "esm", assignments=assignments, store_kind="esm",
        extra_stores=((tmp_path / "bf", "bacformer"),),
    )
    _, records = locator.records("G1")
    for i, (_, vector) in enumerate(records):
        assert vector.shape == (6,)
        np.testing.assert_array_equal(vector[:4], esm[i])
        np.testing.assert_array_equal(vector[4:], bacformer[i])
    assert locator.store_kinds == ("esm", "bacformer")


def test_the_order_of_the_stores_is_the_order_of_the_columns(two_stores) -> None:
    """Bacformer first and ESM second gives a different vector — the arm must name its order."""
    tmp_path, assignments, esm, bacformer = two_stores
    locator = NunaNodeLocator(
        embed_dir=tmp_path / "bf", assignments=assignments, store_kind="bacformer",
        extra_stores=((tmp_path / "esm", "esm"),),
    )
    _, records = locator.records("G1")
    np.testing.assert_array_equal(records[0][1][:2], bacformer[0])
    np.testing.assert_array_equal(records[0][1][2:], esm[0])
    assert locator.store_kinds == ("bacformer", "esm")


def test_a_genome_the_second_store_misaligns_on_is_skipped_whole(two_stores) -> None:
    """Not half a vector, and not the first store's alone: None, so the genome never enters."""
    tmp_path, assignments, _, _ = two_stores
    _write_plain_store(tmp_path / "short", "G1", "_bacformer_embeddings.pt",
                       np.zeros((2, 2), dtype=np.float32))  # 2 rows for a 3-protein genome
    locator = NunaNodeLocator(
        embed_dir=tmp_path / "esm", assignments=assignments, store_kind="esm",
        extra_stores=((tmp_path / "short", "bacformer"),),
    )
    assert locator.records("G1") is None


def test_a_genome_the_second_store_lacks_is_skipped_whole(two_stores) -> None:
    """A missing file in any store is a skip, exactly as a missing first store is."""
    tmp_path, assignments, _, _ = two_stores
    locator = NunaNodeLocator(
        embed_dir=tmp_path / "esm", assignments=assignments, store_kind="esm",
        extra_stores=((tmp_path / "absent", "bacformer"),),
    )
    assert locator.records("G1") is None


def test_the_prevalence_sweep_never_opens_a_store(two_stores) -> None:
    """discover_ids reads the table only, so every arm screens exactly the same nodes."""
    tmp_path, assignments, _, _ = two_stores
    plain = NunaNodeLocator(embed_dir=tmp_path / "esm", assignments=assignments, store_kind="esm")
    concat = NunaNodeLocator(
        embed_dir=tmp_path / "absent", assignments=assignments, store_kind="esm",
        extra_stores=((tmp_path / "also-absent", "bacformer"),),
    )
    assert plain.discover_ids("G1") == concat.discover_ids("G1") == ["7", "8", "9"]
