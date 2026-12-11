"""Unit tests for :class:`NunaNodeLocator` — a gene family keyed by node id, over any per-protein store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")

from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments  # noqa: E402
from bacpredict.engine.embedding.segment_locator import (  # noqa: E402
    EMBEDDING_STORES,
    NunaNodeLocator,
    read_embedding_rows,
)

DIM = 4


def _assignments(tmp_path: Path, per_genome: dict[str, list[int]]):
    """A loaded assignment table from ``{genome: [node per protein in flat order]}``."""
    rows = [(g, i, n) for g, nodes in per_genome.items() for i, n in enumerate(nodes)]
    path = tmp_path / "nuna.parquet"
    pd.DataFrame(rows, columns=["genome_id", "flat_index", "node_id"]).to_parquet(path)
    return load_nuna_assignments(path)


def _write_esm(embed_dir: Path, sample_id: str, n: int) -> np.ndarray:
    """A plain per-protein ESM store whose row i is ``[i, i, i, i]`` — so any shift is visible."""
    embed_dir.mkdir(parents=True, exist_ok=True)
    emb = torch.arange(n, dtype=torch.float32).repeat_interleave(DIM).reshape(1, n, DIM)
    torch.save({"protein_embeddings": emb, "attention_mask": torch.ones(1, n, dtype=torch.float32),
                "contig_ids": torch.zeros(1, n, dtype=torch.float32)},
               embed_dir / f"{sample_id}_esm_embeddings.pt")
    return emb[0].numpy()


def _write_bacformer(embed_dir: Path, sample_id: str, n: int) -> np.ndarray:
    """A plain frozen-Bacformer store (the writer's layout): ``[n, dim]`` under ``protein_embeddings``."""
    embed_dir.mkdir(parents=True, exist_ok=True)
    emb = torch.arange(n, dtype=torch.float32).repeat_interleave(DIM).reshape(n, DIM) * 10
    torch.save({"protein_embeddings": emb}, embed_dir / f"{sample_id}_bacformer_embeddings.pt")
    return emb.numpy()


def test_records_pair_every_protein_with_its_node_in_flat_order(tmp_path: Path):
    """Row i of the store must reach node i of the table — the one contract the whole screen rests on."""
    a = _assignments(tmp_path, {"G1": [10, 20, 30, 20]})
    emb = _write_esm(tmp_path / "esm", "G1", 4)
    got = NunaNodeLocator(embed_dir=tmp_path / "esm", assignments=a).records("G1")

    assert got is not None
    sid, recs = got
    assert sid == "G1"
    assert [k for k, _ in recs] == ["10", "20", "30", "20"], "every occurrence, in flat order, ids stringified"
    for i, (_k, v) in enumerate(recs):
        np.testing.assert_allclose(v, emb[i])


def test_discover_ids_reads_the_table_only(tmp_path: Path):
    """The prevalence pass must not open a single ``.pt`` — that is what makes a 69k-node sweep affordable."""
    a = _assignments(tmp_path, {"G1": [10, 20, 30]})
    loc = NunaNodeLocator(embed_dir=tmp_path / "no_such_store_dir", assignments=a)
    assert loc.discover_ids("G1") == ["10", "20", "30"]
    assert loc.records("G1") is None, "but records does need the store, and skips the genome without it"


def test_a_genome_outside_the_table_is_skipped_and_uncounted(tmp_path: Path):
    """``None`` from discover_ids keeps the genome out of the prevalence denominator entirely."""
    a = _assignments(tmp_path, {"G1": [10]})
    _write_esm(tmp_path / "esm", "G2", 1)
    loc = NunaNodeLocator(embed_dir=tmp_path / "esm", assignments=a)
    assert loc.discover_ids("G2") is None
    assert loc.records("G2") is None


def test_a_store_with_the_wrong_row_count_is_skipped(tmp_path: Path):
    """If the store and the table disagree about how many proteins there are, every index is suspect."""
    a = _assignments(tmp_path, {"G1": [10, 20, 30]})
    _write_esm(tmp_path / "esm", "G1", 5)  # five rows against the table's three
    assert NunaNodeLocator(embed_dir=tmp_path / "esm", assignments=a).records("G1") is None


def test_the_frozen_bacformer_store_reads_through_the_same_locator(tmp_path: Path):
    """One locator, three stores: only ``store_kind`` changes between the ESM and Bacformer heads."""
    a = _assignments(tmp_path, {"G1": [10, 20, 30]})
    emb = _write_bacformer(tmp_path / "bf", "G1", 3)
    got = NunaNodeLocator(embed_dir=tmp_path / "bf", assignments=a, store_kind="bacformer").records("G1")
    assert got is not None
    _sid, recs = got
    assert [k for k, _ in recs] == ["10", "20", "30"]
    np.testing.assert_allclose(recs[2][1], emb[2])


def test_read_embedding_rows_requires_an_exact_row_count(tmp_path: Path):
    """The helper returns rows only when the count matches, so callers may index positionally."""
    _write_esm(tmp_path / "esm", "G1", 4)
    assert read_embedding_rows("G1", tmp_path / "esm", store_kind="esm", n_expected=4).shape == (4, DIM)
    assert read_embedding_rows("G1", tmp_path / "esm", store_kind="esm", n_expected=3) is None
    assert read_embedding_rows("MISSING", tmp_path / "esm", store_kind="esm", n_expected=4) is None


def test_padded_esm_rows_are_dropped_before_the_count_is_checked(tmp_path: Path):
    """A padded store contributes only its real proteins; the table must describe exactly those."""
    embed_dir = tmp_path / "esm"
    embed_dir.mkdir()
    emb = torch.arange(5 * DIM, dtype=torch.float32).reshape(1, 5, DIM)
    torch.save({"protein_embeddings": emb,
                "attention_mask": torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0]]),
                "contig_ids": torch.zeros(1, 5)}, embed_dir / "G1_esm_embeddings.pt")
    rows = read_embedding_rows("G1", embed_dir, store_kind="esm", n_expected=3)
    assert rows is not None
    np.testing.assert_allclose(rows, emb[0].numpy()[[0, 1, 3]])


def test_store_suffixes_cover_every_kind_the_locator_accepts(tmp_path: Path):
    """A store kind with no registered suffix would raise deep inside a sweep."""
    assert {"esm", "baclm", "bacformer"} <= set(EMBEDDING_STORES)
