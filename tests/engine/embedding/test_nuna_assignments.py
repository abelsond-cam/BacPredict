"""Unit tests for the Nuna assignment-table reader (CPU, synthetic parquets)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")

from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments  # noqa: E402


def _write_table(path: Path, rows: list[tuple[str, int, int]], *, columns=("genome_id", "flat_index", "node_id")):
    """Write a Nuna assignment parquet from ``(genome_id, flat_index, node_id)`` triples."""
    df = pd.DataFrame(rows, columns=list(columns))
    # The real table also carries representative_* and is_representative; add one so the reader is shown
    # ignoring extra columns rather than assuming a three-column file.
    df["is_representative"] = False
    df.to_parquet(path)
    return path


def test_node_ids_are_returned_in_flat_order(tmp_path: Path):
    """Element i of a genome's array is the node of its i-th protein, whatever order the rows arrive in."""
    rows = [("G1", 2, 30), ("G1", 0, 10), ("G1", 1, 20), ("G2", 1, 11), ("G2", 0, 10)]
    a = load_nuna_assignments(_write_table(tmp_path / "n.parquet", rows))
    np.testing.assert_array_equal(a.node_ids("G1"), [10, 20, 30])
    np.testing.assert_array_equal(a.node_ids("G2"), [10, 11])
    assert a.genomes == ["G1", "G2"]
    assert a.n_nodes == 4
    assert a.node_ids("NOT_PRESENT") is None


def test_genomes_filter_keeps_only_those_requested(tmp_path: Path):
    """Filtering happens during the read, so a cohort sweep never materialises the whole table."""
    rows = [(g, i, 10 + i) for g in ("G1", "G2", "G3") for i in range(3)]
    a = load_nuna_assignments(_write_table(tmp_path / "n.parquet", rows), genomes=["G1", "G3", "ABSENT"])
    assert a.genomes == ["G1", "G3"]
    assert a.summary()["n_genomes"] == 2


def test_a_genome_with_a_gap_in_its_flat_index_is_excluded_not_half_read(tmp_path: Path):
    """A gap would shift every row after it, so the genome is dropped and counted — never partially used."""
    rows = [("GOOD", 0, 10), ("GOOD", 1, 11), ("GAPPY", 0, 10), ("GAPPY", 2, 12)]
    a = load_nuna_assignments(_write_table(tmp_path / "n.parquet", rows))
    assert a.genomes == ["GOOD"]
    assert "GAPPY" in a.excluded and "gapless" in a.excluded["GAPPY"]
    assert a.summary()["n_excluded_genomes"] == 1


def test_a_duplicated_flat_index_is_excluded(tmp_path: Path):
    """Two rows claiming one protein is the same hazard as a gap."""
    rows = [("DUP", 0, 10), ("DUP", 0, 11), ("DUP", 1, 12)]
    a = load_nuna_assignments(_write_table(tmp_path / "n.parquet", rows))
    assert a.genomes == [] and "DUP" in a.excluded


def test_a_multi_copy_node_is_counted_not_excluded(tmp_path: Path):
    """Two proteins in one node is legal input — the sweep's single-copy gate deals with it."""
    rows = [("G1", 0, 10), ("G1", 1, 10), ("G1", 2, 11)]
    a = load_nuna_assignments(_write_table(tmp_path / "n.parquet", rows))
    np.testing.assert_array_equal(a.node_ids("G1"), [10, 10, 11])
    assert a.n_multi_copy_genomes == 1
    assert a.summary()["n_multi_copy_genomes"] == 1


def test_a_missing_required_column_is_an_error(tmp_path: Path):
    """A table without node_id is not a Nuna assignment table; say so rather than KeyError later."""
    path = tmp_path / "bad.parquet"
    pd.DataFrame({"genome_id": ["G1"], "flat_index": [0]}).to_parquet(path)
    with pytest.raises(ValueError, match="node_id"):
        load_nuna_assignments(path)


def test_requesting_only_uncovered_genomes_is_an_error(tmp_path: Path):
    """An empty intersection is a wiring mistake (wrong table, wrong ids) and must not look like an empty cohort."""
    rows = [("G1", 0, 10)]
    with pytest.raises(ValueError, match="covers none"):
        load_nuna_assignments(_write_table(tmp_path / "n.parquet", rows), genomes=["OTHER"])


def test_summary_records_what_was_read(tmp_path: Path):
    """The manifest block names the table and the sizes a reader needs to trust the run."""
    rows = [(g, i, 10 + i) for g in ("G1", "G2") for i in range(4)]
    path = _write_table(tmp_path / "n.parquet", rows)
    s = load_nuna_assignments(path).summary()
    assert s["n_rows_read"] == 8 and s["n_genomes"] == 2
    assert s["n_proteins_min"] == 4 and s["n_proteins_max"] == 4
    assert s["nuna_assignments"] == str(path.resolve())
