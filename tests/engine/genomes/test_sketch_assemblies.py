"""The sketch job's two pieces that run without sketchlib: GFF3 → FASTA, and reading query dist's output."""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import squareform

from bacpredict.engine.genomes.sketch_assemblies import assembly_files, read_query_dist, write_assembly


def test_write_assembly_copies_the_fasta_section(tmp_path: Path):
    gff = tmp_path / "g.bakta.gff3.gz"
    with gzip.open(gff, "wt") as fh:
        fh.write(
            "##gff-version 3\nc1\tBakta\tCDS\t1\t9\t.\t+\t0\tID=x\n##FASTA\n>c1 len=12\nACGTAC\nGTACGT\n>c2\nTTT\n"
        )
    out = tmp_path / "g.fa"
    assert write_assembly(gff, out) == 15
    assert out.read_text() == ">c1\nACGTACGTACGT\n>c2\nTTT\n"


def test_read_query_dist_is_pdist_order(tmp_path: Path):
    names = ["a", "b", "c", "d"]
    # sketchlib's self-query row order: for i, then j > i  (pp_sketch.__main__.iterDistRows)
    pairs = [(i, j) for i in range(4) for j in range(i + 1, 4)]
    core = np.array([10 * i + j for i, j in pairs], dtype=np.float32)
    np.save(tmp_path / "d.npy", np.column_stack([core, core + 0.5]))
    with open(tmp_path / "d.pkl", "wb") as fh:
        pickle.dump([names, names, True], fh)
    got_names, got_core, got_acc = read_query_dist(tmp_path / "d")
    assert got_names == names
    assert squareform(got_core)[1, 3] == 13 and squareform(got_acc)[0, 2] == 2.5


def test_read_query_dist_refuses_a_non_self_query(tmp_path: Path):
    np.save(tmp_path / "d.npy", np.zeros((2, 2)))
    with open(tmp_path / "d.pkl", "wb") as fh:
        pickle.dump([["a"], ["b", "c"], False], fh)
    with pytest.raises(ValueError, match="self"):
        read_query_dist(tmp_path / "d")


def test_assembly_files_separates_the_genomes_that_have_a_file(tmp_path: Path):
    for name in ("a.fna.gz", "c.fna.gz", "b.fna.gz.part"):
        (tmp_path / name).write_text("")
    found, missing = assembly_files(["a", "b", "c"], tmp_path, ".fna.gz")
    assert found == {"a": tmp_path / "a.fna.gz", "c": tmp_path / "c.fna.gz"} and missing == ["b"]
