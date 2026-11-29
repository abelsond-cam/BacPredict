"""preprocess_assemblies_to_protein_sequences: the worker passes the extractor switches through to the parquet."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bacpredict.engine.embedding.preprocess_assemblies_to_protein_sequences import (
    _extract_genome_info,
    process_single_genome,
)


def _genome(d: Path) -> tuple[str, str]:
    gff, fna = d / "S.gff3", d / "S.fna"
    gff.write_text("##gff-version 3\nc1\tprodigal\tCDS\t1\t9\t.\t+\t0\tID=a\n"
                   "c1\tprodigal\tCDS\t10\t15\t.\t+\t0\tID=b;pseudo=True\n")
    fna.write_text(">c1\nATGAAATAAATGTAA\n")
    return str(fna), str(gff)


def _proteins(out: Path) -> list[list[str]]:
    return [list(c) for c in pd.read_parquet(out / "S_protein_sequences.parquet")["protein_sequence"].iloc[0]]


@pytest.mark.parametrize("task_tail, expected", [
    ((False, False), [["MK"]]),          # the 7-field tuple every existing caller builds: pseudogenes skipped
    ((False, False, False), [["MK"]]),
    ((False, False, True), [["MK", "M"]]),
], ids=["seven-fields", "flag-off", "flag-on"])
def test_the_worker_passes_include_pseudogenes_through(tmp_path, task_tail, expected):
    fna, gff = _genome(tmp_path)
    out = tmp_path / "prot"
    out.mkdir()
    sample, ok, err, _ = process_single_genome(("S", fna, gff, out, False, *task_tail))
    assert (sample, ok, err) == ("S", True, "")
    assert _proteins(out) == expected


def test_include_pseudogenes_refuses_a_gbff_input():
    """The GBFF route has no such switch: asking for pseudogenes there is an error, never a silent omission."""
    with pytest.raises(ValueError, match="GFF3"):
        _extract_genome_info("S", "", "S.gbff.gz", include_pseudogenes=True)
