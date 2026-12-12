"""Staging published assemblies: the plan across manifests, and one genome's stage with its integrity check."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bacpredict.engine.genomes import stage_assemblies
from bacpredict.engine.genomes.build_genomes import read_fasta
from bacpredict.engine.genomes.stage_assemblies import expected_stats, read_plan, stage_one

RECORDS = [("NODE_1 len=8", "ACGTACGT"), ("NODE_2", "TTTT")]


def _manifest(tmp_path: Path) -> Path:
    path = tmp_path / "genome_manifest.csv"
    pd.DataFrame(
        {
            "Sample": ["s_atb", "s_ncbi", "s_reads"],
            "source": ["atb", "ncbi_gca", "shovill"],
            "atb_url": ["https://x/s_atb.fa.gz", "", ""],
            "atb_md5": ["0" * 32, "", ""],
            "ncbi_url": ["", "https://n/GCA_1_genomic.fna.gz", ""],
            "ncbi_md5_url": ["", "https://n/md5checksums.txt", ""],
        }
    ).to_csv(path, index=False)
    return path


def test_the_plan_joins_manifests_and_gives_reused_atb_genomes_their_url(tmp_path: Path) -> None:
    reused = tmp_path / "reused_genomes.csv"
    pd.DataFrame({"Sample": ["r_atb", "r_portal"], "source": ["atb", "portal_gff"], "drop_reason": ["", ""],
                  "owner": ["m", "m"]}).to_csv(reused, index=False)  # fmt: skip
    plan = read_plan([_manifest(tmp_path)], [reused], None).set_index("Sample")
    assert plan.loc["r_atb", "atb_url"].endswith("/r_atb.fa.gz") and plan.loc["r_portal", "atb_url"] == ""
    assert read_plan([_manifest(tmp_path)], [reused], ["s_atb", "r_atb"])["Sample"].tolist() == ["r_atb", "s_atb"]
    with pytest.raises(ValueError, match="in no manifest"):
        read_plan([_manifest(tmp_path)], [], ["nobody"])
    with pytest.raises(ValueError, match="more than one manifest"):
        read_plan([_manifest(tmp_path), _manifest(tmp_path)], [], None)


def test_a_staged_genome_is_renamed_and_must_match_the_recorded_assembly(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(stage_assemblies, "fetch_records", lambda row, work: RECORDS)
    row = {"Sample": "s_atb", "source": "atb", "atb_url": "https://x/s_atb.fa.gz"}
    res = stage_one((row, str(tmp_path), {"n_contigs": 2, "total_length": 12}))
    assert (res["status"], res["n_contigs"], res["total_length"]) == ("ok", 2, 12)
    out = tmp_path / "s_atb.fna.gz"
    assert read_fasta(out) == [("s_atb.contig00001 orig=NODE_1 src=atb", "ACGTACGT"),
                               ("s_atb.contig00002 orig=NODE_2 src=atb", "TTTT")]  # fmt: skip
    assert stage_one((row, str(tmp_path), None))["status"] == "exists"
    out.unlink()
    res = stage_one((row, str(tmp_path), {"n_contigs": 3, "total_length": 12}))
    assert res["status"].startswith("fail:ValueError: not the assembly first built") and not out.exists()


def test_a_genome_with_no_published_assembly_or_no_url_is_not_staged(tmp_path: Path) -> None:
    assert stage_one(({"Sample": "s", "source": "shovill"}, str(tmp_path), None))["status"].startswith("not_staged")
    row = {"Sample": "s", "source": "portal_gff", "portal_url": ""}
    assert "no portal_url" in stage_one((row, str(tmp_path), None))["status"]


def test_expected_stats_skips_genomes_the_qc_has_no_assembly_for(tmp_path: Path) -> None:
    qc = tmp_path / "genome_qc.csv"
    pd.DataFrame({"Sample": ["a", "b"], "n_contigs": ["12.0", ""], "total_length": ["4000000", ""]}).to_csv(
        qc, index=False
    )
    assert expected_stats(qc) == {"a": {"n_contigs": 12, "total_length": 4000000}}
    assert expected_stats(None) == {}
