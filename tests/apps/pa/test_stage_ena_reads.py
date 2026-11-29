"""stage_ena_reads: a manifest row's reads land as <Sample>_{1,2}.fastq.gz, runs pooled per mate, nothing else left."""

from __future__ import annotations

import gzip

import pandas as pd
import pytest

from bacpredict.apps.pa.stage_ena_reads import stage

BASE = "https://ftp.sra.ebi.ac.uk/vol1/fastq/ERR1/00"


@pytest.fixture
def fake_download(monkeypatch):
    """download() writes a one-record gzip named after the URL's run and mate, and records each call."""
    calls = []

    def fake(url, dest, md5=None, nbytes=None, curl_opts=()):
        calls.append((url, md5, nbytes))
        with gzip.open(dest, "wt") as fh:
            fh.write(f"@{url.rsplit('/', 1)[1]}\nACGT\n+\nIIII\n")

    monkeypatch.setattr("bacpredict.engine.genomes.build_genomes.download", fake)
    return calls


def _manifest(tmp_path, rows):
    pd.DataFrame(rows, columns=["Sample", "fastq_urls", "fastq_bytes", "fastq_md5", "source"]).to_csv(
        tmp_path / "m.csv", index=False)
    return tmp_path / "m.csv"


def test_one_run_and_pooled_runs(tmp_path, fake_download):
    one = f"{BASE}/ERR1/ERR1_1.fastq.gz;{BASE}/ERR1/ERR1_2.fastq.gz"
    two = ";".join(f"{BASE}/{r}/{r}_{m}.fastq.gz" for r in ("ERR2", "ERR3") for m in (1, 2))
    man = _manifest(tmp_path, [("S1", one, "10;11", "a" * 32 + ";" + "b" * 32, "shovill"),
                               ("S2", two, "1;2;3;4", "", "shovill")])
    out = tmp_path / "reads"
    r1, r2 = stage(man, "S1", out)
    assert (r1.name, r2.name) == ("S1_1.fastq.gz", "S1_2.fastq.gz")
    assert fake_download[0][1:] == ("a" * 32, "10")            # md5 and size passed through per file
    r1, _ = stage(man, "S2", out)
    with gzip.open(r1, "rt") as fh:                            # both runs' R1, in order, one stream
        assert [x for x in fh.read().splitlines() if x.startswith("@")] == ["@ERR2_1.fastq.gz", "@ERR3_1.fastq.gz"]
    assert sorted(p.name for p in out.iterdir()) == ["S1_1.fastq.gz", "S1_2.fastq.gz", "S2_1.fastq.gz",
                                                     "S2_2.fastq.gz"]


def test_unknown_or_unpaired_sample_fails(tmp_path, fake_download):
    man = _manifest(tmp_path, [("S1", f"{BASE}/ERR1/ERR1_1.fastq.gz", "10", "", "shovill")])
    with pytest.raises(ValueError, match="0 rows for NOPE"):
        stage(man, "NOPE", tmp_path / "reads")
    with pytest.raises(ValueError, match="fastq pairs incomplete"):
        stage(man, "S1", tmp_path / "reads")
