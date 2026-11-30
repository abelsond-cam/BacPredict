"""ardap_calls: ARDaP's batch tars → hits, hit tags and per-drug calls, on real smoke outputs (fixtures/ardap_smoke).

The four fixture genomes are ARDaP's own outputs from the smoke run (PROJECT_STATE §3.9), chosen for what each
exercises: PAO1_control_reads (a four-drug ``ampC`` upregulation tag), SAMN09831401 (``oprD`` loss tagged
``MEMr, IPMr``), SAMN11339354 (negative ``s`` weights on ``ampP`` loss), SAMN20514476 (ResFinder genes beside
chromosomal hits).
"""

from __future__ import annotations

import sqlite3
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from bacpredict.apps.pa.ardap_calls import DB, collate, main, parse_hits

FIXTURES = Path(__file__).parent / "fixtures" / "ardap_smoke"
DRUGS = [("Colistin", "CST", "First-line"), ("Tobramycin", "TOB", "First-line"),
         ("Ciprofloxacin", "CIP", "First-line"), ("Meropenem", "MEM", "First-line"),
         ("Piperacillin+tazobactam", "TZP", "First-line"), ("Ceftazidime", "CAZ", "First-line"),
         ("Piperacillin", "PIP", "First-line"), ("Amikacin", "AMK", "Second-line"),
         ("Imipenem", "IPM", "Second-line"), ("Cefepime", "FEP", "Second-line")]


@pytest.fixture
def run(tmp_path):
    """An install whose database holds the paper-era Antibiotics table, and a run with one batch tar."""
    ardap = tmp_path / "ardap"
    (ardap / DB).parent.mkdir(parents=True)
    with sqlite3.connect(ardap / DB) as con:
        con.execute('CREATE TABLE Antibiotics (Antibiotic TEXT, Abbreviation TEXT, "Drug_class" TEXT, '
                    '"Drug_family" TEXT)')
        con.executemany("INSERT INTO Antibiotics VALUES (?, ?, ?, '')", DRUGS)
    rd = tmp_path / "run"
    (rd / "batches").mkdir(parents=True)
    (rd / "raw").mkdir()
    samples = sorted(p.name for p in FIXTURES.iterdir())
    pd.DataFrame({"Sample": [*samples, "NEVER_RAN"], "kind": "assembly", "path1": "x", "path2": ""}).to_csv(
        rd / "batches" / "batch_0000.tsv", sep="\t", index=False)
    with tarfile.open(rd / "raw" / "batch_0000.tar.gz", "w:gz") as t:
        for s in samples:
            t.add(FIXTURES / s, arcname=f"./{s}")
    return rd, ardap


def _call(calls, sample, drug):
    return calls.set_index(["Sample", "drug"]).loc[(sample, drug)]


def test_multi_drug_tags_count_for_every_drug(run):
    calls, _, _, missing = collate(*run)
    assert missing == ["NEVER_RAN"]
    # ampC upregulation "CAZr, FEPr, PIPr, TZPr": all four R here; ARDaP's own table honours only CAZ
    for drug in ["CAZ", "FEP", "PIP", "TZP"]:
        c = _call(calls, "PAO1_control_reads", drug)
        assert (c.status, c.level, c.mechanism, c.mechanism_classes) == ("R", 100, "chromosomal", "upregulation")
    assert _call(calls, "PAO1_control_reads", "CAZ").agrees_with_ardap
    assert not _call(calls, "PAO1_control_reads", "FEP").agrees_with_ardap
    assert _call(calls, "PAO1_control_reads", "FEP").status_ardap == "S"
    # oprD loss "MEMr, IPMr" (two loci, _a and _b): IPM is R too
    ipm = _call(calls, "SAMN09831401", "IPM")
    assert (ipm.status, ipm.level, ipm.n_hits_behind_call, ipm.status_ardap) == ("R", 200, 2, "S")


def test_susceptibility_weights_and_levels(run):
    calls, _, _, _ = collate(*run)
    # nuoL loss PIPr 100 plus ampP loss PIPs -45: still R, level 55 (ARDaP's own: 100, the -45 lost)
    pip = _call(calls, "SAMN11339354", "PIP")
    assert (pip.status, pip.level, pip.level_ardap) == ("R", 55, 100)
    for drug in ["TZP", "FEP"]:
        c = _call(calls, "SAMN11339354", drug)
        assert (c.status, c.level, c.mechanism) == ("S", -45, "none")
    assert _call(calls, "SAMN11339354", "CAZ").level == _call(calls, "SAMN11339354", "CAZ").level_ardap == -45


def test_acquired_and_mixed_mechanisms(run):
    calls, hits, tags, _ = collate(*run)
    mem = _call(calls, "SAMN20514476", "MEM")
    assert (mem.status, mem.level, mem.mechanism, mem.mechanism_classes) == ("R", 300, "mixed", "acquired;loss")
    caz = _call(calls, "SAMN20514476", "CAZ")
    assert (caz.mechanism, caz.mechanism_classes) == ("acquired", "acquired")
    vim = hits[(hits["Sample"] == "SAMN20514476") & hits["gene"].str.contains("blaVIM-2") & (hits["tags"] == "MEMr")]
    assert len(vim) == 1 and vim.iloc[0]["source"] == "resfinder" and vim.iloc[0]["locus"] == ""
    assert set(tags.loc[tags["Sample"] == "SAMN20514476", "effect"]) <= {"r", "i", "s"}


def test_every_genome_has_every_drug_and_natural_variation_is_untagged(run):
    calls, hits, tags, _ = collate(*run)
    assert calls.groupby("Sample").size().eq(len(DRUGS)).all()
    nv = hits[hits["natural_variation"]]
    assert len(nv) and nv["tags"].eq("").all()
    assert not tags.merge(nv[["Sample", "gene", "locus", "variant"]]).shape[0]


def test_parse_hits_pairs_tags_and_weights_by_position_as_ardap_does():
    # the paper-era catalogue's ampD loss row: two tags, three weights → the surplus weight is dropped
    (h,) = parse_hits("S", "ampD|PA4522_b|loss|CAZi, PIPi|50,50,50|<PUTATIVE> names CAZ, PIP, TZP\n")
    assert (h["tags"], h["weights"], h["weight_count_mismatch"]) == (["CAZi", "PIPi"], [50.0, 50.0], True)
    # a tag with no weight weighs 0 (ARDaP's s[x]+0); the tag still calls
    (h,) = parse_hits("S", "oprD|PA0958|loss|MEMr, IPMr|100|desc\n")
    assert (h["tags"], h["weights"], h["weight_count_mismatch"]) == (["MEMr", "IPMr"], [100.0, 0.0], True)
    (h,) = parse_hits("S", "oprD|PA0958|loss|MEMr, IPMr|100,100|desc\n")
    assert not h["weight_count_mismatch"]
    assert parse_hits("S", "No antibiotic resistance identified in S\n") == []


def test_cli_writes_three_tables_and_fails_on_missing(run, capsys):
    rd, ardap = run
    assert main(["--run-dir", str(rd), "--ardap-dir", str(ardap)]) == 1
    for name in ["ardap_calls", "ardap_hits", "ardap_hit_tags"]:
        assert (rd / f"{name}.parquet").stat().st_size > 0
    assert "1 listed without outputs" in capsys.readouterr().out
