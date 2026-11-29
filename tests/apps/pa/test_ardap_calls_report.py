"""ardap_calls_report: the CP-A tables count what they say, on a hand-checkable cohort."""

from __future__ import annotations

import bz2

import pandas as pd
import pytest

from bacpredict.apps.pa.ardap_calls_report import (
    build_report,
    genome_sources,
    load_phenotypes,
    read_concordance,
    study_ids,
)


@pytest.fixture
def frames():
    """Five cohort genomes (G1-G5) plus one control outside the cohort (PAO1); two catalogue drugs (CIP, CST).

    CIP: G1 call R (gyrA, pheno R), G2 call R (gyrA, pheno S), G3 call S (pheno R), G4 call I (pheno R),
    G5 call S (unlabelled). CST is not one of our drugs: called, never labelled.
    """
    status = {"G1": "R", "G2": "R", "G3": "S", "G4": "I", "G5": "S", "PAO1": "S"}
    calls = pd.DataFrame([{"Sample": s, "drug": d, "status": status[s] if d == "CIP" else "S", "level": 0.0,
                           "mechanism": "chromosomal" if status[s] in "RI" and d == "CIP" else "none",
                           "status_ardap": "S" if (s, d) == ("G2", "CIP") else (status[s] if d == "CIP" else "S"),
                           "agrees_with_ardap": (s, d) != ("G2", "CIP")}
                          for s in status for d in ("CIP", "CST")])
    calls = calls[~((calls.Sample == "G5") & (calls.drug == "CST"))]  # G5 lacks a CST call
    hit = {"gene": "gyrA", "locus": "PA3168", "variant": "T83I", "source": "catalogue", "hit_class": "snp_indel"}
    tags = pd.DataFrame([{"Sample": s, **hit, "drug": "CIP", "effect": "r", "weight": 100.0} for s in ("G1", "G2")]
                        + [{"Sample": "G4", **hit, "variant": "D87N", "drug": "CIP", "effect": "i", "weight": 50.0},
                           {"Sample": "G1", "gene": "qnrS1 (qnrS1_AB1), qnrB (qnrB_AB2)", "locus": "", "variant": "",
                            "source": "resfinder", "hit_class": "acquired", "drug": "CIP", "effect": "r",
                            "weight": 100.0}])
    hits = pd.DataFrame([{"Sample": "G1", **hit, "tags": "CIPr", "natural_variation": False},
                         {"Sample": "G1", "gene": "PA0262", "locus": "PA0262", "variant": "loss", "tags": "",
                          "source": "catalogue", "hit_class": "loss", "natural_variation": True},
                         {"Sample": "G3", "gene": "aac(6')-Ib (aac(6')-Ib_X1), ant(2'')-Ia (ant(2'')-Ia_X2)", "locus": "",
                          "variant": "", "tags": "TOBr", "source": "resfinder", "hit_class": "acquired",
                          "natural_variation": False},
                         {"Sample": "G3", "gene": "aac(6')-Ib (aac(6')-Ib_X1)", "locus": "", "variant": "",
                          "tags": "AMKr", "source": "resfinder", "hit_class": "acquired", "natural_variation": False}])
    pheno = pd.DataFrame({"Sample": ["G1", "G2", "G3", "G4"], "drug": "CIP", "drug_ours": "ciprofloxacin",
                          "phenotype": ["R", "S", "R", "R"], "split": "holdout", "st_key": ["a:1", "a:1", "a:2", "a:2"]})
    cohort = pd.DataFrame({"Sample": ["G1", "G2", "G3", "G4", "G5"],
                           "source": ["bakrep", "bakrep", "shovill", "atb", "atb"]})
    studies = pd.DataFrame({"Sample": ["G1", "G2", "G3", "G4", "G5"],
                            "pmid": ["32048461", "32048461", "none", "none", "none"]})
    return calls, hits, tags, pheno, cohort, studies


def test_counts(frames):
    t = build_report(*frames, min_study=1)
    cov = dict(zip(t["coverage"].what, t["coverage"].n, strict=True))
    assert cov["cohort genomes with a call for every catalogue drug"] == 4  # G5 lacks CST
    assert cov["called genomes outside the cohort"] == 1  # PAO1
    cr = t["call_rates"].set_index("drug")
    assert cr.loc["CIP", "n_called"] == 5 and cr.loc["CIP", "all_call_R"] == pytest.approx(0.4)
    assert cr.loc["CIP", "n_labelled"] == 4 and cr.loc["CIP", "pheno_R_frac"] == pytest.approx(0.75)
    assert pd.isna(cr.loc["CST", "n_labelled"])
    conf = t["confusion"].set_index("status")
    assert (conf.loc["R", "R"], conf.loc["R", "S"], conf.loc["S", "R"], conf.loc["I", "R"]) == (1, 1, 1, 1)
    assert conf["p_callR_given_R"].iloc[0] == pytest.approx(1 / 3)
    assert conf["p_callRI_given_R"].iloc[0] == pytest.approx(2 / 3)
    assert conf["p_callR_given_S"].iloc[0] == pytest.approx(1.0)
    rw = t["r_without_hit"].set_index("drug")
    assert (rw.loc["CIP", "n_pheno_R"], rw.loc["CIP", "n_called_S"]) == (3, 1) and rw.loc["CIP", "top_STs"] == "a:2 (1)"


def test_hits_and_strata(frames):
    t = build_report(*frames, min_study=1)
    th = t["top_hits"].set_index("variant")
    assert (th.loc["T83I", "carriers"], th.loc["T83I", "carriers_R"], th.loc["T83I", "carriers_S"]) == (2, 1, 1)
    assert th.loc["D87N", "effect"] == "i"
    rf = t["resfinder"].set_index("gene")
    assert rf.loc["aac(6')-Ib", "n_genomes"] == 1 and rf.loc["aac(6')-Ib", "drug_tags"] == "AMKr;TOBr"
    assert set(rf.index) == {"aac(6')-Ib", "ant(2'')-Ia"}
    q = t["top_hits"][t["top_hits"].source.eq("resfinder")].set_index("gene")
    assert set(q.index) == {"qnrS1", "qnrB"} and q.loc["qnrS1", "carriers_R"] == 1
    assert t["natural_variation"].gene.tolist() == ["PA0262"]
    bs = t["by_source"].set_index("source")
    assert bs.loc["bakrep", "n_labelled"] == 2 and bs.loc["bakrep", "p_callR_given_S"] == pytest.approx(1.0)
    st = t["by_study"].set_index("pmid")
    assert st.loc["32048461", "ardap_global"] == "Khaledi 2020" and st.loc["none", "n_labelled"] == 2
    assert t["ardap_table"].to_dict("records") == [{"drug": "CIP", "status": "R", "status_ardap": "S", "n_genomes": 1}]
    ex = t["worked_examples"].set_index("cell")
    assert ex.loc["callR_phenoS", "Sample"] == "G2" and ex.loc["callR_phenoS", "hits_behind_call"] == "gyrA T83I (r)"
    assert ex.loc["callS_phenoR", "hits_behind_call"] == ""
    assert ex.loc["callR_phenoR", "hits_behind_call"] == "gyrA T83I (r); qnrS1 (r); qnrB (r)"


def test_loaders(tmp_path):
    split = tmp_path / "splits"
    split.mkdir()
    for d in ("amikacin", "tobramycin", "ciprofloxacin", "meropenem", "imipenem", "piperacillin-tazobactam",
              "ceftazidime", "cefepime"):
        pd.DataFrame({"Sample": ["G1", "G2", "G3"], "species": "paeruginosa", "st_key": ["a:1", "a:-", "a:2"],
                      "ast_label": [1.0, 0.0, None], "split": ["train", "holdout", "holdout"]}).to_csv(
            split / f"{d}_split.csv", index=False)
    p = load_phenotypes(split)
    assert len(p) == 16 and set(p.drug) == {"AMK", "TOB", "CIP", "MEM", "IPM", "TZP", "CAZ", "FEP"}
    assert p[p.Sample == "G1"].phenotype.unique().tolist() == ["R"]

    g = tmp_path / "genomes"
    g.mkdir()
    pd.DataFrame({"Sample": ["G1", "G2", "G3"], "origin": ["bakrep", "bakta_run", "bakta_run"]}).to_csv(
        g / "bakta_annotation.csv", index=False)
    pd.DataFrame({"Sample": ["G1", "G2", "G9"], "source": ["atb", "drop", "atb"]}).to_csv(
        g / "genome_manifest.csv", index=False)
    pd.DataFrame({"Sample": ["G2"], "source": ["shovill"]}).to_csv(g / "reused_genomes.csv", index=False)
    src = genome_sources(g).set_index("Sample")
    assert src.source.to_dict() == {"G1": "atb", "G2": "shovill", "G3": "unknown"}
    assert src.origin.to_dict() == {"G1": "bakrep", "G2": "bakta_run", "G3": "bakta_run"}

    cab = tmp_path / "cabbage.csv.bz2"
    with bz2.open(cab, "wt") as fh:
        pd.DataFrame({"BioSample_ID": ["G1", "G1", "G2", "X"], "Pubmed_ID": ["1|2", "2", None, "3"]}).to_csv(
            fh, index=False)
    s = study_ids(cab, pd.Index(["G1", "G2", "G3"]))
    assert sorted(map(tuple, s.values.tolist())) == [("G1", "1"), ("G1", "2"), ("G2", "none"), ("G3", "none")]


def test_read_concordance(frames):
    calls, hits, *_ = frames
    rd_calls = calls[calls.Sample.isin(["G1", "G3"])].copy()
    rd_calls.loc[(rd_calls.Sample == "G3") & (rd_calls.drug == "CIP"), "status"] = "R"   # reads see what contigs hid
    rd_hits = pd.concat([hits[hits.Sample == "G1"].iloc[[0]],                             # G1 loses its NV row
                         hits[hits.Sample == "G3"].iloc[[0]].assign(gene="ant(2'')-Ia (ant(2'')-Ia_X2)")])
    t = read_concordance(calls, hits, rd_calls, rd_hits)
    rc = t["read_calls"].set_index(["Sample", "drug"])
    assert len(rc) == 4 and not rc.loc[("G3", "CIP"), "agree"] and rc.loc[("G1", "CIP"), "agree"]
    assert rc.loc[("G3", "CIP"), "status_assembly"] == "S"
    h = t["read_hits"].set_index(["Sample", "gene"])
    # G1: PA0262 only in the assembly; G3: aac(6')-Ib only in the assembly (both of its rows), ant(2'')-Ia in both
    assert set(h.index) == {("G1", "PA0262"), ("G3", "aac(6')-Ib")}
    assert h["in_assembly"].all() and not h["in_reads"].any()
    assert h.loc[("G1", "PA0262"), "natural_variation"]
