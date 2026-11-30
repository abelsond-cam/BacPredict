"""The CARD-RGI ceiling: determinant features per grain, the drug filter, the one-hot, and the refusals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bacpredict.engine.ref_catalogues.card_rgi_ceiling import (
    ALL_KEY,
    ANY_CLASS_KEY,
    HOMOLOG_KEY,
    VARIANT_KEY,
    determinant_table,
    feature_meta,
    features_for_drug,
    onehot,
    score_drug,
    tie_exact_metrics,
)


def _call(sample, aro, model, snps="n/a", family="", drug_class="", abx="", mech=""):
    return {"Sample": sample, "Best_Hit_ARO": aro, "Model_type": model, "SNPs_in_Best_Hit_ARO": snps,
            "AMR Gene Family": family, "Drug Class": drug_class, "Antibiotic": abx, "Resistance Mechanism": mech}


CALLS = pd.DataFrame([
    _call("A", "VIM-2", "protein homolog model", family="VIM beta-lactamase", drug_class="carbapenem; cephalosporin"),
    _call("A", "Paer_gyrA_FLO", "protein variant model", snps="T83I, D87N", family="fluoroquinolone resistant gyrA",
          drug_class="fluoroquinolone antibiotic"),
    _call("B", "Paer_gyrA_FLO", "protein variant model", snps="n/a", family="fluoroquinolone resistant gyrA",
          drug_class="fluoroquinolone antibiotic"),
    _call("B", "nalC", "protein overexpression model", snps="G71E", family="resistance-nodulation-cell division",
          drug_class="fluoroquinolone antibiotic; carbapenem"),
    _call("C", "AAC(6')-Ib", "protein homolog model", family="AAC(6')", drug_class="aminoglycoside antibiotic",
          abx="amikacin; tobramycin"),
])


def test_family_grain_keeps_only_mutant_variant_calls():
    det = determinant_table(CALLS, "family")
    assert set(det["feature"]) == {"VIM beta-lactamase", "Paer_gyrA_FLO (mut)", "nalC (mut)", "AAC(6')"}
    # B's gyrA carries no curated SNP: intrinsic gene, not a determinant
    assert not ((det["Sample"] == "B") & (det["feature"] == "Paer_gyrA_FLO (mut)")).any()


def test_allele_grain_explodes_one_feature_per_snp():
    det = determinant_table(CALLS, "allele")
    assert set(det.loc[det["Sample"] == "A", "feature"]) == {"VIM-2", "Paer_gyrA_FLO:T83I", "Paer_gyrA_FLO:D87N"}
    assert set(det.loc[det["kind"] == "variant", "feature"]) == {"Paer_gyrA_FLO:T83I", "Paer_gyrA_FLO:D87N",
                                                                  "nalC:G71E"}


def test_drug_filter_uses_class_or_antibiotic():
    meta = feature_meta(determinant_table(CALLS, "allele"))
    assert features_for_drug(meta, "meropenem") == ["VIM-2", "nalC:G71E"]
    assert features_for_drug(meta, "ciprofloxacin") == ["Paer_gyrA_FLO:D87N", "Paer_gyrA_FLO:T83I", "nalC:G71E"]
    assert features_for_drug(meta, "amikacin") == ["AAC(6')-Ib"]
    assert features_for_drug(meta, "aztreonam") == []
    with pytest.raises(KeyError):
        features_for_drug(meta, "colistin")


def test_onehot_gives_all_zero_rows_to_genomes_without_calls():
    oh = onehot(determinant_table(CALLS, "family"), ["A", "B", "C", "D"])
    assert list(oh.index) == ["A", "B", "C", "D"]
    assert oh.loc["D"].sum() == 0 and oh.loc["A", "VIM beta-lactamase"] == 1 and oh.to_numpy().max() == 1


def _split_table(tmp_path, n=120, seed=0):
    """A deployed-shape table: carriers of VIM-2 are mostly R; holdout and holdout_st both present."""
    rng = np.random.default_rng(seed)
    samples = [f"S{i:03d}" for i in range(n)]
    y = rng.integers(0, 2, n)
    split = np.array(["train"] * 70 + ["validate"] * 10 + ["holdout"] * 25 + ["holdout_st"] * 15)
    pd.DataFrame({"Sample": samples, "ast_label": y, "split": split}).to_csv(tmp_path / "meropenem_split.csv",
                                                                           index=False)
    calls = pd.DataFrame([_call(s, "VIM-2", "protein homolog model", family="VIM beta-lactamase",
                                drug_class="carbapenem") for s, lab in zip(samples, y, strict=True)
                          if lab == 1 and rng.random() < 0.8]
                         + [_call(s, "AAC(6')-Ib", "protein homolog model", family="AAC(6')",
                                  drug_class="aminoglycoside antibiotic") for s in samples[::3]])
    return calls, set(samples), tmp_path / "meropenem_split.csv"


def test_score_drug_rows_and_holdouts(tmp_path):
    calls, genomes, table = _split_table(tmp_path)
    det = determinant_table(calls, "allele")
    df = score_drug(det, feature_meta(det), genomes, table, "meropenem", min_carriers=5)
    rows = df.set_index("gene_name")
    assert {ALL_KEY, HOMOLOG_KEY, ANY_CLASS_KEY, "VIM-2"} <= set(rows.index)
    assert VARIANT_KEY not in rows.index  # no variant determinant of the drug was called
    assert rows.loc[ALL_KEY, "n_eval"] == 25 and rows.loc[ALL_KEY, "n_eval_st"] == 15
    assert rows.loc[ALL_KEY, "n_train"] == 70  # validate is not fit on
    assert rows.loc[ALL_KEY, "mut_auroc"] > 0.8 and rows.loc[ALL_KEY, "mut_auroc_sd"] == 0.0
    assert rows.loc[ANY_CLASS_KEY, "n_determinants"] == 2 and rows.loc[ALL_KEY, "n_determinants"] == 1
    assert "AAC(6')-Ib" not in rows.index  # not a carbapenem determinant: no per-determinant bar


def test_score_drug_keeps_aggregate_probabilities_per_genome(tmp_path):
    calls, genomes, table = _split_table(tmp_path)
    det = determinant_table(calls, "allele")
    probs: list = []
    score_drug(det, feature_meta(det), genomes, table, "meropenem", min_carriers=5, probs=probs)
    p = pd.DataFrame(probs)
    assert set(p["row"]) == {ALL_KEY, HOMOLOG_KEY, ANY_CLASS_KEY}
    ceil = p[p["row"] == ALL_KEY]
    assert (ceil["split"] == "holdout").sum() == 25 and (ceil["split"] == "holdout_st").sum() == 15
    assert ceil["Sample"].is_unique  # holdout and holdout_st are disjoint


def test_score_drug_refuses_a_labelled_genome_with_no_rgi_run(tmp_path):
    calls, genomes, table = _split_table(tmp_path)
    det = determinant_table(calls, "allele")
    with pytest.raises(ValueError, match="no RGI run"):
        score_drug(det, feature_meta(det), genomes - {"S005"}, table, "meropenem")


def test_one_ulp_apart_is_a_tie():
    y = np.array([1, 0, 1, 0])
    a = 0.4217243683053980
    p = np.array([a, np.nextafter(a, 1.0), 0.9, 0.1])  # the two middle genomes carry the same evidence
    auroc, _ = tie_exact_metrics(y, p)
    assert auroc == 0.875  # tied pair scores 0.5, not 0 or 1
    assert np.isnan(tie_exact_metrics(np.array([1, 1]), np.array([0.2, 0.3]))[0])
