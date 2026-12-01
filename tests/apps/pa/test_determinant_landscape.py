"""The determinant landscape: the grain rules, the background cut, and the refusals."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from bacpredict.apps.pa.determinant_landscape import (
    allele_by_st,
    card_determinants,
    catalogue_coverage,
    determinant_prevalence_by_st,
    explained_fraction,
    read_labels,
    resistance_by_st,
    st_groups,
)


def _calls() -> pd.DataFrame:
    """Four genomes: a homolog family, a curated two-SNP variant, and a variant call with no SNP."""
    return pd.DataFrame([
        {"Sample": "A", "Model_type": "protein homolog model", "Best_Hit_ARO": "VIM-2",
         "SNPs_in_Best_Hit_ARO": "n/a", "AMR Gene Family": "VIM beta-lactamase", "Drug Class": "carbapenem"},
        {"Sample": "B", "Model_type": "protein homolog model", "Best_Hit_ARO": "VIM-4",
         "SNPs_in_Best_Hit_ARO": "n/a", "AMR Gene Family": "VIM beta-lactamase", "Drug Class": "carbapenem"},
        {"Sample": "A", "Model_type": "protein variant model",
         "Best_Hit_ARO": "Pseudomonas aeruginosa gyrA conferring resistance to fluoroquinolones",
         "SNPs_in_Best_Hit_ARO": "T83I, D87N", "AMR Gene Family": "fluoroquinolone resistant gyrA",
         "Drug Class": "fluoroquinolone antibiotic"},
        {"Sample": "C", "Model_type": "protein variant model",
         "Best_Hit_ARO": "Pseudomonas aeruginosa gyrA conferring resistance to fluoroquinolones",
         "SNPs_in_Best_Hit_ARO": "n/a", "AMR Gene Family": "fluoroquinolone resistant gyrA",
         "Drug Class": "fluoroquinolone antibiotic"},
        {"Sample": "D", "Model_type": "protein homolog model", "Best_Hit_ARO": "PDC-35",
         "SNPs_in_Best_Hit_ARO": "n/a", "AMR Gene Family": "PDC beta-lactamase", "Drug Class": "cephalosporin"},
    ])


def test_homolog_is_the_family_and_a_curated_snp_is_one_feature_each():
    det = card_determinants(_calls())
    assert set(det.loc[det.Sample == "A", "feature"]) == {
        "VIM beta-lactamase", "gyrA T83I", "gyrA D87N"}
    assert set(det.loc[det.Sample == "B", "feature"]) == {"VIM beta-lactamase"}
    assert (det[det.feature.str.startswith("gyrA")]["kind"] == "mutation").all()
    assert (det[det.feature == "VIM beta-lactamase"]["kind"] == "acquired").all()


def test_a_variant_call_with_no_curated_snp_is_not_a_determinant():
    det = card_determinants(_calls())
    assert "C" not in set(det.Sample), "an intrinsic gyrA with no curated SNP confers nothing"


def test_st_groups_pool_small_sts_and_keep_untyped_out_of_the_main_set():
    cohort = pd.DataFrame({"Sample": [f"S{i}" for i in range(10)],
                           "st": ["235"] * 5 + ["111"] * 2 + ["-"] * 3})
    g = st_groups(cohort, min_st=4)
    assert set(g.loc[g.st == "235", "grp"]) == {"235"}
    assert set(g.loc[g.st.isin(["111", "-"]), "grp"]) == {"other"}, "an untyped genome is never its own group"


def test_prevalence_is_per_st_and_the_cohort_column_is_over_every_genome():
    det = pd.DataFrame({"Sample": ["A", "B", "C", "D"], "feature": ["f"] * 4,
                        "kind": ["acquired"] * 4, "drug_classes": ["carbapenem"] * 4})
    det = det[det.Sample.isin(["A", "B", "C"])]
    groups = pd.DataFrame({"Sample": list("ABCD"), "st": ["235"] * 2 + ["111"] * 2,
                           "grp": ["235"] * 2 + ["other"] * 2})
    p = determinant_prevalence_by_st(det, groups).set_index("feature")
    assert p.loc["f", "235"] == 100.0 and p.loc["f", "other"] == 50.0
    assert p.loc["f", "pct_cohort"] == 75.0


def test_explained_fraction_drops_a_near_fixed_determinant_only_at_the_tighter_cuts():
    # "background" is in all 4 genomes; "vim" is in the one resistant genome only.
    det = pd.DataFrame(
        [{"Sample": s, "feature": "background", "kind": "mutation", "drug_classes": "carbapenem"} for s in "ABCD"]
        + [{"Sample": "A", "feature": "vim", "kind": "acquired", "drug_classes": "carbapenem"}])
    labels = pd.DataFrame({"Sample": list("ABCD"), "drug": "meropenem", "ast_label": [1, 0, 0, 0]})
    e = explained_fraction(det, labels, cuts=(1.0, 0.5)).set_index("cut")
    assert e.loc[1.0, "pct_R_any"] == 100.0 and e.loc[1.0, "pct_S_any"] == 100.0, "background explains nothing"
    assert e.loc[0.5, "pct_R_any"] == 100.0 and e.loc[0.5, "pct_S_any"] == 0.0
    assert e.loc[0.5, "pct_R_none"] == 0.0 and e.loc[1.0, "n_determinants"] == 2


def test_explained_fraction_counts_a_drug_only_through_its_own_class():
    det = pd.DataFrame([{"Sample": "A", "feature": "vim", "kind": "acquired", "drug_classes": "carbapenem"}])
    labels = pd.DataFrame({"Sample": ["A", "B"], "drug": "ciprofloxacin", "ast_label": [1, 0]})
    e = explained_fraction(det, labels, cuts=(1.0,))
    assert e.iloc[0]["pct_R_any"] == 0.0, "a carbapenemase is not a fluoroquinolone determinant"


def test_allele_by_st_reports_the_dominant_allele_per_group():
    calls = pd.DataFrame([{"Sample": s, "Best_Hit_ARO": aro, "AMR Gene Family": "PDC beta-lactamase"}
                          for s, aro in [("A", "PDC-35"), ("B", "PDC-35"), ("C", "PDC-3"), ("D", "PDC-5")]])
    groups = pd.DataFrame({"Sample": list("ABCD"), "st": ["235"] * 2 + ["111"] * 2,
                           "grp": ["235"] * 2 + ["other"] * 2})
    a = allele_by_st(calls, groups, families=("PDC beta-lactamase",)).set_index("grp")
    assert a.loc["235", "top_allele"] == "PDC-35" and a.loc["235", "pct_of_carriers"] == 100.0
    assert a.loc["other", "n_distinct_alleles"] == 2


def test_catalogue_coverage_separates_a_missing_model_from_an_uncalled_one(tmp_path):
    card = tmp_path / "card.json"
    card.write_text(json.dumps({
        "1": {"model_name": "Pseudomonas aeruginosa oprD with mutation conferring resistance to imipenem",
              "model_type": "protein variant model"},
        "2": {"model_name": "Pseudomonas aeruginosa gyrA conferring resistance to fluoroquinolones",
              "model_type": "protein variant model"}}))
    calls = pd.DataFrame([{"Sample": "A", "Best_Hit_ARO": "Pseudomonas aeruginosa gyrA conferring resistance "
                                                          "to fluoroquinolones"}])
    cov = catalogue_coverage(card, calls, ("oprD", "gyrA", "ampD")).set_index("locus")
    assert cov.loc["oprD", "n_models_psa"] == 1 and cov.loc["oprD", "n_calls"] == 0, "a model that never fires"
    assert cov.loc["gyrA", "n_calls"] == 1 and cov.loc["gyrA", "pct_genomes_called"] == 100.0
    assert cov.loc["ampD", "n_models"] == 0 and cov.loc["ampD", "model_types"] == "—", "absent from the catalogue"


def test_resistance_by_st_refuses_a_labelled_genome_outside_the_cohort():
    labels = pd.DataFrame({"Sample": ["A", "Z"], "drug": "meropenem", "ast_label": [1, 0]})
    groups = pd.DataFrame({"Sample": ["A"], "st": ["235"], "grp": ["235"]})
    with pytest.raises(ValueError, match="not in the cohort"):
        resistance_by_st(labels, groups)


def test_read_labels_keeps_clean_rows_only(tmp_path):
    pd.DataFrame({"Sample": ["A", "B", "C", "A"], "ast_label": [1, 0, float("nan"), 0],
                  "split": ["train"] * 4}).to_csv(tmp_path / "meropenem_split.csv", index=False)
    lab = read_labels(tmp_path, ["meropenem"])
    assert len(lab) == 2 and set(lab.Sample) == {"A", "B"}
    assert lab.loc[lab.Sample == "A", "ast_label"].item() == 1, "the first row of a repeated Sample wins"
