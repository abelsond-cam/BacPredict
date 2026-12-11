"""Unit tests for the genotype-by-split table and the indicator reference number."""

from __future__ import annotations

import pandas as pd
import pytest

from bacpredict.apps.pa.tabulate_node_genotypes_against_labels import (
    carries_catalogue_variant,
    genotype_table,
    indicator_auroc,
    parse_gene_spec,
)

GROUPS = pd.DataFrame({
    "Sample": ["A", "B", "C", "D", "E", "F"],
    "group": ["Thr83Ile", "Thr83Ile", "Asp87Asn+Thr83Ile", "none", "none", "untagged:Asp87Gly"],
})
LABELS = pd.Series({"A": 1, "B": 1, "C": 1, "D": 0, "E": 1, "F": 0}, name="ast_label")


def test_untagged_variation_does_not_count_as_carriage() -> None:
    """Counting it would turn the indicator into "differs from the reference", a weaker claim."""
    assert carries_catalogue_variant("Thr83Ile") is True
    assert carries_catalogue_variant("Asp87Asn+Thr83Ile") is True
    assert carries_catalogue_variant("none") is False
    assert carries_catalogue_variant("untagged:Asp87Gly") is False
    assert carries_catalogue_variant("Thr83Ile+untagged:Asp87Gly") is True, "one tagged part is enough"


def test_percentages_are_of_the_group_not_of_the_split() -> None:
    """"Given this genotype, how often resistant" is the question; percent-of-split answers another.

    The ``none`` group here is 1 of 2 resistant, so 50% — while being 33% of the split. Reporting the
    second where the first is meant would make a perfectly predictive genotype look rare instead.
    """
    table = genotype_table(GROUPS, LABELS, {"all": set(GROUPS["Sample"])}).set_index("group")
    assert table.loc["none", "n"] == 2
    assert table.loc["none", "pct_resistant_of_group"] == pytest.approx(50.0)
    assert table.loc["none", "pct_of_split"] == pytest.approx(33.33, abs=0.01)
    assert table.loc["Thr83Ile", "pct_resistant_of_group"] == pytest.approx(100.0)


def test_each_set_gets_its_own_block_of_rows() -> None:
    """A holdout number read without its train counterpart is not interpretable."""
    table = genotype_table(GROUPS, LABELS, {"train": {"A", "D"}, "holdout": {"B", "E"}})
    assert set(table["split"]) == {"train", "holdout"}
    train = table[table["split"] == "train"].set_index("group")
    assert train.loc["Thr83Ile", "n"] == 1, "only A is in train"


def test_a_genome_with_no_clean_label_is_excluded_everywhere() -> None:
    """An unlabelled genome must not inflate a group's denominator and deflate its percentage."""
    labels = LABELS.drop("B")
    table = genotype_table(GROUPS, labels, {"all": set(GROUPS["Sample"])}).set_index("group")
    assert table.loc["Thr83Ile", "n"] == 1, "B has no label, so it is not counted at all"
    assert table.loc["Thr83Ile", "pct_resistant_of_group"] == pytest.approx(100.0)


def test_the_indicator_auroc_is_the_number_a_head_is_judged_against() -> None:
    """One bit per genome, no model. A perfectly separating indicator must score exactly 1.0."""
    perfect = pd.DataFrame({"Sample": ["A", "B", "C", "D"], "group": ["Thr83Ile", "Thr83Ile", "none", "none"]})
    labels = pd.Series({"A": 1, "B": 1, "C": 0, "D": 0})
    result = indicator_auroc(perfect, labels, {"A", "B", "C", "D"})
    assert result["auroc"] == pytest.approx(1.0)
    assert result == {"n": 4, "n_resistant": 2, "n_carriers": 2, "auroc": pytest.approx(1.0)}


def test_an_undefined_indicator_auroc_is_none_not_a_guess() -> None:
    """A one-class set has no AUROC; returning 0.5 would read as "no signal measured here"."""
    labels = pd.Series({"A": 1, "B": 1})
    one_class = indicator_auroc(GROUPS, labels, {"A", "B"})
    assert one_class["auroc"] is None, "every genome resistant"

    no_variation = pd.DataFrame({"Sample": ["A", "B"], "group": ["none", "none"]})
    assert indicator_auroc(no_variation, pd.Series({"A": 1, "B": 0}), {"A", "B"})["auroc"] is None


def test_a_group_spec_without_a_gene_is_refused() -> None:
    """A bare path would otherwise be labelled with the whole path as the gene name."""
    assert parse_gene_spec("gyrA=/tmp/g.csv")[0] == "gyrA"
    with pytest.raises(Exception, match="takes gene=path"):
        parse_gene_spec("/tmp/g.csv")
