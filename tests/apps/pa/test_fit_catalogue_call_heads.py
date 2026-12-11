"""Unit tests for the one-hot catalogue-call heads — the comparator every embedding head is read against."""

from __future__ import annotations

import pandas as pd
import pytest

from bacpredict.apps.pa.fit_catalogue_call_heads import (
    EFFECTS,
    catalogue_call_matrix,
    feature_sets,
    score_feature_sets,
)

TAGS = pd.DataFrame([
    {"Sample": "A", "gene": "gyrA", "variant": "Thr83Ile", "drug": "CIP", "effect": "r"},
    {"Sample": "B", "gene": "gyrA", "variant": "Thr83Ile", "drug": "CIP", "effect": "r"},
    {"Sample": "B", "gene": "gyrA", "variant": "Asp87Asn", "drug": "CIP", "effect": "r"},
    {"Sample": "C", "gene": "parC", "variant": "Ser87Leu", "drug": "CIP", "effect": "r"},
    {"Sample": "D", "gene": "gyrA", "variant": "Gln467Arg", "drug": "CIP", "effect": "i"},
    {"Sample": "E", "gene": "gyrA", "variant": "Thr83Ile", "drug": "MEM", "effect": "r"},
])


def test_each_point_mutation_is_its_own_column() -> None:
    """gyrA gets a 1/0 at each of its spots: that is what makes "one specific mutation" testable."""
    matrix = catalogue_call_matrix(TAGS, "ciprofloxacin", ["A", "B", "C", "Z"], effects=("r",))
    assert list(matrix.columns) == ["gyrA:Asp87Asn", "gyrA:Thr83Ile", "parC:Ser87Leu"]
    assert matrix.loc["B", "gyrA:Thr83Ile"] == 1.0
    assert matrix.loc["B", "gyrA:Asp87Asn"] == 1.0, "a genome can be 1 at two spots at once"
    assert matrix.loc["A", "gyrA:Asp87Asn"] == 0.0


def test_a_genome_the_catalogue_never_tagged_is_zeros_not_missing() -> None:
    """The tag table holds only genomes with a hit; the universe is what makes the zero class real.

    This is the difference from a per-node embedding head, where a genome lacking the node has no
    vector at all — here there is no missing value to handle.
    """
    matrix = catalogue_call_matrix(TAGS, "ciprofloxacin", ["A", "Z"])
    assert list(matrix.index) == ["A", "Z"]
    assert matrix.loc["Z"].sum() == 0.0
    assert matrix.notna().all().all()


def test_a_genome_outside_the_universe_is_dropped() -> None:
    """The universe is the authority on which genomes exist, not the tag table."""
    matrix = catalogue_call_matrix(TAGS, "ciprofloxacin", ["A"])
    assert list(matrix.index) == ["A"]


def test_the_drug_and_effect_filters_pick_the_columns() -> None:
    """``E``'s call is meropenem's, so it is never a ciprofloxacin column whatever the direction filter."""
    matrix = catalogue_call_matrix(TAGS, "ciprofloxacin", ["D", "E"], effects=("r",))
    assert "gyrA:Gln467Arg" not in matrix.columns, "D's call is tagged i, not r"
    assert matrix.to_numpy().sum() == 0.0

    with_i = catalogue_call_matrix(TAGS, "ciprofloxacin", ["D"], effects=("r", "i"))
    assert with_i.loc["D", "gyrA:Gln467Arg"] == 1.0
    assert "gyrA:Thr83Ile" in with_i.columns, "E's MEM call stays out; only the drug filter removes it"


def test_the_default_direction_filter_is_all_three_tags() -> None:
    """The standard is r + i + s (David, 2026-12-11), so an intermediate determinant is a column by default.

    A fitted head does not need the directions separated — it learns each column's sign — and dropping the
    ``i`` determinants costs real signal: ampD loss is ceftazidime's, and ARDaP tags it ``CAZi``.
    """
    assert EFFECTS == ("r", "i", "s")
    matrix = catalogue_call_matrix(TAGS, "ciprofloxacin", ["A", "D"])
    assert matrix.loc["D", "gyrA:Gln467Arg"] == 1.0


def test_the_gene_filter_restricts_the_matrix() -> None:
    """Asking for gyrA must not quietly bring parC's column along."""
    matrix = catalogue_call_matrix(TAGS, "ciprofloxacin", ["A", "C"], genes=("gyrA",), effects=("r",))
    assert list(matrix.columns) == ["gyrA:Asp87Asn", "gyrA:Thr83Ile"]


def test_an_unknown_drug_is_refused() -> None:
    """A misspelt drug would otherwise return an empty matrix that reads as "no catalogue calls"."""
    with pytest.raises(KeyError, match="unknown drug"):
        catalogue_call_matrix(TAGS, "levofloxacin", ["A"])


def test_the_three_scopes_are_subsets_of_one_matrix() -> None:
    """One mutation, one gene's mutations, every call — not three different methods."""
    sets = feature_sets(["gyrA:Asp87Asn", "gyrA:Thr83Ile", "parC:Ser87Leu"])
    by_name = {(scope, name): cols for scope, name, cols in sets}
    assert by_name[("variant", "gyrA:Thr83Ile")] == ["gyrA:Thr83Ile"]
    assert by_name[("gene", "gyrA")] == ["gyrA:Asp87Asn", "gyrA:Thr83Ile"]
    assert by_name[("gene", "parC")] == ["parC:Ser87Leu"]
    assert len(by_name[("all", "all_calls")]) == 3
    assert [s for s, _, _ in sets][-1] == "all", "all comes last"


def _cohort() -> tuple[pd.DataFrame, dict[str, int], list[str], list[str]]:
    """30 train + 20 holdout. ``gyrA:Thr83Ile`` separates perfectly; ``parC:Ser87Leu`` is noise."""
    train_ids = [f"T{i:02d}" for i in range(30)]
    holdout_ids = [f"H{i:02d}" for i in range(20)]
    label_map = {s: int(i % 2 == 0) for i, s in enumerate(train_ids + holdout_ids)}
    rows = []
    for i, s in enumerate(train_ids + holdout_ids):
        if label_map[s] == 1:
            rows.append({"Sample": s, "gene": "gyrA", "variant": "Thr83Ile", "drug": "CIP", "effect": "r"})
        if i % 7 == 0:  # unrelated to the label
            rows.append({"Sample": s, "gene": "parC", "variant": "Ser87Leu", "drug": "CIP", "effect": "r"})
    matrix = catalogue_call_matrix(pd.DataFrame(rows), "ciprofloxacin", train_ids + holdout_ids)
    return matrix, label_map, train_ids, holdout_ids


def test_a_perfectly_separating_call_scores_one_on_the_holdout() -> None:
    """The pinned head on one binary column is monotone in it, so this is the indicator AUROC."""
    matrix, label_map, train_ids, holdout_ids = _cohort()
    sets = feature_sets(list(matrix.columns), scopes=("variant",))
    frame = score_feature_sets(matrix, label_map, train_ids, holdout_ids, sets, n_folds=3).set_index("feature_set")
    assert frame.loc["gyrA:Thr83Ile", "holdout_auroc"] == pytest.approx(1.0)
    assert frame.loc["gyrA:Thr83Ile", "oof_auroc"] == pytest.approx(1.0)
    assert frame.loc["parC:Ser87Leu", "holdout_auroc"] == pytest.approx(0.5, abs=0.2)


def test_the_holdout_number_is_scored_only_on_holdout_genomes() -> None:
    """Fit on train, score holdout once — the same contract as the per-node screen."""
    matrix, label_map, train_ids, holdout_ids = _cohort()
    sets = feature_sets(list(matrix.columns))
    frame = score_feature_sets(matrix, label_map, train_ids, holdout_ids, sets, n_folds=3)
    assert (frame["n_train"] == 30).all()
    assert (frame["n_holdout"] == 20).all()
    assert (frame["n_train"] + frame["n_holdout"] == 50).all(), "every genome is used, none is missing"


def test_carrier_counts_are_reported_so_a_rare_call_is_visible() -> None:
    """An AUROC from four carriers must never be read as if it came from four hundred."""
    matrix, label_map, train_ids, holdout_ids = _cohort()
    sets = feature_sets(list(matrix.columns), scopes=("variant",))
    frame = score_feature_sets(matrix, label_map, train_ids, holdout_ids, sets, n_folds=3).set_index("feature_set")
    assert frame.loc["gyrA:Thr83Ile", "n_carriers_train"] == 15
    assert frame.loc["gyrA:Thr83Ile", "n_carriers_holdout"] == 10
    assert frame.loc["parC:Ser87Leu", "n_carriers_train"] < 10


def test_every_scope_comes_out_of_one_run() -> None:
    """Three scopes, one table: the comparison is between feature sets and nothing else."""
    matrix, label_map, train_ids, holdout_ids = _cohort()
    frame = score_feature_sets(matrix, label_map, train_ids, holdout_ids,
                               feature_sets(list(matrix.columns)), n_folds=3)
    assert set(frame["scope"]) == {"variant", "gene", "all"}
    assert frame.loc[frame["scope"] == "all", "n_features"].iloc[0] == 2
    assert (frame["status"] == "ok").all()


ACQUIRED = pd.DataFrame([
    # ResFinder lists every acquired gene behind the drug in one field, with accessions, and no variant.
    {"Sample": "A", "gene": "aac(6')-Il (aac(6')-Il_U13880), rmtF (rmtF_JQ808129)", "variant": "",
     "drug": "AMK", "effect": "r", "source": "resfinder"},
    {"Sample": "B", "gene": "rmtF (rmtF_JQ808129)", "variant": "", "drug": "AMK", "effect": "r",
     "source": "resfinder"},
    {"Sample": "B", "gene": "fusA1", "variant": "Thr671Ile", "drug": "AMK", "effect": "r",
     "source": "catalogue"},
])


def test_an_acquired_gene_is_a_call_in_its_own_right() -> None:
    """A ResFinder gene has no variant: the call IS the gene, and dropping it would delete the mechanism.

    Aminoglycoside resistance in this cohort is mostly acquired, so a matrix built only from rows that
    carry a variant string scores near chance for amikacin and tobramycin while looking perfectly healthy.
    """
    matrix = catalogue_call_matrix(ACQUIRED, "amikacin", ["A", "B", "Z"])
    assert list(matrix.columns) == ["aac(6')-Il:present", "fusA1:Thr671Ile", "rmtF:present"]
    assert matrix.loc["A", "aac(6')-Il:present"] == 1.0
    assert matrix.loc["A", "rmtF:present"] == 1.0, "one field naming two genes is two calls, not one column"
    assert matrix.loc["B", "rmtF:present"] == 1.0, "the same gene in two genomes is ONE shared column"
    assert matrix.loc["B", "aac(6')-Il:present"] == 0.0
    assert matrix.loc["Z"].sum() == 0.0


def test_an_acquired_gene_and_its_variants_share_the_gene_scope() -> None:
    """``gene`` groups on the part before the separator, so an acquired gene is a one-column gene set."""
    matrix = catalogue_call_matrix(ACQUIRED, "amikacin", ["A", "B"])
    by_name = {name: cols for scope, name, cols in feature_sets(list(matrix.columns)) if scope == "gene"}
    assert by_name["rmtF"] == ["rmtF:present"]
    assert by_name["fusA1"] == ["fusA1:Thr671Ile"]
