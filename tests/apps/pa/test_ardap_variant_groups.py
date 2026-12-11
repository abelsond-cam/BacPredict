"""Unit tests for the ARDaP -> ``Sample,group`` adapter."""

from __future__ import annotations

import pandas as pd
import pytest

from bacpredict.apps.pa.ardap_variant_groups import (
    NO_VARIANT,
    read_universe,
    untagged_variants,
    variant_groups,
)

TAGS = pd.DataFrame([
    # A: one gyrA variant, r, for CIP
    {"Sample": "A", "gene": "gyrA", "locus": "PA3168", "variant": "Thr83Ile", "drug": "CIP", "effect": "r"},
    # B: two gyrA variants -> a combination label
    {"Sample": "B", "gene": "gyrA", "locus": "PA3168", "variant": "Thr83Ile", "drug": "CIP", "effect": "r"},
    {"Sample": "B", "gene": "gyrA", "locus": "PA3168", "variant": "Asp87Asn", "drug": "CIP", "effect": "r"},
    # C: a gyrA variant, but tagged intermediate
    {"Sample": "C", "gene": "gyrA", "locus": "PA3168", "variant": "Gln467Arg", "drug": "CIP", "effect": "i"},
    # D: a gyrA variant for a different drug
    {"Sample": "D", "gene": "gyrA", "locus": "PA3168", "variant": "Thr83Ile", "drug": "MEM", "effect": "r"},
    # E: a different gene
    {"Sample": "E", "gene": "parC", "locus": "PA4964", "variant": "Ser87Leu", "drug": "CIP", "effect": "r"},
])


def test_a_combination_label_is_sorted_and_joined() -> None:
    """A label that reorders between runs is useless as a join key, so the order is fixed."""
    groups = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["A", "B"]).set_index("Sample")["group"]
    assert groups["A"] == "Thr83Ile"
    assert groups["B"] == "Asp87Asn+Thr83Ile", "alphabetical, not table order"


def test_the_universe_is_what_fills_the_none_group() -> None:
    """The tag table holds only genomes with some hit; reading it alone shrinks ``none`` silently.

    ``Z`` appears nowhere in the tags. It must still get a row, and that row must be ``none``.
    """
    groups = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["A", "E", "Z"]).set_index("Sample")["group"]
    assert list(groups.index) == ["A", "E", "Z"], "every universe genome gets a row, in order"
    assert groups["E"] == NO_VARIANT, "a parC carrier carries no gyrA variant"
    assert groups["Z"] == NO_VARIANT


def test_a_genome_outside_the_universe_is_dropped() -> None:
    """The universe is the authority on which genomes exist, not the tag table."""
    groups = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["A"])
    assert list(groups["Sample"]) == ["A"]


def test_the_drug_filter_uses_the_catalogue_abbreviation() -> None:
    """``D``'s gyrA Thr83Ile is tagged for meropenem; under ciprofloxacin it must not count."""
    groups = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["D"]).set_index("Sample")["group"]
    assert groups["D"] == NO_VARIANT
    groups = variant_groups(TAGS, "gyrA", "meropenem", ["D"]).set_index("Sample")["group"]
    assert groups["D"] == "Thr83Ile"


def test_the_effect_filter_moves_the_boundary() -> None:
    """``--effect`` is a choice: r alone drops ARDaP's intermediate tags, and that must be visible."""
    only_r = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["C"]).set_index("Sample")["group"]
    assert only_r["C"] == NO_VARIANT
    with_i = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["C"], effects=("r", "i")).set_index("Sample")["group"]
    assert with_i["C"] == "Gln467Arg"


def test_gene_matching_ignores_case() -> None:
    """ARDaP writes ``gyrA``; a caller writing ``GYRA`` must not silently get an empty table."""
    groups = variant_groups(TAGS, "GYRA", "ciprofloxacin", ["A"]).set_index("Sample")["group"]
    assert groups["A"] == "Thr83Ile"


def test_an_unknown_drug_is_refused() -> None:
    """A misspelt drug would otherwise filter everything out and report every genome as ``none``."""
    with pytest.raises(KeyError, match="unknown drug"):
        variant_groups(TAGS, "gyrA", "levofloxacin", ["A"])


def test_untagged_variation_is_labelled_not_hidden_in_none(tmp_path) -> None:
    """ARDaP calls an off-catalogue change ``natural_variation`` and keeps it out of the tags.

    Reading that as absence would put a genome whose gyrA is *not* wild-type into the wild-type
    donor pool. The prefix makes it a group of its own instead.
    """
    hits = pd.DataFrame([
        {"Sample": "Z", "gene": "gyrA", "locus": "PA3168", "variant": "Asp87Gly", "natural_variation": True},
        {"Sample": "Y", "gene": "gyrA", "locus": "PA3168", "variant": "Thr83Ile", "natural_variation": False},
        {"Sample": "Z", "gene": "ampC", "locus": "PA4110", "variant": "Gly27Asp", "natural_variation": True},
    ])
    path = tmp_path / "hits.parquet"
    hits.to_parquet(path)

    untagged = untagged_variants(path, "gyrA")
    assert list(untagged["Sample"]) == ["Z"], "only the untagged gyrA row"

    groups = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["A", "Z"], untagged=untagged).set_index("Sample")
    assert groups.loc["Z", "group"] == "untagged:Asp87Gly"
    assert groups.loc["Z", "n_variants"] == 1
    assert groups.loc["A", "group"] == "Thr83Ile", "a tagged genome is unaffected"


def test_read_universe_preserves_order_and_deduplicates(tmp_path) -> None:
    """Row order is the output's order, and a duplicated accession must not get two rows."""
    path = tmp_path / "universe.csv"
    pd.DataFrame({"Sample": ["B", "A", "B"], "split": ["train", "holdout", "train"]}).to_csv(path, index=False)
    assert read_universe(path) == ["B", "A"]


def test_read_universe_refuses_a_table_without_the_column(tmp_path) -> None:
    """A missing sample column would otherwise raise far downstream, or read as an empty universe."""
    path = tmp_path / "bad.csv"
    pd.DataFrame({"genome": ["A"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="no 'Sample' column"):
        read_universe(path)
