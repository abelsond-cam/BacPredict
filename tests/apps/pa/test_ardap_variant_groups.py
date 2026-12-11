"""Unit tests for the ARDaP -> ``Sample,group`` adapter: two pools, and only two."""

from __future__ import annotations

import pandas as pd
import pytest

from bacpredict.apps.pa.ardap_variant_groups import (
    HIT,
    NO_VARIANT,
    read_universe,
    variant_groups,
)

TAGS = pd.DataFrame([
    # A: one gyrA variant, r, for CIP
    {"Sample": "A", "gene": "gyrA", "locus": "PA3168", "variant": "Thr83Ile", "drug": "CIP", "effect": "r"},
    # B: two gyrA variants -> one hit genome, two names in the descriptive column
    {"Sample": "B", "gene": "gyrA", "locus": "PA3168", "variant": "Thr83Ile", "drug": "CIP", "effect": "r"},
    {"Sample": "B", "gene": "gyrA", "locus": "PA3168", "variant": "Asp87Asn", "drug": "CIP", "effect": "r"},
    # C: a gyrA variant, but tagged intermediate
    {"Sample": "C", "gene": "gyrA", "locus": "PA3168", "variant": "Gln467Arg", "drug": "CIP", "effect": "i"},
    # D: a gyrA variant for a different drug
    {"Sample": "D", "gene": "gyrA", "locus": "PA3168", "variant": "Thr83Ile", "drug": "MEM", "effect": "r"},
    # E: a different gene
    {"Sample": "E", "gene": "parC", "locus": "PA4964", "variant": "Ser87Leu", "drug": "CIP", "effect": "r"},
])


def test_there_are_two_pools_and_only_two() -> None:
    """Every genome is either a hit or a no-hit; a combination is still one hit genome."""
    frame = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["A", "B", "E", "Z"]).set_index("Sample")
    assert set(frame["group"]) == {HIT, NO_VARIANT}
    assert frame.loc["A", "group"] == HIT
    assert frame.loc["B", "group"] == HIT, "two variants is one hit genome, not a third pool"
    assert frame.loc["E", "group"] == NO_VARIANT, "a parC carrier carries no gyrA variant"
    assert frame.loc["Z", "group"] == NO_VARIANT


def test_the_variant_detail_survives_as_a_description_not_a_pool() -> None:
    """Per-variant signal belongs in design-matrix columns, but the names must not be lost."""
    frame = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["A", "B", "Z"]).set_index("Sample")
    assert frame.loc["A", "variants"] == "Thr83Ile"
    assert frame.loc["B", "variants"] == "Asp87Asn+Thr83Ile", "alphabetical, not table order"
    assert frame.loc["B", "n_variants"] == 2
    assert frame.loc["Z", "variants"] == "", "a no-hit genome names no variant"


def test_untagged_natural_variation_is_a_no_hit_not_a_pool_of_its_own() -> None:
    """No tag is a no hit. ARDaP's natural_variation never reaches the tag table, so it reads none.

    This is the whole point of the two-pool design: the adapter has no third category to put an
    off-catalogue change into, and cannot invent one.
    """
    frame = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["Z"]).set_index("Sample")
    assert frame.loc["Z", "group"] == NO_VARIANT
    assert frame.loc["Z", "n_variants"] == 0


def test_the_universe_is_what_fills_the_none_pool() -> None:
    """The tag table holds only genomes with some hit; reading it alone shrinks ``none`` silently."""
    frame = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["A", "E", "Z"])
    assert list(frame["Sample"]) == ["A", "E", "Z"], "every universe genome gets a row, in order"


def test_a_genome_outside_the_universe_is_dropped() -> None:
    """The universe is the authority on which genomes exist, not the tag table."""
    frame = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["A"])
    assert list(frame["Sample"]) == ["A"]


def test_the_drug_filter_uses_the_catalogue_abbreviation() -> None:
    """``D``'s gyrA Thr83Ile is tagged for meropenem; under ciprofloxacin it must not count."""
    cip = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["D"]).set_index("Sample")
    assert cip.loc["D", "group"] == NO_VARIANT
    mem = variant_groups(TAGS, "gyrA", "meropenem", ["D"]).set_index("Sample")
    assert mem.loc["D", "group"] == HIT
    assert mem.loc["D", "variants"] == "Thr83Ile"


def test_the_effect_filter_moves_the_boundary() -> None:
    """``--effect`` is a choice: r alone drops ARDaP's intermediate tags, and that must be visible."""
    only_r = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["C"]).set_index("Sample")
    assert only_r.loc["C", "group"] == NO_VARIANT
    with_i = variant_groups(TAGS, "gyrA", "ciprofloxacin", ["C"], effects=("r", "i")).set_index("Sample")
    assert with_i.loc["C", "group"] == HIT
    assert with_i.loc["C", "variants"] == "Gln467Arg"


def test_gene_matching_ignores_case() -> None:
    """ARDaP writes ``gyrA``; a caller writing ``GYRA`` must not silently get an all-none table."""
    frame = variant_groups(TAGS, "GYRA", "ciprofloxacin", ["A"]).set_index("Sample")
    assert frame.loc["A", "group"] == HIT


def test_an_unknown_drug_is_refused() -> None:
    """A misspelt drug would otherwise filter everything out and report every genome as ``none``."""
    with pytest.raises(KeyError, match="unknown drug"):
        variant_groups(TAGS, "gyrA", "levofloxacin", ["A"])


def test_read_universe_preserves_order_and_deduplicates(tmp_path) -> None:
    """Row order is the output's order, and a duplicated accession must not get two rows."""
    path = tmp_path / "universe.csv"
    pd.DataFrame({"Sample": ["B", "A", "B"], "split": ["train", "holdout", "train"]}).to_csv(path, index=False)
    assert read_universe(path) == ["B", "A"]
