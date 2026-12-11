"""Unit tests for the TB-Profiler -> ``Sample,group`` adapter.

The adapter is what keeps the original TB ``rpoB`` substitution reproducible now that the engine
takes a plain group table instead of a TB-Profiler parquet.
"""

from __future__ import annotations

import pandas as pd

from bacpredict.apps.pa.ardap_variant_groups import NO_VARIANT
from bacpredict.apps.tb.tbprofiler_variant_groups import samples_carrying, variant_groups

VARIANTS = pd.DataFrame({
    "Sample": ["A", "B", "B", "C"],
    "gene_name": ["rpoB", "rpoB", "rpoB", "katG"],
    "variant_id": ["rpoB@p.Ser450Leu", "rpoB@p.His445Tyr", "rpoB@p.Ser450Leu", "katG@p.Ser315Thr"],
})


def test_samples_carrying_filters_by_gene_and_variant() -> None:
    """Wild-type donor selection used to depend entirely on this; the TB runs still do."""
    assert samples_carrying(VARIANTS, "rpoB", None) == {"A", "B"}
    assert samples_carrying(VARIANTS, "rpoB", "rpoB@p.Ser450Leu") == {"A", "B"}
    assert samples_carrying(VARIANTS, "rpoB", "rpoB@p.His445Tyr") == {"B"}
    assert samples_carrying(VARIANTS, "gyrA", None) == set()


def test_the_group_table_reproduces_the_old_donor_selections() -> None:
    """``--donor-variant X`` becomes ``--donor group --donor-group X``, so the labels must match it.

    A single carrier keeps the TB-Profiler variant id verbatim, which is what the old flag took.
    """
    groups = variant_groups(VARIANTS, "rpoB", ["A", "B", "C", "Z"]).set_index("Sample")["group"]
    assert groups["A"] == "rpoB@p.Ser450Leu"
    assert groups["B"] == "rpoB@p.His445Tyr+rpoB@p.Ser450Leu", "sorted, joined — the same rule as PsA"
    assert groups["C"] == NO_VARIANT, "a katG carrier carries no rpoB variant"
    assert groups["Z"] == NO_VARIANT, "absent from the variant table entirely"


def test_the_universe_is_the_authority_on_which_genomes_exist() -> None:
    """A variant table holds only genomes with a variant; the ``none`` group comes from outside it."""
    groups = variant_groups(VARIANTS, "rpoB", ["Z"])
    assert list(groups["Sample"]) == ["Z"]
    assert int(groups["n_variants"].iloc[0]) == 0


def test_gene_matching_ignores_case() -> None:
    """A caller writing ``RPOB`` must not silently get an all-``none`` table."""
    groups = variant_groups(VARIANTS, "RPOB", ["A"]).set_index("Sample")["group"]
    assert groups["A"] == "rpoB@p.Ser450Leu"
