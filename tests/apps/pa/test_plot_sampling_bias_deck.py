"""The deck's figures read AUROCs out of artifacts that hold each cell twice, and must not guess.

The second half pins the schematic. Its genomes are placed by hand; everything drawn over them is
computed, by the same functions that thinned the cohort. What is checked here is that it really is
the rule of record — a *mutual* 6-nearest graph, so no genome carries more than six edges; the
``prune`` rule, so the edges removed are exactly the discordant ones; CPM at γ 0.70 and one medoid
per cluster — and that the partition matches what
:func:`bacpredict.engine.splits.thin_population_by_cpm.thin` returns for the same genomes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa.plot_sampling_bias_deck import (
    AFTER_LABEL,
    BEFORE_LABEL,
    CARTOON_GAMMA,
    CARTOON_SIZES,
    CLUSTER_PAD,
    DRUGS,
    cartoon_graph,
    cartoon_world,
    cluster_pads,
    collate_shortcuts,
    collate_thinning,
    read_lookup,
)
from bacpredict.engine.splits.thin_population_by_cpm import thin


def _lookups(**overrides: float) -> pd.DataFrame:
    """Two rows per cell — as ``all_lookup_summary.csv`` holds them — agreeing on every metric."""
    rows = []
    for drug in DRUGS:
        for label, n_train, n_samples in (
            (BEFORE_LABEL.format(drug=drug), 4522, 1393),
            (AFTER_LABEL.format(drug=drug), 2429, 758),
        ):
            for baseline in ("nn", "st"):
                for _before_subset in ("", "758.0"):  # the only column the two runs differ in
                    rows.append({
                        "label": label, "baseline": baseline,
                        "auroc": overrides.get(baseline, 0.7), "n_samples": n_samples, "n_train": n_train,
                    })  # fmt: skip
    return pd.DataFrame(rows)


def _readout(n_samples: int = 1393) -> pd.DataFrame:
    return pd.DataFrame([
        {"drug": drug, "model": "unthinned", "scored_on": "full", "status": "ok",
         "auroc": 0.87, "n_samples": n_samples}
        for drug in DRUGS
    ])  # fmt: skip


def test_duplicated_rows_that_agree_give_one_value():
    cell = read_lookup(_lookups(), BEFORE_LABEL.format(drug="ciprofloxacin"), "nn")
    assert cell == {"auroc": 0.7, "n_samples": 1393, "n_train": 4522}


def test_duplicated_rows_that_disagree_are_refused():
    lookups = _lookups()
    lookups.loc[0, "auroc"] = 0.9
    with pytest.raises(ValueError, match="2 distinct metric rows"):
        read_lookup(lookups, BEFORE_LABEL.format(drug="ciprofloxacin"), "nn")


def test_a_missing_cell_is_refused_rather_than_drawn_empty():
    with pytest.raises(ValueError, match="0 distinct metric rows"):
        read_lookup(_lookups(), "i_tier1_amikacin", "nn")


def test_the_three_bars_must_be_the_same_genomes():
    """A model scored on a different cohort than the lookups is not a comparison, and is refused."""
    with pytest.raises(ValueError, match="different cohorts"):
        collate_shortcuts(_lookups(), _readout(n_samples=1200))


def test_the_shortcut_table_is_the_untouched_holdout():
    table = collate_shortcuts(_lookups(nn=0.70, st=0.73), _readout())
    assert list(table["drug"]) == list(DRUGS)
    assert table["n"].unique().tolist() == [1393]
    assert table["nn"].tolist() == [0.70] * len(DRUGS)


def test_the_thinning_table_pairs_the_untouched_and_thinned_cells():
    table = collate_thinning(_lookups())
    assert table["train_before"].tolist() == [4522] * len(DRUGS)
    assert table["train_after"].tolist() == [2429] * len(DRUGS)


#: The schematic is drawn at this x spread, and the graph depends on it, so the tests use it too.
SPREAD = 1.5494


def _graph(k: int = 6):
    world = cartoon_world(SPREAD)
    return world, cartoon_graph(world["xy"], world["call"], k)


def test_no_genome_carries_more_edges_than_k():
    """The graph is *mutual* k-nearest, which is the whole reason a degree cannot exceed k."""
    world, graph = _graph()
    assert len(world["xy"]) == sum(CARTOON_SIZES)
    assert graph["degree"].max() <= 6
    assert graph["degree"].min() >= 1
    # Mutual, not the union: both genomes must list the other, so the graph is well short of 6n/2.
    assert len(graph["mutual"]) < 3 * len(world["xy"])


def test_the_edges_removed_are_exactly_the_discordant_ones():
    """``prune`` is the rule of record: a neighbour whose call differs is dropped, and only that."""
    world, graph = _graph()
    call = world["call"]
    assert all(call[i] == call[j] for i, j in graph["kept"])
    assert all(call[i] != call[j] for i, j in graph["dropped"])
    assert sorted(graph["kept"] + graph["dropped"]) == sorted(graph["mutual"])
    assert graph["dropped"], "the layout must give the pruning step something to do"


def test_every_cluster_holds_one_call_and_gives_up_one_genome():
    """Clusters cannot straddle a phenotype, so keeping one genome each loses no call."""
    world, graph = _graph()
    call, labels, keep = world["call"], graph["labels"], graph["keep"]
    for c in np.unique(labels):
        assert len(np.unique(call[labels == c])) == 1
        assert keep[labels == c].sum() == 1
    assert keep.sum() == len(np.unique(labels)) < len(call)


def test_a_cluster_shape_never_reaches_another_cluster_s_genomes():
    """The last panel rings each cluster; two rings that touch would read as one cluster."""
    world, graph = _graph()
    xy, labels = world["xy"], graph["labels"]
    within = [(i, j) for i, j in graph["kept"] if labels[i] == labels[j]]
    pads = cluster_pads(xy, labels, within)
    assert set(pads) == {int(c) for c in np.unique(labels)}
    assert max(pads.values()) == pytest.approx(CLUSTER_PAD)
    for c, pad in pads.items():
        theirs = xy[labels != c]
        for i in np.flatnonzero(labels == c):
            assert np.linalg.norm(theirs - xy[i], axis=1).min() > pad


def test_the_schematic_is_the_partition_the_cohort_was_thinned_by():
    """The picture must be what :mod:`thin_population_by_cpm` does, not a lookalike."""
    world, graph = _graph()
    samples = [f"g{i}" for i in range(len(world["xy"]))]
    _, labels = thin(samples, graph["D"], world["call"], ["prune"], [6], [CARTOON_GAMMA])
    assert np.array_equal(labels[("prune", 6, CARTOON_GAMMA)], graph["labels"])


def test_the_schematic_is_the_same_world_every_time():
    first, second = cartoon_world(), cartoon_world()
    assert np.allclose(first["xy"], second["xy"])
    assert np.array_equal(first["call"], second["call"])
