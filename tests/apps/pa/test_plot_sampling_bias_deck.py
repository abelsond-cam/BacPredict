"""The deck's figures read AUROCs out of artifacts that hold each cell twice, and must not guess.

The second half pins the schematic. Its genomes are placed by hand, but the neighbour graph over
them is not: the picture draws a real 6-nearest-neighbour graph and says so in its title, so what
is checked here is that the claim holds — six nearest is a genome's own clone, the edges that are
cut are exactly the ones whose calls disagree, and one genome survives per cluster.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa.plot_sampling_bias_deck import (
    AFTER_LABEL,
    BEFORE_LABEL,
    CARTOON_GROUPS,
    DRUGS,
    cartoon_world,
    collate_shortcuts,
    collate_thinning,
    knn_edges,
    read_lookup,
)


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


def test_the_schematic_splits_a_mixed_group_and_keeps_one_per_cluster():
    world = cartoon_world()
    group, cluster, call = world["group"], world["cluster"], world["call"]
    assert len(world["xy"]) == sum(g[2] for g in CARTOON_GROUPS)
    # Pruning the discordant edges splits exactly the groups that hold both calls.
    split = {int(g) for g in np.unique(group) if len(np.unique(cluster[group == g])) > 1}
    assert split == {gid for gid, spec in enumerate(CARTOON_GROUPS) if spec[4]}
    assert len(np.unique(cluster)) == len(np.unique(group)) + len(split)
    # Every surviving cluster is one call, which is what makes "one per cluster" lose no phenotype.
    for c in np.unique(cluster):
        assert len(np.unique(call[cluster == c])) == 1


def test_the_schematic_draws_the_six_nearest_it_claims_to():
    """Panel 2 says every genome is joined to its six nearest; the drawing must earn that."""
    world = cartoon_world(1.549)
    xy, group = world["xy"], world["group"]
    edges = knn_edges(xy, 6)
    degree = np.zeros(len(xy), dtype=int)
    for i, j in edges:
        degree[i] += 1
        degree[j] += 1
    # The union of each genome's six nearest: nobody can have fewer, and the graph is not a tree.
    assert degree.min() >= 6
    assert len(edges) > 3 * len(xy)

    # A group of seven is the point of the layout: six nearest is then the genome's own clone, as
    # it is at 9,017 genomes. Only the group of six — there so a bridge survives for CPM to cut —
    # and the genome on its own reach outside.
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    reaching_out = set()
    for gid in np.unique(group):
        members = set(np.flatnonzero(group == gid).tolist())
        for i in members:
            if not {int(j) for j in np.argsort(d[i])[:6]} <= members:
                reaching_out.add(int(gid))
    small = {gid for gid, spec in enumerate(CARTOON_GROUPS) if spec[2] < 7}
    assert small <= reaching_out
    assert all(CARTOON_GROUPS[gid][2] < 7 or CARTOON_GROUPS[gid][4] for gid in reaching_out)


def test_the_schematic_cuts_every_discordant_edge_and_frees_the_genomes_that_disagree():
    """The three genomes whose call differs from their neighbours must end up on their own."""
    world = cartoon_world(1.549)
    xy, call, cluster = world["xy"], world["call"], world["cluster"]
    edges = knn_edges(xy, 6)
    kept = [(i, j) for i, j in edges if call[i] == call[j]]
    assert len(kept) < len(edges)
    assert all(call[i] == call[j] for i, j in kept)

    # Whatever survives the cut, no component of it holds both calls — so no cluster can, and
    # dropping all but one genome of a cluster cannot drop a phenotype.
    reached = {i: {i} for i in range(len(xy))}
    for _ in range(len(xy)):
        for i, j in kept:
            merged = reached[i] | reached[j]
            for m in merged:
                reached[m] = merged
    for component in {frozenset(v) for v in reached.values()}:
        assert len({int(call[i]) for i in component}) == 1

    # Each genome that disagrees with its clone is alone in its own cluster.
    singletons = {int(c) for c in np.unique(cluster) if (cluster == c).sum() == 1}
    assert len(singletons) == sum(spec[4] for spec in CARTOON_GROUPS) + 1


def test_the_schematic_is_the_same_world_every_time():
    first, second = cartoon_world(), cartoon_world()
    assert np.allclose(first["xy"], second["xy"])
    assert np.array_equal(first["call"], second["call"])
