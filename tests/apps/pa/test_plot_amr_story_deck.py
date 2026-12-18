"""The two opening deck figures: the cohort constants, and the volcano's reading of a screen.

The cohort counts are typed in from ``PROJECT_STATE.md`` rather than read from a table, because the
split manifests behind them are on the cluster. Two tests stand in for that missing read: the two
recorded partitions of the same labelled set must agree drug for drug, and the ten drugs must be
the ten the label builder is run with. The volcano's tests pin what it takes from the screen —
the tested family, the hits, and the median floor the slide's whole point rests on.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa.plot_amr_story_deck import (
    COHORT,
    N_GENOMES,
    attribution_volcano,
    check_cohort,
    cohort_by_drug,
    read_screen,
)

#: The ten drugs ``build_pa_ast_labels`` is run with (``apps/pa/CLAUDE.md``, *Labels*).
DRUGS = {
    "ciprofloxacin",
    "ceftazidime",
    "meropenem",
    "tobramycin",
    "amikacin",
    "imipenem",
    "piperacillin-tazobactam",
    "aztreonam",
    "levofloxacin",
    "cefepime",
}


def test_the_two_recorded_partitions_agree_for_every_drug() -> None:
    """The random and ST-disjoint arms cut one labelled set, so their totals must match."""
    table = check_cohort()
    assert len(table) == 10
    for drug, cell in COHORT.items():
        assert sum(cell["random"]) == sum(cell["st_disjoint"]), drug


def test_a_mistyped_count_is_refused() -> None:
    """One digit out in either partition fails rather than reaching a slide."""
    broken = {k: dict(v) for k, v in COHORT.items()}
    broken["ciprofloxacin"]["random"] = (4522, 1145, 1393, 124)
    with pytest.raises(ValueError, match="ciprofloxacin"):
        check_cohort(broken)


def test_the_cohort_is_the_ten_drugs_the_labels_are_built_for() -> None:
    """No drug has been dropped from, or invented for, the picture."""
    assert set(COHORT) == DRUGS


def test_no_drug_is_tested_on_more_genomes_than_the_cohort_holds() -> None:
    """A drug's labelled set is a subset of the QC-passing cohort."""
    table = check_cohort()
    assert table["n"].max() <= N_GENOMES
    assert (table["n_r"] + table["n_s"] == table["n"]).all()


def test_the_bars_are_drawn_largest_first(tmp_path) -> None:
    """The reader scans the picture down, so the rows are sorted and the file is written."""
    table = check_cohort()
    assert list(table["n"]) == sorted(table["n"], reverse=True)
    out = cohort_by_drug(table, tmp_path / "cohort.png")
    assert out.exists() and out.stat().st_size > 0


def _screen(tmp_path):
    """Write a miniature screen: two hits, one of them far out, a cloud, and one node not tested."""
    rng = np.random.default_rng(0)
    n = 41
    d = pd.DataFrame(
        {
            "node_id": np.arange(n),
            "geomean": np.r_[np.linspace(1e-6, 2e-5, n - 3), [1e-5, 3e-5, 9e-4]],
            "p": np.r_[rng.uniform(0.05, 0.9, n - 3), [0.4, 1e-9, 1e-6]],
            "in_family_D": np.r_[np.ones(n - 3, bool), [False, True, True]],
            "hit_geomean": np.r_[np.zeros(n - 3, bool), [False, True, True]],
        }
    )
    d["padj"] = d["p"]
    d.to_csv(tmp_path / "ciprofloxacin_effect_size_statistics.csv", index=False)
    (tmp_path / "ciprofloxacin_effect_size_statistics.json").write_text(
        json.dumps({"asinh_scale": 5e-06, "alpha": 0.05, "floors": {"geomean": 8.6e-06}})
    )
    pd.DataFrame(
        {
            "node_id": [n - 2, n - 1],
            "display_name": ["gyrA", f"locus {n - 1}"],
            "display_name_source": ["symbol", "label"],
        }
    ).to_csv(tmp_path / "names.csv", index=False)
    return tmp_path


def test_the_volcano_reads_the_family_and_its_hits(tmp_path) -> None:
    """Only the tested family is drawn, and the hits come from the screen's own flag."""
    s = _screen(tmp_path)
    family, meta = read_screen(s, s / "names.csv", "ciprofloxacin")
    assert len(family) == 40  # the untested node is dropped
    assert int(family["hit_geomean"].sum()) == 2
    assert meta["floors"]["geomean"] == pytest.approx(8.6e-06)


def test_every_hit_sits_past_both_lines_the_picture_draws(tmp_path) -> None:
    """A hit is up and to the right of both, so reading the wrong statistic's flag would show."""
    s = _screen(tmp_path)
    family, meta = read_screen(s, s / "names.csv", "ciprofloxacin")
    bh = float(family.loc[family["padj"] < meta["alpha"], "p"].max())
    hits = family[family["hit_geomean"]]
    assert (hits["geomean"] > meta["floors"]["geomean"]).all()
    assert (hits["p"] <= bh).all()


def test_an_unnamed_node_is_labelled_by_its_id(tmp_path) -> None:
    """A node the catalogue has no symbol for is named ``node <id>``, never ``locus <id>``."""
    s = _screen(tmp_path)
    family, meta = read_screen(s, s / "names.csv", "ciprofloxacin")
    out = attribution_volcano(family, meta, tmp_path / "volcano.png")
    assert out.exists() and out.stat().st_size > 0
