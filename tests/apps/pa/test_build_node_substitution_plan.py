"""The substitution plan: the nodes are chosen by a rule, and the task script can read the file."""

from __future__ import annotations

import pandas as pd
import pytest

from bacpredict.apps.pa.build_node_substitution_plan import (
    DONOR_MODES,
    PLAN_COLUMNS,
    build_plan,
    main,
    node_label,
    select_nodes,
)


def _ranking() -> pd.DataFrame:
    return pd.DataFrame({
        "node_id": [10, 20, 30, 40],
        "prevalence": [0.99, 0.98, 0.97, 0.10],
        "eval_auroc_cipro": [0.70, 0.90, 0.80, 0.95],
    })


def test_nodes_are_taken_by_score_not_by_file_order() -> None:
    """The control arm is drawn by the same rule as the determinant, or it is not a control."""
    chosen = select_nodes(_ranking(), "cipro", 3)
    assert list(chosen["node_id"]) == [40, 20, 30]
    assert list(chosen["rank"]) == [1, 2, 3]


def test_a_missing_auroc_column_is_refused_not_read_as_empty() -> None:
    """A drug name that does not match the ranking would otherwise plan an empty array."""
    with pytest.raises(ValueError, match="eval_auroc_wrongdrug"):
        select_nodes(_ranking(), "wrongdrug", 3)


def test_a_repeated_node_is_refused() -> None:
    """Two rows for one node would substitute it twice and rank it twice."""
    doubled = pd.concat([_ranking(), _ranking().head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="more than once"):
        select_nodes(doubled, "cipro", 3)


def test_the_label_keeps_the_node_id_and_drops_an_unusable_symbol() -> None:
    """The id is the identity; the symbol is a reading aid and goes in a filename."""
    assert node_label(785, "mtnA") == "node785_mtnA"
    assert node_label(2546, "locus 2546") == "node2546", "a placeholder display name is not a symbol"
    assert node_label(708, None) == "node708"
    assert node_label(1762, "gyrA/parC") == "node1762_gyrAparC", "no separator survives into a filename"


def test_every_node_gets_the_donor_pool_and_tasks_number_from_zero() -> None:
    """task_id indexes a SLURM array directly, so an off-by-one here silently drops a node."""
    plan = build_plan(select_nodes(_ranking(), "cipro", 3), ["nodewt"], {40: "gyrA"})
    assert list(plan["task_id"]) == [0, 1, 2]
    assert list(plan.columns[: len(PLAN_COLUMNS)]) == list(PLAN_COLUMNS), "positional read in bash"
    assert plan.loc[plan["node_id"] == 40, "label"].eq("node40_gyrA").all()


def test_the_wild_type_is_the_susceptible_consensus_over_the_nuna_node() -> None:
    """Nuna says which gene; susceptible genomes say which of its copies are wild type.

    Taking the mean over *every* carrier instead would dilute the consensus with the very alleles
    the substitution removes. Taking it over resistant carriers would differ by lineage as well as
    by a determinant, and no such mode exists — pinned here because it is a deliberate absence.
    """
    assert DONOR_MODES == {"nodewt": "susceptible"}
    assert "resistant" not in DONOR_MODES.values()
    assert "all" not in DONOR_MODES.values(), "a consensus over every carrier is not a wild type"


def test_an_unknown_donor_pool_is_refused() -> None:
    """A typo would otherwise reach sbatch and fail only once the job had started."""
    with pytest.raises(ValueError, match="unknown donor pools"):
        build_plan(select_nodes(_ranking(), "cipro", 2), ["nodewt", "smean"], {})


def test_the_written_plan_is_readable_the_way_the_task_script_reads_it(tmp_path) -> None:
    """bash splits on commas with no quoting, so the first six fields must be comma-free."""
    ranking = tmp_path / "per_node_lr_cipro.csv"
    _ranking().to_csv(ranking, index=False)
    labels = tmp_path / "labels.csv"
    pd.DataFrame({"node_id": [40, 20], "display_name": ["gyrA", "mtnA"]}).to_csv(labels, index=False)
    out = tmp_path / "plan.csv"
    main(["--ranking", str(ranking), "--drug", "cipro", "--top-n", "2",
          "--labels", str(labels), "--out", str(out)])

    lines = out.read_text().splitlines()
    assert lines[0].split(",")[: len(PLAN_COLUMNS)] == list(PLAN_COLUMNS)
    for line in lines[1:]:
        task_id, node_id, label, donor, donor_group, mode = line.split(",")[: len(PLAN_COLUMNS)]
        assert task_id.isdigit() and node_id.isdigit()
        assert donor in set(DONOR_MODES.values()) and mode in DONOR_MODES
        assert donor_group == "", "the wild-type pool names no catalogue group"
        assert "/" not in label and " " not in label
    assert (tmp_path / "plan_manifest.json").exists()
