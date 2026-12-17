"""Tests for the joint group lasso: the standardisation, the products with the data, the path, the optimum.

The solver is held against three things it does not share code with: scikit-learn's ``StandardScaler`` on
the zero-imputed matrix (what a gene's features are), a dense matrix product (what a gradient is), and
skglm's dense group prox-Newton (what the optimum is). The end-to-end test runs on a real block store
written through the real sweep.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("skglm")
torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")

from scipy.special import expit  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from tests.engine.segment_amr_lr.test_write_per_node_cross_fit_scores import (  # noqa: E402
    ACCESSORY_NODE,
    DRUG,
    NOISE_NODE,
    SIGNAL_NODE,
    _build_cohort,
)

from bacpredict.engine.segment_amr_lr import fit_joint_group_lasso as joint  # noqa: E402
from bacpredict.engine.segment_amr_lr import write_node_block_store as blocks  # noqa: E402
from bacpredict.engine.segment_amr_lr.paired_arm_bootstrap import load_arm_scores  # noqa: E402

N, GROUPS, DIM = 300, 12, 5
PLANTED = (0, 3)  # the genes the labels are drawn from; gene 3 is carried by a third of the genomes


def _problem(seed: int = 0) -> dict:
    """Dense embeddings with genes missing from some genomes, labels from two genes, and the blocks of both."""
    rng = np.random.default_rng(seed)
    prevalence = np.array([1.0, 1.0, 0.6, 0.35, 0.9, 0.2, 1.0, 0.5, 0.8, 0.15, 1.0, 0.7])
    present = rng.random((N, GROUPS)) < prevalence
    x = (rng.normal(size=(N, GROUPS, DIM)) + rng.normal(size=(1, GROUPS, DIM)) * 3.0).astype(np.float32)
    x[:, 1, 2] = 0.75  # a dimension that never varies in a gene every genome carries
    x[~present] = 0.0
    signal = 1.5 * (x[:, 0, 0] - x[:, 0, 0].mean()) + 2.0 * present[:, 3] * (x[:, 3, 1] - x[present[:, 3], 3, 1].mean())
    y = (rng.random(N) < expit(signal)).astype(np.float32)
    col, row = np.nonzero(present.T)  # node-major: all of gene 0's carriers, then gene 1's, ...
    data = joint.train_data_from_blocks(torch.from_numpy(x[row, col]), torch.from_numpy(row), torch.from_numpy(col),
                                        GROUPS, torch.from_numpy(y))
    return {"x": x, "present": present, "y": y, "data": data}


def _scaled(problem: dict) -> np.ndarray:
    """Each gene's zero-imputed matrix through scikit-learn's scaler, ``[N, GROUPS, DIM]``."""
    return np.stack([StandardScaler().fit_transform(problem["x"][:, g]) for g in range(GROUPS)], axis=1)


def test_the_standardisation_is_the_scalers_on_the_zero_imputed_matrix():
    problem = _problem()
    for g in range(GROUPS):
        scaler = StandardScaler().fit(problem["x"][:, g])
        np.testing.assert_allclose(problem["data"].mean[g].numpy(), scaler.mean_, rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(problem["data"].scale[g].numpy(), scaler.scale_, rtol=1e-5)
    assert problem["data"].scale[1, 2] == 1.0, "a dimension that never varies is left unscaled, as the scaler does"


def test_a_genes_dense_matrix_is_the_scalers_transform_absent_genomes_included():
    problem = _problem()
    dense = joint.dense_groups(problem["data"], np.arange(GROUPS), group_chunk=5).numpy()
    np.testing.assert_allclose(dense, _scaled(problem), atol=2e-5)
    some = joint.dense_groups(problem["data"], np.array([3, 9])).numpy()
    np.testing.assert_allclose(some, _scaled(problem)[:, [3, 9]], atol=2e-5)
    assert np.abs(some[~problem["present"][:, 3], 0]).max() > 0, "an absent genome is a constant row, not zeros"


def test_the_gradient_taken_from_the_blocks_is_the_dense_gradient():
    problem = _problem()
    rng = np.random.default_rng(1)
    residual = torch.from_numpy(rng.normal(size=N).astype(np.float32))
    want = np.einsum("ngd,n->gd", _scaled(problem).astype(np.float64), residual.double().numpy()) / N
    np.testing.assert_allclose(joint.group_gradient(problem["data"], residual).numpy(), want, atol=1e-6)


def test_the_path_starts_with_every_gene_zero_and_one_gene_enters_just_below():
    problem = _problem()
    _points, summary = joint.fit_path(problem["data"], lambdas=np.array([1.0]))
    lam_max = summary["lam_max"]
    prior = problem["y"].mean()
    want = np.linalg.norm(np.einsum("ngd,n->gd", _scaled(problem), prior - problem["y"]) / N, axis=1).max()
    assert lam_max == pytest.approx(want, rel=1e-5), "the largest gene gradient norm at the intercept-only fit"
    top, below = joint.fit_path(problem["data"], lambdas=np.array([lam_max, lam_max * 0.97]))[0]
    assert len(top["cols"]) == 0 and top["intercept"] == pytest.approx(np.log(prior / (1 - prior)), abs=1e-6)
    assert len(below["cols"]) == 1 and below["cols"][0] in PLANTED
    assert list(joint.lambda_path(2.0, values_per_decade=4, decades=1.0)) == pytest.approx(
        [2.0, 2.0 * 10 ** -0.25, 2.0 * 10 ** -0.5, 2.0 * 10 ** -0.75, 0.2])


def test_every_point_of_the_path_meets_the_optimality_conditions_of_the_whole_problem():
    problem = _problem()
    points, summary = joint.fit_path(problem["data"], values_per_decade=4, decades=1.5)
    assert summary["stopped_because"] == "the path ran whole" and len(points) == 7
    assert all(p["converged"] and p["optimality_violation"] <= joint.TOLERANCE for p in points)
    kept = [len(p["cols"]) for p in points]
    assert kept[0] == 0 and kept[-1] > kept[1] >= 1, "genes enter as the penalty weakens"
    first_kept = next(p["cols"] for p in points if len(p["cols"]))
    assert first_kept[0] == PLANTED[0] and set(points[-1]["cols"]) >= set(PLANTED)
    # The check is not vacuous: the same blocks at a tenth of the penalty breach it badly.
    data, p = problem["data"], points[3]
    full = torch.zeros((GROUPS, DIM), dtype=torch.float64)
    full[torch.from_numpy(p["cols"])] = torch.from_numpy(p["beta"]).double()
    x = joint.dense_groups(data, p["cols"]).reshape(N, -1)
    residual = torch.sigmoid(x @ torch.from_numpy(p["beta"]).reshape(-1) + p["intercept"]) - data.y
    gradient = joint.group_gradient(data, residual)
    assert joint.breach_of_optimality(gradient, float(residual.mean()), full, p["lam"]) <= joint.TOLERANCE
    assert joint.breach_of_optimality(gradient, float(residual.mean()), full, p["lam"] / 10) > 1.0


def test_the_optimum_is_the_one_skglms_dense_solver_finds():
    problem = _problem()
    lam_max = joint.fit_path(problem["data"], lambdas=np.array([1.0]))[1]["lam_max"]
    lambdas = lam_max * np.array([0.6, 0.3, 0.1])
    points, _summary = joint.fit_path(problem["data"], lambdas=lambdas, tol=1e-5)
    for point in points:
        ref = joint.reference_fit(problem["data"], point["lam"])
        mine = np.zeros((GROUPS, DIM))
        mine[point["cols"]] = point["beta"]
        assert set(ref["cols"]) == set(point["cols"]), "the same genes kept"
        np.testing.assert_allclose(mine, ref["beta"], atol=2e-4 * np.abs(ref["beta"]).max() + 1e-5)
        assert point["intercept"] == pytest.approx(ref["intercept"], abs=1e-4)


def test_a_working_set_grown_one_gene_at_a_time_reaches_the_same_optimum():
    problem = _problem()
    lam_max = joint.fit_path(problem["data"], lambdas=np.array([1.0]))[1]["lam_max"]
    lambdas = np.array([lam_max * 0.2])  # one cold jump, so several genes must be found at once
    whole = joint.fit_path(problem["data"], lambdas=lambdas, tol=1e-5)[0][0]
    slow = joint.fit_path(problem["data"], lambdas=lambdas, tol=1e-5, max_added_per_round=1)[0][0]
    assert slow["n_rounds"] > whole["n_rounds"] and len(whole["cols"]) >= 3
    assert list(slow["cols"]) == list(whole["cols"])
    np.testing.assert_allclose(slow["beta"], whole["beta"], atol=2e-4)


def test_the_path_stops_and_says_so_before_a_working_set_larger_than_allowed():
    problem = _problem()
    points, summary = joint.fit_path(problem["data"], values_per_decade=4, decades=2.0, max_working_groups=3)
    assert "working set of more than 3 genes" in summary["stopped_because"]
    assert 1 <= len(points) < 9 and all(len(p["cols"]) <= 3 for p in points)


def test_a_path_can_be_ended_by_its_caller():
    problem = _problem()
    points, summary = joint.fit_path(problem["data"], values_per_decade=4, decades=2.0,
                                     on_point=lambda p: len(p["cols"]) < 2)
    assert len(points[-1]["cols"]) >= 2 and all(len(p["cols"]) < 2 for p in points[:-1])
    assert "without a new best" in summary["stopped_because"]


# ---------------------------------------------------------------------------------------------------
# end to end, on a block store written through the real sweep
# ---------------------------------------------------------------------------------------------------
def _store(tmp_path: Path) -> tuple[dict, Path]:
    cohort = _build_cohort(tmp_path)
    blocks.run(split_table=cohort["split_table"], nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"],
               out_dir=tmp_path / "store", drug=DRUG, min_prevalence=0.10, segment_batch_size=2)
    return cohort, blocks.store_dir(tmp_path / "store", DRUG)


def test_one_arm_end_to_end_and_its_scores_are_the_coefficients_applied_to_the_vectors(tmp_path: Path):
    cohort, store_path = _store(tmp_path)
    out = tmp_path / "out"
    result = joint.run(block_store=store_path, split_table=cohort["split_table"], out_dir=out, drug=DRUG,
                       arm="joint_all", all_nodes=True, report_nodes=[SIGNAL_NODE], values_per_decade=4,
                       decades=1.5, stop_after_decades=None, reference_points=2, device="cpu")
    assert set(result["readout"]) == {"holdout", "holdout_st"} and (result["n_nodes"] == 3).all()
    assert (result["penalty"] == "group_lasso").all() and result["converged"].all()
    assert (result["optimality_violation"] <= joint.TOLERANCE).all()
    assert float(result.loc[result["readout"] == "holdout", "auroc"].iloc[0]) > 0.9, "the signal node is found"

    path = pd.read_csv(out / f"joint_all_joint_group_lasso_path_{DRUG}.csv")
    assert len(path) == 7 and path["n_genes_kept"].iloc[0] == 0 and path["lam_over_lam_max"].iloc[0] == 1.0
    chosen = path[path["is_chosen"]]
    assert len(chosen) == 1 and chosen.index[0] == path["validate_auroc"].idxmax(), "the first best on validate"
    checked = path.dropna(subset=["reference_max_abs_weight_difference"])
    assert len(checked) >= 1 and (checked["reference_n_genes_kept_by_one_solver_only"] == 0).all()
    assert (checked["reference_max_abs_weight_difference"] < 0.02 * checked["reference_largest_weight"] + 1e-4).all()

    weights = pd.read_csv(out / f"joint_all_joint_group_lasso_weights_{DRUG}.csv")
    assert SIGNAL_NODE in set(weights["node_id"])
    assert int(weights.loc[weights["node_id"] == SIGNAL_NODE, "rank_by_train_logit_sd"].iloc[0]) == 1
    manifest = json.loads((out / f"joint_all_joint_group_lasso_{DRUG}_manifest.json").read_text())
    assert manifest["n_nodes"] == 3 and manifest["splits"]["train"] == 40
    assert manifest["reported_nodes"][0]["node_id"] == SIGNAL_NODE

    # The scores, recomputed from the coefficients file and the vectors the test wrote.
    z = np.load(out / f"joint_all_joint_group_lasso_coefficients_{DRUG}.npz")
    ids, prob, label = load_arm_scores(out / f"joint_all_joint_group_lasso_scores_{DRUG}.npz", "holdout")
    want = []
    for g in ids:
        logit = float(z["intercept"])
        for node, beta, mean, scale in zip(z["node_ids"], z["beta"], z["mean"], z["scale"], strict=True):
            vector = cohort["vectors"][g].get(int(node), np.zeros_like(mean))
            logit += float(((vector - mean) / scale) @ beta)
        want.append(logit)
    np.testing.assert_allclose(prob, expit(want), atol=1e-6)
    assert list(label) == [cohort["label_map"][g] for g in ids]
    assert roc_auc_score(label, prob) == pytest.approx(
        float(result.loc[result["readout"] == "holdout", "auroc"].iloc[0]))


def test_an_input_set_can_be_named_and_validate_alone_ends_the_path(tmp_path: Path):
    cohort, store_path = _store(tmp_path)
    kw = {"block_store": store_path, "split_table": cohort["split_table"], "drug": DRUG, "device": "cpu",
          "values_per_decade": 4, "decades": 2.0}
    two = joint.run(out_dir=tmp_path / "two", arm="two", nodes=[SIGNAL_NODE, NOISE_NODE], stop_after_decades=None, **kw)
    assert (two["n_nodes"] == 2).all() and (two["input_set"] == "explicit").all()
    stopped = joint.run(out_dir=tmp_path / "stopped", arm="stopped", all_nodes=True, stop_after_decades=0.5, **kw)
    path = pd.read_csv(tmp_path / "stopped" / f"stopped_joint_group_lasso_path_{DRUG}.csv")
    best = int(path["validate_auroc"].idxmax())
    assert len(path) == best + 3 or len(path) == 9, "two path points past the best, or the whole path"
    assert (stopped["n_path_points"] == len(path)).all()
    with pytest.raises(ValueError, match="below its train-prevalence floor"):
        joint.run(out_dir=tmp_path / "bad", arm="bad", nodes=[SIGNAL_NODE, 987654], **kw)
    assert ACCESSORY_NODE in set(blocks.NodeBlockStore.open(store_path).node_ids)


def test_a_store_written_for_another_split_table_is_refused(tmp_path: Path):
    cohort, store_path = _store(tmp_path)
    cohort["split_table"].write_text(cohort["split_table"].read_text().replace("TR00,0,train", "TR00,1,train"))
    with pytest.raises(ValueError, match="another split table"):
        joint.run(block_store=store_path, split_table=cohort["split_table"], out_dir=tmp_path / "out", drug=DRUG,
                  arm="x", all_nodes=True, device="cpu")


def test_a_spent_time_budget_ends_the_path_with_whole_points_only():
    problem = _problem()
    points, summary = joint.fit_path(problem["data"], values_per_decade=4, decades=2.0, time_budget_seconds=0.0)
    assert "the time budget ran out" in summary["stopped_because"]
    assert all(p["converged"] for p in points) and len(points) < 9


def test_the_worst_breach_names_the_gene_and_agrees_with_the_overall_check():
    problem = _problem()
    data = problem["data"]
    points, _summary = joint.fit_path(data, values_per_decade=4, decades=1.0)
    point = points[-1]
    full = torch.zeros((data.n_groups, data.dim), dtype=torch.float64)
    full[torch.from_numpy(point["cols"])] = torch.from_numpy(point["beta"]).double()
    x = joint.dense_groups(data, np.arange(data.n_groups)).reshape(data.n, -1)
    residual = torch.sigmoid(x @ full.reshape(-1) + point["intercept"]) - data.y.double()
    gradient = joint.group_gradient(data, residual)
    row, breach, norm = joint.worst_breach(gradient, full, point["lam"])
    assert breach == pytest.approx(
        joint.breach_of_optimality(gradient, 0.0, full, point["lam"]), rel=1e-9, abs=1e-12)
    assert norm == pytest.approx(float(torch.linalg.vector_norm(full[row])))
    # A block turned to point the other way breaches by twice lambda, and it is the one named.
    turned = full.clone()
    turned[int(point["cols"][0])] *= -1.0
    row, breach, _norm = joint.worst_breach(gradient, turned, point["lam"])
    assert row == int(point["cols"][0]) and breach == pytest.approx(2.0, abs=0.01)
