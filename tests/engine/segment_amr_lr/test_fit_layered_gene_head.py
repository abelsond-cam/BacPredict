"""Tests for layer 2 of the two-layer gene head: the gene weights, their penalty path, and who chooses.

The score matrices here are written by the test, in the layout layer 1 writes, so each property is held
against the file format the real run reads. Two columns carry planted weights; the rest are noise.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("skglm")
pd = pytest.importorskip("pandas")

from scipy.special import expit  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from bacpredict.engine.segment_amr_lr import fit_layered_gene_head as layer2  # noqa: E402
from bacpredict.engine.segment_amr_lr.fit_lr import LOGREG_KW  # noqa: E402
from bacpredict.engine.segment_amr_lr.node_set_mean_lr import _md5  # noqa: E402
from bacpredict.engine.segment_amr_lr.paired_arm_bootstrap import load_arm_scores  # noqa: E402
from bacpredict.engine.segment_amr_lr.write_per_node_cross_fit_scores import scores_path  # noqa: E402
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids  # noqa: E402

DRUG = "ciprofloxacin"
SIZES = {"train": 1200, "validate": 400, "holdout": 500, "holdout_st": 120}
STRONG, WEAK = 11, 22  # the two nodes with planted weights 2 and 1
PLANTED = {STRONG: 2.0, WEAK: 1.0}


def _cohort(tmp_path: Path, *, n_noise: int = 20, seed: int = 0, sizes: dict | None = None) -> dict:
    """Genomes, labels drawn from two planted columns, and the split table that names them."""
    sizes = sizes or SIZES
    rng = np.random.default_rng(seed)
    split = np.concatenate([[name] * n for name, n in sizes.items()])
    ids = np.array([f"G{i:05d}" for i in range(len(split))])
    x = rng.normal(size=(len(ids), 2 + n_noise))
    label = (rng.random(len(ids)) < expit(2.0 * x[:, 0] + 1.0 * x[:, 1] + 0.4)).astype(int)
    node_ids = np.array([STRONG, WEAK, *range(100, 100 + n_noise)])
    order = np.argsort(node_ids)  # layer 1 writes columns in ascending node order
    cohort = {"ids": ids, "split": split, "label": label, "x": x[:, order], "node_ids": node_ids[order],
              "tmp": tmp_path, "table": tmp_path / f"{DRUG}_split.csv"}
    _write_table(cohort)
    return cohort


def _write_table(cohort: dict) -> None:
    keep = np.where((cohort["split"] == "holdout") & (np.arange(len(cohort["ids"])) % 2 == 0), 0, 1)
    pd.DataFrame({"Sample": cohort["ids"], "ast_label": cohort["label"], "split": cohort["split"],
                  "thinned_keep": keep}).to_csv(cohort["table"], index=False)


def _write_matrix(cohort: dict, c1: float, x: np.ndarray | None = None, *, where: Path | None = None) -> Path:
    """One layer-1 score matrix and its manifest, in the layout ``write_per_node_cross_fit_scores`` writes."""
    path = scores_path(where or cohort["tmp"], DRUG, c1)
    path.parent.mkdir(parents=True, exist_ok=True)
    logit = (cohort["x"] if x is None else x).astype(np.float32)
    np.savez(path, logit=logit, node_ids=cohort["node_ids"].astype(np.int64), sample_ids=cohort["ids"],
             split=cohort["split"], label=cohort["label"].astype(np.int8),
             n_train_carriers=np.full(logit.shape[1], SIZES["train"], dtype=np.int32))
    path.with_suffix(".manifest.json").write_text(json.dumps({"c": c1, "split_table_md5": _md5(cohort["table"])}))
    return path


def _design(cohort: dict, path: Path, nodes: list[int] | None = None) -> layer2.Design:
    _labels, train_ids, validate_ids, _holdout = load_splits(cohort["table"])
    return layer2.build_design(layer2.load_score_matrix(path), nodes, train_ids=train_ids,
                               validate_ids=validate_ids,
                               readout_ids=layer2.read_readout_ids(cohort["table"], None))


def _train(design: layer2.Design) -> tuple[np.ndarray, np.ndarray]:
    return design.x[design.train_rows], design.matrix.label[design.train_rows]


def _run(cohort: dict, scores: list[Path], penalty: str, out: str = "out", **kw) -> pd.DataFrame:
    kw.setdefault("all_nodes", True)
    return layer2.run(scores=scores, split_table=cohort["table"], out_dir=cohort["tmp"] / out, drug=DRUG,
                      arm=f"all_{penalty}", penalty=penalty, **kw)


# ---------------------------------------------------------------------------------------------------
# the penalty path
# ---------------------------------------------------------------------------------------------------
def test_the_paths_are_anchored_on_the_lassos_all_zero_point(tmp_path: Path):
    x, y = _train(_design(_cohort(tmp_path), _write_matrix(_cohort(tmp_path), 0.01)))
    zero = layer2.lasso_all_zero_c(x, y)
    lasso, ridge = layer2.penalty_path(x, y, "lasso"), layer2.penalty_path(x, y, "ridge")
    assert lasso[0] == pytest.approx(zero) and ridge[0] == pytest.approx(zero / 1000)
    assert lasso[-1] == pytest.approx(zero * 1e6) and ridge[-1] == pytest.approx(zero * 1e6)
    assert len(lasso) == 6 * 4 + 1 and len(ridge) == 9 * 4 + 1
    np.testing.assert_allclose(lasso[4] / lasso[0], 10.0)  # four values to a factor of ten
    with pytest.raises(ValueError, match="penalty must be one of"):
        layer2.penalty_path(x, y, "l1")


@pytest.mark.parametrize("solver", layer2.LASSO_SOLVERS)
def test_the_all_zero_point_is_exact_for_every_lasso_solver(tmp_path: Path, solver: str):
    cohort = _cohort(tmp_path)
    x, y = _train(_design(cohort, _write_matrix(cohort, 0.01)))
    zero = layer2.lasso_all_zero_c(x, y)
    below, above = layer2.fit_path(x, y, np.array([zero * 0.97, zero * 1.1]), "lasso", lasso_solver=solver)
    assert np.count_nonzero(below["coef"]) == 0
    assert np.count_nonzero(above["coef"]) == 1, "just past it, exactly one gene has entered"
    assert below["converged"] and above["converged"]


def test_the_lasso_admits_the_planted_genes_first_strongest_first(tmp_path: Path):
    cohort = _cohort(tmp_path)
    x, y = _train(_design(cohort, _write_matrix(cohort, 0.01)))
    points = layer2.fit_path(x, y, layer2.penalty_path(x, y, "lasso")[:8], "lasso")
    node = cohort["node_ids"]
    entered = [set(node[q["coef"] != 0].tolist()) for q in points]
    assert entered[0] <= {STRONG}, "the path starts on the boundary where the first gene enters"
    first_one = next(e for e in entered if len(e) == 1)
    first_two = next(e for e in entered if len(e) >= 2)
    assert first_one == {STRONG} and first_two == {STRONG, WEAK}


def test_ridge_recovers_the_planted_weights_where_the_penalty_is_weak(tmp_path: Path):
    cohort = _cohort(tmp_path)
    x, y = _train(_design(cohort, _write_matrix(cohort, 0.01)))
    point = layer2.fit_path(x, y, layer2.penalty_path(x, y, "ridge"), "ridge")[-1]
    weight = dict(zip(cohort["node_ids"].tolist(), point["coef"], strict=True))
    assert weight[STRONG] == pytest.approx(2.0, abs=0.4) and weight[WEAK] == pytest.approx(1.0, abs=0.3)
    assert max(abs(w) for n, w in weight.items() if n not in PLANTED) < 0.3
    assert np.count_nonzero(point["coef"]) == len(weight), "ridge drops no gene"


def test_the_three_lasso_solvers_reach_the_same_weights(tmp_path: Path):
    cohort = _cohort(tmp_path)
    x, y = _train(_design(cohort, _write_matrix(cohort, 0.01)))
    c2 = np.array([layer2.lasso_all_zero_c(x, y) * 30])
    coef = {s: layer2.fit_path(x, y, c2, "lasso", lasso_solver=s)[0]["coef"] for s in layer2.LASSO_SOLVERS}
    assert np.count_nonzero(coef["skglm"]) >= 2
    np.testing.assert_allclose(coef["saga"], coef["skglm"], atol=2e-4)
    np.testing.assert_allclose(coef["liblinear"], coef["skglm"], atol=2e-3)  # its intercept is penalised, faintly


# ---------------------------------------------------------------------------------------------------
# what layer 2 is fitted on
# ---------------------------------------------------------------------------------------------------
def test_a_column_is_never_rescaled_but_shifting_it_changes_nothing(tmp_path: Path):
    cohort = _cohort(tmp_path)
    base = _design(cohort, _write_matrix(cohort, 0.01))
    col = int(np.flatnonzero(cohort["node_ids"] == STRONG)[0])
    scaled, shifted = cohort["x"].copy(), cohort["x"].copy()
    scaled[:, col] *= 10.0
    shifted[:, col] += 5.0
    c2 = np.array([layer2.lasso_all_zero_c(*_train(base)) * 3])

    def linear_predictor(design):
        x, y = _train(design)
        return x @ layer2.fit_path(x, y, c2, "ridge")[0]["coef"]

    reference = linear_predictor(base)
    same = linear_predictor(_design(cohort, _write_matrix(cohort, 0.02, shifted)))
    different = linear_predictor(_design(cohort, _write_matrix(cohort, 0.03, scaled)))
    np.testing.assert_allclose(same, reference, atol=1e-4)
    assert np.abs(different - reference).max() > 0.05, "a hidden scaler would have undone the factor of ten"


def test_only_train_rows_shape_the_weights(tmp_path: Path):
    cohort = _cohort(tmp_path)
    moved = cohort["x"].copy()
    moved[cohort["split"] != "train"] += np.random.default_rng(1).normal(size=moved[cohort["split"] != "train"].shape)
    a = layer2.fit_one_score_matrix(_design(cohort, _write_matrix(cohort, 0.01)), "ridge")
    b = layer2.fit_one_score_matrix(_design(cohort, _write_matrix(cohort, 0.02, moved)), "ridge")
    assert len(a["points"]) == len(b["points"])
    for p, q in zip(a["points"], b["points"], strict=True):
        assert p["c2"] == q["c2"]
        np.testing.assert_allclose(p["coef"], q["coef"], atol=1e-10)
    assert a["points"][a["best"]]["validate_auroc"] > b["points"][b["best"]]["validate_auroc"]


def test_the_old_configuration_is_layer_2_on_validate_standardised_at_the_pinned_penalty(tmp_path: Path):
    cohort = _cohort(tmp_path)
    design = _design(cohort, _write_matrix(cohort, 0.01), nodes=[STRONG, WEAK])
    got = layer2.reproduce_validate_fitted_layer2(design)

    cols = [int(np.flatnonzero(cohort["node_ids"] == n)[0]) for n in (STRONG, WEAK)]
    raw = cohort["x"][:, cols].astype(np.float32).astype(np.float64)
    is_va, is_ho = cohort["split"] == "validate", cohort["split"] == "holdout"
    scaler = StandardScaler().fit(raw[is_va])
    model = LogisticRegression(**LOGREG_KW).fit(scaler.transform(raw[is_va]), cohort["label"][is_va])
    want = roc_auc_score(cohort["label"][is_ho], scaler.transform(raw[is_ho]) @ model.coef_.ravel())
    assert got["holdout"] == pytest.approx(want, abs=1e-9)
    assert set(got) == {"holdout", "test_thinned", "holdout_st"}


# ---------------------------------------------------------------------------------------------------
# who chooses, and how far the path runs
# ---------------------------------------------------------------------------------------------------
def test_shuffling_the_read_out_labels_changes_no_choice(tmp_path: Path):
    cohort = _cohort(tmp_path)
    first = _run(cohort, [_write_matrix(cohort, 0.01)], "lasso", out="a")
    weights_a = pd.read_csv(tmp_path / "a" / f"all_lasso_layered_gene_head_weights_{DRUG}.csv")

    held_out = np.isin(cohort["split"], ["holdout", "holdout_st"])
    cohort["label"][held_out] = np.random.default_rng(7).permutation(cohort["label"][held_out])
    _write_table(cohort)
    second = _run(cohort, [_write_matrix(cohort, 0.01)], "lasso", out="b")
    weights_b = pd.read_csv(tmp_path / "b" / f"all_lasso_layered_gene_head_weights_{DRUG}.csv")

    assert first["c2"].tolist() == second["c2"].tolist() and first["threshold"].tolist() == second["threshold"].tolist()
    np.testing.assert_array_equal(weights_a["weight"], weights_b["weight"])
    a, b = (t.set_index("readout")["auroc"] for t in (first, second))
    assert a["holdout"] > 0.85 and abs(b["holdout"] - 0.5) < 0.08, "the read-out itself did change"


def test_validate_chooses_between_layer_1_strengths_and_every_one_is_reported(tmp_path: Path):
    cohort = _cohort(tmp_path)
    noisy = cohort["x"] + np.random.default_rng(3).normal(scale=3.0, size=cohort["x"].shape)
    good, bad = _write_matrix(cohort, 0.01), _write_matrix(cohort, 1.0, noisy)
    for order in ([good, bad], [bad, good]):
        table = _run(cohort, order, "ridge")
        assert len(table) == 2 * 3, "two layer-1 strengths, three read-outs"
        assert table.loc[table["c1_chosen"], "c1"].unique().tolist() == [0.01]
        assert set(table["strengths_selected_on"]) == {"validate"}
        by_c1 = table[table["readout"] == "holdout"].set_index("c1")["auroc"]
        assert by_c1[0.01] > by_c1[1.0] + 0.05


def test_several_matrices_at_once_give_the_same_table(tmp_path: Path):
    cohort = _cohort(tmp_path)
    paths = [_write_matrix(cohort, 0.01), _write_matrix(cohort, 0.1, cohort["x"] * 3.0)]
    one, two = _run(cohort, paths, "ridge", out="serial"), _run(cohort, paths, "ridge", out="parallel", n_jobs=2)
    pd.testing.assert_frame_equal(one, two)


def test_the_command_line_fits_several_matrices_at_once(tmp_path: Path):
    """As the driver runs it: ``python -m``, where the fit is shipped to worker processes.

    A function defined in ``__main__`` is shipped by value, and what it names is then looked up in the
    worker's own ``__main__``, which is not this module. No in-process test can see that. Measured on
    Linux (Codon, Python 3.12) this fails without the module's ``__main__`` guard; on the macOS laptop it
    passed either way, so it is a regression test on the cluster only.
    """
    cohort = _cohort(tmp_path)
    paths = [_write_matrix(cohort, 0.01), _write_matrix(cohort, 0.1, cohort["x"] * 3.0)]
    done = subprocess.run(
        [sys.executable, "-m", "bacpredict.engine.segment_amr_lr.fit_layered_gene_head", "--scores",
         *map(str, paths), "--split-table", str(cohort["table"]), "--out-dir", str(tmp_path / "cli"), "--drug", DRUG,
         "--arm", "cli", "--penalty", "lasso", "--all-nodes", "--n-jobs", "2"],
        capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    table = pd.read_csv(tmp_path / "cli" / f"cli_layered_gene_head_{DRUG}.csv")
    assert sorted(table["c1"].unique()) == [0.01, 0.1]


def test_a_path_that_ends_while_validate_is_still_climbing_is_extended(tmp_path: Path, monkeypatch):
    cohort = _cohort(tmp_path)
    monkeypatch.setattr(layer2, "WEAK_DECADES", 1)  # a path of five points, ending at ten times the all-zero point
    fit = layer2.fit_one_score_matrix(_design(cohort, _write_matrix(cohort, 0.01)), "lasso")
    assert fit["extended"]["weak"] >= 1 and len(fit["points"]) > 5
    assert not fit["best_is_at_a_path_end"]


def test_a_flat_strong_end_is_a_tie_not_a_reason_to_extend(tmp_path: Path):
    """One gene: every ridge weight orders the genomes alike, so validate cannot prefer any penalty."""
    cohort = _cohort(tmp_path)
    fit = layer2.fit_one_score_matrix(_design(cohort, _write_matrix(cohort, 0.01), nodes=[STRONG]), "ridge")
    assert fit["best"] == 0 and fit["extended"] == {"strong": 0, "weak": 0}
    assert len({round(q["validate_auroc"], 12) for q in fit["points"]}) == 1


def test_every_path_runs_whole_unless_the_lasso_is_told_to_stop_and_then_it_says_so(tmp_path: Path):
    cohort = _cohort(tmp_path, n_noise=150)
    scores = [_write_matrix(cohort, 0.01)]
    whole = _run(cohort, scores, "lasso", out="whole")
    assert not whole["path_stopped_early"].any() and (whole["n_path_points"] >= 25).all()
    ridge = _run(cohort, scores, "ridge", out="ridge", lasso_stop_after_decades=2)
    assert not ridge["path_stopped_early"].any() and (ridge["n_path_points"] >= 37).all()

    cut = _run(cohort, scores, "lasso", out="cut", lasso_stop_after_decades=2)
    path = pd.read_csv(tmp_path / "cut" / f"all_lasso_layered_gene_head_path_{DRUG}.csv")
    best = int(np.flatnonzero(path["is_best_c2_for_this_c1"])[0])
    assert cut["path_stopped_early"].all() and len(path) < 25
    assert len(path) - 1 - best == 2 * layer2.VALUES_PER_DECADE
    assert cut["c2"].tolist() == whole["c2"].tolist(), "the cut dropped only points validate had already passed"


# ---------------------------------------------------------------------------------------------------
# what is written
# ---------------------------------------------------------------------------------------------------
def test_the_tables_and_scores_of_one_arm(tmp_path: Path):
    cohort = _cohort(tmp_path)
    table = _run(cohort, [_write_matrix(cohort, 0.01)], "lasso", report_nodes=[STRONG, WEAK],
                 cross_check_solvers=("saga", "liblinear"))
    out = tmp_path / "out"

    assert table["readout"].tolist() == ["holdout", "test_thinned", "holdout_st"]
    assert table["n_eval"].tolist() == [500, 250, 120] and (table["n_train"] == 1200).all()
    assert (table["auroc"] > 0.85).all() and table["converged"].all()
    assert (table["layer2_fitted_on"] == "train_out_of_fold").all()
    for solver, tolerance in (("saga", 2e-3), ("liblinear", 2e-2)):
        assert (table[f"cross_check_{solver}_max_abs_weight_difference"] < tolerance).all()
        assert (table[f"cross_check_{solver}_validate_auroc"] - table["validate_auroc"]).abs().max() < 1e-3

    readers = {"holdout": load_split_ids(cohort["table"], "holdout"),
               "test_thinned": load_thinned_split_ids(cohort["table"], "holdout"),
               "holdout_st": load_split_ids(cohort["table"], "holdout_st")}
    for readout, want_ids in readers.items():
        ids, prob, label = load_arm_scores(out / f"all_lasso_layered_gene_head_scores_{DRUG}_c0.01.npz", readout)
        assert ids.tolist() == want_ids
        assert roc_auc_score(label, prob) == pytest.approx(table.set_index("readout").loc[readout, "auroc"])

    weights = pd.read_csv(out / f"all_lasso_layered_gene_head_weights_{DRUG}.csv").set_index("node_id")
    assert weights.loc[STRONG, "rank_by_abs_weight_x_sd"] == 1 and weights.loc[WEAK, "rank_by_abs_weight_x_sd"] == 2
    assert weights.loc[[STRONG, WEAK], "kept"].all() and weights.loc[STRONG, "solo_train_out_of_fold_auroc"] > 0.8
    assert (weights["kept"] == (weights["weight"] != 0)).all()

    manifest = json.loads((out / f"all_lasso_layered_gene_head_{DRUG}_manifest.json").read_text())
    assert manifest["splits"] == {"train": 1200, "validate": 400, "holdout": 500, "test_thinned": 250,
                                  "holdout_st": 120}
    assert [r["node_id"] for r in manifest["reported_nodes"]] == [STRONG, WEAK]
    assert manifest["lasso_solver"] == "skglm" and manifest["c1_chosen"] == 0.01


def test_an_input_set_is_a_subset_of_the_matrix_and_a_node_below_the_floor_is_refused(tmp_path: Path):
    cohort = _cohort(tmp_path)
    path = _write_matrix(cohort, 0.01)
    two = _run(cohort, [path], "ridge", all_nodes=False, nodes=[WEAK, STRONG])
    assert (two["n_nodes"] == 2).all() and (two["input_set"] == "explicit").all()
    with pytest.raises(ValueError, match="below its train-prevalence floor"):
        _run(cohort, [path], "ridge", all_nodes=False, nodes=[STRONG, 987654])


def test_a_matrix_written_for_another_split_table_is_refused(tmp_path: Path):
    cohort = _cohort(tmp_path)
    path = _write_matrix(cohort, 0.01)
    cohort["label"][0] = 1 - cohort["label"][0]
    _write_table(cohort)  # the table changes under the matrix
    with pytest.raises(ValueError, match="another split table"):
        _run(cohort, [path], "ridge")


# ---------------------------------------------------------------------------------------------------
# the elastic net, the solver-free optimality check, and leaving nodes out
# ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("solver", ["skglm", "saga"])
def test_an_elastic_net_starts_on_its_own_all_zero_point(tmp_path: Path, solver: str):
    cohort = _cohort(tmp_path)
    x, y = _train(_design(cohort, _write_matrix(cohort, 0.01)))
    share = 0.5
    zero = layer2.lasso_all_zero_c(x, y) * share
    assert layer2.penalty_path(x, y, "elastic_net", share)[0] == pytest.approx(zero)
    assert len(layer2.penalty_path(x, y, "elastic_net", share)) == 6 * 4 + 1
    below, above = layer2.fit_path(x, y, np.array([zero * 0.97, zero * 1.1]), "elastic_net",
                                   lasso_solver=solver, lasso_share=share)
    assert np.count_nonzero(below["coef"]) == 0
    assert np.count_nonzero(above["coef"]) == 1, "just past it, exactly one gene has entered"


def test_a_lasso_share_belongs_to_an_elastic_net_and_to_nothing_else(tmp_path: Path):
    assert layer2.lasso_share_of("ridge") == 0.0 and layer2.lasso_share_of("lasso") == 1.0
    assert layer2.lasso_share_of("elastic_net", 0.3) == 0.3
    for bad in (None, 0.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            layer2.lasso_share_of("elastic_net", bad)
    with pytest.raises(ValueError, match="only with an elastic net"):
        layer2.lasso_share_of("lasso", 0.5)
    cohort = _cohort(tmp_path)
    with pytest.raises(ValueError, match="never a mix"):
        _run(cohort, [_write_matrix(cohort, 0.01)], "elastic_net", lasso_share=0.5)  # liblinear is the default check


def test_the_two_elastic_net_solvers_reach_the_same_weights_and_keep_more_than_the_lasso(tmp_path: Path):
    cohort = _cohort(tmp_path)
    x, y = _train(_design(cohort, _write_matrix(cohort, 0.01)))
    c2 = np.array([layer2.lasso_all_zero_c(x, y) * 30])
    coef = {s: layer2.fit_path(x, y, c2, "elastic_net", lasso_solver=s, lasso_share=0.5)[0]["coef"]
            for s in ("skglm", "saga")}
    np.testing.assert_allclose(coef["saga"], coef["skglm"], atol=2e-4)
    lasso = layer2.fit_path(x, y, c2, "lasso")[0]["coef"]
    # At one C2 the mix halves the lasso term, so no gene the lasso keeps is dropped by it here.
    assert set(np.flatnonzero(lasso)) <= set(np.flatnonzero(coef["skglm"]))


@pytest.mark.parametrize(("penalty", "share"), [("ridge", None), ("lasso", None), ("elastic_net", 0.5),
                                                ("elastic_net", 0.1)])
def test_the_optimality_violation_is_near_zero_at_a_fit_and_not_away_from_it(tmp_path: Path, penalty, share):
    cohort = _cohort(tmp_path)
    x, y = _train(_design(cohort, _write_matrix(cohort, 0.01)))
    c2 = np.array([layer2.lasso_all_zero_c(x, y) * 30])
    point = layer2.fit_path(x, y, c2, penalty, lasso_share=share)[0]
    assert layer2.optimality_violation(x, y, point, penalty, share) < 2e-3
    moved = {**point, "coef": point["coef"].copy()}
    moved["coef"][np.argmax(np.abs(moved["coef"]))] *= 1.2  # the largest weight, a fifth too large
    assert layer2.optimality_violation(x, y, moved, penalty, share) > 0.05
    if penalty != "ridge":  # a gene dropped that the conditions say must be kept
        emptied = {**point, "coef": np.zeros_like(point["coef"])}
        assert layer2.optimality_violation(x, y, emptied, penalty, share) > 1.0


def test_an_elastic_net_arm_writes_its_share_its_check_and_its_cross_solve(tmp_path: Path):
    cohort = _cohort(tmp_path)
    result = _run(cohort, [_write_matrix(cohort, 0.01)], "elastic_net", lasso_share=0.5,
                  cross_check_solvers=("saga",))
    assert (result["lasso_share"] == 0.5).all() and (result["penalty"] == "elastic_net").all()
    assert (result["optimality_violation"] < 2e-3).all()
    assert (result["cross_check_saga_max_abs_weight_difference"] < 2e-3).all()
    assert (result["cross_check_saga_n_genes_kept_by_one_solver_only"] == 0).all()
    manifest = json.loads((cohort["tmp"] / "out" / f"all_elastic_net_layered_gene_head_{DRUG}_manifest.json").read_text())
    assert manifest["lasso_share"] == 0.5 and manifest["lasso_solver"] == "skglm"
    ridge = _run(cohort, [_write_matrix(cohort, 0.01)], "ridge", out="ridge")
    assert (ridge["lasso_share"] == 0.0).all() and (ridge["optimality_violation"] < 2e-3).all()


def test_nodes_can_be_left_out_and_one_the_input_set_does_not_hold_is_refused(tmp_path: Path):
    cohort = _cohort(tmp_path)
    path = _write_matrix(cohort, 0.01)
    whole = _run(cohort, [path], "lasso", out="whole")
    without = _run(cohort, [path], "lasso", out="without", exclude_nodes=[STRONG])
    assert (without["n_nodes"] == whole["n_nodes"] - 1).all() and (without["n_nodes_excluded"] == 1).all()
    weights = pd.read_csv(cohort["tmp"] / "without" / f"all_lasso_layered_gene_head_weights_{DRUG}.csv")
    assert STRONG not in set(weights["node_id"]) and WEAK in set(weights["node_id"])
    on_holdout = [float(f.loc[f["readout"] == "holdout", "auroc"].iloc[0]) for f in (whole, without)]
    assert on_holdout[1] < on_holdout[0] - 0.05, "the strongest planted gene is gone and nothing replaces it"
    manifest = json.loads((cohort["tmp"] / "without" / f"all_lasso_layered_gene_head_{DRUG}_manifest.json").read_text())
    assert manifest["excluded_nodes"] == [STRONG]
    with pytest.raises(ValueError, match="does not hold"):
        _run(cohort, [path], "lasso", out="bad", exclude_nodes=[987654])
    with pytest.raises(ValueError, match="does not hold"):
        _run(cohort, [path], "lasso", out="bad", all_nodes=False, nodes=[WEAK], exclude_nodes=[STRONG])


def test_every_columns_auroc_at_once_matches_one_at_a_time():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(200, 7)), (rng.random(200) < 0.4).astype(int)
    x[:, 0] += y
    x[:, 3] = np.round(x[:, 3])  # ties
    want = [roc_auc_score(y, x[:, j]) for j in range(x.shape[1])]
    np.testing.assert_allclose(layer2._column_aurocs(x, y), want, atol=1e-12)


# ---------------------------------------------------------------------------------------------------
# a finer path, and the order of entry
# ---------------------------------------------------------------------------------------------------

def test_a_finer_path_is_anchored_on_the_same_point_and_spans_the_same_range(tmp_path: Path):
    cohort = _cohort(tmp_path)
    design = _design(cohort, _write_matrix(cohort, 0.01))
    x_tr, y_tr = _train(design)
    coarse = layer2.penalty_path(x_tr, y_tr, "lasso")
    fine = layer2.penalty_path(x_tr, y_tr, "lasso", values_per_decade=40)
    assert fine[0] == pytest.approx(coarse[0]), "both start at the exact all-zero point"
    assert fine[-1] == pytest.approx(coarse[-1]), "and end at the same weakest penalty"
    assert len(fine) > 9 * len(coarse), "ten times the values per decade over the same span"


def test_a_finer_path_admits_genes_in_smaller_steps(tmp_path: Path):
    cohort = _cohort(tmp_path, n_noise=60, seed=4)
    design = _design(cohort, _write_matrix(cohort, 0.01))
    x_tr, y_tr = _train(design)

    def biggest_jump(values_per_decade: int) -> int:
        points = layer2.fit_path(x_tr, y_tr, layer2.penalty_path(
            x_tr, y_tr, "lasso", values_per_decade=values_per_decade), "lasso")
        kept = np.array([int(np.count_nonzero(q["coef"])) for q in points])
        return int(np.max(np.diff(kept))) if len(kept) > 1 else 0

    assert biggest_jump(40) <= biggest_jump(4), "finer steps cannot admit more genes at once"


def test_entry_order_ranks_the_planted_genes_first(tmp_path: Path):
    cohort = _cohort(tmp_path, n_noise=40, seed=1)
    design = _design(cohort, _write_matrix(cohort, 0.01))
    x_tr, y_tr = _train(design)
    cs = layer2.penalty_path(x_tr, y_tr, "lasso", values_per_decade=40)
    points = [{**q, "validate_auroc": 0.5, "n_genes_kept": int(np.count_nonzero(q["coef"]))}
              for q in layer2.fit_path(x_tr, y_tr, cs, "lasso")]
    order = layer2.entry_order(points, design.matrix.node_ids[design.columns])
    assert list(order["entry_rank"]) == list(range(1, len(order) + 1))
    first_two = set(order.head(2)["node_id"])
    assert first_two == {STRONG, WEAK}, f"the two planted genes enter first, not {first_two}"
    assert order.loc[order["node_id"] == STRONG, "entry_rank"].item() == 1, "the stronger one leads"
    assert (order["entry_c2"].diff().dropna() >= 0).all(), "entry is reported as the penalty weakens"


def test_entry_order_marks_a_gene_that_leaves_again():
    node_ids = np.array([7, 8])
    # gene 7 enters at the first point and is dropped at the third; gene 8 enters at the second and stays.
    coefs = [np.array([0.4, 0.0]), np.array([0.5, 0.2]), np.array([0.0, 0.3])]
    points = [{"coef": c, "c2": 10.0 ** i, "validate_auroc": 0.5 + i / 100,
               "n_genes_kept": int(np.count_nonzero(c))} for i, c in enumerate(coefs)]
    order = layer2.entry_order(points, node_ids)
    assert order.set_index("node_id").loc[7, "left_again_later"]
    assert not order.set_index("node_id").loc[8, "left_again_later"]
    assert order.set_index("node_id").loc[8, "n_genes_kept_at_entry"] == 2


def test_entry_order_is_empty_when_no_gene_ever_enters():
    points = [{"coef": np.zeros(3), "c2": 1.0, "validate_auroc": 0.5, "n_genes_kept": 0}]
    assert layer2.entry_order(points, np.array([1, 2, 3])).empty


def test_run_writes_the_entry_order_table(tmp_path: Path):
    cohort = _cohort(tmp_path)
    _run(cohort, [_write_matrix(cohort, 0.01)], "lasso", values_per_decade=20)
    written = cohort["tmp"] / "out" / f"all_lasso_layered_gene_head_entry_order_{DRUG}.csv"
    assert written.exists()
    order = pd.read_csv(written)
    assert {"entry_rank", "node_id", "entry_c2", "c1", "c1_chosen"} <= set(order.columns)
    assert order["node_id"].is_unique, "one row per gene for a single C1"
    assert order.head(1)["node_id"].item() == STRONG


# ---------------------------------------------------------------------------------------------------
# a resample's matrix: layer 2 fits only on what layer 1 fitted on
# ---------------------------------------------------------------------------------------------------

def _resample_matrix(cohort: dict, c1: float, n_held: int, where: Path | None = None) -> Path:
    """A matrix in which the last ``n_held`` train genomes are marked train_heldout."""
    path = scores_path(where or cohort["tmp"], DRUG, c1, "r0")
    path.parent.mkdir(parents=True, exist_ok=True)
    # "<U10" from holdout_st would silently truncate "train_heldout"; the real writer sizes its dtype
    # to the longest name it actually writes, so widen it here rather than reproduce a fixture artefact.
    split = cohort["split"].astype("<U20")
    train_rows = np.flatnonzero(split == "train")
    split[train_rows[-n_held:]] = "train_heldout"
    np.savez(path, logit=cohort["x"].astype(np.float32), node_ids=cohort["node_ids"].astype(np.int64),
             sample_ids=cohort["ids"], split=split, label=cohort["label"].astype(np.int8),
             n_train_carriers=np.full(cohort["x"].shape[1], SIZES["train"], dtype=np.int32))
    path.with_suffix(".manifest.json").write_text(
        json.dumps({"c": c1, "split_table_md5": _md5(cohort["table"])}))
    return path


def test_layer2_leaves_out_the_train_genomes_the_resample_did_not_draw(tmp_path: Path):
    cohort = _cohort(tmp_path)
    design = _design(cohort, _resample_matrix(cohort, 0.01, n_held=400))
    assert len(design.train_rows) == SIZES["train"] - 400, (
        "a genome layer 1 scored with its full-fit head must never be in layer 2's train"
    )
    assert (design.matrix.split[design.train_rows] == "train").all()


def test_the_lineages_a_resample_held_out_become_a_read_out(tmp_path: Path):
    cohort = _cohort(tmp_path)
    design = _design(cohort, _resample_matrix(cohort, 0.01, n_held=400))
    assert "heldout_lineages" in design.readout_rows
    assert len(design.readout_rows["heldout_lineages"]) == 400
    assert not set(design.readout_rows["heldout_lineages"]) & set(design.train_rows)


def test_a_matrix_fitted_on_all_of_train_is_unchanged_by_the_new_rule(tmp_path: Path):
    cohort = _cohort(tmp_path)
    design = _design(cohort, _write_matrix(cohort, 0.01))
    assert len(design.train_rows) == SIZES["train"] and "heldout_lineages" not in design.readout_rows


def test_a_matrix_whose_train_rows_are_all_held_out_is_refused(tmp_path: Path):
    cohort = _cohort(tmp_path)
    with pytest.raises(ValueError, match="holds no genome layer 1 fitted on"):
        _design(cohort, _resample_matrix(cohort, 0.01, n_held=SIZES["train"]))


def test_a_matrix_from_another_cohort_is_still_refused(tmp_path: Path):
    cohort = _cohort(tmp_path)
    path = _write_matrix(cohort, 0.01)
    z = dict(np.load(path))
    z["split"] = np.where(z["split"] == "train", "holdout", z["split"])
    np.savez(path, **z)
    with pytest.raises(ValueError, match="does not agree with the split table"):
        _design(cohort, path)
