"""Tests for the two-gene decomposition — does it tell suppression from complementarity?

Each test builds a cohort where the answer is known by construction, and asserts the decomposition
points the right way. Two cohorts matter: one where the weak gene carries its own independent signal
(complementarity), and one where it carries no signal of its own and exists only to cancel a nuisance
in the strong gene (textbook suppression). A diagnostic that cannot separate those two is not worth
quoting.
"""

from __future__ import annotations

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("scipy")
np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

import bacpredict.apps.pa.decompose_two_gene_arm as dec  # noqa: E402


def _frames(a: np.ndarray, b: np.ndarray, ids: list[str]):
    return (pd.DataFrame(a, index=pd.Index(ids, name="Sample")),
            pd.DataFrame(b, index=pd.Index(ids, name="Sample")))


def _split(ids: list[str]):
    train = [s for i, s in enumerate(ids) if i % 2 == 0]
    hold = [s for i, s in enumerate(ids) if i % 2 == 1]
    return train, hold


def _complementarity(n=1200, seed=0):
    """B carries weak INDEPENDENT signal. A and B are uncorrelated; nothing suppresses anything."""
    rng = np.random.default_rng(seed)
    ids = [f"G{i:05d}" for i in range(n)]
    y = (rng.random(n) < 0.5).astype(int)
    a = np.column_stack([y * 1.6 + rng.normal(size=n), rng.normal(size=n)])
    b = np.column_stack([y * 0.30 + rng.normal(size=n), rng.normal(size=n)])
    return ids, {s: int(v) for s, v in zip(ids, y, strict=True)}, a, b


def _suppression(n=1200, seed=0):
    """B carries NO signal of its own — only the nuisance that contaminates A.

    ``a0 = y + nuisance``; ``b0 = nuisance``. B alone is pure chance, and subtracting it from A
    recovers ``y`` cleanly. This is the textbook case the word names.
    """
    rng = np.random.default_rng(seed)
    ids = [f"G{i:05d}" for i in range(n)]
    y = (rng.random(n) < 0.5).astype(int)
    nuisance = rng.normal(scale=2.0, size=n)
    a = np.column_stack([y * 1.2 + nuisance, rng.normal(size=n)])
    b = np.column_stack([nuisance + rng.normal(scale=0.25, size=n), rng.normal(size=n)])
    return ids, {s: int(v) for s, v in zip(ids, y, strict=True)}, a, b


def test_the_joint_logit_really_is_the_sum_of_the_two_partial_scores(tmp_path=None):
    """The whole decomposition rests on this identity; if it fails the rest is meaningless."""
    ids, labels, a, b = _complementarity()
    fa, fb = _frames(a, b, ids)
    train, hold = _split(ids)
    out = dec.decompose(fa, fb, labels, train, hold, c=1.0)
    # auroc_joint is computed from s_a_joint + s_b_joint; refitting the concatenation must match it
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    y_tr = np.array([labels[s] for s in train])
    y_ev = np.array([labels[s] for s in hold])
    x_tr = np.hstack([fa.loc[train].to_numpy(), fb.loc[train].to_numpy()])
    x_ev = np.hstack([fa.loc[hold].to_numpy(), fb.loc[hold].to_numpy()])
    sc = StandardScaler().fit(x_tr)
    m = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000).fit(sc.transform(x_tr), y_tr)
    assert out["auroc_joint"] == pytest.approx(roc_auc_score(y_ev, m.decision_function(sc.transform(x_ev))), abs=1e-9)


def test_complementarity_leaves_gene_a_unchanged_and_keeps_b_pointing_the_same_way(tmp_path=None):
    ids, labels, a, b = _complementarity()
    fa, fb = _frames(a, b, ids)
    train, hold = _split(ids)
    out = dec.decompose(fa, fb, labels, train, hold, c=1.0)

    assert out["auroc_b_solo"] < 0.62, "B is meant to be weak on its own"
    # A is not sharpened by B's arrival
    assert out["auroc_a_joint"] == pytest.approx(out["auroc_a_solo"], abs=0.01)
    # the two genes' solo scores are uncorrelated, so there is nothing for B to suppress
    assert abs(out["corr_solo_a_b"]) < 0.12
    # and B's partial score inside the joint model still predicts on its own, as B does alone
    assert out["auroc_b_joint"] > 0.52


def test_suppression_sharpens_gene_a_while_b_itself_predicts_nothing(tmp_path=None):
    ids, labels, a, b = _suppression()
    fa, fb = _frames(a, b, ids)
    train, hold = _split(ids)
    out = dec.decompose(fa, fb, labels, train, hold, c=1.0)

    assert out["auroc_b_solo"] < 0.58, "B carries no signal of its own by construction"
    # B must correlate WITHIN CLASS with what it suppresses; read |rho|, since a near-chance solo fit
    # points in an arbitrary direction
    assert abs(out["rho_within_class"]) > 0.5
    # and B's partial score inside the joint model predicts nothing on its own — the model wants it
    # anyway, which is only possible if it is cancelling something in A
    assert out["auroc_b_joint"] < 0.56
    # ...and yet the joint model is far better than A alone — which is the whole phenomenon
    assert out["auroc_joint"] > out["auroc_a_solo"] + 0.2


def test_gene_as_partial_score_does_NOT_separate_the_accounts(tmp_path=None):
    """Pinned as a limitation, so nobody quotes it as the discriminator it looks like.

    The textbook statement is that gene A's standardised *coefficient* grows. Its partial score's
    AUROC does not: where A's block has one informative direction, the joint model's A-block score is
    a rescaling of the solo one, and ROC is invariant to that.
    """
    ids_s, lab_s, a_s, b_s = _suppression()
    supp = dec.decompose(*_frames(a_s, b_s, ids_s), lab_s, *_split(ids_s), c=1.0)

    assert supp["auroc_a_joint"] - supp["auroc_a_solo"] < 0.01, "textbook suppression, and A barely moves"
    assert supp["auroc_joint"] > 0.95, "while the joint model is near perfect"


def test_the_three_quantities_that_DO_separate_the_accounts(tmp_path=None):
    ids_c, lab_c, a_c, b_c = _complementarity()
    ids_s, lab_s, a_s, b_s = _suppression()
    comp = dec.decompose(*_frames(a_c, b_c, ids_c), lab_c, *_split(ids_c), c=1.0)
    supp = dec.decompose(*_frames(a_s, b_s, ids_s), lab_s, *_split(ids_s), c=1.0)

    # 1. within-class correlation
    assert abs(comp["rho_within_class"]) < 0.1 < 0.5 < abs(supp["rho_within_class"])
    # 2. does B's partial score inside the joint model predict anything by itself?
    assert supp["auroc_b_joint"] < 0.56 < comp["auroc_b_joint"]
    # 3. under complementarity the independent yardstick is already right; under suppression only the
    #    rho-aware one is anywhere near
    assert abs(comp["auroc_independent_binormal"] - comp["auroc_joint"]) < 0.01
    assert abs(supp["auroc_independent_binormal"] - supp["auroc_joint"]) > 0.3
    assert abs(supp["auroc_binormal_at_rho"] - supp["auroc_joint"]) < 0.06


# ---------------------------------------------------------------- the independence yardstick


def test_independent_binormal_is_above_either_score_and_below_perfect():
    got = dec._binormal_auroc_if_independent(0.84, 0.57)
    assert 0.84 < got < 1.0


def test_independent_binormal_of_a_chance_partner_changes_nothing():
    assert dec._binormal_auroc_if_independent(0.84, 0.5) == pytest.approx(0.84, abs=1e-9)


def test_independent_binormal_is_symmetric():
    assert dec._binormal_auroc_if_independent(0.84, 0.57) == pytest.approx(
        dec._binormal_auroc_if_independent(0.57, 0.84), abs=1e-12
    )


def test_two_equal_scores_add_in_quadrature_as_the_binormal_model_says():
    """d' = sqrt(2) d, so AUROC = Phi(d) where the single score was Phi(d/sqrt(2))."""
    from scipy.stats import norm

    single = 0.70
    d = np.sqrt(2.0) * norm.ppf(single)
    expected = float(norm.cdf(np.hypot(d, d) / np.sqrt(2.0)))
    assert dec._binormal_auroc_if_independent(single, single) == pytest.approx(expected, abs=1e-12)


# -------------------------------------------- the within-class correlation, and the rho yardstick


def test_within_class_correlation_strips_the_outcome_out():
    """Two independent predictors of the same y correlate overall; within class they must not."""
    rng = np.random.default_rng(3)
    n = 4000
    y = (rng.random(n) < 0.5).astype(int)
    a = y * 2.0 + rng.normal(size=n)
    b = y * 2.0 + rng.normal(size=n)
    assert np.corrcoef(a, b)[0, 1] > 0.4, "they do correlate overall, through y"
    assert abs(dec._pooled_within_class_corr(a, b, y)) < 0.05


def test_within_class_correlation_finds_a_shared_nuisance():
    rng = np.random.default_rng(4)
    n = 4000
    y = (rng.random(n) < 0.5).astype(int)
    nuisance = rng.normal(scale=2.0, size=n)
    a = y * 1.0 + nuisance
    b = nuisance + rng.normal(scale=0.2, size=n)
    assert dec._pooled_within_class_corr(a, b, y) > 0.8


def test_at_rho_zero_the_general_formula_is_the_independence_one():
    for pair in ((0.84, 0.57), (0.70, 0.70), (0.95, 0.52)):
        assert dec._binormal_auroc_at_rho(*pair, 0.0) == pytest.approx(
            dec._binormal_auroc_if_independent(*pair), abs=1e-12
        )


def test_the_four_regions_of_rho_fall_where_the_algebra_puts_them():
    """Enhancement below zero, redundancy just above it, and enhancement again only past the upper boundary.

    "A correlated partner buys more than an independent one" is false in general, and this pins where it is
    false: for a weak gene above chance, a small POSITIVE within-class correlation makes the pair worth
    LESS than independent addition.
    """
    from scipy.stats import norm

    a, b = 0.8452, 0.5695
    d_a, d_b = (np.sqrt(2) * norm.ppf(v) for v in (a, b))
    quadrature = dec._binormal_auroc_at_rho(a, b, 0.0)
    redundancy_ends = d_b / d_a
    enhancement_resumes = 2 * d_a * d_b / (d_a ** 2 + d_b ** 2)

    assert dec._binormal_auroc_at_rho(a, b, -0.19) > quadrature, "region I: enhancement"
    assert dec._binormal_auroc_at_rho(a, b, 0.5 * redundancy_ends) < quadrature, "region II: redundancy"
    # at the end of redundancy the weak gene's weight is zero, and the pair is worth the strong gene alone
    assert dec._binormal_auroc_at_rho(a, b, redundancy_ends) == pytest.approx(a, abs=1e-9)
    between = 0.5 * (redundancy_ends + enhancement_resumes)
    assert dec._binormal_auroc_at_rho(a, b, between) < quadrature, "region III: negative weight, still below"
    assert dec._binormal_auroc_at_rho(a, b, enhancement_resumes) == pytest.approx(quadrature, abs=1e-9)
    assert dec._binormal_auroc_at_rho(a, b, 0.5) > quadrature, "region IV: above again"


def test_the_sign_of_rho_decides_the_answer_for_a_gene_above_chance():
    """The same |rho| is a gain on one side of zero and nothing on the other — so the sign must be read."""
    a, b = 0.8452, 0.5695
    negative, positive = dec._binormal_auroc_at_rho(a, b, -0.19), dec._binormal_auroc_at_rho(a, b, +0.19)
    assert negative - a > 0.014
    assert abs(positive - a) < 0.001


def test_a_chance_partner_still_helps_when_it_is_correlated_within_class():
    """d_B = 0 exactly: an utterly non-predictive gene, worth 1/(1-rho^2) in d'^2 regardless."""
    alone = dec._binormal_auroc_at_rho(0.845, 0.5, 0.0)
    with_rho = dec._binormal_auroc_at_rho(0.845, 0.5, 0.7)
    assert alone == pytest.approx(0.845, abs=1e-9), "an independent chance partner adds nothing"
    assert with_rho > 0.90, "a correlated chance partner is worth a great deal"


def test_flipping_a_score_flips_rho_with_it_and_changes_nothing():
    """The arithmetic is invariant to a score's orientation — which is NOT the same as ignoring rho's sign.

    Turning gene B's score upside down sends its AUROC to 1 − AUROC and rho to −rho together. What the
    formula reads is the sign of rho RELATIVE to the two validities, and that is unchanged.
    """
    assert dec._binormal_auroc_at_rho(0.845, 0.571, 0.5) == pytest.approx(
        dec._binormal_auroc_at_rho(0.845, 1 - 0.571, -0.5), abs=1e-12
    )


def test_the_decomposition_reports_rho_and_its_prediction(tmp_path=None):
    ids, labels, a, b = _suppression()
    fa, fb = _frames(a, b, ids)
    train, hold = _split(ids)
    out = dec.decompose(fa, fb, labels, train, hold, c=1.0)

    assert abs(out["rho_within_class"]) > 0.5, "the fixture's whole point is a shared nuisance"
    # the rho-aware yardstick should land far closer to what the joint fit actually achieved than
    # the independence one does — that is what makes it the right yardstick to quote
    assert abs(out["auroc_binormal_at_rho"] - out["auroc_joint"]) < \
           abs(out["auroc_independent_binormal"] - out["auroc_joint"])


def test_the_stacked_yardstick_is_at_least_gene_a_alone_and_at_most_the_joint_refit(tmp_path=None):
    """It sits between: combining two fixed scores beats one of them, and loses to refitting both."""
    ids, labels, a, b = _complementarity(n=1800)
    fa, fb = _frames(a, b, ids)
    train = [s for i, s in enumerate(ids) if i % 3 == 0]
    stack = [s for i, s in enumerate(ids) if i % 3 == 1]
    hold = [s for i, s in enumerate(ids) if i % 3 == 2]
    out = dec.decompose(fa, fb, labels, train, hold, stack_ids=stack, c=1.0)

    assert out["auroc_stacked_solo_scores"] > out["auroc_a_solo"] - 0.01
    assert out["auroc_stacked_solo_scores"] < out["auroc_joint"] + 0.01


def test_without_stack_ids_the_yardstick_is_nan_rather_than_quietly_fitted_on_train(tmp_path=None):
    """Fitting it on train would feed it the base models' in-sample scores. Better absent than wrong."""
    ids, labels, a, b = _complementarity()
    fa, fb = _frames(a, b, ids)
    train, hold = _split(ids)
    out = dec.decompose(fa, fb, labels, train, hold, c=1.0)
    assert np.isnan(out["auroc_stacked_solo_scores"])


def _thirds(ids):
    return ([s for i, s in enumerate(ids) if i % 3 == 0], [s for i, s in enumerate(ids) if i % 3 == 1],
            [s for i, s in enumerate(ids) if i % 3 == 2])


def test_within_class_permutation_keeps_each_class_distribution_and_breaks_the_pairing():
    rng = np.random.default_rng(0)
    labels = (rng.random(400) < 0.4).astype(int)
    scores = rng.normal(size=400) + labels
    permuted = dec._permute_within_class(scores, labels, np.random.default_rng(1))
    for cls in (0, 1):
        assert np.array_equal(np.sort(permuted[labels == cls]), np.sort(scores[labels == cls]))
    assert not np.array_equal(permuted, scores)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(labels, permuted) == pytest.approx(roc_auc_score(labels, scores), abs=1e-12)


def test_the_two_gains_sum_to_the_stack_gain_exactly():
    ids, labels, a, b = _complementarity(n=1800)
    fa, fb = _frames(a, b, ids)
    train, stack, hold = _thirds(ids)
    out = dec.decompose(fa, fb, labels, train, hold, stack_ids=stack, c=1.0, n_perm=50)
    total = out["auroc_stacked_solo_scores"] - out["auroc_a_solo"]
    assert out["gain_b_own_distribution"] + out["gain_within_class_dependence"] == pytest.approx(total, abs=1e-12)
    assert out["n_perm"] == 50


def test_an_independent_weak_gene_owes_nothing_to_within_class_dependence():
    """Built conditionally independent: over repeated cohorts the null is centred on the observed stack.

    One cohort is not enough to assert this on. A cohort's REALISED within-class correlation is never
    exactly zero, and the split is sensitive enough to see it — a sample rho of −0.06 reads as +0.005 of
    dependence gain — so any single cohort lands outside the null's 95 % interval one time in twenty, as
    it should. What must hold is that the gain averages to nothing and the interval covers at its rate.
    """
    gains, outside = [], 0
    for seed in range(8):
        ids, labels, a, b = _complementarity(n=1800, seed=seed)
        fa, fb = _frames(a, b, ids)
        train, stack, hold = _thirds(ids)
        out = dec.decompose(fa, fb, labels, train, hold, stack_ids=stack, c=1.0, n_perm=100)
        gains.append(out["gain_within_class_dependence"])
        outside += not (out["auroc_stacked_b_permuted_lo"] <= out["auroc_stacked_solo_scores"]
                        <= out["auroc_stacked_b_permuted_hi"])
        assert out["gain_b_own_distribution"] > 0, "B's own weak signal is what the null keeps"
    assert abs(np.mean(gains)) < 0.003
    assert outside <= 2


def test_a_suppressor_owes_everything_to_within_class_dependence():
    """Built so B predicts nothing alone: under the null it adds nothing, and the whole gain is dependence."""
    ids, labels, a, b = _suppression(n=3000, seed=3)
    fa, fb = _frames(a, b, ids)
    train, stack, hold = _thirds(ids)
    out = dec.decompose(fa, fb, labels, train, hold, stack_ids=stack, c=1.0, n_perm=200)
    assert abs(out["gain_b_own_distribution"]) < 0.02
    assert out["gain_within_class_dependence"] > 0.2
    assert out["auroc_stacked_solo_scores"] > out["auroc_stacked_b_permuted_hi"]
    assert out["p_perm"] == pytest.approx(1 / 201)


def test_a_rare_specific_marker_gains_through_its_own_distribution_not_through_dependence():
    """A few genomes moved a long way, independently of gene A.

    This is the case the binormal yardstick misreads: B's solo AUROC is near chance, so quadrature says it
    adds almost nothing, yet it adds several points — with no dependence on A at all. The permutation
    null has to put that gain under "B's own distribution", and it does.
    """
    rng = np.random.default_rng(5)
    n = 6000
    ids = [f"G{i:05d}" for i in range(n)]
    y = (rng.random(n) < 0.6).astype(int)
    a = np.column_stack([y * 1.4 + rng.normal(size=n), rng.normal(size=n)])
    carrier = (y == 1) & (rng.random(n) < 0.12)            # 12 % of resistant, no susceptible, blind to A
    b = np.column_stack([carrier.astype(float), rng.normal(size=n)])
    fa, fb = _frames(a, b, ids)
    train, stack, hold = _thirds(ids)
    out = dec.decompose(fa, fb, {s: int(v) for s, v in zip(ids, y, strict=True)}, train, hold,
                        stack_ids=stack, c=1.0, n_perm=200)
    assert out["auroc_b_solo"] < 0.58
    binormal_gain = out["auroc_independent_binormal"] - out["auroc_a_solo"]
    assert out["gain_b_own_distribution"] > 3 * binormal_gain, "the yardstick under-reads a rare marker"
    assert out["gain_b_own_distribution"] > 0.01
    assert abs(out["gain_within_class_dependence"]) < 0.005


def test_no_permutations_leaves_the_null_fields_nan_and_everything_else_untouched():
    ids, labels, a, b = _complementarity(n=900)
    fa, fb = _frames(a, b, ids)
    train, stack, hold = _thirds(ids)
    plain = dec.decompose(fa, fb, labels, train, hold, stack_ids=stack, c=1.0)
    with_null = dec.decompose(fa, fb, labels, train, hold, stack_ids=stack, c=1.0, n_perm=20, perm_seed=7)
    assert np.isnan(plain["auroc_stacked_b_permuted"]) and plain["n_perm"] == 0
    for key in ("auroc_a_solo", "auroc_b_solo", "auroc_joint", "auroc_stacked_solo_scores", "rho_within_class",
                "auroc_binormal_at_rho"):
        assert plain[key] == with_null[key]
