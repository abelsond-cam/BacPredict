"""The attribution screen's gates: the computed floor, and the properties that make it one."""

from __future__ import annotations

import pytest
from scipy.stats import fisher_exact

from bacpredict.engine.explain.attribution_config import (
    ALPHA,
    DONOR_BANK_SIZE,
    SUBSTITUTION_GATE_MIN_DONORS,
    best_case_p,
    min_arm_for_significance,
    min_carriers_to_analyse,
)


def test_best_case_p_is_the_one_sided_fisher_p_of_an_all_resistant_arm():
    """The closed form must equal what the test the screen actually runs would return."""
    n_cohort, n_resistant, arm = 300, 196, 9
    got = best_case_p(n_cohort, n_resistant, arm)
    table = [[arm, 0], [n_resistant - arm, n_cohort - n_resistant]]
    assert got == pytest.approx(fisher_exact(table, alternative="greater").pvalue, rel=1e-12)


def test_best_case_p_is_one_when_the_arm_cannot_be_all_resistant():
    assert best_case_p(300, 196, 197) == 1.0
    assert best_case_p(300, 196, 0) == 1.0


@pytest.mark.parametrize(("n_tests", "expected"), [(1, 7), (9405, 27), (20354, 29)])
def test_the_psa_ciprofloxacin_floors_are_the_measured_ones(n_tests, expected):
    """The three numbers of record for the 300-genome cohort (196 R), so a drift fails here."""
    assert min_arm_for_significance(300, 196, n_tests=n_tests) == expected


def test_the_floor_is_set_by_the_resistant_fraction_not_the_cohort_size():
    """Why running the whole holdout buys power per test, not a different floor.

    300 genomes at 65.3% R and 1,393 at 63.3% R give the same floor over the same test count, so
    the same arm is a far smaller *fraction* of the bigger cohort: 9.0% against 1.9%.
    """
    assert min_arm_for_significance(300, 196, n_tests=9405) == 27
    assert min_arm_for_significance(1393, 882, n_tests=9405) == 27


def test_the_floor_is_the_smallest_arm_that_passes_and_the_one_below_it_fails():
    """"Smallest" is the whole content of the function; check it against the closed form."""
    n_cohort, n_resistant, n_tests = 300, 196, 20354
    arm = min_arm_for_significance(n_cohort, n_resistant, n_tests=n_tests)
    threshold = ALPHA / n_tests
    assert best_case_p(n_cohort, n_resistant, arm) <= threshold
    assert best_case_p(n_cohort, n_resistant, arm - 1) > threshold


def test_more_tests_never_lowers_the_floor():
    floors = [min_arm_for_significance(300, 196, n_tests=m) for m in (1, 10, 1000, 20354)]
    assert floors == sorted(floors)


def test_no_arm_can_pass_when_the_cohort_is_almost_all_resistant():
    """An all-resistant arm is not improbable when nearly everything is resistant."""
    assert min_arm_for_significance(10, 9, n_tests=10_000) is None


@pytest.mark.parametrize("kwargs", [
    {"n_cohort": 0, "n_resistant": 1},
    {"n_cohort": 10, "n_resistant": 0},
    {"n_cohort": 10, "n_resistant": 11},
])
def test_an_impossible_cohort_is_refused(kwargs):
    with pytest.raises(ValueError, match="n_resistant"):
        min_arm_for_significance(n_tests=10, **kwargs)


def test_a_test_count_below_one_and_an_alpha_outside_the_unit_interval_are_refused():
    with pytest.raises(ValueError, match="n_tests"):
        min_arm_for_significance(300, 196, n_tests=0)
    with pytest.raises(ValueError, match="alpha"):
        min_arm_for_significance(300, 196, n_tests=10, alpha=1.0)


def test_the_carrier_prefilter_is_derived_from_the_floor_and_nothing_else():
    """It replaces --min-carriers 16: both arms must reach the floor, so carriers >= 2 x floor."""
    assert min_carriers_to_analyse(29) == 58
    assert min_carriers_to_analyse(0) == 2          # never below what a division needs


def test_the_substitution_gate_and_the_shap_bank_are_one_number():
    """The bank holds exactly the gate's worth, so "20 susceptible donors" means one thing."""
    assert DONOR_BANK_SIZE == SUBSTITUTION_GATE_MIN_DONORS
