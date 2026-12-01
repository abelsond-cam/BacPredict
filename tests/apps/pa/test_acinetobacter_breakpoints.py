"""The Acinetobacter breakpoint table: its encoding of each standard, its reach, and its aztreonam fallback."""

from pathlib import Path

import numpy as np
import pandas as pd

import bacpredict.apps.pa as pa
from bacpredict.engine.ast_labels.breakpoints import (
    DEFAULT_BREAKPOINTS,
    binary_call_from_mic,
    load_breakpoints,
    resolve_r_gt,
)

TABLE = Path(pa.__file__).with_name("acinetobacter_breakpoints.csv")
PSA_DRUGS = {"ciprofloxacin", "ceftazidime", "meropenem", "tobramycin", "amikacin", "imipenem",
             "piperacillin-tazobactam", "aztreonam", "levofloxacin", "cefepime"}


def _r_gt(species, drug):
    return resolve_r_gt(pd.Series([species]), pd.Series([drug]), load_breakpoints(TABLE))[0]


def _call(drug, sign, value):
    n = len(value)
    r_gt = np.full(n, _r_gt("Acinetobacter baumannii", drug))
    return binary_call_from_mic(pd.Series(sign), pd.Series(value, dtype=float), pd.Series([np.nan] * n), r_gt)


def test_one_genus_row_per_psa_drug():
    bp = load_breakpoints(TABLE)
    assert set(bp["drug"]) == PSA_DRUGS and len(bp) == len(PSA_DRUGS)
    assert set(zip(bp["taxon_rank"], bp["taxon"], strict=True)) == {("genus", "Acinetobacter")}


def test_every_name_the_cohort_uses_resolves_and_pseudomonas_does_not():
    for sp in ("Acinetobacter baumannii", "Acinetobacter pittii", "Acinetobacter sp.", "Acinetobacter"):
        assert all(np.isfinite(_r_gt(sp, d)) for d in PSA_DRUGS), sp
    # Acinetobacter-only: a PsA test run through this table gets no breakpoint rather than an Acinetobacter one
    assert np.isnan(_r_gt("Pseudomonas aeruginosa", "meropenem"))


def test_published_values_encode_each_standards_rule():
    bp = load_breakpoints(TABLE)
    op = bp["published_r"].str.split().str[1]
    value = bp["published_r"].str.split().str[2].astype(float)
    clsi = bp["basis"].eq("clsi_m100_ed35")
    assert (op[clsi] == ">=").all() and (op[~clsi] == ">").all()
    # CLSI: R iff MIC >= R, so r_gt = R/2 on the doubling ladder; EUCAST: R iff MIC > R, taken as is
    assert np.allclose(bp.loc[clsi, "r_gt_mg_l"] * 2, value[clsi])
    assert np.allclose(bp.loc[~clsi, "r_gt_mg_l"], value[~clsi])
    assert set(bp.loc[clsi, "drug"]) == {"piperacillin-tazobactam", "ceftazidime", "cefepime"}


def test_aztreonam_falls_back_to_the_engines_pseudomonas_row():
    bp = load_breakpoints(TABLE)
    row = bp[bp["drug"] == "aztreonam"].iloc[0]
    assert row["basis"] == "pseudomonas_eucast_v15"
    psa = resolve_r_gt(pd.Series(["Pseudomonas aeruginosa"]), pd.Series(["aztreonam"]),
                       load_breakpoints(DEFAULT_BREAKPOINTS))[0]
    assert row["r_gt_mg_l"] == psa


def test_calls_at_the_boundaries():
    # EUCAST meropenem S <= 2, R > 8: 8 is S, 16 is R
    assert list(_call("meropenem", ["=", "=", ">", "<="], [8, 16, 8, 2])) == [0, 1, 1, 0]
    # CLSI pip-tazo S <= 16, I 32-64, R >= 128: I counts S
    assert list(_call("piperacillin-tazobactam", ["=", "=", "="], [64, 128, 32])) == [0, 1, 0]
    # CLSI ceftazidime R >= 32; ">= 32" is resistant, "> 16" is R as well (MIC above 16 reaches 32 on the ladder)
    assert list(_call("ceftazidime", [">=", ">", "="], [32, 16, 16])) == [1, 1, 0]
