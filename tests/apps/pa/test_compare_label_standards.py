"""The CLSI M100-Ed32 table's encoding, and the EUCAST-vs-CLSI label comparison."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa import compare_label_standards as cls
from bacpredict.apps.pa.ardap_calls_report import DRUGS
from bacpredict.engine.ast_labels.breakpoints import binary_call_from_mic, load_breakpoints, resolve_r_gt

CLSI = Path(cls.__file__).with_name("clsi_m100_ed32_paeruginosa_breakpoints.csv")


def _call(drug, sign, value):
    bp = load_breakpoints(CLSI)
    n = len(value)
    r_gt = resolve_r_gt(pd.Series(["Pseudomonas aeruginosa"] * n), pd.Series([drug] * n), bp)
    return binary_call_from_mic(pd.Series(sign), pd.Series(value, dtype=float), pd.Series([np.nan] * n), r_gt)


def test_clsi_table_counts_I_as_susceptible_and_R_at_or_above_the_breakpoint():
    bp = load_breakpoints(CLSI)
    assert set(bp["drug"]) == set(DRUGS)
    assert (bp["r_gt_mg_l"] * 2 == bp["clsi_r_ge_mg_l"]).all()
    # meropenem S <= 2, I 4, R >= 8: 4 is S here, 8 is R (EUCAST v15 calls 8 S)
    assert list(_call("meropenem", ["=", "=", "=", ">=", "<="], [2, 4, 8, 8, 4])) == [0, 0, 1, 1, 0]
    # pip-tazo (Ed32: R >= 128); an E-test half-step reads as the next doubling up
    assert list(_call("piperacillin-tazobactam", ["=", "=", "=", "="], [32, 64, 96, 128])) == [0, 0, 1, 1]
    assert list(_call("amikacin", ["=", "="], [32, 64])) == [0, 1]


def _label_dir(root: Path, name: str, prov: pd.DataFrame, tests: pd.DataFrame, inputs: dict) -> Path:
    d = root / name
    d.mkdir()
    prov.to_csv(d / "label_provenance.csv", index=False)
    tests.to_parquet(d / "ast_tests_called.parquet", index=False)
    (d / "manifest.json").write_text(json.dumps({"inputs": inputs}))
    return d


@pytest.fixture
def world(tmp_path):
    # meropenem: g1 MIC 8 (EUCAST S, CLSI R), g2 MIC 16 (R, R), g3 MIC 1 (S, S), g4 a bare call (S, S);
    # amikacin: g1 MIC 32 (EUCAST R, CLSI S)
    eu = pd.DataFrame({"Sample": ["g1", "g2", "g3", "g4", "g1"],
                       "drug": ["meropenem"] * 4 + ["amikacin"], "y": [0.0, 1.0, 0.0, 0.0, 1.0], "n_called": 1})
    cl = eu.assign(y=[1.0, 1.0, 0.0, 0.0, 0.0])
    tests = pd.DataFrame({"Sample": ["g1", "g2", "g3", "g4", "g1"], "drug": ["meropenem"] * 4 + ["amikacin"],
                          "basis": ["mic", "mic", "mic", "source_call", "mic"], "mic_sign": ["=", "=", "=", None, "="],
                          "mic_value": [8.0, 16.0, 1.0, np.nan, 32.0]})
    inputs = {"/x/phenotype.parquet": "abc"}
    eu_dir = _label_dir(tmp_path, "eucast", eu, tests, inputs)
    cl_dir = _label_dir(tmp_path, "clsi", cl, tests, inputs)
    splits = tmp_path / "splits"
    splits.mkdir()
    for drug in DRUGS:
        rows = eu[eu["drug"] == drug]
        pd.DataFrame({"Sample": rows["Sample"], "species": "paeruginosa", "st_key": "paeruginosa:1",
                      "ast_label": rows["y"], "split": "train"}).to_csv(splits / f"{drug}_split.csv", index=False)
    calls = pd.DataFrame({"Sample": ["g1", "g2", "g3", "g4", "g1"], "drug": ["MEM", "MEM", "MEM", "MEM", "AMK"],
                          "status": ["R", "R", "I", "S", "R"]})
    calls.to_parquet(tmp_path / "calls.parquet", index=False)
    return tmp_path, eu_dir, cl_dir, splits


def test_flips_and_ardap_read_against_each_standard(world):
    root, eu_dir, cl_dir, splits = world
    out = root / "out"
    assert cls.main(["--eucast-dir", str(eu_dir), "--clsi-dir", str(cl_dir), "--split-dir", str(splits),
                     "--ardap-calls", str(root / "calls.parquet"), "--out-dir", str(out)]) == 0
    flips = pd.read_csv(out / "label_flips.csv").set_index("drug")
    assert flips.loc["MEM", ["n_both", "n_S_to_R", "n_R_to_S"]].tolist() == [4, 1, 0]
    assert flips.loc["MEM", "ardap_callR_of_S_to_R"] == 1.0
    assert flips.loc["AMK", ["n_R_to_S", "n_S_to_R"]].tolist() == [1, 0]
    a = pd.read_csv(out / "ardap_by_standard.csv").set_index(["drug", "standard"])
    # EUCAST meropenem: R = {g2}, S = {g1, g3, g4}; calls R on g1, g2; g3's I counts S
    assert a.loc[("MEM", "eucast"), "p_callR_given_R"] == 1.0
    assert a.loc[("MEM", "eucast"), "p_callR_given_S"] == pytest.approx(1 / 3)
    # CLSI meropenem: R = {g1, g2}, S = {g3, g4}
    assert a.loc[("MEM", "clsi"), "p_callR_given_S"] == 0.0
    by_mic = pd.read_csv(out / "flips_by_mic.csv")
    assert by_mic.query("drug == 'MEM' and mic_max == '=8'")["E0_C1"].item() == 1
    assert by_mic.query("drug == 'MEM' and mic_max == 'none'")["E0_C0"].item() == 1


def test_refuses_label_builds_over_different_inputs(world):
    root, eu_dir, cl_dir, splits = world
    (cl_dir / "manifest.json").write_text(json.dumps({"inputs": {"/x/phenotype.parquet": "zzz"}}))
    with pytest.raises(ValueError, match="different inputs"):
        cls.main(["--eucast-dir", str(eu_dir), "--clsi-dir", str(cl_dir), "--split-dir", str(splits),
                  "--out-dir", str(root / "out")])


def test_rebuild_check_raises_on_a_changed_label():
    rec = pd.DataFrame({"Sample": ["g1", "g2"], "drug_ours": "meropenem", "y": [0.0, 1.0], "n_called": 1})
    assert cls.rebuild_check(rec, rec.copy())["n_differ"].tolist() == [0]
    with pytest.raises(ValueError, match="do not rebuild"):
        cls.rebuild_check(rec, rec.assign(y=[1.0, 1.0]))
