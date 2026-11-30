"""The four ARDaP strata, and the out-of-cohort STs that demote one."""

from __future__ import annotations

import pandas as pd

from bacpredict.apps.pa.ardap_calls_report import ARDAP_GLOBAL_BIOPROJECTS, ARDAP_GLOBAL_PMIDS
from bacpredict.apps.pa.ardap_st_strata import (
    ARDAP_VALIDATION_BIOPROJECT,
    ARDAP_VALIDATION_PMID,
    STRATA,
    classify_genomes,
    strata_by_st,
)


def _genomes(rows: list[tuple[str, bool, bool, bool]]) -> pd.DataFrame:
    """``(Sample, is_global, is_validation, attributable)`` → what :func:`strata_by_st` consumes."""
    df = pd.DataFrame(rows, columns=["Sample", "is_global", "is_validation", "attributable"])
    df["by_project"] = [[] for _ in range(len(df))]
    return df


def _out_of_cohort(rows: list[tuple[str, int, int, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["st_key", "n_genomes", "n_global", "n_validation"])


COHORT = _genomes([
    ("g_glob", True, False, True),     # paeruginosa:1 — in ARDaP's tuning set
    ("g_plain", False, False, True),
    ("v_val", False, True, True),      # paeruginosa:2 — an ARDaP validation isolate
    ("v_plain", False, False, True),
    ("c_a", False, False, True),       # paeruginosa:3 — clean
    ("c_b", False, False, True),
    ("u_a", False, False, False),      # paeruginosa:4 — one genome we cannot place
    ("u_b", False, False, True),
])
ST_OF = {"g_glob": "paeruginosa:1", "g_plain": "paeruginosa:1", "v_val": "paeruginosa:2",
         "v_plain": "paeruginosa:2", "c_a": "paeruginosa:3", "c_b": "paeruginosa:3",
         "u_a": "paeruginosa:4", "u_b": "paeruginosa:4"}


def _stratum(table: pd.DataFrame, st: str) -> str:
    return table.loc[table["st_key"] == st, "stratum"].item()


def test_four_strata_without_out_of_cohort() -> None:
    t = strata_by_st(COHORT, ST_OF)
    assert set(t["stratum"]) <= set(STRATA)
    assert _stratum(t, "paeruginosa:1") == "ardap_global"
    assert _stratum(t, "paeruginosa:2") == "ardap_validation"
    assert _stratum(t, "paeruginosa:3") == "clean"
    assert _stratum(t, "paeruginosa:4") == "unattributed"
    assert t.loc[t.st_key == "paeruginosa:1", "n_genomes"].item() == 2
    # the columns exist even with no out-of-cohort input, so the table's shape never depends on the flag
    assert t["n_out_of_cohort"].sum() == 0


def test_a_genome_outside_the_cohort_demotes_a_clean_st() -> None:
    """The whole point: ARDaP saw :3, we just cannot see that through a genome we hold."""
    oc = _out_of_cohort([("paeruginosa:3", 4, 4, 0)])
    t = strata_by_st(COHORT, ST_OF, oc)
    assert _stratum(t, "paeruginosa:3") == "ardap_global"
    assert t.loc[t.st_key == "paeruginosa:3", "n_global"].item() == 0        # none of OURS is ARDaP's
    assert t.loc[t.st_key == "paeruginosa:3", "n_out_of_cohort_global"].item() == 4
    assert t.loc[t.st_key == "paeruginosa:3", "n_genomes"].item() == 2       # eligible genomes, unchanged


def test_out_of_cohort_validation_only_demotes_to_ardap_validation() -> None:
    t = strata_by_st(COHORT, ST_OF, _out_of_cohort([("paeruginosa:3", 1, 0, 1)]))
    assert _stratum(t, "paeruginosa:3") == "ardap_validation"


def test_out_of_cohort_st_with_no_eligible_genome_adds_no_row() -> None:
    before = strata_by_st(COHORT, ST_OF)
    after = strata_by_st(COHORT, ST_OF, _out_of_cohort([("paeruginosa:999", 7, 7, 0)]))
    assert set(after["st_key"]) == set(before["st_key"])
    assert list(after["stratum"]) == list(before["stratum"])


def test_out_of_cohort_cannot_promote_a_dirty_st() -> None:
    """An out-of-cohort row of zeros is not evidence of cleanliness; :1 stays global."""
    t = strata_by_st(COHORT, ST_OF, _out_of_cohort([("paeruginosa:1", 3, 0, 0)]))
    assert _stratum(t, "paeruginosa:1") == "ardap_global"
    # nor does it clear an unattributed ST: we still cannot place u_a
    t = strata_by_st(COHORT, ST_OF, _out_of_cohort([("paeruginosa:4", 3, 0, 0)]))
    assert _stratum(t, "paeruginosa:4") == "unattributed"


def test_classify_genomes_reads_both_keys() -> None:
    project = next(iter(ARDAP_GLOBAL_BIOPROJECTS))
    pmid = next(iter(ARDAP_GLOBAL_PMIDS))
    cohort = pd.DataFrame({
        "Sample": ["a", "b", "c", "d", "e"],
        "study": ["", pmid, "Khaledi et al. 2020", ARDAP_VALIDATION_PMID, "12345678"],
    })
    studies = pd.DataFrame({
        "Sample": ["a", "b", "c", "d", "e"],
        "study_accessions": [project, "", "", ARDAP_VALIDATION_BIOPROJECT, ""],
    })
    g = classify_genomes(studies, cohort).set_index("Sample")
    assert g.loc["a", "is_global"] and g.loc["b", "is_global"] and g.loc["c", "is_global"]
    assert g.loc["d", "is_validation"] and not g.loc["d", "is_global"]
    assert not g.loc["e", "is_global"] and not g.loc["e", "is_validation"]
    assert not g.loc["a", "by_pmid"] and g.loc["a", "by_project"]   # reached by project alone
    assert g.loc["c", "by_name"] and not g.loc["c", "by_project"]   # by author name alone
    assert g.loc["e", "attributable"]                               # a study string we simply do not recognise
