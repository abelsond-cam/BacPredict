"""ARDaP's two arms on a split table, and their paired comparison with a fine-tune."""

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa import ardap_determinant_lr as arms
from bacpredict.apps.pa import compare_ardap_to_finetune as cmp


@pytest.fixture
def world(tmp_path):
    """60 genomes, meropenem: R genomes carry oprD loss (MEM r) most of the time; one ST621 clone."""
    rng = np.random.default_rng(0)
    n = 60
    samples = [f"g{i:02d}" for i in range(n)]
    y = np.array([1] * 30 + [0] * 30)
    has_oprd = np.where(y == 1, rng.random(n) < 0.8, rng.random(n) < 0.2)
    split = np.array(["train"] * 40 + ["holdout"] * 20)
    order = rng.permutation(n)
    samples, y, has_oprd = [samples[i] for i in order], y[order], has_oprd[order]
    st = ["paeruginosa:621" if i % 7 == 0 else f"paeruginosa:{i}" for i in range(n)]
    pd.DataFrame({"Sample": samples, "species": "paeruginosa", "st_key": st, "ast_label": y.astype(float),
                  "split": split}).to_csv(tmp_path / "meropenem_split.csv", index=False)
    status = np.where(has_oprd, "R", "S").astype(object)
    status[0] = "I"   # an I call counts as S
    calls = pd.DataFrame({"Sample": samples, "drug": "MEM", "status": status,
                          "level": np.where(has_oprd, 100.0, 0.0),
                          "mechanism": np.where(has_oprd, "chromosomal", "none")})
    tags = pd.DataFrame({"Sample": [s for s, h in zip(samples, has_oprd, strict=True) if h], "gene": "oprD",
                         "locus": "PA0958_a", "variant": "loss", "source": "catalogue", "hit_class": "loss",
                         "drug": "MEM", "effect": "r", "weight": 100.0})
    return tmp_path, calls, tags, samples, y, split


def test_a1_counts_I_as_S_and_a2_fits_on_train_only(world):
    d, calls, tags, samples, y, split = world
    a, sc = arms.score_drug(calls, tags, d / "meropenem_split.csv", "meropenem", "eucast")
    a1 = a[(a.arm == "A1_rule") & (a.split == "holdout")].iloc[0]
    ho = [s for s, sp in zip(samples, split, strict=True) if sp == "holdout"]
    yh = np.array([dict(zip(samples, y, strict=True))[s] for s in ho])
    call = calls.set_index("Sample").loc[ho, "status"].eq("R").to_numpy()
    assert a1["n"] == 20 and a1["sensitivity"] == pytest.approx(call[yh == 1].mean())
    assert a1["specificity"] == pytest.approx(1 - call[yh == 0].mean())
    a2 = a[(a.arm == "A2_onehot") & (a.split == "holdout")].iloc[0]
    assert a2["n_train"] == 40 and a2["n_features"] == 1
    assert set(sc.loc[sc.arm == "A2_onehot", "Sample"]) == set(ho)


def test_clsi_labels_drop_genomes_with_none_and_relabel_the_rest(world, tmp_path):
    d, calls, tags, samples, y, split = world
    clsi = tmp_path / "clsi"
    clsi.mkdir()
    yc = y.astype(float).copy()
    yc[:5] = np.nan               # undecided under CLSI
    yc[5:10] = 1 - yc[5:10]       # flipped
    pd.DataFrame({"Sample": samples, "drug": "meropenem", "y": yc}).to_csv(clsi / "label_provenance.csv", index=False)
    lm, ids = arms.labelled_splits(d / "meropenem_split.csv", "clsi", clsi, "meropenem")
    assert len(lm) == 55 and all(s not in lm for s in samples[:5])
    assert lm[samples[5]] == 1 - y[5]
    assert sum(len(v) for v in ids.values()) == 55


def test_compare_pairs_on_shared_genomes_with_groups(world, tmp_path):
    d, calls, tags, samples, y, split = world
    _, sc = arms.score_drug(calls, tags, d / "meropenem_split.csv", "meropenem", "eucast")
    ho = sc[(sc.arm == "A1_rule")]
    lab = dict(zip(samples, y, strict=True))
    ft = {"holdout": pd.DataFrame({"Sample": ho["Sample"], "y_ft": [lab[s] for s in ho["Sample"]],
                                   "p_ft": np.linspace(0, 1, len(ho))})}
    st = pd.read_csv(d / "meropenem_split.csv", dtype=str).set_index("Sample")["st_key"]
    mech = calls.set_index("Sample")["mechanism"]
    strata = pd.Series({"paeruginosa:621": "ardap_global"})
    out = cmp.compare_drug(sc, ft, st, mech, "eucast", ["paeruginosa:621"], strata, n_boot=50)
    allrow = out[(out.arm == "A1_rule") & (out.group == "all")].iloc[0]
    assert allrow["sets_identical"] and allrow["labels_agree"] and allrow["n"] == 20
    assert allrow["delta"] == pytest.approx(allrow["ft_auroc"] - allrow["arm_auroc"])
    st621 = out[(out.arm == "A1_rule") & (out.group == "st:paeruginosa:621")].iloc[0]
    assert st621["n"] == int(st.loc[ho["Sample"]].eq("paeruginosa:621").sum())
    assert {"stratum:ardap_global", "stratum:untyped", "R_mech:none", "R_mech:chromosomal"} <= set(out["group"])
    none = out[(out.arm == "A1_rule") & (out.group == "R_mech:none")].iloc[0]
    n_s = int((ho["y_true"] == 0).sum())
    n_r_none = int(((ho["y_true"] == 1) & ho["Sample"].map(mech).eq("none").to_numpy()).sum())
    assert none["n"] == n_s + n_r_none
