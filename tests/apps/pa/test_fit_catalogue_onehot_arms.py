"""Tests for the catalogue one-hot arms — the presence/absence comparator for the ESM gene sets.

The arithmetic tests pin exact columns rather than AUROCs: a one-hot cell and an interaction product
are arithmetic, and the whole comparison rests on them meaning what they say.

The load-bearing test is :func:`test_a_genome_ardap_never_called_is_refused_not_zeroed`. An absent
genome becoming a row of zeros is correct for a genome ARDaP ran and tagged nothing in, and a
fabricated negative for one it never saw — and the two are indistinguishable downstream.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

import bacpredict.apps.pa.fit_catalogue_onehot_arms as oh  # noqa: E402

DRUG = "ciprofloxacin"
ABBR = "CIP"


def _build(tmp_path: Path, n: int = 90) -> dict:
    """A cohort whose label is carried by one gyrA call, with a gyrB call that only ever co-occurs.

    ``gyrB:Ser466Tyr`` appears exactly where ``gyrA:Thr83Ile`` does, so its own column is a weaker
    copy of gyrA's and the PAIR column is the one that identifies the double carriers. That is the
    shape an interaction arm is for.
    """
    ids = [f"G{i:03d}" for i in range(n)]
    rows = []
    label = {}
    for i, g in enumerate(ids):
        # ⚠ the carrier pattern must not be a multiple of the split period (3), or a split comes out
        # single-class and every fit returns an error instead of a number.
        has_gyra = i % 7 < 4                        # ~4 in 7 carry gyrA Thr83Ile
        has_gyrb = has_gyra and i % 14 == 0         # a subset of those also carry gyrB
        has_parc = (i % 5 == 2) and not has_gyrb    # built never to co-occur with gyrB
        if has_gyra:
            rows.append((g, "gyrA", "Thr83Ile", "r"))
        if has_gyrb:
            rows.append((g, "gyrB", "Ser466Tyr", "r"))
        if has_parc:
            rows.append((g, "parC", "Ser87Leu", "r"))
        label[g] = int(has_gyra)
    tags = pd.DataFrame(rows, columns=["Sample", "gene", "variant", "effect"])
    tags["drug"] = ABBR
    tags["source"] = "catalogue"
    tags_path = tmp_path / "tags.parquet"
    tags.to_parquet(tags_path)

    # the calls table holds EVERY genome, tagged or not — that is what makes a zero row a negative
    calls = pd.DataFrame({"Sample": ids, "drug": ABBR})
    calls_path = tmp_path / "calls.parquet"
    calls.to_parquet(calls_path)

    split_of = {s: ("train", "validate", "holdout")[i % 3] for i, s in enumerate(ids)}
    split_table = tmp_path / f"{DRUG}_split.csv"
    split_table.write_text(
        "Sample,ast_label,split\n" + "".join(f"{s},{label[s]},{split_of[s]}\n" for s in ids)
    )
    return {"ids": ids, "label": label, "tags": tags_path, "calls": calls_path,
            "split_table": split_table, "tags_frame": tags}


# ------------------------------------------------------------------------------ the zero-row guard


def test_a_genome_ardap_never_called_is_refused_not_zeroed(tmp_path: Path):
    c = _build(tmp_path)
    with pytest.raises(ValueError, match="never called them"):
        oh.assert_every_genome_was_called(c["calls"], [*c["ids"], "GHOST"])


def test_a_universe_ardap_called_entirely_passes(tmp_path: Path):
    c = _build(tmp_path)
    assert oh.assert_every_genome_was_called(c["calls"], c["ids"]) == len(c["ids"])


# --------------------------------------------------------------------------- interaction arithmetic


def test_a_pair_column_is_one_only_where_both_calls_are(tmp_path: Path):
    c = _build(tmp_path)
    tags = pd.read_parquet(c["tags"])
    base = oh.catalogue_call_matrix(tags, DRUG, c["ids"], genes=("gyrA", "gyrB", "parC"))
    wide, pairs = oh.add_pairwise_interactions(base)

    for name in pairs:
        left, right = name.split(oh.PAIR_SEP)
        np.testing.assert_array_equal(
            wide[name].to_numpy(), base[left].to_numpy() * base[right].to_numpy()
        )


def test_a_pair_that_never_co_occurs_is_dropped_not_carried_as_zeros(tmp_path: Path):
    """gyrB only ever appears with gyrA here, so gyrB x parC has no carriers."""
    c = _build(tmp_path)
    tags = pd.read_parquet(c["tags"])
    base = oh.catalogue_call_matrix(tags, DRUG, c["ids"], genes=("gyrA", "gyrB", "parC"))
    both = base["gyrB:Ser466Tyr"].to_numpy() * base["parC:Ser87Leu"].to_numpy()
    assert both.sum() == 0, "fixture no longer has a never-co-occurring pair"

    _, pairs = oh.add_pairwise_interactions(base)
    assert "gyrB:Ser466Tyr*parC:Ser87Leu" not in pairs
    assert "gyrA:Thr83Ile*gyrB:Ser466Tyr" in pairs, "the pairs that DO co-occur must survive"


def test_interactions_keep_within_gene_pairs_too(tmp_path: Path):
    """Two changes in the same protein co-occurring is as much a combination as one in each."""
    c = _build(tmp_path)
    tags = pd.read_parquet(c["tags"])
    extra = pd.DataFrame([(g, "gyrA", "Asp87Asn", "r", ABBR, "catalogue") for g in c["ids"][:20]],
                         columns=["Sample", "gene", "variant", "effect", "drug", "source"])
    tags = pd.concat([tags, extra], ignore_index=True)
    base = oh.catalogue_call_matrix(tags, DRUG, c["ids"], genes=("gyrA",))
    assert list(base.columns) == ["gyrA:Asp87Asn", "gyrA:Thr83Ile"]
    _, pairs = oh.add_pairwise_interactions(base)
    assert pairs == ["gyrA:Asp87Asn*gyrA:Thr83Ile"]


def test_min_carriers_drops_a_pair_below_the_threshold(tmp_path: Path):
    c = _build(tmp_path)
    tags = pd.read_parquet(c["tags"])
    base = oh.catalogue_call_matrix(tags, DRUG, c["ids"], genes=("gyrA", "gyrB"))
    carried = int((base["gyrA:Thr83Ile"] * base["gyrB:Ser466Tyr"]).sum())
    assert carried > 0
    _, kept = oh.add_pairwise_interactions(base, min_carriers=carried)
    _, dropped = oh.add_pairwise_interactions(base, min_carriers=carried + 1)
    assert kept and not dropped


# ------------------------------------------------------------------------------ the arm end to end


def _run(c: dict, tmp_path: Path, arm: str, genes: tuple[str, ...], **kw):
    return oh.run(hit_tags=c["tags"], calls_table=c["calls"], split_table=c["split_table"],
                  out_dir=tmp_path / arm, drug=DRUG, arm=arm, genes=genes, **kw)


def test_the_arm_scores_every_available_readout_and_names_its_features(tmp_path: Path):
    c = _build(tmp_path)
    result = _run(c, tmp_path, "onehot_fq3", ("gyrA", "gyrB", "parC"))

    assert set(result["readout"]) == {"holdout"}  # the fixture table has no thinned_keep, no holdout_st
    assert set(result["combine"]) == {"onehot"}
    assert (result["n_calls"] == 3).all() and (result["n_interactions"] == 0).all()
    assert (result["n_features"] == 3).all()
    assert (result["auroc"] > 0.9).all(), "the label is carried by one of the calls"


def test_the_interaction_arm_is_wider_and_says_so(tmp_path: Path):
    c = _build(tmp_path)
    plain = _run(c, tmp_path, "onehot_fq3", ("gyrA", "gyrB", "parC"))
    crossed = _run(c, tmp_path, "onehot_fq3_x", ("gyrA", "gyrB", "parC"), interactions=True)

    assert set(crossed["combine"]) == {"onehot_x"}
    assert (crossed["n_calls"] == 3).all()
    assert (crossed["n_interactions"] > 0).all()
    assert crossed["n_features"].iloc[0] == plain["n_features"].iloc[0] + crossed["n_interactions"].iloc[0]


def test_the_arm_table_has_the_columns_an_esm_arm_has_so_the_two_concatenate(tmp_path: Path):
    """The comparison of record is one table, so the two arms must not need manual alignment."""
    c = _build(tmp_path)
    result = _run(c, tmp_path, "onehot_fq3", ("gyrA", "gyrB", "parC"))
    shared = {"arm", "drug", "store", "denominator", "combine", "c", "c_selected_on", "n_features",
              "readout", "n_selected_nodes", "n_train", "n_validate", "n_eval", "n_eval_pos",
              "auroc", "auprc", "balanced_accuracy", "sensitivity", "specificity",
              "threshold", "threshold_selected_on", "n_empty_genomes", "n_unreadable_genomes"}
    assert shared <= set(result.columns)


def test_select_c_chooses_on_validate_and_records_it(tmp_path: Path):
    c = _build(tmp_path)
    grid = (0.01, 1.0, 100.0)
    result = _run(c, tmp_path, "onehot_fq3", ("gyrA", "gyrB", "parC"), select_c=grid)
    assert set(result["c_selected_on"]) == {"validate"}
    assert set(result["c"]) <= set(grid)
    import json
    manifest = json.loads((tmp_path / "onehot_fq3" / f"onehot_fq3_catalogue_onehot_{DRUG}_manifest.json").read_text())
    assert manifest["select_c_grid"] == list(grid)
    assert manifest["c_chosen"] in grid


def test_the_manifest_records_the_calls_their_carriers_and_the_split_fingerprint(tmp_path: Path):
    import json

    c = _build(tmp_path)
    _run(c, tmp_path, "onehot_fq3", ("gyrA", "gyrB", "parC"))
    manifest = json.loads((tmp_path / "onehot_fq3" / f"onehot_fq3_catalogue_onehot_{DRUG}_manifest.json").read_text())

    assert manifest["genes"] == ["gyrA", "gyrB", "parC"]
    assert set(manifest["call_columns"]) == {"gyrA:Thr83Ile", "gyrB:Ser466Tyr", "parC:Ser87Leu"}
    assert manifest["carriers_per_call"]["gyrA:Thr83Ile"] > 0
    assert len(manifest["split_table_md5"]) == 32 and len(manifest["hit_tags_md5"]) == 32
    assert manifest["n_genomes"] == len(c["ids"])


def test_a_gene_with_no_calls_is_refused_rather_than_fitted_on_nothing(tmp_path: Path):
    c = _build(tmp_path)
    with pytest.raises(ValueError, match="no catalogue calls"):
        _run(c, tmp_path, "onehot_nothing", ("mexR",))


def test_the_scores_npz_carries_the_same_genomes_the_table_counted(tmp_path: Path):
    """The paired bootstrap against an ESM arm reads this file, so it must line up with the table."""
    c = _build(tmp_path)
    result = _run(c, tmp_path, "onehot_fq3", ("gyrA", "gyrB", "parC"))
    z = np.load(tmp_path / "onehot_fq3" / f"onehot_fq3_catalogue_onehot_scores_{DRUG}.npz", allow_pickle=True)
    ids = z["onehot__holdout__ids"]
    assert len(ids) == int(result.loc[result["readout"] == "holdout", "n_eval"].iloc[0])
    assert len(set(ids.tolist())) == len(ids)
