"""End-to-end tests for layer 1 of the two-layer gene head — a real store, a real table, the real sweep.

Nothing is monkeypatched: a small cohort is written to disk as an ESM store and a Nuna assignment parquet,
with all four splits, and ``run`` is driven through the whole chain. What these hold is the property the
second layer depends on and cannot check for itself: that a train genome's score came from a head that
never saw it, that every other genome's came from the head fitted on all of train, and that row *i* of the
matrix is genome *i*.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")

from sklearn.metrics import roc_auc_score  # noqa: E402

from bacpredict.engine.segment_amr_lr import write_per_node_cross_fit_scores as layer1  # noqa: E402
from bacpredict.engine.segment_amr_lr.fit_lr import cross_fit_segment_logits  # noqa: E402

DIM = 6
DRUG = "ciprofloxacin"
NOISE_NODE, SIGNAL_NODE, ACCESSORY_NODE, HOLDOUT_ONLY_NODE, RARE_BASE = 2204, 1762, 500, 777, 90000
SPLIT_SIZES = {"train": 40, "validate": 12, "holdout": 20, "holdout_st": 8}
PREFIX = {"train": "TR", "validate": "VA", "holdout": "HO", "holdout_st": "ST"}


def _build_cohort(tmp_path: Path, *, seed: int = 0) -> dict:
    """Four splits; one node carries the label, one is noise, one is accessory, one exists only in holdout.

    Per genome, in flat order: ``NOISE_NODE``, ``SIGNAL_NODE`` (shifted by class), then ``ACCESSORY_NODE``
    in every second genome, ``HOLDOUT_ONLY_NODE`` in holdout genomes only, and a private node last.
    """
    rng = np.random.default_rng(seed)
    embed_dir = tmp_path / "esm"
    embed_dir.mkdir(parents=True, exist_ok=True)
    ids, split_of, label_map, vectors, rows = [], {}, {}, {}, []
    for split, n in SPLIT_SIZES.items():
        for i in range(n):
            g = f"{PREFIX[split]}{i:02d}"
            ids.append(g)
            split_of[g], label_map[g] = split, i % 2
    for gi, g in enumerate(ids):
        nodes = [NOISE_NODE, SIGNAL_NODE]
        if gi % 2 == 0 or gi % 3 == 0:
            nodes.append(ACCESSORY_NODE)
        if split_of[g] == "holdout":
            nodes.append(HOLDOUT_ONLY_NODE)
        nodes.append(RARE_BASE + gi)
        vecs = rng.normal(size=(len(nodes), DIM)).astype(np.float32)
        vecs[1, 0] += 3.0 if label_map[g] else -3.0  # the signal lives on the SIGNAL_NODE row only
        torch.save({"protein_embeddings": torch.from_numpy(vecs).unsqueeze(0),
                    "attention_mask": torch.ones(1, len(nodes)), "contig_ids": torch.zeros(1, len(nodes))},
                   embed_dir / f"{g}_esm_embeddings.pt")
        vectors[g] = dict(zip(nodes, vecs, strict=True))
        rows += [(g, flat, node) for flat, node in enumerate(nodes)]
    nuna = tmp_path / "nuna.parquet"
    pd.DataFrame(rows, columns=["genome_id", "flat_index", "node_id"]).to_parquet(nuna)
    split_table = tmp_path / f"{DRUG}_split.csv"
    split_table.write_text("Sample,ast_label,split\n" + "".join(f"{g},{label_map[g]},{split_of[g]}\n" for g in ids))
    return {"ids": ids, "split_of": split_of, "label_map": label_map, "vectors": vectors,
            "embed_dir": embed_dir, "nuna": nuna, "split_table": split_table}


def _run(cohort: dict, out_dir: Path, **kw) -> dict:
    settings = {"c": 0.1, "min_prevalence": 0.10, "n_folds": 5, "seed": 1, "segment_batch_size": 2}
    settings.update(kw)
    return layer1.run(split_table=cohort["split_table"], nuna_assignments=cohort["nuna"],
                      embed_dir=cohort["embed_dir"], out_dir=out_dir, drug=DRUG, **settings)


def _load(out_dir: Path, c: float = 0.1) -> dict:
    return dict(np.load(layer1.scores_path(out_dir, DRUG, c)))


def test_the_matrix_holds_every_genome_once_train_first_and_the_in_band_nodes(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    manifest = _run(cohort, tmp_path / "out")
    z = _load(tmp_path / "out")

    assert list(z["node_ids"]) == sorted([NOISE_NODE, SIGNAL_NODE, ACCESSORY_NODE])
    assert z["logit"].shape == (sum(SPLIT_SIZES.values()), 3) and z["logit"].dtype == np.float32
    assert list(z["sample_ids"]) == cohort["ids"], "train, validate, holdout, holdout_st, in table order"
    assert list(z["split"]) == [cohort["split_of"][g] for g in cohort["ids"]]
    assert list(z["label"]) == [cohort["label_map"][g] for g in cohort["ids"]]
    # train_heldout is always reported and is empty unless a resample drew only part of train.
    assert manifest["n_by_split"] == {**SPLIT_SIZES, "train_heldout": 0}
    assert manifest["n_train_fitted_on"] == SPLIT_SIZES["train"] and manifest["tag"] is None
    assert manifest["prevalence_measured_on"] == "train" and manifest["out_of_fold_rows"] == "train"
    assert manifest["n_fits"] == 3 * 6 and manifest["n_fits_hit_iteration_cap"] == 0
    assert json.loads(layer1.scores_path(tmp_path / "out", DRUG, 0.1).with_suffix(".manifest.json").read_text())["c"] == 0.1


def test_the_signal_node_separates_out_of_fold_and_held_out_and_the_noise_node_does_not(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out")
    z = _load(tmp_path / "out")
    col = {int(n): i for i, n in enumerate(z["node_ids"])}
    train, holdout = z["split"] == "train", z["split"] == "holdout"
    assert roc_auc_score(z["label"][train], z["logit"][train, col[SIGNAL_NODE]]) > 0.9
    assert roc_auc_score(z["label"][holdout], z["logit"][holdout, col[SIGNAL_NODE]]) > 0.9
    assert roc_auc_score(z["label"][train], z["logit"][train, col[NOISE_NODE]]) < 0.75


def test_each_row_is_its_own_genomes_score_from_the_right_head(tmp_path: Path):
    """Recompute one column from the vectors the test wrote: train rows out-of-fold, the rest full-fit."""
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out")
    z = _load(tmp_path / "out")
    col = {int(n): i for i, n in enumerate(z["node_ids"])}

    for node in (SIGNAL_NODE, ACCESSORY_NODE):
        x = np.stack([cohort["vectors"][g].get(node, np.zeros(DIM, dtype=np.float32)) for g in cohort["ids"]])
        y = np.array([cohort["label_map"][g] for g in cohort["ids"]])
        is_train = np.array([cohort["split_of"][g] == "train" for g in cohort["ids"]])
        want = cross_fit_segment_logits(x[is_train], y[is_train], x[~is_train], c=0.1, n_folds=5, seed=1)
        np.testing.assert_allclose(z["logit"][is_train, col[node]], want["oof_logit"], rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(z["logit"][~is_train, col[node]], want["score_logit"], rtol=1e-5, atol=1e-6)


def test_a_genome_lacking_the_gene_gets_the_heads_constant(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out")
    z = _load(tmp_path / "out")
    column = z["logit"][:, list(z["node_ids"]).index(ACCESSORY_NODE)]
    absent = np.array([ACCESSORY_NODE not in cohort["vectors"][g] for g in cohort["ids"]])
    is_train = z["split"] == "train"
    assert absent[is_train].any() and absent[~is_train].any()
    assert np.unique(column[absent & ~is_train]).size == 1, "one full-fit head, one value for a zero vector"
    assert np.unique(column[absent & is_train]).size <= 5, "one value per fold's head"
    assert np.unique(column[~absent]).size > 5, "carriers are scored on their own vectors"


def test_the_floor_is_measured_on_train_and_a_node_only_holdout_carries_never_enters(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out", min_prevalence=0.0)  # the widest band: every node a train genome carries
    nodes = set(_load(tmp_path / "out")["node_ids"].tolist())
    assert HOLDOUT_ONLY_NODE not in nodes, "every holdout genome carries it; no train genome does"
    assert {RARE_BASE + i for i in range(SPLIT_SIZES["train"])} <= nodes, "train's private nodes are in the band"
    assert not any(RARE_BASE + i in nodes for i in range(SPLIT_SIZES["train"], len(cohort["ids"])))


def test_named_nodes_replace_the_band_and_an_unknown_one_is_refused(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out", min_prevalence=0.99, nodes=[SIGNAL_NODE])
    assert list(_load(tmp_path / "out")["node_ids"]) == [SIGNAL_NODE]
    with pytest.raises(ValueError, match="no train genome"):
        _run(cohort, tmp_path / "other", nodes=[HOLDOUT_ONLY_NODE])


def test_each_penalty_has_its_own_file_and_a_stronger_one_shrinks_the_scores(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out", c=1.0)
    _run(cohort, tmp_path / "out", c=0.001)
    weak, strong = _load(tmp_path / "out", 1.0), _load(tmp_path / "out", 0.001)
    assert layer1.scores_path(tmp_path / "out", DRUG, 0.001).name == f"per_node_cross_fit_logits_{DRUG}_c0.001.npz"
    assert strong["logit"].std() < 0.5 * weak["logit"].std()


def test_a_second_cohort_cannot_overwrite_the_first(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out")
    table = cohort["split_table"].read_text().splitlines()
    cohort["split_table"].write_text("\n".join(table[:-1]) + "\n")  # a different table at the same path
    with pytest.raises(ValueError, match="Two cohorts cannot share"):
        _run(cohort, tmp_path / "out")


# ---------------------------------------------------------------------------------------------------
# the matrix against a second build of the same heads
# ---------------------------------------------------------------------------------------------------
def _verify(cohort: dict, out_dir: Path, nodes: list[int]) -> dict:
    from bacpredict.engine.segment_amr_lr import verify_per_node_cross_fit_scores as verify

    return verify.run(scores=layer1.scores_path(out_dir, DRUG, 0.1), split_table=cohort["split_table"],
                      nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"], nodes=nodes)


def test_a_second_build_of_the_same_heads_agrees_genome_by_genome(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out")
    report = _verify(cohort, tmp_path / "out", [SIGNAL_NODE, ACCESSORY_NODE])

    assert report["passed"] and report["faults"] == []
    assert [n["within_tolerance"] for n in report["nodes"]] == [True, True]
    assert all(n["max_abs_logit_difference"] < 1e-4 for n in report["nodes"])
    assert report["nodes"][1]["genomes_lacking_the_node"] > 0, "the absent genomes were compared too"
    assert report["n_genomes_in_matrix"] == SPLIT_SIZES and report["n_nodes_in_matrix"] == 3
    table = pd.DataFrame(report["aurocs"])
    assert set(table["source"]) == {"matrix", "second_build_float32", "second_build_float64_one_batch",
                                    "second_build_float64_as_the_record"}
    assert (table["quantity"] == "two-gene fit, layer 2 on validate").sum() == 2, "holdout and holdout_st"
    assert json.loads(layer1.scores_path(tmp_path / "out", DRUG, 0.1).with_suffix(".verification.json").read_text())["passed"]


def test_a_column_moved_to_another_genome_fails_the_check(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out")
    path = layer1.scores_path(tmp_path / "out", DRUG, 0.1)
    z = dict(np.load(path))
    col = list(z["node_ids"]).index(SIGNAL_NODE)
    scored = np.flatnonzero(z["split"] != "train")
    z["logit"][scored, col] = np.roll(z["logit"][scored, col], 1)  # every scored genome gets its neighbour's score
    np.savez(path, **z)
    report = _verify(cohort, tmp_path / "out", [SIGNAL_NODE, NOISE_NODE])
    assert not report["passed"]
    assert [n["within_tolerance"] for n in report["nodes"]] == [False, True]
    assert f"node {SIGNAL_NODE}" in report["faults"][0]


# ---------------------------------------------------------------------------------------------------
# a resample's fit set, and folds grouped by lineage
# ---------------------------------------------------------------------------------------------------

def _st_column(cohort: dict, per_st: int = 4) -> None:
    """Give the split table an st_key, lineages of ``per_st`` genomes within each split."""
    frame = pd.read_csv(cohort["split_table"])
    frame["st_key"] = [f"paeruginosa:{i // per_st}" for i in range(len(frame))]
    frame.to_csv(cohort["split_table"], index=False)


def test_a_fit_set_moves_the_rest_of_train_to_train_heldout(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    train = [g for g in cohort["ids"] if cohort["split_of"][g] == "train"]
    fit = train[:24]
    _run(cohort, tmp_path / "out", fit_ids=fit, tag="r0")
    got = dict(np.load(layer1.scores_path(tmp_path / "out", DRUG, 0.1, "r0")))
    by_split = dict(zip(got["sample_ids"], got["split"], strict=True))
    assert {by_split[g] for g in fit} == {"train"}
    assert {by_split[g] for g in train[24:]} == {"train_heldout"}, (
        "train genomes the resample did not draw are scored, never fitted on"
    )
    assert sorted(got["sample_ids"]) == sorted(cohort["ids"]), "no genome is dropped from the matrix"


def test_a_resample_and_the_full_run_offer_layer_2_the_same_genes(tmp_path: Path):
    """The prevalence band is measured over all of train, so selection frequencies share a denominator."""
    cohort = _build_cohort(tmp_path)
    train = [g for g in cohort["ids"] if cohort["split_of"][g] == "train"]
    full = _run(cohort, tmp_path / "full")
    part = _run(cohort, tmp_path / "part", fit_ids=train[:22], tag="r0")
    assert full["n_nodes_fitted"] == part["n_nodes_fitted"]
    assert np.array_equal(_load(tmp_path / "full")["node_ids"],
                          dict(np.load(layer1.scores_path(tmp_path / "part", DRUG, 0.1, "r0")))["node_ids"])


def test_a_fit_id_that_is_not_a_train_genome_is_refused(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    with pytest.raises(ValueError, match="are not train genomes"):
        _run(cohort, tmp_path / "out", fit_ids=["HO00"], tag="bad")


def test_a_tag_keeps_a_variant_out_of_the_records_own_file(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _run(cohort, tmp_path / "out")
    _run(cohort, tmp_path / "out", fold_group_column=None, tag="variant")
    assert layer1.scores_path(tmp_path / "out", DRUG, 0.1).exists()
    assert layer1.scores_path(tmp_path / "out", DRUG, 0.1, "variant").exists()


def test_grouped_folds_are_recorded_and_change_the_out_of_fold_scores(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    _st_column(cohort)
    plain = _run(cohort, tmp_path / "plain")
    grouped = _run(cohort, tmp_path / "grouped", fold_group_column="st_key", tag="stfolds")
    assert plain["fold_group_column"] is None and plain["n_fold_groups"] is None
    assert grouped["fold_group_column"] == "st_key" and grouped["n_fold_groups"] == 10
    a = _load(tmp_path / "plain")
    b = dict(np.load(layer1.scores_path(tmp_path / "grouped", DRUG, 0.1, "stfolds")))
    train_rows = a["split"] == "train"
    assert not np.allclose(a["logit"][train_rows], b["logit"][train_rows]), (
        "grouping the folds must change which head scored each train genome"
    )
    assert np.allclose(a["logit"][~train_rows], b["logit"][~train_rows]), (
        "the full-fit head is the same either way, so every scored genome keeps its logit"
    )


def test_a_misspelt_fold_group_column_is_refused(tmp_path: Path):
    cohort = _build_cohort(tmp_path)
    with pytest.raises(ValueError, match="no 'lineage' column"):
        _run(cohort, tmp_path / "out", fold_group_column="lineage", tag="x")


def test_a_mirror_gives_layer_1_the_same_matrix_as_scanning_every_genome(tmp_path: Path):
    """The whole point of the node-major mirror: the same numbers, read a different way.

    The cohort fixture writes float32, which the mirror refuses, so it is rewritten here at bfloat16 —
    which is what every real store holds anyway — and both paths are run over that one store.
    """
    pytest.importorskip("torch")
    import torch

    from bacpredict.engine.embedding import node_major_store

    cohort = _build_cohort(tmp_path)
    for pt in sorted(cohort["embed_dir"].glob("*_esm_embeddings.pt")):
        obj = torch.load(pt, map_location="cpu", weights_only=True)
        obj["protein_embeddings"] = obj["protein_embeddings"].to(torch.bfloat16)
        torch.save(obj, pt)

    scanned = _run(cohort, tmp_path / "scan")
    node_major_store.build(nuna_assignments=cohort["nuna"], embed_dir=cohort["embed_dir"],
                           out_dir=tmp_path / "mirrors", name="esm", genomes=cohort["ids"],
                           nodes_per_shard=2)
    mirrored = _run(cohort, tmp_path / "mirror", node_store=[tmp_path / "mirrors" / "esm"])

    a, b = _load(tmp_path / "scan"), _load(tmp_path / "mirror")
    np.testing.assert_array_equal(a["node_ids"], b["node_ids"])
    np.testing.assert_array_equal(a["sample_ids"], b["sample_ids"])
    np.testing.assert_array_equal(a["split"], b["split"])
    np.testing.assert_array_equal(a["n_train_carriers"], b["n_train_carriers"])
    np.testing.assert_array_equal(a["logit"], b["logit"]), "bit for bit, or the mirror is not the store"
    assert scanned["node_store"] is None
    assert mirrored["node_store"] == [str(tmp_path / "mirrors" / "esm")]
