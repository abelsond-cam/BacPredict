"""Tests for the gene-subset arm — pooling a SET of Nuna nodes into one vector, then one head.

Nothing is monkeypatched. A tiny cohort is written to disk as a real ESM store plus a real Nuna
assignment parquet and driven through the whole chain, because the value of this arm rests entirely on
row *i* of the store being protein *i* of the assignment table — the one thing a mocked test cannot hold.

The mechanical tests assert exact vectors rather than AUROCs: the denominator rule and the
multi-copy rule are arithmetic, and arithmetic should be pinned as arithmetic.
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

import bacpredict.engine.segment_amr_lr.node_set_mean_lr as nsm  # noqa: E402

DIM = 6
DRUG = "ciprofloxacin"
SIGNAL_NODE, NOISE_NODE, ACC_NODE = 1762, 2204, 3116


def _write_genome(embed_dir: Path, sample: str, vecs: np.ndarray) -> None:
    """One genome's ESM store file, in the layout `generate_embeddings` writes."""
    t = torch.from_numpy(vecs.astype(np.float32))
    torch.save(
        {"protein_embeddings": t.unsqueeze(0),
         "attention_mask": torch.ones(1, len(vecs)), "contig_ids": torch.zeros(1, len(vecs))},
        embed_dir / f"{sample}_esm_embeddings.pt",
    )


def _build_cohort(tmp_path: Path, n: int = 40, *, signal: float = 6.0, noise_scale: float = 1.0) -> dict:
    """A cohort where one node carries the label, one is noise, and one is accessory.

    Every genome holds ``NOISE_NODE`` then ``SIGNAL_NODE``; half of them also hold ``ACC_NODE``. Only
    the ``SIGNAL_NODE`` row is shifted by class, so a head reading the right rows separates and a head
    reading a neighbour cannot. ``signal`` and ``noise_scale`` set how separable it is — a weak signal
    against loud noise is what makes a dilution visible rather than saturated at 1.0.
    """
    rng = np.random.default_rng(0)
    ids = [f"R{i}" for i in range(n // 2)] + [f"S{i}" for i in range(n // 2)]
    label_map = {s: int(s.startswith("R")) for s in ids}
    embed_dir = tmp_path / "esm"
    embed_dir.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, int, int]] = []
    for i, g in enumerate(ids):
        carries_acc = i % 2 == 0
        n_prot = 3 if carries_acc else 2
        vecs = rng.normal(size=(n_prot, DIM)) * noise_scale
        vecs[1, 0] += signal if label_map[g] else -signal  # the signal lives on flat index 1 only
        _write_genome(embed_dir, g, vecs)
        rows += [(g, 0, NOISE_NODE), (g, 1, SIGNAL_NODE)]
        if carries_acc:
            rows.append((g, 2, ACC_NODE))

    nuna = tmp_path / "nuna.parquet"
    pd.DataFrame(rows, columns=["genome_id", "flat_index", "node_id"]).to_parquet(nuna)

    split_of = {s: ("train" if i % 2 == 0 else "holdout") for i, s in enumerate(ids)}
    split_table = tmp_path / f"{DRUG}_split.csv"
    split_table.write_text(
        "Sample,ast_label,split\n" + "".join(f"{s},{label_map[s]},{split_of[s]}\n" for s in ids)
    )
    return {"ids": ids, "label_map": label_map, "embed_dir": embed_dir,
            "nuna": nuna, "split_table": split_table}


def _features(c: dict, nodes, denominator: str, ids=None, combine: str = "mean"):
    from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments

    sample_ids = ids if ids is not None else c["ids"]
    assignments = load_nuna_assignments(c["nuna"], genomes=sample_ids)
    return nsm.build_set_mean_features(
        sample_ids, assignments, c["embed_dir"], store_kind="esm", nodes=nodes,
        denominator=denominator, combine=combine,
    )


# --------------------------------------------------------------------------------------- mechanics


def test_fixed_denominator_divides_by_the_set_size_and_present_by_what_is_carried(tmp_path: Path):
    """The two rules differ exactly where a genome carries some of the set, and agree where it carries all.

    This is the whole of §6: under ``fixed`` an absent gene shrinks the vector toward the origin, so
    presence is encoded; under ``present`` it is not.
    """
    c = _build_cohort(tmp_path)
    with_acc, without_acc = c["ids"][0], c["ids"][1]  # i even carries ACC_NODE, i odd does not
    nodes = [SIGNAL_NODE, ACC_NODE]

    fixed = _features(c, nodes, "fixed").frame
    present = _features(c, nodes, "present").frame

    # carries only SIGNAL of the two: fixed halves it, present does not -> present == 2 x fixed
    np.testing.assert_allclose(present.loc[without_acc], 2 * fixed.loc[without_acc], rtol=1e-5)
    # carries both: both rules divide by 2
    np.testing.assert_allclose(present.loc[with_acc], fixed.loc[with_acc], rtol=1e-5)


def test_a_single_node_set_is_the_nodes_own_vector(tmp_path: Path):
    """|S| = 1: the pooled vector is that node's row itself, under either denominator."""
    c = _build_cohort(tmp_path)
    sample = c["ids"][0]
    raw = torch.load(c["embed_dir"] / f"{sample}_esm_embeddings.pt", map_location="cpu")
    signal_row = raw["protein_embeddings"].squeeze(0)[1].numpy()  # flat index 1 == SIGNAL_NODE

    for denominator in ("fixed", "present"):
        pooled = _features(c, [SIGNAL_NODE], denominator).frame.loc[sample].to_numpy()
        np.testing.assert_allclose(pooled, signal_row, rtol=1e-5)


def test_a_genome_carrying_none_of_the_set_gets_zeros_and_is_counted_not_dropped(tmp_path: Path):
    """Absence is a zero vector — the set-valued form of impute_absent_zero — and it is reported."""
    c = _build_cohort(tmp_path)
    feats = _features(c, [ACC_NODE], "fixed")
    without_acc = [s for i, s in enumerate(c["ids"]) if i % 2 == 1]

    assert feats.n_empty == len(without_acc)
    assert len(feats.frame) == len(c["ids"]), "an absent genome keeps its row rather than vanishing"
    for sample in without_acc:
        np.testing.assert_array_equal(feats.frame.loc[sample].to_numpy(), np.zeros(DIM, dtype=np.float32))
        assert feats.present_counts[sample] == 0


def test_all_nodes_is_the_plain_genome_mean(tmp_path: Path):
    """The comparator arm must be the mask-normalised genome mean — what the Bacformer head computes."""
    c = _build_cohort(tmp_path)
    sample = c["ids"][0]
    raw = torch.load(c["embed_dir"] / f"{sample}_esm_embeddings.pt", map_location="cpu")
    expected = raw["protein_embeddings"].squeeze(0).numpy().mean(axis=0)

    feats = _features(c, None, "fixed")
    np.testing.assert_allclose(feats.frame.loc[sample].to_numpy(), expected, rtol=1e-5)
    assert feats.present_counts[sample] == 3


def test_a_multi_copy_node_is_averaged_before_it_is_summed(tmp_path: Path):
    """A node carried twice contributes ONE vector, not two — so a duplicate cannot outvote the set."""
    node_ids = np.array([7, 7, 9])
    emb = np.array([[1.0, 0.0], [3.0, 0.0], [10.0, 0.0]], dtype=np.float32)

    total, n_present, averaged = nsm._pool_one_genome(node_ids, emb, np.array([7, 9]))
    assert averaged is True and n_present == 2
    np.testing.assert_allclose(total, [2.0 + 10.0, 0.0])  # mean(1,3) + 10, not 1+3+10

    single, n_single, used = nsm._pool_one_genome(np.array([7, 9]), emb[1:], np.array([7, 9]))
    assert used is False and n_single == 2
    np.testing.assert_allclose(single, [13.0, 0.0])


def test_a_store_whose_row_count_disagrees_with_the_table_is_skipped_not_read(tmp_path: Path):
    """The flat-order guard. A misaligned genome must never be pooled — every node would shift."""
    c = _build_cohort(tmp_path)
    broken = c["ids"][0]
    rng = np.random.default_rng(1)
    _write_genome(c["embed_dir"], broken, rng.normal(size=(9, DIM)))  # table says 3 proteins, store says 9

    feats = _features(c, [SIGNAL_NODE], "fixed")
    assert broken in feats.unreadable
    assert broken not in feats.frame.index
    assert len(feats.frame) == len(c["ids"]) - 1


# ------------------------------------------------------------------------------------- end to end


def test_the_signal_node_separates_and_a_noise_node_does_not(tmp_path: Path):
    """The whole chain: split table -> assignment -> store rows -> pooled vector -> pinned head."""
    c = _build_cohort(tmp_path)
    signal = nsm.run(split_table=c["split_table"], nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
                     out_dir=tmp_path / "signal", drug=DRUG, arm="pool_signal", nodes=[SIGNAL_NODE])
    noise = nsm.run(split_table=c["split_table"], nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
                    out_dir=tmp_path / "noise", drug=DRUG, arm="pool_noise", nodes=[NOISE_NODE])

    assert signal.loc[signal["readout"] == "holdout", "auroc"].iloc[0] > 0.9
    assert noise.loc[noise["readout"] == "holdout", "auroc"].iloc[0] < 0.8


def test_pooling_the_signal_with_noise_dilutes_it(tmp_path: Path):
    """The dilution hypothesis, as arithmetic: a mean over more genes weights the determinant less.

    The cohort is deliberately *hard* — a weak signal against loud noise — because on an easy one every
    arm saturates at 1.0 and the comparison proves nothing. Not a claim about any real cohort; it pins
    the mechanism the arms exist to measure.
    """
    c = _build_cohort(tmp_path, n=120, signal=1.2, noise_scale=3.0)
    alone = nsm.run(split_table=c["split_table"], nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
                    out_dir=tmp_path / "alone", drug=DRUG, arm="pool_signal", nodes=[SIGNAL_NODE])
    diluted = nsm.run(split_table=c["split_table"], nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
                      out_dir=tmp_path / "diluted", drug=DRUG, arm="pool_all", all_nodes=True)

    a = alone.loc[alone["readout"] == "holdout", "auroc"].iloc[0]
    d = diluted.loc[diluted["readout"] == "holdout", "auroc"].iloc[0]
    assert 0.5 < d < a < 1.0, f"expected a visible drop, not saturation: alone {a:.3f}, genome mean {d:.3f}"


def test_the_comparator_arm_reports_a_genome_mean_not_a_denominator_rule(tmp_path: Path):
    """--all-nodes chose no node set and applied no denominator rule, so it must not claim either.

    A 0 in ``n_selected_nodes`` would read as "no genes" when it means "all of them", and "fixed" would
    name a rule that never ran.
    """
    c = _build_cohort(tmp_path)
    table = nsm.run(split_table=c["split_table"], nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
                    out_dir=tmp_path / "all", drug=DRUG, arm="pool_allgenes", all_nodes=True)

    assert set(table["denominator"]) == {"genome_mean"}
    assert table["n_selected_nodes"].isna().all()


def test_top_n_selection_ranks_on_the_train_column_never_the_holdout_one(tmp_path: Path):
    """Selection must read the out-of-fold TRAIN column, so the holdout never takes part in it."""
    ranking = tmp_path / "per_node_lr.csv"
    pd.DataFrame({
        "node_id": [SIGNAL_NODE, NOISE_NODE, ACC_NODE],
        f"lr_auroc_{DRUG}": [0.90, 0.55, 0.50],      # train out-of-fold: SIGNAL wins
        f"eval_auroc_{DRUG}": [0.10, 0.99, 0.99],    # holdout, deliberately the opposite order
    }).to_csv(ranking, index=False)

    chosen, provenance = nsm.resolve_nodes(nodes=None, ranking_csv=ranking, top_n=2, drug=DRUG, all_nodes=False)
    assert chosen == sorted([SIGNAL_NODE, NOISE_NODE])
    assert provenance["rank_column"] == f"lr_auroc_{DRUG}"
    assert provenance["score_at_rank_1"] == 0.90 and provenance["score_at_rank_n"] == 0.55

    with pytest.raises(ValueError, match="fewer than"):
        nsm.resolve_nodes(nodes=None, ranking_csv=ranking, top_n=99, drug=DRUG, all_nodes=False)


def test_the_manifest_records_the_node_set_the_store_and_the_split_fingerprint(tmp_path: Path):
    """A result that cannot say which genes, which store and which split table is not quotable."""
    c = _build_cohort(tmp_path)
    out = tmp_path / "out"
    nsm.run(split_table=c["split_table"], nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
            out_dir=out, drug=DRUG, arm="pool_fq", nodes=[SIGNAL_NODE, ACC_NODE],
            denominators=("fixed", "present"))

    manifest = json.loads((out / f"pool_fq_set_mean_lr_{DRUG}_manifest.json").read_text())
    assert manifest["node_ids"] == sorted([SIGNAL_NODE, ACC_NODE])
    assert manifest["store_kind"] == "esm" and manifest["embed_dir"].endswith("esm")
    assert len(manifest["split_table_md5"]) == 32
    assert set(manifest["denominators"]) == {"fixed", "present"}
    assert "LOGREG_KW" in manifest["head"]

    table = pd.read_csv(out / f"pool_fq_set_mean_lr_{DRUG}.csv")
    assert set(table["denominator"]) == {"fixed", "present"}
    assert (table["n_selected_nodes"] == 2).all()


# ------------------------------------------------------------------------- concatenating, not pooling


def test_concat_is_one_block_per_node_in_the_sets_own_order(tmp_path: Path):
    """Column j means the same gene in every genome — which is the whole reason to concatenate."""
    c = _build_cohort(tmp_path)
    sample = c["ids"][0]  # i even: carries SIGNAL, NOISE and ACC
    raw = torch.load(c["embed_dir"] / f"{sample}_esm_embeddings.pt", map_location="cpu")
    rows = raw["protein_embeddings"].squeeze(0).numpy()

    assigned = pd.read_parquet(c["nuna"])
    flat_of = dict(zip(assigned.loc[assigned.genome_id == sample, "node_id"],
                       assigned.loc[assigned.genome_id == sample, "flat_index"], strict=True))

    nodes = [SIGNAL_NODE, NOISE_NODE]  # resolved to sorted order inside the builder
    feats = _features(c, nodes, "fixed", combine="concat")
    dim = rows.shape[1]
    assert feats.frame.shape[1] == len(nodes) * dim

    block = feats.frame.loc[sample].to_numpy()
    for position, node in enumerate(sorted(nodes)):
        np.testing.assert_allclose(block[position * dim:(position + 1) * dim], rows[flat_of[node]], rtol=1e-5)


def test_a_node_a_genome_lacks_leaves_its_block_zero(tmp_path: Path):
    c = _build_cohort(tmp_path)
    without_acc = c["ids"][1]  # i odd does not carry ACC_NODE
    nodes = sorted([SIGNAL_NODE, ACC_NODE])
    feats = _features(c, nodes, "fixed", combine="concat")
    dim = feats.frame.shape[1] // len(nodes)
    position = nodes.index(ACC_NODE)

    block = feats.frame.loc[without_acc].to_numpy()[position * dim:(position + 1) * dim]
    assert not block.any()
    assert feats.present_counts[without_acc] == 1


def test_concat_of_one_node_is_the_same_row_as_the_mean_of_one_node(tmp_path: Path):
    """|S| = 1 leaves nothing to combine, so the two modes must agree exactly."""
    c = _build_cohort(tmp_path)
    mean = _features(c, [SIGNAL_NODE], "fixed").frame
    concat = _features(c, [SIGNAL_NODE], "fixed", combine="concat").frame
    np.testing.assert_allclose(concat.to_numpy(), mean.to_numpy(), rtol=1e-6)


def test_concat_can_represent_what_the_mean_cannot(tmp_path: Path):
    """The mean ties the genes' weights; concat frees them.

    Built so the two genes must be weighted with *opposite* sign to separate the classes — a function
    the tied model cannot express at all, and the concatenated one can. This is §10.1's claim as a test.

    ``signal=0`` makes both genes pure i.i.d. noise, so the label lives **only** in their difference.
    That matters: with a class shift on one gene the mean would score 1.0 too, and the test would pass
    for the wrong reason.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    c = _build_cohort(tmp_path, n=120, signal=0.0)
    ids = c["ids"]

    mean = _features(c, [SIGNAL_NODE, NOISE_NODE], "fixed", ids=ids).frame.loc[ids].to_numpy()
    concat = _features(c, [SIGNAL_NODE, NOISE_NODE], "fixed", ids=ids, combine="concat").frame.loc[ids].to_numpy()
    dim = concat.shape[1] // 2

    # a label that lives in the DIFFERENCE of the two genes' first coordinate. For i.i.d. Gaussians the
    # sum and the difference are independent, so the mean — which keeps only the sum — cannot see it.
    difference = concat[:, 0] - concat[:, dim]
    y = (difference > np.median(difference)).astype(int)

    def auroc(x):
        from sklearn.metrics import roc_auc_score

        xs = StandardScaler().fit_transform(x)
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000).fit(xs, y)
        return roc_auc_score(y, model.predict_proba(xs)[:, 1])

    assert auroc(concat) > 0.95, "concat should recover a difference it has the columns to express"
    assert auroc(mean) < 0.70, "the mean keeps only the sum, which is independent of the difference"


def test_an_unknown_combine_is_refused(tmp_path: Path):
    c = _build_cohort(tmp_path)
    with pytest.raises(ValueError, match="combine must be one of"):
        _features(c, [SIGNAL_NODE], "fixed", combine="sum")


def _with_validate(c: dict, tmp_path: Path) -> Path:
    """The fixture's table re-cut into train/validate/holdout, since a penalty is chosen on validate."""
    ids = c["ids"]
    split_of = {s: ("train", "validate", "holdout")[i % 3] for i, s in enumerate(ids)}
    tmp_path.mkdir(parents=True, exist_ok=True)
    table = tmp_path / f"{DRUG}_split.csv"
    table.write_text(
        "Sample,ast_label,split\n" + "".join(f"{s},{c['label_map'][s]},{split_of[s]}\n" for s in ids)
    )
    return table


def test_the_result_table_records_which_combine_ran_and_how_wide_it_was(tmp_path: Path):
    """A concat row and a mean row are not comparable at a glance, so each must say which it is."""
    c = _build_cohort(tmp_path)
    nodes = [SIGNAL_NODE, NOISE_NODE]
    mean = nsm.run(split_table=c["split_table"], nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
                   out_dir=tmp_path / "m", drug=DRUG, arm="pool_two", nodes=nodes)
    concat = nsm.run(split_table=c["split_table"], nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
                     out_dir=tmp_path / "x", drug=DRUG, arm="concat_two", nodes=nodes, combine="concat")

    assert set(mean["combine"]) == {"mean"} and set(concat["combine"]) == {"concat"}
    assert (mean["n_features"] == DIM).all()
    assert (concat["n_features"] == len(nodes) * DIM).all()
    # neither selected a penalty, so both must say so rather than imply one was chosen
    assert set(mean["c_selected_on"]) == {"pinned"} and set(concat["c_selected_on"]) == {"pinned"}


def test_select_c_chooses_on_validate_and_names_the_penalty_it_used(tmp_path: Path):
    """The penalty is a fitted choice, so it is chosen on validate and written down — never on a read-out."""
    c = _build_cohort(tmp_path, n=90)
    table = _with_validate(c, tmp_path / "sel")
    grid = (0.001, 1.0, 100.0)
    result = nsm.run(split_table=table, nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
                     out_dir=tmp_path / "sel_out", drug=DRUG, arm="pool_signal",
                     nodes=[SIGNAL_NODE], select_c=grid)

    assert set(result["c_selected_on"]) == {"validate"}
    assert set(result["c"]) <= set(grid)
    assert len(set(result["c"])) == 1, "one penalty is chosen per feature set, not per read-out"

    manifest = json.loads((tmp_path / "sel_out" / f"pool_signal_set_mean_lr_{DRUG}_manifest.json").read_text())
    assert manifest["select_c_grid"] == list(grid)


def test_without_select_c_the_pinned_penalty_is_what_runs(tmp_path: Path):
    """The arms of record use LOGREG_KW untouched; the grid must be opt-in, not a quiet default."""
    from bacpredict.engine.segment_amr_lr.fit_lr import LOGREG_KW

    c = _build_cohort(tmp_path, n=90)
    table = _with_validate(c, tmp_path / "pin")
    result = nsm.run(split_table=table, nuna_parquet=c["nuna"], embed_dir=c["embed_dir"],
                     out_dir=tmp_path / "pin_out", drug=DRUG, arm="pool_signal", nodes=[SIGNAL_NODE])

    assert set(result["c"]) == {LOGREG_KW["C"]}
    assert set(result["c_selected_on"]) == {"pinned"}
    manifest = json.loads((tmp_path / "pin_out" / f"pool_signal_set_mean_lr_{DRUG}_manifest.json").read_text())
    assert manifest["select_c_grid"] is None
