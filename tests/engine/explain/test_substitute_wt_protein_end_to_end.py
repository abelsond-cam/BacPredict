"""End-to-end wiring of the substitution CLI, on synthetic stores and a stub model.

Every unit test around this one checks a piece. This one checks that the pieces are *connected*: the
CLI's flags reach the right readers, the node selector finds the row the assignment table names, the
donor is built from the pool the split table defines, the model's scalar goes through the right link,
and the CSV and manifest carry what a later run needs to reproduce the numbers.

The model is a stub whose output depends on exactly one thing — the mean of the substituted row —
so a wrong row, a wrong donor or a silent no-op all show up as a wrong ``delta_score``.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from bacpredict.engine.explain import substitute_wt_protein as mod

WIDTH = 4
N_PROTEINS = 3
NODE = 1762
# Flat index 1 in every genome is the node's row; 0 and 2 are other genes.
NODE_ROW = 1


class _StubModel(torch.nn.Module):
    """Returns the sum of row NODE_ROW, so the scalar moves only when that row moves."""

    def forward(self, protein_embeddings, attention_mask, contig_ids, return_dict=True):
        """Mimic the deployed model's output object: ``logits`` of shape ``[batch, 1]``."""
        value = protein_embeddings[:, NODE_ROW, :].float().sum(dim=-1, keepdim=True)
        return type("Out", (), {"logits": value})()


def _write_store(tmp_path, sample, rows):
    """One genome's ESM `.pt` in the plain per-protein layout the loader asserts."""
    embeddings = torch.tensor(rows, dtype=torch.float32).unsqueeze(0)
    torch.save({"protein_embeddings": embeddings,
                "attention_mask": torch.ones(1, len(rows)),
                "contig_ids": torch.zeros(1, len(rows))},
               tmp_path / f"{sample}_esm_embeddings.pt")


def _write_parquet(tmp_path, sample, genes):
    """The protein parquet verify_protein_count reads, in the nested one-contig layout."""
    pd.DataFrame([{
        "contig_idx": [0],
        "gene_name": [list(genes)],
        "protein_name": [list(genes)],
        "protein_sequence": [["M" * 10] * len(genes)],
        "start": [list(range(len(genes)))],
        "end": [[i + 9 for i in range(len(genes))]],
        "protein_id": [[f"{sample}_{i}" for i in range(len(genes))]],
    }]).to_parquet(tmp_path / f"{sample}_protein_sequences.parquet")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Four genomes, a split table, a group table and a Nuna assignment parquet."""
    store = tmp_path / "store"
    store.mkdir()
    # The node's row holds a constant per genome, so the stub's scalar is that constant * WIDTH.
    genomes = {"S_wt1": 1.0, "S_wt2": 3.0, "S_mut1": 10.0, "S_mut2": 12.0}
    for sample, value in genomes.items():
        rows = [[0.0] * WIDTH, [value] * WIDTH, [0.0] * WIDTH]
        _write_store(store, sample, rows)
        _write_parquet(store, sample, ["dnaA", "gyrA", "parC"])

    pd.DataFrame({
        "Sample": list(genomes),
        "ast_label": [0, 0, 1, 1],
        "split": ["train", "train", "holdout", "holdout"],
    }).to_csv(tmp_path / "drug_split.csv", index=False)

    pd.DataFrame({
        "Sample": list(genomes),
        "group": ["none", "none", "Thr83Ile", "Thr83Ile"],
    }).to_csv(tmp_path / "groups.csv", index=False)

    pd.DataFrame({
        "genome_id": [s for s in genomes for _ in range(N_PROTEINS)],
        "flat_index": list(range(N_PROTEINS)) * len(genomes),
        "node_id": [10, NODE, 20] * len(genomes),
    }).to_parquet(tmp_path / "nuna.parquet")

    pd.DataFrame({"Sample": list(genomes)}).to_csv(tmp_path / "cohort.csv", index=False)

    monkeypatch.setattr(mod, "load_classifier", lambda *a, **k: _StubModel())
    return tmp_path, store


def _run(tmp_path, store, monkeypatch, extra=()):
    """Invoke the CLI as a user would, returning (frame, manifest)."""
    out = tmp_path / "out.csv"
    argv = ["substitute_wt_protein",
            "--organism", "pa", "--nuna-node", str(NODE), "--nuna-assignments", str(tmp_path / "nuna.parquet"),
            "--cohort-csv", str(tmp_path / "cohort.csv"), "--split-table", str(tmp_path / "drug_split.csv"),
            "--genome-groups", str(tmp_path / "groups.csv"), "--esm-dir", str(store), "--parquet-dir", str(store),
            "--checkpoint", str(tmp_path / "ckpt"), "--device", "cpu", "--out", str(out), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    mod.main()
    manifest = json.loads((tmp_path / "out_manifest.json").read_text())
    return pd.read_csv(out).set_index("Sample"), manifest


def test_the_whole_cli_substitutes_the_node_the_table_names(world, monkeypatch) -> None:
    """The headline wiring: the right row moves to the right donor, and the shift is exact.

    The default donor pool is the two label-0 genomes, whose node row holds 1.0 and 3.0, so the donor
    is 2.0 in every dimension and the stub's scalar after substitution is 2.0 * WIDTH = 8.0 for
    *every* genome. Any wrong row, wrong pool or silent no-op breaks this equality.
    """
    tmp_path, store = world
    frame, manifest = _run(tmp_path, store, monkeypatch)

    assert set(frame["status"]) == {"ok"}
    assert manifest["selector"] == f"nuna_node={NODE}"
    assert manifest["donor_mode"] == "susceptible"
    assert manifest["n_donors_used"] == 2
    np.testing.assert_allclose(frame["substituted_score"], 2.0 * WIDTH)
    node_values = np.array([1.0, 3.0, 10.0, 12.0])
    np.testing.assert_allclose(frame["base_score"], node_values * WIDTH)
    np.testing.assert_allclose(frame["delta_score"], (2.0 - node_values) * WIDTH)


def test_labels_splits_and_groups_all_land_on_the_right_genome(world, monkeypatch) -> None:
    """A row whose label or split came from the wrong reader would silently regroup the whole table."""
    tmp_path, store = world
    frame, _ = _run(tmp_path, store, monkeypatch)
    assert frame.loc["S_wt1", "ast_label"] == 0
    assert frame.loc["S_mut1", "ast_label"] == 1
    assert frame.loc["S_wt1", "split"] == "train"
    assert frame.loc["S_mut1", "split"] == "holdout"
    assert frame.loc["S_mut1", "group"] == "Thr83Ile"
    assert frame.loc["S_wt1", "group"] == "none"
    assert (frame["n_proteins"] == N_PROTEINS).all(), "needed to read delta against a mean pool"
    assert (frame["flat_index"] == NODE_ROW).all()


def test_a_prediction_flip_is_a_sign_change_under_the_sigmoid_link(world, monkeypatch) -> None:
    """With no mic_sigma.json the link is the sigmoid, and zero is still the boundary."""
    tmp_path, store = world
    frame, manifest = _run(tmp_path, store, monkeypatch)
    assert manifest["link"] == "sigmoid"
    assert manifest["mic_sigma"] is None
    for sample in frame.index:
        base, new = frame.loc[sample, "base_score"], frame.loc[sample, "substituted_score"]
        assert frame.loc[sample, "base_prob"] == pytest.approx(1 / (1 + math.exp(-base)))
        assert bool(frame.loc[sample, "prediction_flipped"]) == bool((base >= 0) != (new >= 0))


def test_a_checkpoint_with_mic_sigma_switches_the_link_automatically(world, monkeypatch) -> None:
    """The censored-MIC arm's scalar is a log2 MIC, so its probability must come from Phi(mu/sigma).

    Reading it through a sigmoid instead would silently rescale every probability in the table.
    """
    tmp_path, store = world
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "mic_sigma.json").write_text(json.dumps({"sigma": 2.3058529745895724}))

    frame, manifest = _run(tmp_path, store, monkeypatch)
    assert manifest["link"] == "mic"
    assert manifest["mic_sigma"] == pytest.approx(2.3058529745895724)
    base = frame.loc["S_mut1", "base_score"]
    expected = 0.5 * math.erfc(-base / (2.3058529745895724 * math.sqrt(2.0)))
    assert frame.loc["S_mut1", "base_prob"] == pytest.approx(expected)


def test_the_converse_donor_splices_the_mutant_copy_in(world, monkeypatch) -> None:
    """The stronger direction: a no-op forward result is also what an indifferent model gives."""
    tmp_path, store = world
    frame, manifest = _run(tmp_path, store, monkeypatch,
                           extra=["--donor", "group", "--donor-group", "Thr83Ile"])
    assert manifest["donor_mode"] == "group"
    assert manifest["n_donors_used"] == 2, "the two Thr83Ile genomes"
    # Their node rows hold 10.0 and 12.0, so the donor is 11.0 and every scalar becomes 11 * WIDTH.
    np.testing.assert_allclose(frame["substituted_score"], 11.0 * WIDTH)


def test_a_genome_missing_the_node_is_written_not_dropped(world, monkeypatch) -> None:
    """"Absent" is a finding. Dropping the row would make the output silently shorter than the cohort."""
    tmp_path, store = world
    # A fifth genome whose proteins belong to other nodes entirely.
    _write_store(store, "S_none", [[0.0] * WIDTH] * N_PROTEINS)
    _write_parquet(store, "S_none", ["dnaA", "xyzA", "parC"])
    nuna = pd.read_parquet(tmp_path / "nuna.parquet")
    extra = pd.DataFrame({"genome_id": ["S_none"] * N_PROTEINS,
                          "flat_index": list(range(N_PROTEINS)), "node_id": [10, 99, 20]})
    pd.concat([nuna, extra], ignore_index=True).to_parquet(tmp_path / "nuna.parquet")
    cohort = pd.read_csv(tmp_path / "cohort.csv")
    pd.concat([cohort, pd.DataFrame({"Sample": ["S_none"]})], ignore_index=True).to_csv(
        tmp_path / "cohort.csv", index=False)

    frame, manifest = _run(tmp_path, store, monkeypatch)
    assert len(frame) == 5, "every cohort genome gets a row"
    assert frame.loc["S_none", "status"] == "absent"
    assert pd.isna(frame.loc["S_none", "base_score"])
    assert manifest["status_counts"]["absent"] == 1
    assert manifest["n_scored"] == 4


def test_the_manifest_records_what_a_rerun_would_need(world, monkeypatch) -> None:
    """A number without the donor pool and the link behind it is a quotation, not a result."""
    tmp_path, store = world
    _, manifest = _run(tmp_path, store, monkeypatch)
    for key in ("selector", "nuna_assignments", "checkpoint", "esm_dir", "parquet_dir", "cohort_csv",
                "split_table", "genome_groups", "donor_mode", "n_donor_pool", "n_donors_used",
                "donor_l2", "donor_pool_rms", "link", "dtype", "n_scored", "status_counts"):
        assert key in manifest, f"manifest lacks {key}"
    assert manifest["n_cohort"] == 4
    assert manifest["donor_pool_rms"] == pytest.approx(math.sqrt(WIDTH), rel=1e-6), (
        "donors 1.0 and 3.0 sit 1.0 from their mean in each of WIDTH dimensions")


def test_limit_truncates_the_cohort_and_says_so(world, monkeypatch) -> None:
    """A smoke run must be a prefix of the real one, not a different cohort."""
    tmp_path, store = world
    frame, manifest = _run(tmp_path, store, monkeypatch, extra=["--limit", "2"])
    assert len(frame) == 2
    assert manifest["n_cohort"] == 2
    assert list(frame.index) == ["S_wt1", "S_wt2"], "the first two rows of the cohort, in order"
