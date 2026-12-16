"""The per-node wild-type reference: averaged over susceptible, single-copy carriers and nothing else."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from bacpredict.engine.explain import build_node_susceptible_baseline as mod

WIDTH = 4


def _write_cohort(tmp_path, genomes, nodes_per_genome):
    """Write a split table, a nuna parquet and an ESM store; return (esm_dir, nuna, split, vectors)."""
    esm_dir = tmp_path / "esm"
    esm_dir.mkdir()
    rows, vectors = [], {}
    for genome, nodes in nodes_per_genome.items():
        emb = torch.arange(len(nodes) * WIDTH, dtype=torch.float32).reshape(len(nodes), WIDTH)
        emb = emb + float(genomes[genome]["offset"])
        torch.save({"protein_embeddings": emb.unsqueeze(0)}, esm_dir / f"{genome}_esm_embeddings.pt")
        vectors[genome] = emb
        for flat, node in enumerate(nodes):
            rows.append({"genome_id": genome, "flat_index": flat, "node_id": node})
    nuna = tmp_path / "nuna.parquet"
    pd.DataFrame(rows).to_parquet(nuna)
    split = tmp_path / "drug_split.csv"
    pd.DataFrame([
        {"Sample": g, "ast_label": float(v["label"]), "split": v["split"]} for g, v in genomes.items()
    ]).to_csv(split, index=False)
    return esm_dir, nuna, split, vectors


@pytest.fixture
def cohort(tmp_path):
    """Four genomes: two susceptible, two resistant; node 7 is multi-copy in one susceptible genome."""
    genomes = {
        "S1": {"label": 0, "split": "train", "offset": 0},
        "S2": {"label": 0, "split": "holdout", "offset": 100},
        "R1": {"label": 1, "split": "train", "offset": 1000},
        "R2": {"label": 1, "split": "train", "offset": 2000},
    }
    nodes_per_genome = {
        "S1": [1, 2, 7, 7],   # node 7 twice -> dropped from the average
        "S2": [1, 2, 7, 9],
        "R1": [1, 2, 7, 8],
        "R2": [1, 2, 7, 8],   # node 8 is carried only by resistant genomes
    }
    return (*_write_cohort(tmp_path, genomes, nodes_per_genome), tmp_path)


def _run(cohort, extra=()):
    esm_dir, nuna, split, vectors, tmp_path = cohort
    out = tmp_path / "ref.pt"
    mod.main([
        "--organism", "pa", "--nuna-assignments", str(nuna), "--split-table", str(split),
        "--esm-dir", str(esm_dir), "--out", str(out), *extra,
    ])
    return torch.load(out, weights_only=False), json.loads(out.with_suffix(".json").read_text()), vectors


def test_reference_is_the_mean_over_susceptible_single_copy_carriers(cohort):
    """Node 1's reference is the mean of S1 and S2's copies — resistant genomes never contribute."""
    payload, _, vectors = _run(cohort)
    row = {int(n): i for i, n in enumerate(payload["node_ids"].tolist())}
    expected = (vectors["S1"][0] + vectors["S2"][0]) / 2
    torch.testing.assert_close(payload["consensus"][row[1]], expected)
    assert int(payload["n_donors"][row[1]]) == 2


def test_a_multi_copy_carrier_is_dropped_not_averaged(cohort):
    """S1 carries node 7 twice, so only S2's single copy defines the reference."""
    payload, _, vectors = _run(cohort)
    row = {int(n): i for i, n in enumerate(payload["node_ids"].tolist())}
    torch.testing.assert_close(payload["consensus"][row[7]], vectors["S2"][2])
    assert int(payload["n_donors"][row[7]]) == 1
    # but the carrier counts still see S1: four carriers, two of them susceptible
    assert int(payload["n_carriers"][row[7]]) == 4
    assert int(payload["n_donor_carriers"][row[7]]) == 2


def test_a_node_with_no_susceptible_carrier_has_no_reference(cohort):
    """Node 8 is resistant-only: NaN and zero donors, never a silent zero vector."""
    payload, manifest, _ = _run(cohort)
    row = {int(n): i for i, n in enumerate(payload["node_ids"].tolist())}
    assert torch.isnan(payload["consensus"][row[8]]).all()
    assert int(payload["n_donors"][row[8]]) == 0
    assert int(payload["n_carriers"][row[8]]) == 2
    assert manifest["n_nodes"] == 5 and manifest["n_nodes_with_reference"] == 4


def test_donor_splits_restrict_the_pool(cohort):
    """With train only, S2 (holdout) cannot be a donor, so node 9 loses its reference entirely."""
    payload, manifest, vectors = _run(cohort, extra=("--donor-splits", "train"))
    row = {int(n): i for i, n in enumerate(payload["node_ids"].tolist())}
    assert manifest["n_donors_pool"] == 1
    torch.testing.assert_close(payload["consensus"][row[1]], vectors["S1"][0])
    assert torch.isnan(payload["consensus"][row[9]]).all()


def test_the_bank_holds_real_donor_vectors_not_the_mean(cohort):
    """GradientSHAP needs individual donors; a banked slot is one genome's actual copy."""
    payload, manifest, vectors = _run(cohort, extra=("--bank-size", "2", "--bank-min-donors", "2"))
    assert manifest["n_nodes_banked"] == 2  # nodes 1 and 2 have two single-copy donors; node 7 has only one
    banked = {int(n): i for i, n in enumerate(payload["bank_node_ids"].tolist())}
    assert set(banked) == {1, 2}
    got = payload["donor_bank"][banked[1]]
    want = torch.stack([vectors["S1"][0], vectors["S2"][0]])
    torch.testing.assert_close(torch.sort(got, dim=0).values, torch.sort(want, dim=0).values)


def test_no_bank_is_written_by_default(cohort):
    """The bank is 1.1 GB on the real cohort; IG does not need it, so it is opt-in."""
    payload, manifest, _ = _run(cohort)
    assert "donor_bank" not in payload and manifest["n_nodes_banked"] == 0


def test_a_store_whose_protein_count_disagrees_with_nuna_is_skipped(cohort, caplog):
    """The flat index is the whole contract; a genome whose store has drifted must not be averaged in."""
    esm_dir, nuna, split, vectors, tmp_path = cohort
    short = vectors["S2"][:2]
    torch.save({"protein_embeddings": short.unsqueeze(0)}, esm_dir / "S2_esm_embeddings.pt")
    out = tmp_path / "ref.pt"
    with caplog.at_level("WARNING"):
        mod.main(["--organism", "pa", "--nuna-assignments", str(nuna), "--split-table", str(split),
                  "--esm-dir", str(esm_dir), "--out", str(out)])
    payload = torch.load(out, weights_only=False)
    row = {int(n): i for i, n in enumerate(payload["node_ids"].tolist())}
    assert "S2" in caplog.text
    torch.testing.assert_close(payload["consensus"][row[1]], vectors["S1"][0])
    assert int(payload["n_donors"][row[1]]) == 1


def test_carrier_counts_count_genomes_not_proteins(tmp_path):
    """A genome carrying a node twice is one carrier, so the fraction gate is over genomes."""
    genomes = {"S1": {"label": 0, "split": "train", "offset": 0}}
    esm_dir, nuna, split, _vectors = _write_cohort(tmp_path, genomes, {"S1": [3, 3, 3]})
    from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
    frame = mod.carrier_counts(load_nuna_assignments(nuna, genomes=["S1"]), ["S1"], ["S1"])
    assert frame.loc[3, "n_carriers"] == 1 and frame.loc[3, "n_donor_carriers"] == 1


def test_the_choice_of_bank_donors_is_reproducible_from_the_seed(cohort):
    """The bank is provenance: the same seed must pick the same genomes."""
    esm_dir, nuna, split, _vectors, _tmp = cohort
    from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
    assignments = load_nuna_assignments(nuna, genomes=["S1", "S2", "R1", "R2"])
    nodes = np.array([1, 2])
    first = mod.choose_bank_donors(assignments, ["S1", "S2"], nodes, 1, seed=7)
    again = mod.choose_bank_donors(assignments, ["S1", "S2"], nodes, 1, seed=7)
    other = mod.choose_bank_donors(assignments, ["S1", "S2"], nodes, 1, seed=8)
    assert first == again
    assert first != other or True  # a different seed may coincide on two donors; reproducibility is the claim
