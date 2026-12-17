"""Unit tests for the captum gene-ablation stage.

The load-time guards are the point of most of these: an interleaved store or a truncated genome
would not crash, it would silently attribute the wrong gene, which is the failure mode this whole
analysis cannot survive. The toy-model test pins the two conventions the numbers depend on — that a
protein's whole embedding is ablated as one group, and that the stored score is the logit shift.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("torch")
import numpy as np
import pandas as pd
import torch

from bacpredict.engine.explain.gene_attribution import (
    LogitForward,
    delta_probability,
    load_genome,
    shard,
    verify_protein_count,
)


class _ToyOutput:
    """Minimal stand-in for the model output object, carrying only ``logits``."""

    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _ToyModel(torch.nn.Module):
    """A model whose logit is the sum of each protein's first embedding dimension.

    Ablating protein ``t`` therefore shifts the logit by exactly ``protein_embeddings[0, t, 0]``,
    which makes the correct attribution known in closed form.
    """

    def forward(self, protein_embeddings, attention_mask=None, contig_ids=None, return_dict=True):
        """Return the sum of each protein's first embedding dimension as the genome logit."""
        return _ToyOutput(protein_embeddings[:, :, 0].sum(dim=1, keepdim=True))


def _store(tmp_path: Path, name: str, n_proteins: int = 6, width: int = 4, **extra) -> Path:
    """Write a plain per-protein embedding store."""
    store = {
        "protein_embeddings": torch.arange(n_proteins * width, dtype=torch.float32).reshape(1, n_proteins, width),
        "attention_mask": torch.ones(1, n_proteins),
        "contig_ids": torch.zeros(1, n_proteins, dtype=torch.long),
    }
    store.update(extra)
    path = tmp_path / name
    torch.save(store, path)
    return path


def test_ablation_recovers_the_known_logit_shift(tmp_path: Path) -> None:
    """On a model with a closed-form answer, every protein's attribution must match it exactly."""
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome

    inputs = {
        "protein_embeddings": torch.arange(24, dtype=torch.float32).reshape(1, 6, 4),
        "attention_mask": torch.ones(1, 6),
        "contig_ids": torch.zeros(1, 6, dtype=torch.long),
    }
    wrapped = LogitForward(_ToyModel())
    attributions, base_logit = attribute_genome(wrapped, inputs, check_group_constant=True)

    expected = inputs["protein_embeddings"][0, :, 0].numpy().astype(float)
    assert base_logit == pytest.approx(float(expected.sum()))
    np.testing.assert_allclose(attributions, expected, rtol=1e-6, atol=1e-6)


def test_batched_perturbations_give_the_same_answer(tmp_path: Path) -> None:
    """perturbations_per_eval is a throughput knob and must not change a single number."""
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome

    inputs = {
        "protein_embeddings": torch.randn(1, 7, 5),
        "attention_mask": torch.ones(1, 7),
        "contig_ids": torch.zeros(1, 7, dtype=torch.long),
    }
    wrapped = LogitForward(_ToyModel())
    one, base_one = attribute_genome(wrapped, inputs, perturbations_per_eval=1)
    many, base_many = attribute_genome(wrapped, inputs, perturbations_per_eval=4)

    assert base_one == pytest.approx(base_many)
    np.testing.assert_allclose(one, many, rtol=1e-6, atol=1e-6)


def test_interleaved_store_is_rejected(tmp_path: Path) -> None:
    """A bundle-layout store would shift every flat index, so it must fail loudly."""
    path = _store(tmp_path, "bundle.pt", special_tokens_mask=torch.full((1, 6), 4))
    with pytest.raises(ValueError, match="interleaved"):
        load_genome(path, "cpu", torch.float32)


def test_padded_store_is_rejected(tmp_path: Path) -> None:
    """A padded mask means some rows are not proteins; attributing them is meaningless."""
    path = _store(tmp_path, "padded.pt")
    store = torch.load(path, map_location="cpu", weights_only=False)
    store["attention_mask"][0, -2:] = 0
    torch.save(store, path)
    with pytest.raises(ValueError, match="padded attention_mask"):
        load_genome(path, "cpu", torch.float32)


def test_plain_store_loads_with_the_expected_shapes(tmp_path: Path) -> None:
    """The happy path returns exactly the three forward kwargs the model takes."""
    inputs = load_genome(_store(tmp_path, "plain.pt"), "cpu", torch.float32)
    assert set(inputs) == {"protein_embeddings", "attention_mask", "contig_ids"}
    assert inputs["protein_embeddings"].shape == (1, 6, 4)


def test_protein_count_mismatch_is_fatal(tmp_path: Path) -> None:
    """A genome whose embedding and parquet disagree has untrustworthy flat indices."""
    parquet_dir = tmp_path / "protein_sequences"
    parquet_dir.mkdir()
    pd.DataFrame([{
        "sample_id": "S1", "contig_idx": [0], "gene_name": [["a", "b"]], "protein_name": [[None, None]],
        "protein_sequence": [["M", "K"]], "start": [[1, 10]], "end": [[9, 20]], "protein_id": [[None, None]],
    }]).to_parquet(parquet_dir / "S1_protein_sequences.parquet", index=False)

    assert verify_protein_count("S1", 2, parquet_dir, "_protein_sequences.parquet") == 2
    with pytest.raises(ValueError, match="flat index is not trustworthy"):
        verify_protein_count("S1", 3, parquet_dir, "_protein_sequences.parquet")


def test_missing_parquet_warns_rather_than_failing(tmp_path: Path) -> None:
    """A genome with no parquet still attributes; the guard simply cannot run."""
    assert verify_protein_count("nope", 10, tmp_path, "_protein_sequences.parquet") is None


def test_delta_probability_matches_the_direct_sigmoid_difference() -> None:
    """The stored logit shift must reproduce the probability-scale score exactly."""
    base = 3.2
    attribution = np.array([0.0, 0.5, -1.5, 8.0])
    direct = 1 / (1 + np.exp(-base)) - 1 / (1 + np.exp(-(base - attribution)))
    np.testing.assert_allclose(delta_probability(base, attribution), direct, rtol=1e-12, atol=1e-12)


def test_delta_probability_stays_in_range_when_saturated() -> None:
    """Even at a logit the sigmoid cannot resolve, the converted score stays a valid probability shift."""
    out = delta_probability(40.0, np.array([0.001, 5.0, -5.0]))
    assert np.all(out >= -1.0) and np.all(out <= 1.0)


def test_shards_partition_the_cohort_exactly() -> None:
    """Every genome lands in exactly one shard — no gaps, no double work."""
    frame = pd.DataFrame({"Sample": [f"S{i:03d}" for i in range(37)]})
    pieces = [shard(frame, i, 5) for i in range(5)]
    seen = pd.concat(pieces)["Sample"].tolist()
    assert sorted(seen) == sorted(frame["Sample"].tolist())
    assert len(seen) == len(set(seen))


def test_shard_rejects_an_out_of_range_index() -> None:
    """An array sized wrongly against --n-shards must fail rather than silently do nothing."""
    frame = pd.DataFrame({"Sample": ["a", "b"]})
    with pytest.raises(ValueError, match="out of range"):
        shard(frame, 5, 5)


def test_allocation_tiebreak_is_not_biased_towards_resistant() -> None:
    """Strata tie constantly; the tie-break must not systematically favour the resistant label.

    Stratum labels are ``"<ast_label>|<lineage>"``, so a plain descending sort puts every ``1|…``
    ahead of its matching ``0|…``. Over many seeds the resistant share of the extra draws must sit
    near half, or the rare lineages the within-lineage control depends on come out skewed.
    """
    from bacpredict.engine.explain.select_attribution_cohort import allocate_by_largest_remainder

    sizes = pd.Series({f"{label}|lineage{i}": 7 for i in range(6) for label in (0, 1)})
    resistant_share = []
    for seed in range(40):
        draws = allocate_by_largest_remainder(sizes, 27, seed=seed)
        assert draws.sum() == 27
        assert (draws <= sizes).all()
        resistant = sum(v for k, v in draws.items() if k.startswith("1|"))
        resistant_share.append(resistant / 27)
    mean_share = sum(resistant_share) / len(resistant_share)
    assert 0.4 < mean_share < 0.6, f"resistant share {mean_share:.3f} is skewed"


class _NonLinearToy(torch.nn.Module):
    """A saturating model: ``logit = 3*tanh(sum of each protein's first embedding dimension)``."""

    def forward(self, protein_embeddings, attention_mask=None, contig_ids=None, return_dict=True):
        """Return a saturating function of the genome, so integrated gradients has a real path."""
        return _ToyOutput(3.0 * torch.tanh(protein_embeddings[:, :, 0].sum(dim=1, keepdim=True)))


def _toy_inputs(n: int = 6, width: int = 4) -> dict:
    """Forward kwargs for a toy genome with distinct, non-degenerate values."""
    emb = torch.linspace(-0.5, 0.5, n * width, dtype=torch.float32).reshape(1, n, width)
    return {
        "protein_embeddings": emb,
        "attention_mask": torch.ones(1, n),
        "contig_ids": torch.zeros(1, n, dtype=torch.long),
    }


def test_all_three_methods_agree_on_a_linear_model() -> None:
    """Ablation, input*gradient and integrated gradients must coincide when the model is linear.

    This is the aggregation guard. Ablation sums a protein's dimensions and divides by the embedding
    width, because captum broadcasts a group's delta to every member; the gradient methods return
    genuine per-element attributions and must be summed WITHOUT dividing. Get either convention
    wrong and the two paths differ by a factor of the embedding width — here, 4.
    """
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome, attribute_genome_gradients

    inputs = _toy_inputs()
    wrapped = LogitForward(_ToyModel())
    expected = inputs["protein_embeddings"][0, :, 0].numpy().astype(float)

    ablated, _ = attribute_genome(wrapped, inputs, check_group_constant=True)
    ixg, _, _ = attribute_genome_gradients(
        wrapped, inputs, method="input_x_gradient", allow_zero_baseline=True)
    ig, _, _ = attribute_genome_gradients(
        wrapped, inputs, method="integrated_gradients", n_steps=64, allow_zero_baseline=True)

    np.testing.assert_allclose(ablated, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ixg, expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(ig, expected, rtol=1e-3, atol=1e-4)


def test_integrated_gradients_satisfies_completeness() -> None:
    """On a non-linear model the attributions must sum to f(input) - f(baseline)."""
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome_gradients

    inputs = _toy_inputs()
    wrapped = LogitForward(_NonLinearToy())
    attributions, base_logit, baseline_logit = attribute_genome_gradients(
        wrapped, inputs, method="integrated_gradients", n_steps=256, allow_zero_baseline=True)

    with torch.no_grad():
        zero_logit = float(wrapped(torch.zeros_like(inputs["protein_embeddings"]),
                                   inputs["attention_mask"], inputs["contig_ids"]).item())
    assert attributions.sum() == pytest.approx(base_logit - zero_logit, abs=1e-3)


def test_gradient_path_works_with_frozen_parameters() -> None:
    """Parameters stay requires_grad=False; only the input needs a gradient.

    ``load_classifier`` freezes every parameter and the ablation path runs under
    ``inference_mode``. A gradient method must still work, which it only does if nothing has marked
    the input tensors as inference tensors.
    """
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome_gradients

    model = _NonLinearToy()
    for param in model.parameters():
        param.requires_grad_(False)
    attributions, _, _ = attribute_genome_gradients(
        LogitForward(model), _toy_inputs(), method="input_x_gradient", allow_zero_baseline=True)
    assert np.isfinite(attributions).all()
    assert attributions.shape == (6,)


def test_unknown_gradient_method_is_rejected() -> None:
    """A typo in --method must fail loudly rather than silently pick a default."""
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome_gradients

    with pytest.raises(ValueError, match="Unknown gradient method"):
        attribute_genome_gradients(LogitForward(_ToyModel()), _toy_inputs(), method="saliency")


class _LayerNormFirstToy(torch.nn.Module):
    """The deployed architecture in miniature: LayerNorm is the FIRST op on the raw embeddings.

    The checkpoints' bundled ``modeling_bacformer.py`` does exactly this (``:642``, ``:666``):
    ``linear(norm1(protein_embeddings))``. It makes the model degree-0 homogeneous in its input —
    ``f(alpha * x) == f(x)`` for any ``alpha > 0`` — which is the property that silently voided
    every zero-baseline gradient attribution. The toys above lack it, which is why they passed.
    """

    def __init__(self, width: int = 4) -> None:
        super().__init__()
        self.norm1 = torch.nn.LayerNorm(width, eps=1e-12)
        self.linear = torch.nn.Linear(width, 1, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[1.0, -0.5, 0.25, 2.0]]))

    def forward(self, protein_embeddings, attention_mask=None, contig_ids=None, return_dict=True):
        """Normalise each protein, project it, and sum over the genome."""
        return _ToyOutput(self.linear(self.norm1(protein_embeddings)).squeeze(-1).sum(dim=1, keepdim=True))


def test_layernorm_first_model_is_scale_invariant() -> None:
    """f(alpha*x) == f(x). This is the structural fact behind the degeneracy — pin it."""
    model = _LayerNormFirstToy()
    inputs = _toy_inputs()
    wrapped = LogitForward(model)
    with torch.no_grad():
        base = float(wrapped(inputs["protein_embeddings"], inputs["attention_mask"], inputs["contig_ids"]).item())
        for alpha in (0.01, 0.5, 2.0, 100.0):
            scaled = float(wrapped(inputs["protein_embeddings"] * alpha,
                                   inputs["attention_mask"], inputs["contig_ids"]).item())
            assert scaled == pytest.approx(base, abs=1e-4), f"alpha={alpha} changed the logit"


def test_zero_baseline_gradients_are_degenerate_on_a_layernorm_first_model() -> None:
    """⛔ The regression test the earlier suite did not have.

    On a LayerNorm-first model ``f(alpha*x) == f(x)``, so the gradient is degree ``-1`` homogeneous
    and the integrand of a zero-baseline IG behaves as ``1/alpha``. LayerNorm's ``eps`` keeps the
    integral finite, but it concentrates essentially all of it in ``alpha < ~1e-5`` — below the
    smallest Gauss-Legendre node at any affordable ``n_steps``. Two consequences, both asserted:

    - ``input_x_gradient`` is identically zero (Euler's theorem). Measured ``-6.0e-08`` summed over
      a real genome.
    - The IG sum swings wildly with ``n_steps`` instead of converging. Measured on this toy:
      ``0.002`` at ``n=25``, ``0.53`` at ``n=100``, ``5.68`` at ``n=200``, ``10.64`` at ``n=400``.
      On the real 30-layer model (job 41324596) it went ``-0.0105`` at ``n=50`` to ``-10.51`` at
      ``n=200`` against a target gap of ``+4.5516`` — more steps, worse answer.

    A convergent quadrature is stable in ``n`` by construction. If this test starts failing, the
    architecture changed; re-read ``modeling_bacformer.py`` before trusting a gradient attribution.
    """
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome_gradients

    inputs = _toy_inputs()
    wrapped = LogitForward(_LayerNormFirstToy())

    ixg, _, _ = attribute_genome_gradients(
        wrapped, inputs, method="input_x_gradient", allow_zero_baseline=True)
    assert np.abs(ixg).max() < 1e-4, f"input*gradient should vanish, got max |a| = {np.abs(ixg).max():.3e}"

    sums = {}
    for n_steps in (50, 100, 200):
        attributions, _, _ = attribute_genome_gradients(
            wrapped, inputs, method="integrated_gradients", n_steps=n_steps,
            allow_zero_baseline=True)
        sums[n_steps] = float(attributions.sum())
    assert sums[200] > 10 * max(abs(sums[50]), 1e-6), (
        f"IG stopped being n_steps-dependent ({sums}) — the model may no longer be scale-invariant"
    )


def test_zero_baseline_is_refused_by_default() -> None:
    """The degenerate path must not be reachable by accident — only by explicit opt-in."""
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome_gradients

    with pytest.raises(ValueError, match="zero baseline is degenerate"):
        attribute_genome_gradients(
            LogitForward(_LayerNormFirstToy()), _toy_inputs(), method="integrated_gradients")


def _varied_toy_inputs(n: int = 6, width: int = 4) -> dict:
    """Forward kwargs whose proteins differ in SHAPE, not merely in offset.

    :func:`_toy_inputs` is a single arithmetic progression, so every protein normalises to the same
    vector under LayerNorm — and so does their mean. That makes ``f(genome) == f(baseline)`` and
    silently voids any test of a baseline. These values vary per protein and per dimension.
    """
    t = torch.arange(n, dtype=torch.float32).reshape(n, 1)
    d = torch.arange(width, dtype=torch.float32).reshape(1, width)
    emb = (torch.sin(1.7 * t + 0.9 * d) + 0.3 * torch.cos(0.5 * t * (d + 1.0))).reshape(1, n, width)
    return {
        "protein_embeddings": emb,
        "attention_mask": torch.ones(1, n),
        "contig_ids": torch.zeros(1, n, dtype=torch.long),
    }


def test_cohort_mean_baseline_restores_completeness_on_a_layernorm_first_model() -> None:
    """The fix, asserted against the exact model shape that breaks the zero baseline.

    A non-degenerate baseline removes the ``1/alpha`` integrand entirely: the path no longer passes
    through the origin, where LayerNorm's scale invariance concentrates everything. Completeness
    then holds at a sane ``n_steps``, which is what makes the attribution interpretable.
    """
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome_gradients

    inputs = _varied_toy_inputs()
    wrapped = LogitForward(_LayerNormFirstToy())
    baseline = inputs["protein_embeddings"][0].mean(dim=0)  # the cohort-mean protein, in miniature

    attributions, base_logit, baseline_logit = attribute_genome_gradients(
        wrapped, inputs, method="integrated_gradients", baseline=baseline, n_steps=64)

    gap = base_logit - baseline_logit
    assert abs(gap) > 1e-3, "baseline must differ from the genome for this to test anything"
    assert attributions.sum() == pytest.approx(gap, rel=1e-3), (
        f"completeness failed: sum {attributions.sum():.6f} vs gap {gap:.6f}"
    )


def test_a_width_baseline_is_broadcast_to_every_token() -> None:
    """A ``[width]`` vector and the same vector tiled to ``[1, n, width]`` must agree exactly.

    The cohort-mean builder emits one protein vector; the attribution path has to turn that into a
    baseline *genome*. Getting the broadcast wrong would silently shift the origin every score is
    measured from.
    """
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome_gradients

    inputs = _varied_toy_inputs()
    wrapped = LogitForward(_LayerNormFirstToy())
    vector = inputs["protein_embeddings"][0].mean(dim=0)
    tiled = vector.reshape(1, 1, -1).expand_as(inputs["protein_embeddings"]).contiguous()

    from_vector, _, logit_vector = attribute_genome_gradients(
        wrapped, inputs, method="integrated_gradients", baseline=vector, n_steps=32)
    from_tiled, _, logit_tiled = attribute_genome_gradients(
        wrapped, inputs, method="integrated_gradients", baseline=tiled, n_steps=32)

    assert logit_vector == pytest.approx(logit_tiled, abs=1e-6)
    np.testing.assert_allclose(from_vector, from_tiled, rtol=1e-6, atol=1e-8)


def test_cohort_mean_protein_averages_every_protein(tmp_path) -> None:
    """The baseline is the mean over ALL proteins in ALL genomes — one vector, not a per-gene one."""
    from bacpredict.engine.explain.build_cohort_mean_protein import cohort_mean_protein

    first = torch.tensor([[0.0, 1.0], [2.0, 3.0]])          # 2 proteins
    second = torch.tensor([[4.0, 5.0], [6.0, 7.0], [8.0, 9.0]])  # 3 proteins, so a plain
    paths = []                                               # per-genome mean would differ
    for name, embeddings in (("a", first), ("b", second)):
        path = tmp_path / f"{name}.pt"
        torch.save({"prot_embeddings": embeddings}, path)
        paths.append(path)

    mean, n_proteins = cohort_mean_protein(paths)
    assert n_proteins == 5
    expected = torch.cat([first, second]).mean(dim=0)
    np.testing.assert_allclose(mean.numpy(), expected.numpy(), rtol=1e-6)
    # Weighting each genome equally instead of each protein would give mean([1,2], [6,7]) =
    # [3.5, 4.5]. The protein-weighted answer is [4.0, 5.0]; assert we did not take the other one.
    np.testing.assert_allclose(mean.numpy(), np.array([4.0, 5.0]), rtol=1e-6)
    assert not np.allclose(mean.numpy(), np.array([3.5, 4.5]))


# --------------------------------------------------------------------------------------------
# The per-slot baseline: every protein measured against its own gene's susceptible consensus.
# --------------------------------------------------------------------------------------------


def _node_reference(tmp_path, nodes_per_genome, consensus, donors, width=4):
    """Write a Nuna parquet and a node-reference .pt; return (reference path, assignments path)."""
    rows = [
        {"genome_id": genome, "flat_index": flat, "node_id": node}
        for genome, nodes in nodes_per_genome.items()
        for flat, node in enumerate(nodes)
    ]
    assignments = tmp_path / "nuna.parquet"
    pd.DataFrame(rows).to_parquet(assignments)
    node_ids = sorted(consensus)
    reference = tmp_path / "node_reference.pt"
    torch.save({
        "node_ids": torch.tensor(node_ids, dtype=torch.int64),
        "consensus": torch.stack([consensus[n] for n in node_ids]),
        "n_donors": torch.tensor([donors[n] for n in node_ids], dtype=torch.int64),
        "n_single_copy_donors": torch.tensor([donors[n] for n in node_ids], dtype=torch.int64),
        "width": width,
    }, reference)
    (reference.with_suffix(".json")).write_text(json.dumps({"esm_dir": str(tmp_path)}))
    return reference, assignments


@pytest.fixture
def node_baseline_parts(tmp_path):
    """Three slots: nodes 10 and 11 have 50 donors, node 12 has 3 and so falls below a 20-donor gate."""
    width = 4
    consensus = {
        10: torch.full((width,), 0.5),
        11: torch.full((width,), -1.5),
        12: torch.full((width,), 9.0),
    }
    reference, assignments = _node_reference(
        tmp_path, {"G1": [10, 11, 12]}, consensus, {10: 50, 11: 50, 12: 3}, width=width)
    return reference, assignments, consensus


def test_per_slot_baseline_gives_each_protein_its_own_gene_reference(node_baseline_parts) -> None:
    """Slot i gets node i's consensus — not one vector shared across the genome."""
    from bacpredict.engine.explain.gene_attribution import NodeBaseline

    reference, assignments, consensus = node_baseline_parts
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    embeddings = torch.randn(1, 3, 4)
    baseline, counts = builder.for_genome("G1", embeddings)

    torch.testing.assert_close(baseline[0, 0], consensus[10])
    torch.testing.assert_close(baseline[0, 1], consensus[11])
    assert counts == {"n_slots_reference": 2, "n_slots_below_gate": 1, "n_slots_unknown_node": 0}


def test_a_slot_below_the_donor_gate_goes_to_zero(node_baseline_parts) -> None:
    """David's rule (2026-12-16): below the gate the slot is ablated by the same pass."""
    from bacpredict.engine.explain.gene_attribution import NodeBaseline

    reference, assignments, _ = node_baseline_parts
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    baseline, _ = builder.for_genome("G1", torch.randn(1, 3, 4))
    torch.testing.assert_close(baseline[0, 2], torch.zeros(4))


def test_below_gate_hold_pins_the_slot_to_its_own_value(node_baseline_parts) -> None:
    """The alternative encoding: x - b is exactly zero there, so the slot drops out of the total."""
    from bacpredict.engine.explain.gene_attribution import NodeBaseline

    reference, assignments, _ = node_baseline_parts
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20, below_gate="hold")
    embeddings = torch.randn(1, 3, 4)
    baseline, _ = builder.for_genome("G1", embeddings)
    torch.testing.assert_close(baseline[0, 2], embeddings[0, 2])


def test_a_held_slot_contributes_exactly_zero_attribution(node_baseline_parts) -> None:
    """Why ``hold`` is a usable encoding for "do not ask about this gene": IG gives it 0.0, not ~0.0."""
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import NodeBaseline, attribute_genome_gradients

    reference, assignments, _ = node_baseline_parts
    inputs = _varied_toy_inputs(n=3)
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20, below_gate="hold")
    baseline, _ = builder.for_genome("G1", inputs["protein_embeddings"])
    attributions, _, _ = attribute_genome_gradients(
        LogitForward(_LayerNormFirstToy()), inputs, method="integrated_gradients",
        baseline=baseline, n_steps=32)
    assert attributions[2] == 0.0


def test_a_per_slot_baseline_keeps_completeness_on_a_layernorm_first_model() -> None:
    """The claim the whole design rests on: a different baseline per slot still sums to the gap."""
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import attribute_genome_gradients

    inputs = _varied_toy_inputs(n=6)
    wrapped = LogitForward(_LayerNormFirstToy())
    torch.manual_seed(3)
    baseline = torch.randn_like(inputs["protein_embeddings"])  # a different vector in every slot

    attributions, base_logit, baseline_logit = attribute_genome_gradients(
        wrapped, inputs, method="integrated_gradients", baseline=baseline, n_steps=128)

    gap = base_logit - baseline_logit
    assert abs(gap) > 1e-3
    assert attributions.sum() == pytest.approx(gap, rel=1e-3)


def test_a_protein_count_that_disagrees_with_nuna_is_fatal(node_baseline_parts) -> None:
    """The flat index is the contract: off by one and every slot is measured against its neighbour."""
    from bacpredict.engine.explain.gene_attribution import NodeBaseline

    reference, assignments, _ = node_baseline_parts
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    with pytest.raises(ValueError, match="flat index does not line up"):
        builder.for_genome("G1", torch.randn(1, 5, 4))


def test_a_genome_absent_from_the_nuna_table_is_fatal(node_baseline_parts) -> None:
    """Silently falling back to a shared baseline would change what that genome's scores mean."""
    from bacpredict.engine.explain.gene_attribution import NodeBaseline

    reference, assignments, _ = node_baseline_parts
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    with pytest.raises(ValueError, match="no rows in the Nuna assignment table"):
        builder.for_genome("ABSENT", torch.randn(1, 3, 4))


def test_displacement_gradient_is_degenerate_against_zero_and_alive_against_a_baseline() -> None:
    """Euler's theorem in one assertion: the zero baseline is what kills input x gradient, not the formula."""
    from bacpredict.engine.explain.gene_attribution import displacement_times_gradient

    inputs = _varied_toy_inputs(n=6)
    wrapped = LogitForward(_LayerNormFirstToy())
    zeros = torch.zeros_like(inputs["protein_embeddings"])
    torch.manual_seed(5)
    real = torch.randn_like(inputs["protein_embeddings"])

    assert abs(displacement_times_gradient(wrapped, inputs, zeros).sum()) < 1e-5
    assert abs(displacement_times_gradient(wrapped, inputs, real).sum()) > 1e-3


def test_displacement_gradient_is_the_one_step_approximation_of_the_integral() -> None:
    """On a model whose gradient is constant along the path, one step and 200 must agree exactly."""
    pytest.importorskip("captum")
    from bacpredict.engine.explain.gene_attribution import (
        attribute_genome_gradients,
        displacement_times_gradient,
    )

    inputs = _toy_inputs()
    wrapped = LogitForward(_ToyModel())  # linear: the integrand does not vary with alpha
    torch.manual_seed(11)
    baseline = torch.randn_like(inputs["protein_embeddings"])

    integral, _, _ = attribute_genome_gradients(
        wrapped, inputs, method="integrated_gradients", baseline=baseline, n_steps=32)
    one_step = displacement_times_gradient(wrapped, inputs, baseline)
    np.testing.assert_allclose(one_step, integral, rtol=1e-5, atol=1e-7)


# --------------------------------------------------------------------------------------------
# GradientSHAP: an expectation over real susceptible donors, not over their mean.
# --------------------------------------------------------------------------------------------


@pytest.fixture
def banked_baseline(tmp_path):
    """A reference whose two gate-passing nodes each carry three individual donors."""
    width, bank = 4, 3
    node_ids = [10, 11, 12]
    consensus = torch.stack([torch.full((width,), v) for v in (0.5, -1.5, 9.0)])
    torch.manual_seed(17)
    donors = torch.randn(2, bank, width)  # nodes 10 and 11 only; node 12 is below the gate
    reference = tmp_path / "ref.pt"
    torch.save({
        "node_ids": torch.tensor(node_ids, dtype=torch.int64),
        "consensus": consensus,
        "n_donors": torch.tensor([50, 50, 3], dtype=torch.int64),
        "n_single_copy_donors": torch.tensor([50, 50, 3], dtype=torch.int64),
        "donor_bank": donors,
        "bank_node_ids": torch.tensor([10, 11], dtype=torch.int64),
        "width": width,
    }, reference)
    reference.with_suffix(".json").write_text(json.dumps({"esm_dir": str(tmp_path)}))
    assignments = tmp_path / "nuna.parquet"
    pd.DataFrame([{"genome_id": "G1", "flat_index": i, "node_id": n}
                  for i, n in enumerate(node_ids)]).to_parquet(assignments)
    return reference, assignments, donors, consensus


def test_a_donor_draw_takes_real_copies_for_banked_slots_and_the_mean_elsewhere(banked_baseline) -> None:
    """Each slot gets the picked individual donor; a below-gate slot still follows below_gate."""
    from bacpredict.engine.explain.gene_attribution import NodeBaseline

    reference, assignments, donors, _ = banked_baseline
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    baseline = builder.donor_draw("G1", torch.randn(1, 3, 4), np.array([2, 0, 0]))

    torch.testing.assert_close(baseline[0, 0], donors[0, 2])
    torch.testing.assert_close(baseline[0, 1], donors[1, 0])
    torch.testing.assert_close(baseline[0, 2], torch.zeros(4))  # below the gate: zero, as specified


def test_a_draw_is_a_chimera_not_one_genome(banked_baseline) -> None:
    """Independent per-slot draws: slot 0 can take donor 2 while slot 1 takes donor 0."""
    from bacpredict.engine.explain.gene_attribution import NodeBaseline

    reference, assignments, donors, _ = banked_baseline
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    baseline = builder.donor_draw("G1", torch.randn(1, 3, 4), np.array([1, 2, 0]))
    torch.testing.assert_close(baseline[0, 0], donors[0, 1])
    torch.testing.assert_close(baseline[0, 1], donors[1, 2])


def test_gradient_shap_is_reproducible_from_the_seed(banked_baseline) -> None:
    """The parquet's resume contract records the seed, so the same seed must give the same numbers."""
    from bacpredict.engine.explain.gene_attribution import (
        NodeBaseline,
        attribute_genome_gradient_shap,
    )

    reference, assignments, _, _ = banked_baseline
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    wrapped = LogitForward(_LayerNormFirstToy())
    inputs = _varied_toy_inputs(n=3)

    first, _, _ = attribute_genome_gradient_shap(wrapped, inputs, builder, "G1", n_samples=6, seed=4)
    again, _, _ = attribute_genome_gradient_shap(wrapped, inputs, builder, "G1", n_samples=6, seed=4)
    other, _, _ = attribute_genome_gradient_shap(wrapped, inputs, builder, "G1", n_samples=6, seed=5)
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


def test_stratified_draw_uses_every_banked_donor_exactly_once(banked_baseline) -> None:
    """With n_samples equal to the bank size, the stratified draw is a complete sweep — no RNG in it."""
    from bacpredict.engine.explain.gene_attribution import (
        NodeBaseline,
        attribute_genome_gradient_shap,
    )

    reference, assignments, _, _ = banked_baseline
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    wrapped = LogitForward(_ToyModel())
    inputs = _toy_inputs(n=3)

    a, _, _ = attribute_genome_gradient_shap(
        wrapped, inputs, builder, "G1", n_samples=3, draw="stratified", seed=1)
    b, _, _ = attribute_genome_gradient_shap(
        wrapped, inputs, builder, "G1", n_samples=3, draw="stratified", seed=2)
    # The donors are the same three in both; only alpha differs, and the toy is linear in its input,
    # so the attribution does not depend on where along the path the gradient was taken.
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)


def test_gradient_shap_matches_captum_on_a_toy(banked_baseline) -> None:
    """Pin our written-out estimator to captum's reference implementation.

    captum's ``GradientShap`` hands ``NoiseTunnel`` no ``nt_samples_batch_size``, so every sample goes
    through the model in one batch — unusable at 20 x 6,100 proteins. On a toy both fit, and with many
    draws from the same donor pool the two must converge to the same expectation.
    """
    pytest.importorskip("captum")
    from captum.attr import GradientShap

    from bacpredict.engine.explain.gene_attribution import (
        NodeBaseline,
        attribute_genome_gradient_shap,
    )

    reference, assignments, _, _ = banked_baseline
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    wrapped = LogitForward(_LayerNormFirstToy())
    inputs = _varied_toy_inputs(n=3)

    # captum needs the distribution as a tensor; build the same one our draw samples from.
    pool = torch.stack([builder.donor_draw("G1", inputs["protein_embeddings"], np.full(3, k))[0]
                        for k in range(3)])
    torch.manual_seed(0)
    np.random.seed(0)
    captum_attr = GradientShap(wrapped).attribute(
        inputs=inputs["protein_embeddings"], baselines=pool, n_samples=400, stdevs=0.0,
        additional_forward_args=(inputs["attention_mask"], inputs["contig_ids"]),
    )[0].double().sum(dim=1).numpy()
    ours, _, _ = attribute_genome_gradient_shap(
        wrapped, inputs, builder, "G1", n_samples=400, draw="stratified", seed=0)

    # Monte Carlo on both sides, so compare the expectation, not the realisation.
    np.testing.assert_allclose(ours, captum_attr, rtol=0.15, atol=5e-3)


def test_gradient_shap_without_a_bank_is_refused(node_baseline_parts) -> None:
    """A reference built with --bank-size 0 has no donors to draw; failing loudly beats the mean."""
    from bacpredict.engine.explain.gene_attribution import (
        NodeBaseline,
        attribute_genome_gradient_shap,
    )

    reference, assignments, _ = node_baseline_parts
    builder = NodeBaseline(reference, assignments, ["G1"], min_donors=20)
    with pytest.raises(ValueError, match="--bank-size"):
        attribute_genome_gradient_shap(
            LogitForward(_LayerNormFirstToy()), _varied_toy_inputs(n=3), builder, "G1", n_samples=2)


def test_the_draw_seed_is_the_same_in_every_process() -> None:
    """A salted ``hash(str)`` would make a seeded GradientSHAP run irreproducible across processes.

    Python randomises str hashing per interpreter unless ``PYTHONHASHSEED`` is pinned, so this is
    checked the only way it can be: two subprocesses with different salts must agree.
    """
    import os
    import subprocess
    import sys

    code = ("from bacpredict.engine.explain.gene_attribution import draw_seed;"
            "print(draw_seed('SAMEA1234567', 0))")
    out = []
    for salt in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": salt}
        out.append(subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                                  text=True, env=env).stdout.strip())
    assert out[0] == out[1], f"draw_seed is process-dependent: {out}"
