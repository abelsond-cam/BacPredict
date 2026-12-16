"""The genome head pools only the selected genes — and still is the stock head when nothing is excluded.

The two tests that matter are the plan's verification gates: an all-ones pool mask must reproduce the
stock model **bit for bit** (otherwise the wrapper changed something it was not meant to), and an empty
pool mask must stay finite (otherwise one genome lacking every selected gene turns a 20-hour run to NaN).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from bacpredict.engine.finetune.datasets import PoolMaskDataset
from bacpredict.engine.finetune.pooled_subset_model import (
    PoolMaskedGenomeClassificationMixin,
    attach_pool_mask_head,
    build_pool_mask,
    resolve_pool_nodes,
)

bacformer_large = pytest.importorskip("bacformer.modeling.modeling_large")


def _model(seed: int = 0, hidden: int = 32):
    """A tiny genome-classification model — the real class, not a stand-in, at a size tests can run."""
    torch.manual_seed(seed)
    config = bacformer_large.BacformerLargeConfig(
        hidden_size=hidden,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=2 * hidden,
        num_labels=1,
        problem_type="binary_classification",
        return_dict=True,
    )
    return bacformer_large.BacformerLargeForGenomeClassification(config).eval()


def _batch(n_genomes: int = 2, n_proteins: int = 7, hidden: int = 32, seed: int = 1):
    torch.manual_seed(seed)
    embeddings = torch.randn(n_genomes, n_proteins, hidden)
    attention = torch.ones(n_genomes, n_proteins)
    attention[-1, -2:] = 0.0  # a shorter genome, padded
    return embeddings, attention


# --------------------------------------------------------------------------------------------------
# Gate 2 — all-ones pooling equivalence
# --------------------------------------------------------------------------------------------------


def test_pooling_everything_reproduces_the_stock_model_bit_for_bit():
    stock, pooled = _model(), _model()
    pooled.load_state_dict(stock.state_dict())
    attach_pool_mask_head(pooled)
    embeddings, attention = _batch()

    with torch.no_grad():
        want = stock(protein_embeddings=embeddings, attention_mask=attention, return_dict=True).logits
        got = pooled(
            protein_embeddings=embeddings, attention_mask=attention, pool_mask=attention.clone(), return_dict=True
        ).logits

    assert torch.equal(got, want), (got - want).abs().max().item()


def test_the_loss_is_the_stock_loss_when_nothing_is_excluded():
    stock, pooled = _model(), _model()
    pooled.load_state_dict(stock.state_dict())
    attach_pool_mask_head(pooled)
    embeddings, attention = _batch()
    labels = torch.tensor([1.0, 0.0])

    with torch.no_grad():
        want = stock(protein_embeddings=embeddings, attention_mask=attention, labels=labels, return_dict=True).loss
        got = pooled(protein_embeddings=embeddings, attention_mask=attention, labels=labels,
                     pool_mask=attention.clone(), return_dict=True).loss

    assert torch.equal(got, want)


# --------------------------------------------------------------------------------------------------
# Gate 3 — the empty mask
# --------------------------------------------------------------------------------------------------


def test_a_genome_carrying_none_of_the_selected_genes_gives_a_finite_logit_not_nan():
    model = attach_pool_mask_head(_model())
    embeddings, attention = _batch()
    empty = torch.zeros_like(attention)

    with torch.no_grad():
        logits = model(protein_embeddings=embeddings, attention_mask=attention, pool_mask=empty,
                       return_dict=True).logits
        # the head's own bias: out_proj(norm(0))
        want = model.classifier.out_proj(model.classifier.norm(torch.zeros(1, embeddings.shape[-1])))

    assert torch.isfinite(logits).all()
    assert torch.allclose(logits, want.expand_as(logits))


def test_an_empty_mask_still_gives_a_finite_gradient():
    model = attach_pool_mask_head(_model())
    model.train()
    embeddings, attention = _batch()
    pool = torch.ones_like(attention)
    pool[0] = 0.0  # one genome of the batch carries none of the selected nodes

    out = model(protein_embeddings=embeddings, attention_mask=attention, labels=torch.tensor([1.0, 0.0]),
                pool_mask=pool, return_dict=True)
    out.loss.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)


# --------------------------------------------------------------------------------------------------
# The pooling actually restricts
# --------------------------------------------------------------------------------------------------


def test_pooling_a_subset_is_not_the_genome_mean():
    model = attach_pool_mask_head(_model())
    embeddings, attention = _batch()
    subset = torch.zeros_like(attention)
    subset[:, 1] = 1.0

    with torch.no_grad():
        whole = model(protein_embeddings=embeddings, attention_mask=attention, pool_mask=attention.clone(),
                      return_dict=True).logits
        part = model(protein_embeddings=embeddings, attention_mask=attention, pool_mask=subset,
                     return_dict=True).logits

    assert not torch.allclose(whole, part)


def test_a_one_gene_pool_is_that_gene_row_through_the_head():
    model = attach_pool_mask_head(_model())
    embeddings, attention = _batch()
    subset = torch.zeros_like(attention)
    subset[:, 3] = 1.0

    with torch.no_grad():
        hidden = model.bacformer(protein_embeddings=embeddings, contig_ids=None, attention_mask=attention,
                                 return_attn_weights=False, return_dict=True)[0]
        want = model.classifier.out_proj(model.classifier.norm(hidden[:, 3, :]))
        got = model(protein_embeddings=embeddings, attention_mask=attention, pool_mask=subset,
                    return_dict=True).logits

    assert torch.allclose(got, want, atol=0, rtol=0)


def test_a_padded_row_can_never_enter_the_pool():
    """The last genome's final two rows are padding; selecting them must change nothing."""
    model = attach_pool_mask_head(_model())
    embeddings, attention = _batch()
    honest = torch.zeros_like(attention)
    honest[:, 1] = 1.0
    greedy = honest.clone()
    greedy[-1, -2:] = 1.0  # also select the padded rows

    with torch.no_grad():
        a = model(protein_embeddings=embeddings, attention_mask=attention, pool_mask=honest, return_dict=True).logits
        b = model(protein_embeddings=embeddings, attention_mask=attention, pool_mask=greedy, return_dict=True).logits

    assert torch.equal(a, b)


def test_a_model_asked_to_pool_a_subset_refuses_a_batch_with_no_mask():
    model = attach_pool_mask_head(_model())
    embeddings, attention = _batch()

    with pytest.raises(ValueError, match="without a pool_mask"):
        model(protein_embeddings=embeddings, attention_mask=attention, return_dict=True)


def test_attaching_twice_is_the_same_model():
    model = _model()
    once = attach_pool_mask_head(model)
    twice = attach_pool_mask_head(once)
    assert twice is model
    assert isinstance(model, PoolMaskedGenomeClassificationMixin)


def test_the_attached_class_is_indistinguishable_from_its_base_so_a_checkpoint_reloads():
    """save_pretrained records type(model).__name__ and from_pretrained looks it up in __module__'s file.

    A runtime subclass lives in no file, so a distinct name writes a checkpoint that cannot be reloaded —
    and that only bites at link 2 of a chain, after a link has already trained and saved.
    """
    stock = _model()
    pooled = attach_pool_mask_head(_model())

    assert type(pooled).__name__ == type(stock).__name__
    assert type(pooled).__qualname__ == type(stock).__qualname__
    assert type(pooled).__module__ == type(stock).__module__
    # and it is still really the pooled one
    assert isinstance(pooled, PoolMaskedGenomeClassificationMixin)
    assert not isinstance(stock, PoolMaskedGenomeClassificationMixin)


def test_a_saved_pooled_checkpoint_names_the_stock_architecture(tmp_path):
    pooled = attach_pool_mask_head(_model())
    pooled.save_pretrained(tmp_path)
    import json

    architectures = json.loads((tmp_path / "config.json").read_text()).get("architectures")
    assert architectures == ["BacformerLargeForGenomeClassification"], architectures


def test_attaching_to_something_that_is_not_a_genome_classifier_is_refused():
    with pytest.raises(TypeError, match="has no .bacformer"):
        attach_pool_mask_head(torch.nn.Linear(4, 1))


# --------------------------------------------------------------------------------------------------
# The mask itself
# --------------------------------------------------------------------------------------------------


def test_the_mask_marks_exactly_the_proteins_whose_node_was_chosen():
    node_ids = np.array([5, 1762, 9, 2204, 1762, 7], dtype=np.int32)
    mask = build_pool_mask(node_ids, {1762, 2204})
    assert mask.tolist() == [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    assert mask.dtype is torch.float32


def test_a_node_the_genome_does_not_carry_contributes_nothing():
    node_ids = np.array([5, 9, 7], dtype=np.int32)
    assert build_pool_mask(node_ids, {1762}).sum().item() == 0.0


# --------------------------------------------------------------------------------------------------
# The dataset wrapper and its guards
# --------------------------------------------------------------------------------------------------


class _FakeBase(torch.utils.data.Dataset):
    def __init__(self, sample_ids, n_proteins):
        self.sample_ids = list(sample_ids)
        self._n = n_proteins

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        n = self._n[idx]
        return {
            "protein_embeddings": torch.zeros(1, n, 4),
            "attention_mask": torch.ones(1, n),
            "contig_ids": torch.zeros(1, n, dtype=torch.long),
            "labels": torch.tensor(1.0),
        }


def test_the_wrapper_attaches_a_mask_shaped_like_the_embedding():
    base = _FakeBase(["g1"], [4])
    nodes = {"g1": np.array([1, 1762, 2, 3], dtype=np.int32)}
    sample = PoolMaskDataset(base, nodes, {1762})[0]
    assert sample["pool_mask"].shape == (1, 4)
    assert sample["pool_mask"].squeeze(0).tolist() == [0.0, 1.0, 0.0, 0.0]


def test_a_genome_whose_assignment_length_disagrees_with_its_store_is_refused():
    base = _FakeBase(["g1"], [4])
    nodes = {"g1": np.array([1, 1762, 2], dtype=np.int32)}  # three proteins, store holds four
    with pytest.raises(ValueError, match="flat-order mismatch"):
        _ = PoolMaskDataset(base, nodes, {1762})[0]


def test_a_cohort_the_assignment_table_does_not_cover_is_refused_up_front():
    base = _FakeBase(["g1", "g2"], [4, 4])
    nodes = {"g1": np.array([1, 1762, 2, 3], dtype=np.int32)}
    with pytest.raises(KeyError, match="no Nuna assignment"):
        PoolMaskDataset(base, nodes, {1762})


def test_an_empty_node_set_is_refused():
    base = _FakeBase(["g1"], [4])
    nodes = {"g1": np.array([1, 1762, 2, 3], dtype=np.int32)}
    with pytest.raises(ValueError, match="at least one node"):
        PoolMaskDataset(base, nodes, set())


# --------------------------------------------------------------------------------------------------
# Padding a mixed-length batch
# --------------------------------------------------------------------------------------------------


def test_a_pool_mask_survives_padding_in_a_mixed_length_batch():
    from torch.nn.utils.rnn import pad_sequence

    base = _FakeBase(["g1", "g2"], [3, 5])
    nodes = {
        "g1": np.array([1762, 2, 3], dtype=np.int32),
        "g2": np.array([4, 5, 1762, 6, 1762], dtype=np.int32),
    }
    wrapped = PoolMaskDataset(base, nodes, {1762})
    batch = pad_sequence([wrapped[i]["pool_mask"].squeeze(0) for i in (0, 1)], batch_first=True, padding_value=0.0)

    assert batch.shape == (2, 5)
    assert batch[0].tolist() == [1.0, 0.0, 0.0, 0.0, 0.0]  # padded with zeros, not with the next genome's genes
    assert batch[1].tolist() == [0.0, 0.0, 1.0, 0.0, 1.0]


# --------------------------------------------------------------------------------------------------
# Selecting the node set
# --------------------------------------------------------------------------------------------------


def test_explicit_node_ids_are_parsed_and_sorted():
    nodes, how = resolve_pool_nodes("2204 1762 3116", "ciprofloxacin")
    assert nodes == [1762, 2204, 3116]
    assert how["selection"] == "explicit"


def test_a_ranking_spec_takes_the_top_n_by_the_train_column(tmp_path):
    ranking = tmp_path / "per_node_lr_ciprofloxacin.csv"
    ranking.write_text(
        "node_id,lr_auroc_ciprofloxacin,eval_auroc_ciprofloxacin\n"
        "1762,0.82,0.99\n7,0.71,0.10\n9,0.44,0.98\n"
    )
    nodes, how = resolve_pool_nodes(f"{ranking}:2", "ciprofloxacin")
    assert nodes == [7, 1762]  # ranked on the train column, never the holdout one
    assert how["selection"] == "top_n_of_ranking"
    assert how["rank_column"] == "lr_auroc_ciprofloxacin"


def test_a_ranking_spec_naming_a_file_that_is_not_there_is_refused():
    with pytest.raises(ValueError, match="is not a file"):
        resolve_pool_nodes("/no/such/ranking.csv:100", "ciprofloxacin")


def test_a_spec_that_is_neither_ids_nor_a_ranking_is_refused():
    with pytest.raises(ValueError, match="neither a list of node ids"):
        resolve_pool_nodes("gyrA gyrB", "ciprofloxacin")


# --------------------------------------------------------------------------------------------------
# The trainer has to carry the mask: Bacformer's own forwards four named keys and drops the rest
# --------------------------------------------------------------------------------------------------


def _compute_loss(trainer_class, batch):
    """Call ``compute_loss`` with a stub model that records what it was given."""
    seen = {}

    def stub(**kwargs):
        seen.update(kwargs)
        return (torch.tensor(0.5), None, torch.zeros(len(kwargs.get("labels", [1])), 1))

    loss = trainer_class.compute_loss(object(), stub, batch)
    return loss, seen


def test_the_trainer_forwards_the_pool_mask_to_the_model():
    from bacformer.modeling.trainer import BacformerLargeTrainer

    from bacpredict.engine.finetune.pooled_subset_model import pool_mask_trainer_class

    pooled = pool_mask_trainer_class(BacformerLargeTrainer)
    mask = torch.tensor([[1.0, 0.0, 0.0]])
    loss, seen = _compute_loss(pooled, {
        "protein_embeddings": torch.zeros(1, 3, 4),
        "labels": torch.tensor([1.0]),
        "attention_mask": torch.ones(1, 3),
        "contig_ids": torch.zeros(1, 3, dtype=torch.long),
        "pool_mask": mask,
    })

    assert "pool_mask" in seen, "the pool mask never reached the model: the arm would train on the genome mean"
    assert torch.equal(seen["pool_mask"], mask)
    assert loss == pytest.approx(0.5)


def test_the_stock_trainer_drops_the_pool_mask_which_is_why_the_mixin_exists():
    """A regression guard on the upstream behaviour this works around."""
    from bacformer.modeling.trainer import BacformerLargeTrainer

    _, seen = _compute_loss(BacformerLargeTrainer, {
        "protein_embeddings": torch.zeros(1, 3, 4),
        "labels": torch.tensor([1.0]),
        "attention_mask": torch.ones(1, 3),
        "contig_ids": torch.zeros(1, 3, dtype=torch.long),
        "pool_mask": torch.tensor([[1.0, 0.0, 0.0]]),
    })
    assert "pool_mask" not in seen


def test_a_pooled_batch_with_no_mask_is_refused_by_the_trainer_too():
    from bacformer.modeling.trainer import BacformerLargeTrainer

    from bacpredict.engine.finetune.pooled_subset_model import pool_mask_trainer_class

    pooled = pool_mask_trainer_class(BacformerLargeTrainer)
    with pytest.raises(ValueError, match="no pool_mask in the batch"):
        _compute_loss(pooled, {
            "protein_embeddings": torch.zeros(1, 3, 4),
            "labels": torch.tensor([1.0]),
            "attention_mask": torch.ones(1, 3),
            "contig_ids": torch.zeros(1, 3, dtype=torch.long),
        })


def test_a_trainer_that_computes_its_own_loss_is_refused():
    from bacpredict.engine.finetune.pooled_subset_model import pool_mask_trainer_class

    class MicBacformerTrainer:  # the shape that matters is the name, not the body
        pass

    with pytest.raises(TypeError, match="computes its own loss"):
        pool_mask_trainer_class(MicBacformerTrainer)
