"""Pool only the genes a Nuna screen selected, instead of every gene in the genome.

⚠ **Shared engine** — organism-agnostic, but reached today only by the PsA gene-subset arm
(:doc:`apps/pa/gene_subset_prediction_methods.md`). State and numbers live in ``PROJECT_STATE.md``.

Bacformer's genome head pools with the **same tensor** it masks attention with::

    x = einsum("ijk,ij->ik", features, padding_mask) / padding_mask.sum(1).unsqueeze(1)
    x = norm(x); x = dropout(x); x = out_proj(x)

so "which proteins the encoder may attend to" and "which proteins the classifier averages" are one
decision. This module separates them: the encoder keeps the **full** ``attention_mask`` — every gene,
full genomic context — while the head averages only the rows a ``pool_mask`` selects. That is the
Stage B arm of the gene-subset plan, and the only thing it changes about the stock model.

Two consequences worth stating, because neither is obvious from the code:

* **A pooled token is not an isolated gene.** The encoder still attends across the whole genome, so
  *gyrA*'s output row carries its neighbours. Restricting the pool bounds what the *head* averages,
  not what the representation saw. The read-outs that can see the difference are ``test_thinned`` and
  the zero-shot ST, not the random holdout.
* **A genome carrying none of the selected nodes pools nothing.** The stock head would divide by zero
  and return NaN, which would poison every later step with no error. :func:`pooled_genome_logits`
  clamps the divisor to 1, so an empty mask gives exactly the zero vector — and
  ``out_proj(norm(0))``, the head's bias, as a consistent "carries none of them" representation. It is
  the direct analogue of Stage A's zero imputation. *gyrA* is 99.7 % prevalent, so this fires on a
  handful of genomes per cohort: rare enough to go unnoticed, frequent enough to matter.

The selection itself is **not** made here. It comes from
:func:`bacpredict.engine.segment_amr_lr.node_set_mean_lr.resolve_nodes`, the same function Stage A
uses, so a Stage B arm pools exactly the node set its Stage A arm averaged. Re-selecting on Bacformer
would be a different experiment, and the two stages could not then be compared.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)

__all__ = [
    "PoolMaskedGenomeClassificationMixin",
    "PoolMaskTrainerMixin",
    "attach_pool_mask_head",
    "build_pool_mask",
    "pool_mask_trainer_class",
    "pooled_genome_logits",
    "resolve_pool_nodes",
]


def resolve_pool_nodes(spec: str, drug: str) -> tuple[list[int], dict]:
    """Parse ``--pool-nodes`` into a node set, plus the provenance of how it was chosen.

    Two forms, both delegating to
    :func:`bacpredict.engine.segment_amr_lr.node_set_mean_lr.resolve_nodes` so that a Stage B arm
    pools **exactly** the node set its frozen Stage A arm averaged:

    ``"1762 3116 2204"``
        Explicit node ids.
    ``"/path/per_node_lr_<drug>.csv:100"``
        The top 100 of a per-node ranking, by its ``lr_auroc_<drug>`` column — the train out-of-fold
        one, so the holdout never takes part in choosing the genes it will be scored on.

    The two are told apart by splitting on the **last** colon and asking whether the left-hand side is
    a file that exists; a bare list of integers has no colon at all.
    """
    from pathlib import Path

    from bacpredict.engine.segment_amr_lr.node_set_mean_lr import resolve_nodes

    text = spec.strip()
    if not text:
        raise ValueError("--pool-nodes is empty: give node ids, or <ranking.csv>:<N>")
    if ":" in text:
        head, _, tail = text.rpartition(":")
        if Path(head).is_file():
            try:
                top_n = int(tail)
            except ValueError as error:
                raise ValueError(f"--pool-nodes {spec!r}: {tail!r} after the colon is not an integer N") from error
            return resolve_nodes(nodes=None, ranking_csv=Path(head), top_n=top_n, drug=drug, all_nodes=False)
        raise ValueError(
            f"--pool-nodes {spec!r} looks like <ranking.csv>:<N> but {head!r} is not a file. "
            "Give an existing per-node ranking, or a space-separated list of node ids."
        )
    try:
        nodes = [int(token) for token in text.split()]
    except ValueError as error:
        raise ValueError(f"--pool-nodes {spec!r} is neither a list of node ids nor <ranking.csv>:<N>") from error
    return resolve_nodes(nodes=nodes, ranking_csv=None, top_n=None, drug=drug, all_nodes=False)


def build_pool_mask(node_ids: np.ndarray, selected: set[int] | frozenset[int]) -> torch.Tensor:
    """``1.0`` at each protein whose Nuna node is in ``selected``, ``0.0`` elsewhere.

    Parameters
    ----------
    node_ids
        The genome's node id per protein, in flat protein order — row *i* is the node of the store's
        row *i*. This is :meth:`bacpredict.engine.embedding.nuna_assignments.NunaAssignments.node_ids`,
        and that shared flat index is the whole contract between the Nuna table and the embedding store.
    selected
        The chosen node ids.

    Returns
    -------
    torch.Tensor
        ``float32``, shape ``[n_proteins]``.

    Notes
    -----
    A node carried more than once in one genome contributes **every** copy, so the head averages the
    copies — the same rule :mod:`~bacpredict.engine.segment_amr_lr.node_set_mean_lr` applies when it
    averages a multi-copy node before summing it. PsA's pa-9k build has no multi-copy genome at all
    (measured 2026-12-11), so this is a definition, not a live path.
    """
    ids = np.asarray(node_ids)
    if ids.ndim != 1:
        raise ValueError(f"node_ids must be one-dimensional (flat protein order); got shape {ids.shape}")
    keep = np.isin(ids, np.fromiter(selected, dtype=ids.dtype, count=len(selected)))
    return torch.from_numpy(keep.astype(np.float32))


def pooled_genome_logits(classifier: torch.nn.Module, features: torch.Tensor, pool_mask: torch.Tensor) -> torch.Tensor:
    """Bacformer's genome head, averaging only the rows ``pool_mask`` selects.

    Reproduces :class:`bacformer.modeling.modeling_large.BacformerGenomeClassificationHead` term for
    term — the same einsum, the same divisor, then the head's own ``norm``, ``dropout`` and
    ``out_proj`` modules — with one difference: the divisor is clamped to at least 1. Where a row
    selects anything at all the clamp is a no-op on an IEEE float, so passing the attention mask here
    returns the stock logits **bit for bit**; where a row selects nothing it returns ``norm(0)``
    instead of ``NaN``.

    The head's modules are used rather than copied so that a head loaded from a checkpoint — or from a
    future revision of the remote modelling code — is the head that runs.
    """
    mask = pool_mask.to(dtype=features.dtype, device=features.device)
    pooled = torch.einsum("ijk,ij->ik", features, mask) / mask.sum(1).clamp(min=1).unsqueeze(1)
    return classifier.out_proj(classifier.dropout(classifier.norm(pooled)))


class PoolMaskedGenomeClassificationMixin:
    """Mixed in front of a loaded genome-classification model to make the head pool a subset.

    Mixed in rather than subclassed at import time because the model that actually runs is loaded with
    ``trust_remote_code=True``: its class comes from the pinned hub revision, not from the installed
    ``bacformer`` package, and the two can differ. :func:`attach_pool_mask_head` therefore builds the
    subclass against whatever was loaded.

    ``pool_mask`` is **required** once a model is attached. Falling back to the stock pool when it is
    missing would silently score the whole genome and report it as a subset arm — the one failure this
    whole module exists to make impossible — so its absence raises.
    """

    def forward(  # noqa: D102 — the base class's docstring stands; only the pooling changes
        self,
        protein_embeddings: torch.Tensor,
        contig_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
        return_attn_weights: bool = None,
        return_dict: bool | None = None,
        special_tokens_mask=None,
        pool_mask: torch.Tensor = None,
    ):
        if pool_mask is None:
            raise ValueError(
                "this model pools a chosen Nuna node set and was called without a pool_mask. "
                "Every batch must carry one (engine.finetune.datasets.PoolMaskDataset builds it); "
                "pooling the whole genome instead would silently turn a subset arm into the comparator."
            )
        return_dict = return_dict if return_dict is not None else self.config.return_dict
        return_attn_weights = (
            return_attn_weights if return_attn_weights is not None else self.config.return_attn_weights
        )

        # The encoder keeps the FULL mask: the point of the arm is that the gene is read in context.
        outputs = self.bacformer(
            protein_embeddings=protein_embeddings,
            contig_ids=contig_ids,
            attention_mask=attention_mask,
            return_attn_weights=return_attn_weights,
            return_dict=return_dict,
        )
        last_hidden_state = outputs[0]

        # A padded row must never enter the pool. On a 0/1 float mask this product is exact, so
        # pool_mask == attention_mask still reproduces the stock head bit for bit.
        if attention_mask is not None:
            pool_mask = pool_mask.to(dtype=attention_mask.dtype, device=attention_mask.device) * attention_mask
        logits = pooled_genome_logits(self.classifier, last_hidden_state, pool_mask)

        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            loss = self._pooled_subset_loss(logits, labels)

        if not return_dict:
            return (loss, None, logits)
        from bacformer.modeling.modeling_base import BacformerModelOutput  # local: remote-code-safe

        return BacformerModelOutput(
            loss=loss,
            logits=logits,
            last_hidden_state=outputs.last_hidden_state,
            attentions=outputs.attentions,
        )

    def _pooled_subset_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """The base model's loss, selected by ``config.problem_type`` exactly as upstream does."""
        import torch.nn.functional as functional  # upstream spells it F; spelled out here for the linter

        problem_type = self.config.problem_type
        if problem_type == "regression":
            return functional.mse_loss(logits.view(-1), labels.view(-1))
        if problem_type == "binary_classification":
            return functional.binary_cross_entropy_with_logits(logits.view(-1), labels.view(-1).type_as(logits))
        if problem_type == "single_label_classification":
            return functional.cross_entropy(logits.view(-1, self.config.num_labels), labels.view(-1))
        if problem_type == "multi_label_classification":
            return functional.binary_cross_entropy_with_logits(logits, labels)
        raise ValueError(f"unsupported problem_type {problem_type!r} for a pooled-subset model")


class PoolMaskTrainerMixin:
    """Mixed in front of ``BacformerLargeTrainer`` so the pool mask reaches the model.

    ⚠ **Why this exists at all.** Bacformer's own trainer does not call ``model(**inputs)``; its
    ``compute_loss`` pops four keys by name — ``protein_embeddings``, ``labels``, ``attention_mask``,
    ``contig_ids`` — and drops everything else the collator produced. So a ``pool_mask`` sitting in the
    batch never reaches the forward pass, and the arm trains on the genome mean. Caught by the Stage B
    smoke on its first submission: the model's own refusal fired, which is exactly the failure the
    refusal was written for.

    HF routes evaluation through ``compute_loss`` too whenever the batch carries labels, so overriding
    this one method covers training, the per-epoch evaluation and every holdout scored afterwards.
    """

    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):  # noqa: D102
        from bacformer.modeling.trainer import _extract_loss_and_logits

        pool_mask = inputs.pop("pool_mask", None)
        if pool_mask is None:
            raise ValueError(
                "a pooled-subset run reached compute_loss with no pool_mask in the batch. The dataset "
                "(PoolMaskDataset) and the collator both have to carry it; see finetune_amr.make_dataset."
            )
        outputs = model(
            protein_embeddings=inputs.pop("protein_embeddings"),
            labels=inputs.pop("labels"),
            attention_mask=inputs.pop("attention_mask", None),
            contig_ids=inputs.pop("contig_ids", inputs.pop("token_type_ids", None)),
            pool_mask=pool_mask,
        )
        loss, logits = _extract_loss_and_logits(outputs)
        if return_outputs:
            return loss, {"logits": logits}
        return loss


_ATTACHED: dict[type, type] = {}
_ATTACHED_TRAINERS: dict[type, type] = {}


def pool_mask_trainer_class(base: type) -> type:
    """``base`` with :class:`PoolMaskTrainerMixin` in front of it, cached.

    Raises
    ------
    TypeError
        If ``base`` computes its own loss from something other than the model's logits — a censored-MIC
        trainer, say. The mixin replaces ``compute_loss`` wholesale, so mixing it into such a trainer
        would silently discard that objective. Stage B is a binary arm; a MIC gene-subset arm needs its
        own pass-through, written against that trainer's loss.
    """
    if issubclass(base, PoolMaskTrainerMixin):
        return base
    if base.__name__ != "BacformerLargeTrainer":
        raise TypeError(
            f"pooling a node set is wired for BacformerLargeTrainer, not {base.__name__}: that trainer "
            "computes its own loss, and this mixin would replace it. Add a pass-through there instead."
        )
    subclass = _ATTACHED_TRAINERS.get(base)
    if subclass is None:
        subclass = type(f"PoolMasked{base.__name__}", (PoolMaskTrainerMixin, base), {})
        _ATTACHED_TRAINERS[base] = subclass
    return subclass


def attach_pool_mask_head(model: torch.nn.Module) -> torch.nn.Module:
    """Make ``model``'s genome head pool only what a ``pool_mask`` selects. Returns the same object.

    Re-classes the instance under a subclass of **its own** class, so every Hugging Face facility the
    training loop depends on — ``config``, ``save_pretrained``, gradient checkpointing, resume — keeps
    working on the model it was built for. The subclass is cached per base class, so attaching twice
    costs nothing and a resumed run re-attaches cleanly after ``from_pretrained`` rebuilds the base.

    ⚠ **The subclass deliberately borrows its base's ``__name__``, ``__qualname__`` and ``__module__``.**
    ``save_pretrained`` writes ``config.architectures = [type(model).__name__]`` and copies the source
    file that ``__module__`` names, and ``from_pretrained`` then looks that class up by name inside that
    file on the way back. A subclass built at runtime is in no file, so a distinct name turns every
    checkpoint into one that cannot be reloaded — which is fatal only at **link 2** of a chain, after a
    link has run and saved. Measured: the Stage B smoke's link 1 trained and checkpointed happily, and
    link 2 died in 21 s with ``module … has no attribute
    PoolMaskedBacformerLargeForGenomeClassification``. Borrowing the identity keeps the checkpoint
    indistinguishable from a stock one; what makes the arm a subset arm is the ``pool_mask`` in each
    batch, and ``run()`` re-attaches on every load, resume included. ``isinstance`` against
    :class:`PoolMaskedGenomeClassificationMixin` is how to tell them apart in code.

    Raises
    ------
    TypeError
        If the model has no ``bacformer`` encoder and ``classifier`` head to separate — i.e. it is not
        a genome-classification model, and the caller has pointed this at the wrong thing.
    """
    if isinstance(model, PoolMaskedGenomeClassificationMixin):
        return model
    for attribute in ("bacformer", "classifier"):
        if not hasattr(model, attribute):
            raise TypeError(
                f"{type(model).__name__} has no .{attribute}: a pooled-subset arm needs a genome-"
                "classification model whose encoder and pooling head can be given different masks"
            )
    base = type(model)
    subclass = _ATTACHED.get(base)
    if subclass is None:
        subclass = type(base.__name__, (PoolMaskedGenomeClassificationMixin, base), {
            "__qualname__": base.__qualname__,
            "__module__": base.__module__,
            "__doc__": base.__doc__,
        })
        _ATTACHED[base] = subclass
    model.__class__ = subclass
    logger.info("genome head now pools a chosen node set, not the genome mean")
    return model
