r"""GPU — ablate one protein at a time and record the shift in the model's logit.

Each genome is a sequence of protein embeddings. Replacing one protein's embedding with a zero
vector and re-running the model gives that gene's attribution: how much the model's output depended
on it. Over a genome this is one forward pass per protein, which is the whole cost of the method.

What is stored, and why it is the logit
---------------------------------------
captum returns ``f(x) - f(x with the gene ablated)``. Running that on the model's **probability**
gives a signed score in ``[-1, +1]``, which reads naturally — but it saturates. A model that is
confident at ``P = 1.000`` does not move when one gene of four thousand is removed, and the shift
vanishes below representable precision: the published Bacformer run found **1,895 of 4,242**
Salmonella genomes had zero attribution variance for exactly this reason, and a genome with zero
variance contributes nothing to any statistic.

So the target here is the **logit**, which never saturates, and each genome's base logit is stored
beside it. That loses nothing, because the probability-scale score comes back exactly:

.. code-block:: python

    delta_p = sigmoid(base_logit) - sigmoid(base_logit - attribution_logit)

One run, both scales, no saturation in the stored quantity.

Precision
---------
``--dtype bf16`` runs the weights as deployed. bf16 carries roughly three significant digits, so if a
base logit is ~8 and one gene shifts it by ~0.001, the difference may not be representable and
attributions come back quantised or flatly zero. ``--dtype fp32`` runs the same weights in higher-
precision arithmetic as a check. This is **not** the ``dtype="auto"`` trap: that was about loading
weights as fp32 for training and evaluation, where it measurably hurt. Here the weights are the
deployed ones either way, and only the arithmetic of an inference-only diagnostic changes.

Examples
--------
Smoke one genome end to end (a short GPU sbatch, never the login node)::

    python -m bacpredict.engine.explain.gene_attribution \\
        --organism tb --cohort-csv attribution_cohort_rifampin.csv \\
        --checkpoint "$B/train_tb_ast/checkpoints/mycobacterium_tuberculosis_rifampin_.../" \\
        --out-dir "$B/train_tb_ast/attribution/rifampin" --limit 1

One shard of an array job::

    python -m bacpredict.engine.explain.gene_attribution \\
        --organism tb --cohort-csv attribution_cohort_rifampin.csv \\
        --checkpoint "$CKPT" --out-dir "$OUT" \\
        --shard-index "$SLURM_ARRAY_TASK_ID" --n-shards 40

*P. aeruginosa*, integrated gradients on a rung-2 checkpoint, reading a second store. ``--esm-dir`` and
``--parquet-dir`` must name the **same** store: the flat-index guard compares one genome's ``.pt`` rows with
its parquet, so an ESM-C store with pseudogene rows checked against the parquets without them fails every
genome that has a pseudogene::

    python -m bacpredict.engine.explain.gene_attribution \\
        --organism pa --cohort-csv attribution_cohorts/ciprofloxacin.csv \\
        --checkpoint "$AMR/processed/cross_species_psaonly_v2/models/ciprofloxacin" \\
        --esm-dir "$AMR/processed/esm_with_pseudogenes" \\
        --parquet-dir "$AMR/processed/protein_sequences_with_pseudogenes" \\
        --method integrated_gradients --dtype fp32 --n-steps 200 --baseline "$BASELINE" --out-dir "$OUT"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from bacpredict.engine.concat.bacformer_genome_vectors import forward_inputs
from bacpredict.engine.config import store_paths
from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
from bacpredict.engine.explain.attribution_config import (
    DONOR_BANK_SIZE,
    SUBSTITUTION_GATE_MIN_DONORS,
)
from bacpredict.engine.finetune.evaluate import resolve_checkpoint_dir
from bacpredict.engine.gene_lr.locate_gene import flatten_proteins

logger = logging.getLogger(__name__)

DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}
GRADIENT_METHODS = ("integrated_gradients", "input_x_gradient")  # the straight-line path methods
# gradient_shap is a gradient method but not a path one: it averages over a *distribution* of baselines
# instead of integrating one line, so it has no completeness identity and takes no n_steps.
METHODS = ("ablation", *GRADIENT_METHODS, "gradient_shap")
NEEDS_BASELINE = (*GRADIENT_METHODS, "gradient_shap")


class LogitForward(torch.nn.Module):
    """Wrap a genome-classification model so its forward returns one logit per genome.

    captum needs a plain tensor of shape ``[batch]`` from the forward it perturbs. The deployed model
    returns a model-output object carrying ``logits`` of shape ``[batch, 1]``; this flattens that and
    casts to float32 so the subtraction captum performs is not itself done in bf16.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        protein_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        contig_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Return ``[batch]`` float32 logits for the given genome tensors."""
        out = self.model(
            protein_embeddings=protein_embeddings,
            attention_mask=attention_mask,
            contig_ids=contig_ids,
            return_dict=True,
        )
        return out.logits.reshape(-1).float()


def load_classifier(checkpoint: Path, device: str, dtype: torch.dtype) -> torch.nn.Module:
    """Load a deployed AMR fine-tune as a classification model, in eval mode.

    Loads the way :mod:`bacpredict.engine.finetune.evaluate` does — ``trust_remote_code`` so the
    checkpoint's own bundled ``modeling_bacformer.py`` runs, ``num_labels=1`` and
    ``problem_type="binary_classification"`` to match how it was trained. ``problem_type`` is safe
    here: the value only breaks HuggingFace's generic config reader on the ``Trainer`` resume path,
    not ``from_pretrained``.

    Parameters
    ----------
    checkpoint : pathlib.Path
        A run dir or a ``checkpoint-*`` dir; resolved by
        :func:`bacpredict.engine.finetune.evaluate.resolve_checkpoint_dir`.
    device : str
        ``"cuda"`` or ``"cpu"``.
    dtype : torch.dtype
        ``torch.bfloat16`` (as deployed) or ``torch.float32`` (precision check).

    Returns
    -------
    torch.nn.Module
        The model on ``device``, in eval mode, with gradients disabled.
    """
    from transformers import AutoModelForSequenceClassification

    model_dir = resolve_checkpoint_dir(Path(checkpoint))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), num_labels=1, problem_type="binary_classification",
        return_dict=True, trust_remote_code=True, torch_dtype=dtype,
    )
    model = model.to(device=device, dtype=dtype).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    logger.info("Loaded %s from %s as %s", type(model).__name__, model_dir, dtype)
    return model


def load_genome(esm_path: Path, device: str, model_dtype: torch.dtype) -> dict:
    """Read one genome's stored ``.pt`` and build the model's forward kwargs.

    Asserts the **plain per-protein layout** — one row per protein, no interleaved CLS/SEP rows.
    Two docstrings in this repo describe the Kp store as interleaved and the files on disk are not,
    so the layout is checked rather than assumed: an interleaved store would silently shift every
    flat index by one and quietly mis-attribute every gene.

    Parameters
    ----------
    esm_path : pathlib.Path
        The genome's ``{Sample}_esm_embeddings.pt``.
    device : str
        Device to place the tensors on.
    model_dtype : torch.dtype
        Dtype for the float tensors.

    Returns
    -------
    dict
        ``protein_embeddings`` ``[1, T, D]``, ``attention_mask`` ``[1, T]``, ``contig_ids`` ``[1, T]``.

    Raises
    ------
    ValueError
        If the store is the interleaved bundle layout, or its attention mask is not all ones.
    """
    store = torch.load(esm_path, map_location="cpu", weights_only=False)
    if "special_tokens_mask" in store:
        raise ValueError(
            f"{esm_path} is the interleaved Bacformer-input bundle (has special_tokens_mask). This "
            "module assumes the plain per-protein layout so that row i is protein i; ablating the "
            "bundle layout would attribute special tokens and shift every flat index."
        )
    inputs = forward_inputs(store, device, model_dtype)
    mask = inputs["attention_mask"]
    if not bool((mask == 1).all()):
        raise ValueError(f"{esm_path} has a padded attention_mask ({int((mask == 1).sum())}/{mask.numel()} real).")
    return inputs


def verify_protein_count(sample: str, n_rows: int, parquet_dir: Path, suffix: str) -> int | None:
    """Check the ``.pt`` row count against the sample's protein parquet; return the parquet count.

    The flat index only means anything if the embedding tensor and the annotation parquet agree on
    how many proteins the genome has. Embedding-time truncation keeps the first 6,000 proteins (TB/Kp;
    9,000 in the multi-species AMR stores), so a long genome can disagree — and a disagreement
    silently shifts gene identity for everything after the first missing protein.

    Parameters
    ----------
    sample : str
        Sample ID.
    n_rows : int
        Row count of the embedding tensor.
    parquet_dir : pathlib.Path
        Directory of ``{Sample}{suffix}`` parquets.
    suffix : str
        Parquet filename suffix.

    Returns
    -------
    int or None
        The parquet's flattened protein count, or ``None`` if the parquet is absent.

    Raises
    ------
    ValueError
        If the counts disagree.
    """
    path = parquet_dir / f"{sample}{suffix}"
    if not path.exists():
        logger.warning("No protein parquet for %s at %s; skipping the flat-index guard", sample, path)
        return None
    n_parquet = len(flatten_proteins(pd.read_parquet(path)))
    if n_parquet != n_rows:
        raise ValueError(
            f"{sample}: embedding has {n_rows} proteins but the parquet has {n_parquet}. The flat "
            "index is not trustworthy for this genome (embedding truncates at 6,000 proteins; 9,000 in the "
            "multi-species AMR stores)."
        )
    return n_parquet


def attribute_genome(
    wrapped: LogitForward,
    inputs: dict,
    *,
    perturbations_per_eval: int = 1,
    check_group_constant: bool = False,
) -> tuple[np.ndarray, float]:
    """Ablate every protein of one genome and return per-protein logit shifts plus the base logit.

    Parameters
    ----------
    wrapped : LogitForward
        The model, wrapped to return ``[batch]`` logits.
    inputs : dict
        Forward kwargs from :func:`load_genome`.
    perturbations_per_eval : int, default 1
        How many ablated copies to evaluate per forward pass. Larger values use the batch dimension
        that would otherwise sit idle; attention is memory-efficient (SDPA) so this scales.
    check_group_constant : bool, default False
        Verify captum gave every dimension of a group the same value before the sum is divided by
        the embedding width. Cheap, and run on the first genome to catch a captum behaviour change.

    Returns
    -------
    attributions : numpy.ndarray
        ``[n_proteins]`` float64 shift in the logit, one per protein, in flat order. Positive means
        removing the protein lowered the logit (pushed the model towards susceptible).
    base_logit : float
        The model's logit for the unablated genome.
    """
    from captum.attr import FeatureAblation

    embeddings = inputs["protein_embeddings"]
    _batch, n_proteins, width = embeddings.shape
    extra = (inputs["attention_mask"], inputs["contig_ids"])

    with torch.inference_mode():
        base_logit = float(wrapped(embeddings, *extra).item())

    # One group per protein: all `width` dims of token t share the group id t, so captum ablates a
    # whole protein at once rather than one embedding dimension at a time.
    feature_mask = torch.arange(n_proteins, device=embeddings.device).unsqueeze(0).unsqueeze(-1).expand(1, -1, width)

    ablator = FeatureAblation(wrapped)
    with torch.inference_mode():
        attributions = ablator.attribute(
            inputs=embeddings,
            baselines=torch.zeros_like(embeddings),
            additional_forward_args=extra,
            feature_mask=feature_mask,
            perturbations_per_eval=perturbations_per_eval,
        )

    attr = attributions[0].double()
    if check_group_constant:
        spread = (attr.max(dim=1).values - attr.min(dim=1).values).abs().max().item()
        if spread > 1e-6:
            raise ValueError(
                f"captum gave a protein's {width} dimensions differing attributions (max spread "
                f"{spread:.3g}); the sum-and-divide-by-{width} convention no longer holds."
            )
    # captum broadcasts a group's whole delta to each of its members, so the row sum is `width` times
    # the quantity we want.
    return (attr.sum(dim=1) / width).cpu().numpy(), base_logit


def attribute_genome_gradients(
    wrapped: LogitForward,
    inputs: dict,
    *,
    method: str = "integrated_gradients",
    baseline: torch.Tensor | None = None,
    n_steps: int = 200,
    internal_batch_size: int | None = 4,
    allow_zero_baseline: bool = False,
) -> tuple[np.ndarray, float, float]:
    """Attribute every protein of one genome by gradients, returning per-protein scores and the base logit.

    ⛔ **From the zero baseline both methods here are INVALID on this architecture — do not use
    them.** The checkpoint's bundled ``modeling_bacformer.py`` applies ``nn.LayerNorm`` as the
    *first* operation on the raw protein embeddings (``:642``, ``:666``), so ``f(alpha * x) == f(x)``
    exactly for ``alpha`` above ~1e-4. The model is degree-0 homogeneous in its input. By Euler's
    theorem ``input_x_gradient`` is then identically zero (measured ``-6.0e-08`` summed over a
    genome), and IG's integrand goes as ``1/alpha``. LayerNorm's ``eps`` keeps the integral finite
    but concentrates nearly all of it in ``alpha < ~5e-5`` — below the smallest Gauss-Legendre node
    at any affordable ``n_steps``. So the sum swings with ``n_steps`` instead of converging: it gave
    ``-0.0105`` against a target gap of ``+4.5516`` at ``n_steps=50``, and ``-10.51`` at
    ``n_steps=200``. *More* steps is *worse*. Measured on job 41324596.

    A gradient path is valid here only against a **non-degenerate baseline** (e.g. a cohort-mean
    protein, which is also the continuous form of a wild-type-substitution counterfactual) or on a
    **post-LayerNorm layer** (``LayerIntegratedGradients`` at ``bacformer.embeddings.norm1``), and
    then only at ``n_steps >= 200``: at ``n_steps=50`` completeness error on the real 30-layer model
    is 5-76%, where a 2-layer toy is exact. Neither variant is wired into this function yet.

    The cost argument for a gradient path still holds — ablation is one forward per protein
    (measured 1,250 s for a 4,071-protein TB genome in fp32, batched 16), against ``n_steps``
    forward-backward passes for the **whole genome at once** (measured 162 s at ``n_steps=200``).

    ⚠ The per-protein aggregation is **not** the one :func:`attribute_genome` uses. captum's
    ablation broadcasts a feature group's whole delta to every member, so that path sums and divides
    by the embedding width. A gradient method returns a genuine per-element attribution, and its
    completeness property is stated over their **sum** — so here the embedding dimension is summed
    and *not* divided. Dividing would silently rescale every score by 960.

    Parameters
    ----------
    wrapped : LogitForward
        The model, wrapped to return ``[batch]`` logits.
    inputs : dict
        Forward kwargs from :func:`load_genome`.
    method : {"integrated_gradients", "input_x_gradient"}, default "integrated_gradients"
        ``integrated_gradients`` integrates a path from ``baseline`` to the genome;
        ``input_x_gradient`` is a single-pass local approximation and is **identically zero** here,
        so it is only ever a diagnostic.
    baseline : torch.Tensor, optional
        The reference input. Either ``[width]`` — one protein vector, broadcast to every token, which
        is what :mod:`~bacpredict.engine.explain.build_cohort_mean_protein` produces — or the full
        ``[1, n_proteins, width]``. ``None`` means the zero baseline, which is degenerate here and
        refused unless ``allow_zero_baseline``.
    n_steps : int, default 200
        Path steps for integrated gradients. **Do not lower this.** At ``n_steps=50`` completeness
        error on the real 30-layer model was 4-76% across four genomes; at 200 it was 0.0-0.6%,
        where a 2-layer toy is exact at either (job 41326249).
    internal_batch_size : int, optional
        How many path steps captum evaluates per forward. Lower it if a long genome runs out of
        memory — the backward pass holds activations for 30 layers.
    allow_zero_baseline : bool, default False
        Escape hatch to reproduce the degenerate zero-baseline result deliberately. Never set it for
        a run whose numbers will be reported.

    Returns
    -------
    attributions : numpy.ndarray
        ``[n_proteins]`` float64, one score per protein in flat order. They sum to
        ``base_logit - baseline_logit`` (completeness), so the three returns are checkable against
        each other and no separate convergence delta is needed.
    base_logit : float
        The model's logit for the unperturbed genome.
    baseline_logit : float
        The model's logit for the baseline input. With the cohort-mean baseline this is very nearly
        genome-independent (measured -2.7569 to -2.7607 over four TB genomes), which is what makes
        scores comparable across genomes without any per-genome renormalisation.

    Raises
    ------
    ValueError
        If ``method`` is not a known gradient method.
    """
    from captum.attr import InputXGradient, IntegratedGradients

    if method not in GRADIENT_METHODS:
        raise ValueError(f"Unknown gradient method {method!r}; expected one of {sorted(GRADIENT_METHODS)}")

    embeddings = inputs["protein_embeddings"]
    extra = (inputs["attention_mask"], inputs["contig_ids"])

    if baseline is None:
        if not allow_zero_baseline:
            raise ValueError(
                "A zero baseline is degenerate on this architecture: LayerNorm runs first on the raw "
                "protein embeddings, so f(alpha*x) == f(x) and the attribution measures nothing. Pass "
                "a cohort-mean baseline (build_cohort_mean_protein), or allow_zero_baseline=True to "
                "reproduce the degenerate result on purpose."
            )
        baselines = torch.zeros_like(embeddings)
    elif baseline.dim() == 1:
        baselines = baseline.to(embeddings).reshape(1, 1, -1).expand_as(embeddings).contiguous()
    else:
        baselines = baseline.to(embeddings)
    if baselines.shape != embeddings.shape:
        raise ValueError(f"baseline shape {tuple(baselines.shape)} != genome {tuple(embeddings.shape)}")

    # No inference_mode anywhere in this function: it marks tensors in a way that permanently
    # excludes them from autograd, so the backward pass would fail. The model's parameters stay
    # requires_grad=False (set at load) — the gradient wanted here is with respect to the input.
    with torch.no_grad():
        base_logit = float(wrapped(embeddings, *extra).item())
        baseline_logit = float(wrapped(baselines, *extra).item())

    grad_input = embeddings.clone().detach().requires_grad_(True)
    if method == "integrated_gradients":
        attributions = IntegratedGradients(wrapped).attribute(
            inputs=grad_input,
            baselines=baselines,
            additional_forward_args=extra,
            n_steps=n_steps,
            internal_batch_size=internal_batch_size,
        )
    else:
        attributions = InputXGradient(wrapped).attribute(
            inputs=grad_input, additional_forward_args=extra,
        )

    # Sum, never divide — see the warning above.
    return attributions[0].detach().double().sum(dim=1).cpu().numpy(), base_logit, baseline_logit


class NodeBaseline:
    """A per-slot IG baseline: each protein measured against its own gene's susceptible consensus.

    Where :mod:`~bacpredict.engine.explain.build_cohort_mean_protein` gives one vector for every slot,
    this gives a *different* vector per slot — the wild-type reference for whichever Nuna node that
    slot's protein belongs to, from
    :mod:`~bacpredict.engine.explain.build_node_susceptible_baseline`. IG's baseline is a tensor the
    same shape as the input, so this costs no extra passes: one run of ``n_steps``, as before.

    What that changes is the meaning of completeness. ``sum(attr) == f(genome) - f(baseline)``, and
    the right-hand side becomes *this genome's alleles against a susceptible reference* — the same
    counterfactual :mod:`~bacpredict.engine.explain.substitute_wt_protein` applies one gene at a time.

    Slots below the donor gate
    --------------------------
    A node with fewer than ``min_donors`` single-copy susceptible donors has no usable consensus, and
    its slot is set to the **zero vector** instead (David, 2026-12-16), so those genes are ablated by
    the same pass rather than excluded from it.

    ⚠ The zero endpoint is the one this architecture is known to handle badly: LayerNorm runs first
    on the raw embeddings, so a slot held at ``alpha * x`` is *unchanged* along the whole path above
    ``alpha ~ 5e-5`` and its entire contribution concentrates below the smallest quadrature node. With
    every slot at zero that was measured as catastrophic (``-10.51`` against a ``+4.55`` gap at
    ``n_steps=200``, job 41324596). Here it is a small minority of slots — at a 20-donor gate the
    median genome sends 0.34 % of its slots to zero — so the damage is proportionally smaller, but the
    mechanism is the same and it lands in the one sum completeness checks. **The completeness guard is
    the detector**: if these slots corrupt the integral the run fails loudly rather than quietly.
    ``--below-gate hold`` instead pins such a slot to its own value, where it contributes exactly zero
    and drops out of the total; ``--below-gate cohort_mean`` gives it the generic-protein reference,
    which is the same endpoint as zero (``LayerNorm(0) == beta`` exactly) along a path the quadrature
    can resolve.

    Parameters
    ----------
    reference_path : pathlib.Path
        The ``.pt`` from :mod:`~bacpredict.engine.explain.build_node_susceptible_baseline`.
    assignments_path : pathlib.Path
        The Nuna assignment parquet. Must be the one the reference was built from.
    genomes : list of str
        The genomes this task will attribute; only their rows are read.
    min_donors : int
        A node needs at least this many single-copy susceptible donors to supply a consensus.
    below_gate : str
        ``"zero"``, ``"hold"`` or ``"cohort_mean"`` — what a slot below the gate is measured against.
    cohort_mean : torch.Tensor, optional
        The ``[width]`` generic-protein vector, required by ``below_gate="cohort_mean"``.
    """

    def __init__(
        self,
        reference_path: Path,
        assignments_path: Path,
        genomes: list[str],
        *,
        min_donors: int,
        below_gate: str = "zero",
        cohort_mean: torch.Tensor | None = None,
    ) -> None:
        payload = torch.load(reference_path, map_location="cpu", weights_only=False)
        self.consensus = payload["consensus"]
        self.width = int(payload["width"])
        self.min_donors = int(min_donors)
        self.below_gate = below_gate
        self.cohort_mean = cohort_mean
        if below_gate == "cohort_mean" and cohort_mean is None:
            raise ValueError("--below-gate cohort_mean needs --baseline, the generic-protein vector")
        counts = payload.get("n_single_copy_donors", payload["n_donors"])
        node_ids = payload["node_ids"].numpy()
        self.bank = payload.get("donor_bank")
        self._bank_row: dict[int, int] = {}
        if self.bank is not None:
            self._bank_row = {int(node): row for row, node in enumerate(payload["bank_node_ids"].tolist())}
        self._row = {int(node): row for row, node in enumerate(node_ids)}
        self._donors = counts.numpy()
        usable = self._donors >= self.min_donors
        if bool(torch.isnan(self.consensus[torch.from_numpy(np.flatnonzero(usable))]).any()):
            raise ValueError(f"{reference_path}: a node above the {min_donors}-donor gate has a NaN reference")
        self.n_usable_nodes = int(usable.sum())
        self.assignments = load_nuna_assignments(assignments_path, genomes=sorted(set(genomes)))
        logger.info(
            "node baseline %s: %d nodes, %d usable at >= %d donors; below-gate slots get %s",
            reference_path.name, len(node_ids), self.n_usable_nodes, self.min_donors, below_gate,
        )

    def for_genome(self, sample: str, embeddings: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Build this genome's ``[1, n_proteins, width]`` baseline and say how each slot was filled.

        Parameters
        ----------
        sample : str
            The genome id.
        embeddings : torch.Tensor
            Its ``[1, n_proteins, width]`` input, for shape, device, dtype — and for the values a
            held slot keeps.

        Returns
        -------
        baseline : torch.Tensor
            Same shape, device and dtype as ``embeddings``.
        counts : dict
            ``n_slots_reference`` / ``n_slots_below_gate`` / ``n_slots_unknown_node``.

        Raises
        ------
        ValueError
            If the genome has no Nuna rows, or its protein count disagrees with them. That shared flat
            index is the whole contract: off by one and every slot is measured against its neighbour's
            gene, and nothing downstream would notice.
        """
        nodes = self.assignments.node_ids(sample)
        if nodes is None:
            raise ValueError(f"{sample}: no rows in the Nuna assignment table, so no per-gene baseline exists")
        n_proteins = int(embeddings.shape[1])
        if nodes.shape[0] != n_proteins:
            raise ValueError(
                f"{sample}: store has {n_proteins} proteins but Nuna has {nodes.shape[0]} rows — "
                "the flat index does not line up, so the baseline would be measured against the wrong genes"
            )
        rows, usable = self._resolve(nodes, n_proteins)
        known = rows >= 0

        if self.below_gate == "hold":
            baseline = embeddings.clone()
        elif self.below_gate == "cohort_mean":
            baseline = self.cohort_mean.to(embeddings).reshape(1, 1, -1).expand_as(embeddings).contiguous()
        else:
            baseline = torch.zeros_like(embeddings)
        if usable.any():
            index = torch.from_numpy(np.flatnonzero(usable))
            baseline[0, index] = self.consensus[torch.from_numpy(rows[usable])].to(embeddings)
        return baseline, {
            "n_slots_reference": int(usable.sum()),
            "n_slots_below_gate": int(n_proteins - usable.sum()),
            "n_slots_unknown_node": int((~known).sum()),
        }

    def _resolve(self, nodes: np.ndarray, n_proteins: int) -> tuple[np.ndarray, np.ndarray]:
        """Each slot's row in the reference matrix, and whether its node clears the donor gate."""
        rows = np.array([self._row.get(int(node), -1) for node in nodes], dtype=np.int64)
        known = rows >= 0
        usable = np.zeros(n_proteins, dtype=bool)
        usable[known] = self._donors[rows[known]] >= self.min_donors
        return rows, usable

    def donor_draw(self, sample: str, embeddings: torch.Tensor, pick: np.ndarray) -> torch.Tensor:
        """One baseline *genome* assembled from individual donors — not the mean of them.

        GradientSHAP is an expectation over donors, and that is not the expectation's donor: the model
        is not linear in its input, so ``E[f(donor)] != f(E[donor])``. Each slot takes the ``pick[i]``-th
        banked susceptible copy of its own node, so the draw is independent per slot (David,
        2026-12-16). ⚠ A baseline built that way is a chimera no real genome resembles: linkage between
        neighbouring genes is destroyed, which matters here because a determinant's neighbours are
        known to carry its information.

        Slots whose node is below the gate follow ``below_gate``, exactly as the mean baseline does, so
        the two methods are measured against the same reference everywhere.

        Parameters
        ----------
        sample : str
            The genome id.
        embeddings : torch.Tensor
            Its ``[1, n_proteins, width]`` input.
        pick : numpy.ndarray
            ``[n_proteins]`` of bank indices, one donor per slot.

        Returns
        -------
        torch.Tensor
            ``[1, n_proteins, width]``, same device and dtype as ``embeddings``.

        Raises
        ------
        ValueError
            If the reference carries no donor bank — rebuild it with ``--bank-size``.
        """
        if self.bank is None:
            raise ValueError("this node reference holds no donor bank: rebuild with --bank-size")
        baseline, _ = self.for_genome(sample, embeddings)  # the mean, then overwrite the banked slots
        nodes = self.assignments.node_ids(sample)
        bank_rows = np.array([self._bank_row.get(int(node), -1) for node in nodes], dtype=np.int64)
        banked = bank_rows >= 0
        if banked.any():
            where = np.flatnonzero(banked)
            drawn = self.bank[torch.from_numpy(bank_rows[banked]), torch.from_numpy(pick[banked] % self.bank.shape[1])]
            baseline[0, torch.from_numpy(where)] = drawn.to(embeddings)
        return baseline

    def bank_size(self) -> int:
        """How many individual donors per node the bank holds (0 if there is none)."""
        return 0 if self.bank is None else int(self.bank.shape[1])


def draw_seed(sample: str, seed: int) -> int:
    """Per-genome RNG seed for a draw-based attribution, reproducible across processes.

    ⚠ NOT ``hash((sample, seed))``. Python salts the hashing of ``str`` per interpreter
    (``PYTHONHASHSEED``), so that value differs between runs on the same machine and the promise
    that a resume reproduces a genome's numbers is void. ``blake2b`` is a pure function of the
    bytes, so two runs, two shards and two machines agree.

    Parameters
    ----------
    sample : str
        The genome id.
    seed : int
        The run's seed.

    Returns
    -------
    int
        A 64-bit seed for :func:`numpy.random.default_rng`.
    """
    return int.from_bytes(hashlib.blake2b(f"{sample}\x00{seed}".encode(), digest_size=8).digest(), "big")


def attribute_genome_gradient_shap(
    wrapped: LogitForward,
    inputs: dict,
    node_baseline: NodeBaseline,
    sample: str,
    *,
    n_samples: int = 20,
    draw: str = "random",
    seed: int = 0,
) -> tuple[np.ndarray, float, float]:
    """GradientSHAP against a per-slot distribution of real susceptible donors.

    Written out rather than called through ``captum.attr.GradientShap`` for one reason: that class
    hands ``NoiseTunnel`` no ``nt_samples_batch_size``, so all ``n_samples`` genomes go through the
    30-layer model in one batch. At 20 samples of ~6,100 proteins that is a ~470 MB input and far more
    in activations — it will not fit beside the model. One draw at a time is the same estimator with a
    batch we control. ``test_gradient_shap_matches_captum_on_a_toy`` pins the two together.

    The estimator, with ``stdevs = 0``::

        attr = mean over s of   (x - b_s) * grad f(alpha_s * x + (1 - alpha_s) * b_s),
        b_s drawn from the baseline distribution, alpha_s ~ U(0, 1)

    Parameters
    ----------
    wrapped : LogitForward
        The model, returning ``[batch]`` logits.
    inputs : dict
        Forward kwargs from :func:`load_genome`.
    node_baseline : NodeBaseline
        Supplies the per-slot donor draws.
    sample : str
        The genome id, for the draw and for the seed.
    n_samples : int, default 20
        Draws to average. Each is one forward-backward pass, so 20 costs a tenth of a 200-step IG.
    draw : {"random", "stratified"}, default "random"
        ``random`` is captum's: each slot's donor is drawn with replacement, so over a 20-donor bank
        ``n_samples=20`` touches about 63 % of the donors. ``stratified`` uses donor ``s`` of every
        node at draw ``s``, so each is used exactly once — the same estimand, lower variance.
    seed : int, default 0
        Combined with ``sample`` so a resume reproduces the genome's numbers exactly.

    Returns
    -------
    attributions : numpy.ndarray
        ``[n_proteins]`` float64, summed over the embedding width (never divided).
    base_logit : float
        The model's logit for the genome.
    baseline_logit : float
        The mean logit over the drawn baselines — reported for scale. ⚠ GradientSHAP has **no**
        completeness guarantee, so ``sum(attr)`` is an estimate of ``f(x) - E[f(b)]``, not an identity.
    """
    extra = (inputs["attention_mask"], inputs["contig_ids"])
    embeddings = inputs["protein_embeddings"]
    n_proteins = int(embeddings.shape[1])
    bank = node_baseline.bank_size()
    if bank == 0:
        raise ValueError("gradient_shap needs a node reference built with --bank-size")
    rng = np.random.default_rng(draw_seed(sample, seed))

    with torch.no_grad():
        base_logit = float(wrapped(embeddings, *extra).item())

    total = torch.zeros(n_proteins, dtype=torch.float64)
    baseline_logits = []
    for step in range(n_samples):
        pick = (rng.integers(0, bank, size=n_proteins) if draw == "random"
                else np.full(n_proteins, step % bank, dtype=np.int64))
        baseline = node_baseline.donor_draw(sample, embeddings, pick)
        with torch.no_grad():
            baseline_logits.append(float(wrapped(baseline, *extra).item()))
        alpha = float(rng.uniform(0.0, 1.0))
        scaled = (alpha * embeddings + (1.0 - alpha) * baseline).detach().requires_grad_(True)
        (gradient,) = torch.autograd.grad(wrapped(scaled, *extra).sum(), scaled)
        total += ((embeddings - baseline) * gradient)[0].double().sum(dim=1).cpu()
    return (total / n_samples).numpy(), base_logit, float(np.mean(baseline_logits))


def displacement_times_gradient(
    wrapped: LogitForward,
    inputs: dict,
    baselines: torch.Tensor,
) -> np.ndarray:
    """``(x - b) . grad f(x)`` per protein — one-step IG, for the cost of one extra pass.

    Captum's ``InputXGradient`` carries an implicit **zero** baseline, which this architecture
    destroys: LayerNorm first makes ``f(alpha * x) == f(x)``, so by Euler's theorem ``sum(x . grad f)``
    is identically zero (measured ``-6.0e-08`` over a genome). The degeneracy is the baseline, not the
    formula. Against a real baseline the same product is the first-order approximation to the IG being
    computed alongside it — a free comparator: if it tracks the 200-step integral, a later screen can
    use it at 1/200 the cost; if it does not, curvature along the path is doing the work.

    Gauss-Legendre never evaluates ``alpha = 1``, so this needs its own forward-backward — one pass
    beside ``n_steps``, about 0.5 % more work.

    Parameters
    ----------
    wrapped : LogitForward
        The model, returning ``[batch]`` logits.
    inputs : dict
        Forward kwargs from :func:`load_genome`.
    baselines : torch.Tensor
        The same baseline the integral uses, ``[1, n_proteins, width]``.

    Returns
    -------
    numpy.ndarray
        ``[n_proteins]`` float64. Summed over the embedding width, never divided — the same
        convention as the gradient path above.
    """
    extra = (inputs["attention_mask"], inputs["contig_ids"])
    grad_input = inputs["protein_embeddings"].clone().detach().requires_grad_(True)
    logit = wrapped(grad_input, *extra).sum()
    (gradient,) = torch.autograd.grad(logit, grad_input)
    product = (grad_input.detach() - baselines.to(grad_input)) * gradient
    return product[0].double().sum(dim=1).cpu().numpy()


def delta_probability(base_logit, attribution_logit):
    """Convert a stored logit shift into the probability-scale attribution, exactly.

    The run stores ``attribution_logit`` and each genome's ``base_logit``; this recovers the signed
    probability shift that attributing ``sigmoid(logit)`` directly would have produced, without the
    saturation that makes that quantity degenerate on a confident model.

    Parameters
    ----------
    base_logit : float or numpy.ndarray
        The genome's logit with nothing ablated.
    attribution_logit : float or numpy.ndarray
        The stored per-gene shift, ``f(x) - f(x ablated)``.

    Returns
    -------
    numpy.ndarray
        ``sigmoid(base) - sigmoid(base - attribution)``, in ``[-1, +1]``. Positive means removing the
        gene lowered the model's probability of resistance.
    """
    def _sigmoid(x):
        return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x, dtype=np.float64)))

    base = np.asarray(base_logit, dtype=np.float64)
    attr = np.asarray(attribution_logit, dtype=np.float64)
    return _sigmoid(base) - _sigmoid(base - attr)


def check_baseline_store(baseline: Path, esm_dir: Path, strict: bool) -> None:
    """Refuse a baseline averaged over a different ESM store than the one being attributed.

    ``build_cohort_mean_protein`` writes ``<baseline>.json`` with the ``esm_dir`` it averaged. Integrated gradients
    stays internally consistent (complete) against any baseline vector, so a baseline from the wrong store would pass
    every check and still measure from an origin that is not the cohort mean of the genomes attributed.

    Parameters
    ----------
    baseline : Path
        The baseline tensor.
    esm_dir : Path
        The store this run reads.
    strict : bool
        Refuse (rather than warn about) a baseline from another store, one with no manifest, or one whose manifest
        records a relative store. pa is strict; tb/kp only warn, so their existing runs behave as before.
    """
    manifest_path = Path(baseline).with_suffix(".json")
    if not manifest_path.exists():
        if strict:
            raise SystemExit(f"{manifest_path} is missing: cannot check which store the baseline was averaged over")
        logger.warning("%s is missing: the baseline's store cannot be checked", manifest_path)
        return
    try:
        built_from = json.loads(manifest_path.read_text()).get("esm_dir")
    except (json.JSONDecodeError, AttributeError) as exc:
        raise SystemExit(f"{manifest_path} is not a baseline manifest: {exc}") from None
    if built_from is not None and not Path(built_from).is_absolute():
        # Written relative to wherever the baseline was built (manifests before esm_dir was resolved): it cannot be
        # resolved from here, and resolving it against this run's directory could name another store.
        if strict:
            raise SystemExit(f"{manifest_path} records a relative esm_dir ({built_from}): rebuild the baseline")
        logger.warning("%s records a relative esm_dir (%s): the baseline's store cannot be checked",
                       manifest_path, built_from)
        return
    if built_from is None or Path(built_from).resolve() != Path(esm_dir).resolve():
        message = f"baseline {baseline} was averaged over {built_from}, but this run reads {esm_dir}"
        if strict:
            raise SystemExit(message)
        # tb/kp: warn only. Their baselines of record were averaged over attribution subsets of the same .pt files
        # (TB rifampin: train_tb_ast/attribution/esm_subset), which a directory comparison cannot tell apart.
        logger.warning("%s", message)


def same_inputs(out_path: Path, provenance: dict[bytes, bytes], sample: str) -> bool:
    """False if an existing attribution parquet records a different store or baseline than this run's.

    A parquet written before these keys existed records none of them and is judged on precision and method alone.
    """
    try:
        existing = pq.read_schema(out_path).metadata or {}
    except Exception:  # noqa: BLE001 - unreadable files are handled (recomputed) by the caller's own check
        return True
    differs = [k.decode() for k, v in provenance.items() if k in existing and existing[k] != v]
    if differs:
        logger.warning("%s exists but was attributed with a different %s — recomputing", sample, ", ".join(differs))
    return not differs


def shard(frame: pd.DataFrame, shard_index: int | None, n_shards: int | None) -> pd.DataFrame:
    """Return this task's contiguous slice of the cohort, or the whole frame when unsharded."""
    if shard_index is None or n_shards is None:
        return frame
    if not 0 <= shard_index < n_shards:
        raise ValueError(f"shard-index {shard_index} out of range for n-shards {n_shards}")
    bounds = np.linspace(0, len(frame), n_shards + 1).astype(int)
    return frame.iloc[bounds[shard_index]: bounds[shard_index + 1]]


def main(argv: list[str] | None = None) -> None:
    """CLI entry point — attribute every genome in this shard of the cohort."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--organism", required=True, choices=("tb", "kp", "pa"), help="Organism key.")
    parser.add_argument("--cohort-csv", type=Path, required=True, help="Cohort table from select_attribution_cohort.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Deployed fine-tune run or checkpoint dir.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where per-genome parquets are written.")
    parser.add_argument("--esm-dir", type=Path, default=None, help="Override the ESM store directory.")
    parser.add_argument("--parquet-dir", type=Path, default=None,
                        help="Override the protein-parquet directory the flat-index guard reads. Point it at "
                             "the store --esm-dir belongs to.")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bf16",
                        help="bf16 matches deployment; fp32 is the precision check.")
    parser.add_argument("--method", choices=METHODS, default="ablation",
                        help="ablation deletes each protein and is the only validated choice; the "
                             "gradient methods are DEGENERATE on this architecture (input LayerNorm "
                             "makes the model scale-invariant) and must not be used.")
    parser.add_argument("--perturbations-per-eval", type=int, default=1,
                        help="Ablation only — ablated copies per forward pass.")
    parser.add_argument("--n-steps", type=int, default=200,
                        help="integrated_gradients only — path steps. Do NOT lower: at 50 the "
                             "completeness error on the real model was 4-76%%, at 200 it was 0.0-0.6%%.")
    parser.add_argument("--baseline", type=Path, default=None,
                        help="Gradient methods — a [width] baseline protein vector from "
                             "build_cohort_mean_protein, broadcast to every token. Required unless "
                             "--allow-zero-baseline.")
    parser.add_argument("--node-baseline", type=Path, default=None,
                        help="Per-slot baseline: the .pt from build_node_susceptible_baseline, so every protein "
                             "is measured against its own Nuna node's susceptible consensus rather than one "
                             "generic protein. Needs --nuna-assignments. Costs no extra passes.")
    parser.add_argument("--nuna-assignments", type=Path, default=None,
                        help="The Nuna assignment parquet the node baseline was built from.")
    parser.add_argument("--min-donors", type=int, default=SUBSTITUTION_GATE_MIN_DONORS,
                        help="A node supplies a consensus only with at least this many single-copy susceptible "
                             "donors. Below it, --below-gate decides what the slot is measured against.")
    parser.add_argument("--below-gate", choices=("zero", "hold", "cohort_mean"), default="zero",
                        help="A slot whose node is below --min-donors: zero (ablation by the same pass; the "
                             "endpoint this architecture handles worst), hold (its own value, so it contributes "
                             "exactly zero), or cohort_mean (the generic protein, same endpoint as zero but a "
                             "path the quadrature can resolve).")
    parser.add_argument("--shap-samples", type=int, default=DONOR_BANK_SIZE,
                        help="gradient_shap: donor draws to average. Each is one forward-backward pass.")
    parser.add_argument("--shap-draw", choices=("random", "stratified"), default="random",
                        help="random is captum's (donors drawn with replacement); stratified uses each banked "
                             "donor exactly once — same estimand, lower variance.")
    parser.add_argument("--shap-seed", type=int, default=0,
                        help="Combined with the genome id, so a resume reproduces its numbers.")
    parser.add_argument("--displacement-gradient", action="store_true",
                        help="Also write (x - b).grad f(x) per protein: one-step IG, one extra pass, a free "
                             "comparator for whether curvature along the path is doing the work.")
    parser.add_argument("--allow-zero-baseline", action="store_true",
                        help="Reproduce the DEGENERATE zero-baseline gradient deliberately. The input "
                             "LayerNorm makes the model scale-invariant, so it measures nothing. Never "
                             "set this for a run whose numbers will be reported.")
    parser.add_argument("--max-completeness-error", type=float, default=0.02,
                        help="Gradient methods — relative completeness tolerance. A genome fails only "
                             "if it exceeds this AND --max-completeness-abs.")
    parser.add_argument("--max-completeness-abs", type=float, default=0.05,
                        help="Gradient methods — absolute completeness tolerance, in logits. Needed "
                             "because a genome sitting near the baseline's logit has a near-zero gap, "
                             "where an ordinary absolute error is a huge relative one.")
    parser.add_argument("--internal-batch-size", type=int, default=4,
                        help="integrated_gradients only — path steps per forward; lower it on OOM.")
    parser.add_argument("--shard-index", type=int, default=None, help="This array task's index.")
    parser.add_argument("--n-shards", type=int, default=None, help="Total array tasks.")
    parser.add_argument("--limit", type=int, default=None, help="Stop after this many genomes (smoke tests).")
    parser.add_argument("--skip-protein-count-check", action="store_true",
                        help="Skip the .pt-vs-parquet flat-index guard (not recommended).")
    parser.add_argument("--overwrite", action="store_true", help="Recompute genomes that already have output.")
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        logger.warning("No GPU visible — this will be far too slow for anything but a unit test.")
    dtype = DTYPES[args.dtype]

    cohort = pd.read_csv(args.cohort_csv, low_memory=False)
    cohort["Sample"] = cohort["Sample"].astype(str)
    cohort = shard(cohort, args.shard_index, args.n_shards)
    if args.limit is not None:
        cohort = cohort.head(args.limit)
    logger.info("This task will attribute %d genomes by %s (%s)", len(cohort), args.method, args.dtype)

    paths = store_paths(args.organism)
    if args.organism == "pa" and (args.esm_dir is None or args.parquet_dir is None):
        # P. aeruginosa has two stores (with and without pseudogene rows) and nothing in a genome's .pt says which
        # one it came from: the run must name its store, both halves of it.
        parser.error("--organism pa needs --esm-dir and --parquet-dir, naming the same store")
    for flag, value in (("--esm-dir", args.esm_dir), ("--parquet-dir", args.parquet_dir)):
        # A mistyped directory must not pass: a missing parquet switches the flat-index guard off for that genome.
        if value is not None and not Path(value).is_dir():
            parser.error(f"{flag} {value} is not a directory")
    esm_dir = args.esm_dir or paths.esm_dir
    parquet_dir = Path(args.parquet_dir or paths.parquet_dir)
    logger.info("stores: embeddings %s, parquets %s", esm_dir, parquet_dir)

    baseline_vector = None
    baseline_sha256 = "none"
    node_baseline = None
    node_baseline_sha256 = "none"
    if args.node_baseline is not None:
        if args.method not in NEEDS_BASELINE:
            parser.error("--node-baseline only applies to a gradient method")
        if args.nuna_assignments is None:
            parser.error("--node-baseline needs --nuna-assignments, the table it was built from")
    if args.method == "gradient_shap" and args.node_baseline is None:
        parser.error("gradient_shap draws its baselines from the donor bank: pass --node-baseline "
                     "(built with --bank-size) and --nuna-assignments")
    if args.method in GRADIENT_METHODS:
        if args.node_baseline is not None and args.baseline is not None and args.below_gate != "cohort_mean":
            parser.error("--baseline and --node-baseline are two different baselines; pass --node-baseline "
                         "alone, or both only with --below-gate cohort_mean")
        if args.baseline is not None:
            baseline_vector = torch.load(args.baseline, map_location="cpu", weights_only=False)
            baseline_sha256 = hashlib.sha256(Path(args.baseline).read_bytes()).hexdigest()
            logger.info("baseline %s: shape %s, L2 %.4f, sha256 %s", args.baseline.name,
                        tuple(baseline_vector.shape), float(baseline_vector.norm()), baseline_sha256[:12])
            check_baseline_store(args.baseline, Path(esm_dir), strict=args.organism == "pa")
        elif args.node_baseline is None and not args.allow_zero_baseline:
            parser.error(
                f"--method {args.method} needs --baseline or --node-baseline: a zero baseline is degenerate on this "
                "architecture (LayerNorm runs first on the raw embeddings, so f(alpha*x) == f(x)). "
                "Build one with build_cohort_mean_protein, or pass --allow-zero-baseline to "
                "reproduce the degenerate result on purpose."
            )
    if args.node_baseline is not None:
        node_baseline_sha256 = hashlib.sha256(Path(args.node_baseline).read_bytes()).hexdigest()
        check_baseline_store(args.node_baseline, Path(esm_dir), strict=args.organism == "pa")
        node_baseline = NodeBaseline(
            Path(args.node_baseline), Path(args.nuna_assignments), cohort["Sample"].tolist(),
            min_donors=args.min_donors, below_gate=args.below_gate, cohort_mean=baseline_vector,
        )
        logger.info("node baseline sha256 %s", node_baseline_sha256[:12])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = load_classifier(args.checkpoint, device, dtype)
    wrapped = LogitForward(model)

    # What else a genome's scores depend on, written into each parquet's metadata: a resume accepts an existing
    # parquet only if it was attributed from the same store, baseline, checkpoint and number of IG steps.
    provenance = {b"bacpredict_esm_dir": str(Path(esm_dir).resolve()).encode(),
                  b"bacpredict_parquet_dir": str(parquet_dir.resolve()).encode(),
                  b"bacpredict_baseline_sha256": baseline_sha256.encode(),
                  b"bacpredict_node_baseline_sha256": node_baseline_sha256.encode(),
                  b"bacpredict_min_donors": (str(args.min_donors) if node_baseline else "na").encode(),
                  b"bacpredict_below_gate": (args.below_gate if node_baseline else "na").encode(),
                  b"bacpredict_shap": (f"{args.shap_samples}:{args.shap_draw}:{args.shap_seed}"
                                       if args.method == "gradient_shap" else "na").encode(),
                  b"bacpredict_checkpoint": str(Path(args.checkpoint).resolve()).encode(),
                  b"bacpredict_n_steps": (str(args.n_steps) if args.method in GRADIENT_METHODS else "na").encode()}
    manifest: list[dict] = []
    failures = 0
    first = True
    for row in cohort.itertuples(index=False):
        sample = str(row.Sample)
        out_path = args.out_dir / f"{sample}_attribution.parquet"
        stale = out_path.exists() and not args.overwrite and not same_inputs(out_path, provenance, sample)
        if stale:
            pass  # recomputed below: it was attributed from other inputs
        elif out_path.exists() and not args.overwrite:
            # A resume must not mix precisions. bf16 and fp32 attributions are different numbers
            # (bf16 quantises most genes to exactly zero), so a finished bf16 genome must not be
            # accepted as satisfying an fp32 run. A parquet that cannot be read is treated as a
            # half-written casualty of a killed job and recomputed.
            try:
                existing = pq.read_schema(out_path).metadata or {}
                done_dtype = existing.get(b"bacpredict_dtype", b"").decode() or "unknown"
                done_method = existing.get(b"bacpredict_method", b"").decode() or "ablation"
                if done_method != args.method:
                    # An ablation score and a gradient score are different quantities on different
                    # scales; one must never be accepted as satisfying a run of the other.
                    logger.warning("%s exists but was computed by %s, not %s — recomputing",
                                   sample, done_method, args.method)
                    done_dtype = "<other-method>"
            except Exception:  # noqa: BLE001 - any unreadable file is simply redone
                logger.warning("%s exists but is unreadable; recomputing", out_path.name)
                done_dtype = None
            if done_dtype == args.dtype:
                logger.info("%s already done in %s; skipping", sample, args.dtype)
                continue
            if done_dtype is not None:
                logger.warning("%s exists but was computed in %s, not %s — recomputing",
                               sample, done_dtype, args.dtype)

        esm_path = Path(esm_dir) / f"{sample}{paths.esm_suffix}"
        if not esm_path.exists():
            logger.error("No embedding for %s at %s; skipping", sample, esm_path)
            if stale:
                # Its parquet from other inputs would stand beside this run's outputs as if it were one of them.
                failures += 1
                manifest.append({"Sample": sample, "status": "failed", "path": str(esm_path),
                                 "error": f"no embedding in this store, and {out_path.name} was attributed from "
                                          "other inputs: remove it or use a fresh --out-dir"})
            else:
                manifest.append({"Sample": sample, "status": "missing_embedding", "path": str(esm_path)})
            continue

        started = time.perf_counter()
        # Reset before the try, so a genome that fails at load or at the flat-index guard reports these as not
        # computed. Set inside the try they were unbound on the first genome (the handler then raised
        # UnboundLocalError and killed the shard) and the previous genome's values on every later one.
        baseline_logit = None
        completeness_rel_err = None
        completeness_abs_err = None
        slot_counts: dict[str, int] = {}
        try:
            inputs = load_genome(esm_path, device, dtype)
            n_proteins = int(inputs["protein_embeddings"].shape[1])
            if not args.skip_protein_count_check:
                n_parquet = verify_protein_count(sample, n_proteins, parquet_dir, paths.parquet_suffix)
                if n_parquet is None and args.organism == "pa":
                    # tb/kp only warn; for pa the guard is what ties a .pt to its store's parquets (flat_index)
                    raise ValueError(f"{sample}: no protein parquet in {parquet_dir}: the flat-index guard cannot run")

            if args.method == "ablation":
                attributions, base_logit = attribute_genome(
                    wrapped, inputs,
                    perturbations_per_eval=args.perturbations_per_eval,
                    check_group_constant=first,
                )
                baseline_logit = float("nan")
            elif args.method == "gradient_shap":
                attributions, base_logit, baseline_logit = attribute_genome_gradient_shap(
                    wrapped, inputs, node_baseline, sample,
                    n_samples=args.shap_samples, draw=args.shap_draw, seed=args.shap_seed,
                )
                # No completeness identity to check: this is an expectation over baselines, not an
                # integral along one path. Record the slot counts so the reference is still auditable.
                _, slot_counts = node_baseline.for_genome(sample, inputs["protein_embeddings"])
            else:
                genome_baseline = baseline_vector
                if node_baseline is not None:
                    genome_baseline, slot_counts = node_baseline.for_genome(
                        sample, inputs["protein_embeddings"])
                attributions, base_logit, baseline_logit = attribute_genome_gradients(
                    wrapped, inputs,
                    method=args.method,
                    baseline=genome_baseline,
                    n_steps=args.n_steps,
                    internal_batch_size=args.internal_batch_size,
                    allow_zero_baseline=args.allow_zero_baseline,
                )
                if args.displacement_gradient:
                    if genome_baseline is None:
                        raise ValueError("--displacement-gradient needs a baseline to displace from")
                    reference = (genome_baseline if genome_baseline.dim() == 3 else
                                 genome_baseline.to(inputs["protein_embeddings"]).reshape(1, 1, -1)
                                 .expand_as(inputs["protein_embeddings"]))
                    displacement = displacement_times_gradient(wrapped, inputs, reference)
                # Completeness is the gradient path's only self-check, and it is cheap. A run whose
                # attributions do not sum to the gap it claims to explain is not interpretable, and
                # that failure is silent — it was how the zero-baseline degeneracy was caught at all.
                gap = base_logit - baseline_logit
                completeness_abs_err = abs(float(attributions.sum()) - gap)
                if abs(gap) > 1e-9:
                    completeness_rel_err = completeness_abs_err / abs(gap)
                    # A relative criterion alone is wrong here: a genome whose logit sits near the
                    # baseline's has a near-zero gap, so an ordinary absolute error of ~0.01 logits
                    # becomes a huge *relative* one. Measured on job 41409294: SAMEA7562747 failed at
                    # 20.5% relative while its absolute error was 0.015, in line with every genome
                    # that passed. Fail only when BOTH tolerances are exceeded — the degeneracy this
                    # guard exists to catch missed by 15 logits, so nothing real slips through.
                    if (completeness_rel_err > args.max_completeness_error
                            and completeness_abs_err > args.max_completeness_abs):
                        raise ValueError(
                            f"{sample}: attributions sum to {attributions.sum():.4f} but the gap is "
                            f"{gap:.4f} ({completeness_rel_err:.1%} relative, {completeness_abs_err:.4f} "
                            f"absolute; limits {args.max_completeness_error:.1%} and "
                            f"{args.max_completeness_abs}). Raise --n-steps or check the baseline."
                        )
            first = False
            elapsed = time.perf_counter() - started

            columns = {
                "Sample": [sample] * n_proteins,
                "flat_index": np.arange(n_proteins, dtype=np.int32),
                "attribution_logit": attributions,
                "base_logit": np.full(n_proteins, base_logit, dtype=np.float64),
                "baseline_logit": np.full(n_proteins, baseline_logit, dtype=np.float64),
            }
            if args.displacement_gradient and args.method in GRADIENT_METHODS:  # not for gradient_shap
                columns["displacement_gradient"] = displacement
            table = pa.Table.from_pydict(columns)
            # dtype travels with the data, so a later reader never has to guess which precision
            # produced a score, and the resume check above can tell them apart.
            table = table.replace_schema_metadata({b"bacpredict_dtype": args.dtype.encode(),
                                                   b"bacpredict_method": args.method.encode(), **provenance})
            # Write beside the target then rename: a killed job leaves no half-written parquet that
            # the next run would mistake for finished work.
            tmp_path = out_path.with_suffix(".parquet.partial")
            pq.write_table(table, tmp_path)
            tmp_path.replace(out_path)
        except Exception as exc:  # one bad genome must not kill the rest of the shard
            logger.exception("%s failed; continuing with the rest of the shard", sample)
            failures += 1
            manifest.append({"Sample": sample, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                             "dtype": args.dtype, "method": args.method,
                             "baseline_logit": baseline_logit,
                             "completeness_rel_err": completeness_rel_err,
                             "completeness_abs_err": completeness_abs_err})
            continue

        manifest.append({
            "Sample": sample, "status": "ok", "n_proteins": n_proteins, "base_logit": base_logit,
            "ast_label": int(getattr(row, "ast_label", -1)), "seconds": round(elapsed, 1),
            "dtype": args.dtype, "method": args.method,
            "baseline_logit": baseline_logit,
            "completeness_abs_err": completeness_abs_err,
            **slot_counts,
        })
        logger.info("%s: %d proteins, base logit %+.4f, %.1fs (%.1f ms/protein)",
                    sample, n_proteins, base_logit, elapsed, 1000 * elapsed / max(n_proteins, 1))

    # Always written, even when empty: a shard that legitimately had nothing to do and a shard that
    # died before its first genome must not look the same to whoever audits the fan-out.
    tag = "all" if args.shard_index is None else f"shard{args.shard_index:04d}"
    manifest_path = args.out_dir / f"attribution_manifest_{tag}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("Wrote %s (%d genomes, %d failed)", manifest_path, len(manifest), failures)
    if failures:
        raise SystemExit(f"{failures} genome(s) failed in this shard; see {manifest_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    main()
