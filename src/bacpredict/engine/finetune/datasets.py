"""Shared PyTorch dataset classes for Bacformer fine-tuning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class LabelInjectingFileDataset(torch.utils.data.Dataset):
    """Lazy dataset that loads original ESM embedding files and injects labels at read time.

    No pre-built labeled ``.pt`` copies are required. The ``label_map`` dict is small
    (sample_id → int) and is safely copied to DataLoader worker processes via pickling.
    The embedding tensors are loaded one file at a time in ``__getitem__`` — the full
    dataset is never resident in memory simultaneously.

    Parameters
    ----------
    sample_ids : list[str]
        Ordered list of sample IDs to serve. Controls ``__len__`` and index→sample mapping.
    embeddings_dir : Path
        Directory containing ``{sample_id}_esm_embeddings.pt`` files.
    label_map : dict[str, int]
        Mapping from sample_id to integer label (0 or 1 for binary tasks).
    label_column : str
        Name used to describe the label in log messages (e.g. ``"blood_vs_faeces_label"``).
    """

    def __init__(
        self,
        sample_ids: list[str],
        embeddings_dir: Path,
        label_map: dict[str, int],
        label_column: str,
    ) -> None:
        self.sample_ids = list(sample_ids)
        self.embeddings_dir = Path(embeddings_dir)
        self.label_map = label_map
        self.label_column = label_column

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> dict:
        sample_id = self.sample_ids[idx]
        embed_path = self.embeddings_dir / f"{sample_id}_esm_embeddings.pt"

        if not embed_path.exists():
            raise FileNotFoundError(f"Embedding file not found for {sample_id}: {embed_path}")

        data = torch.load(embed_path, map_location="cpu", weights_only=False)

        prot_embeddings = data.get("prot_embeddings", data.get("protein_embeddings"))
        if prot_embeddings is None:
            raise KeyError(f"Sample {sample_id} is missing 'prot_embeddings'/'protein_embeddings'.")

        # One input dtype whatever the store holds. The TB/Kp stores are fp32 (returned untouched: ``.float()``
        # is a no-op on fp32), the multi-species AMR store is bf16, and a cross-species store mixes both through
        # symlinked Kp files. bf16 -> fp32 is exact, so every genome reaches the model as the fp32 input the TB/Kp
        # models were trained on, and a batch never mixes dtypes.
        if prot_embeddings.is_floating_point() and prot_embeddings.dtype != torch.float32:
            prot_embeddings = prot_embeddings.float()

        if prot_embeddings.dim() == 2:
            prot_embeddings = prot_embeddings.unsqueeze(0)

        seq_len = prot_embeddings.shape[1]
        label_val = self.label_map[sample_id]

        sample: dict = {
            "protein_embeddings": prot_embeddings,
            "labels": torch.tensor(label_val, dtype=torch.float32),
        }

        am = data.get("attention_mask")
        sample["attention_mask"] = am if am is not None else torch.ones(1, seq_len, dtype=torch.float32)

        contig_src = data.get("contig_idx", data.get("contig_ids", data.get("token_type_ids")))
        if contig_src is not None:
            sample["contig_ids"] = contig_src.unsqueeze(0) if contig_src.dim() == 1 else contig_src
        else:
            sample["contig_ids"] = torch.zeros(1, seq_len, dtype=torch.long)

        return sample


class PanelInjectingFileDataset(LabelInjectingFileDataset):
    """:class:`LabelInjectingFileDataset` that also injects the per-protein surprisal panel.

    Loads a sibling ``{sample_id}_panel.npz`` (``panel`` ``[n_proteins, panel_dim]`` in flat
    protein order, built by ``pangena_predict.build_panel_store``), standardises it with a
    train-only mean/std, and attaches it as ``sample["panel"]`` of shape ``[1, n, panel_dim]``
    so it concatenates onto the backbone tokens in the attention pool. ``none``-mode runs keep
    using the plain :class:`LabelInjectingFileDataset` — this subclass is opt-in.

    The panel rows must align with the embedding's protein rows in flat order. The embedding
    store caps each genome at the first ``max_n_proteins`` proteins (bacformer's
    ``protein_embeddings_to_inputs`` does ``[:max_n_proteins]``), while the panel build applies
    no cap, so an oversized genome's panel is *longer* than its embedding. ``__getitem__`` keeps
    the panel's first ``n_proteins`` rows in that case (same flat order) and raises only when the
    panel is *shorter* than the embedding (a genuine misalignment) — mirroring the count-guard in
    ``bacpredict.engine.embedding.protein_pooling`` while tolerating the protein cap.

    Parameters
    ----------
    sample_ids, embeddings_dir, label_map, label_column
        As :class:`LabelInjectingFileDataset`.
    panel_dir : Path
        Directory of ``{sample_id}_panel.npz`` files.
    standardization : dict or Path
        ``panel_standardization.json`` (or its parsed dict) with ``columns``/``mean``/``std``.
    """

    def __init__(
        self,
        sample_ids: list[str],
        embeddings_dir: Path,
        label_map: dict[str, int],
        label_column: str,
        panel_dir: Path,
        standardization: dict | Path,
    ) -> None:
        super().__init__(sample_ids, embeddings_dir, label_map, label_column)
        self.panel_dir = Path(panel_dir)
        if isinstance(standardization, (str, Path)):
            standardization = json.loads(Path(standardization).read_text())
        self.panel_columns = list(standardization["columns"])
        self.panel_mean = np.asarray(standardization["mean"], dtype=np.float32)
        self.panel_std = np.asarray(standardization["std"], dtype=np.float32)
        self.panel_dim = len(self.panel_columns)

    def __getitem__(self, idx: int) -> dict:
        sample = super().__getitem__(idx)
        sample_id = self.sample_ids[idx]
        n_proteins = sample["protein_embeddings"].shape[1]

        panel_path = self.panel_dir / f"{sample_id}_panel.npz"
        if not panel_path.exists():
            raise FileNotFoundError(f"Panel file not found for {sample_id}: {panel_path}")
        with np.load(panel_path) as z:
            panel = z["panel"].astype(np.float32)

        # The embedding caps each genome at its first ``max_n_proteins`` proteins in flat order;
        # the panel build does not. An over-long panel is therefore expected for oversized genomes
        # — truncate it to the embedding's first-N rows. A panel *shorter* than the embedding means
        # the two stores disagree on the protein list, which must fail loudly.
        if panel.shape[0] > n_proteins:
            panel = panel[:n_proteins]
        elif panel.shape[0] < n_proteins:
            raise ValueError(
                f"Panel/embedding flat-order mismatch for {sample_id}: panel has {panel.shape[0]} "
                f"proteins but the embedding has {n_proteins} (panel shorter than embedding)."
            )

        panel = (panel - self.panel_mean) / self.panel_std
        panel = np.nan_to_num(panel, nan=0.0, posinf=0.0, neginf=0.0)
        sample["panel"] = torch.from_numpy(panel).unsqueeze(0)  # [1, n_proteins, panel_dim]
        return sample


class IntervalInjectingFileDataset(LabelInjectingFileDataset):
    """:class:`LabelInjectingFileDataset` whose label is the **censored MIC interval**, not a bare 0/1.

    ``sample["labels"]`` is a length-4 float tensor ``(ast_label, lo, hi, point)``:

    * ``ast_label`` — the split table's binary phenotype, carried through unchanged so every R/S metric is
      computed against the same labels as the BCE arm and the two are directly comparable;
    * ``lo``, ``hi`` — the half-open interval ``(lo, hi]`` the latent log2 MIC lies in, in doubling dilutions
      from the drug's EUCAST R breakpoint (:mod:`bacpredict.engine.ast_labels.mic_intervals`). Either may be
      ``-inf`` / ``+inf``; the collate function and the censored loss both carry infinities;
    * ``point`` — the hand-imputed point MIC for the least-squares arm, ``nan`` where the cell has no MIC.

    Four numbers rather than a dict because HF's ``Trainer.prediction_step`` reads ``inputs["labels"]`` as the
    ``label_ids`` it hands to ``compute_metrics``: anything not in that tensor never reaches the metrics.

    Parameters
    ----------
    sample_ids, embeddings_dir, label_column
        As :class:`LabelInjectingFileDataset`.
    interval_map : dict[str, tuple[float, float, float, float]]
        ``sample_id -> (ast_label, lo, hi, point)``.
    """

    def __init__(
        self,
        sample_ids: list[str],
        embeddings_dir: Path,
        interval_map: dict[str, tuple[float, float, float, float]],
        label_column: str,
    ) -> None:
        missing = [s for s in sample_ids if s not in interval_map]
        if missing:
            raise KeyError(f"{len(missing)} sample(s) have no MIC interval row: {missing[:10]}")
        # the base class attaches one scalar per sample; the placeholder it reads is overwritten below with the
        # 4-vector, so it is never seen by the loss or the metrics
        super().__init__(sample_ids, embeddings_dir, dict.fromkeys(sample_ids, 0), label_column)
        self.interval_map = interval_map

    def __getitem__(self, idx: int) -> dict:
        sample = super().__getitem__(idx)
        sample["labels"] = torch.tensor(self.interval_map[self.sample_ids[idx]], dtype=torch.float32)
        return sample


class PoolMaskDataset(torch.utils.data.Dataset):
    """Wraps a label dataset and attaches the ``pool_mask`` a gene-subset arm pools over.

    A decorator rather than a subclass, so it composes with whichever label dataset an arm already
    uses — :class:`LabelInjectingFileDataset` for the binary arm,
    :class:`IntervalInjectingFileDataset` for a censored-MIC one — without either having to know about
    gene subsets. ``sample["pool_mask"]`` is ``[1, n_proteins]``, the same leading-1 shape as
    ``protein_embeddings``, so ``collate_fn`` pads it exactly like the other per-protein tensors.

    ⚠ **The guard is the point of this class.** The mask indexes the embedding store's rows by Nuna's
    flat protein index, and nothing downstream can tell a misaligned mask from a correct one: the run
    simply pools the wrong genes and reports a plausible AUROC. So a genome whose assignment length
    disagrees with its stored protein count raises rather than being quietly truncated, and a genome
    the Nuna table does not cover at all is refused when the dataset is built, not when it is read —
    by which point a 20-hour job is already running.

    Parameters
    ----------
    base : torch.utils.data.Dataset
        The label dataset to wrap. Must expose ``sample_ids`` and return a dict holding
        ``protein_embeddings``.
    node_ids_by_genome : dict[str, numpy.ndarray]
        Per genome, its Nuna node id per protein in flat protein order —
        :attr:`~bacpredict.engine.embedding.nuna_assignments.NunaAssignments.node_ids_by_genome`.
    selected_nodes : set[int]
        The node ids to pool. Chosen by
        :func:`~bacpredict.engine.segment_amr_lr.node_set_mean_lr.resolve_nodes`, the same function
        the frozen Stage A arms select with.
    """

    def __init__(
        self,
        base: torch.utils.data.Dataset,
        node_ids_by_genome: dict[str, np.ndarray],
        selected_nodes: set[int],
    ) -> None:
        from bacpredict.engine.finetune.pooled_subset_model import build_pool_mask

        self._build_pool_mask = build_pool_mask
        self.base = base
        self.sample_ids = list(base.sample_ids)
        self.node_ids_by_genome = node_ids_by_genome
        self.selected_nodes = frozenset(int(n) for n in selected_nodes)
        if not self.selected_nodes:
            raise ValueError("selected_nodes is empty: a pooled-subset arm must pool at least one node")

        uncovered = [s for s in self.sample_ids if node_ids_by_genome.get(str(s)) is None]
        if uncovered:
            raise KeyError(
                f"{len(uncovered)} of {len(self.sample_ids)} genomes have no Nuna assignment and so no "
                f"pool mask could be built for them: {uncovered[:10]}. Check that the assignment table "
                "covers this cohort and was built on the embedding store being read."
            )

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> dict:
        sample = self.base[idx]
        sample_id = str(self.sample_ids[idx])
        node_ids = self.node_ids_by_genome[sample_id]
        n_proteins = sample["protein_embeddings"].shape[1]
        if len(node_ids) != n_proteins:
            raise ValueError(
                f"Nuna/embedding flat-order mismatch for {sample_id}: the assignment covers "
                f"{len(node_ids)} proteins but the embedding holds {n_proteins}. The mask would select "
                "neighbouring genes. This is what reading the wrong protein store looks like — Nuna's "
                "flat index is defined on the with-pseudogenes store."
            )
        sample["pool_mask"] = self._build_pool_mask(node_ids, self.selected_nodes).unsqueeze(0)
        return sample
