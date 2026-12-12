r"""GPU — swap one gene's protein embedding for a donor one and re-predict.

The direct causal test, and the one that needs no attribution machinery at all. For a determinant
present in **every** genome and differing only by a point mutation — ``rpoB``, ``gyrA``, ``parC`` —
the question is not "what happens if the gene is removed" (the model never saw a genome without it)
but:

    replace this genome's ``gyrA`` with a **wild-type** ``gyrA``. Does the prediction change?

The expectation is the whole claim, stated so it can fail: **no change in susceptible genomes**
(their copy already is wild-type, so the substitution is nearly a no-op) and **resistant ->
susceptible in genomes carrying the mutation**. One forward pass per genome. No captum, no path
integral, no baseline choice, no completeness to check.

Which protein — two interchangeable ways to name it
---------------------------------------------------
``--nuna-node`` with ``--nuna-assignments`` names a **Nuna node**: a set of syntelogues, at most one
gene per genome, so "the same gene" means the same thing in every assembly. ``--gene`` names a
**Bakta symbol** instead, which is what organisms with no Nuna build have. Both resolve to the same
thing — the flat protein index, which is the embedding tensor's row — through
:class:`NodeSelector` and :class:`GeneSelector`. Nothing else in this module knows which was used.

What the donor embedding is
---------------------------
The substituted vector is the mean embedding of that protein across **donor genomes**, a consensus
rather than one arbitrary genome's copy, so a single odd assembly cannot define the counterfactual:

=================  =========================================================================
``--donor``        donor pool
=================  =========================================================================
``susceptible``    every pool genome whose split-table label is 0 — **the default**
``all``            every pool genome carrying one copy, susceptible or resistant — the **syntelogue
                   consensus** when the protein is named by ``--nuna-node``, because then the pool
                   is exactly that Nuna node's membership
``group``          every pool genome in ``--donor-group`` of ``--genome-groups``
``sample``         one genome, ``--donor-sample``; no averaging at all
=================  =========================================================================

``--donor-pool-splits`` limits which splits the pool is drawn from (default: every split of the
table). ``group`` is how the **converse** test runs — splice a *mutant* copy into every genome and
ask whether they flip to resistant. The converse is the stronger direction, because a no-op in the
forward direction is also what a model ignoring the gene entirely would produce.

⚠ **The pool is a set of genes, and what defines that set is the whole question.** With
``--nuna-node`` it is a Nuna node: the syntelogues at that chromosomal position, which is a
statement about the genes themselves and carries no phenotype and no catalogue. The mean of their
ESM vectors is a wild type *calculated* from the set Nuna named, and ``--donor all`` is that pool.
A pool chosen instead by the phenotype label would differ by everything separating resistant
genomes from susceptible ones — lineage above all — and not only by a determinant, which is why no
such mode exists here. Where a catalogue does name the gene, ``--donor group`` over a hit/no-hit
table splits the node's own members and stays a statement about the genes.

⚠ **The donor is itself a mean.** ``n_donors`` and the pool's own spread (``donor_pool_rms``, in the
manifest) say how tight that consensus is. A donor far from every pool member is a blurred average,
and a substitution toward it measures something other than "this genome's copy made wild-type".
``--donor sample`` is the unaveraged comparison.

No catalogue in the engine
--------------------------
Who carries which variant is an **organism** question, so it enters as ``--genome-groups``: a plain
``Sample,group`` CSV any catalogue can write (``apps/pa/ardap_variant_groups.py`` from ARDaP,
``apps/tb/tbprofiler_variant_groups.py`` from TB-Profiler). It labels each genome in the output and
defines the ``group`` donor pool.

The model's own link
--------------------
A binary fine-tune's scalar is a logit and its link is the sigmoid. A **censored-MIC** arm's scalar
is a predicted log2 MIC in dilutions from the breakpoint, and its link is ``Phi(mu / sigma)`` with
``sigma`` read from the checkpoint's ``mic_sigma.json``. ``--link auto`` (the default) picks by
whether that file is there. Either way **zero is the decision boundary**, so ``prediction_flipped``
means the same thing in both: the scalar changed sign.

Reported per genome
-------------------
``base_score``/``substituted_score``/``delta_score`` (the raw model scalar), the same three through
the link as probabilities, ``prediction_flipped``, the distance from the donor to what it replaced,
the split-table label, the ``--genome-groups`` group, and a ``status`` — ``absent``, ``multi_copy``
and ``past_embedding_truncation`` are **written, never dropped**, because "the gene is absent" and
"the gene is multi-copy" are different findings and both matter. A ``*_manifest.json`` records the
checkpoint, the store, the selector, the donor pool and the link.

Examples
--------
*P. aeruginosa* — wild-type ``gyrA`` (Nuna node 1762) into every genome of the ciprofloxacin IG
cohort::

    python -m bacpredict.engine.explain.substitute_wt_protein \
        --organism pa --nuna-node 1762 --nuna-assignments "$AMR/.../nuna_assignments_L7n00.parquet" \
        --esm-dir "$AMR/processed/esm_with_pseudogenes" \
        --parquet-dir "$AMR/processed/protein_sequences_with_pseudogenes" \
        --cohort-csv "$RES/inputs/cohorts/ciprofloxacin_ig.csv" \
        --split-table "$AMR/processed/cross_species_psaonly_v2/splits/ciprofloxacin_split.csv" \
        --genome-groups "$RES/inputs/gyrA_cip_groups.csv" \
        --checkpoint "$AMR/processed/psaonly_mic/models/censored_interval/ciprofloxacin" \
        --out "$OUT/gyrA_wt_substitution.csv"

The converse — a ``Thr83Ile`` ``gyrA`` into every genome::

    ... --donor group --donor-group Thr83Ile --out "$OUT/gyrA_thr83ile_substitution.csv"

*M. tuberculosis* — the original ``rpoB`` run, through the new flags (``--genome-groups`` written by
``apps/tb/tbprofiler_variant_groups.py``)::

    python -m bacpredict.engine.explain.substitute_wt_protein \
        --organism tb --gene rpoB --cohort-csv ... --checkpoint "$CKPT" \
        --genome-groups "$B/train_tb_ast/tbprofiler/rpoB_groups.csv" \
        --split-table "$B/.../rifampin_split.csv" --out ...
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import torch

from bacpredict.engine.config import store_paths
from bacpredict.engine.explain.gene_attribution import (
    DTYPES,
    LogitForward,
    load_classifier,
    load_genome,
    verify_protein_count,
)
from bacpredict.engine.gene_lr.locate_gene import flatten_proteins
from bacpredict.engine.splits.load_splits import load_splits

logger = logging.getLogger(__name__)

#: Donor-pool modes. ``susceptible`` is the default because the forward test's whole point is to
#: hand a genome the copy a susceptible genome carries.
DONOR_MODES = ("susceptible", "all", "group", "sample")

#: Written where the model is a censored-MIC arm; its presence is what ``--link auto`` keys on.
MIC_SIGMA_FILE = "mic_sigma.json"

#: Status values. Everything but ``ok`` is a row that was written and not scored.
STATUS_OK = "ok"
STATUS_NO_STORE = "no_embedding_store"
STATUS_ABSENT = "absent"
STATUS_MULTI_COPY = "multi_copy"
STATUS_PAST_TRUNCATION = "past_embedding_truncation"


# --------------------------------------------------------------------------------------------
# Which protein: two implementations of one interface
# --------------------------------------------------------------------------------------------
class ProteinSelector(Protocol):
    """Resolve "the gene" to flat protein indices in one genome.

    The flat index is the embedding tensor's row number, so everything downstream is identical
    whichever implementation is used. Returning **every** copy rather than picking one is deliberate:
    the caller refuses a multi-copy genome instead of silently averaging a paralogue in.
    """

    def rows(self, sample: str) -> list[int]:
        """Flat indices of the selected protein in ``sample``; empty if absent."""

    def describe(self) -> str:
        """One line naming what was selected, for the log and the manifest."""


class GeneSelector:
    """Select a protein by **Bakta gene symbol**, read from the genome's protein parquet.

    Parameters
    ----------
    gene : str
        Bakta symbol, matched case-insensitively.
    parquet_dir : pathlib.Path
        Directory of ``{Sample}{suffix}`` protein parquets.
    suffix : str
        Parquet filename suffix.
    """

    def __init__(self, gene: str, parquet_dir: Path, suffix: str) -> None:
        self.gene = gene
        self.parquet_dir = Path(parquet_dir)
        self.suffix = suffix

    def rows(self, sample: str) -> list[int]:
        """Flat indices of every protein called ``self.gene`` in ``sample``."""
        return gene_rows(sample, self.gene, self.parquet_dir, self.suffix)

    def describe(self) -> str:
        """``gene=<symbol>``."""
        return f"gene={self.gene}"


class NodeSelector:
    """Select a protein by **Nuna node**, read from an assignment table.

    A node is a set of syntelogues — homology *and* genomic context — so at most one gene per genome
    belongs to it, which is what makes the same substitution mean the same thing across assemblies.

    Parameters
    ----------
    node_id : int
        The Nuna node.
    assignments : bacpredict.engine.embedding.nuna_assignments.NunaAssignments
        Loaded assignment table; ``node_ids(sample)`` is the per-protein node array in flat order.
    """

    def __init__(self, node_id: int, assignments) -> None:
        self.node_id = int(node_id)
        self.assignments = assignments

    def rows(self, sample: str) -> list[int]:
        """Flat indices whose Nuna node is ``self.node_id``; empty if the genome is not in the table."""
        node_ids = self.assignments.node_ids(sample)
        if node_ids is None:
            logger.warning("no Nuna assignment rows for %s", sample)
            return []
        return [int(i) for i in np.flatnonzero(node_ids == self.node_id)]

    def describe(self) -> str:
        """``nuna_node=<id>``."""
        return f"nuna_node={self.node_id}"


def gene_rows(sample: str, gene: str, parquet_dir: Path, suffix: str) -> list[int]:
    """Flat indices of every protein called ``gene`` in one genome.

    Parameters
    ----------
    sample : str
        Sample ID.
    gene : str
        Bakta gene symbol, matched case-insensitively.
    parquet_dir : pathlib.Path
        Directory of ``{Sample}{suffix}`` protein parquets.
    suffix : str
        Parquet filename suffix.

    Returns
    -------
    list of int
        Flat indices, which are the embedding tensor's row numbers. Empty if the gene is absent.
    """
    path = Path(parquet_dir) / f"{sample}{suffix}"
    if not path.exists():
        logger.warning("no protein parquet for %s", sample)
        return []
    records = flatten_proteins(pd.read_parquet(path))
    wanted = gene.casefold()
    return [r["flat_index"] for r in records if (r["gene_name"] or "").casefold() == wanted]


# --------------------------------------------------------------------------------------------
# The donor
# --------------------------------------------------------------------------------------------
def donor_embedding(
    donor_samples: list[str],
    selector: ProteinSelector,
    esm_dir: Path,
    esm_suffix: str,
    device: str,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int, float]:
    """Mean embedding of the selected protein across donor genomes.

    A consensus rather than one arbitrary genome's copy, so a single odd assembly cannot define the
    counterfactual. Accumulates in float64 for the same reason the cohort baseline does. Genomes
    without exactly one copy are skipped: averaging a paralogue in would blur the counterfactual.

    Parameters
    ----------
    donor_samples : list of str
        Genomes to average over.
    selector : ProteinSelector
        Which protein to take from each.
    esm_dir : pathlib.Path
        Embedding store directory.
    esm_suffix : str
        Store filename suffix.
    device : str
        Device for the returned tensor.
    dtype : torch.dtype
        Dtype for the returned tensor.

    Returns
    -------
    embedding : torch.Tensor
        ``[width]`` — the mean donor embedding.
    n_donors : int
        How many genomes contributed exactly one copy.
    pool_rms : float
        Root-mean-square L2 distance of the contributing copies from that mean — how tight the
        consensus is. Near zero means the donors agree; large means the "wild-type" is a blur, and
        the substitution is then not the clean counterfactual it looks like.

    Raises
    ------
    ValueError
        If no donor genome yielded a single copy.
    """
    total: torch.Tensor | None = None
    vectors: list[torch.Tensor] = []
    for sample in donor_samples:
        rows = selector.rows(sample)
        if len(rows) != 1:
            continue
        store_path = Path(esm_dir) / f"{sample}{esm_suffix}"
        if not store_path.exists():
            continue
        store = torch.load(store_path, map_location="cpu", weights_only=False)
        embeddings = store.get("prot_embeddings", store.get("protein_embeddings"))
        embeddings = embeddings.squeeze(0) if embeddings.dim() == 3 else embeddings
        if rows[0] >= embeddings.shape[0]:
            continue
        vector = embeddings[rows[0]].double()
        vectors.append(vector)
        total = vector.clone() if total is None else total + vector
    if total is None:
        raise ValueError(f"no donor genome carried exactly one copy of {selector.describe()}")
    mean = total / len(vectors)
    pool_rms = float(torch.stack([(v - mean).norm() ** 2 for v in vectors]).mean().sqrt())
    return mean.to(device=device, dtype=dtype), len(vectors), pool_rms


# --------------------------------------------------------------------------------------------
# The model's own link
# --------------------------------------------------------------------------------------------
def read_mic_sigma(checkpoint: Path) -> float | None:
    """``sigma`` from a censored-MIC checkpoint's ``mic_sigma.json``, or ``None`` if there is none.

    Looks in the given directory and in its ``checkpoint-*`` subdirectories, because a run dir holds
    the file only inside its checkpoints.

    Parameters
    ----------
    checkpoint : pathlib.Path
        A run dir or a ``checkpoint-*`` dir.

    Returns
    -------
    float or None
        The scale of the censored-normal likelihood, in log2 MIC dilutions.
    """
    checkpoint = Path(checkpoint)
    candidates = [checkpoint / MIC_SIGMA_FILE, *sorted(checkpoint.glob(f"checkpoint-*/{MIC_SIGMA_FILE}"))]
    for path in candidates:
        if path.exists():
            payload = json.loads(path.read_text())
            sigma = payload.get("sigma")
            if sigma is None and "log_sigma" in payload:
                sigma = math.exp(float(payload["log_sigma"]))
            if sigma is None:
                raise ValueError(f"{path} has neither 'sigma' nor 'log_sigma'")
            logger.info("censored-MIC link: sigma=%.4f from %s", float(sigma), path)
            return float(sigma)
    return None


def score_to_prob(score: float, link: str, sigma: float | None) -> float:
    """Model scalar -> probability of resistance, through the model's own link.

    ``sigmoid`` for a binary fine-tune (the scalar is a logit); ``mic`` for a censored-MIC arm (the
    scalar is a predicted log2 MIC in dilutions from the breakpoint, so the probability of being at
    or above the breakpoint is ``Phi(mu / sigma)``). Zero is the decision boundary either way.

    Parameters
    ----------
    score : float
        The model's scalar output.
    link : {"sigmoid", "mic"}
        Which link.
    sigma : float or None
        Required for ``mic``.

    Returns
    -------
    float
        Probability of the positive (resistant) class.
    """
    if link == "sigmoid":
        return float(1.0 / (1.0 + math.exp(-score)))
    if link == "mic":
        if sigma is None or sigma <= 0:
            raise ValueError("the mic link needs a positive sigma from mic_sigma.json")
        return float(0.5 * math.erfc(-score / (sigma * math.sqrt(2.0))))
    raise ValueError(f"unknown link {link!r}")


def read_genome_groups(path: Path | None) -> dict[str, str]:
    """``Sample -> group`` from a plain two-column CSV, or ``{}``.

    The catalogue-free interface: any organism adapter can write this table, and the engine never
    learns what a variant is.

    Parameters
    ----------
    path : pathlib.Path or None
        CSV with ``Sample`` and ``group`` columns.

    Returns
    -------
    dict
        Sample -> group label.
    """
    if path is None:
        return {}
    frame = pd.read_csv(path)
    missing = [c for c in ("Sample", "group") if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} lacks {missing}; --genome-groups needs columns Sample,group")
    return dict(zip(frame["Sample"].astype(str), frame["group"].astype(str), strict=True))


def _git_sha(repo: Path) -> str:
    """Short SHA of ``repo``'s HEAD, or ``"unknown"`` — provenance for the manifest, never fatal."""
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True, timeout=10)
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - provenance is best-effort; a missing SHA must not stop a run
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    """The CLI. Split out so the tests can exercise argument validation without a GPU."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--organism", required=True, choices=("tb", "kp", "pa"),
                        help="Organism key — supplies store DEFAULTS only; --esm-dir/--parquet-dir win.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--nuna-node", type=int, default=None, help="Nuna node id to substitute.")
    target.add_argument("--gene", default=None, help="Bakta gene symbol to substitute, e.g. rpoB.")
    parser.add_argument("--nuna-assignments", type=Path, default=None,
                        help="Nuna assignment parquet; required with --nuna-node.")
    parser.add_argument("--cohort-csv", type=Path, required=True, help="Recipient genomes; its Sample column.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Deployed fine-tune run or checkpoint dir.")
    parser.add_argument("--out", type=Path, required=True, help="Where the per-genome CSV is written.")
    parser.add_argument("--split-table", type=Path, default=None,
                        help="The drug's <drug>_split.csv — the ONLY source of labels and splits.")
    parser.add_argument("--split-species", default=None, help="Keep only this species' rows of the split table.")
    parser.add_argument("--genome-groups", type=Path, default=None,
                        help="Sample,group CSV from an organism adapter; labels recipients and defines "
                             "--donor group.")
    parser.add_argument("--donor", choices=DONOR_MODES, default="susceptible",
                        help="Donor pool. Default: every susceptible genome of the pool splits. "
                             "With --nuna-node, 'all' is the syntelogue consensus: the pool is that "
                             "node's membership, which Nuna defined and no phenotype entered.")
    parser.add_argument("--donor-group", default=None, help="The --genome-groups group to draw donors from.")
    parser.add_argument("--donor-sample", default=None, help="One genome's copy as the donor; no averaging.")
    parser.add_argument("--donor-pool-splits", nargs="*", default=None,
                        help="Limit the donor pool to these splits of the split table. Default: all of them.")
    parser.add_argument("--esm-dir", type=Path, default=None, help="Embedding store directory.")
    parser.add_argument("--parquet-dir", type=Path, default=None, help="Protein parquet directory.")
    parser.add_argument("--link", choices=("auto", "sigmoid", "mic"), default="auto",
                        help="auto: mic when the checkpoint has mic_sigma.json, else sigmoid.")
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="fp32",
                        help="fp32 by default: a substitution can move the output by far less than the "
                             "bf16 ULP at a confident score, which would quantise the result to zero.")
    parser.add_argument("--device", default="cuda", help="Torch device.")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N recipient genomes.")
    return parser


def resolve_donor_pool(
    args: argparse.Namespace,
    cohort_ids: list[str],
    label_map: dict[str, int],
    split_ids: dict[str, list[str]],
    groups: dict[str, str],
    parser: argparse.ArgumentParser,
) -> list[str]:
    """Which genomes the donor is averaged over, per ``--donor``.

    The pool is drawn from the **split table**, not the cohort, so a wild-type consensus is not
    limited to the genomes being scored. ``--donor-pool-splits`` narrows it.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI.
    cohort_ids : list of str
        Recipient genomes — used only for a log line when the donor genome is one of them.
    label_map : dict
        ``Sample -> 0/1`` from the split table.
    split_ids : dict
        ``split -> [Sample]`` from the split table.
    groups : dict
        ``Sample -> group`` from ``--genome-groups``.
    parser : argparse.ArgumentParser
        For ``parser.error`` on an unusable combination.

    Returns
    -------
    list of str
        Donor genome IDs, sorted.
    """
    if args.donor == "sample":
        if not args.donor_sample:
            parser.error("--donor sample needs --donor-sample")
        if args.donor_sample in cohort_ids:
            logger.info("donor genome %s is itself in the recipient cohort", args.donor_sample)
        return [args.donor_sample]

    if not split_ids:
        parser.error(f"--donor {args.donor} draws its pool from the split table: pass --split-table")
    wanted_splits = args.donor_pool_splits if args.donor_pool_splits else sorted(split_ids)
    unknown = [s for s in wanted_splits if s not in split_ids]
    if unknown:
        parser.error(f"--donor-pool-splits {unknown} are not splits of the table ({sorted(split_ids)})")
    pool = sorted({s for split in wanted_splits for s in split_ids[split]})
    if not pool:
        parser.error("the donor pool splits hold no genomes")

    if args.donor == "all":
        return pool
    if args.donor == "susceptible":
        return [s for s in pool if label_map.get(s) == 0]
    # group
    if not args.donor_group:
        parser.error("--donor group needs --donor-group")
    if not groups:
        parser.error("--donor group needs --genome-groups")
    if args.donor_group not in set(groups.values()):
        parser.error(f"--donor-group {args.donor_group!r} is not a group of --genome-groups")
    return [s for s in pool if groups.get(s) == args.donor_group]


def main() -> None:
    """CLI entry point — substitute one protein's embedding across a cohort and record the shift."""
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    if args.nuna_node is not None and args.nuna_assignments is None:
        parser.error("--nuna-node needs --nuna-assignments")

    paths = store_paths(args.organism)
    esm_dir = Path(args.esm_dir or paths.esm_dir)
    parquet_dir = Path(args.parquet_dir or paths.parquet_dir)
    dtype = DTYPES[args.dtype]

    cohort = pd.read_csv(args.cohort_csv)
    if "Sample" not in cohort.columns:
        parser.error(f"{args.cohort_csv} has no Sample column")
    cohort["Sample"] = cohort["Sample"].astype(str)
    if args.limit:
        cohort = cohort.head(args.limit)
    cohort_ids = cohort["Sample"].tolist()

    # Labels and splits come through the one reader, never from a cohort column that looks like one.
    label_map: dict[str, int] = {}
    split_ids: dict[str, list[str]] = {}
    if args.split_table is not None:
        label_map, train_ids, validate_ids, holdout_ids = load_splits(
            args.split_table, species=args.split_species)
        split_ids = {"train": train_ids, "validate": validate_ids, "holdout": holdout_ids}
        logger.info("split table: %d labelled genomes (train %d, validate %d, holdout %d)",
                    len(label_map), len(train_ids), len(validate_ids), len(holdout_ids))
    split_of = {s: name for name, ids in split_ids.items() for s in ids}
    groups = read_genome_groups(args.genome_groups)

    if args.nuna_node is not None:
        from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
        needed = sorted(set(cohort_ids) | set(label_map) | ({args.donor_sample} if args.donor_sample else set()))
        assignments = load_nuna_assignments(args.nuna_assignments, genomes=needed)
        logger.info("nuna assignments: %s", json.dumps(assignments.summary()))
        selector: ProteinSelector = NodeSelector(args.nuna_node, assignments)
    else:
        selector = GeneSelector(args.gene, parquet_dir, paths.parquet_suffix)

    donor_samples = resolve_donor_pool(args, cohort_ids, label_map, split_ids, groups, parser)
    if not donor_samples:
        parser.error(f"--donor {args.donor} matched no genome")
    logger.info("donor pool: %d genomes (--donor %s%s)", len(donor_samples), args.donor,
                f" {args.donor_group}" if args.donor_group else "")

    donor, n_donors, pool_rms = donor_embedding(
        donor_samples, selector, esm_dir, paths.esm_suffix, args.device, dtype)
    logger.info("donor embedding from %d genomes, L2 %.4f, pool RMS spread %.4f",
                n_donors, float(donor.double().norm()), pool_rms)

    sigma = read_mic_sigma(args.checkpoint)
    link = args.link if args.link != "auto" else ("mic" if sigma is not None else "sigmoid")
    if link == "mic" and sigma is None:
        parser.error(f"--link mic needs {MIC_SIGMA_FILE} beside the checkpoint")
    logger.info("link: %s%s", link, f" (sigma={sigma:.4f})" if link == "mic" else "")

    model = load_classifier(args.checkpoint, args.device, dtype)
    wrapped = LogitForward(model).eval()

    records = []
    for sample in cohort_ids:
        row = {"Sample": sample,
               "ast_label": int(label_map[sample]) if sample in label_map else -1,
               "split": split_of.get(sample, ""),
               "group": groups.get(sample, "")}
        store_path = esm_dir / f"{sample}{paths.esm_suffix}"
        if not store_path.exists():
            logger.warning("no embedding for %s", sample)
            records.append({**row, "status": STATUS_NO_STORE, "n_copies": -1})
            continue
        rows = selector.rows(sample)
        if len(rows) != 1:
            records.append({**row, "n_copies": len(rows),
                            "status": STATUS_ABSENT if not rows else STATUS_MULTI_COPY})
            continue

        inputs = load_genome(store_path, args.device, dtype)
        n_proteins = int(inputs["protein_embeddings"].shape[1])
        verify_protein_count(sample, n_proteins, parquet_dir, paths.parquet_suffix)
        if rows[0] >= n_proteins:
            records.append({**row, "status": STATUS_PAST_TRUNCATION, "n_copies": 1, "flat_index": rows[0]})
            continue

        substituted = inputs["protein_embeddings"].clone()
        original = substituted[0, rows[0]].clone()
        substituted[0, rows[0]] = donor
        extra = (inputs["attention_mask"], inputs["contig_ids"])
        with torch.inference_mode():
            base_score = float(wrapped(inputs["protein_embeddings"], *extra).item())
            new_score = float(wrapped(substituted, *extra).item())

        base_p, new_p = score_to_prob(base_score, link, sigma), score_to_prob(new_score, link, sigma)
        records.append({
            **row,
            "status": STATUS_OK,
            "n_copies": 1,
            "flat_index": rows[0],
            # How many proteins the substituted one is competing with. A mean-pooled backbone moves
            # its genome vector by (donor - original) / n_proteins, so delta_score has to be read
            # against this number, not against zero.
            "n_proteins": n_proteins,
            "base_score": base_score,
            "substituted_score": new_score,
            "delta_score": new_score - base_score,
            "base_prob": base_p,
            "substituted_prob": new_p,
            "delta_prob": new_p - base_p,
            # Zero is the decision boundary for both links, so this means the same thing either way.
            "prediction_flipped": (base_score >= 0.0) != (new_score >= 0.0),
            # How far the donor sat from what it replaced — a near-zero distance means the
            # substitution was a no-op by construction, not evidence about the model.
            "donor_distance": float((donor.double() - original.double()).norm()),
        })
        if len(records) % 100 == 0:
            logger.info("%d of %d genomes done", len(records), len(cohort_ids))

    frame = pd.DataFrame(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)

    done = frame[frame["status"] == STATUS_OK]
    manifest = {
        "analysis": "substitute_wt_protein",
        "selector": selector.describe(),
        "nuna_assignments": str(args.nuna_assignments) if args.nuna_assignments else None,
        "checkpoint": str(args.checkpoint),
        "esm_dir": str(esm_dir),
        "parquet_dir": str(parquet_dir),
        "cohort_csv": str(args.cohort_csv),
        "n_cohort": len(cohort_ids),
        "split_table": str(args.split_table) if args.split_table else None,
        "genome_groups": str(args.genome_groups) if args.genome_groups else None,
        "donor_mode": args.donor,
        "donor_group": args.donor_group,
        "donor_sample": args.donor_sample,
        "donor_pool_splits": args.donor_pool_splits,
        "n_donor_pool": len(donor_samples),
        "n_donors_used": n_donors,
        "donor_l2": float(donor.double().norm()),
        "donor_pool_rms": pool_rms,
        "link": link,
        "mic_sigma": sigma,
        "dtype": args.dtype,
        "device": args.device,
        "n_scored": int(len(done)),
        "status_counts": frame["status"].value_counts().to_dict(),
        "git_sha": _git_sha(Path(__file__).resolve().parents[4]),
    }
    manifest_path = args.out.with_name(f"{args.out.stem}_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("wrote %s (%d rows, %d scored) and %s", args.out, len(frame), len(done), manifest_path)

    if len(done):
        keys = ["group", "ast_label"] if done["group"].astype(bool).any() else ["ast_label"]
        summary = done.groupby(keys).agg(
            n=("Sample", "size"),
            median_delta=("delta_score", "median"),
            q1_delta=("delta_score", lambda s: float(np.quantile(s, 0.25))),
            q3_delta=("delta_score", lambda s: float(np.quantile(s, 0.75))),
            n_flipped=("prediction_flipped", "sum"))
        logger.info("substituting %s (--donor %s):\n%s", selector.describe(), args.donor, summary.to_string())


if __name__ == "__main__":
    main()
