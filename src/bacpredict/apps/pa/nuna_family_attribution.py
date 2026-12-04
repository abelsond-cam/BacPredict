r"""Group a drug's per-protein integrated-gradients attributions into Nuna gene families.

``gene_attribution`` says that row *i* of a genome moved the model's output by some amount. This
stage says *which gene family* row *i* belongs to, and summarises each family as the contrast that
the cohort was drawn to support: its signed mean attribution in resistant genomes against the same
in susceptible ones.

Why the mean is signed, and not normalised within a genome
----------------------------------------------------------
Integrated gradients here runs against the **cohort-mean protein baseline**, at which the model's
output is genome-independent (measured on the PsA smoke: ``-2.4367`` to ``-2.4291``, sd ``0.0036``,
over genomes of different sizes and both labels). Every genome's attributions therefore sum to
``base_logit - baseline_logit`` **against a shared origin**, so scores already compare across
genomes and a per-genome normalisation would destroy that comparability rather than create it. The
TB ablation precedent normalised within genome because ablation has no such shared origin; this
does, so the raw signed value is kept and stays in logit units.

Why there is no multi-copy aggregation
--------------------------------------
Nuna nodes are **syntelogues** — homology plus genomic context — so a node holds at most one gene
per genome. Verified on this cohort: 7,576,329 assignment rows resolve to 7,576,329 distinct
``(genome_id, node_id)`` pairs, maximum one copy, zero exceptions. Each ``(genome, family)`` is
therefore exactly one protein and one attribution, with nothing to sum, max or average away.

Why absent genomes are excluded from the mean, and prevalence is reported instead
---------------------------------------------------------------------------------
A family's attribution is only defined where the family is present. Averaging absent genomes in as
zeros would merge two different quantities — how often a gene is there, and how hard it pushes when
it is — and would dilute precisely the acquired determinants whose rarity is the signal. So the mean
is taken over present genomes only, and **prevalence is carried beside it** as its own column rather
than folded into the score.

Output — one row per family, sorted by ``delta_r_minus_s``
----------------------------------------------------------
``node_id``, ``representative_id``, ``n_r`` / ``n_s`` and ``prevalence_r`` / ``prevalence_s``,
``mean_attr_r`` / ``mean_attr_s`` with their standard deviations, and ``delta_r_minus_s``.
Gene names are deliberately **not** joined here: the Nuna assignment table carries none, and names
attach later as a pure left join on ``node_id`` when BacAtlas publishes them, with nothing recomputed.

Examples
--------
::

    python -m bacpredict.apps.pa.nuna_family_attribution \
        --attribution-dir "$A/attribution_armB/ceftazidime_ig_fp32" \
        --cohort-csv src/bacpredict/apps/pa/attribution_cohorts/ceftazidime.csv \
        --nuna-parquet "$A/attribution/nuna/nuna_families_attribution_cohorts.parquet" \
        --representative-tsv "$A/attribution/nuna/node_representative.tsv" \
        --out-parquet "$A/attribution_armB/ceftazidime_family_attribution.parquet"
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

#: Metadata keys ``gene_attribution`` writes into every output parquet. Mixing two runs' outputs in
#: one summary would be silent, so every genome read here must agree on all of them.
PROVENANCE_KEYS = (
    "bacpredict_checkpoint",
    "bacpredict_esm_dir",
    "bacpredict_parquet_dir",
    "bacpredict_baseline_sha256",
    "bacpredict_n_steps",
    "bacpredict_dtype",
    "bacpredict_method",
)


def read_attributions(attribution_dir: Path, samples: list[str]) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Read every cohort genome's attribution parquet, checking they share one provenance.

    Parameters
    ----------
    attribution_dir : pathlib.Path
        Directory of ``<Sample>_attribution.parquet`` written by ``gene_attribution``.
    samples : list of str
        The cohort's Sample IDs. A sample with no parquet is reported as missing, not an error —
        a run still in flight is the normal case.

    Returns
    -------
    frame : pandas.DataFrame
        ``Sample``, ``flat_index``, ``attribution_logit``, ``base_logit``, ``baseline_logit``.
    provenance : dict
        The shared metadata the genomes were produced under.
    missing : list of str
        Cohort samples with no output yet.

    Raises
    ------
    ValueError
        If two genomes disagree on any provenance key, or none were found.
    """
    frames, provenance, missing = [], None, []
    for sample in samples:
        path = attribution_dir / f"{sample}_attribution.parquet"
        if not path.exists():
            missing.append(sample)
            continue
        meta = {k: (pq.read_schema(path).metadata or {}).get(k.encode(), b"").decode() for k in PROVENANCE_KEYS}
        if provenance is None:
            provenance = meta
        elif meta != provenance:
            differing = {k: (provenance[k], meta[k]) for k in PROVENANCE_KEYS if provenance[k] != meta[k]}
            raise ValueError(f"{sample} was attributed under different inputs than earlier genomes: {differing}")
        frames.append(pq.read_table(path).to_pandas())

    if not frames:
        raise ValueError(f"No attribution parquets found in {attribution_dir} for this cohort.")
    frame = pd.concat(frames, ignore_index=True)
    frame["Sample"] = frame["Sample"].astype(str)
    return frame, provenance, missing


def join_families(attributions: pd.DataFrame, nuna_parquet: Path) -> pd.DataFrame:
    """Attach each attributed protein's Nuna family on ``(Sample, flat_index)``.

    Parameters
    ----------
    attributions : pandas.DataFrame
        From :func:`read_attributions`.
    nuna_parquet : pathlib.Path
        The cohort-restricted lookup: ``genome_id``, ``flat_index``, ``node_id``.

    Returns
    -------
    pandas.DataFrame
        ``attributions`` with ``node_id`` added, and only rows that matched a family.

    Raises
    ------
    ValueError
        If any genome resolves more than one protein to the same family, which would contradict the
        syntelogue property the summary relies on.
    """
    nuna = pd.read_parquet(nuna_parquet, columns=["genome_id", "flat_index", "node_id"])
    nuna["genome_id"] = nuna["genome_id"].astype(str)
    merged = attributions.merge(
        nuna, left_on=["Sample", "flat_index"], right_on=["genome_id", "flat_index"], how="left", validate="1:1"
    )

    unmatched = int(merged["node_id"].isna().sum())
    if unmatched:
        logger.warning("%d of %d attributed proteins have no Nuna family and are dropped",
                       unmatched, len(merged))
    merged = merged.dropna(subset=["node_id"]).copy()
    merged["node_id"] = merged["node_id"].astype("int32")

    copies = merged.groupby(["Sample", "node_id"], sort=False).size()
    if int(copies.max()) > 1:
        raise ValueError(
            f"{int((copies > 1).sum())} (genome, family) pairs hold more than one protein; Nuna nodes are "
            "syntelogues and must hold at most one gene per genome. Refusing to summarise."
        )
    return merged


def summarise_families(frame: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Reduce per-protein attributions to one signed row per family, split by phenotype.

    Parameters
    ----------
    frame : pandas.DataFrame
        Output of :func:`join_families`.
    labels : pandas.Series
        ``Sample`` → binary AST label (1 resistant, 0 susceptible), for the genomes actually read.

    Returns
    -------
    pandas.DataFrame
        One row per ``node_id``, sorted by ``delta_r_minus_s`` descending.
    """
    frame = frame.copy()
    frame["ast_label"] = frame["Sample"].map(labels)
    frame = frame.dropna(subset=["ast_label"])
    frame["ast_label"] = frame["ast_label"].astype(int)

    n_r = int((labels == 1).sum())
    n_s = int((labels == 0).sum())
    logger.info("summarising over %d resistant and %d susceptible genomes", n_r, n_s)

    grouped = frame.groupby(["node_id", "ast_label"])["attribution_logit"].agg(["size", "mean", "std"]).unstack(
        "ast_label"
    )
    out = pd.DataFrame(index=grouped.index)
    for label, suffix in ((1, "r"), (0, "s")):
        out[f"n_{suffix}"] = grouped[("size", label)].fillna(0).astype(int) if ("size", label) in grouped else 0
        out[f"mean_attr_{suffix}"] = grouped[("mean", label)] if ("mean", label) in grouped else pd.NA
        out[f"sd_attr_{suffix}"] = grouped[("std", label)] if ("std", label) in grouped else pd.NA

    out["prevalence_r"] = out["n_r"] / n_r if n_r else pd.NA
    out["prevalence_s"] = out["n_s"] / n_s if n_s else pd.NA
    # Present-only means: a family absent from one arm has no score there, and no delta. That is a
    # real answer (it is present/absent, not weaker), not a zero.
    out["delta_r_minus_s"] = out["mean_attr_r"] - out["mean_attr_s"]
    out = out.reset_index().sort_values("delta_r_minus_s", ascending=False, na_position="last")
    return out[
        ["node_id", "n_r", "n_s", "prevalence_r", "prevalence_s",
         "mean_attr_r", "sd_attr_r", "mean_attr_s", "sd_attr_s", "delta_r_minus_s"]
    ]


def main() -> None:
    """CLI entry point — join one drug's attributions to Nuna families and write the summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attribution-dir", type=Path, required=True, help="Dir of per-genome attributions.")
    parser.add_argument("--cohort-csv", type=Path, required=True, help="The drug's pinned cohort table.")
    parser.add_argument("--nuna-parquet", type=Path, required=True, help="Cohort-restricted Nuna family lookup.")
    parser.add_argument("--representative-tsv", type=Path, default=None,
                        help="node_id -> representative_id map, joined on for later naming.")
    parser.add_argument("--out-parquet", type=Path, required=True, help="Where to write the family summary.")
    parser.add_argument("--out-csv", type=Path, default=None, help="Optionally also write the top rows as CSV.")
    parser.add_argument("--top", type=int, default=200, help="Rows written to --out-csv.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    cohort = pd.read_csv(args.cohort_csv, dtype={"Sample": str})
    attributions, provenance, missing = read_attributions(args.attribution_dir, cohort["Sample"].tolist())
    read = sorted(attributions["Sample"].unique())
    logger.info("read %d of %d cohort genomes (%d not yet done)", len(read), len(cohort), len(missing))
    logger.info("provenance: %s", json.dumps(provenance, indent=None))

    merged = join_families(attributions, args.nuna_parquet)
    labels = cohort.set_index("Sample")["ast_label"].reindex(read).astype(int)
    summary = summarise_families(merged, labels)

    if args.representative_tsv is not None:
        rep = pd.read_csv(args.representative_tsv, sep="\t", header=None, names=["node_id", "representative_id"])
        summary = summary.merge(rep, on="node_id", how="left")

    args.out_parquet.parent.mkdir(parents=True, exist_ok=True)
    summary.to_parquet(args.out_parquet, index=False)
    logger.info("wrote %d families to %s", len(summary), args.out_parquet)
    if args.out_csv is not None:
        summary.head(args.top).to_csv(args.out_csv, index=False)
        logger.info("wrote top %d to %s", min(args.top, len(summary)), args.out_csv)


if __name__ == "__main__":
    main()
