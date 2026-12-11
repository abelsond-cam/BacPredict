"""What each catalogue genotype looks like against the phenotype, split by split — and the number to beat.

Every later read-out of a gene is judged against two things, and this writes both as one file so
neither has to be quoted from a conversation:

**The genotype table.** For one gene, every ``Sample,group`` label crossed with the binary AST label,
counted and expressed as a percentage *of that group*, separately for ``train``, ``holdout``, the
whole labelled table, and — when given — the attribution cohort. The percentage is of the group, not
of the split, because the question a group answers is "given this genotype, how often is the genome
resistant", and a column of percent-of-split would instead be dominated by how common the genotype is.

**The reference number.** The holdout AUROC of the plain indicator *"carries any catalogue variant in
this gene"* — one bit per genome, no model, no embedding. A linear head on the gene's embedding, or
the fine-tune itself, is only interesting in relation to this: a head that merely matches it has
recovered the catalogue, and a head below it has not even done that. It is reported for every split
so a holdout number is never read without knowing what the same indicator did on train.

⚠ **An indicator AUROC is not a ceiling.** It is what *this* catalogue, at *this* effect filter,
achieves on *these* genomes. A better catalogue would score higher, and the gene itself may carry
signal the catalogue does not describe — which is the whole reason for fitting a head on the
embedding rather than on the indicator.

⚠ **The indicator is one bit, and the catalogue is not.** "Carries any catalogue variant in this
gene" collapses every call of the gene into a single column. The per-call comparator — one specific
mutation, all of one gene's mutations, or every catalogue call, each through the same pinned head —
is :mod:`bacpredict.apps.pa.fit_catalogue_call_heads`, and that is what an embedding head should be
read against. This file stays because the genotype breakdown and the one-bit number are what make a
head's AUROC legible.

⚠ **``none`` means ARDaP has no catalogue hit**, not that the gene matches the reference: ARDaP
files an off-catalogue change as ``natural_variation``, which never reaches the tag table. No tag is
a no hit (see :mod:`bacpredict.apps.pa.ardap_variant_groups`).

Reproduce
---------
::

    python -m bacpredict.apps.pa.tabulate_node_genotypes_against_labels \
        --groups gyrA=results/substitution/psa/ciprofloxacin/inputs/gyrA_cip_groups.csv \
                 parC=.../parC_cip_groups.csv gyrB=.../gyrB_cip_groups.csv \
        --split-table results/IG_attribution/psa/inputs/splits/ciprofloxacin_split.csv \
        --cohort results/substitution/psa/ciprofloxacin/inputs/ciprofloxacin_ig_recipients.csv \
        --cohort-name ig \
        --out results/linear_heads/psa/ciprofloxacin/gyrA_parC_gyrB_genotypes_by_split.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from bacpredict.apps.pa.ardap_variant_groups import HIT
from bacpredict.engine.splits.load_splits import load_splits

logger = logging.getLogger(__name__)

#: Split names the table is broken down by, in output order. ``all`` is every labelled genome.
DEFAULT_SPLITS = ("train", "holdout", "all")


def carrier_flags(groups: pd.DataFrame) -> pd.Series:
    """The 0/1 "ARDaP has a hit in this gene" indicator, one value per row of ``groups``.

    There are two pools and only two, so this is the ``group`` column read as a bit. A genome whose
    only change is ARDaP's untagged ``natural_variation`` is a no-hit genome and reads 0 — counting
    it would make the indicator a test of "differs from the reference", a different and much weaker
    claim.

    Parameters
    ----------
    groups : pandas.DataFrame
        ``Sample``, ``group`` from :mod:`bacpredict.apps.pa.ardap_variant_groups`.

    Returns
    -------
    pandas.Series
        ``int`` 0/1, aligned to ``groups``.
    """
    return (groups["group"].astype(str) == HIT).astype(int)


def genotype_table(groups: pd.DataFrame, labels: pd.Series, membership: dict[str, set[str]]) -> pd.DataFrame:
    """Group x label counts and percent-of-group, for each named set of genomes.

    Parameters
    ----------
    groups : pandas.DataFrame
        ``Sample``, ``group``, and (optionally) ``variants`` for one gene.
    labels : pandas.Series
        ``Sample -> 0/1``, indexed by Sample.
    membership : dict
        ``set name -> set of Sample``; one block of rows per set.

    Returns
    -------
    pandas.DataFrame
        ``split``, ``group`` (the variant combination, or ``none``), ``n``, ``n_susceptible``,
        ``n_resistant``, ``pct_resistant_of_group``, ``pct_of_split``, ``carries_catalogue_variant``.
    """
    frame = groups.copy()
    frame["Sample"] = frame["Sample"].astype(str)
    frame["ast_label"] = frame["Sample"].map(labels)
    # Break down by the descriptive variant combination where the adapter wrote one, so the table
    # still shows Thr83Ile apart from Asp87Asn+Thr83Ile; `group` itself is only ever hit/none.
    detail = "variants" if "variants" in frame.columns else "group"
    frame["genotype"] = frame[detail].astype(str).replace("", "none")
    frame["carries_catalogue_variant"] = carrier_flags(frame).astype(bool)

    rows = []
    for split_name, members in membership.items():
        sub = frame[frame["Sample"].isin(members) & frame["ast_label"].isin([0, 1])]
        total = len(sub)
        for group, block in sub.groupby("genotype", sort=True):
            n_res = int((block["ast_label"] == 1).sum())
            rows.append({
                "split": split_name,
                "group": group,
                "n": len(block),
                "n_susceptible": len(block) - n_res,
                "n_resistant": n_res,
                "pct_resistant_of_group": round(100.0 * n_res / len(block), 2),
                "pct_of_split": round(100.0 * len(block) / total, 2) if total else 0.0,
                "carries_catalogue_variant": bool(block["carries_catalogue_variant"].iloc[0]),
            })
    return pd.DataFrame(rows)


def indicator_auroc(groups: pd.DataFrame, labels: pd.Series, members: set[str]) -> dict:
    """AUROC of "carries any catalogue variant in this gene" against the phenotype.

    One bit per genome. Undefined — and reported as ``None`` rather than guessed — when the set has
    only one class or only one indicator value.

    Parameters
    ----------
    groups : pandas.DataFrame
        ``Sample``, ``group``.
    labels : pandas.Series
        ``Sample -> 0/1``.
    members : set of str
        Genomes to score.

    Returns
    -------
    dict
        ``n``, ``n_resistant``, ``n_carriers``, ``auroc`` (or ``None``).
    """
    frame = groups.copy()
    frame["Sample"] = frame["Sample"].astype(str)
    frame["ast_label"] = frame["Sample"].map(labels)
    sub = frame[frame["Sample"].isin(members) & frame["ast_label"].isin([0, 1])]
    indicator = carrier_flags(sub)
    usable = sub["ast_label"].nunique() > 1 and indicator.nunique() > 1
    return {
        "n": len(sub),
        "n_resistant": int((sub["ast_label"] == 1).sum()),
        "n_carriers": int(indicator.sum()),
        "auroc": float(roc_auc_score(sub["ast_label"], indicator)) if usable else None,
    }


def parse_gene_spec(spec: str) -> tuple[str, Path]:
    """``gene=path`` -> ``(gene, Path)``; a bare path is refused rather than guessed at."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"--groups takes gene=path, got {spec!r}")
    gene, _, path = spec.partition("=")
    return gene, Path(path)


def main() -> None:
    """CLI entry point — write the genotype-by-split table and the indicator reference numbers."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", nargs="+", type=parse_gene_spec, required=True,
                        help="gene=path Sample,group CSVs, one per gene.")
    parser.add_argument("--split-table", type=Path, required=True,
                        help="The drug's <drug>_split.csv — labels and splits, through load_splits only.")
    parser.add_argument("--split-species", default=None, help="Keep only this species' rows.")
    parser.add_argument("--cohort", type=Path, default=None,
                        help="An extra set of genomes to break the table down by, e.g. the attribution cohort.")
    parser.add_argument("--cohort-name", default="cohort", help="Name of that extra set in the split column.")
    parser.add_argument("--out", type=Path, required=True, help="Where the table is written.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    label_map, train_ids, _validate_ids, holdout_ids = load_splits(args.split_table, species=args.split_species)
    labels = pd.Series(label_map, name="ast_label")
    membership: dict[str, set[str]] = {
        "train": set(train_ids), "holdout": set(holdout_ids), "all": set(label_map)}
    if args.cohort is not None:
        cohort = pd.read_csv(args.cohort)
        membership[args.cohort_name] = set(cohort["Sample"].astype(str))
    logger.info("sets: %s", {k: len(v) for k, v in membership.items()})

    tables, references, provenance = [], [], {}
    for gene, path in args.groups:
        groups = pd.read_csv(path)
        table = genotype_table(groups, labels, membership)
        table.insert(0, "gene", gene)
        tables.append(table)
        for split_name, members in membership.items():
            references.append({"gene": gene, "split": split_name,
                               **indicator_auroc(groups, labels, members)})
        manifest = path.with_name(f"{path.stem}_manifest.json")
        provenance[gene] = {"groups": str(path),
                            "groups_manifest": json.loads(manifest.read_text()) if manifest.exists() else None}

    table = pd.concat(tables, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)

    reference = pd.DataFrame(references)
    reference_path = args.out.with_name(f"{args.out.stem}_indicator_auroc.csv")
    reference.to_csv(reference_path, index=False)

    args.out.with_name(f"{args.out.stem}_manifest.json").write_text(json.dumps({
        "analysis": "tabulate_node_genotypes_against_labels",
        "split_table": str(args.split_table),
        "split_species": args.split_species,
        "cohort": str(args.cohort) if args.cohort else None,
        "cohort_name": args.cohort_name if args.cohort else None,
        "set_sizes": {k: len(v) for k, v in membership.items()},
        "genes": provenance,
    }, indent=2))

    logger.info("wrote %s (%d rows) and %s", args.out, len(table), reference_path)
    logger.info("indicator AUROC — 'carries any catalogue variant in this gene':\n%s",
                reference.pivot(index="gene", columns="split", values="auroc").to_string())


if __name__ == "__main__":
    main()
