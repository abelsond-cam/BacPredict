"""ARDaP hit tags -> the ``Sample,group`` table the engine's substitution and tabulations read.

The engine deliberately knows nothing about catalogues (see
:mod:`bacpredict.engine.explain.substitute_wt_protein`), so "which genomes carry which variant of
this gene" enters as a plain two-column CSV. This is the *P. aeruginosa* writer of that CSV, from
ARDaP's tagged hits; ``apps/tb/tbprofiler_variant_groups.py`` is the TB one.

The group label
---------------
One label per genome, naming the **combination** of catalogue variants it carries in one gene:

=========================  =====================================================================
``none``                   no tagged variant of this gene for this drug
``Thr83Ile``               exactly one
``Asp87Asn+Thr83Ile``      two or more, **sorted alphabetically** and joined with ``+``
=========================  =====================================================================

Alphabetical rather than by codon position, because an ARDaP variant string is not guaranteed to
parse as one and a label that silently reorders between runs is useless as a join key. The ``none``
convention follows ``ardap_calls.py``'s mechanism field.

⚠ **Three ways this misleads if read as a genotype**
----------------------------------------------------
1. **``none`` is not wild-type.** ARDaP writes a hit as ``natural_variation`` — and so keeps it out
   of the tag table entirely — when it matches no catalogue entry. For *gyrA* under ciprofloxacin
   that hides ``Asp87Gly`` (31 genomes, the same codon as the resistant ``Asp87Asn``/``Tyr``/``His``)
   and ``Ala458Val`` (4). ``--include-untagged`` adds those back from ``ardap_hits.parquet`` under an
   ``untagged:`` prefix rather than pretending they are absence.
2. **The tag table holds only genomes with at least one tagged hit** — 7,162 of 9,044 called
   genomes. The universe therefore comes from ``--universe`` (a split table, a cohort, or the calls
   table), never from the tag table itself: read it from the tags alone and *gyrA*'s ``none`` group
   silently loses 1,882 genomes.
3. **The effect filter is a choice, and it moves the boundary.** ``--effect r`` (the default) is the
   resistant catalogue. It is complete for *gyrA* and *parC* under ciprofloxacin, where every tag is
   ``r``; for *gyrB* it drops ``Gln467Arg``, which ARDaP tags ``i`` (11 genomes). ``--effect r i``
   keeps both.

ARDaP calls against a **PAO1** reference, so every statement here is relative to PAO1.

Reproduce
---------
*gyrA* under ciprofloxacin, over every genome of the ciprofloxacin split table::

    python -m bacpredict.apps.pa.ardap_variant_groups \
        --hit-tags results/IG_attribution/psa/ardap/inputs/ardap_hit_tags.parquet \
        --gene gyrA --drug ciprofloxacin \
        --universe "$AMR/processed/cross_species_psaonly_v2/splits/ciprofloxacin_split.csv" \
        --out results/linear_heads/psa/ciprofloxacin/gyrA_cip_groups.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from bacpredict.apps.pa.ardap_calls_report import DRUGS

logger = logging.getLogger(__name__)

#: Label for a genome carrying no tagged variant of the gene. Matches ``ardap_calls.py``.
NO_VARIANT = "none"

#: Separator between variants of a combination label.
COMBINATION_SEP = "+"

#: Prefix marking a variant ARDaP saw but did not tag for this drug (``--include-untagged``).
UNTAGGED_PREFIX = "untagged:"


def variant_groups(
    tags: pd.DataFrame,
    gene: str,
    drug: str,
    universe: list[str],
    *,
    effects: tuple[str, ...] = ("r",),
    untagged: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One ``group`` label per genome of ``universe``, naming its variants in ``gene``.

    Parameters
    ----------
    tags : pandas.DataFrame
        ARDaP hit tags: ``Sample``, ``gene``, ``locus``, ``variant``, ``drug``, ``effect``.
    gene : str
        Gene symbol as ARDaP writes it, matched case-insensitively (``gyrA``).
    drug : str
        Our drug name (``ciprofloxacin``); mapped to ARDaP's abbreviation through
        :data:`bacpredict.apps.pa.ardap_calls_report.DRUGS`.
    universe : list of str
        **Every** genome that must get a row. Genomes absent from ``tags`` get :data:`NO_VARIANT`;
        a genome in ``tags`` but not here is dropped. This is the argument that stops the ``none``
        group from silently shrinking to the genomes that happened to have some other hit.
    effects : tuple of str, optional
        Which ``effect`` tags count. Default ``("r",)``.
    untagged : pandas.DataFrame, optional
        ``ardap_hits``-shaped rows (``Sample``, ``gene``, ``variant``) for variants ARDaP did not
        tag for this drug. Each is added to the label with the :data:`UNTAGGED_PREFIX`, so a genome
        that is *not* catalogue-wild-type never reads as ``none``.

    Returns
    -------
    pandas.DataFrame
        ``Sample``, ``group``, ``n_variants`` — one row per genome of ``universe``, in that order.

    Raises
    ------
    KeyError
        If ``drug`` is not one of the ARDaP drugs.
    """
    if drug not in DRUGS:
        raise KeyError(f"unknown drug {drug!r}; expected one of {sorted(DRUGS)}")
    abbr = DRUGS[drug]
    wanted = gene.casefold()

    hits = tags[(tags["gene"].astype(str).str.casefold() == wanted)
                & (tags["drug"].astype(str) == abbr)
                & (tags["effect"].astype(str).isin(effects))]
    per_sample: dict[str, set[str]] = {}
    for sample, variant in zip(hits["Sample"].astype(str), hits["variant"].astype(str), strict=True):
        if variant:
            per_sample.setdefault(sample, set()).add(variant)

    if untagged is not None and len(untagged):
        extra = untagged[untagged["gene"].astype(str).str.casefold() == wanted]
        for sample, variant in zip(extra["Sample"].astype(str), extra["variant"].astype(str), strict=True):
            if variant:
                per_sample.setdefault(sample, set()).add(f"{UNTAGGED_PREFIX}{variant}")

    rows = []
    for sample in universe:
        variants = sorted(per_sample.get(sample, ()))
        rows.append({"Sample": sample,
                     "group": COMBINATION_SEP.join(variants) if variants else NO_VARIANT,
                     "n_variants": len(variants)})
    return pd.DataFrame(rows)


def read_universe(path: Path, column: str = "Sample") -> list[str]:
    """Every sample ID of a universe table, de-duplicated, order preserved.

    Accepts a split table, a cohort CSV or ARDaP's calls parquet — anything with a sample column.

    Parameters
    ----------
    path : pathlib.Path
        ``.csv`` or ``.parquet``.
    column : str, optional
        The sample column. Default ``"Sample"``.

    Returns
    -------
    list of str
        Sample IDs.
    """
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if column not in frame.columns:
        raise ValueError(f"{path} has no {column!r} column (has {list(frame.columns)})")
    return list(dict.fromkeys(frame[column].astype(str)))


def untagged_variants(hits_path: Path, gene: str) -> pd.DataFrame:
    """Rows of ``ardap_hits`` for ``gene`` that carry no drug tag — ARDaP's ``natural_variation``.

    Parameters
    ----------
    hits_path : pathlib.Path
        ``ardap_hits.parquet``.
    gene : str
        Gene symbol, matched case-insensitively.

    Returns
    -------
    pandas.DataFrame
        ``Sample``, ``gene``, ``variant`` for the untagged hits; empty if the file has no column
        that marks them.
    """
    hits = pd.read_parquet(hits_path)
    wanted = gene.casefold()
    rows = hits[hits["gene"].astype(str).str.casefold() == wanted]
    if "natural_variation" in rows.columns:
        rows = rows[rows["natural_variation"].astype(bool)]
    elif "tags" in rows.columns:
        rows = rows[~rows["tags"].astype(bool)]
    else:
        logger.warning("%s marks no untagged hits (no natural_variation/tags column)", hits_path)
        return pd.DataFrame(columns=["Sample", "gene", "variant"])
    return rows[["Sample", "gene", "variant"]].drop_duplicates()


def main() -> None:
    """CLI entry point — write one gene's ``Sample,group`` table for one drug."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hit-tags", type=Path, required=True, help="ardap_hit_tags.parquet.")
    parser.add_argument("--gene", required=True, help="ARDaP gene symbol, e.g. gyrA.")
    parser.add_argument("--drug", required=True, choices=sorted(DRUGS), help="Our drug name.")
    parser.add_argument("--universe", type=Path, required=True,
                        help="EVERY genome that must get a row: a split table, a cohort CSV, or "
                             "ardap_calls.parquet. The tag table alone is not a universe.")
    parser.add_argument("--universe-column", default="Sample", help="Sample column of --universe.")
    parser.add_argument("--effect", nargs="+", default=["r"],
                        help="Which effect tags count. Default r. 'r i' also keeps intermediate.")
    parser.add_argument("--include-untagged", type=Path, default=None,
                        help="ardap_hits.parquet — add ARDaP's natural_variation hits under an "
                             "'untagged:' prefix, so a non-wild-type genome never reads as 'none'.")
    parser.add_argument("--out", type=Path, required=True, help="Where the Sample,group CSV is written.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    tags = pd.read_parquet(args.hit_tags)
    universe = read_universe(args.universe, args.universe_column)
    untagged = untagged_variants(args.include_untagged, args.gene) if args.include_untagged else None

    frame = variant_groups(tags, args.gene, args.drug, universe,
                           effects=tuple(args.effect), untagged=untagged)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)

    counts = frame["group"].value_counts()
    manifest = {
        "analysis": "ardap_variant_groups",
        "hit_tags": str(args.hit_tags),
        "gene": args.gene,
        "drug": args.drug,
        "ardap_drug_code": DRUGS[args.drug],
        "effects": args.effect,
        "universe": str(args.universe),
        "n_universe": len(universe),
        "include_untagged": str(args.include_untagged) if args.include_untagged else None,
        "n_carriers": int((frame["n_variants"] > 0).sum()),
        "group_counts": counts.to_dict(),
    }
    args.out.with_name(f"{args.out.stem}_manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("wrote %s (%d genomes, %d carriers)\n%s",
                args.out, len(frame), int((frame["n_variants"] > 0).sum()), counts.to_string())


if __name__ == "__main__":
    main()
