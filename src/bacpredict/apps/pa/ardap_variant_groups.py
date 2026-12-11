"""ARDaP hit tags -> the ``Sample,group`` table the engine's substitution and tabulations read.

The engine deliberately knows nothing about catalogues (see
:mod:`bacpredict.engine.explain.substitute_wt_protein`), so "which genomes carry a catalogue variant
of this gene" enters as a plain CSV. This is the *P. aeruginosa* writer of that CSV, from ARDaP's
tagged hits; ``apps/tb/tbprofiler_variant_groups.py`` is the TB one.

Two pools, and only two
-----------------------
A gene has exactly two pools of genomes, and every genome of the universe is in one of them:

==========  =====================================================================================
``hit``     ARDaP has at least one catalogue variant of this gene, tagged for this drug and effect
``none``    it does not
==========  =====================================================================================

**No tag is a no hit.** ARDaP files an off-catalogue change as ``natural_variation``, which never
reaches the tag table; such a genome is a no-hit genome and belongs in ``none``. It does *not* get a
pool of its own — a third pool would be a statistical choice dressed up as bookkeeping, and the
comparison a donor pool exists to support is hit against no-hit.

Which specific variants a hit genome carries is kept, as a descriptive ``variants`` column, because
per-variant signal is wanted as **columns of a design matrix**, not as extra pools:
:mod:`bacpredict.apps.pa.fit_catalogue_call_heads` one-hot encodes exactly those calls and fits the
pinned logistic head on them, so "this one gyrA mutation", "every gyrA mutation" and "every
catalogue call" are three feature sets of one method rather than three groupings.

⚠ **Two ways this misleads if read as a genotype**
--------------------------------------------------
1. **The tag table holds only genomes with at least one tagged hit** — 7,162 of 9,044 called
   genomes. The universe therefore comes from ``--universe`` (a split table, a cohort, or the calls
   table), never from the tag table itself: read it from the tags alone and the ``none`` pool
   silently loses 1,882 genomes.
2. **The effect filter is a choice, and it moves the boundary.** ``--effect r`` (the default) is the
   resistant catalogue. It is complete for *gyrA* and *parC* under ciprofloxacin, where every tag is
   ``r``; for *gyrB* it drops ``Gln467Arg``, which ARDaP tags ``i``. ``--effect r i`` keeps both.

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

#: The pool of genomes where ARDaP has a catalogue hit in this gene.
HIT = "hit"

#: The pool of genomes where it does not — untagged natural variation included. Matches ``ardap_calls.py``.
NO_VARIANT = "none"

#: Separator between the variants of the descriptive ``variants`` column.
COMBINATION_SEP = "+"


def variant_groups(
    tags: pd.DataFrame,
    gene: str,
    drug: str,
    universe: list[str],
    *,
    effects: tuple[str, ...] = ("r",),
) -> pd.DataFrame:
    """The two pools of one gene, one row per genome of ``universe``.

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
        **Every** genome that must get a row. Genomes absent from ``tags`` are :data:`NO_VARIANT`;
        a genome in ``tags`` but not here is dropped. This is the argument that stops the ``none``
        pool from silently shrinking to the genomes that happened to have some other hit.
    effects : tuple of str, optional
        Which ``effect`` tags count. Default ``("r",)``.

    Returns
    -------
    pandas.DataFrame
        ``Sample``, ``group`` (:data:`HIT` or :data:`NO_VARIANT`), ``variants`` (the ``+``-joined
        sorted variant names, empty for a no-hit genome — descriptive only, never a pool), and
        ``n_variants``.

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

    rows = []
    for sample in universe:
        variants = sorted(per_sample.get(sample, ()))
        rows.append({"Sample": sample,
                     "group": HIT if variants else NO_VARIANT,
                     "variants": COMBINATION_SEP.join(variants),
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
    parser.add_argument("--out", type=Path, required=True, help="Where the Sample,group CSV is written.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    tags = pd.read_parquet(args.hit_tags)
    universe = read_universe(args.universe, args.universe_column)

    frame = variant_groups(tags, args.gene, args.drug, universe, effects=tuple(args.effect))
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
        "n_hit": int((frame["group"] == HIT).sum()),
        "n_none": int((frame["group"] == NO_VARIANT).sum()),
        "group_counts": counts.to_dict(),
        "variant_counts": frame.loc[frame["group"] == HIT, "variants"].value_counts().to_dict(),
    }
    args.out.with_name(f"{args.out.stem}_manifest.json").write_text(json.dumps(manifest, indent=2))
    logger.info("wrote %s (%d genomes, %d hit, %d none)",
                args.out, len(frame), manifest["n_hit"], manifest["n_none"])


if __name__ == "__main__":
    main()
