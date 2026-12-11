"""TB-Profiler variants -> the ``Sample,group`` table the engine's substitution reads.

The TB twin of ``apps/pa/ardap_variant_groups.py``, and the reason the substitution engine no
longer reads a catalogue itself: the ``--variants`` / ``--donor-variant`` flags that used to tie
:mod:`bacpredict.engine.explain.substitute_wt_protein` to TB-Profiler are replaced by one plain
``Sample,group`` CSV that any organism can write.

So the original ``rpoB`` run still reproduces, with the group taking the place of the variant id::

    # 1. the groups
    python -m bacpredict.apps.tb.tbprofiler_variant_groups \
        --variants "$B/train_tb_ast/tbprofiler/tbprofiler_variants.parquet" --gene rpoB \
        --universe "$B/train_tb_ast/splits/rifampin_split.csv" \
        --out "$B/train_tb_ast/tbprofiler/rpoB_groups.csv"

    # 2. wild-type rpoB into every genome (was: --variants ... with no --donor-variant)
    python -m bacpredict.engine.explain.substitute_wt_protein --organism tb --gene rpoB \
        --genome-groups "$B/train_tb_ast/tbprofiler/rpoB_groups.csv" --donor group --donor-group none \
        --cohort-csv ... --checkpoint "$CKPT" --out ...

    # 3. the converse (was: --donor-variant "rpoB@p.Ser450Leu")
    ... --donor group --donor-group "rpoB@p.Ser450Leu"

The group label is the TB-Profiler ``variant_id`` itself for a single carrier, the sorted
``+``-joined combination for several, and ``none`` for a genome with no variant in the gene — the
same convention as the PsA writer, so one engine reads both.

⚠ As for ARDaP, ``none`` means "no variant **this catalogue** calls in this gene", not wild-type,
and the universe must be passed in: a variant table holds only genomes that have a variant.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from bacpredict.apps.pa.ardap_variant_groups import COMBINATION_SEP, NO_VARIANT, read_universe

logger = logging.getLogger(__name__)


def samples_carrying(variants: pd.DataFrame, gene: str, variant_id: str | None) -> set[str]:
    """Samples carrying a variant in ``gene`` — or one specific variant.

    Parameters
    ----------
    variants : pandas.DataFrame
        TB-Profiler variant frame with ``Sample``, ``gene_name`` and ``variant_id`` columns.
    gene : str
        Gene symbol, matched case-insensitively.
    variant_id : str, optional
        A specific ``gene@p.Change`` id. ``None`` means any variant in the gene.

    Returns
    -------
    set of str
        Sample IDs.
    """
    rows = variants[variants["gene_name"].astype(str).str.casefold() == gene.casefold()]
    if variant_id is not None:
        rows = rows[rows["variant_id"].astype(str) == variant_id]
    return set(rows["Sample"].astype(str))


def variant_groups(variants: pd.DataFrame, gene: str, universe: list[str]) -> pd.DataFrame:
    """One ``group`` label per genome of ``universe``, naming its TB-Profiler variants in ``gene``.

    Parameters
    ----------
    variants : pandas.DataFrame
        TB-Profiler variants: ``Sample``, ``gene_name``, ``variant_id``.
    gene : str
        Gene symbol, matched case-insensitively.
    universe : list of str
        Every genome that must get a row; those with no variant get :data:`~bacpredict.apps.pa.
        ardap_variant_groups.NO_VARIANT`.

    Returns
    -------
    pandas.DataFrame
        ``Sample``, ``group``, ``n_variants``.
    """
    rows = variants[variants["gene_name"].astype(str).str.casefold() == gene.casefold()]
    per_sample: dict[str, set[str]] = {}
    for sample, variant in zip(rows["Sample"].astype(str), rows["variant_id"].astype(str), strict=True):
        if variant:
            per_sample.setdefault(sample, set()).add(variant)
    return pd.DataFrame([
        {"Sample": s,
         "group": COMBINATION_SEP.join(sorted(per_sample.get(s, ()))) or NO_VARIANT,
         "n_variants": len(per_sample.get(s, ()))}
        for s in universe
    ])


def main() -> None:
    """CLI entry point — write one gene's ``Sample,group`` table from TB-Profiler variants."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", type=Path, required=True, help="TB-Profiler variants parquet.")
    parser.add_argument("--gene", required=True, help="Gene symbol, e.g. rpoB.")
    parser.add_argument("--universe", type=Path, required=True,
                        help="EVERY genome that must get a row: a split table or a cohort CSV.")
    parser.add_argument("--universe-column", default="Sample", help="Sample column of --universe.")
    parser.add_argument("--out", type=Path, required=True, help="Where the Sample,group CSV is written.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)

    variants = pd.read_parquet(args.variants)
    universe = read_universe(args.universe, args.universe_column)
    frame = variant_groups(variants, args.gene, universe)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)

    counts = frame["group"].value_counts()
    args.out.with_name(f"{args.out.stem}_manifest.json").write_text(json.dumps({
        "analysis": "tbprofiler_variant_groups",
        "variants": str(args.variants),
        "gene": args.gene,
        "universe": str(args.universe),
        "n_universe": len(universe),
        "n_carriers": int((frame["n_variants"] > 0).sum()),
        "group_counts": counts.to_dict(),
    }, indent=2))
    logger.info("wrote %s (%d genomes, %d carriers)", args.out, len(frame), int((frame["n_variants"] > 0).sum()))


if __name__ == "__main__":
    main()
