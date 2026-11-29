r"""How much does an ST-disjoint draw move the resistant share, and does a harder per-clone cap damp it?

The question this answers is not cosmetic. Resistance in PsA is **clonal**: 26.5 % of singleton-ST genomes are
resistant to meropenem against 73.6 % of ST235. An ST-disjoint holdout therefore moves whole clones, and the
resistant share of a ~1,900-genome holdout is settled by a couple of hundred clone-level draws — a handful of
which (17 STs of 101–400 genomes, 40 % of the cohort) carry most of the mass. Its *effective* sample size for
anything that depends on prevalence is far below its genome count, and the swing is what this script measures.

It is a **label-free design probe**, run once before the split design was fixed. It must never be used to pick a
seed: choosing the draw whose resistant share sits closest to the cohort's is choosing the evaluation set on an
aggregate of the outcome. The seed is this project's default, fixed in advance, and the numbers here are the
caveat that goes beside the result, not an input to it.

Two sweeps, both over :func:`~bacpredict.engine.splits.build_amr_holdout_splits.build_arm` with
``--st-disjoint``:

``seeds``
    the same design at seeds 1…N. The spread across seeds *is* the clone-draw variance.
``caps``
    ``max_st_share`` from 1/3 down. A harder cap bars the big clones from the evaluation sets, which sounds
    like it should steady the prevalence and does the opposite: it leaves the holdout built from small clones,
    which are systematically more susceptible, so the gap to the cohort grows as a **bias** even as the number
    of clones in it rises.

Writes one row per (sweep, setting, seed, drug) and prints the summary. Light: pandas over ~9k genomes per
build, a CSD3 login node is enough.

Example::

    uv run --no-sync python -m bacpredict.apps.pa.st_disjoint_draw_variability \\
      --species paeruginosa=$AMR/paeruginosa_cabbage_v2/binary_ast.csv,\\
$AMR/cross_species_cabbage_v2/splits/eligible_paeruginosa.csv,\\
$AMR/paeruginosa_cabbage_v2/genomes/genome_qc.csv \\
      --exclude src/bacpredict/apps/pa/excluded_genomes.tsv \\
      --exclude src/bacpredict/apps/pa/excluded_genomes_cabbage_v2.tsv \\
      --groups src/bacpredict/apps/pa/duplicate_isolate_groups.csv \\
      --drugs ciprofloxacin meropenem … --seeds 8 --out $AMR/processed/psa_st_disjoint/splits/draw_variability.csv
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from bacpredict.engine.splits import build_amr_holdout_splits as b

logger = logging.getLogger(__name__)

DEFAULT_CAPS = (1.0 / 3.0, 0.20, 0.10, 0.05, 0.03)


def one_draw(species: b.SpeciesInputs, drugs: Sequence[str], *, exclusions, groups, seed: int,
             max_st_share: float) -> list[dict]:
    """One ST-disjoint build → a row per drug: each split's resistant share against the whole cohort's."""
    tables, report = b.build_arm([species], list(drugs), exclusions=exclusions, groups=groups,
                                 st_disjoint=[species.name], seed=seed, max_st_share=max_st_share)
    sd = report["species"][species.name]["st_disjoint"]
    rows = []
    for drug, table in tables.items():
        y = table["ast_label"].astype(float)
        scored = table[y.isin([0.0, 1.0])].assign(y=y[y.isin([0.0, 1.0])])
        cohort_r = 100 * scored["y"].mean()
        row = {"seed": seed, "max_st_share": round(max_st_share, 4), "drug": drug, "pct_R_cohort": cohort_r}
        for split in ("train", "validate", "holdout"):
            part = scored[scored["split"] == split]
            row[f"n_{split}"] = len(part)
            row[f"pct_R_{split}"] = 100 * part["y"].mean() if len(part) else float("nan")
            row[f"gap_{split}"] = row[f"pct_R_{split}"] - cohort_r
        row["n_units_holdout"] = sd["splits"]["holdout"]["n_units"]
        row["largest_unit_holdout"] = sd["splits"]["holdout"]["largest_unit_n"]
        row["n_capped_units"] = sd["n_capped_units"]
        rows.append(row)
    return rows


def summarise(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Mean and worst |gap to the cohort| on holdout and on validate, over every (seed, drug) in each group."""
    return df.groupby(by).agg(
        mean_abs_gap_holdout=("gap_holdout", lambda s: s.abs().mean()),
        max_abs_gap_holdout=("gap_holdout", lambda s: s.abs().max()),
        mean_abs_gap_validate=("gap_validate", lambda s: s.abs().mean()),
        max_abs_gap_validate=("gap_validate", lambda s: s.abs().max()),
        n_holdout=("n_holdout", "mean"),
        n_units_holdout=("n_units_holdout", "mean"),
        largest_unit_holdout=("largest_unit_holdout", "mean"),
        n_capped_units=("n_capped_units", "mean"),
    ).round(2)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: run both sweeps and write every row (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--species", required=True, metavar="NAME=LABELS,ELIGIBLE,QC")
    ap.add_argument("--exclude", action="append", type=Path, default=[], metavar="TSV")
    ap.add_argument("--groups", action="append", type=Path, default=[], metavar="CSV")
    ap.add_argument("--drugs", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=8, help="sweep seeds 1..N at the default cap")
    ap.add_argument("--caps", type=float, nargs="*", default=list(DEFAULT_CAPS))
    ap.add_argument("--cap-seeds", type=int, default=8, help="seeds per cap in the cap sweep")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")

    species = b.parse_species_spec(args.species)
    drugs = [d.strip() for item in args.drugs for d in item.split(",") if d.strip()]
    exclusions = b.read_sample_map(args.exclude, "reason", sep="\t", what="exclusions")
    groups = b.read_sample_map(args.groups, "group", sep=",", what="groups")

    rows: list[dict] = []
    for cap in args.caps:
        for seed in range(1, max(args.seeds, args.cap_seeds) + 1):
            if seed > args.cap_seeds and cap != args.caps[0]:
                continue
            if seed > args.seeds and cap == args.caps[0]:
                continue
            try:
                rows += one_draw(species, drugs, exclusions=exclusions, groups=groups, seed=seed,
                                 max_st_share=cap)
            except ValueError as exc:  # a cap too hard for this cohort refuses rather than silently skewing
                logger.warning("cap %.3f seed %d refused: %s", cap, seed, exc)
    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 220):
        default_cap = round(args.caps[0], 4)
        print(f"=== by seed, at max_st_share {default_cap} — the clone-draw variance")
        print(summarise(df[df["max_st_share"] == default_cap], "seed").to_string())
        print(f"\n=== by max_st_share, over {args.cap_seeds} seeds each — a harder cap trades variance for bias")
        print(summarise(df, "max_st_share").to_string())
    print(f"\nwrote {args.out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
