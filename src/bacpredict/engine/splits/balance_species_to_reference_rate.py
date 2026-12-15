r"""Thin every species of a split table to a reference species' resistance rate, split by split.

The rule of record for a cross-species cohort (David, 2026-11-25; PROJECT_STATE §3.9): for each drug the target
resistance rate is the reference species' own, and every other species is thinned to it by dropping genomes at
random from whichever class it holds in excess. Strict: a species above the target loses resistant genomes rather
than being left above. A species that cannot reach the target collapses by itself (one with no resistant genome
keeps nothing), and because every species left ends at one rate, species identity no longer predicts the label.

- **Per split.** Each split's target is the reference's rate among its own scoreable rows of that split. A species
  that is train-only is therefore balanced to the reference's *train* rate.
- **The reference is never thinned**, so its train, validate and holdout stay exactly the source table's.
- **Sizes.** The scarcer class is kept whole; the class in excess keeps ``round(n_other * odds)`` genomes, the
  odds being the reference's S:R (or R:S). This reproduces all 190 (drug, split, species) sizes recorded in
  ``cross_species_cabbage_v2/splits_all10_balanced/split_manifest.json`` (checked 2026-12-13).
- **Selection.** Random, one generator per (drug, split, species) seeded from ``(seed, sha256)`` of those three
  names; the genomes of the class in excess are sorted by ``Sample`` before the draw, so a table's row order
  never changes which genomes stay. ⚠ The builder that wrote the 2026-11-25 tables was never committed, so this
  module reproduces their sizes and their rule, not their draw.

``--odds-band B`` (David, 2026-12-15, the rule of record for a band) relaxes the target from a point to an
interval of *odds*: with the reference at odds ``o = ref_R / ref_S``, a species is left alone while its own odds
lie in ``[o / B, o * B]``, and one outside is thinned only as far as the nearer edge, never to ``o`` itself.
``B = 1`` is the strict rule above and stays the default on either scale.

**What a band costs is the property the strict rule buys**: inside it a species' rate is its own, so species
identity predicts the label again. David's reason for accepting that at ``B = 2`` (2026-12-15): a species can be
told apart from the pool by at most those odds, which bounds what that shortcut is worth, and the models already
score well above it — so the extra genomes are the better trade.

``--rate-band B``, the first form written, bands the *rate* instead (``[p / B, p * B]``). It is superseded and kept
only so the tables built under it stay reproducible. ⚠ It saturates: wherever ``p * B >= 1`` the upper edge is
unreachable and the rule is one-sided. A band of odds never does — ``o * B`` is finite, so its upper edge is a
rate below 1 — and it is symmetric in R and S, which a band of rates is not.

The surviving rows keep the source table's text, cell for cell, and its order, and rows that are not scoreable
(no clean 0/1 call) are left where they are: ``load_splits`` never reads them. A ``thinned_keep`` column, if the
source is a thinned table, is carried through — so "thin, then balance" is this module run on
:mod:`bacpredict.engine.splits.apply_thinning_to_split_tables`' output.

Usage::

    python -m bacpredict.engine.splits.balance_species_to_reference_rate --split-dir $POOLED/splits \
        --reference paeruginosa --drugs meropenem ciprofloxacin --out-dir $POOLED/splits_balanced
"""

from __future__ import annotations

import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.splits.apply_thinning_to_split_tables import MANIFEST_NAME, _atomic_write, _git_sha, _md5
from bacpredict.engine.splits.load_splits import _read_clean_rows

RULE = (
    "every species other than the reference is thinned to the reference's resistance rate, split by split, by "
    "dropping genomes at random from the class it holds in excess; the reference is never thinned"
)
RATE_BAND_RULE = (
    "every species other than the reference is left alone while its resistance rate is within [p/{band}, p*{band}] "
    "of the reference's rate p for that split, and one outside is thinned at random, from the class it holds in "
    "excess, only as far as the nearer edge of that interval; the reference is never thinned"
)
ODDS_BAND_RULE = (
    "every species other than the reference is left alone while its resistance odds are within [o/{band}, o*{band}] "
    "of the reference's odds o for that split, and one outside is thinned at random, from the class it holds in "
    "excess, only as far as the nearer edge of that interval; the reference is never thinned"
)
SELECTION = (
    "random; the class in excess is sorted by Sample and permuted by a generator seeded from "
    "(seed, sha256('drug\\x1fsplit\\x1fspecies')); the first n are kept"
)


def kept_counts(n_r: int, n_s: int, ref_r: int, ref_s: int) -> tuple[int, int]:
    """``(resistant kept, susceptible kept)`` for a species thinned to the rate ``ref_r / (ref_r + ref_s)``.

    The scarcer class is kept whole; the class in excess keeps ``round`` of the other class times the reference's
    odds (exact rational arithmetic, ties to even). A species already at the rate keeps everything.
    """
    if n_r * ref_s < n_s * ref_r:  # below the target rate: susceptible genomes are in excess
        return n_r, round(Fraction(n_r * ref_s, ref_r))
    if n_r * ref_s > n_s * ref_r:  # above it: resistant genomes are in excess
        return round(Fraction(n_s * ref_r, ref_s)), n_s
    return n_r, n_s


def rate_band(ref_r: int, ref_s: int, band: Fraction) -> tuple[Fraction, Fraction]:
    """``(lower, upper)`` resistance rates accepted around the reference's own, as exact fractions.

    The upper edge is capped at 1: where ``p * band >= 1`` no species can exceed it and the rule is one-sided.
    """
    p = Fraction(ref_r, ref_r + ref_s)
    return p / band, min(p * band, Fraction(1))


def kept_counts_in_band(n_r: int, n_s: int, ref_r: int, ref_s: int, band: Fraction) -> tuple[int, int]:
    """``(resistant kept, susceptible kept)`` for a species accepted anywhere within ``band`` of the reference.

    A species whose rate is already inside ``[p / band, p * band]`` keeps everything; one outside is thinned only
    to the nearer edge, by the same ``round``-of-the-odds arithmetic as :func:`kept_counts`. ``band = 1`` makes
    both edges ``p`` and reproduces :func:`kept_counts` exactly.
    """
    if n_r + n_s == 0:
        return 0, 0
    low, high = rate_band(ref_r, ref_s, band)
    rate = Fraction(n_r, n_r + n_s)
    if rate < low:  # too susceptible: keep every resistant genome, thin the susceptible to the lower edge
        return n_r, round(n_r * (1 - low) / low)  # low > 0 here, since no rate is below 0
    if rate > high:  # too resistant: keep every susceptible genome, thin the resistant to the upper edge
        return (round(n_s * high / (1 - high)) if high < 1 else n_r), n_s
    return n_r, n_s


def odds_band(ref_r: int, ref_s: int, band: Fraction) -> tuple[Fraction, Fraction]:
    """``(lower, upper)`` resistance *odds* accepted around the reference's own, as exact fractions.

    Unlike :func:`rate_band` this never saturates: ``o * band`` is finite however large ``o`` is, so the upper edge
    is always a rate below 1 and a species can always be too resistant. It is also symmetric in R and S.
    """
    if ref_s == 0:
        raise ValueError("the reference has no susceptible genome in this split, so its odds are unbounded")
    o = Fraction(ref_r, ref_s)
    return o / band, o * band


def kept_counts_in_odds_band(n_r: int, n_s: int, ref_r: int, ref_s: int, band: Fraction) -> tuple[int, int]:
    """``(resistant kept, susceptible kept)`` for a species accepted anywhere within ``band`` of the reference's odds.

    A species whose odds already lie in ``[o / band, o * band]`` keeps everything; one outside is thinned only to
    the nearer edge.

    ⚠ The count is rounded **inwards** (floor), not to nearest, so the kept set always lies inside the closed
    interval. Rounding to nearest can overshoot an edge by half a genome's worth of odds, which left 23 of 72
    species cells one genome outside the band when the tables were first built (independent recompute,
    2026-12-15). Flooring costs at most one genome a cell and makes the stated bound literally true. A species
    that cannot keep even one genome of the thinned class collapses, as it does under the strict rule.
    """
    if n_r + n_s == 0:
        return 0, 0
    if ref_s == 0:  # unbounded odds: no species can reach the band, so every one keeps its resistant genomes only
        return n_r, 0
    low, high = odds_band(ref_r, ref_s, band)
    if n_r < low * n_s:  # too susceptible: keep every resistant genome, thin the susceptible to the lower edge
        kept = n_r // low  # low > 0 here: low == 0 only when ref_r == 0, and then no n_r is ever below it
        return (n_r, int(kept)) if kept else (0, 0)
    if n_r > high * n_s:  # too resistant: keep every susceptible genome, thin the resistant to the upper edge
        kept = n_s * high // 1
        return (int(kept), n_s) if kept else (0, 0)
    return n_r, n_s


def accepted_rate_band(ref_r: int, ref_s: int, band: Fraction, band_scale: str) -> tuple[Fraction, Fraction]:
    """``(lower, upper)`` resistance *rates* a band accepts, on either scale — what the report and the log print."""
    if band == 1 or band_scale == "rate":  # at 1 the scales agree, and the rate form never needs the odds
        return rate_band(ref_r, ref_s, band)
    low, high = odds_band(ref_r, ref_s, band)
    return low / (1 + low), high / (1 + high)


def kept_counts_banded(
    n_r: int, n_s: int, ref_r: int, ref_s: int, band: Fraction, band_scale: str
) -> tuple[int, int]:
    """``(resistant kept, susceptible kept)``, dispatched by scale; ``band = 1`` always takes the strict path."""
    if band == 1:
        return kept_counts(n_r, n_s, ref_r, ref_s)  # the rule of record, untouched, whatever the scale says
    if band_scale == "rate":
        return kept_counts_in_band(n_r, n_s, ref_r, ref_s, band)
    return kept_counts_in_odds_band(n_r, n_s, ref_r, ref_s, band)


def _draw(samples: np.ndarray, n: int, seed: int, drug: str, split: str, species: str) -> np.ndarray:
    """``n`` of ``samples``, by the (drug, split, species) generator; independent of the order they come in."""
    key = "\x1f".join((drug, split, species)).encode("utf-8")
    entropy = int.from_bytes(hashlib.sha256(key).digest(), "big")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), entropy]))
    return rng.permutation(np.sort(samples))[:n]


def balance_split_table(
    table_path: Path,
    drug: str,
    reference: str,
    seed: int = 0,
    band: Fraction | int = 1,
    band_scale: str = "odds",
) -> tuple[pd.DataFrame, dict]:
    """One drug's table with every other species thinned to ``reference``'s rate, and what was done per split.

    ``band`` widens the target from a point to an interval around the reference's own value — of odds by default
    (the rule of record), or of rates with ``band_scale="rate"`` (superseded). 1, the default, is the strict rule
    on either scale and leaves every species at exactly the reference's rate.

    Returns
    -------
    table
        The source's surviving rows, as text, in the source's order.
    report
        ``split -> {target_pct_R, accepted_pct_R, units: {species -> {n_before, n_R_before, n_after, n_R_after,
        thinned}}}``, over scoreable rows.
    """
    band = Fraction(band)
    if band < 1:
        raise ValueError(f"a band of {band} is narrower than the target itself; pass 1 or more")
    if band_scale not in ("odds", "rate"):
        raise ValueError(f"band_scale is {band_scale!r}; it is 'odds' (the rule of record) or 'rate' (superseded)")
    raw = pd.read_csv(table_path, dtype=str, keep_default_na=False)
    if "species" not in raw.columns:
        raise ValueError(f"{table_path} has no species column; there is nothing to balance between")
    if raw["Sample"].duplicated().any():
        raise ValueError(f"{table_path} repeats a Sample, e.g. {raw.loc[raw['Sample'].duplicated(), 'Sample'].iloc[0]}")
    clean = _read_clean_rows(table_path)  # the one reader's scoreable rows; its index is the row's position
    species = clean["species"].astype(str)
    if reference not in set(species):
        raise ValueError(f"{table_path.name}: the reference species {reference!r} has no scoreable row; "
                         f"the table has {sorted(set(species))}")  # fmt: skip
    label = clean["ast_label"].astype(int)

    drop = pd.Series(False, index=raw.index)
    report: dict = {}
    for split, rows in clean.groupby("split", sort=True):
        y, sp = label.loc[rows.index], species.loc[rows.index]
        ref = y[sp == reference]
        if not len(ref):
            raise ValueError(f"{table_path.name}: {sorted(set(sp))} have {split} rows but {reference} has none, "
                             "so that split has no target rate")  # fmt: skip
        ref_r, ref_s = int(ref.sum()), int((ref == 0).sum())
        units: dict = {reference: {"n_before": len(ref), "n_R_before": ref_r, "n_after": len(ref),
                                   "n_R_after": ref_r, "thinned": "none (reference)"}}  # fmt: skip
        for unit in sorted(set(sp) - {reference}):
            yu = y[sp == unit]
            n_r, n_s = int(yu.sum()), int((yu == 0).sum())
            keep_r, keep_s = kept_counts_banded(n_r, n_s, ref_r, ref_s, band, band_scale)
            for cls, n, keep in ((1, n_r, keep_r), (0, n_s, keep_s)):
                if keep < n:
                    idx = yu.index[yu == cls]
                    stay = set(_draw(rows.loc[idx, "Sample"].to_numpy(), keep, seed, drug, split, unit))
                    drop.loc[idx] = ~rows.loc[idx, "Sample"].isin(stay).to_numpy()
            units[unit] = {"n_before": n_r + n_s, "n_R_before": n_r, "n_after": keep_r + keep_s, "n_R_after": keep_r,
                           "thinned": "R" if keep_r < n_r else "S" if keep_s < n_s else "none"}  # fmt: skip
        low, high = accepted_rate_band(ref_r, ref_s, band, band_scale)
        report[split] = {"target_pct_R": round(100 * ref_r / (ref_r + ref_s), 3),
                         "accepted_pct_R": [round(100 * float(low), 3), round(100 * float(high), 3)],
                         "units": units}  # fmt: skip
    return raw.loc[~drop].reset_index(drop=True), report


def main(argv: list[str] | None = None) -> int:
    """Balance every drug's table and write them with a manifest that pins each table's md5."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-dir", required=True, type=Path, help="source <drug>_split.csv tables")
    ap.add_argument("--reference", required=True, help="the species whose rate is the target; never thinned")
    ap.add_argument("--drugs", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    scale = ap.add_mutually_exclusive_group()
    scale.add_argument("--odds-band", type=Fraction, default=None,
                       help="accept any species whose resistance ODDS are within [o/B, o*B] of the reference's o, "
                            "thinning one outside only to the nearer edge; the rule of record for a band")  # fmt: skip
    scale.add_argument("--rate-band", type=Fraction, default=None,
                       help="the superseded form: band the RATE instead, [p/B, p*B]. It saturates at p*B >= 1")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--overwrite", action="store_true", help="replace tables whose content differs")
    args = ap.parse_args(argv)
    band_scale = "rate" if args.rate_band is not None else "odds"
    band = args.rate_band if args.rate_band is not None else (args.odds_band or Fraction(1))

    texts, tables = {}, {}
    for drug in args.drugs:
        src = args.split_dir / f"{drug}_split.csv"
        out, report = balance_split_table(src, drug, args.reference, args.seed, band, band_scale)
        texts[drug] = out.to_csv(index=False, lineterminator="\n")
        tables[drug] = {"path": f"{drug}_split.csv", "md5": hashlib.md5(texts[drug].encode()).hexdigest(),
                        "source_md5": _md5(src), "n_rows": len(out), "splits": report}  # fmt: skip
        for split, rep in report.items():
            line = "  ".join(f"{u} {c['n_before']}→{c['n_after']}" for u, c in rep["units"].items())
            lo, hi = rep["accepted_pct_R"]
            shown = f"{rep['target_pct_R']:6.2f} %R" if band == 1 else f"{lo:5.2f}-{hi:6.2f} %R"
            print(f"{drug:<24}{split:<11}target {shown}  {line}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    existing = {d: args.out_dir / f"{d}_split.csv" for d in args.drugs if (args.out_dir / f"{d}_split.csv").exists()}
    differs = [d for d, p in existing.items() if p.read_text() != texts[d]]
    if differs and not args.overwrite:
        raise SystemExit(f"{args.out_dir} holds different tables for {differs}: pass --overwrite to replace them "
                         "(every model trained on the old tables is then invalid)")  # fmt: skip
    if len(existing) == len(args.drugs) and not differs and (args.out_dir / MANIFEST_NAME).exists():
        print(f"{args.out_dir}: all {len(args.drugs)} tables already there and identical; nothing written")
        return 0
    for drug, text in texts.items():
        _atomic_write(args.out_dir / f"{drug}_split.csv", text)
    source_manifest = args.split_dir / MANIFEST_NAME
    manifest = {
        "source": {"split_dir": str(args.split_dir.resolve()),
                   "manifest_md5": _md5(source_manifest) if source_manifest.exists() else None},
        "rule": RULE if band == 1 else (RATE_BAND_RULE if band_scale == "rate" else ODDS_BAND_RULE).format(band=band),
        "selection": SELECTION,
        "reference_unit": args.reference,
        "band": str(band),
        "band_scale": band_scale,
        "seed": args.seed,
        "drugs": args.drugs,
        "git_sha": _git_sha(),
        "tables": tables,
    }  # fmt: skip
    _atomic_write(args.out_dir / MANIFEST_NAME, json.dumps(manifest, indent=2) + "\n")
    print(f"-> {args.out_dir}/<drug>_split.csv and {MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
