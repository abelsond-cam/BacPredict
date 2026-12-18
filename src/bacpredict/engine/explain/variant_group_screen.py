r"""Call variant-group hits from per-genome attributions: the method of choice, v0.5.

One drug per call; nothing here is organism-specific. The argument and the known properties of the
method are in ``results/IG_attribution/ig_attribution_variant_group_method.md``. **Every threshold
comes from** :mod:`bacpredict.engine.explain.attribution_config` - read that module before changing
one, because each gate has a population and a unit and they are not interchangeable.

What changed from v0.4, and why
-------------------------------
**The effect size is the geometric mean of the upper arm, and the floor is p50.** v0.4 used the
arm's arithmetic mean at p95, and that gate was never settled. Three things were measured before
it was (``attribution_config`` holds them, with the paths): the arithmetic mean is carried by a
handful of genomes - 99.9 % of *mexS*'s arm sits in its top five - the magnitude axis was largely
a prevalence axis (rho ~ -0.40 against carrier count), and once the universe is restricted to
common genes, magnitude and association are **independent** (rho -0.014 to -0.019 against
-log10 p, p = 0.21-0.36). A high percentile of an independent axis selects near-randomly; p50 on a
robust statistic keeps the nodes the model actually weights. ``--effect-size mean
--floor-percentile 95`` reproduces v0.4 exactly.

**The universe is restricted upstream, not here.** v0.5 is run on a per-(genome, node) table
already cut to common genes (on PsA: catalogue prevalence > 95 %, i.e. CORE + SOFT_CORE). It must
be done *before* the screen, because every gate depends on the node universe - the arm floor is
sized against ``alpha / n_nodes``, the carrier pre-filter follows from it, Benjamini-Hochberg runs
over the family, and the floor is a percentile of it. Prevalence is organism-specific, so the
engine does not define it.

**An optional lineage column.** ``--stratum-column`` adds the Mantel-Haenszel common odds ratio of
(arm x R/S) stratified by that column, with its Cochran-Mantel-Haenszel p. It is a **diagnostic,
never a selector**: nothing in ``hit`` depends on it. It is how a division that merely tracks
population structure is told from one that does not - on PsA ciprofloxacin, *mucA* goes from a
crude odds ratio of 2.63 to 1.05 within ST, while *gyrA* holds at 12.78.

What changed from v0.3, and why
-------------------------------
**The division is on a signed-log scale.** v0.3 clustered the raw signed attributions, which
minimises a within-cluster sum of squares dominated by the largest absolute value, so on a
distribution spanning six decades it finds an outlier rather than a shoulder. Measured on the k6
ciprofloxacin model: *parC* moved from rank 7,396 (p = 1.00) to rank 2 (p = 4.3e-15), its upper arm
from 1 genome and 0% ARDaP-hit to 111 genomes that are 81% hit and hold 92% of the gene's hits.
*gyrA* stayed at rank 1. ``--transform none`` reproduces v0.3 exactly.

**The carrier floor and the arm floor are one computed number.** v0.3 carried two chosen numbers -
``--min-carriers 16`` (written as 1% of a 1,650-genome cohort, applied to a 300-genome one) and
``--arm-fraction 0.01`` (which at 300 genomes admits arms of 4, whose best possible p is 0.180, so
they could never pass while still counting as tests). Both are gone. The arm floor is
:func:`~bacpredict.engine.explain.attribution_config.min_arm_for_significance`, and the carrier
pre-filter is derived from it. ``--arm-floor 4 --min-carriers 16`` reproduces v0.3's family exactly
on a 300-genome cohort.

**Benjamini-Hochberg corrects over the tested family, not over everything divided.** Arm sizes come
from a division of the attributions, which never sees the label, so dropping un-passable nodes is
independent of the test statistic under the null: it cannot inflate the FDR, and it shrinks the
correction. Measured on k6 ciprofloxacin: 9,017 tests / 31 significant before, 5,090 / 39 after.

Input
-----
A per-(genome, node) parquet with columns ``Sample``, ``node_id``, ``attr`` and ``label``: one row
per genome that carries the node, ``attr`` = signed attribution in model-output units summed over
the node's proteins in that genome (no within-genome scaling), ``label`` = 1 for resistant, 0 for
susceptible. The cohort is every Sample in the file.

Steps
-----
i.   The arm floor, from the cohort's size, its resistant fraction and the node universe, then the
     carrier pre-filter as twice that.
ii.  For each node above the pre-filter: exact 1-D k-means with k = 2 on ``arcsinh(attr / s)`` -
     sort, take the contiguous split with the smallest within-cluster sum of squares. Equal values
     are never separated, so a node whose carriers all share one value has no split. The transform
     is monotone, so only where the cut falls depends on it; **cluster means and the cut are
     reported in raw attribution units**.
iii. cut = midway between the two cluster means. Upper arm = carriers above it.
iv.  Family = both arms at or above the arm floor. One-sided Fisher exact over every divided node
     (R enriched in the upper arm), Benjamini-Hochberg over the family.
v.   Floor = the ``--floor-percentile`` percentile of the ``--effect-size`` statistic over the
     family (v0.5: the upper arm's geometric mean, at p50). Hit = in the family, above that floor,
     and BH-adjusted p below alpha. The floor is a **magnitude** gate and the Fisher p an
     **association** one; on a restricted universe they are independent, which is the point - the
     floor says the model weights the node, the p says the division tracks resistance.

Output (in ``--out-dir``)
-------------------------
``<drug>_node_variant_group_test.csv``   every node divided, with ``in_family_D`` and ``hit``
                                         (and the stratum columns, with ``--stratum-column``)
``<drug>_variant_group_summary.json``    cohort, every effective parameter, family size, floor, counts
``variant_group_screen.log``

Usage
-----
``uv run python -m bacpredict.engine.explain.variant_group_screen --per-genome-node <parquet>
--drug <drug> --out-dir <dir>``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, false_discovery_control, fisher_exact, hypergeom

from bacpredict.engine.explain.attribution_config import (
    ALPHA,
    DIVISION_TRANSFORM,
    DIVISION_TRANSFORM_SCALE,
    EFFECT_SIZE_FLOOR_PERCENTILE,
    EFFECT_SIZE_STATISTIC,
    min_arm_for_significance,
    min_carriers_to_analyse,
)

COLUMNS = ["node_id", "n_carriers", "pct_carriers", "low_mean", "high_mean", "high_geomean", "cut", "n_upper",
           "n_lower", "upper_R", "upper_S", "lower_R", "lower_S", "pctR_upper", "pctR_lower", "p", "padj",
           "in_family_D", "hit", "asinh_scale"]
STRATUM_COLUMNS = ["or_within_stratum", "p_within_stratum", "n_informative_strata"]
#: The column each effect-size statistic lives in. ``mean`` is v0.4's.
EFFECT_SIZE_COLUMN = {"geomean": "high_geomean", "mean": "high_mean"}


def transform_values(x: np.ndarray, mode: str, scale_mode: str) -> tuple[np.ndarray, float]:
    """Monotone signed-log transform of one node's carrier scores.

    Parameters
    ----------
    x : numpy.ndarray
        The node's carrier scores, signed.
    mode : {"none", "asinh"}
        ``none`` returns the values unchanged with scale 1.
    scale_mode : str
        ``node-median`` (the median absolute value of this node's own nonzero carriers), or a number.

    Returns
    -------
    tuple of (numpy.ndarray, float)
        The transformed values and the scale used.
    """
    if mode == "none":
        return x, 1.0
    if scale_mode == "node-median":
        nz = np.abs(x[x != 0])
        s = float(np.median(nz)) if nz.size else 1.0     # every carrier exactly 0: no split follows anyway
    else:
        s = float(scale_mode)
    if not s > 0:
        s = 1.0
    return np.arcsinh(x / s), s


def kmeans2_exact(x: np.ndarray) -> tuple[float, float, int] | None:
    """Exact 1-D k-means with k = 2 on SORTED values.

    Parameters
    ----------
    x : numpy.ndarray
        Sorted values.

    Returns
    -------
    tuple of (float, float, int) or None
        Lower cluster mean, upper cluster mean, size of the lower cluster; ``None`` when every
        value is equal, since equal values may not be separated.
    """
    n = x.size
    s1, s2 = np.cumsum(x), np.cumsum(x * x)
    k = np.arange(1, n)                                   # size of the lower cluster
    lo_s1, lo_s2 = s1[:-1], s2[:-1]
    hi_s1, hi_s2 = s1[-1] - lo_s1, s2[-1] - lo_s2
    wss = (lo_s2 - lo_s1 ** 2 / k) + (hi_s2 - hi_s1 ** 2 / (n - k))
    wss[x[1:] == x[:-1]] = np.inf                         # equal values may not be separated
    if not np.isfinite(wss).any():
        return None
    kk = int(np.argmin(wss)) + 1
    return float(x[:kk].mean()), float(x[kk:].mean()), kk


def divide_nodes(df: pd.DataFrame, min_carriers: int, transform: str = DIVISION_TRANSFORM,
                 scale_mode: str = "node-median") -> tuple[pd.DataFrame, int]:
    """Divide every node above the carrier pre-filter into two arms.

    The division is computed on ``transform_values(x, transform, scale_mode)``; the cluster means
    and the cut are reported in raw attribution units, so only where the split falls depends on the
    transform. ``high_geomean`` is the upper arm's geometric mean over its strictly positive values
    - the effect size of record since v0.5 - and is NaN when the arm holds no positive value.

    Parameters
    ----------
    df : pandas.DataFrame
        Columns ``node_id``, ``attr``, ``label``; one row per (genome, node).
    min_carriers : int
        Carrier pre-filter, from
        :func:`~bacpredict.engine.explain.attribution_config.min_carriers_to_analyse`.
    transform : str, optional
        ``asinh`` or ``none``.
    scale_mode : str, optional
        ``node-median`` or a positive number as a string.

    Returns
    -------
    tuple of (pandas.DataFrame, int)
        One row per divided node, and the count of nodes whose carriers all share one value.
    """
    df = df.sort_values(["node_id", "attr"], kind="mergesort")
    node = df.node_id.to_numpy()
    attr = df.attr.to_numpy(dtype=float)
    is_r = df.label.to_numpy() == 1
    starts = np.flatnonzero(np.r_[True, node[1:] != node[:-1]])
    ends = np.r_[starts[1:], node.size]
    rows, no_split = [], 0
    for s, e in zip(starts, ends, strict=True):
        if e - s < min_carriers:
            continue
        x, y = attr[s:e], is_r[s:e]
        z, sc = transform_values(x, transform, scale_mode)
        r = kmeans2_exact(z)
        if r is None:
            no_split += 1
            continue
        lo_t, hi_t, kk = r
        cut_t = 0.5 * (lo_t + hi_t)
        up = z > cut_t
        if int(up.sum()) != x.size - kk:
            raise AssertionError(f"node {node[s]}: the upper arm must be the upper k-means cluster")
        lo, hi = float(x[:kk].mean()), float(x[kk:].mean())           # cluster means in RAW units
        pos = x[kk:][x[kk:] > 0]                                       # geometric mean needs x > 0
        geo = float(np.exp(np.log(pos).mean())) if pos.size else np.nan
        cut = float(sc * np.sinh(cut_t)) if transform != "none" else cut_t
        u_r, u_s = int((up & y).sum()), int((up & ~y).sum())
        l_r, l_s = int((~up & y).sum()), int((~up & ~y).sum())
        rows.append((node[s], x.size, lo, hi, geo, cut, u_r + u_s, l_r + l_s, u_r, u_s, l_r, l_s, sc))
    t = pd.DataFrame(rows, columns=["node_id", "n_carriers", "low_mean", "high_mean", "high_geomean", "cut",
                                    "n_upper", "n_lower", "upper_R", "upper_S", "lower_R", "lower_S", "asinh_scale"])
    return t, no_split


def fisher_upper_arm_greater(t: pd.DataFrame) -> np.ndarray:
    """One-sided Fisher p for R enriched in the upper arm, vectorised.

    Parameters
    ----------
    t : pandas.DataFrame
        The divided-node table.

    Returns
    -------
    numpy.ndarray
        For the table ``[[upper_R, upper_S], [lower_R, lower_S]]``, scipy's
        ``fisher_exact(alternative="greater")`` returns
        ``hypergeom.cdf(upper_S, n_carriers, n_upper, upper_S + lower_S)``; this is that call.
    """
    return hypergeom.cdf(t.upper_S, t.n_carriers, t.n_upper, t.upper_S + t.lower_S)


def mantel_haenszel_by_stratum(up: np.ndarray, is_r: np.ndarray, stratum: np.ndarray) -> tuple[float, float, int]:
    """Common odds ratio for (upper arm x R/S) stratified by `stratum`, and its CMH p.

    A **diagnostic**, never a selector: it says whether a division separates R from S *within*
    lineage or merely tracks it. With per-stratum cells a = upper & R, b = upper & S,
    c = lower & R, d = lower & S and n their sum, ``OR_MH = sum(a d / n) / sum(b c / n)`` over the
    strata where all four margins are non-zero - a stratum holding only one arm, or only one class,
    carries no information and contributes to neither sum. The p is the Cochran-Mantel-Haenszel
    chi-square with continuity correction on 1 df.

    ⚠ It sees only the informative strata, so ``n_informative_strata`` has to be read beside it: a
    small-stratum result is not a null. It is not corrected for multiplicity.

    Parameters
    ----------
    up : numpy.ndarray
        True where the carrier is in the upper arm.
    is_r : numpy.ndarray
        True where the carrier is resistant.
    stratum : numpy.ndarray
        The stratifying label, one per carrier.

    Returns
    -------
    tuple of (float, float, int)
        ``OR_MH``, the CMH p, and the number of informative strata. Both floats are NaN when no
        stratum is informative.
    """
    num = den = a_sum = e_sum = v_sum = 0.0
    n_strata = 0
    for lab in pd.unique(stratum):
        m = stratum == lab
        a, b = int((m & up & is_r).sum()), int((m & up & ~is_r).sum())
        c, d = int((m & ~up & is_r).sum()), int((m & ~up & ~is_r).sum())
        n = a + b + c + d
        if 0 in (a + b, c + d, a + c, b + d):
            continue
        n_strata += 1
        num += a * d / n
        den += b * c / n
        a_sum += a
        e_sum += (a + b) * (a + c) / n
        v_sum += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
    or_mh = num / den if den > 0 else np.nan
    p = float(chi2.sf((abs(a_sum - e_sum) - 0.5) ** 2 / v_sum, 1)) if v_sum > 0 else np.nan
    return or_mh, p, n_strata


def add_stratum_columns(t: pd.DataFrame, df: pd.DataFrame, stratum_column: str,
                        which: np.ndarray) -> pd.DataFrame:
    """Add the within-stratum odds ratio, its CMH p and the informative-stratum count.

    Arm membership is rebuilt from the reported ``cut`` (``attr > cut``) rather than carried out of
    :func:`divide_nodes`, so it is **checked** against the table's own 2x2 and raises on any
    disagreement - a carrier sitting exactly on the cut after the raw round-trip would be silent
    otherwise.

    Parameters
    ----------
    t : pandas.DataFrame
        The node table, one row per divided node.
    df : pandas.DataFrame
        The per-(genome, node) frame, carrying ``stratum_column``.
    stratum_column : str
        The stratifying column, constant within ``Sample``.
    which : numpy.ndarray
        True for the rows of ``t`` to compute; the rest stay NaN.

    Returns
    -------
    pandas.DataFrame
        ``t`` with :data:`STRATUM_COLUMNS` appended.
    """
    t = t.copy()
    for c in STRATUM_COLUMNS:
        t[c] = np.nan
    cut = dict(zip(t.node_id, t.cut, strict=True))
    want = set(t.node_id.to_numpy()[which])
    d = df[df.node_id.isin(want)]
    for node, g in d.groupby("node_id", sort=False):
        up = g.attr.to_numpy(dtype=float) > cut[node]
        is_r = g.label.to_numpy() == 1
        i = int(np.flatnonzero(t.node_id.to_numpy() == node)[0])
        got = (int((up & is_r).sum()), int((up & ~is_r).sum()),
               int((~up & is_r).sum()), int((~up & ~is_r).sum()))
        want_2x2 = tuple(int(t[c].iat[i]) for c in ("upper_R", "upper_S", "lower_R", "lower_S"))
        if got != want_2x2:
            raise AssertionError(f"node {node}: arms rebuilt from the cut are {got}, table says {want_2x2}")
        t.loc[t.index[i], STRATUM_COLUMNS] = mantel_haenszel_by_stratum(
            up, is_r, g[stratum_column].to_numpy())
    return t


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns
    -------
    argparse.ArgumentParser
        The parser. Every threshold defaults to the config module; ``None`` means "compute it".
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--per-genome-node", required=True, type=Path)
    ap.add_argument("--drug", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--arm-floor", type=int, default=None,
                    help="Genomes each arm needs. Default: computed from the cohort, its resistant fraction "
                         "and the node universe (attribution_config.min_arm_for_significance).")
    ap.add_argument("--min-carriers", type=int, default=None,
                    help="Carrier pre-filter. Default: twice the arm floor, which is the necessary condition "
                         "for both arms to reach it.")
    ap.add_argument("--effect-size", choices=sorted(EFFECT_SIZE_COLUMN), default=EFFECT_SIZE_STATISTIC,
                    help="Upper-arm statistic the floor is applied to. 'geomean' is v0.5; 'mean' is v0.4.")
    ap.add_argument("--floor-percentile", type=float, default=EFFECT_SIZE_FLOOR_PERCENTILE,
                    help="Effect-size floor, as a percentile of that statistic over the family. "
                         "0 disables it. '--effect-size mean --floor-percentile 95' is v0.4.")
    ap.add_argument("--stratum-column", default=None,
                    help="A column of the input parquet, constant within Sample (e.g. ST or a cluster "
                         "label). Adds the Mantel-Haenszel OR of (arm x R/S) within it, and its CMH p, "
                         "for every node in the family. A DIAGNOSTIC: no gate depends on it.")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--transform", choices=["none", "asinh"], default=DIVISION_TRANSFORM,
                    help="Scale the carrier scores are clustered on; 'none' is v0.3 as published.")
    ap.add_argument("--asinh-scale", default=DIVISION_TRANSFORM_SCALE,
                    help="'global-median', 'node-median', or a positive number.")
    return ap


def main(argv: list[str] | None = None) -> int:
    """Run the screen.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; ``None`` reads ``sys.argv``.

    Returns
    -------
    int
        0 on success.
    """
    a = build_parser().parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    log = (a.out_dir / "variant_group_screen.log").open("w")

    def say(s: str = "") -> None:
        print(s)
        log.write(s + "\n")

    cols = ["Sample", "node_id", "attr", "label"] + ([a.stratum_column] if a.stratum_column else [])
    df = pd.read_parquet(a.per_genome_node, columns=cols)
    if df.duplicated(["node_id", "Sample"]).any():
        raise ValueError(f"{a.per_genome_node}: one row per (genome, node) expected")
    if a.stratum_column and df.groupby("Sample")[a.stratum_column].nunique(dropna=False).max() > 1:
        raise ValueError(f"{a.per_genome_node}: {a.stratum_column!r} must be constant within Sample")
    lab = df.groupby("Sample").label.agg(["min", "max"])
    if not (lab["min"] == lab["max"]).all():
        raise ValueError(f"{a.per_genome_node}: each Sample must carry exactly one label")
    n_cohort, n_r = len(lab), int((lab["max"] == 1).sum())
    n_nodes = int(df.node_id.nunique())
    say(f"{a.drug}: {a.per_genome_node}")
    say(f"  cohort {n_cohort:,} genomes ({n_r} R, {n_cohort - n_r} S) | {len(df):,} (genome, node) rows | "
        f"{n_nodes:,} nodes carried")

    # step i - the two floors, computed unless pinned
    if a.arm_floor is None:
        arm_floor = min_arm_for_significance(n_cohort, n_r, n_tests=n_nodes, alpha=a.alpha)
        if arm_floor is None:
            raise ValueError(f"{a.drug}: no arm size can reach alpha/{n_nodes} in this cohort "
                             f"({n_r} R of {n_cohort}); the screen cannot discover anything")
        say(f"  arm floor (computed): {arm_floor} genomes - the smallest all-resistant arm whose one-sided "
            f"Fisher p reaches {a.alpha:g}/{n_nodes:,} = {a.alpha / n_nodes:.3g}")
    else:
        arm_floor = a.arm_floor
        say(f"  arm floor (pinned): {arm_floor} genomes")
    min_carriers = a.min_carriers if a.min_carriers is not None else min_carriers_to_analyse(arm_floor)
    say(f"  carrier pre-filter: {min_carriers} "
        + ("(2 x the arm floor)" if a.min_carriers is None else "(pinned)"))

    # steps ii-iii
    scale_mode = a.asinh_scale
    if a.transform != "none" and scale_mode == "global-median":
        nz = df.attr.to_numpy(dtype=float)
        scale_mode = repr(float(np.median(np.abs(nz[nz != 0]))))
    t, no_split = divide_nodes(df, min_carriers, a.transform, scale_mode)
    say(f"  division on: {a.transform}" + (f" (scale {a.asinh_scale} = {scale_mode})"
                                           if a.transform != "none" else ""))
    say(f"  nodes divided: {len(t):,} | not divided, every carrier has the same value: {no_split}")
    if t.empty:
        raise ValueError(f"{a.drug}: no node has {min_carriers} carriers; nothing to test")

    # step iv - the family, then the test inside it
    t["p"] = fisher_upper_arm_greater(t)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(t), size=min(500, len(t)), replace=False):
        u_r, u_s, l_r, l_s = (int(t[c].iat[i]) for c in ("upper_R", "upper_S", "lower_R", "lower_S"))
        q = fisher_exact([[u_r, u_s], [l_r, l_s]], alternative="greater").pvalue
        if q != t.p.iat[i]:
            raise AssertionError(f"node {t.node_id.iat[i]}: vectorised p {t.p.iat[i]} != fisher_exact {q}")
    t["in_family_D"] = (t.n_upper >= arm_floor) & (t.n_lower >= arm_floor)
    fam = t.in_family_D.to_numpy()
    t["padj"] = np.nan
    if fam.any():
        t.loc[fam, "padj"] = false_discovery_control(t.p.to_numpy()[fam], method="bh")
    sig = t.padj < a.alpha
    say(f"  family (both arms >= {arm_floor}): {int(fam.sum()):,} nodes, "
        f"{int(len(t) - fam.sum()):,} divided but un-passable and so not corrected over")
    say(f"  BH over the family: {int(sig.sum()):,} with adjusted p < {a.alpha:g}"
        + (f"; largest raw p that passes {t.p[sig].max():.2e}" if sig.any() else ""))

    # step v - the effect-size floor
    es = EFFECT_SIZE_COLUMN[a.effect_size]
    v = t[es].to_numpy(dtype=float)
    ok = fam & np.isfinite(v)                       # a geometric mean is NaN on an all-negative arm
    floor = float(np.percentile(v[ok], a.floor_percentile)) if ok.any() else float("nan")
    above = ok & (v > floor)
    t["hit"] = above & sig.to_numpy()
    if ok.any():
        say(f"  upper-arm {a.effect_size} over the family ({int(ok.sum()):,} of {int(fam.sum()):,} defined): "
            + " | ".join(f"p{q:g} {np.percentile(v[ok], q):.4g}" for q in (50, 90, 95, 97.5, 99)))
    say(f"  effect-size floor = p{a.floor_percentile:g} of {es} = {floor:.4g} | above it {int(above.sum())} | "
        f"HITS {int(t.hit.sum())}")

    # the lineage diagnostic, over the family only - never a gate
    if a.stratum_column:
        t = add_stratum_columns(t, df, a.stratum_column, fam)
        say(f"  Mantel-Haenszel within {a.stratum_column}: computed for {int(fam.sum()):,} family nodes "
            f"(a diagnostic; no gate depends on it)")

    largest_passing_p = float(t.p[sig].max()) if sig.any() else None
    floor_upper_mean_v04 = float(np.percentile(t.high_mean[fam], a.floor_percentile)) if fam.any() else None
    n_divided, n_hits = len(t), int(t.hit.sum())

    t["pct_carriers"] = 100 * t.n_carriers / n_cohort
    t["pctR_upper"], t["pctR_lower"] = 100 * t.upper_R / t.n_upper, 100 * t.lower_R / t.n_lower
    out_cols = COLUMNS + (STRATUM_COLUMNS if a.stratum_column else [])
    t = t[out_cols].sort_values("p", kind="mergesort").reset_index(drop=True)
    t.to_csv(a.out_dir / f"{a.drug}_node_variant_group_test.csv", index=False)

    h = t[t.hit].sort_values("p", kind="mergesort")
    say("\n  hits, by Fisher p - the evidence orders them; the effect size says how hard the model leans:")
    say(h[["node_id", "n_carriers", "pctR_upper", "pctR_lower", es, "upper_R", "upper_S", "lower_R", "lower_S",
           "p", "padj"] + (STRATUM_COLUMNS if a.stratum_column else [])].to_string(index=False))
    summary = {
        "drug": a.drug, "input": str(a.per_genome_node), "n_genomes": n_cohort, "n_R": n_r, "n_S": n_cohort - n_r,
        "n_nodes_carried": n_nodes, "arm_floor": int(arm_floor), "arm_floor_pinned": a.arm_floor is not None,
        "min_carriers": int(min_carriers), "min_carriers_pinned": a.min_carriers is not None,
        "transform": a.transform, "asinh_scale": a.asinh_scale, "asinh_scale_resolved": scale_mode,
        "effect_size": a.effect_size, "effect_size_column": es,
        "floor_percentile": a.floor_percentile, "alpha": a.alpha,
        "stratum_column": a.stratum_column,
        "n_nodes_divided": n_divided, "n_no_split": no_split, "n_family": int(fam.sum()),
        "n_significant": int(sig.sum()), "bh_largest_passing_p": largest_passing_p,
        "effect_size_floor": floor, "n_above_floor": int(above.sum()), "n_hits": n_hits,
        # kept under its v0.4 name and meaning - p<floor_percentile> of high_mean - for older readers
        "floor_upper_mean": floor_upper_mean_v04,
    }
    (a.out_dir / f"{a.drug}_variant_group_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    say(f"\n  wrote {a.drug}_node_variant_group_test.csv, {a.drug}_variant_group_summary.json")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
