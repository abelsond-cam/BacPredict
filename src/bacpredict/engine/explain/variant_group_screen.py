r"""Call variant-group hits from per-genome attributions: the method of choice, v0.4.

One drug per call; nothing here is organism-specific. The argument and the known properties of the
method are in ``results/IG_attribution/ig_attribution_variant_group_method.md``. **Every threshold
comes from** :mod:`bacpredict.engine.explain.attribution_config` - read that module before changing
one, because each gate has a population and a unit and they are not interchangeable.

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
v.   Floor = the ``--floor-percentile`` percentile of the upper-cluster mean over the family.
     Hit = in the family, above that floor, and BH-adjusted p below alpha. **The effect-size floor
     is not settled** - see the config module - and every canonical determinant currently fails it.

Output (in ``--out-dir``)
-------------------------
``<drug>_node_variant_group_test.csv``   every node divided, with ``in_family_D`` and ``hit``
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
from scipy.stats import false_discovery_control, fisher_exact, hypergeom

from bacpredict.engine.explain.attribution_config import (
    ALPHA,
    DIVISION_TRANSFORM,
    DIVISION_TRANSFORM_SCALE,
    EFFECT_SIZE_FLOOR_PERCENTILE,
    min_arm_for_significance,
    min_carriers_to_analyse,
)

COLUMNS = ["node_id", "n_carriers", "pct_carriers", "low_mean", "high_mean", "cut", "n_upper", "n_lower",
           "upper_R", "upper_S", "lower_R", "lower_S", "pctR_upper", "pctR_lower", "p", "padj", "in_family_D", "hit",
           "asinh_scale"]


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
    transform.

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
        cut = float(sc * np.sinh(cut_t)) if transform != "none" else cut_t
        u_r, u_s = int((up & y).sum()), int((up & ~y).sum())
        l_r, l_s = int((~up & y).sum()), int((~up & ~y).sum())
        rows.append((node[s], x.size, lo, hi, cut, u_r + u_s, l_r + l_s, u_r, u_s, l_r, l_s, sc))
    t = pd.DataFrame(rows, columns=["node_id", "n_carriers", "low_mean", "high_mean", "cut", "n_upper", "n_lower",
                                    "upper_R", "upper_S", "lower_R", "lower_S", "asinh_scale"])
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
    ap.add_argument("--floor-percentile", type=float, default=EFFECT_SIZE_FLOOR_PERCENTILE,
                    help="Effect-size floor, as a percentile of the upper-cluster mean over the family. "
                         "NOT SETTLED - see attribution_config. 0 disables it.")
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

    df = pd.read_parquet(a.per_genome_node, columns=["Sample", "node_id", "attr", "label"])
    if df.duplicated(["node_id", "Sample"]).any():
        raise ValueError(f"{a.per_genome_node}: one row per (genome, node) expected")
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

    # step v - the effect-size floor (UNDECIDED)
    floor = float(np.percentile(t.high_mean[fam], a.floor_percentile)) if fam.any() else float("nan")
    above = fam & (t.high_mean.to_numpy() > floor)
    t["hit"] = above & sig.to_numpy()
    if fam.any():
        say("  upper-cluster mean over the family: " + " | ".join(
            f"p{q:g} {np.percentile(t.high_mean[fam], q):.4g}" for q in (50, 90, 95, 97.5, 99)))
    say(f"  effect-size floor = p{a.floor_percentile:g} = {floor:.4g} | above it {int(above.sum())} | "
        f"HITS {int(t.hit.sum())}   [the floor is NOT settled - see attribution_config]")

    t["pct_carriers"] = 100 * t.n_carriers / n_cohort
    t["pctR_upper"], t["pctR_lower"] = 100 * t.upper_R / t.n_upper, 100 * t.lower_R / t.n_lower
    t = t[COLUMNS].sort_values("p", kind="mergesort").reset_index(drop=True)
    t.to_csv(a.out_dir / f"{a.drug}_node_variant_group_test.csv", index=False)

    h = t[t.hit].sort_values("high_mean", ascending=False)
    say("\n  hits, by upper-cluster mean:")
    say(h[["node_id", "n_carriers", "high_mean", "low_mean", "cut", "upper_R", "upper_S", "lower_R", "lower_S",
           "p", "padj"]].to_string(index=False))
    summary = {
        "drug": a.drug, "input": str(a.per_genome_node), "n_genomes": n_cohort, "n_R": n_r, "n_S": n_cohort - n_r,
        "n_nodes_carried": n_nodes, "arm_floor": int(arm_floor), "arm_floor_pinned": a.arm_floor is not None,
        "min_carriers": int(min_carriers), "min_carriers_pinned": a.min_carriers is not None,
        "transform": a.transform, "asinh_scale": a.asinh_scale, "asinh_scale_resolved": scale_mode,
        "floor_percentile": a.floor_percentile, "alpha": a.alpha,
        "n_nodes_divided": len(t), "n_no_split": no_split, "n_family": int(fam.sum()),
        "n_significant": int(sig.sum()),
        "bh_largest_passing_p": float(t.p[sig].max()) if sig.any() else None,
        "floor_upper_mean": floor, "n_above_floor": int(above.sum()), "n_hits": int(t.hit.sum()),
    }
    (a.out_dir / f"{a.drug}_variant_group_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    say(f"\n  wrote {a.drug}_node_variant_group_test.csv, {a.drug}_variant_group_summary.json")
    log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
