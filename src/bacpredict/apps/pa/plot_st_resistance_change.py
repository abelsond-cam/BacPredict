r"""What k 6 thinning does to each PsA sequence type's resistance rate.

One panel per drug. Each blue point is one ST that held more than ``--min-samples`` labelled genomes
**before** thinning: its x is its resistance rate before thinning, its y is the change, after minus
before, in percentage points. Membership is fixed before thinning and tracked through, so the two
rates describe the same ST and the orange point — every ST too small to draw, pooled — is the same
set of STs on both sides. Genomes the MLST scheme could not type are not an ST and are excluded.

**The slope of that fit is the shrinkage.** ``change = m·before + c`` is the same statement as
``after = (1 + m)·before + c``, so an ST is pulled ``|m|`` of the way from where it sat towards the
fit's fixed point ``-c/m``. Plotting the change against the rate **before** is what makes that
reading possible; the Bland-Altman convention of using the mean of the two rates instead answers a
different question (do two interchangeable measurements agree?) and mixes the two values on the axis.
Here ``before`` is not a measurement of the same thing but the reference the thinning acted on — a
census of that ST, not a sample of it — and under a *random* subsample of the same per-ST sizes the
expected slope is exactly 0, whatever the sizes. ``--null-draws`` measures that by drawing the
subsample, so the claim is checked rather than asserted.

Reads ``by_st.csv`` as written by :mod:`bacpredict.engine.splits.split_composition` and nothing else.

Example
-------
::

    python -m bacpredict.apps.pa.plot_st_resistance_change \
        --by-st $AMR/processed/psa_sampling_bias/composition/by_st.csv \
        --before i/tier1 train,validate,holdout \
        --after i/tier3 train,validate,holdout_thinned \
        --out-dir src/bacpredict/visualisations/pa/sampling_and_bias
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bacpredict.apps.pa.plot_st_size_vs_resistance import (
    BLUE,
    DRUGS,
    GRID,
    INK,
    INK_SOFT,
    ORANGE,
    SURFACE,
    name_the_big_sts,
    pool_splits,
)

#: An ST at or beyond this far from an even split is near enough to a single call to be worth counting.
EXTREME_PCT = 90.0
#: A surface-coloured halo, so a reference label stays legible where it crosses the cloud.
_HALO = {"facecolor": SURFACE, "edgecolor": "none", "alpha": 0.82, "pad": 1.6}


def _halo(surface: str) -> dict:
    """The knockout box behind a label, on whatever paper the figure is drawn on."""
    return dict(_HALO, facecolor=surface)


CHANGE_COLUMNS = [
    "drug", "kind", "st_key", "n_sts_pooled",
    "n_before", "n_R_before", "pct_R_before", "n_after", "n_R_after", "pct_R_after", "change_pp",
]  # fmt: skip
NULL_COLUMNS = [
    "drug", "statistic", "observed", "null_mean", "null_lo", "null_hi", "null_sd", "ratio", "draws",
]  # fmt: skip


def pair_one_drug(by_st: pd.DataFrame, drug: str, before: tuple[str, list[str]], after: tuple[str, list[str]],
                  *, min_samples: int) -> pd.DataFrame:  # fmt: skip
    """Pair each typed ST's rate before thinning with its rate after, over the splits each side names.

    An ST is drawn alone if it held more than ``min_samples`` labelled genomes **before**; every other
    typed ST is pooled into one ``kind == "other"`` row, the same STs on both sides. An ST that kept no
    labelled genome at all has no rate after thinning and is returned with ``pct_R_after`` as ``NaN``;
    the caller reports how many, rather than dropping them silently.
    """
    b = pool_splits(by_st, before[0], drug, before[1])
    a = pool_splits(by_st, after[0], drug, after[1])
    b, a = (f[~f["untyped"].astype(bool)].set_index("st_key") for f in (b, a))
    j = b.join(a, how="left", lsuffix="_b", rsuffix="_a")
    j[["n_scoreable_a", "n_R_a"]] = j[["n_scoreable_a", "n_R_a"]].fillna(0)
    j = j.rename(columns={"n_scoreable_b": "n_before", "n_R_b": "n_R_before",
                          "n_scoreable_a": "n_after", "n_R_a": "n_R_after"})  # fmt: skip
    big = j[j["n_before"] > min_samples].sort_values(["n_before", "n_after"], ascending=False).reset_index()
    big.insert(1, "kind", "st")
    big.insert(2, "n_sts_pooled", 1)
    small = j[j["n_before"] <= min_samples]
    pooled = pd.DataFrame([{
        "st_key": "other", "kind": "other", "n_sts_pooled": len(small),
        **{c: int(small[c].sum()) for c in ("n_before", "n_R_before", "n_after", "n_R_after")},
    }])  # fmt: skip
    out = pd.concat([big, pooled], ignore_index=True)
    for side in ("before", "after"):
        n = out["n_" + side].replace(0, np.nan)
        out["pct_R_" + side] = 100.0 * out["n_R_" + side] / n
    out["change_pp"] = out["pct_R_after"] - out["pct_R_before"]
    out.insert(0, "drug", drug)
    return out[CHANGE_COLUMNS]


def build_changes(by_st: pd.DataFrame, before: tuple[str, list[str]], after: tuple[str, list[str]],
                  *, min_samples: int) -> pd.DataFrame:  # fmt: skip
    """Every drug's paired rows, asserting no genome is lost or invented in the pooling."""
    parts = []
    for drug in DRUGS:
        pts = pair_one_drug(by_st, drug, before, after, min_samples=min_samples)
        for side, cell in (("before", before), ("after", after)):
            sel = pool_splits(by_st, cell[0], drug, cell[1])
            typed = int(sel.loc[~sel["untyped"].astype(bool), "n_scoreable"].sum())
            if int(pts["n_" + side].sum()) != typed:
                raise AssertionError(f"{drug} {side}: pairing holds {int(pts['n_' + side].sum())} of {typed}")
        parts.append(pts)
    return pd.concat(parts, ignore_index=True)


def _extreme(pct: np.ndarray, n: np.ndarray) -> tuple[int, int, float]:
    """STs at least ``EXTREME_PCT``:100-``EXTREME_PCT`` one way, the genomes in them, and their share."""
    hit = (pct >= EXTREME_PCT) | (pct <= 100 - EXTREME_PCT)
    return int(hit.sum()), int(n[hit].sum()), float(100.0 * n[hit].sum() / n.sum())


def summarise(pts: pd.DataFrame) -> dict:
    """The numbers written into one panel: the shrinkage the fit measures, and what it did to the extremes.

    ``shrinkage`` is the least-squares fit of the change on the rate **before** thinning, over the drawn
    STs, as ``(slope, intercept)``. Its slope is the fraction of the way each ST is pulled towards the
    fit's ``fixed_point``; 0 would be no movement, and under a random subsample of the same per-ST sizes
    its expectation is 0 however small the sizes (see :func:`subsample_null`). ``slope_after_on_before``
    is the same fit read the other way, ``1 + slope``, and is reported because it is the form the
    shrinkage is usually quoted in.
    """
    st = pts[(pts["kind"] == "st") & pts["change_pp"].notna()]
    m, c = (float(v) for v in np.polyfit(st["pct_R_before"], st["change_pp"], 1))
    return {
        "n_st": len(st),
        "n_lost": int((pts["kind"] == "st").sum()) - len(st),
        "bias": float(st["change_pp"].mean()),
        "sd": float(st["change_pp"].std(ddof=1)),
        "shrinkage": (m, c),
        "slope_after_on_before": 1.0 + m,
        "fixed_point": float(-c / m) if m else float("nan"),
        "sd_before": float(st["pct_R_before"].std(ddof=1)),
        "sd_after": float(st["pct_R_after"].std(ddof=1)),
        "extreme_before": _extreme(st["pct_R_before"].to_numpy(), st["n_before"].to_numpy()),
        "extreme_after": _extreme(st["pct_R_after"].to_numpy(), st["n_after"].to_numpy()),
    }


def subsample_null(pts: pd.DataFrame, *, draws: int, seed: int = 0) -> pd.DataFrame:
    """What a *random* subsample of the same per-ST sizes does to the panel's statistics.

    For each drawn ST, take its ``n_after`` genomes uniformly at random from the ``n_before`` it held,
    of which ``n_R_before`` were resistant — a hypergeometric draw, which is exactly a random subsample
    of that ST and needs no genome-level data. Thinning keeps the same number of genomes per ST; the
    only thing it does differently is *choose* them, so this isolates that choice.

    Each draw's statistics are recomputed over the same STs the panel draws, so the null and the
    observed value are the same arithmetic on different genomes.
    """
    st = pts[(pts["kind"] == "st") & pts["change_pp"].notna()]
    before, n_b, n_R, n_a = (st[c].to_numpy(dtype=float) for c in ("pct_R_before", "n_before", "n_R_before", "n_after"))
    rng = np.random.default_rng(seed)
    kept_R = rng.hypergeometric(n_R.astype(int), (n_b - n_R).astype(int), n_a.astype(int), size=(draws, len(st)))
    after = 100.0 * kept_R / n_a
    change = after - before
    xc = before - before.mean()
    slope = (change - change.mean(axis=1, keepdims=True)) @ xc / (xc @ xc)
    rows = [
        ("shrinkage slope", float(np.polyfit(before, st["change_pp"].to_numpy(), 1)[0]), slope),
        ("sd of ST %R after", float(st["pct_R_after"].std(ddof=1)), after.std(axis=1, ddof=1)),
        ("extreme-ST genome share after, %", _extreme(st["pct_R_after"].to_numpy(), n_a)[2],
         np.array([_extreme(a, n_a)[2] for a in after])),
    ]  # fmt: skip
    out = []
    for name, obs, d in rows:
        mean, sd = float(d.mean()), float(d.std(ddof=1))
        out.append({
            "drug": pts["drug"].iloc[0], "statistic": name, "observed": obs, "null_mean": mean,
            "null_lo": float(np.percentile(d, 2.5)), "null_hi": float(np.percentile(d, 97.5)), "null_sd": sd,
            # A ratio to an expectation this noise could have produced says nothing, so it is not written.
            "ratio": obs / mean if abs(mean) > sd else float("nan"), "draws": draws,
        })  # fmt: skip
    return pd.DataFrame(out)[NULL_COLUMNS]


def build_null(changes: pd.DataFrame, *, draws: int, seed: int = 0) -> pd.DataFrame:
    """The subsample null for every drug, one block each."""
    return pd.concat(
        [subsample_null(changes[changes["drug"] == d], draws=draws, seed=seed + i) for i, d in enumerate(DRUGS)],
        ignore_index=True,
    )


def _sizes(n: pd.Series, n_max: float, *, lo: float = 16.0, hi: float = 150.0) -> np.ndarray:
    """Marker areas on a log scale of genomes before thinning, shared by every panel."""
    f = np.log10(np.clip(n.to_numpy(dtype=float), 1.0, None)) / np.log10(max(n_max, 10.0))
    return lo + (hi - lo) * np.clip(f, 0.0, 1.0) ** 2


def draw_figure(changes: pd.DataFrame, *, title: str, subtitle: str, min_samples: int, label_top: int,
                out_png: Path, surface: str = SURFACE) -> dict[str, dict]:  # fmt: skip
    """Draw the four panels of change against rate-before, and return the summary written into them.

    ``surface`` is the paper the figure is drawn on, so a deck can hand it its own background.
    """
    halo = _halo(surface)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.6), sharex=True, sharey=True, facecolor=surface)
    span = float(np.nanmax(np.abs(changes["change_pp"]))) * 1.12
    n_max = float(changes["n_before"].max())
    panels, stats = [], {}
    for ax, drug in zip(axes.flat, DRUGS, strict=True):
        sub = changes[changes["drug"] == drug]
        st = sub[(sub["kind"] == "st") & sub["change_pp"].notna()]
        other = sub[sub["kind"] == "other"].iloc[0]
        s = summarise(sub)
        stats[drug] = s

        ax.set_facecolor(surface)
        ax.set_xlim(-3, 107)
        ax.set_ylim(-span, span)
        ax.grid(True, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_SOFT)
        ax.tick_params(colors=INK_SOFT, labelsize=9)

        for x0, x1 in ((-3, 100 - EXTREME_PCT), (EXTREME_PCT, 107)):
            ax.axvspan(x0, x1, color=GRID, alpha=0.55, zorder=0)
        ax.axhline(0, color=INK_SOFT, linewidth=1.0, zorder=1)
        ax.axhline(s["bias"], color=INK_SOFT, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        bias = ax.text(106, s["bias"] + span * 0.02, f"mean {s['bias']:+.1f} pp", ha="right", va="bottom",
                       fontsize=8, color=INK_SOFT, bbox=halo, zorder=5)  # fmt: skip
        m, c = s["shrinkage"]
        xs = np.array([0.0, 100.0])
        ax.plot(xs, m * xs + c, color=INK, linewidth=1.6, zorder=2)
        tilt = ax.text(1, m + c + span * 0.05, f"slope {m:+.2f}: pulled {abs(m) * 100:.0f} % of the way "
                       f"towards {s['fixed_point']:.0f} %R", ha="left", va="bottom", fontsize=8, color=INK,
                       bbox=halo, zorder=5)  # fmt: skip

        ax.scatter(st["pct_R_before"], st["change_pp"], s=_sizes(st["n_before"], n_max), color=BLUE,
                   edgecolor=surface, linewidth=0.9, zorder=3)  # fmt: skip
        ax.scatter([other["pct_R_before"]], [other["change_pp"]], s=_sizes(pd.Series([other["n_before"]]), n_max),
                   color=ORANGE, edgecolor=surface, linewidth=1.2, zorder=4)  # fmt: skip
        note = ax.text(
            -1, -span * 0.955,
            f"other STs (orange): {int(other['n_sts_pooled'])} STs, {int(other['n_before']):,} genomes, "
            f"{other['pct_R_before']:.1f} → {other['pct_R_after']:.1f} %R",
            ha="left", va="bottom", fontsize=8, color=INK_SOFT,
        )  # fmt: skip

        ax.set_title(drug, loc="left", fontsize=11.5, color=INK, fontweight="bold", pad=8)
        ax.set_title(
            f"{s['n_st']} STs above {min_samples} genomes before\n"
            f"genomes in an ST at least {EXTREME_PCT:.0f}:{100 - EXTREME_PCT:.0f} one way: "
            f"{s['extreme_before'][2]:.1f} % → {s['extreme_after'][2]:.1f} %",
            loc="right", fontsize=8, color=INK_SOFT, pad=6,
        )  # fmt: skip
        panels.append((ax, st, [bias, note, tilt]))

    for ax in axes[1]:
        ax.set_xlabel("the ST's resistance rate before thinning, %", fontsize=9.5, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("change in the ST's resistance rate,\nafter − before, percentage points",
                      fontsize=9.5, color=INK)  # fmt: skip
    fig.suptitle(title, x=0.012, y=0.988, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.012, 0.959, subtitle, ha="left", fontsize=9.5, color=INK_SOFT)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=BLUE,
                   label=f"an ST with more than {min_samples} genomes before thinning (area: how many)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=9, color=ORANGE,
                   label="every other ST, pooled into one point"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.0))  # fmt: skip
    fig.text(
        0.5, 0.047,
        "black line: least-squares fit of the change on the rate before thinning — its slope is the "
        "shrinkage · dashed: mean change · shaded: an ST at least 90:10 one way",
        ha="center", fontsize=8.5, color=INK_SOFT,
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.075, 1, 0.945))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, st, fixed in panels:
        name_the_big_sts(ax, fig, st, [t.get_window_extent(renderer) for t in fixed], label_top=label_top,
                         x="pct_R_before", y="change_pp", rank="n_before",
                         sizes=_sizes(st["n_before"], n_max))  # fmt: skip
    fig.savefig(out_png, dpi=200, facecolor=surface)
    plt.close(fig)
    return stats


def main(argv: list[str] | None = None) -> None:
    """Write the change figure, the CSV of exactly the points drawn, and the subsample null."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--by-st", type=Path, required=True, help="by_st.csv from split_composition")
    ap.add_argument("--before", nargs=2, metavar=("CELL", "SPLITS"), required=True)
    ap.add_argument("--after", nargs=2, metavar=("CELL", "SPLITS"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-samples", type=int, default=10, help="an ST is drawn alone above this many genomes")
    ap.add_argument("--label-top", type=int, default=3, help="name this many of the largest STs in each panel")
    ap.add_argument("--null-draws", type=int, default=2000, help="random subsamples of the same per-ST sizes")
    ap.add_argument("--null-seed", type=int, default=0)
    args = ap.parse_args(argv)

    before = (args.before[0], args.before[1].split(","))
    after = (args.after[0], args.after[1].split(","))
    changes = build_changes(pd.read_csv(args.by_st), before, after, min_samples=args.min_samples)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.out_dir / "st_resistance_change_points.csv"
    changes.round({"pct_R_before": 4, "pct_R_after": 4, "change_pp": 4}).to_csv(out_csv, index=False)
    out_png = args.out_dir / "st_resistance_change_3.png"
    stats = draw_figure(
        changes, title="PsA: what k 6 thinning does to each ST's resistance rate",
        subtitle="every labelled genome of train + validate + test, the test set thinned on the same clusters",
        min_samples=args.min_samples, label_top=args.label_top, out_png=out_png,
    )  # fmt: skip
    print(f"wrote {out_csv}")
    print(f"wrote {out_png}")
    for drug, s in stats.items():
        print(f"  {drug:15} {s['n_st']:>3} STs  shrinkage {s['shrinkage'][0]:+.3f} "
              f"(after-on-before {s['slope_after_on_before']:.3f}, fixed point {s['fixed_point']:.1f} %R)  "
              f"mean {s['bias']:+.2f} pp  sd of ST %R {s['sd_before']:.1f} → {s['sd_after']:.1f}  "
              f"extreme genomes {s['extreme_before'][2]:.1f} % → {s['extreme_after'][2]:.1f} % "
              f"({s['extreme_before'][0]}→{s['extreme_after'][0]} STs, "
              f"{s['extreme_before'][1]:,}→{s['extreme_after'][1]:,} genomes)")  # fmt: skip
    if args.null_draws:
        null = build_null(changes, draws=args.null_draws, seed=args.null_seed)
        out_null = args.out_dir / "st_resistance_change_null.csv"
        null.round(4).to_csv(out_null, index=False)
        print(f"wrote {out_null}")
        for _, r in null.iterrows():
            ratio = "" if pd.isna(r["ratio"]) else f"   ratio {r['ratio']:.3f}"
            print(f"  {r['drug']:15} {r['statistic']:<34} observed {r['observed']:+8.3f}   "
                  f"random subsample {r['null_mean']:+8.3f} [{r['null_lo']:+.3f}, {r['null_hi']:+.3f}]{ratio}")  # fmt: skip


if __name__ == "__main__":
    main()
