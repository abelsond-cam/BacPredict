r"""Slide versions of the sampling-bias figures: one drug, large, for a projector.

The report's figures carry four drugs in four panels, which does not read beyond the front row of a room.
These are the same figures for **one** drug at slide size, plus a ladder of what each shortcut scores. They
reuse the collation of :mod:`bacpredict.apps.pa.plot_st_size_vs_resistance` and
:mod:`bacpredict.apps.pa.plot_st_resistance_change`, so a point here is the same point the report draws;
only the layout differs. Nothing is recomputed from a split table.

Three figures are written:

``slide_st_landscape_<drug>.png``
    ST size against resistance rate, **before and after thinning side by side** on shared axes.
``slide_st_change_<drug>.png``
    The change in each ST's rate against its rate before thinning — the shrinkage, read off the fit's slope.
``slide_auroc_ladder_<drug>.png``
    What each shortcut scores on the held-out genomes, as constraints are added, against the model.

Example
-------
::

    python -m bacpredict.apps.pa.plot_sampling_bias_slides \
        --by-st $AMR/processed/psa_sampling_bias/composition/by_st.csv \
        --lookups $AMR/processed/psa_sampling_bias/lookups/all_lookup_summary.csv \
        --readout $AMR/processed/thinned_random_holdout/psaonly/readout_binary.csv \
        --drug ciprofloxacin --out-dir src/bacpredict/visualisations/pa/sampling_and_bias
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bacpredict.apps.pa.plot_st_resistance_change import _sizes, build_changes, summarise
from bacpredict.apps.pa.plot_st_size_vs_resistance import (
    BLUE,
    GRID,
    INK,
    INK_SOFT,
    ORANGE,
    SURFACE,
    collate_st_points,
    name_the_big_sts,
    pool_splits,
)

#: The cells and splits each side of the comparison is drawn from — the report's Figures 1 and 2.
BEFORE = ("i/tier1", ["train", "validate", "holdout"])
AFTER = ("i/tier3", ["train", "validate", "holdout_thinned"])

#: Type sizes. A slide is read at distance, so nothing below 11 pt carries information that matters.
BIG, MID, SMALL = 17.0, 13.5, 11.5


def _frame(ax, surface: str = SURFACE) -> None:
    """The house frame: no top or right spine, a recessive grid, axis ink that does not compete."""
    ax.set_facecolor(surface)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SOFT)
    ax.tick_params(colors=INK_SOFT, labelsize=MID)


def landscape(by_st: pd.DataFrame, drug: str, *, min_samples: int, label_top: int, out_png: Path) -> None:
    """ST size against resistance rate for one drug, before and after thinning, on shared axes."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    sides = []
    for title, (cell, splits) in (("before thinning", BEFORE), ("after thinning", AFTER)):
        rows = pool_splits(by_st, cell, drug, splits)
        pts = collate_st_points(rows, min_samples=min_samples)
        n, n_r = int(rows["n_scoreable"].sum()), int(rows["n_R"].sum())
        sides.append((title, pts, 100.0 * n_r / n, n))

    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.4), sharex=True, sharey=True, facecolor=SURFACE)
    biggest = max(int(p["n_scoreable"].max()) for _, p, _, _ in sides)
    xlim = (min_samples * 0.65, biggest * 1.9)
    ticks = [t for t in (10, 30, 100, 300, 1000, 3000) if xlim[0] <= t <= xlim[1]]
    panels = []
    for ax, (title, pts, pooled_pct, _n) in zip(axes, sides, strict=True):
        sts = pts[pts["kind"] == "st"]
        other = pts[pts["kind"] == "other"].iloc[0]
        _frame(ax)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(-4, 104)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        ax.axhline(pooled_pct, color=INK_SOFT, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)
        ref = ax.text(xlim[1], pooled_pct + 2.0, f"all genomes shown: {pooled_pct:.1f} %R",
                      ha="right", va="bottom", fontsize=SMALL, color=INK_SOFT)  # fmt: skip
        ax.scatter(sts["n_scoreable"], sts["pct_R"], s=90, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=3)
        ax.scatter([other["n_scoreable"]], [other["pct_R"]], s=230, color=ORANGE, edgecolor=SURFACE,
                   linewidth=1.6, zorder=4)  # fmt: skip
        note = ax.annotate(f"every other ST\n{int(other['n_sts_pooled'])} STs, {int(other['n_scoreable']):,} genomes\n"
                           f"{other['pct_R']:.1f} %R",
                           (other["n_scoreable"], other["pct_R"]), xytext=(0, -18), textcoords="offset points",
                           ha="center", va="top", fontsize=SMALL, color=INK)  # fmt: skip
        ax.set_title(f"{title}  ·  {len(sts)} STs above {min_samples} genomes",
                     loc="left", fontsize=MID + 1.5, color=INK, fontweight="bold", pad=10)  # fmt: skip
        ax.set_xlabel("genomes in the ST", fontsize=MID, color=INK)
        panels.append((ax, sts, [ref, note]))
    axes[0].set_ylabel("resistant, %", fontsize=MID, color=INK)
    # The same STs are named in both panels, chosen on the "before" side: a reader following one ST across
    # the pair needs it labelled on both, and nlargest applied per panel would not give the same three.
    named = set(panels[0][1].nlargest(label_top, "n_scoreable")["st_key"])

    fig.suptitle(f"PsA {drug}: what k 6 thinning does to the ST landscape",
                 x=0.011, y=0.985, ha="left", fontsize=BIG, color=INK, fontweight="bold")  # fmt: skip
    fig.text(0.011, 0.928, "each blue point is one ST · every labelled genome of train, validate and test",
             ha="left", va="top", fontsize=MID, color=INK_SOFT)  # fmt: skip
    fig.tight_layout(rect=(0, 0.0, 1, 0.885))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, sts, fixed in panels:
        keep = sts[sts["st_key"].isin(named)]
        name_the_big_sts(ax, fig, keep, [t.get_window_extent(renderer) for t in fixed], label_top=len(keep))
    fig.savefig(out_png, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def change(
    changes: pd.DataFrame,
    drug: str,
    *,
    label_top: int,
    out_png: Path,
    show_title: bool = True,
    surface: str = SURFACE,
) -> dict:
    """One drug's change in ST resistance rate against its rate before thinning, large.

    ``show_title=False`` leaves the figure without its own heading, for a slide whose heading is
    set in the deck rather than drawn into the picture. ``surface`` is the paper the figure is
    drawn on, so a deck can hand it its own background instead of white.
    """
    pts = changes[changes["drug"] == drug]
    sts = pts[(pts["kind"] == "st") & pts["change_pp"].notna()]
    s = summarise(pts)
    m, c = s["shrinkage"]

    fig, ax = plt.subplots(figsize=(11.0, 6.4), facecolor=surface)
    _frame(ax, surface)
    ax.set_xlim(-5, 114)  # room at the right for the name of an ST sitting at 100 %R
    ax.axhline(0.0, color=INK_SOFT, linewidth=1.1, zorder=1)
    sizes = _sizes(sts["n_before"], float(sts["n_before"].max()), lo=34.0, hi=320.0)
    ax.scatter(sts["pct_R_before"], sts["change_pp"], s=sizes, color=BLUE, edgecolor=surface,
               linewidth=1.1, zorder=3)  # fmt: skip
    xs = np.array([0.0, 100.0])
    ax.plot(xs, m * xs + c, color=INK, linewidth=2.4, zorder=4,
            label=f"slope {m:+.2f}: every ST pulled {abs(m) * 100:.0f} % of the way towards "
                  f"{s['fixed_point']:.0f} %R")  # fmt: skip
    ax.set_xlabel("the ST's resistance rate before thinning, %", fontsize=MID + 1, color=INK)
    ax.set_ylabel("change after thinning, percentage points", fontsize=MID + 1, color=INK)
    ax.legend(loc="lower left", frameon=False, fontsize=MID, labelcolor=INK)
    if show_title:
        fig.suptitle(f"PsA {drug}: thinning pulls every ST in towards an even split",
                     x=0.011, y=0.985, ha="left", fontsize=BIG, color=INK, fontweight="bold")  # fmt: skip
        fig.text(0.011, 0.925,
                 f"{s['n_st']} STs of more than 10 genomes · marker area is how many the ST held before · "
                 f"spread of ST rates {s['sd_before']:.1f} → {s['sd_after']:.1f}",
                 ha="left", va="top", fontsize=MID, color=INK_SOFT)  # fmt: skip
    else:
        ax.set_title(
            f"{s['n_st']} STs of more than 10 genomes · marker area is the ST's size before · "
            f"spread {s['sd_before']:.1f} → {s['sd_after']:.1f}",
            fontsize=MID, color=INK_SOFT, loc="left", pad=16,
        )  # fmt: skip
    fig.tight_layout(rect=(0, 0.0, 1, 0.878 if show_title else 1.0))
    fig.canvas.draw()
    name_the_big_sts(ax, fig, sts, [], label_top=label_top, x="pct_R_before", y="change_pp",
                     rank="n_before", sizes=sizes)  # fmt: skip
    fig.savefig(out_png, dpi=200, facecolor=surface)
    plt.close(fig)
    return s


#: The ladder: each row is (what the predictor saw, the artifact row it is read from, whether it is the model).
LADDER = (
    ("copy the nearest training genome\nunthinned train → the whole test set", "i_tier1_{d}", "nn", False),
    ("…scored only on test genomes that are\nthemselves one per cluster", "i_tier1_thintest_{d}", "nn", False),
    ("…and the training set thinned too", "i_tier3_thintest_{d}", "nn", False),
    ("…and having to reach across an ST", "i_tier3_thintest_{d}", "nn_diff_st", False),
    ("the ST number alone, no sequence\nboth sets thinned", "i_tier3_thintest_{d}", "st", False),
    ("the k 6 fine-tuned model\nboth sets thinned", None, None, True),
)


def ladder(lookups: pd.DataFrame, readout: pd.DataFrame, drug: str, *, out_png: Path) -> pd.DataFrame:
    """What each shortcut scores as constraints are added, against the model, on one AUROC axis."""
    rows = []
    for name, label, baseline, is_model in LADDER:
        if is_model:
            r = readout[(readout["drug"] == drug) & (readout["model"] == "k6") & (readout["scored_on"] == "k6")]
            auroc, n = float(r["auroc"].iloc[0]), int(r["n_samples"].iloc[0])
        else:
            sel = lookups[(lookups["label"] == label.format(d=drug)) & (lookups["baseline"] == baseline)]
            # `all_lookup_summary.csv` holds every cell twice: the lookups stage was run before and after
            # `n_holdout_before_subset` was added, and both runs appended. The two rows agree on every
            # metric, so take the distinct metrics and insist there is exactly one set of them.
            metrics = sel[["auroc", "auprc", "n_samples", "prevalence"]].drop_duplicates()
            if len(metrics) != 1:
                raise ValueError(f"{label.format(d=drug)}/{baseline}: {len(metrics)} distinct metric rows, expected 1")
            auroc, n = float(metrics["auroc"].iloc[0]), int(metrics["n_samples"].iloc[0])
        rows.append({"what": name, "auroc": auroc, "n": n, "is_model": is_model})
    out = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12.2, 6.2), facecolor=SURFACE)
    _frame(ax)
    ax.grid(True, axis="y", color=SURFACE, linewidth=0)
    y = np.arange(len(out))[::-1]
    for yi, r in zip(y, out.itertuples(), strict=True):
        colour = ORANGE if r.is_model else BLUE
        ax.plot([0.5, r.auroc], [yi, yi], color=colour, linewidth=3.4, solid_capstyle="round", zorder=2)
        ax.scatter([r.auroc], [yi], s=200, color=colour, edgecolor=SURFACE, linewidth=1.6, zorder=3)
        # A below-chance stem runs to the right of its marker and there is no room to its left before the
        # row's own name, so its number goes above it instead.
        if r.auroc >= 0.5:
            ax.text(r.auroc + 0.006, yi, f"{r.auroc:.3f}", va="center", ha="left",
                    fontsize=MID + 1, color=INK, fontweight="bold")  # fmt: skip
        else:
            ax.text(r.auroc, yi + 0.24, f"{r.auroc:.3f}", va="bottom", ha="center",
                    fontsize=MID + 1, color=INK, fontweight="bold")  # fmt: skip
    ax.axvline(0.5, color=INK_SOFT, linewidth=1.3, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.5, len(out) - 0.35, "chance", ha="center", va="bottom", fontsize=SMALL, color=INK_SOFT)
    ax.set_yticks(y)
    ax.set_yticklabels(out["what"], fontsize=MID, color=INK)
    ax.set_ylim(-0.7, len(out) - 0.25)
    ax.set_xlim(0.39, max(0.86, float(out["auroc"].max()) + 0.055))
    ax.set_xlabel("AUROC on the held-out genomes", fontsize=MID + 1, color=INK)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle(f"PsA {drug}: every shortcut is spent well below where the model sits",
                 x=0.011, y=0.985, ha="left", fontsize=BIG, color=INK, fontweight="bold")  # fmt: skip
    counts = " · ".join(f"{n:,}" for n in dict.fromkeys(out["n"]))
    fig.text(0.011, 0.925,
             "blue: what a lookup gets without learning anything · orange: the model trained on the thinned set\n"
             f"held-out genomes scored, row by row: {counts} — the rows are not all the same genomes",
             ha="left", va="top", fontsize=MID, color=INK_SOFT, linespacing=1.45)  # fmt: skip
    fig.tight_layout(rect=(0, 0.0, 1, 0.845))
    fig.savefig(out_png, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    """Write the three slide figures for one drug, and print what each one says."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--by-st", type=Path, required=True, help="by_st.csv from split_composition")
    ap.add_argument("--lookups", type=Path, required=True, help="all_lookup_summary.csv")
    ap.add_argument("--readout", type=Path, required=True, help="readout_binary.csv of the k 6 models")
    ap.add_argument("--drug", default="ciprofloxacin")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-samples", type=int, default=10, help="an ST is drawn alone above this many genomes")
    ap.add_argument("--label-top", type=int, default=3, help="name this many of the largest STs")
    args = ap.parse_args(argv)

    by_st = pd.read_csv(args.by_st)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    out = args.out_dir / f"slide_st_landscape_{args.drug}.png"
    landscape(by_st, args.drug, min_samples=args.min_samples, label_top=args.label_top, out_png=out)
    print(f"wrote {out}")

    changes = build_changes(by_st, BEFORE, AFTER, min_samples=args.min_samples)
    out = args.out_dir / f"slide_st_change_{args.drug}.png"
    s = change(changes, args.drug, label_top=args.label_top, out_png=out)
    print(f"wrote {out}")
    print(f"  {s['n_st']} STs  shrinkage {s['shrinkage'][0]:+.3f}  fixed point {s['fixed_point']:.1f} %R  "
          f"sd {s['sd_before']:.1f} → {s['sd_after']:.1f}  "
          f"extreme genomes {s['extreme_before'][2]:.1f} % → {s['extreme_after'][2]:.1f} %")  # fmt: skip

    out = args.out_dir / f"slide_auroc_ladder_{args.drug}.png"
    rungs = ladder(pd.read_csv(args.lookups), pd.read_csv(args.readout), args.drug, out_png=out)
    print(f"wrote {out}")
    for r in rungs.itertuples():
        print(f"  {r.auroc:.4f}  n {r.n:>5}  {r.what.replace(chr(10), ' / ')}")


if __name__ == "__main__":
    main()
