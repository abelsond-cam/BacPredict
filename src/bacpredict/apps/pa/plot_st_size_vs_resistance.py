r"""Scatter of PsA sequence-type size against resistance rate, one panel per drug.

Each blue point is one ST holding more than ``--min-samples`` genomes that carry a 0/1 label, over the
splits the cell names: its x is how many, its y is the percentage of them that are resistant. Every other ST is collated into **one**
orange point — x is the genomes of all those STs together, y is their pooled resistance rate — so that no
training genome is left out of the picture because its ST is small. Genomes the MLST scheme could not type
(``st_key`` ending ``:-``) are not an ST and are excluded; their count is printed in each panel.

It reads ``by_st.csv`` as written by :mod:`bacpredict.engine.splits.split_composition` and nothing else, so
the figure is a picture of that table. One figure is written per cell given, and one CSV of exactly the
points drawn.

Example
-------
::

    python -m bacpredict.apps.pa.plot_st_size_vs_resistance \
        --by-st $AMR/processed/psa_sampling_bias/composition/by_st.csv \
        --cell i/tier1 "before thinning" train,validate,holdout \
        --cell i/tier3 "after thinning" train,validate,holdout_thinned \
        --out-dir src/bacpredict/visualisations/pa/sampling_and_bias
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

DRUGS = ("ciprofloxacin", "ceftazidime", "meropenem", "tobramycin")
POINT_COLUMNS = ["cell", "drug", "kind", "st_key", "n_scoreable", "n_R", "pct_R", "n_sts_pooled"]

# Categorical slots 1 and 2 of the dataviz reference palette (light surface); two series, so both are
# validated all-pairs. Text never wears a series colour.
BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
INK_SOFT = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"


def collate_st_points(rows: pd.DataFrame, *, min_samples: int) -> pd.DataFrame:
    """Turn one drug's per-ST training rows into the points to draw.

    Parameters
    ----------
    rows
        One row per ``st_key``, with ``untyped``, ``n_scoreable`` and ``n_R`` — the ``by_st.csv`` rows of one
        cell and drug, already summed over whichever splits are being drawn.
    min_samples
        An ST is drawn on its own only if it holds **more than** this many scoreable genomes.

    Returns
    -------
    pandas.DataFrame
        One ``kind == "st"`` row per ST above the threshold, then **one** ``kind == "other"`` row pooling every
        typed ST at or below it (``n_sts_pooled`` says how many), then one ``kind == "untyped"`` row. The
        untyped row is not drawn; it is carried so the caller can say how many genomes were left out.
        ``pct_R`` is ``100 * n_R / n_scoreable`` and is ``NaN`` where ``n_scoreable`` is 0.
    """
    if rows["st_key"].duplicated().any():
        raise ValueError("more than one row per st_key: the rows are not one cell, drug and split")
    typed = rows[~rows["untyped"].astype(bool)]
    untyped = rows[rows["untyped"].astype(bool)]
    big = typed[typed["n_scoreable"] > min_samples].sort_values(["n_scoreable", "st_key"], ascending=[False, True])
    small = typed[typed["n_scoreable"] <= min_samples]

    def _row(kind: str, st_key: str, frame: pd.DataFrame, n_pooled: int) -> dict:
        n = int(frame["n_scoreable"].sum())
        n_r = int(frame["n_R"].sum())
        return {
            "kind": kind,
            "st_key": st_key,
            "n_scoreable": n,
            "n_R": n_r,
            "pct_R": 100.0 * n_r / n if n else float("nan"),
            "n_sts_pooled": n_pooled,
        }

    out = [_row("st", r.st_key, big[big["st_key"] == r.st_key], 1) for r in big.itertuples()]
    out.append(_row("other", "other", small, len(small)))
    out.append(_row("untyped", "untyped", untyped, len(untyped)))
    return pd.DataFrame(out, columns=[c for c in POINT_COLUMNS if c not in ("cell", "drug")])


def pool_splits(by_st: pd.DataFrame, cell: str, drug: str, splits: list[str]) -> pd.DataFrame:
    """One row per ``st_key`` for ``cell``/``drug``, summed over ``splits``.

    A split named here but absent from the table is an error, not an empty sum: it would otherwise read as a
    set of genomes that happens to be smaller.
    """
    sel = by_st[(by_st["cell"] == cell) & (by_st["drug"] == drug) & (by_st["split"].isin(splits))]
    missing = [s for s in splits if s not in set(sel["split"])]
    if missing:
        raise ValueError(f"cell {cell!r}, drug {drug!r}: no rows for split(s) {missing}")
    return sel.groupby(["st_key", "untyped"], as_index=False)[["n_scoreable", "n_R"]].sum()


def build_points(by_st: pd.DataFrame, cells: list[tuple[str, list[str]]], *, min_samples: int) -> pd.DataFrame:
    """Collate every (cell, drug) of ``by_st`` into the points to draw, asserting the rows are well-formed.

    ``cells`` is ``(cell, splits)`` pairs: the splits of that cell whose genomes are pooled into its figure.
    """
    parts = []
    for cell, splits in cells:
        for drug in DRUGS:
            sel = pool_splits(by_st, cell, drug, splits)
            pts = collate_st_points(sel, min_samples=min_samples)
            if int(pts["n_scoreable"].sum()) != int(sel["n_scoreable"].sum()):
                raise AssertionError(f"{cell} {drug}: collation lost genomes")
            pts.insert(0, "drug", drug)
            pts.insert(0, "cell", cell)
            parts.append(pts)
    return pd.concat(parts, ignore_index=True)[POINT_COLUMNS]


# Where a name may sit relative to its point: (dx, dy in points, horizontal alignment, vertical alignment).
_SPOTS = (
    (7, 0, "left", "center"),
    (-7, 0, "right", "center"),
    (0, 5, "center", "bottom"),
    (0, -5, "center", "top"),
    (5, 5, "left", "bottom"),
    (5, -5, "left", "top"),
    (-5, 5, "right", "bottom"),
    (-5, -5, "right", "top"),
    (16, 0, "left", "center"),
    (-16, 0, "right", "center"),
    (0, 15, "center", "bottom"),
    (0, -15, "center", "top"),
    (13, 11, "left", "bottom"),
    (13, -11, "left", "top"),
    (-13, 11, "right", "bottom"),
    (-13, -11, "right", "top"),
)
_MARKER_RADIUS_PX = 11.0  # a 46 pt^2 marker at 200 dpi, plus its ring


def _overlaps(box, others) -> bool:
    return any(box.overlaps(o) for o in others)


def name_the_big_sts(
    ax, fig, sts: pd.DataFrame, obstacles: list, *, label_top: int,
    x: str = "n_scoreable", y: str = "pct_R", rank: str = "n_scoreable", sizes=None,
) -> None:  # fmt: skip
    """Write ``ST <n>`` beside each of the ``label_top`` STs largest by ``rank``, clear of every mark and name.

    ``x`` and ``y`` name the columns the points are drawn at, so a figure with different axes can reuse this.
    ``sizes`` is the marker areas in points², one per row, where the figure scales them; left out, every
    marker is taken to be the fixed size this module's own figures draw.
    Each name tries the spots of ``_SPOTS`` in turn and keeps the first whose box touches no marker, no name
    already placed and no ``obstacles``; if none is clear it keeps the first spot rather than dropping the name.
    """
    import numpy as np
    from matplotlib.transforms import Bbox

    renderer = fig.canvas.get_renderer()
    pts_px = ax.transData.transform(sts[[x, y]].to_numpy(dtype=float))
    if sizes is None:
        radii = np.full(len(pts_px), _MARKER_RADIUS_PX)
    else:
        radii = np.sqrt(np.asarray(sizes, dtype=float) / np.pi) * fig.dpi / 72.0 + 2.0
    marker_boxes = [
        Bbox.from_extents(px - r, py - r, px + r, py + r) for (px, py), r in zip(pts_px, radii, strict=True)
    ]
    placed: list = []
    for r in sts.nlargest(label_top, rank).itertuples():
        text = "ST " + r.st_key.split(":")[-1]
        at = (getattr(r, x), getattr(r, y))
        chosen = None
        for dx, dy, ha, va in _SPOTS:
            ann = ax.annotate(text, at, xytext=(dx, dy), textcoords="offset points",
                              ha=ha, va=va, fontsize=8, color=INK_SOFT, zorder=5)  # fmt: skip
            box = ann.get_window_extent(renderer)
            if not _overlaps(box, marker_boxes + placed + obstacles):
                chosen = box
                break
            ann.remove()
        if chosen is None:
            dx, dy, ha, va = _SPOTS[0]
            ann = ax.annotate(text, at, xytext=(dx, dy), textcoords="offset points",
                              ha=ha, va=va, fontsize=8, color=INK_SOFT, zorder=5)  # fmt: skip
            chosen = ann.get_window_extent(renderer)
        placed.append(chosen)


def draw_figure(
    points: pd.DataFrame,
    totals: pd.DataFrame,
    *,
    cell: str,
    title: str,
    subtitle: str,
    min_samples: int,
    label_top: int,
    out_png: Path,
) -> None:
    """Draw one four-panel figure for ``cell``: a panel per drug, shared axes, blue STs and one orange Other."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.6), sharex=True, sharey=True, facecolor=SURFACE)
    xlim = (min_samples * 0.7, max(int(points["n_scoreable"].max()) * 1.6, 3000))
    ticks = [t for t in (10, 30, 100, 300, 1000, 3000) if xlim[0] <= t <= xlim[1]]
    panels = []
    for ax, drug in zip(axes.flat, DRUGS, strict=True):
        sub = points[(points["cell"] == cell) & (points["drug"] == drug)]
        sts = sub[sub["kind"] == "st"]
        other = sub[sub["kind"] == "other"].iloc[0]
        untyped = sub[sub["kind"] == "untyped"].iloc[0]
        tot = totals[(totals["cell"] == cell) & (totals["drug"] == drug)].iloc[0]

        ax.set_facecolor(SURFACE)
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(-3, 103)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        ax.grid(True, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(INK_SOFT)
        ax.tick_params(colors=INK_SOFT, labelsize=9)

        ax.axhline(tot["pct_R"], color=INK_SOFT, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        ref = ax.text(
            xlim[1], tot["pct_R"] + 1.6, f"every PsA genome shown: {tot['pct_R']:.1f} %R",
            ha="right", va="bottom", fontsize=8, color=INK_SOFT,
        )  # fmt: skip
        ax.scatter(
            sts["n_scoreable"], sts["pct_R"], s=46, color=BLUE, edgecolor=SURFACE, linewidth=0.9, zorder=3,
        )  # fmt: skip
        ax.scatter(
            [other["n_scoreable"]], [other["pct_R"]], s=120, color=ORANGE, edgecolor=SURFACE, linewidth=1.2,
            zorder=4,
        )  # fmt: skip
        note = ax.annotate(
            f"other STs\n{int(other['n_sts_pooled'])} STs, {int(other['n_scoreable']):,} genomes\n"
            f"{other['pct_R']:.1f} %R",
            (other["n_scoreable"], other["pct_R"]), xytext=(0, -13), textcoords="offset points",
            ha="center", va="top", fontsize=8.5, color=INK,
        )  # fmt: skip

        n_typed = int(sts["n_scoreable"].sum() + other["n_scoreable"])
        ax.set_title(drug, loc="left", fontsize=11.5, color=INK, fontweight="bold", pad=8)
        ax.set_title(
            f"{len(sts)} STs above {min_samples}: {int(sts['n_scoreable'].sum()):,} of {n_typed:,} typed genomes\n"
            f"{int(untyped['n_scoreable']):,} untyped genomes not shown",
            loc="right", fontsize=8, color=INK_SOFT, pad=6,
        )  # fmt: skip
        panels.append((ax, sts, [ref, note]))

    for ax in axes[1]:
        ax.set_xlabel("genomes in the ST (labelled)", fontsize=9.5, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("resistant, %", fontsize=9.5, color=INK)
    fig.suptitle(title, x=0.012, y=0.988, ha="left", fontsize=13, color=INK, fontweight="bold")
    fig.text(0.012, 0.959, subtitle, ha="left", fontsize=9.5, color=INK_SOFT)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=7, color=BLUE, label=f"an ST with more than {min_samples} genomes"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=9, color=ORANGE, label="every other ST, pooled into one point"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.945))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax, sts, fixed in panels:
        name_the_big_sts(ax, fig, sts, [t.get_window_extent(renderer) for t in fixed], label_top=label_top)
    fig.savefig(out_png, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def whole_cohort(by_st: pd.DataFrame, cells: list[tuple[str, list[str]]]) -> pd.DataFrame:
    """Every genome of each (cell, drug) over its splits, typed or not — what the dashed line is the rate of."""
    parts = []
    for cell, splits in cells:
        for drug in DRUGS:
            g = pool_splits(by_st, cell, drug, splits)
            parts.append(
                {"cell": cell, "drug": drug, "n_scoreable": int(g["n_scoreable"].sum()), "n_R": int(g["n_R"].sum())}
            )
    tot = pd.DataFrame(parts)
    tot["pct_R"] = 100.0 * tot["n_R"] / tot["n_scoreable"]
    return tot


#: How a split is named in a figure's subtitle.
SPLIT_WORDS = {"train": "train", "validate": "validate", "holdout": "test", "holdout_thinned": "thinned test"}


def splits_in_words(splits: list[str]) -> str:
    """``["train", "validate", "holdout_thinned"]`` → ``"train + validate + thinned test"``."""
    return " + ".join(SPLIT_WORDS.get(s, s) for s in splits)


def main(argv: list[str] | None = None) -> None:
    """Write one figure per ``--cell`` and ``st_size_vs_resistance_points.csv`` beside them."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--by-st", type=Path, required=True, help="by_st.csv from split_composition")
    ap.add_argument(
        "--cell", nargs=3, action="append", metavar=("CELL", "TITLE", "SPLITS"), required=True,
        help="a `cell` value of by_st.csv, the words to title its figure with, and a comma-separated list of "
             "the splits to pool (repeatable)",
    )  # fmt: skip
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--min-samples", type=int, default=10, help="an ST is drawn alone above this many genomes")
    ap.add_argument("--label-top", type=int, default=3, help="name this many of the largest STs in each panel")
    args = ap.parse_args(argv)

    by_st = pd.read_csv(args.by_st)
    cells = [(c, s.split(",")) for c, _, s in args.cell]
    points = build_points(by_st, cells, min_samples=args.min_samples)
    totals = whole_cohort(by_st, cells)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    points.round({"pct_R": 4}).to_csv(args.out_dir / "st_size_vs_resistance_points.csv", index=False)
    for i, ((cell, splits), (_c, title, _s)) in enumerate(zip(cells, args.cell, strict=True), start=1):
        out = args.out_dir / f"st_size_vs_resistance_{i}_{title.replace(' ', '_')}.png"
        draw_figure(
            points, totals, cell=cell, title=f"PsA {title}: ST size against resistance",
            subtitle=f"every labelled genome of {splits_in_words(splits)}", min_samples=args.min_samples,
            label_top=args.label_top, out_png=out,
        )  # fmt: skip
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
