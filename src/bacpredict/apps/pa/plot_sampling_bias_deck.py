r"""The four pictures of the sampling-bias deck — one per slide, nothing but the picture.

The deck is picture-led: each slide carries one figure and one line of text, so each figure here has
to carry its own argument without a paragraph beside it. Three are written by this module; the
fourth, the per-ST change plot, is :mod:`bacpredict.apps.pa.plot_sampling_bias_slides`'s and is
reused unchanged.

``deck_shortcuts_<n>drugs.png``
    What the model scores on the untouched holdout, against what two shortcuts score on the **same
    genomes**: the held-out genome's ST number alone, and the resistance call of its nearest
    training genome. The shortcut bars sit close behind the model bars, which is the problem the
    thinning exists to address.

``deck_cpm_method.png``
    A cartoon of the k 6 rule, in four steps. No data: it is a schematic laid out from a seeded
    point set so that the four panels are the same genomes at four stages.

``deck_thinning_effect.png``
    What the nearest-neighbour lookup is worth after the rule, and what the rule costs in training
    genomes — before being the untouched cohort on the untouched holdout, after being the thinned
    cohort on the cluster-disjoint holdout. Neither panel carries a heading: the deck sets both, as
    HTML above the picture, so they can be reworded without redrawing it.

``deck_st_change_<drug>.png`` and ``deck_st_change_4drugs.png``
    The per-ST change against the rate before thinning — one drug large, drawn by
    :func:`bacpredict.apps.pa.plot_sampling_bias_slides.change` without its own heading because the
    deck sets it, and all four for the appendix, drawn by
    :func:`bacpredict.apps.pa.plot_st_resistance_change.draw_figure`. Both are deck copies, on the
    deck's paper; the report's own ``st_resistance_change_3.png`` is unchanged.

Every number is read from the two collated tables, never recomputed from a split table, so a bar
here is the same number the report carries.

Example
-------
::

    python -m bacpredict.apps.pa.plot_sampling_bias_deck \
        --lookups $AMR/processed/psa_sampling_bias/lookups/all_lookup_summary.csv \
        --readout $AMR/processed/thinned_random_holdout/psaonly/readout_binary.csv \
        --out-dir src/bacpredict/visualisations/pa/sampling_and_bias
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from bacpredict.apps.pa.plot_sampling_bias_slides import AFTER, BEFORE, change
from bacpredict.apps.pa.plot_st_resistance_change import build_changes, draw_figure
from bacpredict.apps.pa.plot_st_size_vs_resistance import BLUE, GRID, INK, INK_SOFT, ORANGE

#: The deck's paper, as ``project/deck.css`` sets it. Every figure here is drawn on it, and hands
#: it to the shared drawing functions too, so a picture sits on a slide without a card edge around
#: it. The report's own figures keep the white default.
SURFACE = "#fafaf7"

#: Categorical slot 3 of the validated default palette, beside ``BLUE`` (slot 1) and ``ORANGE``
#: (slot 2). Those three slots clear the all-pairs colour-vision floors in light mode; a fourth
#: series would not, which is why no figure here carries one.
AQUA = "#00b894"

#: The schematic's cards: each step sits on its own white panel, so the four of them read as four
#: steps rather than one picture, with the deck's paper between them. See :func:`cpm_cartoon`.
CARD = "#ffffff"
CARD_EDGE = "#d2cec1"
#: The neighbour graph's kept edges. Darker than the grid grey, because there are a hundred of
#: them on a card the width of a third of a slide and they have to survive a projector.
EDGE = "#cfcfcf"

#: The schematic's layout, as fractions of the figure. Everything else about it — the panel sizes,
#: how far the genomes are spread in x, where the arrows go — is derived from these in
#: :func:`cpm_cartoon`, so the cards cannot drift out of step with the axes inside them.
FIG_W, FIG_H = 16.6, 8.2
Y_LO, Y_HI = 0.05, 1.02
MARGIN, COL_GAP, ROW_GAP = 0.011, 0.062, 0.075
TITLE_ZONE, PAD_BOTTOM, CARD_PAD_X = 0.095, 0.016, 0.008
TITLE_PAD = 0.024

#: Type sizes. A slide is read from the back of a room, so nothing below 12 pt says anything.
BIG, MID, SMALL = 19.0, 15.0, 12.5

#: The four drugs, in the order every figure draws them.
DRUGS = ("ciprofloxacin", "ceftazidime", "meropenem", "tobramycin")

#: Where each side of the before/after comparison is read from in ``all_lookup_summary.csv``.
#: Before is the untouched training cohort scored on the whole holdout; after is the thinned cohort
#: scored on the holdout genomes that are themselves one per cluster. (``BEFORE``/``AFTER``, imported
#: above, are the matching *split* cells the per-ST figure pools — a different table.)
BEFORE_LABEL = "i_tier1_{drug}"
AFTER_LABEL = "i_tier3_thintest_{drug}"


def _style(ax: plt.Axes) -> None:
    """Strip an axis back to a recessive grid and two spines."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SOFT, labelsize=SMALL, length=0)


def read_lookup(lookups: pd.DataFrame, label: str, baseline: str) -> dict[str, float]:
    """Return one lookup cell's metrics, insisting the table holds exactly one set of them.

    ``all_lookup_summary.csv`` holds every cell twice: the lookups stage was run before and after
    ``n_holdout_before_subset`` was added to the schema, and both runs appended. The two rows agree
    on every metric, so take the distinct metrics and refuse anything but one set.

    Parameters
    ----------
    lookups : pandas.DataFrame
        The collated lookup summary.
    label : str
        The cell's ``label``, e.g. ``i_tier1_ciprofloxacin``.
    baseline : str
        The predictor, ``nn`` or ``st``.

    Returns
    -------
    dict of str to float
        ``auroc``, ``n_samples`` and ``n_train`` for that cell.

    Raises
    ------
    ValueError
        If the table holds no row for the cell, or rows that disagree.
    """
    sel = lookups[(lookups["label"] == label) & (lookups["baseline"] == baseline)]
    metrics = sel[["auroc", "n_samples", "n_train"]].drop_duplicates()
    if len(metrics) != 1:
        raise ValueError(f"{label}/{baseline}: {len(metrics)} distinct metric rows, expected 1")
    row = metrics.iloc[0]
    return {"auroc": float(row["auroc"]), "n_samples": int(row["n_samples"]), "n_train": int(row["n_train"])}


def read_model(readout: pd.DataFrame, drug: str, model: str, scored_on: str) -> dict[str, float]:
    """Return one model's AUROC and cohort size from the read-out table.

    Parameters
    ----------
    readout : pandas.DataFrame
        ``readout_binary.csv``.
    drug : str
        The drug.
    model : str
        ``unthinned`` or ``k6``.
    scored_on : str
        ``full`` or ``k6``.

    Returns
    -------
    dict of str to float
        ``auroc`` and ``n_samples``.

    Raises
    ------
    ValueError
        If the cell is absent, duplicated or not ``ok``.
    """
    sel = readout[(readout["drug"] == drug) & (readout["model"] == model) & (readout["scored_on"] == scored_on)]
    if len(sel) != 1:
        raise ValueError(f"{drug}/{model}/{scored_on}: {len(sel)} rows, expected 1")
    row = sel.iloc[0]
    if row["status"] != "ok":
        raise ValueError(f"{drug}/{model}/{scored_on}: status {row['status']!r}")
    return {"auroc": float(row["auroc"]), "n_samples": int(row["n_samples"])}


def collate_shortcuts(lookups: pd.DataFrame, readout: pd.DataFrame) -> pd.DataFrame:
    """Collate the model and the two shortcuts on the untouched holdout, per drug.

    Parameters
    ----------
    lookups : pandas.DataFrame
        The collated lookup summary.
    readout : pandas.DataFrame
        ``readout_binary.csv``.

    Returns
    -------
    pandas.DataFrame
        One row per drug: ``model``, ``st``, ``nn`` and the ``n`` they are all scored on.

    Raises
    ------
    ValueError
        If a drug's three numbers are not scored on the same genomes.
    """
    out = []
    for drug in DRUGS:
        model = read_model(readout, drug, "unthinned", "full")
        st = read_lookup(lookups, BEFORE_LABEL.format(drug=drug), "st")
        nn = read_lookup(lookups, BEFORE_LABEL.format(drug=drug), "nn")
        sizes = {model["n_samples"], st["n_samples"], nn["n_samples"]}
        if len(sizes) != 1:
            raise ValueError(f"{drug}: model and lookups scored on different cohorts, {sorted(sizes)}")
        out.append(
            {
                "drug": drug,
                "model": model["auroc"],
                "st": st["auroc"],
                "nn": nn["auroc"],
                "n": model["n_samples"],
            }
        )
    return pd.DataFrame(out)


def collate_thinning(lookups: pd.DataFrame) -> pd.DataFrame:
    """Collate what thinning removes and what the near-clone lookup is worth after it.

    Parameters
    ----------
    lookups : pandas.DataFrame
        The collated lookup summary.

    Returns
    -------
    pandas.DataFrame
        One row per drug: training genomes before and after, and nearest-neighbour AUROC before and
        after.
    """
    out = []
    for drug in DRUGS:
        before = read_lookup(lookups, BEFORE_LABEL.format(drug=drug), "nn")
        after = read_lookup(lookups, AFTER_LABEL.format(drug=drug), "nn")
        out.append(
            {
                "drug": drug,
                "train_before": before["n_train"],
                "train_after": after["n_train"],
                "nn_before": before["auroc"],
                "nn_after": after["auroc"],
            }
        )
    return pd.DataFrame(out)


def shortcut_bars(table: pd.DataFrame, out_path: Path) -> Path:
    """Draw the model against the two shortcuts, per drug, on the untouched holdout.

    Parameters
    ----------
    table : pandas.DataFrame
        :func:`collate_shortcuts`' output.
    out_path : pathlib.Path
        Where the PNG is written.

    Returns
    -------
    pathlib.Path
        ``out_path``.
    """
    fig, ax = plt.subplots(figsize=(13.33, 6.6), facecolor=SURFACE)
    _style(ax)

    series = [
        ("model", BLUE, "the fine-tuned model"),
        ("st", ORANGE, "its ST number alone"),
        ("nn", AQUA, "its nearest training genome"),
    ]
    width = 0.22
    x = np.arange(len(table))
    for i, (col, colour, name) in enumerate(series):
        offset = (i - 1) * width
        bars = ax.bar(
            x + offset,
            table[col] - 0.5,
            width=width * 0.92,
            bottom=0.5,
            color=colour,
            label=name,
            zorder=3,
        )
        for rect, value in zip(bars, table[col], strict=True):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                value + 0.006,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=MID,
                color=INK,
                zorder=4,
            )

    ax.axhline(0.5, color=INK_SOFT, lw=1.4, zorder=2)
    ax.set_ylim(0.5, 1.0)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlim(-0.55, len(table) - 0.45)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{d}\n{n:,} held-out genomes" for d, n in zip(table["drug"], table["n"], strict=True)],
        fontsize=MID,
        color=INK,
    )
    ax.set_ylabel("AUROC on the held-out genomes\n(0.50 = chance)", fontsize=MID, color=INK_SOFT, labelpad=12)
    ax.yaxis.grid(True, color=GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)

    leg = ax.legend(loc="upper left", frameon=False, fontsize=MID, ncols=3, bbox_to_anchor=(0.0, 1.10))
    for text in leg.get_texts():
        text.set_color(INK)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out_path


#: The schematic's genomes, as ``(x as a fraction of the panel's x span, y, members, resistant,
#: discordant members)``. Four groups hold seven genomes, which is the case the rule is built for:
#: a genome's six nearest are then its own groupmates, so k 6 really is a local neighbourhood. One
#: holds six, so that its members' sixth-nearest reaches *outside* the group and a bridge survives
#: the pruning — which is the work left for CPM. Two groups carry one genome whose call differs
#: from the rest of its clone, and the last genome is alone and differs from everything near it:
#: those three are what the pruning step protects.
CARTOON_GROUPS = (
    (0.165, 0.72, 7, 1, 0),
    (0.500, 0.74, 7, 1, 1),
    (0.835, 0.72, 7, 0, 0),
    (0.380, 0.27, 6, 0, 0),
    (0.670, 0.27, 7, 0, 1),
    (0.955, 0.50, 1, 1, 0),
)
#: How far a group's genomes sit from its centre, in the drawing's own units.
CARTOON_RADIUS = 0.10


def cartoon_world(spread: float = 1.0, seed: int = 11) -> dict[str, np.ndarray]:
    """Lay out the schematic's genomes, so every panel draws the same world.

    The genomes are placed, not sampled, but the neighbour graph over them is not: it is a real
    6-nearest-neighbour graph on these coordinates (:func:`knn_edges`). That is why the groups are
    the size they are — a group of seven is the only way six nearest neighbours can be a genome's
    own clone, which is what k 6 is at 9,017 genomes and what the picture claims.

    Parameters
    ----------
    spread : float, optional
        The width of the drawing, in units of its height. The genomes are laid out in the drawing's
        own coordinates, so that the neighbour graph is the one the reader sees.
    seed : int, optional
        The RNG seed for the jitter, so the panels are identical every time.

    Returns
    -------
    dict of str to numpy.ndarray
        ``xy`` coordinates, ``call`` (1 resistant, 0 susceptible), ``group`` before pruning, and
        ``cluster`` after a group holding both calls has been split by call.
    """
    rng = np.random.default_rng(seed)
    xy, call, group = [], [], []
    for gid, (cx, cy, n, base, odd) in enumerate(CARTOON_GROUPS):
        centre = np.array([cx * spread, cy])
        start = rng.uniform(0, 2 * np.pi)
        for m in range(n):
            if n == 1:
                point = centre
            else:
                # Round the centre, but at uneven radii, so a clone reads as a blob of near-clones
                # rather than as a drawn ring. The genome whose call differs sits further out, far
                # enough to fall outside its group's disc in the last panel — it is its own
                # cluster once its edges are cut, and the picture has to show that.
                angle = start + m * 2 * np.pi / n + rng.uniform(-0.22, 0.22)
                reach = CARTOON_RADIUS * (1.65 if m < odd else rng.uniform(0.72, 1.10))
                point = centre + reach * np.array([np.cos(angle), np.sin(angle)])
            xy.append(point)
            call.append(1 - base if m < odd else base)
            group.append(gid)
    xy, call, group = np.array(xy), np.array(call), np.array(group)

    # Cutting a group's discordant edges leaves the odd genome on its own; that is the cluster CPM
    # then sees, so the clusters are the (group, call) pairs.
    keys = {k: i for i, k in enumerate(sorted({(g, c) for g, c in zip(group, call, strict=True)}))}
    cluster = np.array([keys[(g, c)] for g, c in zip(group, call, strict=True)])
    return {"xy": xy, "call": call, "group": group, "cluster": cluster}


def knn_edges(xy: np.ndarray, k: int) -> list[tuple[int, int]]:
    """Join every genome to its ``k`` nearest, as the rule does: the undirected union of the kNN.

    Parameters
    ----------
    xy : numpy.ndarray
        One row per genome.
    k : int
        How many neighbours each genome is joined to.

    Returns
    -------
    list of tuple of int
        Each edge once, as a sorted pair of indices.
    """
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    edges = {(min(i, int(j)), max(i, int(j))) for i in range(len(xy)) for j in np.argsort(d[i])[:k]}
    return sorted(edges)


def cpm_cartoon(out_path: Path, k: int = 6) -> Path:
    """Draw the k 6 rule as a four-step schematic.

    Parameters
    ----------
    out_path : pathlib.Path
        Where the PNG is written.
    k : int, optional
        The neighbour count the rule uses; drawn explicitly for one focal genome.

    Returns
    -------
    pathlib.Path
        ``out_path``.
    """
    # The cards first, because how far the genomes are spread in x follows from how wide a card is.
    card_w = (1 - 2 * MARGIN - 2 * COL_GAP) / 3
    card_h = (1 - 2 * MARGIN - ROW_GAP) / 2
    panel_w = card_w - 2 * CARD_PAD_X
    panel_h = card_h - TITLE_ZONE - PAD_BOTTOM
    card_x = (MARGIN, MARGIN + card_w + COL_GAP, MARGIN + 2 * (card_w + COL_GAP))
    card_y = (1 - MARGIN - card_h, MARGIN)
    # The slide is twice as wide as the picture is tall, so a panel is landscape and its genomes
    # are spread to match: x span ÷ y span is set to the panel's width ÷ height, which is what
    # keeps the cluster discs of the last step round.
    spread = (Y_HI - Y_LO) * (panel_w * FIG_W) / (panel_h * FIG_H)

    world = cartoon_world(spread)
    xy, call, cluster = world["xy"], world["call"], world["cluster"]
    edges = knn_edges(xy, k)
    concordant = [(i, j) for i, j in edges if call[i] == call[j]]
    discordant = [(i, j) for i, j in edges if call[i] != call[j]]

    # The focal genome of panel 2, picked out of the middle group so its k edges sit in clear air.
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    focal = int(np.argmin(np.abs(xy[:, 0] - 0.50 * spread) + np.abs(xy[:, 1] - 0.74)))
    near = list(np.argsort(d[focal])[:k])

    keep = np.zeros(len(xy), dtype=bool)
    for c in np.unique(cluster):
        members = np.flatnonzero(cluster == c)
        centre = xy[members].mean(axis=0)
        keep[members[np.argmin(np.linalg.norm(xy[members] - centre, axis=1))]] = True

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=SURFACE)
    # A staircase over three columns: step 1 top left, step 2 top middle, then down to step 3
    # bottom middle and along to step 4 bottom right. The two cells the staircase leaves empty are
    # the top right, which gives the diagonal its air, and the bottom left, which holds the legend.
    cells = ((card_x[0], card_y[0]), (card_x[1], card_y[0]), (card_x[1], card_y[1]), (card_x[2], card_y[1]))
    for x, y in cells:
        # Drawn in inches, so the corners are round on a figure twice as wide as it is tall.
        fig.add_artist(
            FancyBboxPatch(
                (x * FIG_W, y * FIG_H),
                card_w * FIG_W,
                card_h * FIG_H,
                transform=fig.dpi_scale_trans,
                boxstyle="round,pad=0,rounding_size=0.16",
                facecolor=CARD,
                edgecolor=CARD_EDGE,
                linewidth=2.0,
                zorder=0,
            )
        )
    axes = [fig.add_axes((x + CARD_PAD_X, y + PAD_BOTTOM, panel_w, panel_h)) for x, y in cells]
    # Two of the four are too long for one line on a card, so they are wrapped by hand rather than
    # shortened. Each title is drawn against the top of its card, not against the axes under it, so
    # the one-line and two-line titles start at the same height across the four cards.
    titles = [
        "1 · Map every genome by sketch distance",
        f"2 · Join each genome to its {k} nearest",
        "3 · Remove edges whose R/S calls\ndisagree for the drug",
        "4 · Cluster genomes by CPM,\nkeep one genome per cluster",
    ]
    for (x, y), title in zip(cells, titles, strict=True):
        fig.text(
            x + card_w / 2,
            y + card_h - TITLE_PAD,
            title,
            ha="center",
            va="top",
            ma="center",
            fontsize=MID,
            color=INK,
            zorder=2,
        )
    for step, ax in enumerate(axes):
        ax.set_facecolor(CARD)
        ax.set_xlim(0.00, spread)
        ax.set_ylim(Y_LO, Y_HI)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)

        if step == 1:
            # The whole graph, every genome joined to its k nearest, with one genome's own k drawn
            # over it so that what the title says can be counted.
            for i, j in edges:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=EDGE, lw=1.2, zorder=1)
            for j in near:
                ax.plot(xy[[focal, j], 0], xy[[focal, j], 1], color=INK, lw=2.2, zorder=2)
            ax.plot(*xy[focal], marker="o", ms=21, mfc="none", mec=INK, mew=2.0, zorder=5)
            ax.annotate(
                f"k = {k}",
                xy=xy[focal],
                xytext=(xy[focal][0] - 0.10, xy[focal][1] - 0.27),
                fontsize=MID,
                color=INK,
                ha="center",
            )
        elif step == 2:
            # The same graph again: what survives stays pale, what goes is dashed and dark. There
            # are twenty-odd cut edges, so they are marked as lines rather than each with a cross.
            for i, j in concordant:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=EDGE, lw=1.2, zorder=1)
            for i, j in discordant:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=INK, lw=1.7, ls=(0, (2.4, 2.0)), zorder=2)
        elif step == 3:
            within = [(i, j) for i, j in concordant if cluster[i] == cluster[j]]
            for i, j in within:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=EDGE, lw=1.2, zorder=1)
            ax.text(
                0.02,
                0.02,
                f"{keep.sum()} of {len(xy)} kept",
                ha="left",
                va="bottom",
                fontsize=MID,
                color=INK,
                transform=ax.transAxes,
            )
            for c in np.unique(cluster):
                members = np.flatnonzero(cluster == c)
                centre = xy[members].mean(axis=0)
                radius = float(np.linalg.norm(xy[members] - centre, axis=1).max()) + 0.038
                ax.add_patch(Circle(centre, radius, facecolor=GRID, edgecolor="none", alpha=1.0, zorder=0))

        for idx, (point, resistant) in enumerate(zip(xy, call, strict=True)):
            colour = ORANGE if resistant else BLUE
            if step == 3 and not keep[idx]:
                ax.plot(*point, marker="o", ms=10, mfc=CARD, mec=to_rgba(colour, 0.5), mew=1.9, zorder=3)
            else:
                ax.plot(*point, marker="o", ms=11, color=colour, zorder=3)

    handles = [
        Line2D([], [], marker="o", ls="none", ms=11, color=ORANGE, label="resistant"),
        Line2D([], [], marker="o", ls="none", ms=11, color=BLUE, label="susceptible"),
        Line2D([], [], ls=(0, (2.4, 2.0)), lw=1.7, color=INK, label="edge removed: R/S calls disagree"),
        Line2D([], [], ls="-", lw=1.6, color=EDGE, label="edge kept: both calls the same"),
        Line2D(
            [],
            [],
            marker="o",
            ls="none",
            ms=11,
            mfc=CARD,
            mec=to_rgba(INK_SOFT, 0.5),
            mew=1.8,
            label="dropped from training",
        ),  # fmt: skip
    ]
    leg = fig.legend(
        handles=handles,
        loc="center",
        ncols=1,
        frameon=False,
        fontsize=BIG,
        labelspacing=1.1,
        bbox_to_anchor=(card_x[0] + card_w / 2, card_y[1] + card_h / 2),
    )
    for text in leg.get_texts():
        text.set_color(INK)

    # One arrow per gutter, reaching almost card to card, so the eye is told where to go next.
    inset = 0.006
    mid_top = card_y[0] + PAD_BOTTOM + panel_h / 2
    mid_bottom = card_y[1] + PAD_BOTTOM + panel_h / 2
    for (x0, y0), (x1, y1) in (
        # step 1 to step 2, along the top
        ((card_x[0] + card_w + inset, mid_top), (card_x[1] - inset, mid_top)),
        # step 2 down to step 3, the turn of the staircase
        ((0.5, card_y[0] - inset), (0.5, card_y[1] + card_h + inset)),
        # step 3 to step 4, along the bottom
        ((card_x[1] + card_w + inset, mid_bottom), (card_x[2] - inset, mid_bottom)),
    ):
        fig.add_artist(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                transform=fig.transFigure,
                arrowstyle="-|>",
                mutation_scale=40,
                linewidth=3.4,
                color=INK,
                zorder=6,
            )
        )
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def thinning_effect(table: pd.DataFrame, out_path: Path) -> Path:
    """Draw what the near-clone lookup is worth after the rule, and what the rule removes.

    Two panels, neither titled — the deck writes a heading over each one in HTML, so that the
    wording is editable without a re-render. Left is the nearest-neighbour AUROC before and after;
    right is the training genomes kept against the total.

    Parameters
    ----------
    table : pandas.DataFrame
        :func:`collate_thinning`'s output.
    out_path : pathlib.Path
        Where the PNG is written.

    Returns
    -------
    pathlib.Path
        ``out_path``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.0), facecolor=SURFACE, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(table))[::-1]
    names = list(table["drug"])
    ylim = (-0.95, len(table) - 0.25)

    ax = axes[0]
    _style(ax)
    ax.axvline(0.5, color=INK_SOFT, lw=1.4, zorder=1)
    ax.text(0.507, -0.58, "chance", ha="left", va="center", fontsize=SMALL, color=INK_SOFT)
    for n, (yi, before, after) in enumerate(zip(y, table["nn_before"], table["nn_after"], strict=True)):
        ax.plot([after, before], [yi, yi], color=GRID, lw=5.0, solid_capstyle="round", zorder=2)
        ax.plot([before], [yi], marker="o", ms=15, mfc=SURFACE, mec=INK_SOFT, mew=2.4, zorder=3)
        ax.plot([after], [yi], marker="o", ms=15, color=BLUE, zorder=4)
        halo = [pe.withStroke(linewidth=5.0, foreground=SURFACE)]
        ax.text(
            before + 0.019,
            yi,
            f"{before:.2f}",
            ha="left",
            va="center",
            fontsize=MID,
            color=INK_SOFT,
            zorder=5,
            path_effects=halo,
        )
        ax.text(
            after - 0.019,
            yi,
            f"{after:.2f}",
            ha="right",
            va="center",
            fontsize=MID,
            color=INK,
            zorder=5,
            path_effects=halo,
        )
        if n == 0:
            ax.text(before, yi + 0.40, "before", ha="center", va="bottom", fontsize=SMALL, color=INK_SOFT)
            ax.text(after, yi + 0.40, "after", ha="center", va="bottom", fontsize=SMALL, color=BLUE)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=MID, color=INK)
    ax.set_ylim(*ylim)
    ax.set_xlim(0.46, 0.90)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.xaxis.grid(True, color=GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("AUROC", fontsize=MID, color=INK_SOFT, labelpad=10)

    ax = axes[1]
    _style(ax)
    ax.barh(y, table["train_before"], height=0.48, color=GRID, zorder=2)
    ax.barh(y, table["train_after"], height=0.48, color=BLUE, zorder=3)
    for n, (yi, before, after) in enumerate(zip(y, table["train_before"], table["train_after"], strict=True)):
        ax.text(after - 90, yi, f"{after:,}", ha="right", va="center", fontsize=MID, color=SURFACE, zorder=4)
        ax.text(
            (after + before) / 2,
            yi,
            f"{1 - after / before:.0%} dropped",
            ha="center",
            va="center",
            fontsize=MID,
            color=INK_SOFT,
            zorder=4,
        )
        ax.text(before + 140, yi, f"of {before:,}", ha="left", va="center", fontsize=MID, color=INK_SOFT, zorder=4)
        if n == 0:
            ax.text(after / 2, yi + 0.40, "kept", ha="center", va="bottom", fontsize=SMALL, color=BLUE)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_ylim(*ylim)
    ax.set_xlim(0, max(table["train_before"]) * 1.26)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)

    fig.subplots_adjust(left=0.105, right=0.992, top=0.965, bottom=0.135, wspace=0.12)
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> None:
    """Write the deck's three new figures.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; ``None`` reads ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lookups", type=Path, required=True, help="all_lookup_summary.csv")
    parser.add_argument("--readout", type=Path, required=True, help="readout_binary.csv")
    parser.add_argument("--by-st", type=Path, help="by_st.csv, for the per-ST change figure")
    parser.add_argument("--drug", default="ciprofloxacin", help="the drug the change figure draws")
    parser.add_argument("--min-samples", type=int, default=10, help="smallest ST the change figure draws")
    parser.add_argument("--label-top", type=int, default=3, help="how many STs the change figure names")
    parser.add_argument("--out-dir", type=Path, required=True, help="where the PNGs are written")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lookups = pd.read_csv(args.lookups)
    readout = pd.read_csv(args.readout)

    shortcuts = collate_shortcuts(lookups, readout)
    thinning = collate_thinning(lookups)

    written = [
        shortcut_bars(shortcuts, args.out_dir / "deck_shortcuts_4drugs.png"),
        cpm_cartoon(args.out_dir / "deck_cpm_method.png"),
        thinning_effect(thinning, args.out_dir / "deck_thinning_effect.png"),
    ]
    if args.by_st is not None:
        changes = build_changes(pd.read_csv(args.by_st), BEFORE, AFTER, min_samples=args.min_samples)
        one_drug = args.out_dir / f"deck_st_change_{args.drug}.png"
        change(
            changes,
            args.drug,
            label_top=args.label_top,
            out_png=one_drug,
            show_title=False,
            surface=SURFACE,
        )
        four_drugs = args.out_dir / "deck_st_change_4drugs.png"
        draw_figure(
            changes,
            title="PsA: what k 6 thinning does to each ST's resistance rate",
            subtitle="every labelled genome of train + validate + test, the test set thinned on the same clusters",
            min_samples=args.min_samples,
            label_top=args.label_top,
            out_png=four_drugs,
            surface=SURFACE,
        )
        written.extend([one_drug, four_drugs])
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
