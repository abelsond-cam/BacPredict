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
    The k 6 rule in four steps, on a toy cohort. Only the twenty-five genomes' positions are drawn
    by hand; the graph over them is **run, not sketched** — the mutual 6-nearest graph, the discordant
    edges the ``prune`` rule removes, the CPM clusters at γ 0.70 and the medoid kept from each are
    computed by the engine's own :mod:`~bacpredict.engine.splits.genome_knn_cpm` and
    :mod:`~bacpredict.engine.splits.thin_population_by_cpm` functions, so the picture cannot show a
    rule the cohort was not thinned by. See :func:`cartoon_graph`.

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
from bacpredict.engine.splits.genome_knn_cpm import cpm_labels, knn_indices, medoids, mutual_edges
from bacpredict.engine.splits.thin_population_by_cpm import accept_matrix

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


#: The schematic's genomes: twelve tight groups of one to three, placed by hand so the picture is
#: legible, with two of them (:data:`CARTOON_MIXED`) carrying both calls. That hand-placement is
#: *all* that is drawn rather than computed — the graph, the pruning, the clusters and the kept
#: genomes all come out of :func:`cartoon_graph`, which runs the engine's own functions at the rule
#: of record on these coordinates.
CARTOON_CENTRES = (
    (0.10, 0.80),
    (0.30, 0.90),
    (0.50, 0.78),
    (0.72, 0.88),
    (0.90, 0.74),
    (0.18, 0.56),
    (0.42, 0.52),
    (0.66, 0.60),
    (0.88, 0.44),
    (0.12, 0.24),
    (0.40, 0.18),
    (0.70, 0.22),
)
#: How many genomes each centre holds, and the call they mostly carry (1 resistant, 0 susceptible).
#: Calls are regionally coherent because resistance is clonal: near genomes usually agree, so only a
#: few of the graph's edges cross a call boundary.
CARTOON_SIZES = (2, 3, 2, 2, 1, 2, 3, 2, 2, 2, 2, 2)
CARTOON_CALLS = (1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0)
#: The two groups whose last genome disagrees with the rest — the case the pruning step exists for.
CARTOON_MIXED = frozenset({2, 9})
#: How far a group's genomes sit from its centre, before the x spread.
CARTOON_RADIUS = 0.035
#: The resolution the PsA thinning was run at (``…_prune_k6_g0.7_genomes.csv``; SAMPLING_AND_BIAS §4).
CARTOON_GAMMA = 0.70
#: How far the last panel's cluster shape reaches past its genomes, where there is room for it.
#: :func:`cluster_pads` takes less wherever a neighbouring cluster is closer than that. In the
#: drawing's own units, which are the same in x and y because the x spread is set to the panel's
#: aspect.
CLUSTER_PAD = 0.065
#: How strongly that shape is tinted with its cluster's call colour. Light enough that the faded
#: outlines of the genomes it drops still read against it, which is what the shape is there to let
#: the eye do.
CLUSTER_SHADE = 0.10


def cartoon_world(spread: float = 1.0, seed: int = 11) -> dict[str, np.ndarray]:
    """Lay out the schematic's genomes, so every panel draws the same world.

    Parameters
    ----------
    spread : float, optional
        How far the genomes are spread in x. A panel is landscape, and the graph is computed on the
        coordinates as drawn, so the edges in the picture are the edges at the distances shown.
    seed : int, optional
        The RNG seed for each group's starting angle, so the panels are identical every time.

    Returns
    -------
    dict of str to numpy.ndarray
        ``xy`` coordinates and ``call`` (1 resistant, 0 susceptible).
    """
    rng = np.random.default_rng(seed)
    xy, call = [], []
    for gid, (centre, n, base) in enumerate(zip(CARTOON_CENTRES, CARTOON_SIZES, CARTOON_CALLS, strict=True)):
        angle = rng.uniform(0, 2 * np.pi)
        for m in range(n):
            step = CARTOON_RADIUS * np.array([np.cos(angle + m * 2.1), np.sin(angle + m * 2.1)])
            xy.append(np.asarray(centre) + step * (1.0 if n > 1 else 0.0))
            call.append(1 - base if (gid in CARTOON_MIXED and m == n - 1) else base)
    return {"xy": np.array(xy) * np.array([spread, 1.0]), "call": np.array(call)}


def cartoon_graph(xy: np.ndarray, call: np.ndarray, k: int = 6, gamma: float = CARTOON_GAMMA) -> dict:
    """Run the rule of record on the schematic's genomes, with the engine's own functions.

    A **mutual** k-nearest graph — an edge only where each of the two genomes lists the other, which
    is what holds every genome's degree at or below ``k`` — then the ``prune`` rule of record, which
    drops a neighbour whose call differs, then unweighted CPM and one medoid kept per cluster. The
    functions are imported from :mod:`~bacpredict.engine.splits.genome_knn_cpm` and
    :mod:`~bacpredict.engine.splits.thin_population_by_cpm` rather than rewritten, so the picture
    cannot drift away from what the cohort was actually thinned by.

    Parameters
    ----------
    xy : numpy.ndarray
        ``[n, 2]`` coordinates, as drawn.
    call : numpy.ndarray
        ``[n]`` of 0/1.
    k : int, optional
        Neighbours per genome.
    gamma : float, optional
        CPM's resolution.

    Returns
    -------
    dict
        ``mutual`` and ``kept`` edge lists (pairs), ``dropped`` (those the prune removed),
        ``labels`` (the CPM cluster per genome), ``keep`` (True for each cluster's medoid),
        ``degree`` (in the mutual graph) and ``D`` (the distances).
    """
    D = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    ind = knn_indices(D, k)
    mutual = [(int(i), int(j)) for i, j in mutual_edges(ind)]
    kept = [(int(i), int(j)) for i, j in mutual_edges(ind, accept_matrix(ind, call, "prune"))]
    labels = cpm_labels(len(xy), np.array(kept), gamma, seed=0)
    degree = np.bincount(np.array(mutual).ravel(), minlength=len(xy))
    return {
        "mutual": mutual,
        "kept": kept,
        "dropped": [e for e in mutual if e not in set(kept)],
        "labels": labels,
        "keep": medoids(labels, D),
        "degree": degree,
        "D": D,
    }


def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from each of ``points`` to the segment ``a``-``b``."""
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def cluster_pads(xy: np.ndarray, labels: np.ndarray, within: list[tuple[int, int]]) -> dict[int, float]:
    """How far each cluster's shape may reach past itself without touching another's genomes.

    A cluster is drawn as its genomes and the links between them, fattened. The pad is therefore
    bounded by how close the nearest genome of another cluster comes to any of that — a point or a
    link — and not merely to the cluster's genomes, because a long link can pass by a third party.

    Parameters
    ----------
    xy : numpy.ndarray
        ``[n, 2]`` coordinates.
    labels : numpy.ndarray
        ``[n]`` cluster per genome.
    within : list of tuple of int
        The links that lie inside a cluster.

    Returns
    -------
    dict of int to float
        Cluster label -> pad, at most :data:`CLUSTER_PAD`.
    """
    pads = {}
    for c in np.unique(labels):
        mine, theirs = np.flatnonzero(labels == c), np.flatnonzero(labels != c)
        if not len(theirs):
            pads[int(c)] = CLUSTER_PAD
            continue
        gaps = [float(np.linalg.norm(xy[theirs] - xy[i], axis=1).min()) for i in mine]
        gaps += [float(_segment_distance(xy[theirs], xy[i], xy[j]).min()) for i, j in within if labels[i] == c]
        pads[int(c)] = float(min(CLUSTER_PAD, 0.45 * min(gaps)))
    return pads


def cpm_cartoon(out_path: Path, k: int = 6) -> Path:
    """Draw the k 6 rule as a four-step schematic, computed rather than drawn.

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
    # are spread to match: x span ÷ y span is set to the panel's width ÷ height.
    spread = (Y_HI - Y_LO) * (panel_w * FIG_W) / (panel_h * FIG_H)

    # One data unit, in points: the shape around a cluster is a fattened line, whose width is set
    # in points, and the panel is drawn to equal aspect, so one number serves both axes.
    per_unit = (panel_w * FIG_W) / spread * 72

    world = cartoon_world(spread)
    xy, call = world["xy"], world["call"]
    graph = cartoon_graph(xy, call, k)
    labels, keep = graph["labels"], graph["keep"]
    within = [(i, j) for i, j in graph["kept"] if labels[i] == labels[j]]

    # The focal genome of panel 2: one whose mutual graph holds all k of its edges, nearest the
    # middle of the panel, so that what the title says can be counted in clear air.
    full = np.flatnonzero(graph["degree"] == k)
    focal = int(full[np.argmin(np.hypot(xy[full, 0] - spread / 2, xy[full, 1] - 0.55))])
    near = [j for i, j in graph["mutual"] if i == focal] + [i for i, j in graph["mutual"] if j == focal]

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
            # The whole mutual graph, with one genome's own k edges drawn over it so that what the
            # title says can be counted.
            for i, j in graph["mutual"]:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=EDGE, lw=1.3, zorder=1)
            for j in near:
                ax.plot(xy[[focal, j], 0], xy[[focal, j], 1], color=INK, lw=2.2, zorder=2)
            ax.plot(*xy[focal], marker="o", ms=21, mfc="none", mec=INK, mew=2.0, zorder=5)
            ax.text(
                xy[focal][0] - 0.055,
                xy[focal][1] - 0.075,
                f"k = {k}",
                fontsize=MID,
                color=INK,
                ha="right",
                va="top",
                zorder=6,
                path_effects=[pe.withStroke(linewidth=6.0, foreground=CARD)],
            )
        elif step == 2:
            # The same graph again: what survives stays pale, what goes is dashed and dark.
            for i, j in graph["kept"]:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=EDGE, lw=1.3, zorder=1)
            for i, j in graph["dropped"]:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=INK, lw=1.8, ls=(0, (2.4, 2.0)), zorder=2)
        elif step == 3:
            # A light shape around each cluster — its genomes and the links between them,
            # fattened to whatever pad the next cluster leaves room for. The surviving graph is
            # drawn over it, so the links that run between two shapes are visible: those are the
            # concordant edges CPM itself cuts, which is where it draws its boundaries.
            pads = cluster_pads(xy, labels, within)
            for i, j in within:
                ax.plot(
                    xy[[i, j], 0],
                    xy[[i, j], 1],
                    color=to_rgba(ORANGE if call[i] else BLUE, CLUSTER_SHADE),
                    lw=2 * pads[int(labels[i])] * per_unit,
                    solid_capstyle="round",
                    zorder=0,
                )
            for idx, c in enumerate(labels):
                shade = to_rgba(ORANGE if call[idx] else BLUE, CLUSTER_SHADE)
                ax.add_patch(Circle(xy[idx], pads[int(c)], facecolor=shade, edgecolor="none", zorder=0))
            for i, j in graph["kept"]:
                ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=EDGE, lw=1.3, zorder=1)
            ax.text(
                0.02,
                0.02,
                f"{int(keep.sum())} of {len(xy)} kept, in {len(np.unique(labels))} clusters",
                ha="left",
                va="bottom",
                fontsize=MID,
                color=INK,
                transform=ax.transAxes,
            )

        for idx, (point, resistant) in enumerate(zip(xy, call, strict=True)):
            colour = ORANGE if resistant else BLUE
            if step == 3 and not keep[idx]:
                ax.plot(*point, marker="o", ms=10, mfc=CARD, mec=to_rgba(colour, 0.5), mew=1.9, zorder=3)
            else:
                ax.plot(*point, marker="o", ms=11, color=colour, zorder=3)

    handles = [
        Line2D([], [], marker="o", ls="none", ms=11, color=ORANGE, label="resistant"),
        Line2D([], [], marker="o", ls="none", ms=11, color=BLUE, label="susceptible"),
        Line2D([], [], ls="-", lw=1.6, color=EDGE, label="edge kept: both calls the same"),
        Line2D([], [], ls=(0, (2.4, 2.0)), lw=1.8, color=INK, label="edge removed: R/S calls disagree"),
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
        labelspacing=1.0,
        bbox_to_anchor=(card_x[0] + card_w / 2, card_y[1] + card_h / 2 + 0.072),
    )
    for text in leg.get_texts():
        text.set_color(INK)
    fig.text(
        card_x[0] + card_w / 2,
        card_y[1] + 0.028,
        "An edge needs each genome to list the other,\nso a genome can end with fewer than six.",
        ha="center",
        va="bottom",
        ma="center",
        fontsize=SMALL,
        color=INK_SOFT,
    )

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
