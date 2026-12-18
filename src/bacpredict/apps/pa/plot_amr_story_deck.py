r"""The two pictures that open the PsA AMR deck: the cohort, and what the model attends to.

The deck is picture-led — one figure and one line of text per slide — so each figure here has to
carry its own argument. Both are drawn on the deck's paper, like
:mod:`bacpredict.apps.pa.plot_sampling_bias_deck`'s four, so a picture sits on a slide without a
card edge around it.

``deck_cohort_by_drug.png``
    How many genomes carry a usable call for each of the ten drugs, and what share of them are
    resistant. The counts are **constants** (:data:`COHORT`), not read from a table: the split
    manifests they come from live on the cluster, not in this repository. Each is recorded twice in
    ``PROJECT_STATE.md`` §3.8 — once as the random-holdout arm's ``train / validate / test / ST155``
    and once as the ST-disjoint arm's ``train / validate / holdout`` — and the two partitions of the
    same labelled set must agree drug for drug. :func:`check_cohort` asserts that, and
    ``tests/apps/pa/test_plot_amr_story_deck.py`` runs it, so a mistyped digit fails the suite
    rather than reaching a slide.

``deck_cipro_attribution_volcano.png``
    The ciprofloxacin variant-group screen: for every common gene divided in two by its integrated
    gradients, how strongly the model leans on it (x) against how cleanly that division separates
    resistant from susceptible genomes (y). The point of the slide is the gap between the two axes
    — a dozen nodes are comfortably significant while sitting within a few multiples of the median
    node's attribution. Read from the screen's own artifacts; nothing is recomputed here.

Example
-------
::

    python -m bacpredict.apps.pa.plot_amr_story_deck \
        --screen-dir results/IG_attribution/psa/node_wt_baseline/k6/screen_v04_core95/floor_p50 \
        --annotation results/IG_attribution/psa/annotation/pa9k_locus_names.csv \
        --out-dir src/bacpredict/visualisations/pa/sampling_and_bias

``--screen-dir`` and ``--annotation`` sit under ``results/``, which is not in the repository, so
both are arguments and the volcano is skipped with a message when they are absent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from adjustText import adjust_text
from matplotlib.lines import Line2D

from bacpredict.apps.pa.plot_sampling_bias_deck import MID, SMALL, SURFACE, _style
from bacpredict.apps.pa.plot_st_size_vs_resistance import BLUE, GRID, INK, INK_SOFT, ORANGE

#: The ten drugs' labelled cohorts, read from ``PROJECT_STATE.md`` §3.8 by two independent routes.
#: ``random`` is the random-holdout arm's ``train / validate / test (whole) / ST155 holdout``, from
#: ``thinned_random_holdout/psaonly/sketchlib_prune_k6/splits/split_manifest.json``; ``st_disjoint``
#: is the ST-disjoint arm's ``train / validate / holdout``, verified off its own written tables.
#: Both partition the same set of called genomes, so their totals must match — see
#: :func:`check_cohort`. ``pct_r`` is the resistant share of the whole drug table, same source.
COHORT: dict[str, dict[str, object]] = {
    "ciprofloxacin": {"random": (4522, 1145, 1393, 123), "st_disjoint": (4482, 1181, 1520), "pct_r": 62.2},
    "ceftazidime": {"random": (4658, 1157, 1472, 205), "st_disjoint": (4718, 1183, 1591), "pct_r": 47.5},
    "meropenem": {"random": (4822, 1203, 1507, 207), "st_disjoint": (4920, 1186, 1633), "pct_r": 43.2},
    "tobramycin": {"random": (3562, 884, 1092, 113), "st_disjoint": (3600, 787, 1264), "pct_r": 35.0},
    "amikacin": {"random": (4030, 967, 1200, 117), "st_disjoint": (4003, 954, 1357), "pct_r": 21.5},
    "aztreonam": {"random": (3490, 884, 1097, 99), "st_disjoint": (3549, 886, 1135), "pct_r": 44.6},
    "cefepime": {"random": (3343, 821, 1019, 182), "st_disjoint": (3481, 778, 1106), "pct_r": 48.7},
    "imipenem": {"random": (3674, 895, 1122, 106), "st_disjoint": (3781, 816, 1200), "pct_r": 63.7},
    "levofloxacin": {"random": (2584, 630, 789, 172), "st_disjoint": (2732, 577, 866), "pct_r": 55.1},
    "piperacillin-tazobactam": {
        "random": (3883, 979, 1199, 106),
        "st_disjoint": (3872, 982, 1313),
        "pct_r": 53.0,
    },
}

#: Genomes in the CABBAGE v2 *P. aeruginosa* cohort that pass QC and carry an annotation, its
#: proteins and an embedding (``PROJECT_STATE.md`` §3.7). Not the sum of :data:`COHORT`: one genome
#: is tested against several drugs.
N_GENOMES = 9044

#: Shown on the volcano beside each hit, in place of the screen's ``locus <id>`` placeholder, where
#: the catalogue has no gene symbol for the node.
UNNAMED = "node {node_id}"


def check_cohort(cohort: dict[str, dict[str, object]] | None = None) -> pd.DataFrame:
    """Collate the per-drug cohort, insisting the two recorded partitions agree.

    Parameters
    ----------
    cohort : dict, optional
        :data:`COHORT`, or a stand-in with the same shape.

    Returns
    -------
    pandas.DataFrame
        One row per drug — ``drug``, ``n``, ``pct_r``, ``n_r``, ``n_s`` — sorted by ``n``,
        largest first.

    Raises
    ------
    ValueError
        If any drug's two partitions sum to different totals. They partition one labelled set, so
        a disagreement means a digit was mistyped on the way in from ``PROJECT_STATE.md``.
    """
    rows, bad = [], []
    for drug, cell in (cohort or COHORT).items():
        a, b = sum(cell["random"]), sum(cell["st_disjoint"])  # type: ignore[arg-type]
        if a != b:
            bad.append(f"{drug}: random {a:,} against ST-disjoint {b:,}")
        pct = float(cell["pct_r"])  # type: ignore[arg-type]
        n_r = int(round(a * pct / 100.0))
        rows.append({"drug": drug, "n": a, "pct_r": pct, "n_r": n_r, "n_s": a - n_r})
    if bad:
        raise ValueError("the two recorded partitions disagree — " + "; ".join(bad))
    return pd.DataFrame(rows).sort_values("n", ascending=False, ignore_index=True)


def cohort_by_drug(table: pd.DataFrame, out_path: Path) -> Path:
    """Draw the labelled cohort per drug, split into resistant and susceptible.

    One bar per drug, resistant first so every bar starts from the same edge and the rates can be
    read down the column. The figure carries no heading: the deck writes one over it in HTML.

    Parameters
    ----------
    table : pandas.DataFrame
        :func:`check_cohort`'s output.
    out_path : pathlib.Path
        Where the PNG is written.

    Returns
    -------
    pathlib.Path
        ``out_path``.
    """
    fig, ax = plt.subplots(figsize=(16.0, 6.4), facecolor=SURFACE)
    _style(ax)
    y = np.arange(len(table))[::-1]
    gap = 26  # genomes, the 2 px of paper that keeps the two fills from touching

    ax.barh(y, table["n_r"], height=0.56, color=ORANGE, zorder=3)
    ax.barh(y, table["n_s"], left=table["n_r"] + gap, height=0.56, color=BLUE, zorder=3)

    halo = [pe.withStroke(linewidth=4.0, foreground=SURFACE)]
    for yi, row in zip(y, table.itertuples(), strict=True):
        ax.text(
            row.n + 150,
            yi,
            f"{row.n:,}",
            ha="left",
            va="center",
            fontsize=MID,
            color=INK,
            zorder=5,
            path_effects=halo,
        )
        ax.text(
            row.n_r - 120,
            yi,
            f"{row.pct_r:.0f}%",
            ha="right",
            va="center",
            fontsize=SMALL,
            color=SURFACE,
            zorder=5,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(table["drug"], fontsize=MID, color=INK)
    ax.set_ylim(-0.75, len(table) - 0.25)
    ax.set_xlim(0, float(table["n"].max()) * 1.09)
    ax.set_xticks([0, 2000, 4000, 6000, 8000])
    ax.set_xticklabels(["0", "2,000", "4,000", "6,000", "8,000"], fontsize=SMALL, color=INK_SOFT)
    ax.xaxis.grid(True, color=GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("genomes with a usable R/S call", fontsize=MID, color=INK_SOFT, labelpad=12)
    ax.legend(
        handles=[
            Line2D([], [], marker="s", ls="none", ms=13, color=ORANGE, label="resistant"),
            Line2D([], [], marker="s", ls="none", ms=13, color=BLUE, label="susceptible"),
        ],
        loc="lower right",
        bbox_to_anchor=(1.0, -0.015),
        frameon=False,
        fontsize=MID,
        labelcolor=INK,
        handletextpad=0.5,
        ncol=2,
        columnspacing=1.6,
    )
    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def read_screen(screen_dir: Path, annotation: Path, drug: str) -> tuple[pd.DataFrame, dict]:
    """Read one drug's effect-size screen and join the catalogue's gene names onto it.

    Parameters
    ----------
    screen_dir : pathlib.Path
        The screen's output directory, holding ``<drug>_effect_size_statistics.{csv,json}``.
    annotation : pathlib.Path
        ``pa9k_locus_names.csv``, which names a node where the catalogue has a symbol for it.
    drug : str
        The drug.

    Returns
    -------
    tuple of (pandas.DataFrame, dict)
        The tested family — the nodes whose division leaves both arms above the floor — and the
        screen's own metadata.
    """
    meta = json.loads((screen_dir / f"{drug}_effect_size_statistics.json").read_text())
    d = pd.read_csv(screen_dir / f"{drug}_effect_size_statistics.csv")
    names = pd.read_csv(annotation).set_index("node_id")
    d = d.join(names[["display_name", "display_name_source"]], on="node_id")
    return d[d["in_family_D"]].copy(), meta


def attribution_volcano(family: pd.DataFrame, meta: dict, out_path: Path) -> Path:
    """Draw the ciprofloxacin variant-group volcano: attribution against evidence.

    x is the upper arm's geometric-mean integrated gradient on the screen's own arcsinh scale, y
    the one-sided Fisher p of the division. The dotted vertical is the median node of the family,
    which is the screen's effect-size floor; the dashed horizontal is the BH threshold. Hits — past
    both — are ringed and named. The figure carries no heading: the deck writes one over it.

    Parameters
    ----------
    family : pandas.DataFrame
        :func:`read_screen`'s first return.
    meta : dict
        Its second.
    out_path : pathlib.Path
        Where the PNG is written.

    Returns
    -------
    pathlib.Path
        ``out_path``.
    """
    scale = float(meta["asinh_scale"])
    floor = float(meta["floors"]["geomean"])
    w = family[family["geomean"].notna()]

    def tx(v):
        return np.arcsinh(np.asarray(v, dtype=float) / scale)

    x, y = tx(w["geomean"].to_numpy()), -np.log10(w["p"].to_numpy())
    hit = w["hit_geomean"].to_numpy()
    bh = -np.log10(float(family.loc[family["padj"] < meta["alpha"], "p"].max()))

    fig, ax = plt.subplots(figsize=(13.2, 6.3), facecolor=SURFACE)
    _style(ax)
    ax.grid(True, color=GRID, lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.scatter(x[~hit], y[~hit], s=16, color=BLUE, alpha=0.32, linewidths=0, zorder=2)
    ax.axvline(float(tx(floor)), color=INK, lw=1.2, ls=(0, (1, 2.4)), zorder=3)
    ax.axhline(bh, color=INK_SOFT, lw=1.2, ls=(0, (4, 3)), zorder=3)
    ax.scatter(x[hit], y[hit], s=150, facecolors=SURFACE, edgecolors=ORANGE, linewidths=2.6, zorder=5)
    ax.scatter(x[hit], y[hit], s=26, color=ORANGE, linewidths=0, zorder=6)

    halo = [pe.withStroke(linewidth=4.0, foreground=SURFACE)]
    texts = []
    for row in w[hit].itertuples():
        label = row.display_name if row.display_name_source != "label" else UNNAMED.format(node_id=row.node_id)
        texts.append(
            ax.text(
                float(tx(row.geomean)),
                -np.log10(row.p),
                label,
                fontsize=SMALL,
                fontweight="bold",
                color=INK,
                zorder=7,
                path_effects=halo,
            )
        )
    adjust_text(
        texts,
        ax=ax,
        expand=(1.7, 2.2),
        force_text=(0.8, 1.2),
        force_static=(0.3, 0.5),
        force_explode=(0.45, 0.7),
        max_move=70,
        time_lim=5,
        arrowprops={"arrowstyle": "-", "color": INK_SOFT, "lw": 0.9, "shrinkA": 1, "shrinkB": 4},
    )

    ticks = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]
    ax.set_xticks([float(np.arcsinh(t / scale)) for t in ticks])
    ax.set_xticklabels(["0", "1e-5", "1e-4", "1e-3", "1e-2"], fontsize=SMALL, color=INK_SOFT)
    lo = min(float(np.percentile(x, 0.2)), float(tx(floor)))
    hi = float(x.max())
    pad = 0.05 * (hi - lo)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-1.0, float(y.max()) * 1.10)
    ax.tick_params(axis="y", labelsize=SMALL)
    ax.set_xlabel(
        "how hard the model leans on the gene  ·  integrated gradient of its upper arm",
        fontsize=MID,
        color=INK_SOFT,
        labelpad=12,
    )
    ax.set_ylabel("evidence that the split is real\n−log10 Fisher p", fontsize=MID, color=INK_SOFT, labelpad=12)
    ax.text(
        float(tx(floor)) - 0.09,
        float(y.max()) * 1.04,
        "median gene",
        ha="right",
        va="top",
        fontsize=SMALL,
        color=INK,
        path_effects=halo,
    )
    ax.text(
        float(x.max()),
        bh + 0.5,
        "significant above this line",
        ha="right",
        va="bottom",
        fontsize=SMALL,
        color=INK_SOFT,
        path_effects=halo,
    )
    ax.text(
        0.0,
        1.035,
        f"{len(w):,} common genes split in two by their attributions  ·  {int(hit.sum())} pass both lines",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=MID,
        color=INK,
    )
    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> None:
    """Draw both figures."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--drug", default="ciprofloxacin")
    ap.add_argument("--screen-dir", type=Path, default=None, help="the effect-size screen's output directory")
    ap.add_argument("--annotation", type=Path, default=None, help="pa9k_locus_names.csv")
    a = ap.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    print(cohort_by_drug(check_cohort(), a.out_dir / "deck_cohort_by_drug.png"))

    if a.screen_dir is None or a.annotation is None:
        print("no --screen-dir/--annotation: the volcano is not drawn (both live outside the repository)")
        return
    family, meta = read_screen(a.screen_dir, a.annotation, a.drug)
    print(attribution_volcano(family, meta, a.out_dir / f"deck_{a.drug}_attribution_volcano.png"))


if __name__ == "__main__":
    main()
