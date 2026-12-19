"""How a concatenated layer-1 head divides its weight between the stores it was given.

The concatenated arm fills each gene's slot with its ESM vector and its Bacformer vector end to end
(960 + 960 = 1,920 columns), and fits one ridge head over the pair. That head's weights are the only
place the question *which store is the head actually using?* can be answered, and layer 1 does not
keep them — it keeps the logit. This module refits the head for a named handful of genes and reports,
per store, how much weight it carries and how much of the logit it moves.

Four statistics per store, all read off the **full-fit** head (the one that scores the read-outs),
fitted exactly as :func:`~bacpredict.engine.segment_amr_lr.fit_lr.cross_fit_segment_logits` fits it:

``w_norm``
    The ℓ₂ norm of that store's weights. The columns are standardised before the fit, so a weight is
    "per train standard deviation" and the two stores' weights are on one scale. ``penalty_share`` is
    that norm squared over the sum — how the ridge's budget is spent, since ridge charges ``½‖w‖²``.
``logit_sd`` and ``var_share``
    The spread of that store's own contribution ``z_block @ w_block`` over the train genomes, and its
    share of the logit's variance. A norm says what the head was charged for; this says what the head
    got for it. The two differ whenever a store's columns are correlated among themselves, so both are
    reported. ``cov_share`` is the cross term: ``var(logit) = Σ var(block) + cov_share · var(logit)``,
    and a negative one means the stores' contributions partly cancel.
``half_auroc_holdout``
    The holdout AUROC of that store's contribution alone. Honest — no head saw a holdout genome.
``cosine_to_solo``
    How far the joint head's block has turned from the head fitted on that store alone. Near 1 means
    the joint fit kept the store's own direction; well below means it rotated it to sit beside the
    other store.

**The control that makes the split readable.** A share near a half is not evidence that the ridge is
indifferent: ridge spreads weight across correlated columns, so two stores carrying the *same*
information would also split near evenly. The floor comes from permuting one store's rows among the
genomes that carry the gene, within each split, which destroys that store's gene-specific signal and
keeps its scale, its covariance and the gene's presence/absence pattern exactly. The share the other
store takes under that permutation is what it takes when its partner is noise.

Nothing here is specific to two stores or to 960 columns: a head over *k* stores reports *k* blocks.
Design and argument: ``apps/pa/gene_subset_prediction_methods.md`` §16.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bacpredict.engine.embedding.segment_embedding_extractor import collect_core_subset
from bacpredict.engine.segment_amr_lr.fit_lr import LOGREG_KW, zero_imputed_matrix
from bacpredict.engine.segment_amr_lr.write_per_node_cross_fit_scores import SCORED_SPLITS, sweep_train_band

logger = logging.getLogger(__name__)

#: Rows of the output, one per (node, C, fit, permutation, block). ``half_auroc_<split>`` is this
#: store's contribution alone on that split; ``head_auroc_<split>`` is the whole head's. The splits are
#: layer 1's own :data:`~bacpredict.engine.segment_amr_lr.write_per_node_cross_fit_scores.SCORED_SPLITS`,
#: so the ST holdout is among them: a store whose contribution is lineage must fall there, within a clone.
COLUMNS = (
    "node_id", "c", "n_train_carriers", "fit", "permutation", "block", "block_kind", "block_width",
    "w_norm", "penalty_share", "logit_sd", "var_share", "cosine_to_solo", "pc1_share", "cov_share",
    *(f"half_auroc_{s}" for s in SCORED_SPLITS), *(f"head_auroc_{s}" for s in SCORED_SPLITS),
    "n_hit_iteration_cap",
)


def block_bounds(widths: tuple[int, ...]) -> tuple[slice, ...]:
    """The column slice of each store, laid end to end in the order the locator concatenates them."""
    if not widths or any(w <= 0 for w in widths):
        raise ValueError(f"every block needs a positive width, got {widths}")
    edges = np.cumsum((0, *widths))
    return tuple(slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True))


def block_norms(w: np.ndarray, widths: tuple[int, ...]) -> np.ndarray:
    """Each store's ℓ₂ weight norm. ``w`` is in standardised-column units, so the blocks compare."""
    w = np.asarray(w, dtype=float).ravel()
    if w.size != sum(widths):
        raise ValueError(f"{w.size} weights for blocks of width {widths}")
    return np.array([float(np.linalg.norm(w[b])) for b in block_bounds(widths)])


def block_contributions(z: np.ndarray, w: np.ndarray, widths: tuple[int, ...]) -> np.ndarray:
    """``[n_genomes, n_blocks]``: each store's own part of the logit, ``z_block @ w_block``.

    The parts sum to the logit less its intercept, which is what lets their variances be shares.
    """
    z = np.asarray(z, dtype=float)
    w = np.asarray(w, dtype=float).ravel()
    if z.shape[1] != sum(widths) or w.size != sum(widths):
        raise ValueError(f"z is {z.shape[1]} wide and w is {w.size} long, for blocks {widths}")
    return np.column_stack([z[:, b] @ w[b] for b in block_bounds(widths)])


def variance_shares(contrib: np.ndarray) -> tuple[np.ndarray, float]:
    """Each store's share of the logit's variance, and the cross term; together they sum to 1.

    ``var(Σ_b a_b) = Σ_b var(a_b) + cov``, so the returned shares and ``cov_share`` add to one by
    construction. A negative ``cov_share`` says the stores' contributions partly cancel.
    """
    contrib = np.asarray(contrib, dtype=float)
    total = float(np.var(contrib.sum(axis=1)))
    if not total > 0:
        return np.full(contrib.shape[1], np.nan), float("nan")
    per_block = np.var(contrib, axis=0) / total
    return per_block, float(1.0 - per_block.sum())


def permute_block_rows(x: np.ndarray, bound: slice, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A copy of ``x`` with one block's rows shuffled **within** each group; group ``-1`` is left alone.

    The group is the genome's split, so no permutation moves a vector across a split, and the absent
    genomes (group ``-1``, an all-zero row) stay where they are — the gene's presence/absence pattern
    survives untouched and only its sequence information is destroyed.
    """
    x = np.asarray(x)
    groups = np.asarray(groups)
    if len(groups) != len(x):
        raise ValueError(f"{len(groups)} group labels for {len(x)} genomes")
    out = x.copy()
    for g in np.unique(groups):
        if g == -1:
            continue
        idx = np.flatnonzero(groups == g)
        out[idx, bound] = x[rng.permutation(idx), bound]
    return out


@dataclass
class FittedHead:
    """One gene's full-fit ridge head: the standardised-column weights and what they score."""

    w: np.ndarray
    intercept: float
    scaler: StandardScaler
    n_hit_iteration_cap: int

    def standardise(self, x: np.ndarray) -> np.ndarray:
        """The design matrix in the units the weights are in."""
        return self.scaler.transform(np.asarray(x, dtype=np.float32))

    def logit(self, x: np.ndarray) -> np.ndarray:
        """``intercept + z @ w`` — identical to layer 1's ``score_logit`` at the same ``C``."""
        return self.standardise(x) @ self.w + self.intercept


def fit_head(x_fit: np.ndarray, y_fit: np.ndarray, *, c: float) -> FittedHead:
    """Fit one gene's head on the fit genomes, exactly as layer 1 fits the head that scores the rest."""
    kw = {**LOGREG_KW, "C": c}
    x_fit = np.asarray(x_fit, dtype=np.float32)
    scaler = StandardScaler().fit(x_fit)
    clf = LogisticRegression(**kw).fit(scaler.transform(x_fit), np.asarray(y_fit, dtype=int))
    return FittedHead(w=clf.coef_[0].astype(float), intercept=float(clf.intercept_[0]), scaler=scaler,
                      n_hit_iteration_cap=int(clf.n_iter_[0] >= kw["max_iter"]))


def pc1_shares(z_fit: np.ndarray, widths: tuple[int, ...]) -> np.ndarray:
    """Share of each store's variance on its own leading direction, over the fit genomes.

    Geometry, not signal: a store whose columns move together offers the ridge fewer directions to
    spend on, which is one reason two stores can be charged differently for the same information.
    """
    z_fit = np.asarray(z_fit, dtype=float)
    out = []
    for b in block_bounds(widths):
        block = z_fit[:, b]
        sv = np.linalg.svd(block - block.mean(axis=0), compute_uv=False)
        total = float((sv**2).sum())
        out.append(float(sv[0] ** 2 / total) if total > 0 else float("nan"))
    return np.array(out)


def _auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def _head_rows(
    head: FittedHead,
    *,
    node_id: int,
    c: float,
    n_train_carriers: int,
    fit: str,
    permutation: int,
    widths: tuple[int, ...],
    kinds: tuple[str, ...],
    x_fit: np.ndarray,
    x_by_split: dict[str, tuple[np.ndarray, np.ndarray]],
    pc1: np.ndarray,
    solo_w: dict[int, np.ndarray] | None,
) -> list[dict]:
    """The block rows one fitted head contributes."""
    z_fit = head.standardise(x_fit)
    contrib_fit = block_contributions(z_fit, head.w, widths)
    var_share, cov_share = variance_shares(contrib_fit)
    norms = block_norms(head.w, widths)
    penalty = norms**2
    penalty_share = penalty / penalty.sum() if penalty.sum() > 0 else np.full(len(norms), np.nan)

    head_auroc: dict[str, float] = {}
    half_auroc: dict[str, np.ndarray] = {}
    for name, (x_split, y_split) in x_by_split.items():
        head_auroc[name] = _auroc(y_split, head.logit(x_split))
        contrib = block_contributions(head.standardise(x_split), head.w, widths)
        half_auroc[name] = np.array([_auroc(y_split, contrib[:, i]) for i in range(len(widths))])

    rows = []
    for i, (kind, bound) in enumerate(zip(kinds, block_bounds(widths), strict=True)):
        cos = float("nan")
        if solo_w is not None and i in solo_w:
            a, b = head.w[bound], solo_w[i]
            denom = float(np.linalg.norm(a) * np.linalg.norm(b))
            cos = float(a @ b / denom) if denom > 0 else float("nan")
        rows.append({
            "node_id": int(node_id), "c": float(c), "n_train_carriers": int(n_train_carriers),
            "fit": fit, "permutation": int(permutation), "block": i, "block_kind": kind,
            "block_width": int(widths[i]), "w_norm": float(norms[i]),
            "penalty_share": float(penalty_share[i]), "logit_sd": float(np.std(contrib_fit[:, i])),
            "var_share": float(var_share[i]), "cosine_to_solo": cos, "pc1_share": float(pc1[i]),
            "cov_share": cov_share,
            **{f"half_auroc_{s}": float(half_auroc.get(s, [np.nan] * len(widths))[i])
               for s in SCORED_SPLITS},
            **{f"head_auroc_{s}": head_auroc.get(s, float("nan")) for s in SCORED_SPLITS},
            "n_hit_iteration_cap": head.n_hit_iteration_cap,
        })
    return rows


def measure_node(
    *,
    node_id: int,
    x: np.ndarray,
    y: np.ndarray,
    split: np.ndarray,
    carrier: np.ndarray,
    widths: tuple[int, ...],
    kinds: tuple[str, ...],
    cs: tuple[float, ...],
    permutation_cs: tuple[float, ...],
    n_permutations: int,
    seed: int,
) -> list[dict]:
    """Every row one gene contributes: the joint head, each store alone, and the permutation floors.

    ``x`` is the gene's zero-imputed design matrix over every read genome, the stores' columns end to
    end; ``split`` names each genome's split and ``carrier`` says whether it carries the gene.
    """
    is_fit = split == "train"
    if is_fit.sum() == 0:
        raise ValueError(f"node {node_id}: no train genome to fit on")
    x_fit, y_fit = x[is_fit], y[is_fit]
    x_by_split = {name: (x[split == name], y[split == name])
                  for name in SCORED_SPLITS if (split == name).any()}
    n_train_carriers = int(carrier[is_fit].sum())
    bounds = block_bounds(widths)

    rows: list[dict] = []
    for c in cs:
        joint = fit_head(x_fit, y_fit, c=c)
        pc1 = pc1_shares(joint.standardise(x_fit), widths)
        solo_w: dict[int, np.ndarray] = {}
        for i, bound in enumerate(bounds if len(widths) > 1 else ()):
            solo = fit_head(x_fit[:, bound], y_fit, c=c)
            solo_w[i] = solo.w
            rows += _head_rows(solo, node_id=node_id, c=c, n_train_carriers=n_train_carriers,
                               fit=f"{kinds[i]}_only", permutation=-1, widths=(widths[i],),
                               kinds=(kinds[i],),
                               x_fit=x_fit[:, bound],
                               x_by_split={k: (v[0][:, bound], v[1]) for k, v in x_by_split.items()},
                               pc1=pc1[i : i + 1], solo_w=None)
        rows += _head_rows(joint, node_id=node_id, c=c, n_train_carriers=n_train_carriers, fit="joint",
                           permutation=-1, widths=widths, kinds=kinds, x_fit=x_fit,
                           x_by_split=x_by_split, pc1=pc1, solo_w=solo_w or None)

        if c not in permutation_cs or len(widths) < 2:
            continue
        # The group is the split, and a genome that does not carry the gene is left alone (-1): the
        # permutation destroys the block's sequence signal and nothing else.
        groups = np.where(carrier, pd.factorize(split)[0], -1)
        for i, bound in enumerate(bounds):
            for p in range(n_permutations):
                rng = np.random.default_rng((seed, node_id, i, p, int(c * 1e9)))
                xp = permute_block_rows(x, bound, groups, rng)
                head = fit_head(xp[is_fit], y_fit, c=c)
                rows += _head_rows(
                    head, node_id=node_id, c=c, n_train_carriers=n_train_carriers,
                    fit=f"permuted_{kinds[i]}", permutation=p, widths=widths, kinds=kinds,
                    x_fit=xp[is_fit],
                    x_by_split={k: (xp[split == k], v[1]) for k, v in x_by_split.items()},
                    pc1=pc1, solo_w=None)
    return rows


def run(
    *,
    split_table: Path,
    nuna_assignments: Path,
    embed_dir: Path,
    nodes: list[int],
    cs: tuple[float, ...],
    out_csv: Path,
    permutation_cs: tuple[float, ...] = (),
    n_permutations: int = 0,
    seed: int = 1,
    min_prevalence: float = 0.01,
    store_kind: str = "esm",
    extra_stores: tuple[tuple[Path, str], ...] = (),
    store_dtype: str = "float32",
    species: str | None = None,
) -> pd.DataFrame:
    """Refit the named genes' heads and write the weight split, one row per block."""
    band = sweep_train_band(
        split_table=split_table, nuna_assignments=nuna_assignments, embed_dir=embed_dir,
        min_prevalence=min_prevalence, store_kind=store_kind, extra_stores=tuple(extra_stores),
        species=species, nodes=nodes,
    )
    matrices, read_ids = collect_core_subset(band.locator, band.sweep_ids, set(band.nodes),
                                             store_dtype=store_dtype)
    if not matrices:
        raise RuntimeError(f"none of {nodes} could be read from {embed_dir}")
    kinds = band.locator.store_kinds
    total_width = int(np.asarray(next(iter(matrices.values()))[1]).shape[1])
    per_store, remainder = divmod(total_width, len(kinds))
    if remainder:
        raise RuntimeError(f"a {total_width}-wide vector does not divide evenly between stores {kinds}")
    widths = tuple([per_store] * len(kinds))
    logger.info("%d nodes, %d genomes, blocks %s of widths %s", len(matrices), len(read_ids), kinds, widths)

    split = np.array([band.split_of[s] for s in read_ids])
    y = np.array([band.label_map[s] for s in read_ids], dtype=int)
    rows: list[dict] = []
    for key in sorted(matrices, key=int):
        present_ids, x_present = matrices[key]
        x = zero_imputed_matrix(present_ids, x_present, read_ids, total_width)
        present = set(present_ids)
        carrier = np.array([s in present for s in read_ids], dtype=bool)
        rows += measure_node(node_id=int(key), x=x, y=y, split=split, carrier=carrier, widths=widths,
                             kinds=kinds, cs=cs, permutation_cs=permutation_cs,
                             n_permutations=n_permutations, seed=seed)
        logger.info("node %s done (%d train carriers)", key, int(carrier[split == "train"].sum()))

    frame = pd.DataFrame(rows, columns=list(COLUMNS))
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    logger.info("wrote %d rows to %s", len(frame), out_csv)
    return frame


def main(argv: list[str] | None = None) -> None:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-table", type=Path, required=True)
    p.add_argument("--nuna-assignments", type=Path, required=True)
    p.add_argument("--embed-dir", type=Path, required=True)
    p.add_argument("--store-kind", default="esm")
    p.add_argument("--extra-store", action="append", default=[], metavar="DIR:KIND",
                   help="a further store concatenated onto the first, as layer 1 takes it")
    p.add_argument("--store-dtype", default="float32")
    p.add_argument("--nodes", type=int, nargs="+", required=True)
    p.add_argument("--c", type=float, nargs="+", required=True, help="layer-1 ridge strengths to fit at")
    p.add_argument("--permutation-c", type=float, nargs="*", default=[],
                   help="the strengths at which the permutation floor is measured")
    p.add_argument("--n-permutations", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--min-prevalence", type=float, default=0.01)
    p.add_argument("--species", default=None)
    p.add_argument("--out-csv", type=Path, required=True)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    extra = tuple((Path(s.rsplit(":", 1)[0]), s.rsplit(":", 1)[1]) for s in a.extra_store)
    run(split_table=a.split_table, nuna_assignments=a.nuna_assignments, embed_dir=a.embed_dir,
        nodes=a.nodes, cs=tuple(a.c), out_csv=a.out_csv, permutation_cs=tuple(a.permutation_c),
        n_permutations=a.n_permutations, seed=a.seed, min_prevalence=a.min_prevalence,
        store_kind=a.store_kind, extra_stores=extra, store_dtype=a.store_dtype, species=a.species)


if __name__ == "__main__":
    main()
