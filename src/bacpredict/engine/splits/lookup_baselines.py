r"""What a lookup alone can predict: the nearest training genome, the lineage label, and a within-lineage null.

A model trained on a cohort is only as impressive as the shortcuts available in it. This module measures
three of them on the same held-out genomes a model is scored on, so "the model learned something" can be
told apart from "the holdout had a near-clone in train".

``nn``
    **Nearest neighbour.** A held-out genome scores the share of its nearest training genomes that are
    resistant, under a genome distance (by default sketchlib core+accessory, each axis divided by its
    largest value over the reference cohort's pairs — PopPUNK's scaling). Every genome tied for nearest
    votes, as in :mod:`bacpredict.engine.splits.holdout_lookup_baseline`, so the score is a share in
    [0, 1] whose AUROC is defined rather than an arbitrary pick among genomes the distance cannot
    separate. The tie rule is :data:`~...nearest_neighbour_call_concordance.TIE_ATOL`, and the tie set
    itself is that module's :func:`nearest_set_scores`, asked for the resistant share instead of the
    concordant one.

``st``
    **Lineage label alone.** A held-out genome scores the resistance rate of its ``st_key`` among training
    genomes — no sequence, no distance, just the lineage name. A lineage with no training genome scores
    the overall training rate, which ties those genomes at the base rate rather than dropping them; so do
    untyped genomes, whose ``st_key`` ends :data:`UNTYPED_SUFFIX` and names no lineage. Both counts are
    reported beside the AUROC.

``nn_same_st`` / ``nn_diff_st``
    The ``nn`` result split by whether the nearest training genome is of the held-out genome's own lineage.
    That separates "found a near-clone" from "transferred across lineages". An untyped held-out genome
    is in neither arm — it has no lineage to share — and is counted separately.

``nn_thinned``
    ``nn`` scored on the holdout's ``thinned_keep`` subset, where the table carries one (the holdout rows
    a CPM thinning would itself have kept). Written only for a thinned table, and not when
    ``holdout_subset`` already restricts the holdout to that subset, where it would merely repeat ``nn``.

**Scoring a subset of the holdout.** ``holdout_subset`` keeps only the named genomes, and then *every*
baseline above — the lookup, the ST label, the two same/different-ST arms and the null — is computed on
them. The holdout is deliberately left unthinned so that a thinned model is scored on exactly the genomes
its unthinned comparator was, which means it holds near-clones of itself; restricting it to one genome per
cluster (``--holdout-keep-from``, a thinned table's ``thinned_keep`` holdout rows) is how the same genomes
can be scored against a thinned and an unthinned training set alike. The training set is **not** touched:
it is whatever the given table holds.

**The within-lineage null.** ``--n-shuffles`` permutations of ``ast_label`` within each ``st_key``, over
train and holdout pooled, recomputing ``nn`` each time. Untyped genomes keep their own labels: they are not
a lineage and must not be shuffled as one. Every lineage keeps its exact R count over train and holdout
together, which is asserted on each draw; what a permutation does move is how those R's are divided
*between* the two splits, so the ``st`` baseline — which reads an ST's rate off train and scores holdout
genomes with it — is **not** invariant under the null, and is reported for each draw rather than used as a
check. The nearest-neighbour tie sets are computed once and only the labels change, so the draws cost no
more than the first.

Calls and splits come from :func:`load_splits` and nowhere else; ``st_key`` from
:func:`load_split_annotation`. A genome the distance source has no sketch for is dropped and counted.
Metrics are :func:`bacpredict.engine.finetune.metrics.compute_full_metrics`, so they are the same
numbers, computed the same way, as every model result in this repo.

Example
-------
::

    python -m bacpredict.engine.splits.lookup_baselines \
        --split-table $SPLITS/ciprofloxacin_split.csv --species paeruginosa --label "arm i tier1" \
        --sketch-npz $OUT/sketchlib/sketchlib_dists.npz --n-shuffles 200 --out-dir $OUT/lookups
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.finetune.metrics import compute_full_metrics
from bacpredict.engine.splits.load_splits import (
    load_split_annotation,
    load_splits,
    load_thinned_split_ids,
)
from bacpredict.engine.splits.nearest_neighbour_call_concordance import (
    ARMS,
    TIE_ATOL,
    load_sources,
    parse_means_dirs,
)

logger = logging.getLogger(__name__)

#: An ``st_key`` ending in this named no lineage: the scheme could not type the genome.
UNTYPED_SUFFIX = ":-"
#: The arm of :data:`ARMS` the nearest-neighbour baseline uses unless told otherwise.
DEFAULT_ARM = "a"
#: The metrics carried out of :func:`compute_full_metrics` into the summary row.
REPORTED = ("auroc", "auprc", "sensitivity", "specificity", "balanced_accuracy", "f1", "prevalence",
            "n_samples")


def _metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """The reported subset of :func:`compute_full_metrics`, plus the confusion matrix flattened."""
    m = compute_full_metrics(y_true, score)
    out = {k: m[k] for k in REPORTED}
    (tn, fp), (fn, tp) = m["confusion_matrix"]
    out.update(tn=tn, fp=fp, fn=fn, tp=tp)
    return out


def nearest_tie_sets(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(tied, n_tied)``: the boolean ``[n_query, n_ref]`` tie-for-nearest mask and its row sums.

    The same rule as :func:`nearest_set_scores`, factored out so a permutation test can reuse one mask
    across every draw instead of recomputing the distances.
    """
    dmin = D.min(axis=1, keepdims=True)
    tied = D <= dmin + TIE_ATOL
    return tied, tied.sum(axis=1)


def resistant_share(tied: np.ndarray, n_tied: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    """Per query: the share of its tied-nearest reference genomes that are resistant."""
    return (tied @ y_ref.astype(np.float64)) / n_tied


def st_rate_scores(
    st_query: np.ndarray,
    st_ref: np.ndarray,
    y_ref: np.ndarray,
    *,
    untyped_suffix: str = UNTYPED_SUFFIX,
) -> tuple[np.ndarray, int, int]:
    """``(score, n_unseen, n_untyped)``: each query's lineage's resistance rate among the reference genomes.

    A lineage with no reference genome, and a genome the scheme could not type, both score the overall
    reference rate — so they tie at the base rate and are never silently dropped. Both counts come back
    so they can be reported beside the AUROC.
    """
    base = float(y_ref.mean())
    typed_ref = ~pd.Series(st_ref).str.endswith(untyped_suffix).to_numpy()
    rates = pd.Series(y_ref[typed_ref]).groupby(pd.Series(st_ref)[typed_ref].to_numpy()).mean()
    untyped = pd.Series(st_query).str.endswith(untyped_suffix).to_numpy()
    score = np.full(len(st_query), base, dtype=np.float64)
    seen = pd.Series(st_query).map(rates)
    hit = seen.notna().to_numpy() & ~untyped
    score[hit] = seen[hit].to_numpy(dtype=np.float64)
    return score, int((~hit & ~untyped).sum()), int(untyped.sum())


def shuffle_within_st(y: np.ndarray, st: np.ndarray, rng: np.random.Generator,
                      *, untyped_suffix: str = UNTYPED_SUFFIX) -> np.ndarray:
    """Permute ``y`` within each lineage of ``st``, leaving untyped genomes' labels where they are.

    Each lineage keeps its exact R count, so anything a lineage label alone could predict survives
    untouched and only the association between a genome's own sequence and its call is destroyed.
    """
    out = y.copy()
    s = pd.Series(st)
    for value, idx in s.groupby(s).groups.items():
        if str(value).endswith(untyped_suffix):
            continue
        pos = np.asarray(idx, dtype=int)
        if pos.size > 1:
            out[pos] = rng.permutation(y[pos])
    return out


def lookup_baselines(
    split_table: str | Path,
    *,
    species: str | None,
    sources: dict,
    arm: str = DEFAULT_ARM,
    n_shuffles: int = 0,
    seed: int = 0,
    label: str = "",
    holdout_subset: Iterable[str] | None = None,
    holdout_subset_from: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(summary, shuffle_draws)`` for one drug's split table.

    ``summary`` carries one row per baseline (``nn``, ``st``, ``nn_same_st``, ``nn_diff_st`` and, for a
    thinned table, ``nn_thinned``) plus, when ``n_shuffles`` is given, the mean and the 2.5/97.5
    percentiles of the within-lineage null as rows ``nn_shuffled`` and ``st_shuffled``.

    ``holdout_subset`` restricts the scored holdout to those genomes before anything is computed, so every
    baseline and the null are on them; ``holdout_subset_from`` names where the subset came from and is
    carried into every row. The training set is untouched.
    """
    split_table = Path(split_table)
    source_key, measure = ARMS[arm]
    if source_key not in sources:
        raise ValueError(f"arm {arm} needs the {source_key!r} source, which was not given")
    src = sources[source_key]

    label_map, train_ids, _validate, holdout_ids = load_splits(split_table, species=species)
    st_map = load_split_annotation(split_table, "st_key", species=species)
    n_holdout_full = len(holdout_ids)
    if holdout_subset is not None:
        keep = set(holdout_subset)
        holdout_ids = [s for s in holdout_ids if s in keep]
        if not holdout_ids:
            raise ValueError(f"{split_table}: the holdout subset selects none of its {n_holdout_full} holdout rows")
    have = set(src.samples)
    train = [s for s in train_ids if s in have]
    hold = [s for s in holdout_ids if s in have]
    n_train_dropped, n_hold_dropped = len(train_ids) - len(train), len(holdout_ids) - len(hold)
    if not train or not hold:
        raise ValueError(f"{split_table}: nothing to score (train={len(train)}, holdout={len(hold)})")

    y_train = np.array([label_map[s] for s in train], dtype=np.int64)
    y_hold = np.array([label_map[s] for s in hold], dtype=np.int64)
    st_train = np.array([st_map.get(s, "") for s in train], dtype=object)
    st_hold = np.array([st_map.get(s, "") for s in hold], dtype=object)

    D = src.distance(measure, hold, train)
    tied, n_tied = nearest_tie_sets(D)
    nn_score = resistant_share(tied, n_tied, y_train)
    mean_nearest = float(D.min(axis=1).mean())
    del D
    # Only a typed genome has a lineage to share, so an untyped one is in neither the same-ST nor the
    # cross-ST arm: it would otherwise be pooled with genuine cross-lineage transfer and inflate it.
    hold_typed = ~pd.Series(st_hold.astype(str)).str.endswith(UNTYPED_SUFFIX).to_numpy()
    nearest_is_own_st = np.array(
        [bool(hold_typed[i] and (st_train[tied[i]] == st_hold[i]).any()) for i in range(len(hold))]
    )
    st_score, n_unseen, n_untyped = st_rate_scores(st_hold, st_train, y_train)

    common = {"label": label, "split_table": str(split_table), "arm": arm, "measure": measure,
              "n_train": len(train), "n_train_dropped": n_train_dropped,
              "n_holdout_dropped": n_hold_dropped, "share_R_train": float(y_train.mean()),
              "holdout_subset_from": holdout_subset_from,
              "n_holdout_before_subset": n_holdout_full}
    rows = [
        {**common, "baseline": "nn", "subset": "holdout", **_metrics(y_hold, nn_score),
         "mean_nearest_distance": mean_nearest,
         "share_with_tie": float((n_tied > 1).mean()), "nearest_set_mean": float(n_tied.mean()),
         "n_holdout_typed": int(hold_typed.sum()),
         "share_nearest_own_st": float(nearest_is_own_st[hold_typed].mean()) if hold_typed.any()
         else float("nan")},
        {**common, "baseline": "st", "subset": "holdout", **_metrics(y_hold, st_score),
         "n_holdout_unseen_st": n_unseen, "n_holdout_untyped": n_untyped,
         "n_train_st": int(pd.Series(st_train)[~pd.Series(st_train).str.endswith(UNTYPED_SUFFIX)].nunique())},
    ]
    for name, mask in (("nn_same_st", nearest_is_own_st & hold_typed),
                       ("nn_diff_st", ~nearest_is_own_st & hold_typed)):
        if mask.sum() >= 2 and len(np.unique(y_hold[mask])) == 2:
            rows.append({**common, "baseline": name, "subset": "holdout",
                         **_metrics(y_hold[mask], nn_score[mask])})
        else:
            rows.append({**common, "baseline": name, "subset": "holdout", "n_samples": int(mask.sum()),
                         "auroc": float("nan")})

    try:
        thinned = [s for s in load_thinned_split_ids(split_table, "holdout", species=species) if s in have]
    except ValueError:
        thinned = []
    if thinned and holdout_subset is None:
        keep = np.array([s in set(thinned) for s in hold])
        rows.append({**common, "baseline": "nn_thinned", "subset": "holdout_thinned_keep",
                     **_metrics(y_hold[keep], nn_score[keep]),
                     "share_nearest_own_st": float(nearest_is_own_st[keep & hold_typed].mean())
                     if (keep & hold_typed).any() else float("nan")})

    draws = pd.DataFrame()
    if n_shuffles > 0:
        rng = np.random.default_rng(seed)
        n_tr = len(train)
        y_all = np.concatenate([y_train, y_hold])
        st_all = np.concatenate([st_train, st_hold])
        nn_auroc, st_auroc = [], []
        for _ in range(n_shuffles):
            y_p = shuffle_within_st(y_all, st_all, rng)
            assert_preserves_strata(y_all, y_p, st_all)
            yt, yh = y_p[:n_tr], y_p[n_tr:]
            nn_auroc.append(_metrics(yh, resistant_share(tied, n_tied, yt))["auroc"])
            st_auroc.append(_metrics(yh, st_rate_scores(st_hold, st_train, yt)[0])["auroc"])
        draws = pd.DataFrame({"label": label, "draw": np.arange(n_shuffles),
                              "nn_auroc": nn_auroc, "st_auroc": st_auroc})
        for name, vals in (("nn_shuffled", nn_auroc), ("st_shuffled", st_auroc)):
            v = np.asarray(vals, dtype=float)
            rows.append({**common, "baseline": name, "subset": "holdout", "n_samples": len(hold),
                         "n_shuffles": n_shuffles, "auroc": float(np.nanmean(v)),
                         "auroc_lo": float(np.nanpercentile(v, 2.5)),
                         "auroc_hi": float(np.nanpercentile(v, 97.5)),
                         "auroc_sd": float(np.nanstd(v))})
    return pd.DataFrame(rows), draws


def assert_preserves_strata(y: np.ndarray, permuted: np.ndarray, st: np.ndarray,
                            *, untyped_suffix: str = UNTYPED_SUFFIX) -> None:
    """The gate on a draw: every lineage holds the same number of resistant genomes it held before.

    This is what the null claims and all it claims — labels are exchangeable *within* a lineage, so a
    lineage's own resistance rate over train and holdout together is fixed and only its genomes' identities
    move. It is an exact statement about the permutation, checked exactly.

    What it deliberately does not claim is that the ``st`` baseline is unchanged. That baseline reads a
    lineage's rate off the **train** genomes alone and scores **holdout** genomes with it, and a
    permutation does move labels across that boundary; its AUROC under the null is therefore a result to
    report, not an invariant to assert.
    """
    if permuted.sum() != y.sum():
        raise AssertionError(f"the permutation changed the total R count: {y.sum()} -> {permuted.sum()}")
    s = pd.Series(st)
    untyped = s.str.endswith(untyped_suffix).to_numpy()
    if not np.array_equal(permuted[untyped], y[untyped]):
        raise AssertionError("the permutation moved an untyped genome's label; untyped is not a lineage")
    before = pd.Series(y[~untyped]).groupby(s[~untyped].to_numpy()).sum()
    after = pd.Series(permuted[~untyped]).groupby(s[~untyped].to_numpy()).sum()
    bad = before[before != after]
    if len(bad):
        raise AssertionError(
            f"the permutation changed the R count of {len(bad)} lineage(s), e.g. "
            f"{bad.index[0]}: {int(before[bad.index[0]])} -> {int(after[bad.index[0]])}"
        )


def main(argv: list[str] | None = None) -> int:
    """Write the lookup baselines, and the within-lineage null, for one drug's split table."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-table", required=True, type=Path)
    ap.add_argument("--species", default=None)
    ap.add_argument("--label", default="", help="a name for this cell, carried into every output row")
    ap.add_argument("--sketch-npz", type=Path, default=None)
    ap.add_argument("--means-dir", action="append", default=None, metavar="KEY=PATH")
    ap.add_argument("--arm", default=DEFAULT_ARM, choices=sorted(ARMS))
    ap.add_argument("--holdout-keep-from", type=Path, default=None,
                    help="a thinned split table: score only its thinned_keep holdout rows (the thinned test set)")
    ap.add_argument("--n-shuffles", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sources = load_sources(args.sketch_npz, parse_means_dirs(args.means_dir))
    subset = None
    if args.holdout_keep_from is not None:
        subset = load_thinned_split_ids(args.holdout_keep_from, "holdout", species=args.species)
        logger.info("scoring %d of the holdout, as flagged thinned_keep in %s", len(subset), args.holdout_keep_from)
    summary, draws = lookup_baselines(
        args.split_table, species=args.species, sources=sources, arm=args.arm,
        n_shuffles=args.n_shuffles, seed=args.seed, label=args.label,
        holdout_subset=subset, holdout_subset_from=str(args.holdout_keep_from or ""),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = (args.label or args.split_table.stem).replace("/", "_").replace(" ", "_")
    summary.to_csv(args.out_dir / f"{stem}_lookup_summary.csv", index=False)
    if not draws.empty:
        draws.to_csv(args.out_dir / f"{stem}_shuffle_draws.csv", index=False)
    (args.out_dir / f"{stem}_lookup.json").write_text(
        json.dumps({"split_table": str(args.split_table), "species": args.species, "arm": args.arm,
                    "n_shuffles": args.n_shuffles, "seed": args.seed,
                    "rows": summary.to_dict(orient="records")}, indent=2, default=float)
    )
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        cols = [c for c in ["baseline", "n_samples", "prevalence", "auroc", "auroc_lo", "auroc_hi",
                            "auprc", "share_nearest_own_st", "share_with_tie"] if c in summary.columns]
        print(summary[cols].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
