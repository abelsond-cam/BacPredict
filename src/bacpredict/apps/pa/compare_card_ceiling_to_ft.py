"""The CARD ceiling against a fine-tune, genome for genome: AUROC of each, their difference, and a paired bootstrap CI.

Reads the ceiling's per-genome probabilities (``<ceiling-dir>/<drug>/card_ceiling_scores_<drug>_<grain>.csv``,
written by :mod:`bacpredict.engine.ref_catalogues.card_rgi_ceiling`) and the fine-tune's own score files
(``<models-dir>/<drug>/eval_scores.npz`` for ``holdout``, ``eval_scores_holdout_st.npz`` for ``holdout_st``).

Both were scored on the genomes of the same ``<drug>_split.csv``, so the two genome sets should be **identical**;
the table says whether they are (``sets_identical``) and whether every shared genome carries the same label
(``labels_agree``). Every number is computed on the shared genomes only, so it is paired by construction; a
mismatch is reported, never silently absorbed.

``delta = ft_auroc − ceiling_auroc``; the CI resamples genomes (the same draw for both scores) and skips
single-class draws, reporting how many were valid. A positive delta means the fine-tune ranks the shared genomes
better than the catalogue does. The measured ceiling is a lower bound on the true one, so a positive delta is weaker
evidence than it looks; a negative one is stronger.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

SCORE_FILES = {"holdout": "eval_scores.npz", "holdout_st": "eval_scores_holdout_st.npz"}


def paired_delta_ci(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, *, n_boot: int = 1000, seed: int = 1,
                    alpha: float = 0.05) -> tuple[float, float, int]:
    """Percentile bootstrap CI of ``AUROC(a) − AUROC(b)`` over the same genome draws → ``(lo, hi, n_valid)``."""
    rng = np.random.default_rng(seed)
    n, stats = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if 0 < y[idx].sum() < n:
            stats.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    if not stats:
        return float("nan"), float("nan"), 0
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), len(stats)


def compare(ceiling_dir: Path, models_dir: Path, grains: list[str], n_boot: int = 1000) -> pd.DataFrame:
    """One row per (drug, grain, ceiling row, split)."""
    out = []
    for drug_dir in sorted(p for p in Path(ceiling_dir).iterdir() if p.is_dir()):
        drug = drug_dir.name
        for grain in grains:
            sc = drug_dir / f"card_ceiling_scores_{drug}_{grain}.csv"
            if not sc.exists():
                continue
            ceil = pd.read_csv(sc, dtype={"Sample": str})
            for split, fname in SCORE_FILES.items():
                f = Path(models_dir) / drug / fname
                if not f.exists():
                    logger.warning("%s %s: no fine-tune scores at %s", drug, split, f)
                    continue
                z = np.load(f)
                ft = pd.DataFrame({"Sample": z["sample_ids"].astype(str), "y_ft": z["y_true"].astype(int),
                                   "p_ft": z["y_prob"].astype(float)})
                if not ft["Sample"].is_unique:
                    raise ValueError(f"{f}: repeated sample_ids")
                for row, c in ceil[ceil["split"] == split].groupby("row", sort=False):
                    m = ft.merge(c[["Sample", "y_true", "y_prob"]], on="Sample", how="inner")
                    y, labels_agree = m["y_ft"].to_numpy(), bool((m["y_ft"] == m["y_true"]).all())
                    rec = {"drug": drug, "grain": grain, "row": row, "split": split, "n_ft": len(ft),
                           "n_ceiling": len(c), "n_shared": len(m),
                           "sets_identical": set(ft["Sample"]) == set(c["Sample"]), "labels_agree": labels_agree,
                           "n_R": int(y.sum())}
                    if labels_agree and 0 < y.sum() < len(y):
                        a, b = roc_auc_score(y, m["p_ft"]), roc_auc_score(y, m["y_prob"])
                        lo, hi, nv = paired_delta_ci(y, m["p_ft"].to_numpy(), m["y_prob"].to_numpy(), n_boot=n_boot)
                        rec |= {"ft_auroc": a, "ceiling_auroc": b, "delta": a - b, "delta_lo": lo, "delta_hi": hi,
                                "n_boot_valid": nv}
                    out.append(rec)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ceiling-dir", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, required=True, help="<drug>/eval_scores*.npz of the fine-tunes")
    p.add_argument("--grains", nargs="+", default=["allele", "family"])
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    df = compare(a.ceiling_dir, a.models_dir, a.grains, a.n_boot)
    df.to_csv(a.out, index=False)
    bad = df[~(df["sets_identical"] & df["labels_agree"])]
    if len(bad):
        logger.warning("%d comparisons are on non-identical genome sets or disagreeing labels — see sets_identical, "
                       "labels_agree", len(bad))
    logger.info("wrote %d comparisons → %s", len(df), a.out)


if __name__ == "__main__":
    main()
