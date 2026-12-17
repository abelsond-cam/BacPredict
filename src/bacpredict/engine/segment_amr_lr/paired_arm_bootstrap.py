"""Is the gap between two arms bigger than the read-out's own sampling noise?

Two arms scored on the **same** held-out genomes differ by some AUROC. That difference is what gets
quoted, and on its own it says nothing: at n = 1,393 the standard error of a single AUROC near 0.88
is of order 0.01, so a 0.003 gap and a 0.03 gap look identical in a table and mean entirely different
things. This resamples the genomes — the same resample for both arms, which is what makes it paired —
and reports the distribution of the difference.

Why paired, and why it matters here
-----------------------------------
The arms being compared are fitted on the same training genomes and scored on the same held-out ones,
and their scores are strongly correlated (they often share most of their features). An unpaired
comparison of two AUROCs would carry the variance of each separately and would be far too
conservative. Resampling the genome index once and scoring both arms on that same resample cancels
the shared component, which is the whole reason the two were run on one split table.

What it does not do
-------------------
- It does **not** resample the fit. The models are fixed; only the evaluation set is resampled. So it
  answers "would this gap survive a different draw of held-out genomes?", not "would it survive a
  different draw of training genomes?" The second question needs refitting, and is a bigger
  experiment.
- It gives a **bootstrap interval, not a test with a controlled error rate** across many comparisons.
  Reading six intervals and keeping the one that excludes zero is selection, not inference.
- A resample that comes out single-class is skipped, not counted. With a very small read-out — ST155
  at n = 123 — that quietly conditions the interval on resamples that kept both classes.

Reading the npz
---------------
Both arm families of ``gene_subset_heads`` write the same three keys per read-out, under their own
prefix: ``<prefix>__<readout>__{ids,prob,label}``. The prefix is ``fixed`` or ``present`` for an
embedding arm (its denominator) and ``onehot`` for a catalogue arm. :func:`load_arm_scores` finds it
rather than being told, so a caller names arms and read-outs, never key strings.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

#: Bootstrap resamples, unless a caller asks for more. 2,000 puts the Monte-Carlo error on a 2.5 %
#: quantile well below the width of any interval these arms produce.
N_BOOT = 2000


def load_arm_scores(npz_path: Path, readout: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one arm's per-genome probabilities for one read-out.

    Parameters
    ----------
    npz_path : pathlib.Path
        An arm's ``*_scores_*.npz``.
    readout : str
        ``holdout``, ``test_thinned`` or ``holdout_st``.

    Returns
    -------
    ids, prob, label : numpy.ndarray
        Sample ids (str), predicted probabilities, 0/1 labels — in the file's own order.

    Raises
    ------
    KeyError
        If no prefix in the file carries this read-out, with the read-outs it does carry.
    """
    z = np.load(npz_path, allow_pickle=True)
    keys = [k for k in z.files if k.endswith(f"__{readout}__ids")]
    if not keys:
        have = sorted({k.split("__")[1] for k in z.files if "__" in k})
        raise KeyError(f"{npz_path} has no read-out {readout!r}; it has {have}")
    if len(keys) > 1:
        raise KeyError(f"{npz_path} has {len(keys)} prefixes for read-out {readout!r}: {keys}. "
                       "Pass a file written by one denominator, or split it first.")
    stem = keys[0][: -len("__ids")]
    return z[f"{stem}__ids"].astype(str), z[f"{stem}__prob"].astype(float), z[f"{stem}__label"].astype(int)


def paired_auroc_difference(
    a_npz: Path,
    b_npz: Path,
    readout: str,
    *,
    n_boot: int = N_BOOT,
    seed: int = 0,
) -> dict:
    """Bootstrap ``AUROC(a) - AUROC(b)`` over the genomes both arms scored.

    The two arms must have scored the **same** genomes with the **same** labels; a mismatch is an
    error rather than an intersection, because an arm silently scoring a different set is exactly the
    failure that makes two AUROCs incomparable.

    Parameters
    ----------
    a_npz, b_npz : pathlib.Path
        The two arms' score files. The difference is reported as ``a - b``.
    readout : str
        Which read-out to compare.
    n_boot : int, optional
        Resamples. Default :data:`N_BOOT`.
    seed : int, optional
        Resampling seed. Default 0.

    Returns
    -------
    dict
        ``auroc_a``, ``auroc_b``, ``delta``, ``ci_low``, ``ci_high``, ``p_two_sided``, ``n``,
        ``n_resamples_used``.

    Raises
    ------
    ValueError
        If the two arms scored different genomes, or disagree on a label.
    """
    ids_a, prob_a, lab_a = load_arm_scores(Path(a_npz), readout)
    ids_b, prob_b, lab_b = load_arm_scores(Path(b_npz), readout)
    if list(ids_a) != list(ids_b):
        only_a, only_b = set(ids_a) - set(ids_b), set(ids_b) - set(ids_a)
        raise ValueError(
            f"the two arms scored different genomes for {readout!r}: "
            f"{len(only_a)} only in {Path(a_npz).name}, {len(only_b)} only in {Path(b_npz).name}"
            + ("" if (only_a or only_b) else " — same set, different order")
        )
    if not np.array_equal(lab_a, lab_b):
        raise ValueError(f"the two arms disagree on the labels for {readout!r}")

    auroc_a, auroc_b = roc_auc_score(lab_a, prob_a), roc_auc_score(lab_a, prob_b)
    rng = np.random.default_rng(seed)
    n = len(lab_a)
    deltas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y = lab_a[idx]
        if y.min() == y.max():  # a single-class resample has no AUROC; skip rather than impute one
            continue
        deltas.append(roc_auc_score(y, prob_a[idx]) - roc_auc_score(y, prob_b[idx]))
    if not deltas:
        raise ValueError(f"every resample of {readout!r} came out single-class (n={n})")
    deltas = np.asarray(deltas)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "readout": readout, "n": n, "n_resamples_used": len(deltas),
        "auroc_a": float(auroc_a), "auroc_b": float(auroc_b), "delta": float(auroc_a - auroc_b),
        "ci_low": float(low), "ci_high": float(high),
        # how often the resampled difference lands on the other side of zero, doubled and capped at 1 (two
        # arms that rank the genomes identically put every resample on zero, and both tails are then 1): a
        # descriptive two-sided bootstrap p, not a controlled error rate across several comparisons
        "p_two_sided": float(min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))),
    }
