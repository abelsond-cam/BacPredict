r"""Why does a near-chance gene help? Split a two-gene arm into its two genes' contributions.

*gyrB* discriminates barely above chance on its own and adds several points of AUROC when it joins
*gyrA* — in **both** the ESM and the one-hot representation (`PROJECT_STATE.md` §3.11). "Weak alone,
useful in combination" is the descriptive signature of **suppression**, but it is not its definition,
and at least two different mechanisms produce it. This module computes the quantities that tell them
apart, because the increment on its own cannot.

The two accounts
----------------
Write the joint model's logit as a sum of per-gene partial scores — which is exact, because the
concatenated head is linear in each gene's block::

    logit(g) = s_A(g) + s_B(g) + const,     s_X(g) = Σ_{k ∈ block X} β_k · z_k(g)

**Complementarity (no suppression).** *gyrB* carries weak but genuine phenotype signal of its own,
nearly orthogonal to *gyrA*'s. The joint model uses it the same way the *gyrB*-only model does, and
*gyrA*'s own contribution is unchanged by its arrival. Adding a weak independent predictor to a strong
one raises AUROC with no suppression anywhere.

**Suppression (Horst 1941; Conger 1974).** *gyrB* is used to **remove variance from *gyrA* that is not
phenotype** — lineage, assembly batch, an embedding artefact. Its defining consequence is that
*gyrA*'s predictive validity **increases** when *gyrB* enters, and its signature is that the direction
the joint model uses for *gyrB* is not the direction that predicts the phenotype marginally.

What is computed, and which account each number favours
--------------------------------------------------------
All on the held-out genomes, from one joint fit and two solo fits on the same train split:

=================================  ===============================================================
``auroc_a_solo`` / ``auroc_a_joint``  ⚠ **reported, and near-vacuous.** The textbook statement of
                                      suppression is that *gyrA*'s standardised **coefficient** grows,
                                      and that does not show up here: where a gene's block has one
                                      informative direction, its partial score inside the joint model
                                      is a rescaling of its solo score, and AUROC is invariant to
                                      that. Measured on a synthetic cohort built to be textbook
                                      suppression, it moves by 0.003 while the joint model goes from
                                      0.64 to 1.00. Do not read it as the discriminator.
``auroc_b_solo`` / ``auroc_b_joint``  the same for *gyrB* — and ``auroc_b_joint`` is the cleaner of
                                      the two discriminators, because the joint fit's orientation is
                                      pinned by the phenotype. **Complementarity** keeps it above 0.5
                                      and near ``auroc_b_solo``: the joint model uses *gyrB* the way
                                      *gyrB* works alone. **Suppression** drives it to ≈ 0.5 or below:
                                      *gyrB*'s partial score predicts nothing by itself and the model
                                      still wants it, which is only possible if it is cancelling
                                      something in *gyrA*.
``corr_solo_a_b``                     Pearson *r* between the two genes' **solo** scores. Suppression
                                      requires the suppressor to correlate with what it suppresses:
                                      *r* ≈ 0 rules it out and leaves complementarity.
``rho_within_class``                  Pearson *r* between the two genes' solo scores **within** a
                                      class, pooled. This is the quantity the arithmetic below takes,
                                      and it is what the overall correlation is not: two predictors of
                                      the same outcome correlate through the outcome, which says
                                      nothing about whether one can sharpen the other. ⚠ **Its sign
                                      matters, relative to the two solo AUROCs.** Flipping a score
                                      flips its ``d'`` and ρ together and leaves the arithmetic
                                      unchanged, so what is read is the sign of ``ρ·d'_A·d'_B``:
                                      negative is the enhancing sign. Only when a gene sits exactly at
                                      chance (``d' = 0``) is its orientation arbitrary and the
                                      arithmetic a function of ρ² alone — which is the case the
                                      synthetic suppression cohort is built to be, and not the case
                                      of a gene measurably above chance.
``auroc_binormal_at_rho``             the same binormal yardstick **evaluated at the measured ρ**
                                      rather than at zero. Observed ≈ this, and far above
                                      ``auroc_independent_binormal``, says the gain is explained by
                                      the two genes' within-class correlation — i.e. linearly, with
                                      no interaction.
``corr_b_joint_vs_solo``              ⚠ **reported, not a discriminator.** Its sign inherits the
                                      arbitrary orientation of a near-chance solo fit, so it flips
                                      between runs that are otherwise identical.
``auroc_joint``                       the joint model, as a check against the arm's own table.
``auroc_stacked_solo_scores``         the yardstick below with no distributional assumption: a
                                      two-feature logistic on the two genes' solo scores, fitted on
                                      **validate** and read on the read-out. It is *a* fitted linear
                                      combination (maximum likelihood, out of sample), so a lower
                                      bound on what the best one reaches — and it is neither the
                                      pooled-mean head nor the concatenation head. ⚠ The joint model is **not** combining two fixed
                                      scores — it refits over both genes' full blocks — so the gap
                                      between this and ``auroc_joint`` is the value of re-choosing
                                      the direction *inside* each gene, and is not evidence of
                                      anything passing *between* them.
``auroc_stacked_b_permuted``          the same two-score stack with gene B's score **permuted within
                                      phenotype class**, in the genomes the stack is fitted on and in
                                      the read-out, averaged over ``n_perm`` permutations
                                      (``_lo`` / ``_hi``: their 2.5th and 97.5th percentiles). The
                                      permutation keeps each gene's class-conditional distribution
                                      exactly and destroys every within-class dependence between the
                                      two, so this is **conditional independence given the phenotype
                                      with nothing assumed about shape** — the assumption-free
                                      replacement for both binormal yardsticks below.
``gain_b_own_distribution``           ``auroc_stacked_b_permuted − auroc_a_solo``: what gene B's own
                                      distribution contributes when it is independent of gene A
                                      within a class.
``gain_within_class_dependence``      ``auroc_stacked_solo_scores − auroc_stacked_b_permuted``: what
                                      the two genes' joint structure within a class adds on top — of
                                      any form, not only a correlation. ``p_perm`` is the share of
                                      permutations that reach the observed stack. The two gains sum
                                      to the stack's gain over gene A alone, exactly.
``rho_within_class_neg`` / ``_pos``   the within-class correlation of the two solo scores in each
                                      class separately. The binormal yardsticks assume the two are
                                      equal; a large difference is one way they fail.
``auroc_independent_binormal``        what the joint AUROC would be if the two scores were
                                      **conditionally independent given the label**, under a binormal
                                      model: ``d' = √(d'_A² + d'_B²)``. ⚠ An assumption-laden
                                      heuristic, not a measurement — equal conditional variances and
                                      normality, neither of which is checked. Quoted only to say
                                      whether the observed joint is near or far from the
                                      independent-addition baseline.
=================================  ===============================================================

**Which three actually separate the accounts**, verified on synthetic cohorts built to be each
(``tests/apps/pa/test_decompose_two_gene_arm.py``): **|ρ|** (0.02 against 0.98), **``auroc_b_joint``**
(0.60 against 0.51 — chance, while the joint model reaches 1.00), and **the two yardsticks against the
observed joint** (complementarity: independent 0.853, at-ρ 0.852, observed 0.852 — all three agree;
suppression: independent 0.637, at-ρ 0.956, observed 1.000 — only the ρ-aware one is anywhere near).

⚠ **None of these is a test with a controlled error rate**, and none of them is causal. They
discriminate between two descriptions of one fitted model. A third account — that *gyrB*'s embedding
is partly a lineage marker and the joint model is using it as one — would look like suppression here,
because lineage is exactly the kind of non-phenotype variance a suppressor removes. Separating *that*
needs the within-lineage read-out, not this decomposition.

Reproduce
---------
::

    python -m bacpredict.apps.pa.decompose_two_gene_arm \
        --split-table .../sketchlib_prune_k6/splits/ciprofloxacin_split.csv \
        --nuna-parquet .../nuna_assignments_L7n00.parquet \
        --embed-dir .../esm_with_pseudogenes \
        --hit-tags .../ardap_hit_tags.parquet --calls .../ardap_calls.parquet \
        --drug ciprofloxacin --node-a 1762 --node-b 3116 --gene-a gyrA --gene-b gyrB \
        --out .../gene_subset_heads/two_gene_decomposition_ciprofloxacin.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
from bacpredict.engine.segment_amr_lr.fit_lr import LOGREG_KW
from bacpredict.engine.segment_amr_lr.node_set_mean_lr import build_set_mean_features
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids

logger = logging.getLogger(__name__)


def _binormal_auroc_if_independent(auroc_a: float, auroc_b: float) -> float:
    """Joint AUROC two scores would reach if conditionally independent, under a binormal model.

    ``AUROC = Φ(d'/√2)``, so ``d' = √2 · Φ⁻¹(AUROC)``; independent evidence adds in quadrature.

    ⚠ Assumes normality and equal conditional variances, and neither is checked here. It is a
    yardstick for "near or far from independent addition", not a measurement.
    """
    d_a = np.sqrt(2.0) * norm.ppf(np.clip(auroc_a, 1e-6, 1 - 1e-6))
    d_b = np.sqrt(2.0) * norm.ppf(np.clip(auroc_b, 1e-6, 1 - 1e-6))
    return float(norm.cdf(np.hypot(d_a, d_b) / np.sqrt(2.0)))


def _binormal_auroc_at_rho(auroc_a: float, auroc_b: float, rho: float) -> float:
    r"""Joint AUROC of the best linear combination of two scores with within-class correlation ``rho``.

    This is the general form of :func:`_binormal_auroc_if_independent`, and the one that makes
    "more than the weak gene predicts on its own" precise. Under multivariate normality with a common
    within-class covariance, the optimal linear combination reaches (Su & Liu, 1993)

    .. math::

        d'^2 \;=\; \frac{d_A^2 + d_B^2 - 2\rho\, d_A d_B}{1 - \rho^2},
        \qquad d_X = \sqrt{2}\,\Phi^{-1}(\mathrm{AUROC}_X)

    with :math:`\rho` the correlation of the two scores **within** a class, not overall (Cochran,
    1964, for the linear discriminant). Take both solo scores oriented so that :math:`d_A \ge d_B > 0`.
    The excess over quadrature is
    :math:`\rho\,[(d_A^2 + d_B^2)\rho - 2 d_A d_B] / (1 - \rho^2)`, and the weak gene's weight is
    :math:`\propto d_B - \rho\, d_A`, which cuts :math:`\rho` into four regions:

    - :math:`\rho = 0` — conditional independence. The formula collapses to quadrature,
      :math:`d'^2 = d_A^2 + d_B^2`: each gene's evidence simply adds, and a near-chance gene adds
      almost nothing.
    - :math:`\rho < 0` — **enhancement** (Currie & Korabinski, 1984; "cooperative" or "reciprocal"
      suppression in the older taxonomy). Both weights positive, the two genes' within-class errors
      oppose, and the combination beats quadrature.
    - :math:`0 < \rho < d_B / d_A` — **redundancy**. Both weights positive and the combination falls
      *short* of quadrature: part of what the weak gene says, the strong one has already said.
    - :math:`d_B / d_A < \rho < 2 d_A d_B / (d_A^2 + d_B^2)` — the weak gene's weight turns negative
      (net suppression) and the combination is still below quadrature.
    - :math:`\rho > 2 d_A d_B / (d_A^2 + d_B^2)` — negative weight **and** above quadrature. With
      :math:`d_B \to 0` both thresholds go to zero and the gain is exactly :math:`1/(1-\rho^2)` in
      :math:`d'^2`, from a gene that predicts nothing at all: **classical suppression** (Horst, 1941).

    So the sign of :math:`\rho` is not a detail. The same :math:`|\rho|` predicts a gain on one side of
    zero and none, or a loss, on the other.

    ⚠ Binormal, equal within-class covariance, and the optimal linear combination — none of which is
    checked. It is the yardstick the observed joint AUROC is read against, not a measurement of it.
    """
    d_a = np.sqrt(2.0) * norm.ppf(np.clip(auroc_a, 1e-6, 1 - 1e-6))
    d_b = np.sqrt(2.0) * norm.ppf(np.clip(auroc_b, 1e-6, 1 - 1e-6))
    rho = float(np.clip(rho, -0.999, 0.999))
    d2 = (d_a ** 2 + d_b ** 2 - 2 * rho * d_a * d_b) / (1 - rho ** 2)
    return float(norm.cdf(np.sqrt(max(d2, 0.0)) / np.sqrt(2.0)))


def _pooled_within_class_corr(x: np.ndarray, y: np.ndarray, labels: np.ndarray) -> float:
    """Correlation of two scores **within** a class, pooled over classes.

    The overall correlation of two predictors of the same outcome is dominated by the outcome itself
    and says nothing about whether one can sharpen the other. Centring each class first removes that,
    and what remains is the quantity :func:`_binormal_auroc_at_rho` takes.
    """
    xc, yc = np.asarray(x, dtype=float).copy(), np.asarray(y, dtype=float).copy()
    for cls in np.unique(labels):
        m = labels == cls
        xc[m] -= xc[m].mean()
        yc[m] -= yc[m].mean()
    return float(np.corrcoef(xc, yc)[0, 1])


def _permute_within_class(scores: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Shuffle ``scores`` among the genomes of each class, leaving every class's own distribution intact.

    What it destroys is the pairing between this score and anything else measured on the same genome —
    which is exactly the within-class dependence a conditional-independence null has to remove, and nothing
    more: the score's distribution in each class, and so its own AUROC, are unchanged.
    """
    out = np.asarray(scores, dtype=float).copy()
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        out[idx] = out[rng.permutation(idx)]
    return out


def _class_corr(x: np.ndarray, y: np.ndarray, labels: np.ndarray, cls: int) -> float:
    """Correlation of two scores inside one class; NaN when either is constant there."""
    m = labels == cls
    if m.sum() < 3 or np.ptp(x[m]) == 0 or np.ptp(y[m]) == 0:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def _fit(x_train: np.ndarray, y_train: np.ndarray, c: float | None) -> tuple[StandardScaler, LogisticRegression]:
    """Standardise on train, then the pinned logistic head at ``c`` (or the pinned ``C``)."""
    scaler = StandardScaler().fit(x_train)
    kw = {**LOGREG_KW, **({"C": c} if c is not None else {})}
    model = LogisticRegression(**kw).fit(scaler.transform(x_train), y_train)
    return scaler, model


def decompose(
    frame_a: pd.DataFrame,
    frame_b: pd.DataFrame,
    label_map: dict[str, int],
    train_ids: list[str],
    eval_ids: list[str],
    *,
    stack_ids: list[str] | None = None,
    c: float | None = None,
    n_perm: int = 0,
    perm_seed: int = 0,
) -> dict:
    """Fit gene A alone, gene B alone and the two concatenated; split the joint logit by gene.

    Parameters
    ----------
    frame_a, frame_b : pandas.DataFrame
        Each gene's features, indexed by Sample. Any width; the two need not match.
    label_map : dict
        ``Sample -> 0/1``.
    train_ids, eval_ids : list of str
        Fit on ``train_ids``; every number below is on ``eval_ids``.
    stack_ids : list of str, optional
        Where the two-score stacker is fitted — ``validate``, never train (the base models' train
        scores are in-sample and would hand the stacker overfitted inputs) and never a read-out.
    c : float, optional
        Inverse L2 strength for all three fits. ``None`` keeps the pinned value. One value for all
        three, so a difference between them is not a difference in penalty.
    n_perm : int
        Within-class permutations of gene B's score for the conditional-independence null. ``0`` (the
        default) skips it and leaves its fields NaN. Needs ``stack_ids``: the null refits the stack.
    perm_seed : int
        Seed of the permutations. They draw from their own generator, so no other output moves with it.

    Returns
    -------
    dict
        The quantities named in the module docstring, plus the split sizes.
    """
    shared = [s for s in frame_a.index if s in frame_b.index]
    tr = [s for s in train_ids if s in set(shared)]
    ev = [s for s in eval_ids if s in set(shared)]
    y_tr = np.array([label_map[s] for s in tr], dtype=int)
    y_ev = np.array([label_map[s] for s in ev], dtype=int)

    a_tr, a_ev = frame_a.loc[tr].to_numpy(float), frame_a.loc[ev].to_numpy(float)
    b_tr, b_ev = frame_b.loc[tr].to_numpy(float), frame_b.loc[ev].to_numpy(float)

    sc_a, m_a = _fit(a_tr, y_tr, c)
    sc_b, m_b = _fit(b_tr, y_tr, c)
    s_a_solo = sc_a.transform(a_ev) @ m_a.coef_.ravel()
    s_b_solo = sc_b.transform(b_ev) @ m_b.coef_.ravel()

    # The exact version of the binormal yardstick: the best linear combination of the two genes' SOLO
    # scores, with no distributional assumption at all. The gap between this and the joint refit is
    # what cannot be had by combining two fixed per-gene scores, however cleverly — it is the value of
    # re-choosing the direction inside each gene's own block.
    auroc_stacked = float("nan")
    perm_aurocs = np.empty(0)
    if stack_ids:
        st = [s for s in stack_ids if s in set(shared)]
        if st and len({label_map[s] for s in st}) == 2:
            y_st = np.array([label_map[s] for s in st], dtype=int)
            st_a, st_b = frame_a.loc[st].to_numpy(float), frame_b.loc[st].to_numpy(float)
            stack_tr = np.column_stack([sc_a.transform(st_a) @ m_a.coef_.ravel(),
                                        sc_b.transform(st_b) @ m_b.coef_.ravel()])
            sc_st, m_st = _fit(stack_tr, y_st, c=None)  # 2 features: the pinned C is not a constraint
            auroc_stacked = float(roc_auc_score(
                y_ev, sc_st.transform(np.column_stack([s_a_solo, s_b_solo])) @ m_st.coef_.ravel()
            ))
            # The conditional-independence null. Gene B's score is permuted within class in BOTH places the
            # stack sees it: where it is fitted, so its weights are the ones independence would give, and
            # where it is read. Permuting only the read-out would score weights tuned to a dependence the
            # read-out no longer has.
            if n_perm > 0:
                rng = np.random.default_rng(perm_seed)
                perm_aurocs = np.empty(n_perm)
                for i in range(n_perm):
                    b_st = _permute_within_class(stack_tr[:, 1], y_st, rng)
                    b_ev_perm = _permute_within_class(s_b_solo, y_ev, rng)
                    sc_p, m_p = _fit(np.column_stack([stack_tr[:, 0], b_st]), y_st, c=None)
                    perm_aurocs[i] = roc_auc_score(
                        y_ev, sc_p.transform(np.column_stack([s_a_solo, b_ev_perm])) @ m_p.coef_.ravel()
                    )

    joint_tr = np.hstack([a_tr, b_tr])
    joint_ev = np.hstack([a_ev, b_ev])
    sc_j, m_j = _fit(joint_tr, y_tr, c)
    z_ev = sc_j.transform(joint_ev)
    beta = m_j.coef_.ravel()
    cut = a_tr.shape[1]
    # exact, because the head is linear in the concatenated vector: logit = s_a + s_b + intercept
    s_a_joint = z_ev[:, :cut] @ beta[:cut]
    s_b_joint = z_ev[:, cut:] @ beta[cut:]

    auroc_a_solo = float(roc_auc_score(y_ev, s_a_solo))
    auroc_b_solo = float(roc_auc_score(y_ev, s_b_solo))
    rho_within = _pooled_within_class_corr(s_a_solo, s_b_solo, y_ev)
    nan = float("nan")
    has_perm = perm_aurocs.size > 0
    perm_mean = float(perm_aurocs.mean()) if has_perm else nan
    return {
        "auroc_stacked_b_permuted": perm_mean,
        "auroc_stacked_b_permuted_lo": float(np.percentile(perm_aurocs, 2.5)) if has_perm else nan,
        "auroc_stacked_b_permuted_hi": float(np.percentile(perm_aurocs, 97.5)) if has_perm else nan,
        "gain_b_own_distribution": perm_mean - auroc_a_solo,
        "gain_within_class_dependence": auroc_stacked - perm_mean,
        "p_perm": float((1 + (perm_aurocs >= auroc_stacked).sum()) / (1 + perm_aurocs.size)) if has_perm else nan,
        "n_perm": int(perm_aurocs.size),
        "rho_within_class_neg": _class_corr(s_a_solo, s_b_solo, y_ev, 0),
        "rho_within_class_pos": _class_corr(s_a_solo, s_b_solo, y_ev, 1),
        "n_train": len(tr), "n_eval": len(ev), "n_eval_pos": int(y_ev.sum()),
        "n_features_a": int(a_tr.shape[1]), "n_features_b": int(b_tr.shape[1]), "c": c,
        "auroc_a_solo": auroc_a_solo,
        "auroc_a_joint": float(roc_auc_score(y_ev, s_a_joint)),
        "auroc_b_solo": auroc_b_solo,
        "auroc_b_joint": float(roc_auc_score(y_ev, s_b_joint)),
        "auroc_joint": float(roc_auc_score(y_ev, s_a_joint + s_b_joint)),
        "auroc_independent_binormal": _binormal_auroc_if_independent(auroc_a_solo, auroc_b_solo),
        "auroc_stacked_solo_scores": auroc_stacked,
        "rho_within_class": rho_within,
        "auroc_binormal_at_rho": _binormal_auroc_at_rho(auroc_a_solo, auroc_b_solo, rho_within),
        "corr_solo_a_b": float(np.corrcoef(s_a_solo, s_b_solo)[0, 1]),
        "corr_b_joint_vs_solo": float(np.corrcoef(s_b_joint, s_b_solo)[0, 1]),
        "corr_a_joint_vs_solo": float(np.corrcoef(s_a_joint, s_a_solo)[0, 1]),
        "corr_joint_a_b": float(np.corrcoef(s_a_joint, s_b_joint)[0, 1]),
    }


def _esm_frame(node: int, sample_ids: list[str], assignments, embed_dir: Path) -> pd.DataFrame:
    """One node's ESM vectors, zero where the genome lacks it — the arms' own `fixed` rule."""
    return build_set_mean_features(
        sample_ids, assignments, embed_dir, store_kind="esm", nodes=[node], denominator="fixed"
    ).frame


def build_parser() -> argparse.ArgumentParser:
    """CLI for the two-gene decomposition, run on both representations at once."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-table", type=Path, required=True)
    p.add_argument("--nuna-parquet", type=Path, required=True)
    p.add_argument("--embed-dir", type=Path, required=True)
    p.add_argument("--hit-tags", type=Path, required=True)
    p.add_argument("--calls", type=Path, required=True, dest="calls_table")
    p.add_argument("--drug", required=True)
    p.add_argument("--node-a", type=int, required=True, help="Nuna node of the strong gene, e.g. gyrA 1762.")
    p.add_argument("--node-b", type=int, required=True, help="Nuna node of the weak gene, e.g. gyrB 3116.")
    p.add_argument("--gene-a", required=True, help="Its ARDaP gene name, e.g. gyrA.")
    p.add_argument("--gene-b", required=True, help="The weak gene's ARDaP name, e.g. gyrB.")
    p.add_argument("--c", type=float, default=None,
                   help="One inverse L2 strength for all three fits of a representation. Default: the "
                        "pinned C. Pass the value that representation's arms selected on validate.")
    p.add_argument("--c-onehot", type=float, default=None, help="Override --c for the one-hot representation.")
    p.add_argument("--species", default=None)
    p.add_argument("--n-perm", type=int, default=1000,
                   help="Within-class permutations of the weak gene's score for the conditional-independence "
                        "null. 0 skips it.")
    p.add_argument("--perm-seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    return p


def main() -> None:
    """CLI entry point — write one row per (representation, read-out)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()

    from bacpredict.apps.pa.fit_catalogue_call_heads import catalogue_call_matrix
    from bacpredict.apps.pa.fit_catalogue_onehot_arms import assert_every_genome_was_called

    label_map, train_ids, validate_ids, holdout_ids = load_splits(args.split_table, species=args.species)
    readouts = {"holdout": load_split_ids(args.split_table, "holdout", species=args.species)}
    for name, fn in (("test_thinned", lambda: load_thinned_split_ids(args.split_table, "holdout", species=args.species)),
                     ("holdout_st", lambda: load_split_ids(args.split_table, "holdout_st", species=args.species))):
        try:
            ids = fn()
        except ValueError as exc:
            logger.warning("read-out %s unavailable: %s", name, exc)
            continue
        if ids:
            readouts[name] = ids

    universe = sorted({*train_ids, *validate_ids, *holdout_ids,
                       *(s for ids in readouts.values() for s in ids)})
    assert_every_genome_was_called(args.calls_table, universe)

    assignments = load_nuna_assignments(args.nuna_parquet, genomes=universe)
    esm_a = _esm_frame(args.node_a, universe, assignments, args.embed_dir)
    esm_b = _esm_frame(args.node_b, universe, assignments, args.embed_dir)

    tags = pd.read_parquet(args.hit_tags)
    oh_a = catalogue_call_matrix(tags, args.drug, universe, genes=(args.gene_a,))
    oh_b = catalogue_call_matrix(tags, args.drug, universe, genes=(args.gene_b,))

    rows = []
    for representation, fa, fb, c in (("esm", esm_a, esm_b, args.c),
                                      ("onehot", oh_a, oh_b, args.c_onehot if args.c_onehot is not None else args.c)):
        for readout, ids in readouts.items():
            out = decompose(fa, fb, label_map, train_ids, ids, stack_ids=validate_ids, c=c,
                            n_perm=args.n_perm, perm_seed=args.perm_seed)
            rows.append({"representation": representation, "readout": readout,
                         "gene_a": args.gene_a, "gene_b": args.gene_b, **out})
    frame = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    args.out.with_suffix(".manifest.json").write_text(json.dumps({
        "split_table": str(args.split_table), "embed_dir": str(args.embed_dir),
        "hit_tags": str(args.hit_tags), "nodes": [args.node_a, args.node_b],
        "genes": [args.gene_a, args.gene_b], "c_esm": args.c, "c_onehot": args.c_onehot,
        "n_perm": args.n_perm, "perm_seed": args.perm_seed,
        "head": "StandardScaler + LogisticRegression(L2, lbfgs) — segment_amr_lr.fit_lr.LOGREG_KW",
    }, indent=2, default=str))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(frame[["representation", "readout", "auroc_a_solo", "auroc_b_solo",
                     "auroc_independent_binormal", "rho_within_class", "auroc_binormal_at_rho",
                     "auroc_stacked_solo_scores", "auroc_joint", "auroc_b_joint"]].to_string(index=False))
        print(frame[["representation", "readout", "auroc_a_solo", "auroc_stacked_b_permuted",
                     "auroc_stacked_b_permuted_lo", "auroc_stacked_b_permuted_hi", "auroc_stacked_solo_scores",
                     "gain_b_own_distribution", "gain_within_class_dependence", "p_perm",
                     "rho_within_class_neg", "rho_within_class_pos"]].to_string(index=False))


if __name__ == "__main__":
    main()
