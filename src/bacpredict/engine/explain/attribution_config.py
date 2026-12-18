r"""The gates an attribution screen applies: one definition each, in one place.

Three different jobs were being done by three numbers that had drifted into the wrong units and
the wrong populations, and were applied in three different modules (David, 2026-12-17: *"they are
mixing multiple differently defined filters that were applied in different places. A complete
mess."*). They are separated here, each with the population it is measured on and the unit it must
be written in. Nothing in this module is organism-specific.

The three jobs, and why the unit matters
----------------------------------------
======  =============================  ========================  ==================  =============
gate    the question it answers        population                unit                here
======  =============================  ========================  ==================  =============
1       is the wild-type consensus     the **donor pool** (every  **absolute count**  ``SUBSTITUTION_GATE_MIN_DONORS``
        stably estimated?              labelled genome)          - the mean of k
                                                                 vectors is stable
                                                                 at k whatever the
                                                                 cohort size
2       can this node's division ever  the **attributed cohort**  **absolute count**, ``min_arm_for_significance``
        reach significance?                                      set by the R
                                                                 fraction, not by N
3       is this gene common enough     the **attributed cohort**  *(removed - see     -
        to care about?                                           below)*
======  =============================  ========================  ==================  =============

A fraction is population-invariant; a count is not. Measured on the PsA ciprofloxacin node table
(``results/IG_attribution/psa/node_wt_baseline/node_counts_by_population.csv``), nodes kept by each
rule across the three populations this work uses:

================================  ======  ========  ========
rule                              n=300   n=1,393   n=7,183
================================  ======  ========  ========
susceptible carriers >= 20         6,283    9,586    14,602
susceptible carriers >= 6.67%      6,216    6,275     6,315
carriers >= 16                     9,428   13,537    18,579
carriers >= 1%                    14,308   13,888    13,891
================================  ======  ========  ========

So a count written for one cohort silently becomes a different filter on another, and a fraction
written for one cohort stays the same filter on all three. That is the whole reason gate 1 is a
count and gate 3 was wrong as a count.

What was removed, and why nothing is lost
-----------------------------------------
``--min-carriers 16`` (gate 3) was written as ~1% of a 1,650-genome cohort and was then applied,
unchanged, to a 300-genome one, where it is 5.3%. It is **gone**: gate 2 subsumes it. A node needs
both arms at or above the power floor to be testable, so it needs at least ``2 x floor`` carriers,
which at 300 genomes is 58 - far above 16. The screen's carrier pre-filter is therefore *derived*
from the power floor (:func:`min_carriers_to_analyse`), not chosen.

``--arm-fraction 0.01`` (the old family-D rule) was a fraction doing gate 2's job. At 300 genomes
it admits arms of 4, whose best possible one-sided Fisher p is 0.180 - such a node cannot reach
even raw significance, however perfect its division, while still being counted as a test in the
multiplicity correction. It is replaced by :func:`min_arm_for_significance`.

Why dropping small arms is legitimate, and raises discoveries
--------------------------------------------------------------
The arm sizes come from a k-means division of the **attributions**, which never sees the label; the
p-value comes from the labels. The filter is therefore independent of the test statistic under the
null, so removing un-passable nodes does not inflate the false-discovery rate - it only shrinks the
multiplicity correction. Measured on the k6 ciprofloxacin screen: 9,017 tests / 31 BH-significant
before, 5,090 / 39 after (``filter_chain_options.csv``).

The effect-size floor - settled at v0.5
---------------------------------------
``EFFECT_SIZE_FLOOR_PERCENTILE`` was undecided through v0.4 and is now **50**, applied to the
**geometric mean** of the upper arm (``EFFECT_SIZE_STATISTIC``), over a universe restricted to
common genes. David, 2026-12-18: *"the geometric mean is actually working and doing its job ... The
3 hits is purely an artefact of our cutoff of p95 ... I think we can use a cutoff of p50."*

Three measurements drove it, all on the k6 PsA ciprofloxacin screen (the tables are under
``results/IG_attribution/psa/node_wt_baseline/k6/``, and ``PROJECT_STATE.md`` section 3.9 holds the
numbers of record):

1. **The arithmetic mean is an outlier statistic.** The upper arm's mean is carried by a handful of
   genomes: at *mexS* the top five hold **99.9 %** of the arm and its mean/median ratio is 2,581;
   at *mexR* 86.9 %; at *mucA* 85.9 %, where the largest value belongs to a *susceptible* genome.
   The geometric mean removes that without removing the scale: *mexS* falls from effect rank 26 to
   3,114, while *gyrA* rises from 2,176 to 1,074.
2. **The magnitude axis was largely a prevalence axis.** Over the full node universe every
   candidate statistic correlated with carrier count at Spearman rho ~ -0.40; SHELL nodes were
   18 % of the family but **78 %** of everything above the p95 floor, and SHELL has the *lowest*
   significance rate (0.22 % against 0.93-0.97 %). Restricting the universe to prevalence > 95 %
   (CORE + SOFT_CORE) more than halves that confound: over the restricted family rho is -0.159
   (geometric mean) to -0.174 (arithmetic mean), against -0.394 to -0.404 over the full one.
3. **Magnitude and association are independent, so a high floor selects almost nothing.** Within
   the restricted universe, Spearman rho between every statistic and -log10 p is -0.014 to -0.019,
   and **not significant** (p = 0.21-0.36). A p95 floor therefore intersected the significant set
   almost at random - 2 to 4 hits of 36 - while p50 keeps the genes the model demonstrably weights
   and still drops 24 significant nodes whose attributions are negligible, among them ``dksA``
   (geometric mean 6.9e-08, effect rank 4,223 of 4,224, padj 0.007).

⚠ The floor is a **magnitude** gate and nothing more: it asks how much the model's output moves
with this node, not how well the node separates R from S. Evidence remains the Fisher p and its BH
adjustment. The two are reported side by side and must not be collapsed.

⚠ **The universe restriction is not applied here.** It is a property of the input: give the screen
a per-(genome, node) table already restricted to common genes. Prevalence is organism-specific - on
PsA it is the Nuna catalogue's band - so the engine cannot define it.
"""

from __future__ import annotations

__all__ = [
    "ALPHA",
    "DIVISION_TRANSFORM",
    "DIVISION_TRANSFORM_SCALE",
    "DONOR_BANK_SIZE",
    "EFFECT_SIZE_FLOOR_PERCENTILE",
    "EFFECT_SIZE_STATISTIC",
    "MIN_CARRIERS_TO_DIVIDE",
    "SUBSTITUTION_GATE_MIN_DONORS",
    "best_case_p",
    "min_arm_for_significance",
    "min_carriers_to_analyse",
]

# ---------------------------------------------------------------------------------------------
# Gate 1 - the substitution gate.
# ---------------------------------------------------------------------------------------------
#: Single-copy **susceptible** syntelogues a Nuna node needs before its mean is used as that node's
#: wild type - by integrated gradients (the per-node baseline) or by substitution. Both methods
#: substitute the same thing, which is why there is one number: the susceptible wild type.
#:
#: Population: the donor pool, i.e. every labelled genome of the drug's split table, NOT the
#: attributed cohort. Unit: an absolute count, because what it buys is a stable mean and a mean of
#: 20 vectors is as stable in a 300-genome cohort as in a 7,183-genome one.
#:
#: A node below it has no usable consensus. What happens to its slots is a separate choice
#: (``--below-gate``): ``hold`` pins the slot at its own value so it contributes exactly zero and
#: drops out of the completeness gap; ``zero`` was measured to break the IG integral outright
#: (LayerNorm runs first, so the integrand goes as 1/alpha and 200-point quadrature cannot resolve
#: it); ``cohort_mean`` reaches a generic-protein endpoint along a path the quadrature can resolve.
SUBSTITUTION_GATE_MIN_DONORS = 20

#: Donor vectors banked per node for GradientSHAP, which draws a susceptible donor per slot rather
#: than using the consensus. The bank holds exactly the gate's worth, so every banked node can be
#: drawn in full and "20 susceptible donors" means one thing across both methods.
DONOR_BANK_SIZE = SUBSTITUTION_GATE_MIN_DONORS

# ---------------------------------------------------------------------------------------------
# Gate 2 - test power. The number itself is computed; see min_arm_for_significance.
# ---------------------------------------------------------------------------------------------
#: Family-wise error rate for the Benjamini-Hochberg step, and the alpha the power floor is sized
#: against.
ALPHA = 0.05

#: A node needs two distinct carrier values before a k-means division exists at all. Structural,
#: not a choice: the real carrier floor is :func:`min_carriers_to_analyse`.
MIN_CARRIERS_TO_DIVIDE = 2

# ---------------------------------------------------------------------------------------------
# The division itself.
# ---------------------------------------------------------------------------------------------
#: Scale the carriers' scores are clustered on. ``asinh`` is the signed logarithm,
#: ``arcsinh(x / s)``: linear within +/- s and ``sign(x) * log(2|x|/s)`` beyond. A plain logarithm
#: is undefined here because 47-48% of attributions are negative, and ``log|x|`` would make a
#: strongly negative attribution look like a strongly positive one, which the one-sided test
#: depends on telling apart. The transform is monotone, so sort order, the no-split rule and the
#: identity of the upper arm are unchanged; only where the cut falls moves.
#:
#: Raw-scale clustering minimises a within-cluster sum of squares dominated by the largest absolute
#: value, so on a distribution spanning six decades it finds an outlier rather than a shoulder:
#: measured, *parC* went from rank 7,396 (p = 1.00) to rank 2 (p = 4.3e-15) on the change of scale
#: alone, its upper arm from 0% to 81% ARDaP-hit (David, 2026-12-17: *"Use the global median."*).
DIVISION_TRANSFORM = "asinh"

#: ``s`` for the transform above. ``global-median`` is the median |attr| over every nonzero row of
#: the file - one scale for the whole screen, so nodes stay comparable. ``node-median`` uses each
#: node's own median and returns far more significant nodes (80 against 27 on k6), which may be
#: signal or may be the near-zero spread of quiet nodes magnified; it is not the scale of record.
DIVISION_TRANSFORM_SCALE = "global-median"

# ---------------------------------------------------------------------------------------------
# The effect-size floor - settled at v0.5, see the module docstring.
# ---------------------------------------------------------------------------------------------
#: Which summary of the upper arm the floor is applied to. ``geomean`` is
#: ``exp(mean(log x))`` over the arm's strictly positive values - a 50 % breakdown point against
#: the single-genome outliers that dominated the arithmetic mean. ``mean`` is v0.4's arithmetic
#: mean, kept so that method can be reproduced exactly.
EFFECT_SIZE_STATISTIC = "geomean"

#: Percentile of :data:`EFFECT_SIZE_STATISTIC`, over the tested family, below which a division is
#: not called a hit. 50 since v0.5: the axis is independent of association (see the docstring), so
#: a high percentile selects near-randomly among the significant nodes rather than enriching them.
EFFECT_SIZE_FLOOR_PERCENTILE = 50.0


def best_case_p(n_cohort: int, n_resistant: int, arm: int) -> float:
    """Smallest one-sided Fisher p an upper arm of ``arm`` genomes can reach.

    The best case is an upper arm that is entirely resistant. Its p is then the hypergeometric
    probability of drawing ``arm`` resistant genomes from the cohort without replacement, which is
    exactly what ``scipy.stats.fisher_exact(alternative="greater")`` returns for that 2x2 table.

    Parameters
    ----------
    n_cohort : int
        Genomes in the attributed cohort (carriers of the node, for a node-level test).
    n_resistant : int
        Resistant genomes among them.
    arm : int
        Size of the upper arm.

    Returns
    -------
    float
        The best achievable p, or 1.0 when the arm is larger than the resistant pool (an all-R arm
        of that size is impossible, so no division of that size can be enriched at all).
    """
    if arm <= 0:
        return 1.0
    if arm > n_resistant or arm > n_cohort:
        return 1.0
    p = 1.0
    for i in range(arm):
        p *= (n_resistant - i) / (n_cohort - i)
    return p


def min_arm_for_significance(n_cohort: int, n_resistant: int, *, n_tests: int = 1,
                             alpha: float = ALPHA) -> int | None:
    """Smallest upper arm that could reach significance, given the cohort and the multiplicity.

    This is gate 2: the replacement for the old ``--arm-fraction 0.01``. A node whose upper arm is
    below this size cannot reach the threshold **however perfectly it divides**, because even an
    entirely resistant arm of that size is not improbable enough. Such a node contributes nothing
    but a test to the multiplicity correction.

    Two things are worth knowing before quoting the number it returns.

    **It is set by the resistant fraction, not by the cohort size.** The best-case p is a product
    of ``(R - i) / (N - i)`` terms, which depends on N only through the sampling-without-
    replacement correction. Measured on PsA ciprofloxacin: 7 (raw) and 27 (BH over 9,405 tests) at
    both N = 300 (65.3% R) and N = 1,393 (63.3% R). Running the attribution on the whole holdout
    therefore buys **power per test, not a different floor**: the BH-detectable variant prevalence
    falls from 9.0% to 1.9% of the cohort because the same arm is a smaller fraction of it.

    **It assumes the strictest BH threshold, alpha / n_tests.** Benjamini-Hochberg rejects the
    i-th smallest p when ``p <= alpha * i / n_tests``, so a node among many discoveries passes at a
    looser threshold than one standing alone. Sizing against ``i = 1`` therefore answers "could
    this node reach significance unaided", which is the conservative reading and the one that makes
    the floor independent of how many other nodes happen to be significant. Pass ``n_tests=1`` for
    the uncorrected floor.

    Parameters
    ----------
    n_cohort : int
        Genomes in the attributed cohort.
    n_resistant : int
        Resistant genomes among them.
    n_tests : int, optional
        Hypotheses in the multiplicity correction. ``1`` gives the uncorrected floor.
    alpha : float, optional
        Target error rate. Default :data:`ALPHA`.

    Returns
    -------
    int or None
        The smallest arm, or ``None`` when no arm can reach the threshold - which happens when the
        cohort has too few susceptible genomes for any division to be enriched at this alpha.

    Examples
    --------
    >>> min_arm_for_significance(300, 196, n_tests=1)
    7
    >>> min_arm_for_significance(300, 196, n_tests=20354)
    29
    """
    if n_cohort <= 0 or n_resistant <= 0 or n_resistant > n_cohort:
        raise ValueError(f"n_cohort={n_cohort}, n_resistant={n_resistant}: need 0 < n_resistant <= n_cohort")
    if n_tests < 1:
        raise ValueError(f"n_tests={n_tests}: at least one test")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha={alpha}: must lie in (0, 1)")
    threshold = alpha / n_tests
    p = 1.0
    for arm in range(1, n_resistant + 1):
        p *= (n_resistant - arm + 1) / (n_cohort - arm + 1)
        if p <= threshold:
            return arm
    return None


def min_carriers_to_analyse(arm_floor: int) -> int:
    """Carriers a node needs before its division could possibly pass gate 2.

    Both arms must reach ``arm_floor``, so a node with fewer than twice that many carriers cannot,
    whatever its attributions look like. This is the replacement for ``--min-carriers 16``: it is
    derived from the power floor rather than chosen, so there is no second number to keep in step.

    Parameters
    ----------
    arm_floor : int
        The value :func:`min_arm_for_significance` returned.

    Returns
    -------
    int
        The carrier pre-filter, never below :data:`MIN_CARRIERS_TO_DIVIDE`.
    """
    return max(MIN_CARRIERS_TO_DIVIDE, 2 * int(arm_floor))
