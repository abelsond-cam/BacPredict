"""Layer 2 of the two-layer gene head: one weight per gene, fitted on every gene's layer-1 logit.

Layer 1 (:mod:`.write_per_node_cross_fit_scores`) reduces each Nuna node's 960-dimensional embedding to one
logit per genome. This module fits the second layer on those logits::

    logit(genome) = b + a_1 * s_1 + a_2 * s_2 + ... + a_G * s_G

with a **ridge**, a **lasso** or an **elastic-net** penalty on the gene weights ``a`` (an elastic net is
a mix of the two; ``--lasso-share`` is how much of it is lasso). It is fitted on the train genomes'
*out-of-fold* logits, so no gene is rewarded for memorising; validate chooses the two penalty strengths
(layer 1's ``C1``, one score matrix per value, and layer 2's ``C2``, a path) and nothing else; the read-outs
are scored once. Design and argument: ``apps/pa/gene_subset_prediction_methods.md`` §14.

What is deliberate here:

* **Raw logits, never rescaled.** A near-chance gene's logits are small; standardising would inflate them
  to unit variance and hand every noise gene the same footing as *gyrA*. Columns *are* centred on their
  train mean, which changes only the intercept — the gene weights and every prediction are identical with
  or without it (the intercept is unpenalised) — and is what lets the solvers converge.
* **The path's starting point is derived from the data.** For the lasso it is exact: with an unpenalised
  intercept every gene weight is zero when ``C2 <= 1 / max_g |sum_i s_ig (y_i - mean(y))|``. Ridge has no
  such point; it starts 1,000 times stronger, glmnet's convention for a ridge path.
* **The read-outs take no part in any choice.** They are reported along the whole path so the shape can be
  seen, but only validate selects.
* **Each read-out AUROC is written twice**: as computed, and with the final logits rounded to four places
  (``auroc_ties_at_4_places``). Genomes with the same alleles tie only to float precision, and on a small
  clonal read-out the tie-breaking alone moves an AUROC by about 0.005; where the two columns differ, the
  plain one is partly arithmetic.
* **The lasso is solved by skglm's working-set prox-Newton**, the same objective as scikit-learn's ``saga``
  (an unpenalised intercept). ``saga`` is correct but does not scale to every gene: on a synthetic matrix of
  the real size (2,429 x 14,007) it needed 474 s for the first point of the path. Every lasso result is refitted at
  its chosen strengths by a second solver and the difference is written beside it.
* **Every chosen point carries a solver-free check**: the largest violation of the fit's own first-order
  conditions (``optimality_violation``), computed from the weights and the data and from no library. It is
  the only check an elastic net over every gene can afford, since ``saga`` cannot be run there.
* **An input set can leave named nodes out** (``--exclude-nodes``), for refits that ask what a model does
  without particular genes. A node to leave out that the input set does not hold is an error, never a
  silent no-op.
* **Every path runs whole by default.** ``--lasso-stop-after-decades`` is a cost control for a lasso whose
  weak end proves too slow: the path then stops once validate has gone that many factors of ten of ``C2``
  without a new best, and every table says that it did.

Outputs, per arm, in ``--out-dir``::

    <arm>_layered_gene_head_<drug>.csv           one row per (C1, read-out) at that C1's best C2
    <arm>_layered_gene_head_path_<drug>.csv      one row per (C1, C2)
    <arm>_layered_gene_head_weights_<drug>.csv   one row per (C1, node) at that C1's best C2
    <arm>_layered_gene_head_entry_order_<drug>.csv  when each gene first entered each C1's path
    <arm>_layered_gene_head_scores_<drug>_c<C1>.npz   per-genome probabilities, per read-out
    <arm>_layered_gene_head_<drug>_manifest.json
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bacpredict.engine.finetune.metrics import compute_full_metrics, youden_threshold
from bacpredict.engine.segment_amr_lr.fit_lr import LOGREG_KW
from bacpredict.engine.segment_amr_lr.node_set_mean_lr import READOUTS, _git_sha, _md5, resolve_nodes
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids

logger = logging.getLogger(__name__)

PENALTIES = ("ridge", "lasso", "elastic_net")
LASSO_SOLVERS = ("skglm", "saga", "liblinear")
#: Path values per factor of ten in C2.
VALUES_PER_DECADE = 4
#: The path ends this many factors of ten weaker than the lasso's all-zero point.
WEAK_DECADES = 6
#: A ridge path starts this many factors of ten stronger than that point (glmnet builds a ridge path from
#: the largest penalty of an elastic net with mixing 0.001).
RIDGE_STRONG_DECADES = 3
#: How far one extension moves a path end, how many are allowed, and what "still rising" means.
EXTENSION_DECADES = 2
MAX_EXTENSIONS = 3
RISING_TOLERANCE = 1e-4
#: Final logits are rounded to this many places for the tie-robust AUROC reported beside the plain one.
#: Genomes with the same alleles get the same score only to float precision, and AUROC counts a last-bit
#: difference as an ordering; on a small clonal read-out that alone moves an AUROC by about 0.005.
TIE_DECIMALS = 4
#: Layer-2 solver settings. Tight, because a path point that stopped early would be read as a penalty effect.
RIDGE_KW = {"solver": "lbfgs", "max_iter": 20000, "tol": 1e-6}
SAGA_KW = {"solver": "saga", "max_iter": 20000, "tol": 1e-6, "random_state": 0}
SKGLM_KW = {"tol": 1e-6, "max_iter": 200, "max_epochs": 20000}


@dataclass
class ScoreMatrix:
    """One layer-1 run: ``logit[genome, node]`` at one ``C1``, with what each row and column is."""

    path: Path
    c1: float
    logit: np.ndarray
    node_ids: np.ndarray
    sample_ids: np.ndarray
    split: np.ndarray
    label: np.ndarray
    n_train_carriers: np.ndarray
    manifest: dict

    def rows(self, ids: list[str]) -> np.ndarray:
        """Row index of each of ``ids``, in that order. Raises on a genome the matrix does not hold."""
        where = {s: i for i, s in enumerate(self.sample_ids)}
        missing = [s for s in ids if s not in where]
        if missing:
            raise KeyError(f"{len(missing)} genomes are not in {self.path.name} (e.g. {missing[:3]})")
        return np.array([where[s] for s in ids], dtype=int)


def load_score_matrix(path: Path) -> ScoreMatrix:
    """Read a layer-1 score matrix and the manifest written beside it."""
    path = Path(path)
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    z = np.load(path)
    return ScoreMatrix(
        path=path, c1=float(manifest["c"]), logit=z["logit"], node_ids=z["node_ids"].astype(np.int64),
        sample_ids=z["sample_ids"].astype(str), split=z["split"].astype(str), label=z["label"].astype(int),
        n_train_carriers=z["n_train_carriers"].astype(int), manifest=manifest,
    )


def lasso_all_zero_c(x_train: np.ndarray, y_train: np.ndarray) -> float:
    """The largest ``C2`` at which a lasso with an unpenalised intercept keeps no gene at all.

    At ``a = 0`` the fitted probability is the class prior, so the loss's gradient on gene *g* is
    ``sum_i s_ig (prior - y_i)``, and zero is optimal exactly while every ``C2 * |gradient|`` is at most 1.
    (``sklearn.svm.l1_min_c`` answers the same question for a *penalised* intercept, and is not this value.)
    """
    gradient = x_train.T @ (y_train - y_train.mean())
    largest = float(np.abs(gradient).max())
    if largest == 0.0:
        raise ValueError("every column is orthogonal to the labels: there is no penalty path to fit")
    return 1.0 / largest


def lasso_share_of(penalty: str, lasso_share: float | None = None) -> float:
    """How much of the penalty is lasso: 0 for ridge, 1 for lasso, ``lasso_share`` for an elastic net.

    The layer-2 objective, in scikit-learn's form, is
    ``C2 * sum(loss) + share * sum|a_g| + (1 - share) / 2 * sum(a_g ** 2)``.
    """
    if penalty not in PENALTIES:
        raise ValueError(f"penalty must be one of {PENALTIES}; got {penalty!r}")
    if penalty != "elastic_net":
        if lasso_share is not None:
            raise ValueError(f"a lasso share is given only with an elastic net, not with {penalty}")
        return 0.0 if penalty == "ridge" else 1.0
    if lasso_share is None or not 0.0 < lasso_share < 1.0:
        raise ValueError(f"an elastic net needs a lasso share strictly between 0 and 1; got {lasso_share!r}")
    return float(lasso_share)


def penalty_path(
    x_train: np.ndarray, y_train: np.ndarray, penalty: str, lasso_share: float | None = None,
    values_per_decade: int = VALUES_PER_DECADE,
) -> np.ndarray:
    """The ``C2`` values of one penalty's path, strongest penalty first.

    An elastic net keeps no gene while ``C2 * |gradient| <= lasso share``, so its exact all-zero point is
    the lasso's times that share, and its path starts there. ``values_per_decade`` sets how finely the
    path is sampled: the default is the setting of record, and a larger one lets genes enter close to one
    at a time, which is what an order of entry needs.
    """
    if values_per_decade < 1:
        raise ValueError(f"values_per_decade must be at least 1; got {values_per_decade}")
    share = lasso_share_of(penalty, lasso_share)
    zero = lasso_all_zero_c(x_train, y_train) * (share if penalty == "elastic_net" else 1.0)
    strong = RIDGE_STRONG_DECADES if penalty == "ridge" else 0
    exponents = np.arange(-strong * values_per_decade, WEAK_DECADES * values_per_decade + 1) / values_per_decade
    return zero * 10.0 ** exponents


def _layer2_model(penalty: str, lasso_solver: str, n_train: int, lasso_share: float | None = None):
    """An unfitted, warm-startable layer-2 estimator and the function that sets its strength."""
    share = lasso_share_of(penalty, lasso_share)
    if penalty == "ridge":
        model = LogisticRegression(**RIDGE_KW, warm_start=True)
        return model, lambda c2: model.set_params(C=c2)
    if lasso_solver == "saga":
        model = LogisticRegression(l1_ratio=share, **SAGA_KW, warm_start=True)
        return model, lambda c2: model.set_params(C=c2)
    if lasso_solver == "liblinear":
        if penalty != "lasso":
            raise ValueError("liblinear fits a lasso or a ridge, never a mix: cross-check an elastic net with saga")
        # liblinear penalises the intercept as one more feature of value `intercept_scaling`; a large value
        # makes that penalty negligible. A cross-check, not the estimator of record.
        model = LogisticRegression(l1_ratio=1.0, solver="liblinear", intercept_scaling=1000.0, tol=1e-6,
                                   max_iter=20000)
        return model, lambda c2: model.set_params(C=c2)
    if lasso_solver == "skglm":
        from skglm import SparseLogisticRegression

        # Same objective: sklearn minimises share * |a|_1 + (1 - share) / 2 * |a|_2^2 + C * sum(loss);
        # skglm mean(loss) + alpha * (share * |a|_1 + (1 - share) / 2 * |a|_2^2).
        model = SparseLogisticRegression(alpha=1.0, l1_ratio=share, **SKGLM_KW, fit_intercept=True,
                                         warm_start=True)
        return model, lambda c2: model.set_params(alpha=1.0 / (c2 * n_train))
    raise ValueError(f"lasso solver must be one of {LASSO_SOLVERS}; got {lasso_solver!r}")


def fit_path(
    x_train: np.ndarray,
    y_train: np.ndarray,
    cs: np.ndarray,
    penalty: str,
    *,
    lasso_solver: str = "skglm",
    lasso_share: float | None = None,
    keep_going=None,
) -> list[dict]:
    """Fit layer 2 at every ``C2`` of ``cs`` (given strongest first), warm-starting each from the last.

    ``x_train`` must already be centred. Returns one dict per value: ``c2``, ``coef``, ``intercept``,
    ``n_iter`` and ``converged`` (``False`` where the solver stopped on its iteration cap). ``keep_going``,
    if given, is called with each new point and ends the path by returning ``False``.
    """
    model, set_strength = _layer2_model(penalty, lasso_solver, len(y_train), lasso_share)
    if penalty != "ridge" and lasso_solver == "skglm":
        x_train = np.asfortranarray(x_train)  # its coordinate updates read one column at a time
    points = []
    for c2 in cs:
        set_strength(float(c2))
        model.fit(x_train, y_train)
        n_iter = int(np.max(getattr(model, "n_iter_", [0])))
        cap = model.get_params().get("max_iter", np.inf)
        points.append({
            "c2": float(c2), "coef": np.ravel(model.coef_).astype(float).copy(),
            "intercept": float(np.ravel(model.intercept_)[0]), "n_iter": n_iter,
            "converged": bool(n_iter < cap),
        })
        if keep_going is not None and not keep_going(points[-1]):
            break
    return points


def optimality_violation(
    x_train: np.ndarray, y_train: np.ndarray, point: dict, penalty: str, lasso_share: float | None = None
) -> float:
    """How far a fitted point is from satisfying its own first-order conditions. Needs no solver.

    With ``g = x' (p - y)`` the gradient of the summed loss and ``share`` the lasso share, the fit is optimal
    exactly when the intercept's gradient is zero, every kept gene has
    ``C2 * g + (1 - share) * a + share * sign(a) = 0``, and every dropped gene has ``|C2 * g| <= share``.
    Returned is the largest breach of any of those, as a fraction of the bound ``share`` (for a ridge,
    which has no bound, of its largest weight).
    """
    share = lasso_share_of(penalty, lasso_share)
    coef, c2 = point["coef"], point["c2"]
    residual = expit(x_train @ coef + point["intercept"]) - y_train
    pull = c2 * (x_train.T @ residual)
    kept = coef != 0
    breach = np.where(kept, np.abs(pull + (1.0 - share) * coef + share * np.sign(coef)),
                      np.maximum(np.abs(pull) - share, 0.0))
    largest = max(float(breach.max()), abs(c2 * float(residual.sum())))
    scale = share if share > 0 else float(np.abs(coef).max())
    return largest / scale if scale > 0 else largest


def _auroc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def _column_aurocs(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Every column's AUROC against ``y`` at once (the rank-sum form)."""
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    ranks = rankdata(x, axis=0)
    return (ranks[y == 1].sum(axis=0) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


@dataclass
class Design:
    """One score matrix cut down to an input set: centred logits, and which rows are which genomes."""

    matrix: ScoreMatrix
    columns: np.ndarray
    x: np.ndarray
    train_rows: np.ndarray
    validate_rows: np.ndarray
    readout_rows: dict[str, np.ndarray]


def build_design(
    matrix: ScoreMatrix,
    chosen_nodes: list[int] | None,
    *,
    train_ids: list[str],
    validate_ids: list[str],
    readout_ids: dict[str, list[str]],
    exclude_nodes: list[int] | None = None,
) -> Design:
    """Select an input set's columns and centre them on train.

    The centring is a shift per column, so it changes the intercept only — never a gene weight, never a
    prediction. ``chosen_nodes`` of ``None`` is every node of the matrix. ``exclude_nodes`` are then taken
    out of the input set; each must be in it.
    """
    if chosen_nodes is None:
        columns = np.arange(len(matrix.node_ids))
    else:
        where = {int(n): i for i, n in enumerate(matrix.node_ids)}
        absent = [n for n in chosen_nodes if n not in where]
        if absent:
            raise ValueError(f"{len(absent)} nodes of the input set are not in {matrix.path.name} "
                             f"(e.g. {absent[:5]}): they are below its train-prevalence floor")
        columns = np.array([where[n] for n in chosen_nodes], dtype=int)
    if exclude_nodes:
        held = {int(n) for n in matrix.node_ids[columns]}
        not_held = sorted(set(exclude_nodes) - held)
        if not_held:
            raise ValueError(f"nodes to leave out that the input set does not hold: {not_held[:5]}")
        columns = columns[~np.isin(matrix.node_ids[columns], list(exclude_nodes))]
        if len(columns) == 0:
            raise ValueError("every node of the input set was left out")
    # Layer 2 fits on out-of-fold logits, so it may use only the genomes layer 1 actually fitted on. A
    # resample's matrix marks the train genomes its draw left out `train_heldout`: those were scored by the
    # full-fit head, exactly as a read-out is, and putting them in layer 2's train would be a leak. The
    # matrix's own split is therefore what says which rows are train, and the split table says which
    # genomes could have been. For a matrix fitted on all of train the two agree and `tr` is unchanged.
    tr_asked, va = matrix.rows(train_ids), matrix.rows(validate_ids)
    tr = tr_asked[matrix.split[tr_asked] == "train"]
    stray = set(matrix.split[tr_asked]) - {"train", "train_heldout"}
    if stray or not (matrix.split[va] == "validate").all():
        raise ValueError(f"{matrix.path.name} does not agree with the split table on which genomes are train "
                         "and validate: it was written for another cohort")
    if len(tr) == 0:
        raise ValueError(f"{matrix.path.name} holds no genome layer 1 fitted on")
    x = matrix.logit[:, columns].astype(np.float64)
    x -= x[tr].mean(axis=0)
    readout_rows = {name: matrix.rows(ids) for name, ids in readout_ids.items()}
    held = np.flatnonzero(matrix.split == "train_heldout")
    if len(held):  # this resample's zero-shot lineages, reported beside the cohort's own read-outs
        readout_rows["heldout_lineages"] = held
    return Design(matrix=matrix, columns=columns, x=x, train_rows=tr, validate_rows=va,
                  readout_rows=readout_rows)


def fit_one_score_matrix(
    design: Design, penalty: str, *, lasso_solver: str = "skglm", lasso_share: float | None = None,
    lasso_stop_after_decades: int | None = None, values_per_decade: int = VALUES_PER_DECADE,
) -> dict:
    """One ``C1``: fit the ``C2`` path on train's out-of-fold logits and pick ``C2`` on validate.

    Returns the path (every point scored on validate and, for the record only, on each read-out), the index
    of the chosen point, how many times each end was extended, and whether a lasso path stopped early
    (only possible when ``lasso_stop_after_decades`` is set).
    """
    label = design.matrix.label
    x_tr, y_tr = design.x[design.train_rows], label[design.train_rows]
    x_va, y_va = design.x[design.validate_rows], label[design.validate_rows]

    def score(point: dict) -> dict:
        point["validate_auroc"] = _auroc(y_va, x_va @ point["coef"])
        point["n_genes_kept"] = int(np.count_nonzero(point["coef"]))
        for name, rows in design.readout_rows.items():
            point[f"{name}_auroc"] = _auroc(label[rows], design.x[rows] @ point["coef"])
        return point

    points: list[dict] = []
    stopped_early = False
    patience = None if lasso_stop_after_decades is None else lasso_stop_after_decades * values_per_decade

    def best_index(scored: list[dict]) -> int:
        # The first maximum, so among equals the strongest penalty wins.
        return int(np.nanargmax([q["validate_auroc"] for q in scored]))

    def keep_going(point: dict) -> bool:
        nonlocal stopped_early
        points.append(score(point))
        if penalty != "ridge" and patience is not None and len(points) - 1 - best_index(points) >= patience:
            stopped_early = True
            return False
        return True

    def extend(cs: np.ndarray, *, at_front: bool = False) -> None:
        if at_front:  # stronger penalties than any fitted: fit them as their own short path, then splice
            head = [score(q) for q in fit_path(x_tr, y_tr, cs, penalty, lasso_solver=lasso_solver,
                                               lasso_share=lasso_share)]
            points[:0] = head
        else:
            fit_path(x_tr, y_tr, cs, penalty, lasso_solver=lasso_solver, lasso_share=lasso_share,
                     keep_going=keep_going)

    extend(penalty_path(x_tr, y_tr, penalty, lasso_share, values_per_decade))
    extended = {"strong": 0, "weak": 0}
    step = 10.0 ** (np.arange(1, EXTENSION_DECADES * values_per_decade + 1) / values_per_decade)

    def gain_over_last_decade(end: int) -> float:
        """How much validate AUROC rose over the decade of path leading up to one end (0 = strong, -1 = weak)."""
        back = min(values_per_decade, len(points) - 1)
        inner = back if end == 0 else -1 - back
        return points[end]["validate_auroc"] - points[inner]["validate_auroc"]

    # An end is extended only while the best point sits on it AND the curve is still climbing towards it.
    # A ridge fit's direction converges as the penalty grows, so its curve goes flat at the strong end; a
    # best point there is then a tie the strongest penalty wins, not a sign that the path stopped short.
    while sum(extended.values()) < MAX_EXTENSIONS and not stopped_early:
        best = best_index(points)
        if best == len(points) - 1 and gain_over_last_decade(-1) > RISING_TOLERANCE:
            extend(points[-1]["c2"] * step)
            extended["weak"] += 1
        elif best == 0 and penalty == "ridge" and gain_over_last_decade(0) > RISING_TOLERANCE:
            extend(points[0]["c2"] / step[::-1], at_front=True)
            extended["strong"] += 1
        else:
            break
    best = best_index(points)
    # A lasso's or an elastic net's strong end is the empty model, so a best point there is an answer, not
    # a path cut short.
    at_an_end = best == len(points) - 1 or (best == 0 and penalty == "ridge")
    return {"c1": design.matrix.c1, "points": points, "best": best, "extended": extended,
            "values_per_decade": values_per_decade,
            "stopped_early": stopped_early, "best_is_at_a_path_end": bool(at_an_end),
            "no_model_beats_chance": bool(points[best]["n_genes_kept"] == 0)}


def entry_order(points: list[dict], node_ids: np.ndarray, readout_names: tuple[str, ...] = ()) -> pd.DataFrame:
    """When each gene first enters one ``C1``'s path, as the penalty weakens from the empty model.

    A lasso's path starts with no gene and admits them as ``C2`` grows. The point at which a gene first
    takes a non-zero weight is the closest thing the estimator gives to a ranking of its own: it is the
    order it would choose genes in, rather than the weights it settles on once all of them are in.

    One row per gene that ever enters, in order of entry. ``entry_rank`` is 1 for the first, and ties —
    genes that enter at the same point — share the block of ranks and are ordered within it by the weight
    they take. ``left_again`` marks a gene that returns to exactly zero at some later, weaker penalty:
    the lasso can swap one of a correlated pair for the other, and a reader who takes entry as a verdict
    should see where that happened.

    Parameters
    ----------
    points
        The path, strongest penalty first, as :func:`fit_path` and :func:`fit_one_score_matrix` give it.
    node_ids
        The input set's node ids, in the order of each point's ``coef``.
    readout_names
        Read-outs whose AUROC at the point of entry is carried along, for a gene-count-against-AUROC read.
    """
    coefs = np.vstack([q["coef"] for q in points])
    nonzero = coefs != 0
    ever = nonzero.any(axis=0)
    first = np.where(ever, nonzero.argmax(axis=0), -1)
    left_again = np.array([bool(ever[j] and not nonzero[first[j]:, j].all()) for j in range(len(node_ids))])
    rows = []
    for j in np.where(ever)[0]:
        i = int(first[j])
        rows.append({
            "node_id": int(node_ids[j]), "entry_path_index": i, "entry_c2": points[i]["c2"],
            "weight_at_entry": float(coefs[i, j]), "abs_weight_at_entry": abs(float(coefs[i, j])),
            "n_genes_kept_at_entry": int(points[i]["n_genes_kept"]),
            "validate_auroc_at_entry": points[i]["validate_auroc"],
            "left_again_later": bool(left_again[j]),
            **{f"{name}_auroc_at_entry": points[i][f"{name}_auroc"] for name in readout_names},
        })
    frame = pd.DataFrame.from_records(rows)
    if frame.empty:
        return frame.assign(entry_rank=pd.Series(dtype=int))
    frame = frame.sort_values(["entry_path_index", "abs_weight_at_entry"], ascending=[True, False])
    frame.insert(0, "entry_rank", np.arange(1, len(frame) + 1))
    return frame.reset_index(drop=True)


def refit_with_another_solver(
    design: Design, point: dict, solver: str, penalty: str = "lasso", lasso_share: float | None = None
) -> dict:
    """Refit a chosen lasso or elastic-net point with a second solver, and say how far the two answers are apart."""
    label = design.matrix.label
    x_tr, y_tr = design.x[design.train_rows], label[design.train_rows]
    other = fit_path(x_tr, y_tr, np.array([point["c2"]]), penalty, lasso_solver=solver,
                     lasso_share=lasso_share)[0]
    mine, theirs = point["coef"] != 0, other["coef"] != 0
    x_va = design.x[design.validate_rows]
    return {
        "solver": solver, "converged": other["converged"],
        "max_abs_weight_difference": float(np.abs(point["coef"] - other["coef"]).max()),
        "n_genes_kept": int(theirs.sum()), "n_genes_kept_by_one_solver_only": int((mine ^ theirs).sum()),
        "validate_auroc": _auroc(label[design.validate_rows], x_va @ other["coef"]),
    }


def reproduce_validate_fitted_layer2(design: Design) -> dict[str, float]:
    """The configuration the two-gene fit of record used, for the reproduction gate.

    Layer 2 fitted on the **validate** genomes' full-fit logits, standardised, at the pinned ``C`` — what
    ``apps/pa/decompose_two_gene_arm.py`` calls the stacked solo scores. Not the design of record.
    """
    label = design.matrix.label
    x_va = design.x[design.validate_rows]
    scaler = StandardScaler().fit(x_va)
    model = LogisticRegression(**LOGREG_KW).fit(scaler.transform(x_va), label[design.validate_rows])
    return {name: _auroc(label[rows], scaler.transform(design.x[rows]) @ model.coef_.ravel())
            for name, rows in design.readout_rows.items()}


def read_readout_ids(split_table: Path, species: str | None) -> dict[str, list[str]]:
    """The genomes of each read-out, through the split readers. A read-out the table cannot give is left out."""
    readout_ids: dict[str, list[str]] = {}
    for name, (split_value, thinned_only) in READOUTS.items():
        try:
            ids = (load_thinned_split_ids(split_table, split_value, species=species) if thinned_only
                   else load_split_ids(split_table, split_value, species=species))
        except ValueError as exc:  # an unthinned table has no thinned_keep
            logger.warning("read-out %s unavailable: %s", name, exc)
            continue
        if ids:
            readout_ids[name] = ids
    return readout_ids


def _load_design(score_path: Path, chosen_nodes, split_md5: str, label_map: dict, *,
                 exclude_nodes: list[int] | None = None, **ids) -> Design:
    matrix = load_score_matrix(score_path)
    if matrix.manifest.get("split_table_md5") != split_md5:
        raise ValueError(f"{matrix.path.name} was written from another split table "
                         f"(md5 {matrix.manifest.get('split_table_md5')}, not {split_md5})")
    if not np.array_equal(matrix.label, [label_map[s] for s in matrix.sample_ids]):
        raise ValueError(f"{matrix.path.name} disagrees with the split table on the labels")
    return build_design(matrix, chosen_nodes, exclude_nodes=exclude_nodes, **ids)


def _fit_from_file(score_path: Path, chosen_nodes, split_md5: str, label_map: dict, ids: dict,
                   penalty: str, lasso_solver: str, cross_check_solvers: tuple[str, ...],
                   lasso_stop_after_decades: int | None, lasso_share: float | None = None,
                   exclude_nodes: list[int] | None = None,
                   values_per_decade: int = VALUES_PER_DECADE) -> dict:
    """Everything one ``C1`` needs, in one call a worker process can run."""
    design = _load_design(score_path, chosen_nodes, split_md5, label_map, exclude_nodes=exclude_nodes, **ids)
    fit = fit_one_score_matrix(design, penalty, lasso_solver=lasso_solver, lasso_share=lasso_share,
                               lasso_stop_after_decades=lasso_stop_after_decades,
                               values_per_decade=values_per_decade)
    point = fit["points"][fit["best"]]
    fit["cross_checks"] = ([refit_with_another_solver(design, point, s, penalty, lasso_share)
                            for s in cross_check_solvers]
                           if penalty != "ridge" and not fit["no_model_beats_chance"] else [])
    fit["optimality_violation"] = optimality_violation(
        design.x[design.train_rows], design.matrix.label[design.train_rows], point, penalty, lasso_share)
    logger.info("C1=%g: best C2=%.4g, validate AUROC %.4f, %d genes kept, %d path points, extended %s%s",
                design.matrix.c1, point["c2"], point["validate_auroc"], point["n_genes_kept"],
                len(fit["points"]), fit["extended"], ", stopped early" if fit["stopped_early"] else "")
    return fit


def run(
    *,
    scores: list[Path],
    split_table: Path,
    out_dir: Path,
    drug: str,
    arm: str,
    penalty: str,
    nodes: list[int] | None = None,
    ranking_csv: Path | None = None,
    top_n: int | None = None,
    all_nodes: bool = False,
    report_nodes: list[int] | None = None,
    lasso_solver: str = "skglm",
    cross_check_solvers: tuple[str, ...] = ("liblinear",),
    lasso_stop_after_decades: int | None = None,
    lasso_share: float | None = None,
    exclude_nodes: list[int] | None = None,
    values_per_decade: int = VALUES_PER_DECADE,
    n_jobs: int = 1,
    species: str | None = None,
) -> pd.DataFrame:
    """Fit one arm (an input set and a layer-2 penalty) on every score matrix, and write its tables.

    ``scores`` holds one matrix per layer-1 ``C1``, the initial one first. Every ``C1`` is reported at its
    own validate-best ``C2``; the rows marked ``c1_chosen`` are the pair validate prefers overall.
    ``lasso_share`` is an elastic net's mix and is given with no other penalty; ``exclude_nodes`` are left
    out of the input set. ``n_jobs`` fits that many score matrices at once.
    """
    share = lasso_share_of(penalty, lasso_share)
    if penalty == "elastic_net" and "liblinear" in cross_check_solvers:
        raise ValueError("liblinear fits a lasso or a ridge, never a mix: cross-check an elastic net with saga")
    exclude_nodes = sorted(set(exclude_nodes)) if exclude_nodes else None
    chosen_nodes, selection = resolve_nodes(nodes=nodes, ranking_csv=ranking_csv, top_n=top_n, drug=drug,
                                            all_nodes=all_nodes)
    label_map, train_ids, validate_ids, _holdout = load_splits(split_table, species=species)
    readout_ids = read_readout_ids(split_table, species)
    ids = {"train_ids": train_ids, "validate_ids": validate_ids, "readout_ids": readout_ids}
    split_md5 = _md5(Path(split_table))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fits = Parallel(n_jobs=min(n_jobs, len(scores)))(
        delayed(_fit_from_file)(Path(s), chosen_nodes, split_md5, label_map, ids, penalty, lasso_solver,
                                tuple(cross_check_solvers), lasso_stop_after_decades, lasso_share,
                                exclude_nodes, values_per_decade)
        for s in scores
    )
    # The first maximum over the matrices in the order given, so a tie keeps the initial C1.
    overall = int(np.nanargmax([f["points"][f["best"]]["validate_auroc"] for f in fits]))

    weight_rows, path_rows, records, layer1_manifests, n_nodes = [], [], [], [], 0
    entry_rows: list[pd.DataFrame] = []
    for index, (score_path, fit) in enumerate(zip(scores, fits, strict=True)):
        design = _load_design(Path(score_path), chosen_nodes, split_md5, label_map,
                              exclude_nodes=exclude_nodes, **ids)
        matrix, point, c1_chosen = design.matrix, fit["points"][fit["best"]], index == overall
        layer1_manifests.append(matrix.manifest)
        n_nodes = len(design.columns)
        for q in fit["points"]:
            path_rows.append({"arm": arm, "penalty": penalty, "lasso_share": share, "c1": matrix.c1,
                              "c2": q["c2"],
                              "validate_auroc": q["validate_auroc"], "n_genes_kept": q["n_genes_kept"],
                              "n_iter": q["n_iter"], "converged": q["converged"],
                              "is_best_c2_for_this_c1": q is point,
                              **{f"{name}_auroc_report_only": q[f"{name}_auroc"] for name in readout_ids}})
        entry = entry_order(fit["points"], matrix.node_ids[design.columns], tuple(readout_ids))
        if not entry.empty:
            entry_rows.append(entry.assign(arm=arm, penalty=penalty, c1=matrix.c1, c1_chosen=c1_chosen))
        check = {f"cross_check_{c['solver']}_{k}": v for c in fit["cross_checks"] for k, v in c.items()
                 if k != "solver"}
        va = design.validate_rows
        threshold = youden_threshold(matrix.label[va], expit(design.x[va] @ point["coef"] + point["intercept"]))
        scores_out: dict[str, np.ndarray] = {}
        for name, rows in design.readout_rows.items():
            y = matrix.label[rows]
            logit = design.x[rows] @ point["coef"] + point["intercept"]
            prob = expit(logit)
            metrics = compute_full_metrics(y, prob)
            at_threshold = compute_full_metrics(y, prob, threshold=threshold)
            records.append({
                "arm": arm, "drug": drug, "penalty": penalty, "lasso_share": share,
                "input_set": selection["selection"], "n_nodes_excluded": len(exclude_nodes or []),
                "n_nodes": n_nodes, "c1": matrix.c1, "c2": point["c2"], "c1_chosen": c1_chosen,
                "strengths_selected_on": "validate", "layer2_fitted_on": "train_out_of_fold",
                "readout": name, "n_train": len(design.train_rows), "n_validate": len(va),
                "n_eval": len(rows), "n_eval_pos": int(y.sum()), "validate_auroc": point["validate_auroc"],
                "auroc": metrics.get("auroc"), "auprc": metrics.get("auprc"),
                "auroc_ties_at_4_places": _auroc(y, np.round(logit, TIE_DECIMALS)),
                "n_distinct_scores": int(len(np.unique(logit))),
                "balanced_accuracy": at_threshold.get("balanced_accuracy"),
                "sensitivity": at_threshold.get("sensitivity"), "specificity": at_threshold.get("specificity"),
                "threshold": threshold, "threshold_selected_on": "validate",
                "n_genes_kept": point["n_genes_kept"], "converged": point["converged"],
                "n_path_points": len(fit["points"]), "path_stopped_early": fit["stopped_early"],
                "path_extended_strong": fit["extended"]["strong"], "path_extended_weak": fit["extended"]["weak"],
                "best_is_at_a_path_end": fit["best_is_at_a_path_end"],
                "no_model_beats_chance": fit["no_model_beats_chance"],
                "optimality_violation": fit["optimality_violation"], **check,
            })
            scores_out[f"layered__{name}__ids"] = matrix.sample_ids[rows].astype(str)
            scores_out[f"layered__{name}__prob"] = prob.astype(float)
            scores_out[f"layered__{name}__label"] = y.astype(int)
        np.savez_compressed(out_dir / f"{arm}_layered_gene_head_scores_{drug}_c{matrix.c1:g}.npz", **scores_out)

        x_tr = design.x[design.train_rows]
        spread = x_tr.std(axis=0)
        contribution = np.abs(point["coef"]) * spread
        order = np.argsort(-contribution, kind="stable")
        rank = np.empty(len(order), dtype=int)
        rank[order] = np.arange(1, len(order) + 1)
        weight_rows.append(pd.DataFrame({
            "arm": arm, "penalty": penalty, "lasso_share": share, "c1": matrix.c1, "c2": point["c2"],
            "c1_chosen": c1_chosen,
            "node_id": matrix.node_ids[design.columns], "weight": point["coef"], "train_logit_sd": spread,
            "abs_weight_x_sd": contribution, "rank_by_abs_weight_x_sd": rank, "kept": point["coef"] != 0,
            "n_train_carriers": matrix.n_train_carriers[design.columns],
            "solo_train_out_of_fold_auroc": _column_aurocs(x_tr, matrix.label[design.train_rows]),
        }))

    result = pd.DataFrame.from_records(records)
    result.to_csv(out_dir / f"{arm}_layered_gene_head_{drug}.csv", index=False)
    pd.DataFrame.from_records(path_rows).to_csv(out_dir / f"{arm}_layered_gene_head_path_{drug}.csv", index=False)
    weights = pd.concat(weight_rows, ignore_index=True)
    weights.to_csv(out_dir / f"{arm}_layered_gene_head_weights_{drug}.csv", index=False)
    if entry_rows:
        pd.concat(entry_rows, ignore_index=True).to_csv(
            out_dir / f"{arm}_layered_gene_head_entry_order_{drug}.csv", index=False)

    named = weights[weights["node_id"].isin(report_nodes or [])]
    best_fit = fits[overall]
    manifest = {
        "analysis": "fit_layered_gene_head", "arm": arm, "drug": drug, "penalty": penalty,
        "lasso_share": share,
        "objective": "C2 * sum(logistic loss) + lasso_share * sum|a| + (1 - lasso_share) / 2 * sum(a^2), "
                     "intercept unpenalised",
        "lasso_solver": lasso_solver if penalty != "ridge" else None,
        "cross_check_solvers": list(cross_check_solvers) if penalty != "ridge" else None,
        "selection": selection, "excluded_nodes": exclude_nodes, "n_nodes": int(n_nodes),
        "scores": [str(s) for s in scores], "c1_values": [f["c1"] for f in fits],
        "c1_chosen": best_fit["c1"], "c2_chosen": best_fit["points"][best_fit["best"]]["c2"],
        "split_table": str(split_table), "split_table_md5": split_md5, "species": species,
        "layer2": "logistic on raw layer-1 logits, columns centred on train (intercept only), fitted on "
                  "train's out-of-fold logits; C1 and C2 chosen on validate by AUROC",
        "path": {"values_per_decade": values_per_decade, "weak_decades": WEAK_DECADES,
                 "ridge_strong_decades": RIDGE_STRONG_DECADES,
                 "anchor": "the all-zero point, exact: the lasso's, times the lasso share for an elastic net",
                 "lasso_stops_after_decades_without_a_new_best": lasso_stop_after_decades},
        "splits": {"train": len(train_ids), "validate": len(validate_ids),
                   **{k: len(v) for k, v in readout_ids.items()}},
        "reported_nodes": named[["c1", "node_id", "weight", "kept", "rank_by_abs_weight_x_sd",
                                 "solo_train_out_of_fold_auroc"]].to_dict(orient="records"),
        "layer1_manifests": layer1_manifests,
        "git_sha": _git_sha(),
    }
    (out_dir / f"{arm}_layered_gene_head_{drug}_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return result


def build_parser() -> argparse.ArgumentParser:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scores", type=Path, nargs="+", required=True,
                   help="Layer-1 score matrices, one per C1, the initial C1 first.")
    p.add_argument("--split-table", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drug", required=True)
    p.add_argument("--arm", required=True, help="Names the output files.")
    p.add_argument("--penalty", choices=PENALTIES, required=True)
    p.add_argument("--nodes", type=int, nargs="*", default=None, help="The input set, as explicit node ids.")
    p.add_argument("--ranking-csv", type=Path, default=None)
    p.add_argument("--top-n", type=int, default=None)
    p.add_argument("--all-nodes", action="store_true", help="The input set is every node of the score matrix.")
    p.add_argument("--report-nodes", type=int, nargs="*", default=None,
                   help="Nodes whose weight and rank are copied into the manifest.")
    p.add_argument("--lasso-share", type=float, default=None,
                   help="Elastic net only: the share of the penalty that is lasso, strictly between 0 and 1.")
    p.add_argument("--exclude-nodes", type=int, nargs="*", default=None,
                   help="Nodes left out of the input set; each must be in it.")
    p.add_argument("--values-per-decade", type=int, default=VALUES_PER_DECADE,
                   help="How finely the C2 path is sampled. The default is the setting of record; a larger "
                        "one lets genes enter close to one at a time, for the order of entry.")
    p.add_argument("--lasso-solver", choices=LASSO_SOLVERS, default="skglm")
    p.add_argument("--cross-check-solvers", choices=LASSO_SOLVERS, nargs="*", default=["liblinear"],
                   help="Lasso and elastic net: refit each chosen point with these solvers and record the "
                        "difference. An elastic net can be cross-checked by saga only.")
    p.add_argument("--lasso-stop-after-decades", type=int, default=None,
                   help="Cost control, off by default: stop a lasso or elastic-net path once validate has gone this many "
                        "factors of ten of C2 without a new best.")
    p.add_argument("--n-jobs", type=int, default=1, help="Score matrices fitted at once.")
    p.add_argument("--species", default=None)
    p.add_argument("--reproduce-validate-fitted", action="store_true",
                   help="Gate only: fit layer 2 on validate, standardised, at the pinned C, on the first "
                        "score matrix, print the read-out AUROCs, and write nothing else.")
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    if args.reproduce_validate_fitted:
        chosen, _selection = resolve_nodes(nodes=args.nodes, ranking_csv=args.ranking_csv, top_n=args.top_n,
                                           drug=args.drug, all_nodes=args.all_nodes)
        label_map, train_ids, validate_ids, _holdout = load_splits(args.split_table, species=args.species)
        design = _load_design(args.scores[0], chosen, _md5(args.split_table), label_map, train_ids=train_ids,
                              validate_ids=validate_ids, readout_ids=read_readout_ids(args.split_table, args.species))
        raw = design.matrix.logit
        solo = {name: {int(design.matrix.node_ids[c]): _auroc(design.matrix.label[rows], raw[rows, c])
                       for c in design.columns} for name, rows in design.readout_rows.items()}
        print(json.dumps({"arm": args.arm, "c1": design.matrix.c1,
                          "n_genomes": {"train": len(train_ids), "validate": len(validate_ids),
                                        **{k: len(v) for k, v in design.readout_rows.items()}},
                          "n_nodes_in_matrix": len(design.matrix.node_ids),
                          "layer2_fitted_on_validate_auroc": reproduce_validate_fitted_layer2(design),
                          "solo_full_fit_auroc_by_node": solo}, indent=2))
        return
    result = run(
        scores=args.scores, split_table=args.split_table, out_dir=args.out_dir, drug=args.drug, arm=args.arm,
        penalty=args.penalty, nodes=args.nodes or None, ranking_csv=args.ranking_csv, top_n=args.top_n,
        all_nodes=args.all_nodes, report_nodes=args.report_nodes, lasso_solver=args.lasso_solver,
        cross_check_solvers=tuple(args.cross_check_solvers),
        lasso_stop_after_decades=args.lasso_stop_after_decades, lasso_share=args.lasso_share,
        exclude_nodes=args.exclude_nodes or None, values_per_decade=args.values_per_decade,
        n_jobs=args.n_jobs, species=args.species,
    )
    cols = ["arm", "penalty", "lasso_share", "n_nodes", "c1", "c2", "c1_chosen", "readout", "n_eval",
            "validate_auroc", "auroc", "n_genes_kept", "converged", "optimality_violation", "path_stopped_early",
            "best_is_at_a_path_end"]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(result[cols].to_string(index=False))


if __name__ == "__main__":
    # Under ``python -m`` this file is ``__main__``, and joblib ships a function defined there to its workers
    # by value: every name the function uses is then looked up in the worker's own ``__main__``, which is
    # not this module (scipy's ``expit`` was not found there, and every fit died). Run the importable copy,
    # whose functions are shipped by name.
    from bacpredict.engine.segment_amr_lr import fit_layered_gene_head as _importable

    _importable.main()
