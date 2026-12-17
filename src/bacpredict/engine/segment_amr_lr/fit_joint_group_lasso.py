"""The joint group lasso: every gene's 960 weights fitted together, whole genes kept or dropped.

The two-layer gene head (:mod:`.fit_layered_gene_head`) fits each gene's 960 weights alone and then one
weight per gene. This is the model it approximates, fitted in one piece::

    minimise over b and beta:   mean_i loss(y_i, b + sum_g x_ig . beta_g)  +  lambda * sum_g ||beta_g||_2

``x_ig`` is gene *g*'s embedding in genome *i* — a zero vector where the genome lacks the gene — with every
dimension standardised on train exactly as layer 1's ``StandardScaler`` does. ``loss`` is the logistic
loss, the intercept ``b`` is unpenalised, and the penalty is on each gene's block norm and on nothing
else, so a gene is kept whole or dropped whole. Design and argument:
``apps/pa/gene_subset_prediction_methods.md`` §14.6 and §14.10.

How it is fitted, and why each part is there:

* **Only the blocks that exist are held** (:mod:`.write_node_block_store`). Standardising with a centre
  turns an absent gene's zeros into a constant row, but that constant never has to be stored: a product
  with the data is a sum over the present blocks minus the gene's mean times the sum of the residuals.
* **A working set.** At one ``lambda`` only some genes can be non-zero. The fit is solved on those genes
  alone, as a dense float64 matrix; then the gradient of *every* gene is computed from the blocks, and any gene
  outside the set whose gradient norm exceeds ``lambda`` is added and the fit repeated. It ends when no
  gene outside violates, which is the optimality condition of the whole problem, so the answer is the
  joint optimum and not an approximation to it.
* **The restricted fit is accelerated proximal gradient** (FISTA with restarts). The proximal step of the
  penalty is a shrink of each gene's block towards zero by its norm. The step size is exact: the largest
  eigenvalue of the working matrix's Gram matrix, intercept included.
* **Every solution is checked against the optimality conditions of the whole problem**, in float64 and
  from the blocks: ``optimality_violation`` is the largest breach, as a fraction of ``lambda``.
* **The path starts where every gene is zero**, which is exact: ``lambda_max`` is the largest gene
  gradient norm at the intercept-only fit. ``lambda`` is chosen on validate by AUROC; the read-outs are
  reported along the path and take no part in any choice.

Outputs, per arm, in ``--out-dir``::

    <arm>_joint_group_lasso_<drug>.csv               one row per read-out at the chosen lambda
    <arm>_joint_group_lasso_path_<drug>.csv          one row per lambda
    <arm>_joint_group_lasso_weights_<drug>.csv       one row per kept gene at the chosen lambda
    <arm>_joint_group_lasso_scores_<drug>.npz        per-genome probabilities, per read-out
    <arm>_joint_group_lasso_coefficients_<drug>.npz  the kept genes' blocks, their centres and scales
    <arm>_joint_group_lasso_<drug>_manifest.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from bacpredict.engine.finetune.metrics import compute_full_metrics, youden_threshold
from bacpredict.engine.segment_amr_lr.fit_layered_gene_head import TIE_DECIMALS, read_readout_ids
from bacpredict.engine.segment_amr_lr.node_set_mean_lr import _git_sha, _md5, resolve_nodes
from bacpredict.engine.segment_amr_lr.write_node_block_store import NodeBlockStore
from bacpredict.engine.splits.load_splits import load_splits

logger = logging.getLogger(__name__)

#: Path values per factor of ten in lambda, and how many factors of ten below lambda_max the path runs.
VALUES_PER_DECADE = 10
DECADES = 3.0
#: The path stops once validate has gone this many factors of ten of lambda without a new best.
STOP_AFTER_DECADES = 1.0
#: A solution is accepted when no optimality condition is breached by more than this fraction of lambda.
TOLERANCE = 1e-3
MAX_ITERATIONS = 100_000
#: The restricted fit is checked for convergence every this many iterations.
CHECK_EVERY = 25
#: The path stops, and says so, before a working set larger than this is built (9.3 MB a gene at 2,429 x 960).
MAX_WORKING_GROUPS = 800  # 15 GB of working matrix at float64, beside 57 GB of train blocks on an 80 GB GPU
# The working matrix and every iterate are float64; the blocks stay float32, the precision they were written
# at. Measured on the 100-gene set: in float32 three path points in a row ran to the 100,000-iteration cap
# with the breach held near 1e-4 in absolute terms; in float64 the same three converged in 750 to 1,025.
SOLVE_DTYPE = torch.float64
MAX_ADDED_PER_ROUND = 200
#: Blocks handled at once when a product with the data is taken.
PAIR_CHUNK = 100_000


@dataclass
class TrainData:
    """The train genomes' present blocks for one input set, and what standardises them."""

    blocks: torch.Tensor
    pair_row: torch.Tensor
    pair_col: torch.Tensor
    first: np.ndarray
    mean: torch.Tensor
    scale: torch.Tensor
    y: torch.Tensor
    n: int

    @property
    def n_groups(self) -> int:
        """Genes in the input set."""
        return len(self.first) - 1

    @property
    def dim(self) -> int:
        """Weights per gene."""
        return int(self.blocks.shape[1])


def standardisation(blocks: torch.Tensor, pair_col: torch.Tensor, n_groups: int, n: int
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Every gene's per-dimension mean and scale over the ``n`` train genomes, absent genomes counted as zeros.

    The same numbers ``StandardScaler`` gives on the zero-imputed matrix, including its rule that a
    dimension whose variance is within float32 rounding of zero is left unscaled.
    """
    total = torch.zeros((n_groups, blocks.shape[1]), dtype=torch.float64, device=blocks.device)
    squares = torch.zeros_like(total)
    for a in range(0, len(blocks), PAIR_CHUNK):
        x = blocks[a : a + PAIR_CHUNK].double()
        total.index_add_(0, pair_col[a : a + PAIR_CHUNK], x)
        squares.index_add_(0, pair_col[a : a + PAIR_CHUNK], x * x)
    mean = total / n
    variance = (squares / n - mean * mean).clamp_min(0.0)
    eps = float(np.finfo(np.float32).eps)
    constant = variance <= n * eps * variance + (n * mean * eps) ** 2
    return mean, torch.where(constant, torch.ones_like(variance), variance.sqrt())


def train_data_from_blocks(blocks: torch.Tensor, pair_row: torch.Tensor, pair_col: torch.Tensor,
                           n_groups: int, y: torch.Tensor) -> TrainData:
    """Assemble :class:`TrainData` from node-major blocks (``pair_col`` must not decrease)."""
    if len(pair_col) and bool((pair_col[1:] < pair_col[:-1]).any()):
        raise ValueError("blocks are not node-major: every gene's rows must be contiguous and genes ascend")
    counts = torch.bincount(pair_col, minlength=n_groups).cpu().numpy()
    first = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    mean, scale = standardisation(blocks, pair_col, n_groups, len(y))
    return TrainData(blocks=blocks, pair_row=pair_row, pair_col=pair_col, first=first, mean=mean, scale=scale,
                     y=y.to(torch.float32), n=len(y))


def load_train_data(store: NodeBlockStore, columns: np.ndarray, train_rows: np.ndarray, device: torch.device
                    ) -> TrainData:
    """Read the train blocks of ``columns`` (ascending) onto ``device``, shard by shard."""
    columns = np.asarray(columns, dtype=int)
    if (np.diff(columns) <= 0).any():
        raise ValueError("the input set's columns must ascend, so that blocks stay node-major")
    row_in_train = np.full(len(store.sample_ids), -1, dtype=np.int64)
    row_in_train[train_rows] = np.arange(len(train_rows))
    n_pairs = int(store.n_pairs["train"][columns].sum())
    blocks = torch.empty((n_pairs, store.dim), dtype=torch.float32, device=device)
    pair_row = torch.empty(n_pairs, dtype=torch.long, device=device)
    pair_col = torch.empty(n_pairs, dtype=torch.long, device=device)
    at = 0
    for shard_blocks, genome, position in store.iter_shards("train", columns):
        rows = row_in_train[genome]
        if (rows < 0).any():
            raise ValueError("the block store holds a train block for a genome the split table does not call train")
        stop = at + len(shard_blocks)
        blocks[at:stop] = torch.from_numpy(np.ascontiguousarray(shard_blocks, dtype=np.float32)).to(device)
        pair_row[at:stop] = torch.from_numpy(rows).to(device)
        pair_col[at:stop] = torch.from_numpy(position).to(device)
        at = stop
    if at != n_pairs:
        raise RuntimeError(f"read {at} train blocks, the index promises {n_pairs}")
    y = torch.from_numpy(store.label[train_rows].astype(np.float32)).to(device)
    return train_data_from_blocks(blocks, pair_row, pair_col, len(columns), y)


def group_gradient(data: TrainData, residual: torch.Tensor) -> torch.Tensor:
    """The loss's gradient on every gene's standardised block, ``[n_groups, dim]`` float64, from the blocks.

    ``residual`` is ``sigmoid(logit) - y`` per train genome. For gene *g* the gradient is
    ``(sum over its carriers of residual_i * x_ig  -  mean_g * sum_i residual_i) / (n * scale_g)``:
    the second term is every genome's share of the centring, carriers and non-carriers alike.
    """
    r = residual.double()
    total = torch.zeros((data.n_groups, data.dim), dtype=torch.float64, device=data.blocks.device)
    for a in range(0, len(data.blocks), PAIR_CHUNK):
        b = a + PAIR_CHUNK
        total.index_add_(0, data.pair_col[a:b], data.blocks[a:b].double() * r[data.pair_row[a:b]].unsqueeze(1))
    return (total - data.mean * r.sum()) / (data.n * data.scale)


def dense_groups(data: TrainData, cols: np.ndarray, group_chunk: int = 32) -> torch.Tensor:
    """The standardised matrix of the genes ``cols``, ``[n, len(cols), dim]`` float64, absent genomes filled in."""
    cols = np.asarray(cols, dtype=int)
    device = data.blocks.device
    x = torch.empty((data.n, len(cols), data.dim), dtype=SOLVE_DTYPE, device=device)
    for start in range(0, len(cols), group_chunk):
        part = cols[start : start + group_chunk]
        index = torch.from_numpy(part).to(device)
        mean, scale = data.mean[index], data.scale[index]
        x[:, start : start + len(part)] = (-(mean / scale)).to(SOLVE_DTYPE).unsqueeze(0)
        counts = data.first[part + 1] - data.first[part]
        if counts.sum() == 0:
            continue
        pairs = torch.from_numpy(np.concatenate([np.arange(data.first[c], data.first[c + 1]) for c in part])).to(device)
        slot = torch.repeat_interleave(torch.arange(len(part), device=device), torch.from_numpy(counts).to(device))
        values = ((data.blocks[pairs].double() - mean[slot]) / scale[slot]).to(SOLVE_DTYPE)
        x[data.pair_row[pairs], start + slot] = values
    return x


def _shrink_blocks(v: torch.Tensor, threshold: float) -> torch.Tensor:
    """The penalty's proximal step: each gene's block moved towards zero by ``threshold`` in norm."""
    norms = torch.linalg.vector_norm(v, dim=1, keepdim=True)
    return v * torch.clamp(1.0 - threshold / norms.clamp_min(1e-30), min=0.0)


def breach_of_optimality(gradient: torch.Tensor, intercept_gradient: float, beta: torch.Tensor, lam: float) -> float:
    """The largest breach of the first-order conditions over the genes given, as a fraction of ``lam``.

    A kept gene needs ``gradient + lam * beta / ||beta|| = 0``; a dropped one ``||gradient|| <= lam``; the
    intercept a zero gradient.
    """
    worst = abs(float(intercept_gradient))
    if len(beta):
        norms = torch.linalg.vector_norm(beta, dim=1)
        kept = norms > 0
        if bool(kept.any()):
            pull = gradient[kept] + lam * beta[kept] / norms[kept].unsqueeze(1)
            worst = max(worst, float(torch.linalg.vector_norm(pull, dim=1).max()))
        if bool((~kept).any()):
            worst = max(worst, float((torch.linalg.vector_norm(gradient[~kept], dim=1) - lam).clamp_min(0).max()))
    return worst / lam


def worst_breach(gradient: torch.Tensor, beta: torch.Tensor, lam: float) -> tuple[int, float, float]:
    """Which gene breaches the first-order conditions most: its row, its breach over ``lam``, its block's norm."""
    norms = torch.linalg.vector_norm(beta, dim=1)
    kept = norms > 0
    pull = torch.where(kept.unsqueeze(1), gradient + lam * beta / norms.clamp_min(1e-300).unsqueeze(1), gradient)
    breach = torch.where(kept, torch.linalg.vector_norm(pull, dim=1),
                         (torch.linalg.vector_norm(gradient, dim=1) - lam).clamp_min(0)) / lam
    row = int(breach.argmax())
    return row, float(breach[row]), float(norms[row])


def lipschitz_constant(x: torch.Tensor) -> float:
    """The largest curvature of the mean logistic loss over the weights of ``x`` and the intercept together.

    A quarter of the top eigenvalue of ``[x, 1][x, 1]' / n``, exact, with one per cent of headroom.
    """
    gram = x @ x.T
    gram += 1.0
    top = float(torch.linalg.eigvalsh(gram.double())[-1])
    return 1.01 * top / (4.0 * x.shape[0])


def solve_restricted(
    x: torch.Tensor, y: torch.Tensor, lam: float, beta: torch.Tensor, intercept: float, *,
    lipschitz: float, tol: float = TOLERANCE, max_iter: int = MAX_ITERATIONS, deadline: float | None = None,
) -> tuple[torch.Tensor, float, int, bool]:
    """Fit the group lasso on the genes of ``x`` alone, from a warm start.

    ``x`` is ``[n, k * dim]`` standardised, ``beta`` ``[k, dim]``. Accelerated proximal gradient at step
    ``1 / lipschitz``; the momentum restarts whenever it points against the last step. Returns the blocks,
    the intercept, the iterations used and whether the restricted optimality conditions were met to ``tol``.
    Past ``deadline`` (a ``time.perf_counter`` value) it returns unconverged at its next check.
    """
    n, (k, dim) = x.shape[0], beta.shape
    step = 1.0 / lipschitz

    def gradient(at_beta: torch.Tensor, at_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = torch.sigmoid(x @ at_beta.reshape(-1) + at_b) - y
        return (x.T @ residual).reshape(k, dim) / n, residual.mean()

    cur, cur_b = beta.clone(), torch.as_tensor(intercept, dtype=x.dtype, device=x.device)
    ahead, ahead_b = cur.clone(), cur_b.clone()
    t, converged, iteration = 1.0, False, 0
    for iteration in range(1, max_iter + 1):
        g, g_b = gradient(ahead, ahead_b)
        new, new_b = _shrink_blocks(ahead - step * g, step * lam), ahead_b - step * g_b
        against = float(((ahead - new) * (new - cur)).sum() + (ahead_b - new_b) * (new_b - cur_b)) > 0.0
        if against:
            t, ahead, ahead_b = 1.0, new, new_b
        else:
            t_next = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
            ahead, ahead_b = new + ((t - 1.0) / t_next) * (new - cur), new_b + ((t - 1.0) / t_next) * (new_b - cur_b)
            t = t_next
        cur, cur_b = new, new_b
        if iteration % CHECK_EVERY == 0 or iteration == max_iter:
            g, g_b = gradient(cur, cur_b)
            if breach_of_optimality(g, float(g_b), cur, lam) <= tol:
                converged = True
                break
            if deadline is not None and time.perf_counter() > deadline:
                break
    return cur, float(cur_b), iteration, converged


def lambda_path(lam_max: float, *, values_per_decade: int = VALUES_PER_DECADE, decades: float = DECADES) -> np.ndarray:
    """The ``lambda`` values of the path, strongest first: ``lam_max`` down by ``decades`` factors of ten."""
    return lam_max * 10.0 ** (-np.arange(round(decades * values_per_decade) + 1) / values_per_decade)


def fit_path(
    data: TrainData,
    *,
    lambdas: np.ndarray | None = None,
    values_per_decade: int = VALUES_PER_DECADE,
    decades: float = DECADES,
    tol: float = TOLERANCE,
    max_iter: int = MAX_ITERATIONS,
    max_working_groups: int = MAX_WORKING_GROUPS,
    max_added_per_round: int = MAX_ADDED_PER_ROUND,
    time_budget_seconds: float | None = None,
    on_point=None,
) -> tuple[list[dict], dict]:
    """Fit the joint group lasso along a path of ``lambda``, each fit warm-started from the last.

    Returns the path's points and a summary. A point holds ``lam``, the kept genes (``cols``, ascending
    indices into the input set), their blocks ``beta`` (standardised coordinates) and the intercept, with
    ``n_iter``, ``n_rounds`` (working-set rounds), ``n_working`` (the largest set solved), ``converged``,
    ``optimality_violation`` (over every gene, float64, from the blocks) and ``seconds``.
    ``on_point``, if given, is called with each new point and ends the path by returning ``False``.
    Past ``time_budget_seconds`` the path ends with the points it has: a point still being fitted when the
    budget runs out is discarded, never reported half-fitted.
    """
    deadline = None if time_budget_seconds is None else time.perf_counter() + time_budget_seconds
    device, y = data.blocks.device, data.y.to(SOLVE_DTYPE)
    prior = float(y.mean())
    intercept = math.log(prior / (1.0 - prior))
    residual = torch.full_like(y, prior) - y
    norms = torch.linalg.vector_norm(group_gradient(data, residual), dim=1)
    lam_max = float(norms.max())
    if lam_max == 0.0:
        raise ValueError("every gene's gradient is zero at the intercept-only fit: there is no path to fit")
    if lambdas is None:
        lambdas = lambda_path(lam_max, values_per_decade=values_per_decade, decades=decades)
    beta: dict[int, torch.Tensor] = {}
    points: list[dict] = []
    summary = {"lam_max": lam_max, "stopped_because": "the path ran whole"}
    for lam in (float(v) for v in lambdas):
        started = time.perf_counter()
        violators = torch.nonzero(norms > lam * (1.0 + tol)).flatten().cpu().numpy()
        working = sorted(set(beta) | set(violators[np.argsort(-norms[violators].cpu().numpy())][:max_added_per_round]))
        n_iter = n_rounds = n_working = 0
        converged = True
        too_large = out_of_time = False
        while True:
            if len(working) > max_working_groups:
                too_large = True
                break
            if deadline is not None and time.perf_counter() > deadline:
                out_of_time = True
                break
            n_rounds += 1
            n_working = max(n_working, len(working))
            if working:
                x = dense_groups(data, np.array(working)).reshape(data.n, -1)
                start = torch.stack([beta.get(c, torch.zeros(data.dim, dtype=SOLVE_DTYPE, device=device))
                                     for c in working])
                fitted, intercept, used, ok = solve_restricted(
                    x, y, lam, start, intercept, lipschitz=lipschitz_constant(x), tol=tol / 2.0, max_iter=max_iter,
                    deadline=deadline)
                if not ok and deadline is not None and time.perf_counter() > deadline:
                    out_of_time = True
                    break
                residual = torch.sigmoid(x @ fitted.reshape(-1) + intercept) - y
                n_iter += used
                converged = converged and ok
                if not ok:  # say where it stuck: a block on the edge of zero is the usual place
                    inside = (x.T @ residual).reshape(len(working), data.dim) / data.n
                    row, breach, norm = worst_breach(inside, fitted, lam)
                    logger.warning(
                        "lambda %.5g: the fit on %d genes stopped at %d iterations; the worst breach, %.2g of "
                        "lambda, is on gene %d, whose block has norm %.3g (the largest block: %.3g); intercept "
                        "gradient %.2g", lam, len(working), used, breach, working[row], norm,
                        float(torch.linalg.vector_norm(fitted, dim=1).max()), float(residual.mean()))
                kept = torch.linalg.vector_norm(fitted, dim=1) > 0
                beta = {c: fitted[j] for j, c in enumerate(working) if bool(kept[j])}
                del x
            gradient = group_gradient(data, residual)
            norms = torch.linalg.vector_norm(gradient, dim=1)
            outside = torch.ones(data.n_groups, dtype=torch.bool, device=device)
            if working:
                outside[torch.as_tensor(working, device=device)] = False
            violators = torch.nonzero(outside & (norms > lam * (1.0 + tol))).flatten().cpu().numpy()
            if len(violators) == 0:
                break
            worst_first = violators[np.argsort(-norms[violators].cpu().numpy())][:max_added_per_round]
            working = sorted(set(beta) | set(worst_first.tolist()))
        if too_large or out_of_time:
            summary["stopped_because"] = (
                f"lambda = {lam:.6g} needs a working set of more than {max_working_groups} genes" if too_large
                else f"the time budget ran out while lambda = {lam:.6g} was being fitted")
            logger.warning("path stopped: %s", summary["stopped_because"])
            break
        cols = np.array(sorted(beta), dtype=int)
        blocks = (torch.stack([beta[c] for c in cols]) if len(cols)
                  else torch.zeros((0, data.dim), dtype=SOLVE_DTYPE, device=device))
        full = torch.zeros((data.n_groups, data.dim), dtype=torch.float64, device=device)
        if len(cols):
            full[torch.from_numpy(cols).to(device)] = blocks.double()
        point = {
            "lam": lam, "cols": cols, "beta": blocks.cpu().numpy(), "intercept": float(intercept),
            "n_iter": n_iter, "n_rounds": n_rounds, "n_working": n_working, "converged": bool(converged),
            "optimality_violation": breach_of_optimality(gradient, float(residual.double().mean()), full, lam),
            "seconds": time.perf_counter() - started,
        }
        points.append(point)
        if on_point is not None and not on_point(point):
            summary["stopped_because"] = "validate went the set number of path points without a new best"
            break
    return points, summary


def reference_fit(data: TrainData, lam: float, *, tol: float = 1e-7) -> dict:
    """The same problem solved by skglm's dense group prox-Newton, for a small input set.

    A second, independent solver for the gate: it is given the dense standardised matrix of every gene of
    the input set, so it shares the standardisation with this module and nothing after it.
    """
    from skglm import GeneralizedLinearEstimator
    from skglm.datafits import LogisticGroup
    from skglm.penalties import WeightedGroupL2
    from skglm.solvers import GroupProxNewton
    from skglm.utils.data import grp_converter

    k, dim = data.n_groups, data.dim
    x = np.asfortranarray(dense_groups(data, np.arange(k)).reshape(data.n, -1).double().cpu().numpy())
    grp_indices, grp_ptr = grp_converter(dim, k * dim)
    model = GeneralizedLinearEstimator(
        datafit=LogisticGroup(grp_ptr=grp_ptr, grp_indices=grp_indices),
        penalty=WeightedGroupL2(alpha=lam, weights=np.ones(k), grp_ptr=grp_ptr, grp_indices=grp_indices),
        solver=GroupProxNewton(fit_intercept=True, tol=tol, max_iter=200, max_pn_iter=2000),
    )
    model.fit(x, np.where(data.y.cpu().numpy() > 0.5, 1.0, -1.0))
    beta = np.ravel(model.coef_).reshape(k, dim)
    return {"beta": beta, "intercept": float(np.ravel(model.intercept_)[0]),
            "cols": np.flatnonzero(np.linalg.norm(beta, axis=1) > 0)}


class OtherGenomes:
    """Scores the genomes that are not train from their own blocks, read a gene at a time and kept."""

    def __init__(self, store: NodeBlockStore, columns: np.ndarray, data: TrainData):
        self.store, self.columns = store, np.asarray(columns, dtype=int)
        self.mean, self.scale = data.mean.cpu().numpy(), data.scale.cpu().numpy()
        self._blocks: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def logits(self, point: dict) -> np.ndarray:
        """One logit per genome of the store; a train genome's is not meaningful and is not used."""
        z = np.full(len(self.store.sample_ids), point["intercept"], dtype=np.float64)
        for j, c in enumerate(point["cols"]):
            weights = point["beta"][j].astype(np.float64) / self.scale[c]
            z -= float(self.mean[c] @ weights)
            if c not in self._blocks:
                self._blocks[c] = self.store.read_node("other", int(self.columns[c]))
            blocks, genome = self._blocks[c]
            z[genome] += blocks.astype(np.float64) @ weights
        return z


def _auroc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def run(
    *,
    block_store: Path,
    split_table: Path,
    out_dir: Path,
    drug: str,
    arm: str,
    nodes: list[int] | None = None,
    ranking_csv: Path | None = None,
    top_n: int | None = None,
    all_nodes: bool = False,
    report_nodes: list[int] | None = None,
    values_per_decade: int = VALUES_PER_DECADE,
    decades: float = DECADES,
    stop_after_decades: float | None = STOP_AFTER_DECADES,
    tol: float = TOLERANCE,
    max_iter: int = MAX_ITERATIONS,
    max_working_groups: int = MAX_WORKING_GROUPS,
    reference_points: int = 0,
    time_budget_minutes: float | None = None,
    device: str | None = None,
    species: str | None = None,
) -> pd.DataFrame:
    """Fit one arm (an input set of genes) along its path, choose ``lambda`` on validate, write its tables.

    ``reference_points`` refits that many path points (the chosen one and others spread before it) with
    skglm's dense solver and records how far the two answers are apart; it is for a small input set.
    """
    store = NodeBlockStore.open(block_store)
    split_md5 = _md5(Path(split_table))
    if store.manifest.get("split_table_md5") != split_md5:
        raise ValueError(f"{store.directory} was written from another split table "
                         f"(md5 {store.manifest.get('split_table_md5')}, not {split_md5})")
    label_map, train_ids, validate_ids, _holdout = load_splits(split_table, species=species)
    if not np.array_equal(store.label, [label_map[s] for s in store.sample_ids]):
        raise ValueError(f"{store.directory} disagrees with the split table on the labels")
    row_of = {s: i for i, s in enumerate(store.sample_ids)}
    train_rows = np.array([row_of[s] for s in train_ids], dtype=int)
    validate_rows = np.array([row_of[s] for s in validate_ids], dtype=int)
    if not (store.split[train_rows] == "train").all() or not (store.split[validate_rows] == "validate").all():
        raise ValueError(f"{store.directory} does not agree with the split table on which genomes are train "
                         "and validate: it was written for another cohort")
    readout_rows = {name: np.array([row_of[s] for s in ids], dtype=int)
                    for name, ids in read_readout_ids(split_table, species).items()}

    chosen_nodes, selection = resolve_nodes(nodes=nodes, ranking_csv=ranking_csv, top_n=top_n, drug=drug,
                                            all_nodes=all_nodes)
    columns = np.arange(len(store.node_ids)) if chosen_nodes is None else np.sort(store.columns_of(chosen_nodes))
    node_ids = store.node_ids[columns]
    where = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    started = time.perf_counter()
    data = load_train_data(store, columns, train_rows, where)
    logger.info("%d genes, %d train genomes, %d train blocks on %s (%.0f s to load)", data.n_groups, data.n,
                len(data.blocks), where, time.perf_counter() - started)
    others = OtherGenomes(store, columns, data)
    label = store.label
    patience = None if stop_after_decades is None else round(stop_after_decades * values_per_decade)

    def on_point(point: dict) -> bool:
        point["logit"] = others.logits(point)
        point["validate_auroc"] = _auroc(label[validate_rows], point["logit"][validate_rows])
        for name, rows in readout_rows.items():
            point[f"{name}_auroc"] = _auroc(label[rows], point["logit"][rows])
        logger.info("lambda %.5g: %d genes kept, validate AUROC %.4f, %d iterations in %d rounds (working set %d), "
                    "violation %.2g%s, %.0f s", point["lam"], len(point["cols"]), point["validate_auroc"],
                    point["n_iter"], point["n_rounds"], point["n_working"], point["optimality_violation"],
                    "" if point["converged"] else " NOT CONVERGED", point["seconds"])
        seen.append(point["validate_auroc"])
        return patience is None or len(seen) - 1 - int(np.nanargmax(seen)) < patience

    seen: list[float] = []
    points, summary = fit_path(
        data, values_per_decade=values_per_decade, decades=decades, tol=tol, max_iter=max_iter,
        max_working_groups=max_working_groups, on_point=on_point,
        time_budget_seconds=None if time_budget_minutes is None else 60.0 * time_budget_minutes)
    if not points:
        raise RuntimeError(f"no path point was fitted: {summary['stopped_because']}")
    best = int(np.nanargmax([p["validate_auroc"] for p in points]))  # the first maximum: the strongest penalty
    point = points[best]

    reference_rows: dict[int, dict] = {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{arm}_joint_group_lasso"

    def write_path() -> None:
        pd.DataFrame.from_records([{
            "arm": arm, "lam": p["lam"], "lam_over_lam_max": p["lam"] / summary["lam_max"],
            "validate_auroc": p["validate_auroc"], "n_genes_kept": len(p["cols"]), "n_iter": p["n_iter"],
            "n_rounds": p["n_rounds"], "n_working": p["n_working"], "converged": p["converged"],
            "optimality_violation": p["optimality_violation"], "seconds": p["seconds"], "is_chosen": i == best,
            **{f"{name}_auroc_report_only": p[f"{name}_auroc"] for name in readout_rows},
            **reference_rows.get(i, {}),
        } for i, p in enumerate(points)]).to_csv(out_dir / f"{stem}_path_{drug}.csv", index=False)

    write_path()

    threshold = youden_threshold(label[validate_rows], expit(point["logit"][validate_rows]))
    records, scores_out = [], {}
    for name, rows in readout_rows.items():
        y, logit = label[rows], point["logit"][rows]
        prob = expit(logit)
        metrics = compute_full_metrics(y, prob)
        at_threshold = compute_full_metrics(y, prob, threshold=threshold)
        records.append({
            "arm": arm, "drug": drug, "penalty": "group_lasso", "input_set": selection["selection"],
            "n_nodes": data.n_groups, "lam": point["lam"], "lam_over_lam_max": point["lam"] / summary["lam_max"],
            "strength_selected_on": "validate", "fitted_on": "train", "readout": name, "n_train": data.n,
            "n_validate": len(validate_rows), "n_eval": len(rows), "n_eval_pos": int(y.sum()),
            "validate_auroc": point["validate_auroc"], "auroc": metrics.get("auroc"), "auprc": metrics.get("auprc"),
            "auroc_ties_at_4_places": _auroc(y, np.round(logit, TIE_DECIMALS)),
            "n_distinct_scores": int(len(np.unique(logit))),
            "balanced_accuracy": at_threshold.get("balanced_accuracy"),
            "sensitivity": at_threshold.get("sensitivity"), "specificity": at_threshold.get("specificity"),
            "threshold": threshold, "threshold_selected_on": "validate", "n_genes_kept": len(point["cols"]),
            "converged": point["converged"], "optimality_violation": point["optimality_violation"],
            "n_path_points": len(points), "path_stopped_because": summary["stopped_because"],
            "best_is_last_path_point": best == len(points) - 1,
        })
        scores_out[f"joint__{name}__ids"] = store.sample_ids[rows].astype(str)
        scores_out[f"joint__{name}__prob"] = prob.astype(float)
        scores_out[f"joint__{name}__label"] = y.astype(int)
    result = pd.DataFrame.from_records(records)
    result.to_csv(out_dir / f"{stem}_{drug}.csv", index=False)
    np.savez_compressed(out_dir / f"{stem}_scores_{drug}.npz", **scores_out)

    cols = point["cols"]
    if len(cols):
        x = dense_groups(data, cols)
        blocks = torch.from_numpy(point["beta"]).to(where)
        spread = torch.einsum("nkd,kd->nk", x, blocks).std(dim=0).cpu().numpy()
        del x
    else:
        spread = np.empty(0)
    order = np.argsort(-spread, kind="stable")
    rank = np.empty(len(order), dtype=int)
    rank[order] = np.arange(1, len(order) + 1)
    weights = pd.DataFrame({
        "arm": arm, "lam": point["lam"], "node_id": node_ids[cols],
        "block_norm": np.linalg.norm(point["beta"], axis=1) if len(cols) else np.empty(0),
        "train_logit_sd": spread, "rank_by_train_logit_sd": rank,
        "n_train_carriers": store.n_pairs["train"][columns][cols],
    })
    weights.to_csv(out_dir / f"{stem}_weights_{drug}.csv", index=False)
    mean, scale = data.mean.cpu().numpy(), data.scale.cpu().numpy()
    np.savez_compressed(out_dir / f"{stem}_coefficients_{drug}.npz", node_ids=node_ids[cols], beta=point["beta"],
                        mean=mean[cols], scale=scale[cols], intercept=point["intercept"], lam=point["lam"])

    named = weights[weights["node_id"].isin(report_nodes or [])]
    reference_picks = (sorted({best, *np.linspace(1, max(best, 1), reference_points, dtype=int).tolist()}
                              & set(range(len(points)))) if reference_points else [])
    manifest = {
        "analysis": "fit_joint_group_lasso", "arm": arm, "drug": drug,
        "objective": "mean logistic loss + lambda * sum over genes of the 2-norm of the gene's block; "
                     "intercept unpenalised; each dimension standardised on train, absent genes as zeros",
        "solver": "working sets, each solved by accelerated proximal gradient with restarts; every gene's "
                  "optimality condition checked from the blocks in float64",
        "selection": selection, "n_nodes": int(data.n_groups), "block_store": str(store.directory),
        "block_store_manifest": store.manifest, "split_table": str(split_table), "split_table_md5": split_md5,
        "species": species, "device": str(where), "lam_max": summary["lam_max"], "lam_chosen": point["lam"],
        "path": {"values_per_decade": values_per_decade, "decades": decades,
                 "stops_after_decades_without_a_new_best": stop_after_decades,
                 "stopped_because": summary["stopped_because"], "n_points": len(points)},
        "tolerance": tol, "max_iterations": max_iter, "max_working_groups": max_working_groups,
        "time_budget_minutes": time_budget_minutes,
        "splits": {"train": len(train_ids), "validate": len(validate_ids),
                   **{k: len(v) for k, v in readout_rows.items()}},
        "reported_nodes": named[["node_id", "block_norm", "rank_by_train_logit_sd"]].to_dict(orient="records"),
        "reference_checks": {}, "reference_checks_asked_for_at_lambda": [points[i]["lam"] for i in reference_picks],
        "seconds_fitting": float(sum(p["seconds"] for p in points)),
        "git_sha": _git_sha(),
    }
    manifest_path = out_dir / f"{stem}_{drug}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))

    # The reference fits come last and are recorded one at a time: skglm can take longer on one point than
    # the whole path took here, and a job that runs out of time must still leave the tables above.
    for index in reference_picks:
        mine = points[index]
        started = time.perf_counter()
        ref = reference_fit(data, mine["lam"])
        full = np.zeros((data.n_groups, data.dim))
        full[mine["cols"]] = mine["beta"]
        ref_point = {"cols": ref["cols"], "beta": ref["beta"][ref["cols"]], "intercept": ref["intercept"]}
        ref_logit = others.logits(ref_point)
        reference_rows[index] = {
            "reference_n_genes_kept": len(ref["cols"]),
            "reference_n_genes_kept_by_one_solver_only": len(set(ref["cols"]) ^ set(mine["cols"])),
            "reference_max_abs_weight_difference": float(np.abs(ref["beta"] - full).max()),
            "reference_largest_weight": float(np.abs(ref["beta"]).max()),
            "reference_max_abs_logit_difference": float(np.abs(ref_logit - mine["logit"])[validate_rows].max()),
            "reference_validate_auroc": _auroc(label[validate_rows], ref_logit[validate_rows]),
            "reference_seconds": time.perf_counter() - started,
        }
        logger.info("reference fit at lambda %.5g: %s", mine["lam"], reference_rows[index])
        write_path()
        manifest["reference_checks"] = {str(points[i]["lam"]): row for i, row in reference_rows.items()}
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    return result


def build_parser() -> argparse.ArgumentParser:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--block-store", type=Path, required=True, help="A store written by write_node_block_store.")
    p.add_argument("--split-table", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drug", required=True)
    p.add_argument("--arm", required=True, help="Names the output files.")
    p.add_argument("--nodes", type=int, nargs="*", default=None, help="The input set, as explicit node ids.")
    p.add_argument("--ranking-csv", type=Path, default=None)
    p.add_argument("--top-n", type=int, default=None)
    p.add_argument("--all-nodes", action="store_true", help="The input set is every node of the block store.")
    p.add_argument("--report-nodes", type=int, nargs="*", default=None,
                   help="Nodes whose block norm and rank are copied into the manifest.")
    p.add_argument("--values-per-decade", type=int, default=VALUES_PER_DECADE)
    p.add_argument("--decades", type=float, default=DECADES)
    p.add_argument("--stop-after-decades", type=float, default=STOP_AFTER_DECADES,
                   help="Stop the path once validate has gone this many factors of ten of lambda without a new "
                        "best. A negative value runs the path whole.")
    p.add_argument("--tolerance", type=float, default=TOLERANCE)
    p.add_argument("--max-iterations", type=int, default=MAX_ITERATIONS)
    p.add_argument("--max-working-groups", type=int, default=MAX_WORKING_GROUPS)
    p.add_argument("--reference-points", type=int, default=0,
                   help="Refit this many path points with skglm's dense solver (a small input set only).")
    p.add_argument("--time-budget-minutes", type=float, default=None,
                   help="End the path with the points it has once fitting has taken this long, so that the "
                        "tables are written before a job's wall time.")
    p.add_argument("--device", default=None, help="cuda or cpu; cuda where there is one.")
    p.add_argument("--species", default=None)
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    result = run(
        block_store=args.block_store, split_table=args.split_table, out_dir=args.out_dir, drug=args.drug,
        arm=args.arm, nodes=args.nodes or None, ranking_csv=args.ranking_csv, top_n=args.top_n,
        all_nodes=args.all_nodes, report_nodes=args.report_nodes, values_per_decade=args.values_per_decade,
        decades=args.decades, stop_after_decades=None if args.stop_after_decades < 0 else args.stop_after_decades,
        tol=args.tolerance, max_iter=args.max_iterations, max_working_groups=args.max_working_groups,
        reference_points=args.reference_points, time_budget_minutes=args.time_budget_minutes,
        device=args.device, species=args.species,
    )
    cols = ["arm", "n_nodes", "lam_over_lam_max", "readout", "n_eval", "validate_auroc", "auroc", "n_genes_kept",
            "converged", "optimality_violation", "path_stopped_because"]
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(result[cols].to_string(index=False))


if __name__ == "__main__":
    main()
