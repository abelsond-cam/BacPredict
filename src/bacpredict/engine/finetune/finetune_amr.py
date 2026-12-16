"""Fine-tune Bacformer for AMR — the single trainer shared by every organism (TB, Kp, …).

Labels are injected at load time from the split CSV; no pre-built per-experiment ``.pt`` copies are
required. Pass ``--embeddings-dir`` at the organism's ESM-C store and ``--task`` (e.g. ``tb_ast`` /
``kleb_ast``) to label ``results.json``. The model trains in **bf16** master weights (the deployed AST
setting) — do Stage-A smokes on GPU. Drug column names are organism-specific (TB uses US spellings,
e.g. ``rifampin``).

**Split-table mode** (``--split-table <drug>_split.csv``, the multi-species AMR work). Train / validate /
holdout and the labels all come from the one table, read through :mod:`bacpredict.engine.splits` alone
(no AST sheet, no k-fold, no ``train_val_eval``). Each ``--extra-holdouts`` split (default ``holdout_st``, the
zero-shot held-out ST) is scored with the same best model as the holdout. ``results.json`` keeps the holdout's
metrics in ``metrics`` and adds a ``holdouts`` block with every holdout's metrics, per-class counts and, when the
table holds more than one species, per-species metrics. Per-sample scores go to ``eval_scores.npz`` (holdout)
and ``eval_scores_<split>.npz`` (each extra holdout), and the whole run's training history to ``trainer_state.json``
(the surviving checkpoint's own copy stops at the best step). Without ``--split-table`` the trainer is unchanged.

**MIC mode** (``--mic-objective mse|censored`` with ``--mic-table <drug>_mic_intervals.csv``, the PsA MIC
comparison). The same network predicts ``mu``, the log2 MIC in doubling dilutions from the drug's EUCAST R
breakpoint, trained either by least squares on a hand-imputed point or by the interval-censored Gaussian
likelihood on the interval the assay actually reports. The R/S call is ``mu > 0`` and the probability is
``Phi(mu/sigma)``, with ``sigma`` re-fitted once on **validate** at the selected checkpoint
(:mod:`bacpredict.engine.finetune.mic_trainer`). ``--mic-table`` with the default ``--mic-objective bce``
leaves the incumbent loss alone and only restricts which cells it trains on, which is the control arm.
"""
import hashlib
import json
import os
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from bacformer.modeling.trainer import BacformerLargeTrainer
from tap import Tap
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoModelForSequenceClassification,
    EarlyStoppingCallback,
    TrainingArguments,
)

from bacpredict.engine.config import organism
from bacpredict.engine.finetune.censored_mic_loss import (
    ASSAY_SIGMA_DILUTIONS,
    calibration_scores,
    censored_log_likelihood,
    fit_sigma,
    mic_agreement,
    prob_resistant,
)
from bacpredict.engine.finetune.checkpoints import tolerate_custom_problem_type
from bacpredict.engine.finetune.datasets import (
    IntervalInjectingFileDataset,
    LabelInjectingFileDataset,
    PoolMaskDataset,
)
from bacpredict.engine.finetune.metrics import (
    build_results_payload,
    compute_full_metrics,
    compute_metrics_binary_genome_pred,
    per_class_metrics,
    write_results_json,
)
from bacpredict.engine.finetune.mic_trainer import (
    MIC_OBJECTIVES,
    MicBacformerTrainer,
    MicEvalMetrics,
    censor_map,
    interval_map,
    load_interval_table,
)
from bacpredict.engine.finetune.split_utils import generate_kfold_splits
from bacpredict.engine.splits.load_splits import load_split_ids, load_split_species, load_splits
from bacpredict.engine.splits.subsample import subsample_balanced

# Maps the --task label to its OrganismConfig key, so store paths default off the chosen task.
_TASK_TO_ORGANISM = {"tb_ast": "tb", "kleb_ast": "kp", "pa_ast": "pa"}
# Tasks that train only from a split table: their labels hold fractional (conflicting) cells and genomes with no
# embedding, which the AST-sheet paths would cast to 0 with int() or fail on mid-run (PROJECT_STATE §3.6 Caveats).
_SPLIT_TABLE_ONLY_TASKS = {"pa_ast"}
# The extra holdouts scored by default in split-table mode: the zero-shot held-out ST.
DEFAULT_EXTRA_HOLDOUTS = ("holdout_st",)
_HOLDOUT = "holdout"
# Which cells of a split table a MIC run keeps: every cell that has a usable interval row, or only those whose
# interval came from a measured MIC. The second is what makes the BCE and least-squares arms comparable, since
# neither can use a bare R/S call as anything but a label.
MIC_CELL_SETS = ("all", "mic_only")


############################################################## Split-table mode ##############################################################


@dataclass
class SplitTableSplits:
    """What one ``<drug>_split.csv`` gives the trainer: labels, the three training splits, the extra holdouts."""

    path: str
    md5: str
    label_map: dict[str, int]
    train: list[str]
    validate: list[str]
    holdout: list[str]
    extra: dict[str, list[str]] = field(default_factory=dict)
    species: dict[str, str] = field(default_factory=dict)
    smoke: bool = False

    @property
    def holdouts(self) -> dict[str, list[str]]:
        """Every split scored after training, ``holdout`` first."""
        return {_HOLDOUT: self.holdout, **self.extra}

    @property
    def multi_species(self) -> bool:
        """True when the table holds more than one species (then every holdout is also scored per species)."""
        return len(set(self.species.values())) > 1


def _md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_split_table(
    split_table: str | Path,
    extra_holdouts: tuple[str, ...] | list[str] = DEFAULT_EXTRA_HOLDOUTS,
    *,
    n_samples: int = 10000,
    seed: int = 1,
) -> SplitTableSplits:
    """Read a drug's split table into the trainer's splits, through ``engine.splits`` only.

    ``load_splits`` gives the labels and train/validate/holdout, ``load_split_ids`` each extra holdout and
    ``load_split_species`` the species column: one read, one row filter (clean 0/1 labels, first row per Sample).

    ``n_samples == 10`` is the Stage A/B smoke: a class-balanced 10 of ``train`` (seeded), used as train, validate
    and holdout alike (the overfit check), and a class-balanced 10 of each extra holdout so its scoring path runs.
    Otherwise train, validate and holdout must be non-empty; an extra holdout may be empty (a drug no genome of the
    held-out ST is labelled for) and is then recorded with ``n_samples == 0``.
    """
    split_table = str(split_table)
    names = list(extra_holdouts)
    if len(set(names)) != len(names):
        raise ValueError(f"--extra-holdouts names a split twice: {names}")
    reserved = {"train", "validate", _HOLDOUT} & set(names)
    if reserved:
        raise ValueError(f"--extra-holdouts must name splits besides train/validate/holdout, got {sorted(reserved)}")

    label_map, train, validate, holdout = load_splits(split_table)
    extra = {name: load_split_ids(split_table, name) for name in names}
    species = load_split_species(split_table)

    smoke = n_samples == 10
    if smoke:
        train = subsample_balanced(train, label_map, max_n=10, seed=seed)
        validate = holdout = train
        extra = {name: subsample_balanced(ids, label_map, max_n=10, seed=seed) for name, ids in extra.items()}
        if not train:
            raise RuntimeError(f"{split_table}: no train rows with a 0/1 label")
    else:
        empty = [name for name, ids in (("train", train), ("validate", validate), (_HOLDOUT, holdout)) if not ids]
        if empty:
            raise RuntimeError(f"{split_table}: no rows with a 0/1 label in {empty}")
    return SplitTableSplits(path=split_table, md5=_md5(split_table), label_map=label_map, train=train,
                            validate=validate, holdout=holdout, extra=extra, species=species, smoke=smoke)


def missing_embeddings(sample_ids: list[str], embeddings_dir: str | Path) -> list[str]:
    """Samples with no ``<Sample>_esm_embeddings.pt`` on disk (a dangling symlink counts as missing)."""
    root = Path(embeddings_dir)
    return [s for s in dict.fromkeys(sample_ids) if not (root / f"{s}_esm_embeddings.pt").exists()]


def holdout_report(
    sample_ids: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    species: dict[str, str],
    by_species: bool,
    scores_file: str,
) -> dict:
    """One holdout's block in ``results.json``: §0.4 metrics + per-class, and per species when asked."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()

    def _metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
        return {**compute_full_metrics(yt, yp), "per_class": per_class_metrics(yt, yp)}

    block: dict = {"n_samples": len(sample_ids), "scores": scores_file, "metrics": _metrics(y_true, y_prob)}
    if by_species:
        sp = np.asarray([species.get(s, "") for s in sample_ids], dtype=object)
        block["by_species"] = {name: _metrics(y_true[sp == name], y_prob[sp == name]) for name in sorted(set(sp))}
    return block


def write_scores(
    path: str | Path,
    sample_ids: list[str],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    drug: str,
    split: str,
    species: dict[str, str],
    score: np.ndarray | None = None,
) -> None:
    """Per-sample scores of one holdout, in the ``eval_scores.npz`` layout (row i is ``sample_ids[i]``).

    Adds ``split`` (per row, as ``score_cohort`` does) and ``species`` (``""`` when the table has none). There is
    no tuned threshold here, so ``operating_threshold`` is NaN.

    ``score`` is the model's **raw scalar output** before any link — the logit for a binary arm, ``mu`` for a
    MIC arm. It is what a post-hoc calibration fit needs: a probability that has saturated to 1.0 in float
    cannot be inverted back to the logit that produced it. Added as an extra array, so every existing reader
    of this file is unaffected.
    """
    arrays = {
        "y_true": np.asarray(y_true).astype(int),
        "y_prob": np.asarray(y_prob).astype(float),
        "sample_ids": np.asarray(sample_ids, dtype=np.str_),
        "drug": np.array(drug),
        "split": np.asarray([split] * len(sample_ids), dtype=np.str_),
        "species": np.asarray([species.get(s, "") for s in sample_ids], dtype=np.str_),
        "operating_threshold": np.array(np.nan),
    }
    if score is not None:
        arrays["score"] = np.asarray(score).astype(float)
    np.savez(path, **arrays)


def scores_filename(split: str) -> str:
    """``eval_scores.npz`` for the holdout (what every existing reader looks for), ``eval_scores_<split>.npz`` else."""
    return "eval_scores.npz" if split == _HOLDOUT else f"eval_scores_{split}.npz"


def predict_holdout(
    trainer, dataset, sample_ids: list[str], label_map: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(y_true, y_prob, logits)`` for ``sample_ids`` in order, from ``trainer.predict`` on their dataset.

    Row i must be ``sample_ids[i]``: the scores file pairs them by position. So nothing is dropped (the trainer
    path's ``-100`` filter would shift every later row) and the predicted labels must equal the table's, in order.
    """
    preds = trainer.predict(dataset)
    logits = torch.as_tensor(preds.predictions).flatten()
    labels = torch.as_tensor(preds.label_ids).flatten().long()
    if logits.numel() != len(sample_ids) or labels.numel() != len(sample_ids):
        raise RuntimeError(f"predict returned {logits.numel()} scores and {labels.numel()} labels for "
                           f"{len(sample_ids)} samples")
    y_true = labels.cpu().numpy().astype(int)
    expected = np.asarray([label_map[s] for s in sample_ids], dtype=int)
    if not np.array_equal(y_true, expected):
        raise RuntimeError("predict's labels are not the split table's, in order: scores would mis-pair with samples")
    return (y_true, torch.sigmoid(logits.float()).cpu().numpy().astype(float),
            logits.float().cpu().numpy().astype(float))


def write_split_table_results(
    trainer,
    make_dataset,
    splits: SplitTableSplits,
    *,
    output_dir: str,
    task: str,
    drug: str,
    model_name_or_path: str,
    model_revision: str | None,
    split_source: str,
    n_train: int,
    n_validate: int,
    run_config: dict,
    validate_ids: list[str] | None = None,
) -> dict:
    """Score every holdout of a split table with the trained (best) model; write the npz files and ``results.json``.

    ``metrics`` is the holdout's, as in every other ``results.json``; ``holdouts`` holds each holdout's block
    (:func:`holdout_report`), ``holdout`` first. Returns the payload.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    blocks: dict[str, dict] = {}
    for name, ids in splits.holdouts.items():
        scores_file = scores_filename(name)
        if ids:
            print(f"Running post-training evaluation on {name}: {len(ids)} samples.")
            y_true, y_prob, logits = predict_holdout(trainer, make_dataset(ids), ids, splits.label_map)
        else:
            print(f"No {name} samples for {drug}: recorded with n_samples 0.")
            y_true, y_prob, logits = (np.zeros(0, dtype=int), np.zeros(0), np.zeros(0))
        write_scores(out / scores_file, ids, y_true, y_prob, drug=drug, split=name, species=splits.species,
                     score=logits)
        blocks[name] = holdout_report(ids, y_true, y_prob, splits.species, splits.multi_species, scores_file)
    if validate_ids:
        # Validate scores, so this arm's probabilities can be temperature-scaled post hoc on the same split a
        # MIC arm re-fits its sigma on. Without them a binary arm can only be compared untempered against a
        # tempered one, which would credit the estimator with the scaling.
        print(f"Scoring validate for post-hoc calibration: {len(validate_ids)} samples.")
        v_true, v_prob, v_logits = predict_holdout(trainer, make_dataset(validate_ids), validate_ids,
                                                   splits.label_map)
        write_scores(out / "eval_scores_validate.npz", validate_ids, v_true, v_prob, drug=drug,
                     split="validate", species=splits.species, score=v_logits)

    payload = build_results_payload(
        task=task,
        drug=drug,
        model_name_or_path=model_name_or_path,
        checkpoint_dir=str(out.resolve()),
        split_source=split_source,
        metrics=blocks[_HOLDOUT]["metrics"],
        n_evaluate=len(splits.holdout),
        model_revision=model_revision,
        run_config=run_config,
        versions={"torch": torch.__version__, "transformers": transformers.__version__},
    )
    payload["split"].update({
        "table": splits.path,
        "table_md5": splits.md5,
        "n_train": n_train,
        "n_validate": n_validate,
        "extra_holdouts": list(splits.extra),
    })
    if splits.species:
        payload["species"] = sorted(set(splits.species.values()))
    payload["holdouts"] = blocks
    results_path = out / "results.json"
    write_results_json(results_path, payload)
    print(f"Wrote results JSON: {results_path}")
    for name, block in blocks.items():
        m = block["metrics"]
        print(f"  {name}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} sens={m['sensitivity']:.4f} "
              f"spec={m['specificity']:.4f} bal_acc={m['balanced_accuracy']:.4f} n={m['n_samples']}")
        for sp, sm in block.get("by_species", {}).items():
            print(f"    {sp}: AUROC={sm['auroc']:.4f} n={sm['n_samples']}")
    return payload


############################################################## MIC arms ##############################################################


def resolve_mic_cells(
    splits: SplitTableSplits,
    table_path: str | Path,
    objective: str,
    cells: str,
) -> tuple[SplitTableSplits, dict[str, tuple[float, float, float, float]], dict[str, str], dict]:
    """Restrict a split table's cells to those a MIC arm can use, and build its interval and censoring maps.

    **Nothing here reassigns a split.** Each genome keeps the train / validate / holdout slot
    ``engine.splits`` gave it; a MIC arm only drops genomes, so every arm is scored on a subset of the same
    holdout and the comparison stays paired. What is dropped is reported per split, because the drop is not
    random: a cell with no measured MIC is a cell whose label came from a disk zone or a bare call, and those
    are not spread evenly over the resistant and susceptible genomes.

    ``cells="mic_only"`` keeps cells whose interval came from a measured MIC — the set the least-squares arm
    can use at all, and therefore the set the BCE control (arm 0') must be restricted to for the two to be
    comparable. ``cells="all"`` keeps every cell with a usable interval, bare calls included as the open
    interval on one side of the breakpoint.

    Returns
    -------
    splits : SplitTableSplits
        The same table with every split filtered.
    intervals : dict
        ``Sample -> (ast_label, lo, hi, point)``.
    censor : dict
        ``Sample -> censor class``.
    report : dict
        Per-split kept/dropped counts and the resistant share before and after, for ``results.json``.
    """
    if cells not in MIC_CELL_SETS:
        raise ValueError(f"--mic-cells must be one of {MIC_CELL_SETS}, got {cells!r}")
    if objective == "mse" and cells != "mic_only":
        raise ValueError("--mic-objective mse imputes a point MIC, which a bare R/S call does not have: "
                         "run it with --mic-cells mic_only")
    table = load_interval_table(table_path)
    if cells == "mic_only":
        table = table[table["basis"].astype(str) == "mic"]
    intervals = interval_map(table, "mse" if objective == "mse" else "censored")
    censor = censor_map(table)

    def _keep(ids: list[str]) -> list[str]:
        return [i for i in ids if i in intervals]

    def _pct_r(ids: list[str]) -> float:
        return round(100.0 * sum(splits.label_map[i] for i in ids) / len(ids), 2) if ids else float("nan")

    report = {"table": str(table_path), "cells": cells, "objective": objective, "by_split": {}}
    kept: dict[str, list[str]] = {}
    for name, ids in {"train": splits.train, "validate": splits.validate, **splits.holdouts}.items():
        kept[name] = _keep(ids)
        report["by_split"][name] = {"n_before": len(ids), "n_after": len(kept[name]),
                                    "pct_resistant_before": _pct_r(ids), "pct_resistant_after": _pct_r(kept[name])}
        print(f"  {name}: {len(ids)} -> {len(kept[name])} cells "
              f"({report['by_split'][name]['pct_resistant_before']}% R -> "
              f"{report['by_split'][name]['pct_resistant_after']}% R)")
    empty = [n for n in ("train", "validate", _HOLDOUT) if not kept[n]]
    if empty:
        raise RuntimeError(f"{table_path}: no usable MIC cells left in {empty}")
    filtered = SplitTableSplits(
        path=splits.path, md5=splits.md5, label_map=splits.label_map, train=kept["train"],
        validate=kept["validate"], holdout=kept[_HOLDOUT],
        extra={n: kept[n] for n in splits.extra}, species=splits.species, smoke=splits.smoke)
    return filtered, intervals, censor, report


def predict_mic(trainer, dataset, sample_ids: list[str], intervals: dict) -> tuple[np.ndarray, ...]:
    """``(mu, y_true, lo, hi)`` for ``sample_ids`` in order, from ``trainer.predict`` on their dataset.

    Row i must be ``sample_ids[i]`` (the scores file pairs them by position), so this checks the returned
    binary labels against the interval map's, exactly as :func:`predict_holdout` checks them against the split
    table's.
    """
    preds = trainer.predict(dataset)
    mu = np.asarray(preds.predictions, dtype=float).reshape(-1)
    labels = np.asarray(preds.label_ids, dtype=float).reshape(-1, 4)
    if mu.size != len(sample_ids) or labels.shape[0] != len(sample_ids):
        raise RuntimeError(f"predict returned {mu.size} scores and {labels.shape[0]} labels for "
                           f"{len(sample_ids)} samples")
    expected = np.asarray([intervals[s][0] for s in sample_ids], dtype=float)
    if not np.array_equal(labels[:, 0], expected):
        raise RuntimeError("predict's labels are not the interval table's, in order: scores would mis-pair")
    return mu, labels[:, 0].astype(int), labels[:, 1], labels[:, 2]


def write_mic_scores(path: str | Path, sample_ids: list[str], y_true, y_prob, mu, lo, hi, *,
                     drug: str, split: str, species: dict[str, str], sigma: float) -> None:
    """Per-sample scores of one MIC holdout: the ``eval_scores.npz`` layout plus ``mu``, the interval and ``sigma``.

    Every existing reader of ``eval_scores.npz`` wants ``y_true``/``y_prob``/``sample_ids`` and finds them
    unchanged; the MIC columns are additional, so the ladder, the attribution and the band read-outs keep
    working on a MIC arm's output without knowing it is one.
    """
    np.savez(
        path,
        y_true=np.asarray(y_true).astype(int), y_prob=np.asarray(y_prob).astype(float),
        sample_ids=np.asarray(sample_ids, dtype=np.str_), drug=np.array(drug),
        split=np.asarray([split] * len(sample_ids), dtype=np.str_),
        species=np.asarray([species.get(s, "") for s in sample_ids], dtype=np.str_),
        operating_threshold=np.array(np.nan),
        mu=np.asarray(mu).astype(float), lo=np.asarray(lo).astype(float), hi=np.asarray(hi).astype(float),
        sigma=np.array(float(sigma)),
        # the same key a binary arm writes: the model's raw scalar output, before any link
        score=np.asarray(mu).astype(float),
    )


def write_mic_split_table_results(
    trainer,
    make_dataset,
    splits: SplitTableSplits,
    *,
    intervals: dict,
    censor: dict,
    cell_report: dict,
    output_dir: str,
    task: str,
    drug: str,
    model_name_or_path: str,
    model_revision: str | None,
    split_source: str,
    run_config: dict,
) -> dict:
    """Score a MIC arm: re-fit ``sigma`` on validate, then write every holdout's metrics, MIC block and npz.

    The order matters and is the decision of record. ``sigma`` is fitted **once**, on **validate**, with the
    selected checkpoint's ``mu`` held fixed — a single scale parameter on a split the training loss never saw,
    which is temperature scaling. It is then used for every holdout. Fitting it on each holdout would make the
    reported calibration unfalsifiable; fitting it on train would inherit the weights' own over-confidence.

    Each holdout block carries, beside the usual §0.4 metrics, a ``mic`` block with ``sigma``, the censored
    NLL, interval coverage, essential and absolute agreement, and the calibration the *training* ``sigma``
    would have given — so the size of the temperature-scaling correction is on the record rather than hidden
    inside the headline number.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Re-fitting sigma on validate ({len(splits.validate)} genomes) at the selected checkpoint.")
    mu_v, _, lo_v, hi_v = predict_mic(trainer, make_dataset(splits.validate), splits.validate, intervals)
    fit = fit_sigma(mu_v, lo_v, hi_v)
    sigma, sigma_train = fit["sigma"], trainer.sigma
    # the same file a binary arm writes, so the collector applies one rule to every arm
    write_mic_scores(out / "eval_scores_validate.npz", splits.validate,
                     np.asarray([intervals[s][0] for s in splits.validate], dtype=int),
                     prob_resistant(mu_v, sigma), mu_v, lo_v, hi_v,
                     drug=drug, split="validate", species=splits.species, sigma=sigma)
    print(f"  sigma: train {sigma_train:.4f} -> validate re-fit {sigma:.4f} dilutions "
          f"(validate mean NLL {fit['mean_nll']:.4f}, n={fit['n']}, at_bound={fit['at_bound']}; "
          f"assay floor {ASSAY_SIGMA_DILUTIONS} would give {fit['sigma_assay_floor']:.4f})")

    blocks: dict[str, dict] = {}
    for name, ids in splits.holdouts.items():
        scores_file = scores_filename(name)
        if ids:
            print(f"Running post-training evaluation on {name}: {len(ids)} samples.")
            mu, y_true, lo, hi = predict_mic(trainer, make_dataset(ids), ids, intervals)
        else:
            print(f"No {name} samples for {drug}: recorded with n_samples 0.")
            mu, y_true, lo, hi = (np.zeros(0) for _ in range(4))
            y_true = y_true.astype(int)
        y_prob = prob_resistant(mu, sigma) if len(ids) else np.zeros(0)
        write_mic_scores(out / scores_file, ids, y_true, y_prob, mu, lo, hi,
                         drug=drug, split=name, species=splits.species, sigma=sigma)
        block = holdout_report(ids, y_true, y_prob, splits.species, splits.multi_species, scores_file)
        block["mic"] = {
            "sigma": sigma, "sigma_train": sigma_train, "sigma_validate_fit": fit,
            "censored_nll": -float(np.mean(censored_log_likelihood(mu, sigma, lo, hi))) if len(ids) else float("nan"),
            "censored_nll_at_sigma_train": (
                -float(np.mean(censored_log_likelihood(mu, sigma_train, lo, hi))) if len(ids) else float("nan")),
            **mic_agreement(mu, lo, hi, np.asarray([censor.get(s, "") for s in ids], dtype=object)),
            "calibration": calibration_scores(y_true, y_prob),
            "calibration_at_sigma_train": calibration_scores(
                y_true, prob_resistant(mu, sigma_train) if len(ids) else np.zeros(0)),
            "censor_counts": pd.Series([censor.get(s, "") for s in ids]).value_counts().to_dict(),
        }
        blocks[name] = block

    payload = build_results_payload(
        task=task, drug=drug, model_name_or_path=model_name_or_path,
        checkpoint_dir=str(out.resolve()), split_source=split_source,
        metrics=blocks[_HOLDOUT]["metrics"], n_evaluate=len(splits.holdout), model_revision=model_revision,
        run_config=run_config, versions={"torch": torch.__version__, "transformers": transformers.__version__},
    )
    payload["split"].update({"table": splits.path, "table_md5": splits.md5, "n_train": len(splits.train),
                             "n_validate": len(splits.validate), "extra_holdouts": list(splits.extra)})
    if splits.species:
        payload["species"] = sorted(set(splits.species.values()))
    payload["holdouts"] = blocks
    payload["mic"] = {**cell_report, "sigma": sigma, "sigma_train": sigma_train, "sigma_validate_fit": fit}
    write_results_json(out / "results.json", payload)
    print(f"Wrote results JSON: {out / 'results.json'}")
    for name, block in blocks.items():
        m, mic = block["metrics"], block["mic"]
        print(f"  {name}: AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} bal_acc={m['balanced_accuracy']:.4f} "
              f"n={m['n_samples']} | NLL={mic['censored_nll']:.4f} ECE={mic['calibration']['ece']:.4f} "
              f"(sigma_train ECE {mic['calibration_at_sigma_train']['ece']:.4f}) "
              f"EA={mic['essential_agreement']:.4f} AA={mic['absolute_agreement']:.4f} "
              f"coverage={mic['interval_coverage']:.4f}")
    return payload


############################################################## Panel-aware trainer ##############################################################


def _refuse_mismatched_resume(checkpoint: str | Path, patience: int, threshold: float) -> None:
    """Refuse a resume whose requested early-stopping settings are not the ones the checkpoint was written with.

    With ``restore_callback_states_from_checkpoint`` on, HF rebuilds the callback as ``type(callback)(**args)``
    from the args stored in the checkpoint (transformers 4.57.6 ``trainer.py:3666-3668``), **not** from this
    invocation. A resume asking for a different ``--early-stopping-patience`` is therefore silently given the old
    one, while ``results.json`` still records the value that was asked for — a run whose own provenance would lie
    about its stopping rule. The flag is what makes the counter survive a wall, so the answer is to keep the flag
    and refuse the mismatch rather than to accept a silent override.

    Prints the restored counter, which is the one number that says how much patience the segment really starts
    with, and is otherwise invisible until the run either stops or does not.
    """
    state_path = Path(checkpoint) / "trainer_state.json"
    if not state_path.is_file():
        raise SystemExit(f"{state_path} is missing: that checkpoint was not fully written (a save was interrupted). "
                         f"Resume from the newest complete one — engine.finetune.checkpoints.pick_resume_checkpoint")
    state = json.loads(state_path.read_text())
    stored = state.get("stateful_callbacks", {}).get("EarlyStoppingCallback")
    if not stored:
        raise SystemExit(f"{state_path} records no EarlyStoppingCallback state, so resuming cannot restore the "
                         f"patience counter and the segment would start it at 0")
    args_ = stored.get("args", {})
    mismatch = {k: (v, got) for k, v, got in (
        ("early_stopping_patience", args_.get("early_stopping_patience"), patience),
        ("early_stopping_threshold", args_.get("early_stopping_threshold"), threshold),
    ) if v != got}
    if mismatch:
        raise SystemExit(
            "this resume asks for "
            + ", ".join(f"{k}={got!r} but {Path(checkpoint).name} was written with {k}={was!r}"
                        for k, (was, got) in mismatch.items())
            + ". HF would silently use the checkpoint's value and results.json would record yours. Pass the "
              "checkpoint's settings, or start a fresh run under a new --output-dir."
        )
    counter = stored.get("attributes", {}).get("early_stopping_patience_counter")
    print(f"Resume: {Path(checkpoint).name} at step {state.get('global_step')}, early-stopping counter "
          f"{counter}/{patience} restored; best {state.get('best_metric')} at step {state.get('best_global_step')}")


def freeze_backbone_layernorm_gains(model: torch.nn.Module) -> int:
    """Hold every backbone LayerNorm gain at its loaded value, and report how many were frozen.

    Separates "bf16 regularises" from "bf16 is less precise". Measured on the deployed rifampin
    checkpoints against the base weights: under bf16 master weights 90 of the 92 backbone LayerNorm gains
    never moved at all, because each optimiser step is ~1e-4 against a bf16 half-ULP of ~2e-3 near 1.0, so
    every update rounds straight back; under fp32 none of the 92 stood still. Freezing them in fp32
    reproduces that constraint without changing the arithmetic.

    Gains only. Biases and matrix weights did move under bf16 and keep training. The classifier head is
    excluded by the ``bacformer.`` prefix: it is freshly initialised, so pinning it would be a different
    intervention, not this one.

    Parameters
    ----------
    model
        The loaded model, whose backbone is its ``bacformer`` submodule.

    Returns
    -------
    int
        Number of LayerNorm gain vectors frozen.

    Raises
    ------
    RuntimeError
        If no backbone LayerNorm module was found — a silent zero would make the arm meaningless.
    """
    frozen = 0
    for name, module in model.named_modules():
        if not name.startswith("bacformer."):
            continue
        if isinstance(module, torch.nn.LayerNorm) and getattr(module, "weight", None) is not None:
            module.weight.requires_grad_(False)
            frozen += 1
    if frozen == 0:
        raise RuntimeError("--freeze-layernorm-gains found no backbone LayerNorm modules to freeze.")
    return frozen


############################################################## Main run function ##############################################################


def run(
    model_name_or_path: str,
    embeddings_dir: str,
    output_dir: str,
    ast_sheet_path: str | None,
    task: str = "ast",
    lr: float = 0.00015,
    batch_size: int = 1,
    grad_accumulation_steps: int = 8,
    drug: str = "rifampin",
    max_n_proteins: int = 6000,
    freeze_encoder: bool = False,
    precision: str = "bf16",
    model_revision: str | None = None,
    freeze_layernorm_gains: bool = False,
    logging_steps: int = 10,
    n_samples: int = 10000,
    seed: int = 1,
    early_stopping_patience: int = 10,
    eval_steps: int = 150,
    eval_every_epoch: bool = False,
    num_workers: int = 16,
    warmup_proportion: float = 0.1,
    max_steps: int = 20000,
    max_epochs: int = 40,
    early_stopping_threshold: float = 0.005,
    n_folds: int | None = None,
    fold: int = 0,
    evaluate_seed: int = 1,
    resume_from_checkpoint: str | None = None,
    # deprecated — ignored; kept for call-site backward compat
    train_data_dir: str | None = None,
    val_data_dir: str | None = None,
    *,
    split_table: str | None = None,
    extra_holdouts: tuple[str, ...] | list[str] = DEFAULT_EXTRA_HOLDOUTS,
    mic_objective: str = "bce",
    mic_table: str | None = None,
    mic_cells: str = "all",
    mic_sigma_lr: float = 0.0,
    mic_sigma: float | None = None,
    nuna_parquet: str | None = None,
    pool_nodes: str | None = None,
):
    """Fine-tune Bacformer on TB AMR data with dynamic label injection.

    When ``resume_from_checkpoint`` is set, training continues from that
    checkpoint (HF Trainer restores optimizer state, LR scheduler position,
    global step and best-metric tracking; the early-stopping patience counter
    comes back only because this function turns on
    ``restore_callback_states_from_checkpoint``, which HF defaults to off) and
    the model is loaded from the checkpoint instead of ``model_name_or_path``.
    Pass ``output_dir`` = the run dir that already contains that checkpoint, and
    the same early-stopping settings the checkpoint was written with — a resume
    that asks for different ones is refused rather than silently overridden.

    When ``split_table`` is set (a ``<drug>_split.csv``), the splits and labels come from it alone
    (:func:`resolve_split_table`) and ``ast_sheet_path`` is ignored; ``extra_holdouts`` are scored after
    training beside the holdout (module docstring). ``split_table`` cannot be combined with ``n_folds``.
    """
    if train_data_dir or val_data_dir:
        warnings.warn(
            "--train-data-dir and --val-data-dir are deprecated and ignored. "
            "Use --embeddings-dir instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    if precision not in ("bf16", "fp32"):
        raise ValueError(f"--precision must be 'bf16' or 'fp32', got {precision!r}")
    if split_table is not None and n_folds is not None:
        raise ValueError("--split-table fixes the splits itself; do not combine it with --n-folds.")

    if mic_objective not in MIC_OBJECTIVES:
        raise ValueError(f"--mic-objective must be one of {MIC_OBJECTIVES}, got {mic_objective!r}")
    use_mic_loss = mic_objective != "bce"
    use_mic_table = bool(mic_table)
    if use_mic_loss and not mic_table:
        raise ValueError(f"--mic-objective {mic_objective} needs --mic-table <drug>_mic_intervals.csv "
                         "(engine.ast_labels.mic_intervals)")
    if use_mic_table and split_table is None:
        raise ValueError("--mic-table restricts a split table's cells: pass --split-table too")
    if n_folds is not None:
        output_dir = f"{output_dir}_fold{fold:02d}_seed{seed}"

    print(f"Loading model from: {model_name_or_path}")
    print(f"Predicting AMR for drug: {drug}")
    print(f"Embeddings dir: {embeddings_dir}")
    print(f"n_samples = {n_samples}")
    print(f"Freezing encoder: {freeze_encoder}")
    print(f"Learning rate: {lr}")
    print(f"Early stopping patience: {early_stopping_patience}")
    print(f"Number of workers: {num_workers}")
    print(f"Eval steps: {eval_steps}")
    print(f"Grad accumulation steps: {grad_accumulation_steps}")
    print(f"Batch size: {batch_size}")
    print(f"Max steps: {max_steps}")
    print(f"Warmup proportion: {warmup_proportion}")
    print(f"Output directory: {output_dir}")
    if split_table is not None:
        print(f"Split table: {split_table} (extra holdouts: {list(extra_holdouts)})")
    else:
        print(f"AST sheet: {ast_sheet_path}")
    if n_folds is not None:
        print(f"K-fold: n_folds={n_folds}, fold={fold}, seed={seed}, evaluate_seed={evaluate_seed}")
    print("------------------------------------------------\n")

    splits: SplitTableSplits | None = None
    intervals: dict = {}
    censor: dict = {}
    cell_report: dict = {}
    if split_table is not None:
        splits = resolve_split_table(split_table, extra_holdouts, n_samples=n_samples, seed=seed)
        label_map = splits.label_map
        embeddings_path = Path(embeddings_dir)
        train_ids, val_ids, evaluate_ids = splits.train, splits.validate, splits.holdout
        print(f"Split table {splits.path} (md5 {splits.md5}): train {len(train_ids)}, validate {len(val_ids)}, "
              + ", ".join(f"{name} {len(ids)}" for name, ids in splits.holdouts.items())
              + (f"; species {sorted(set(splits.species.values()))}" if splits.species else ""))
        # Fail before the model loads, not at the holdout after hours of training: every genome the run will read
        needed = train_ids + val_ids + [s for ids in splits.holdouts.values() for s in ids]
        missing = missing_embeddings(needed, embeddings_path)
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} genome(s) of {splits.path} have no <Sample>_esm_embeddings.pt in {embeddings_path}: "
                f"{missing[:10]}"
            )
        if use_mic_table:
            print(f"MIC arm: objective {mic_objective}, cells {mic_cells}, table {mic_table}")
            splits, intervals, censor, cell_report = resolve_mic_cells(
                splits, mic_table, mic_objective, mic_cells)
            train_ids, val_ids, evaluate_ids = splits.train, splits.validate, splits.holdout
        if splits.smoke:
            print("Using dummy test mode with 10 samples (class-balanced; train = validate = holdout).")
            split_source = "smoke"
            eval_strategy = "epoch"
            use_epochs = True
            # Stage B must show the loss going to ~0 and score the model that got there: 200 epochs at a constant
            # LR, and the final model scored (below). With load_best_model_at_end, train = validate AUROC hits 1.0
            # within a few steps, so the best (first) checkpoint was scored; and the linear decay to 0 stalled the
            # loss at ~0.10 (smoke job 41545259)
            num_train_epochs = 200
        else:
            split_source = "split_table"
            eval_strategy = "steps"
            use_epochs = False
    else:
        if not ast_sheet_path:
            raise ValueError("ast_sheet_path must be provided (binary_ast_with_split.csv)")
        if not os.path.exists(ast_sheet_path):
            raise FileNotFoundError(f"AST sheet not found at {ast_sheet_path}")

        ast_df = pd.read_csv(ast_sheet_path)
        if n_folds is None and "train_val_eval" not in ast_df.columns:
            raise ValueError(
                "AST sheet must contain 'train_val_eval' column. Run prepare_esmc_embeddings_and_labels_to_finetune_amr.py first, "
                "or use --n-folds to generate splits dynamically."
            )
        if "Sample" not in ast_df.columns:
            if "phenotype-BioSample_ID" in ast_df.columns:
                ast_df["Sample"] = ast_df["phenotype-BioSample_ID"].astype(str)
            else:
                raise ValueError("AST sheet must contain 'Sample' or 'phenotype-BioSample_ID'.")
        if drug not in ast_df.columns:
            raise ValueError(f"Drug column '{drug}' not found in AST sheet.")

        labeled = ast_df[ast_df[drug].notna()].copy()
        labeled["Sample"] = labeled["Sample"].astype(str)

        label_map: dict[str, int] = {row["Sample"]: int(row[drug]) for _, row in labeled.iterrows()}
        embeddings_path = Path(embeddings_dir)

        def build_sample_ids(split_name: str) -> list[str]:
            return labeled[labeled["train_val_eval"] == split_name]["Sample"].tolist()

        if n_samples == 10:
            print("Using dummy test mode with 10 samples.")
            train_ids = (build_sample_ids("train") if "train_val_eval" in labeled.columns else list(labeled["Sample"]))[:10]
            val_ids = train_ids
            evaluate_ids = train_ids  # No held-out evaluate set in smoke mode — reuse train for JSON sanity.
            split_source = "smoke"
            eval_strategy = "epoch"
            use_epochs = True
            num_train_epochs = 100
        elif n_folds is not None:
            print(f"K-fold mode: generating splits (n_folds={n_folds}, fold={fold}, seed={seed})")
            evaluate_ids_set, folds = generate_kfold_splits(
                labeled, n_folds=n_folds, seed=seed, evaluate_seed=evaluate_seed
            )
            train_ids_set, val_ids_set = folds[fold]
            train_ids = [sid for sid in labeled["Sample"].tolist() if sid in train_ids_set]
            val_ids = [sid for sid in labeled["Sample"].tolist() if sid in val_ids_set]
            evaluate_ids = [sid for sid in labeled["Sample"].tolist() if sid in evaluate_ids_set]
            split_source = "kfold"
            print(f"  train: {len(train_ids)}, val: {len(val_ids)}, evaluate holdout: {len(evaluate_ids)}")
            eval_strategy = "steps"
            use_epochs = False
        else:
            counts = labeled.groupby("train_val_eval")["Sample"].nunique().to_dict()
            print(
                f"Samples with non-missing '{drug}' - train: {counts.get('train', 0)}, "
                f"validate: {counts.get('validate', 0)}, evaluate: {counts.get('evaluate', 0)}"
            )
            print("Full set mode using LabelInjectingFileDataset")
            train_ids = build_sample_ids("train")
            val_ids = build_sample_ids("validate")
            evaluate_ids = build_sample_ids("evaluate")
            split_source = "csv"
            eval_strategy = "steps"
            use_epochs = False

    if not train_ids:
        raise RuntimeError(
            f"No training samples found (check AST sheet, '{drug}' column, and train_val_eval split)."
        )

    # David, 2026-12-15: "the early stopping should be 12 epochs. Long." Every branch above fixes a real run to
    # eval_strategy="steps", which makes patience a step window whose length in epochs depends on the cohort size —
    # the same 3,750-step window spans ~6 epochs on one cohort and ~10 on a smaller one. Evaluating once per epoch
    # makes --early-stopping-patience a count of EPOCHS on every cohort, which is what comparing arms needs. The
    # schedule is untouched: max_steps still comes from the max_epochs cap below. Smoke keeps its own 200-epoch rule.
    if eval_every_epoch and split_source != "smoke":
        eval_strategy = "epoch"
        print("Evaluating once per epoch: --early-stopping-patience counts epochs, not evaluations in a step window")

    print(f"Number of train samples (with '{drug}'): {len(train_ids)}")
    print(f"Number of validation samples: {len(val_ids)}")

    # The gene-subset arm: the encoder still sees the whole genome, but the genome head will pool only
    # these Nuna nodes. Resolved here, before anything is built, so a bad spec fails in seconds rather
    # than after a model has been pulled. The selection comes from the SAME resolver the frozen Stage A
    # arms use, so a Stage B arm pools exactly the node set its Stage A arm averaged.
    pool_node_ids: list[int] | None = None
    pool_selection: dict | None = None
    node_ids_by_genome: dict | None = None
    if (pool_nodes is None) != (nuna_parquet is None):
        raise ValueError("--pool-nodes and --nuna-parquet go together: the node set is meaningless without "
                         "the table that says which protein of each genome carries it")
    if pool_nodes is not None:
        from bacpredict.engine.embedding.nuna_assignments import load_nuna_assignments
        from bacpredict.engine.finetune.pooled_subset_model import resolve_pool_nodes

        pool_node_ids, pool_selection = resolve_pool_nodes(pool_nodes, drug)
        print(f"Pooling {len(pool_node_ids)} Nuna node(s): {pool_selection}")
        assignments = load_nuna_assignments(nuna_parquet)
        node_ids_by_genome = assignments.node_ids_by_genome
        print(f"Nuna assignments: {len(node_ids_by_genome)} genomes from {nuna_parquet}")
        if assignments.excluded:
            print(f"  {len(assignments.excluded)} genome(s) excluded for a broken flat index")

    def make_dataset(ids: list[str]):
        """Build a label dataset: the MIC interval 4-vector for a MIC-loss arm, else the 0/1 label.

        A gene-subset arm wraps whichever of those it built, so train, validate and every holdout are
        masked the same way by construction — a holdout scored without the mask would silently be the
        whole-genome comparator wearing this arm's name.
        """
        base = (
            IntervalInjectingFileDataset(ids, embeddings_path, intervals, drug)
            if use_mic_loss
            else LabelInjectingFileDataset(ids, embeddings_path, label_map, drug)
        )
        if node_ids_by_genome is None:
            return base
        return PoolMaskDataset(base, node_ids_by_genome, set(pool_node_ids))

    train_dataset = make_dataset(train_ids)
    val_dataset = make_dataset(val_ids)

    # Verify structure
    try:
        sample = train_dataset[0]
        print(f"Sample keys: {list(sample.keys())}")
        emb = sample["protein_embeddings"]
        print(f"protein_embeddings shape: {emb.shape if hasattr(emb, 'shape') else len(emb)}")
        print(f"labels shape: {sample['labels'].shape}, value: {sample['labels'].tolist()}")
    except Exception as e:  # noqa: BLE001 (debug inspection only — warn and continue on any failure)
        print(f"WARNING: Could not inspect sample: {e}")

    # Load model (AutoModelForSequenceClassification loads BacformerLargeForGenomeClassification via auto_map).
    # The model LOADS in bf16 master weights — the proven, gold-standard setting for the deployed AST
    # models (Kp finetune AUROC 0.99); both organisms train identically. (bf16 weights mean CPU Stage-A
    # smokes don't run — do Stage A on GPU.)
    # On resume, load weights from the checkpoint directly (avoids a wasted base-model pull
    # before the trainer would overwrite them anyway).
    load_from = resume_from_checkpoint or model_name_or_path
    if resume_from_checkpoint:
        print(f"Resume mode: loading model weights from {resume_from_checkpoint}")

    # ⛔ ALWAYS state the load dtype. Never `dtype="auto"`, and never leave it unstated for the cast
    # below to repair. "auto" reads config.torch_dtype, which is fp32 for Bacformer-large, so it loads
    # the precision measured at 7.4 pp of holdout AUROC worse on TB rifampicin (PROJECT_STATE.md §3.1).
    # Both branches were correct only because the cast below happened to follow them — and the attention
    # branch's own comment asserted the opposite ("auto => bf16 on GPU"), so the belief had already
    # drifted from the behaviour. Stating it makes the dtype a decision rather than a side effect.
    load_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    print(f"Load dtype (explicit, from --precision {precision}): {load_dtype}")

    if pool_node_ids is None:
        print("Pooling: mask-normalised mean (stock genome head)")
    else:
        print(f"Pooling: mean over {len(pool_node_ids)} selected Nuna node(s), not the genome mean")
    # --model-revision pins the hub revision. Nothing pinned it before, so a rerun silently took
    # whatever refs/main pointed at: the complete-genomes repo has three revisions whose
    # modeling_bacformer.py differ (aeb56c93 28 Apr, ab3a91a2 25 May, 84f85c37 11 Aug), and the
    # Apr->May one MOVED norm1 from after the projection to before it. The weights blob is shared by
    # all three, so only the code moves — which is exactly the kind of drift a comparison cannot
    # absorb. Meaningless against a local checkpoint dir, so it is only passed on a hub load.
    hub_kwargs = {"revision": model_revision} if (model_revision and not resume_from_checkpoint) else {}
    if hub_kwargs:
        print(f"Base revision pinned: {model_revision}")
    bacformer_model = AutoModelForSequenceClassification.from_pretrained(
        load_from,
        num_labels=1,
        problem_type="binary_classification",
        return_dict=True,
        trust_remote_code=True,
        dtype=load_dtype,
        **hub_kwargs,
    )
    # The gene-subset arm, applied to whatever class from_pretrained actually resolved (the pinned hub
    # revision's, not the installed package's). After this the model REFUSES a batch without a
    # pool_mask, so a scoring path that forgot one fails loudly instead of quietly reporting the
    # genome mean under this arm's name.
    if pool_node_ids is not None:
        from bacpredict.engine.finetune.pooled_subset_model import attach_pool_mask_head

        attach_pool_mask_head(bacformer_model)
        print(f"Pooling: {len(pool_node_ids)} selected Nuna node(s); encoder keeps the full attention mask")

    if freeze_encoder:
        for param in bacformer_model.bacformer.parameters():
            param.requires_grad = False

    # Master-weight precision. The load above already materialises `load_dtype`, so this cast is now a
    # no-op kept deliberately as a belt-and-braces guard: it still catches the freshly-initialised
    # classifier head, which is built after the backbone rather than read from the checkpoint.
    # fp32 keeps native fp32 weights, matching the pre-b047ed8 / CSD3 condition; the bf16 AMP autocast on
    # GPU (TrainingArguments "bf16") is unchanged either way, so fp32-vs-bf16 isolates exactly that one
    # commit (fp32 also re-enables CPU Stage-A smokes). Stating the dtype at load is bitwise identical to
    # the load-then-cast path it replaces for every tensor read FROM the checkpoint (verified through the
    # real from_pretrained path; fp32→bf16 is round-to-nearest either way). The classifier head is freshly
    # initialised rather than read, so it is random under both — nothing downstream depends on it, but a
    # new run is not bit-comparable to one from before this change.
    if precision == "bf16":
        bacformer_model = bacformer_model.to(torch.bfloat16)

    # What was asked for vs what HF actually resolved. A pin that silently did not take is worse than no
    # pin, because the results file would still record a revision and look authoritative.
    requested_revision = model_revision
    model_revision = getattr(getattr(bacformer_model, "config", None), "_commit_hash", None) or requested_revision
    if requested_revision and model_revision and not model_revision.startswith(requested_revision):
        raise RuntimeError(
            f"--model-revision asked for {requested_revision!r} but the loaded config reports "
            f"{model_revision!r}. Refusing to train against a base other than the pinned one."
        )

    # The arm that separates "bf16 regularises" from "bf16 is less precise" — see
    # freeze_backbone_layernorm_gains for what it does and the measurement behind it.
    frozen_layernorm_gains = 0
    if freeze_layernorm_gains:
        frozen_layernorm_gains = freeze_backbone_layernorm_gains(bacformer_model)
        print(f"Froze {frozen_layernorm_gains} backbone LayerNorm gain vectors "
              "(biases and matrix weights still train)")

    print(f"Precision (master weights): {precision}")
    print("Nr of parameters:", sum(p.numel() for p in bacformer_model.parameters()))
    print("Nr of trainable:", sum(p.numel() for p in bacformer_model.parameters() if p.requires_grad))

    os.makedirs(output_dir, exist_ok=True)

    def collate_fn(samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        # Squeeze batch dim for pad_sequence; each sample is [1, seq, dim] or [seq, dim]
        prot_list = [s["protein_embeddings"].squeeze(0) for s in samples]
        am_list = [s["attention_mask"].squeeze(0) for s in samples]
        contig_list = [s["contig_ids"].squeeze(0) for s in samples]

        batch = {
            "protein_embeddings": pad_sequence(prot_list, batch_first=True, padding_value=0.0),
            "labels": torch.stack([s["labels"] for s in samples], dim=0),
            "attention_mask": pad_sequence(am_list, batch_first=True, padding_value=0.0),
            "contig_ids": pad_sequence(contig_list, batch_first=True, padding_value=0),
        }
        # Pad the surprisal panel to the batch's protein length; 0.0 == the standardized
        # column mean, and padded rows are masked out of the attention softmax anyway.
        if "panel" in samples[0]:
            panel_list = [s["panel"].squeeze(0) for s in samples]
            batch["panel"] = pad_sequence(panel_list, batch_first=True, padding_value=0.0)
        # A gene-subset arm's pool mask. 0.0 is the only safe pad: a padded row holds no protein, so
        # it must never enter the pooled mean. (The model multiplies by attention_mask too, so this is
        # belt and braces — but a mask that silently lengthened would be unfindable afterwards.)
        if "pool_mask" in samples[0]:
            pool_list = [s["pool_mask"].squeeze(0) for s in samples]
            batch["pool_mask"] = pad_sequence(pool_list, batch_first=True, padding_value=0.0)
        return batch

    training_args_dict = {
        "output_dir": output_dir,
        "eval_strategy": eval_strategy,
        "save_strategy": eval_strategy,
        "save_total_limit": 1,
        "learning_rate": lr,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accumulation_steps,
        "seed": seed,
        "adam_beta1": 0.9,
        "adam_beta2": 0.95,
        "adam_epsilon": 1e-8,
        "dataloader_num_workers": num_workers,
        "dataloader_pin_memory": True,
        "dataloader_persistent_workers": bool(num_workers > 0),
        "bf16": bool(torch.cuda.is_available()),
        "metric_for_best_model": "eval_auroc",
        "load_best_model_at_end": True,
        "greater_is_better": True,
        "logging_steps": logging_steps,
        "logging_first_step": True,
        "logging_nan_inf_filter": False,
        "report_to": ["tensorboard"],
        "remove_unused_columns": False,
    }

    if use_epochs:
        total_batches = len(train_ids) // batch_size
        steps_per_epoch = max(1, total_batches // grad_accumulation_steps)
        calculated_max_steps = max(1, steps_per_epoch * num_train_epochs)
        training_args_dict["max_steps"] = calculated_max_steps
        training_args_dict["num_train_epochs"] = num_train_epochs
        print(f"num_train_epochs: {num_train_epochs}, calculated max_steps: {calculated_max_steps}")
    else:
        if max_steps <= 0:
            raise ValueError("max_steps must be > 0 in full dataset mode. Pass --max-steps.")
        # Cap the flat max_steps by a dataset-aware epoch ceiling. A small cohort (Kp ~3k) otherwise
        # inherits the same 100k-step ceiling as TB (~35k) — hundreds of epochs — so it memorises the
        # train set (loss→0) many epochs past its best while early-stopping's patience counts down, and
        # warmup (scaled off max_steps) would itself run for dozens of epochs. Bounding by max_epochs keeps
        # the schedule, the warmup, and the worst-case wall sane per drug; early-stopping still ends most
        # runs earlier.
        steps_per_epoch = max(1, (len(train_ids) // batch_size) // grad_accumulation_steps)
        effective_max_steps = min(max_steps, steps_per_epoch * max_epochs)
        training_args_dict["max_steps"] = effective_max_steps
        if eval_strategy == "steps":
            training_args_dict["eval_steps"] = eval_steps
            training_args_dict["save_steps"] = eval_steps
        warmup_steps = int(effective_max_steps * warmup_proportion)
        training_args_dict["warmup_steps"] = warmup_steps
        training_args_dict["lr_scheduler_type"] = "linear"
        # ⚠ steps_per_epoch floors twice, so it is up to one step short of HF's own epoch length
        # (ceil(n / (batch * accum))): 1,787 train rows give 223 here and HF checkpoints at 224. It bounds the
        # schedule only, where 40 epochs of that is a 0.4 % difference; do not read it as the epoch length.
        print(f"steps/epoch: {steps_per_epoch}, max_epochs cap: {max_epochs} -> effective max_steps: "
              f"{effective_max_steps} (of requested {max_steps}); warmup {warmup_steps}; "
              + (f"eval_steps {eval_steps}" if eval_strategy == "steps" else "evaluating once per epoch"))

    if split_source == "smoke" and split_table:
        training_args_dict.update(lr_scheduler_type="constant", load_best_model_at_end=False)
    if resume_from_checkpoint:
        # Resume must carry the early-stopping patience counter across the wall, not just the optimizer, the
        # schedule and best_metric. HF writes the counter into every checkpoint's trainer_state.json
        # (stateful_callbacks.EarlyStoppingCallback.attributes.early_stopping_patience_counter) unconditionally, but
        # reads it back only under this flag: Trainer._load_callback_state returns immediately when it is false
        # (transformers 4.57.6 trainer.py:3651), and TrainingArguments defaults it to false. Without it every
        # segment restarts the counter at 0, so a cohort whose epoch is longer than one wall can never accumulate
        # `patience` non-improving evaluations and always trains to max_steps — a different training length from
        # the single-segment arms it is compared with, arrived at silently. Inert unless resuming: the only call
        # site is inside `if resume_from_checkpoint is not None` (trainer.py:2536-2541).
        training_args_dict["restore_callback_states_from_checkpoint"] = True
        _refuse_mismatched_resume(resume_from_checkpoint, early_stopping_patience, early_stopping_threshold)
    training_args = TrainingArguments(**training_args_dict)

    callbacks = [EarlyStoppingCallback(early_stopping_patience=early_stopping_patience,
                                       early_stopping_threshold=early_stopping_threshold)]
    if use_mic_loss and pool_node_ids is not None:
        raise ValueError(
            "--pool-nodes with a MIC objective is not wired: MicBacformerTrainer computes its own loss and "
            "would drop the pool mask, training the genome mean under a subset arm's name. Stage B is a "
            "binary arm; add a pass-through in mic_trainer before pooling a MIC run."
        )
    if use_mic_loss:
        # eval_auroc stays metric_for_best_model for every arm, so what the comparison varies is the
        # objective and not the stopping rule; MicEvalMetrics emits the same keys plus sigma and the NLL.
        trainer_ref: list = [None]
        trainer = MicBacformerTrainer(
            model=bacformer_model, data_collator=collate_fn, train_dataset=train_dataset,
            eval_dataset=val_dataset, args=training_args, compute_metrics=MicEvalMetrics(trainer_ref),
            callbacks=callbacks, objective=mic_objective, sigma_lr=mic_sigma_lr, sigma=mic_sigma,
        )
        trainer_ref[0] = trainer
        if resume_from_checkpoint:
            trainer.load_sigma(resume_from_checkpoint)
    else:
        # Bacformer's trainer forwards four named keys and drops the rest, so a pooled-subset run needs
        # a compute_loss that carries the mask through. Without the subset this is BacformerLargeTrainer
        # itself, unchanged.
        trainer_class = BacformerLargeTrainer
        if pool_node_ids is not None:
            from bacpredict.engine.finetune.pooled_subset_model import pool_mask_trainer_class

            trainer_class = pool_mask_trainer_class(BacformerLargeTrainer)
        trainer = trainer_class(
            model=bacformer_model,
            data_collator=collate_fn,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            args=training_args,
            compute_metrics=compute_metrics_binary_genome_pred,
            callbacks=callbacks,
        )
    if resume_from_checkpoint:
        # Bacformer's problem_type="binary_classification" is its own extension and selects its loss; the generic
        # PretrainedConfig that Trainer._load_from_checkpoint reads the checkpoint's config.json with rejects any
        # value outside HF's three. Measured 2026-09-04 (engine/finetune/checkpoints.py): without this every link
        # of a chained run after the first dies with "The config parameter 'problem_type' was not understood".
        with tolerate_custom_problem_type():
            trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    else:
        trainer.train(resume_from_checkpoint=None)

    run_config = {
        "precision": precision,
        "model_revision_requested": requested_revision,
        "freeze_layernorm_gains": freeze_layernorm_gains,
        "n_frozen_layernorm_gains": frozen_layernorm_gains,
        "seed": seed,
        "lr": lr,
        "early_stopping_patience": early_stopping_patience,
        "eval_strategy": eval_strategy,
        "early_stopping_threshold": early_stopping_threshold,
        "eval_steps": eval_steps,
        "warmup_proportion": warmup_proportion,
        "max_steps": max_steps,
    }
    if pool_node_ids is not None:
        # What this arm actually pooled. Without it a results.json records an AUROC against a model
        # whose defining choice — which genes the head averaged — is nowhere in the file.
        run_config["pool_nodes"] = {
            "nuna_parquet": nuna_parquet,
            "node_ids": list(pool_node_ids),
            "n_nodes": len(pool_node_ids),
            **(pool_selection or {}),
        }
    if use_mic_loss and trainer.state.best_model_checkpoint:
        # load_best_model_at_end restores the weights of the best checkpoint but knows nothing about sigma,
        # so without this the reported training sigma would be the LAST step's, not the selected model's.
        trainer.load_sigma(trainer.state.best_model_checkpoint, required=False)

    if splits is not None and use_mic_loss:
        trainer.save_state()
        trainer.save_sigma(output_dir)
        write_mic_split_table_results(
            trainer, make_dataset, splits, intervals=intervals, censor=censor, cell_report=cell_report,
            output_dir=output_dir, task=task, drug=drug, model_name_or_path=model_name_or_path,
            model_revision=model_revision, split_source=split_source,
            run_config={**run_config, "max_epochs": max_epochs, "batch_size": batch_size,
                        "grad_accumulation_steps": grad_accumulation_steps, "n_samples": n_samples,
                        "mic_objective": mic_objective, "mic_cells": mic_cells, "mic_table": mic_table,
                        "mic_sigma_lr": mic_sigma_lr},
        )
        return

    if splits is not None:
        # The whole run's log history, as <output_dir>/trainer_state.json. No checkpoint holds it: with
        # save_total_limit=1 and load_best_model_at_end, HF deletes all but the best checkpoint at the end of train(),
        # and the best is the first evaluation to reach the top AUROC, so its history stops there (Stage B reads this).
        trainer.save_state()
        write_split_table_results(
            trainer,
            make_dataset,
            splits,
            output_dir=output_dir,
            task=task,
            drug=drug,
            model_name_or_path=model_name_or_path,
            model_revision=model_revision,
            split_source=split_source,
            n_train=len(train_ids),
            n_validate=len(val_ids),
            validate_ids=val_ids if use_mic_table else None,
            run_config={
                **run_config,
                "max_epochs": max_epochs,
                "batch_size": batch_size,
                "grad_accumulation_steps": grad_accumulation_steps,
                "n_samples": n_samples,
            },
        )
        return

    # Canonical §0.4 results JSON on the evaluate holdout. In smoke mode
    # (n_samples==10) there is no separate evaluate split so train_ids is reused
    # for end-to-end pipeline verification.
    if evaluate_ids:
        print(f"Running post-training evaluation on {len(evaluate_ids)} samples.")
        evaluate_dataset = make_dataset(evaluate_ids)
        preds = trainer.predict(evaluate_dataset)
        logits = torch.as_tensor(preds.predictions).flatten()
        labels = torch.as_tensor(preds.label_ids).flatten().long()
        keep = labels != -100
        if (~keep).any():
            logits, labels = logits[keep], labels[keep]
        y_prob = torch.sigmoid(logits.float()).cpu().numpy()
        y_true = labels.cpu().numpy()
        metrics_block = compute_full_metrics(y_true, y_prob)
        payload = build_results_payload(
            task=task,
            drug=drug,
            model_name_or_path=model_name_or_path,
            checkpoint_dir=str(Path(output_dir).resolve()),
            split_source=split_source,
            metrics=metrics_block,
            evaluate_seed=evaluate_seed if n_folds is not None else None,
            n_folds=n_folds,
            fold=fold if n_folds is not None else None,
            n_evaluate=len(evaluate_ids),
            model_revision=model_revision,
            run_config=run_config,
            versions={"torch": torch.__version__, "transformers": transformers.__version__},
        )
        results_path = Path(output_dir) / "results.json"
        write_results_json(results_path, payload)
        print(f"Wrote results JSON: {results_path}")
        print(
            f"  AUROC={metrics_block['auroc']:.4f} AUPRC={metrics_block['auprc']:.4f} "
            f"sens={metrics_block['sensitivity']:.4f} spec={metrics_block['specificity']:.4f} "
            f"bal_acc={metrics_block['balanced_accuracy']:.4f} n={metrics_block['n_samples']}"
        )
    else:
        print("No evaluate samples available; skipping results JSON write.")


############################################################## Argument parser ##############################################################


class ArgumentParser(Tap):
    """Argument parser for Bacformer TB AMR fine-tuning with dynamic label injection."""

    def __init__(self):
        super().__init__(underscores_to_dashes=True)

    model_name_or_path: str = "macwiatrak/bacformer-large-masked-complete-genomes"
    embeddings_dir: str | None = None
    """ESM-C store (default: <data-root>/processed/train_<task>/esm, keyed off --task)."""
    # deprecated — kept for backward compat; ignored if present
    train_data_dir: str | None = None
    val_data_dir: str | None = None
    output_dir: str = "/tmp/train-output/"
    task: str = "tb_ast"
    """Organism/task label recorded in results.json and keying the default store paths ('tb_ast', 'kleb_ast' or
    'pa_ast'; pa_ast needs --split-table). Any other label (a cross-species arm, e.g. 'pa_entero_ast') is accepted
    only with explicit --embeddings-dir and --split-table."""
    batch_size: int = 1
    grad_accumulation_steps: int = 8
    lr: float = 0.00015
    drug: str = "rifampin"
    max_n_proteins: int = 9000
    freeze_encoder: bool = False
    precision: str = "bf16"
    """Master-weight precision: 'bf16' (default, deployed setting) or 'fp32' (native weights + bf16 AMP,
    the pre-b047ed8 / CSD3 condition). fp32-vs-bf16 isolates the master-weight cast for the precision ablation."""
    model_revision: str | None = None
    """Hub revision (commit sha) to pin the base model to. Unpinned, a run silently takes whatever refs/main
    points at, and the complete-genomes repo's modeling_bacformer.py differs across its three revisions —
    the Apr->May one moved norm1 from after the projection to before it. Ignored when resuming."""
    freeze_layernorm_gains: bool = False
    """Hold every backbone LayerNorm gain at its pretrained value (biases and matrix weights still train).
    Separates 'bf16 regularises' from 'bf16 is less precise': under bf16 master weights 90 of the 92
    backbone gains never move, because each update is far below the bf16 ULP at that magnitude."""
    logging_steps: int = 10
    n_samples: int = 10000
    ast_sheet_path: str | None = None
    """Split sheet (default: <data-root>/processed/train_<task>/binary_ast_with_split.csv, keyed off --task)."""
    seed: int = 1
    max_steps: int = 100000
    max_epochs: int = 40
    """Epoch ceiling in full-dataset/k-fold mode: effective max_steps = min(max_steps, steps_per_epoch*max_epochs). Stops a small cohort inheriting a hundreds-of-epochs step ceiling (and dozens-of-epochs warmup)."""
    early_stopping_patience: int = 15
    early_stopping_threshold: float = 0.005
    """Min eval_auroc gain to count as an improvement, so a noisy plateau exhausts patience instead of resetting it."""
    eval_steps: int = 250
    eval_every_epoch: bool = False
    """Evaluate (and checkpoint) once per epoch instead of every --eval-steps, so --early-stopping-patience counts
    EPOCHS. David, 2026-12-15: early stopping is 12 epochs. Ignored in smoke mode, which has its own rule. The
    schedule is unchanged — max_steps still comes from the --max-epochs cap. ⚠ An epoch longer than a GPU job's wall
    then writes no checkpoint at all, so a run with long epochs must be a single long job, not a resume chain."""
    num_workers: int = 15
    warmup_proportion: float = 0.1
    n_folds: int | None = None
    """Number of CV folds. When set, splits are generated dynamically; overrides train_val_eval column."""
    fold: int = 0
    """Which fold to use as validation set (0-indexed)."""
    evaluate_seed: int = 1
    """Seed controlling the fixed holdout set — do not change between folds/seeds in one experiment."""
    resume_from_checkpoint: str | None = None
    """If set, resume training from this checkpoint dir (true HF resume — preserves optimizer state, LR schedule, step counter, best-metric tracking, and the early-stopping counter, the last of these only because run() turns on restore_callback_states_from_checkpoint). Pass --output-dir = the parent run dir, and the same --early-stopping-patience/--early-stopping-threshold the checkpoint was written with."""
    split_table: str | None = None
    """A drug's <drug>_split.csv (engine.splits): train/validate/holdout and labels come from it alone, read by
    load_splits. Replaces --ast-sheet-path (do not pass both); cannot be combined with --n-folds."""
    extra_holdouts: list[str] = list(DEFAULT_EXTRA_HOLDOUTS)
    """With --split-table: further splits scored with the best model after training, beside the holdout
    (default holdout_st, the zero-shot held-out ST). Pass the flag with no value to score the holdout only."""
    mic_objective: str = "bce"
    """What the network's scalar output means and what loss trains it: 'bce' (the incumbent binary arm),
    'mse' (least squares on a hand-imputed point MIC) or 'censored' (the interval-censored Gaussian likelihood
    on log2 MIC). 'mse' and 'censored' need --mic-table. See engine/finetune/mic_trainer."""
    mic_table: str | None = None
    """A drug's <drug>_mic_intervals.csv (engine.ast_labels.mic_intervals). Required by --mic-objective
    mse/censored, and usable with 'bce' to restrict the incumbent loss to the MIC-bearing cells (arm 0')."""
    mic_cells: str = "all"
    """Which cells of the split table a --mic-table run keeps: 'all' (every cell with a usable interval, bare
    R/S calls included as open intervals) or 'mic_only' (cells with a measured MIC). Splits are never
    reassigned — cells are only dropped — so every arm is scored on a subset of the same holdout."""
    mic_sigma: float | None = None
    """The fixed sigma in doubling dilutions (--mic-objective censored). Default: the assay scale in
    censored_mic_loss.ASSAY_SIGMA_DILUTIONS. Set it to sweep the scale as a run parameter -- 0.5 is the
    between-lab reproducibility of a pooled cohort, 0.4 the within-lab figure for a single source."""
    mic_sigma_lr: float = 0.0
    """Learning rate for the drug's log sigma alone (--mic-objective censored). **0 = held fixed**, which is
    the default and what the experiment runs: mu and sigma are jointly non-identified by the bare R/S cells, so
    a free sigma marches off (measured: 1.18 -> 2.5e5 on PsA amikacin). See mic_trainer's module docstring."""
    nuna_parquet: str | None = None
    """Nuna assignment table (genome, flat protein index, node). Required by --pool-nodes, and must have been
    built on the store --embeddings-dir points at: the shared flat index is the only thing tying a node to a
    row, and a mismatched store silently pools neighbouring genes."""
    pool_nodes: str | None = None
    """Pool the genome head over ONLY these Nuna nodes, instead of every protein. The encoder keeps the full
    attention mask, so each gene is still read in genomic context; only what the head averages changes.
    Either explicit ids ("1762 3116 2204") or the top N of a per-node ranking ("<ranking.csv>:100"), by its
    train out-of-fold column — the same resolver the frozen Stage A arms select with, so a Stage B arm pools
    exactly the set its Stage A arm averaged. See apps/pa/gene_subset_prediction_methods.md."""


def resolve_task_paths(
    task: str,
    embeddings_dir: str | None,
    ast_sheet_path: str | None,
    split_table: str | None,
) -> tuple[str, str | None]:
    """``(embeddings_dir, ast_sheet_path)`` for the CLI: explicit paths win, else defaults keyed off ``--task``.

    Without ``--split-table`` this is the TB/Kp behaviour, unchanged. With it there is no AST sheet, and the store
    defaults to the organism's ESM-C directory (for ``pa_ast`` the flat multi-species store). ``pa_ast`` trains only
    from a split table; a task label with no organism (a cross-species arm) needs both paths given.
    """
    if task not in _TASK_TO_ORGANISM:
        if not (embeddings_dir and split_table):
            raise SystemExit(f"--task {task!r} is not one of {sorted(_TASK_TO_ORGANISM)}: a cross-species label needs "
                             "explicit --embeddings-dir and --split-table")
    elif task in _SPLIT_TABLE_ONLY_TASKS and not split_table:
        raise SystemExit(f"--task {task} trains only from a split table: pass --split-table <drug>_split.csv")
    if split_table:
        if ast_sheet_path:
            raise SystemExit("--split-table replaces --ast-sheet-path: pass one, not both")
        return embeddings_dir or str(organism(_TASK_TO_ORGANISM[task]).store_paths().esm_dir), None

    # Default the organism stores off --task; explicit --embeddings-dir/--ast-sheet-path win
    # (the root is resolved only when a path is actually missing).
    def _store() -> Path:
        return organism(_TASK_TO_ORGANISM[task]).data_root()

    return embeddings_dir or str(_store() / "esm"), ast_sheet_path or str(_store() / "binary_ast_with_split.csv")


if __name__ == "__main__":
    args = ArgumentParser().parse_args()
    print("Running AMR finetuning with dynamic label injection")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    embeddings_dir, ast_sheet_path = resolve_task_paths(
        args.task, args.embeddings_dir, args.ast_sheet_path, args.split_table
    )
    run(
        model_name_or_path=args.model_name_or_path,
        embeddings_dir=embeddings_dir,
        output_dir=args.output_dir,
        ast_sheet_path=ast_sheet_path,
        nuna_parquet=args.nuna_parquet,
        pool_nodes=args.pool_nodes,
        task=args.task,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accumulation_steps=args.grad_accumulation_steps,
        drug=args.drug,
        max_n_proteins=args.max_n_proteins,
        freeze_encoder=args.freeze_encoder,
        precision=args.precision,
        model_revision=args.model_revision,
        freeze_layernorm_gains=args.freeze_layernorm_gains,
        logging_steps=args.logging_steps,
        seed=args.seed,
        n_samples=args.n_samples,
        early_stopping_patience=args.early_stopping_patience,
        eval_steps=args.eval_steps,
        eval_every_epoch=args.eval_every_epoch,
        num_workers=args.num_workers,
        warmup_proportion=args.warmup_proportion,
        max_steps=args.max_steps,
        max_epochs=args.max_epochs,
        early_stopping_threshold=args.early_stopping_threshold,
        n_folds=args.n_folds,
        fold=args.fold,
        evaluate_seed=args.evaluate_seed,
        resume_from_checkpoint=args.resume_from_checkpoint,
        split_table=args.split_table,
        extra_holdouts=args.extra_holdouts,
        mic_objective=args.mic_objective,
        mic_table=args.mic_table,
        mic_cells=args.mic_cells,
        mic_sigma_lr=args.mic_sigma_lr,
        mic_sigma=args.mic_sigma,
    )
