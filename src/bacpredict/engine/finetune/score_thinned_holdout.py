r"""Score each model on the whole holdout and on each thinned subset of it, from the per-sample scores on disk.

A model trained on a thinned cohort (:mod:`bacpredict.engine.splits.apply_thinning_to_split_tables`) is scored on
the same holdout as its unthinned comparator, and the holdout has a ``test_thinned`` subset per thinning: the
holdout genomes that thinning would have kept. This reads every model's ``eval_scores.npz`` (as written by
``finetune_amr``) and reports the model × subset grid, one row per drug × model × subset:

    scored_on    'full' — every holdout genome — or the name of a thinned split directory, for its test_thinned

Nothing is re-scored: a subset's metrics are :func:`bacpredict.engine.finetune.metrics.compute_full_metrics` over
that subset's rows of the file, at the same 0.5 threshold ``results.json`` uses. So the ``full`` row of a model
reproduces its ``results.json``.

The subsets come from the thinned tables through ``load_thinned_split_ids`` and nowhere else. Every model's
score file must hold exactly the holdout each thinned table holds, with the same labels; a file that does not is
refused, since its model was scored on other genomes. A model with no score file gets a ``missing`` row.

Usage::

    python -m bacpredict.engine.finetune.score_thinned_holdout \
        --models unthinned=$P/cross_species_psaonly_v2/models --models k4=$T/k4/models --models k6=$T/k6/models \
        --thinned-splits k4=$T/k4/splits --thinned-splits k6=$T/k6/splits \
        --drugs meropenem ciprofloxacin --out $T/readout.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.finetune.metrics import compute_full_metrics
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids

METRICS = ("auroc", "auprc", "sensitivity", "specificity", "balanced_accuracy")
COLUMNS = ("drug", "model", "scored_on", "status", "n_samples", "n_resistant", *METRICS, "threshold", "scores")


def scores_path(models_dir: Path, drug: str, split: str) -> Path:
    """Where ``finetune_amr`` writes one holdout's per-sample scores."""
    return models_dir / drug / ("eval_scores.npz" if split == "holdout" else f"eval_scores_{split}.npz")


def subsets_of_holdout(
    thinned_tables: dict[str, Path], split: str, species: str | None
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """The holdout's labels, and ``{'full': ids, <name>: that table's test_thinned ids, ...}``.

    Every thinned table must hold the same holdout with the same labels: they are thinnings of one source table.
    """
    labels: dict[str, int] = {}
    subsets: dict[str, list[str]] = {}
    for name, table in thinned_tables.items():
        label_map = load_splits(table, species=species)[0]
        ids = load_split_ids(table, split, species=species)
        if "full" not in subsets:
            subsets["full"] = ids
            labels = {s: label_map[s] for s in ids}
        elif set(ids) != set(subsets["full"]) or any(label_map[s] != labels[s] for s in ids):
            raise ValueError(f"{table}: its {split} is not the {split} of the first thinned table, genome for genome")
        subsets[name] = load_thinned_split_ids(table, split, species=species)
    return labels, subsets


def score_grid(
    drug: str,
    models: dict[str, Path],
    thinned_tables: dict[str, Path],
    split: str = "holdout",
    species: str | None = None,
) -> list[dict]:
    """One row per model × subset for one drug."""
    labels, subsets = subsets_of_holdout(thinned_tables, split, species)
    rows = []
    for model, models_dir in models.items():
        path = scores_path(models_dir, drug, split)
        base = {"drug": drug, "model": model, "scores": str(path)}
        if not path.exists():
            rows += [{**base, "scored_on": name, "status": "missing"} for name in subsets]
            continue
        npz = np.load(path, allow_pickle=False)
        ids = npz["sample_ids"].astype(str).tolist()
        y_true, y_prob = npz["y_true"].astype(int), npz["y_prob"].astype(float)
        if set(ids) != set(subsets["full"]) or len(ids) != len(set(ids)):
            raise ValueError(f"{path} holds {len(ids)} genomes that are not the thinned tables' {split} "
                             f"({len(subsets['full'])}): its model was scored on another holdout")  # fmt: skip
        wrong = [s for s, y in zip(ids, y_true, strict=True) if labels[s] != y]
        if wrong:
            raise ValueError(f"{path}: {len(wrong)} label(s) differ from the split table's, e.g. {wrong[:3]}")
        position = {s: i for i, s in enumerate(ids)}
        for name, subset in subsets.items():
            at = np.fromiter((position[s] for s in subset), dtype=int, count=len(subset))
            m = compute_full_metrics(y_true[at], y_prob[at])
            rows.append({**base, "scored_on": name, "status": "ok", "n_samples": m["n_samples"],
                         "n_resistant": int(y_true[at].sum()), **{k: m[k] for k in METRICS},
                         "threshold": m["threshold"]})  # fmt: skip
    return rows


def _named_paths(items: list[str]) -> dict[str, Path]:
    return {name: Path(path) for name, path in (item.split("=", 1) for item in items)}


def main(argv: list[str] | None = None) -> int:
    """Write the model × subset grid for every drug."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", action="append", required=True, metavar="NAME=DIR",
                    help="a models directory holding <drug>/eval_scores.npz")  # fmt: skip
    ap.add_argument("--thinned-splits", action="append", required=True, metavar="NAME=DIR",
                    help="a thinned split directory; NAME labels its test_thinned")  # fmt: skip
    ap.add_argument("--drugs", nargs="+", required=True)
    ap.add_argument("--split", default="holdout")
    ap.add_argument("--species", default=None)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    models, split_dirs = _named_paths(args.models), _named_paths(args.thinned_splits)
    rows = []
    for drug in args.drugs:
        tables = {name: d / f"{drug}_split.csv" for name, d in split_dirs.items()}
        rows += score_grid(drug, models, tables, args.split, args.species)
    table = pd.DataFrame(rows).reindex(columns=list(COLUMNS))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    with pd.option_context("display.width", 240, "display.max_rows", 500):
        print(table.drop(columns="scores").round(4).to_string(index=False))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
