r"""ARDaP's catalogue calls for a named gene set, as a presence/absence arm beside the ESM arms.

The question (David, 2026-12-16): *does a continuous ESM embedding of* gyrA *,* gyrB *and* parC
*capture something a one-hot of the catalogue's calls for those same genes cannot?* A one-hot vector
of mutations can carry **which** change a genome has and — with products — **which changes co-occur**,
but it cannot carry *how* a change alters the protein. An ESM vector can, in principle; whether it
does is what these arms measure.

Why this is a separate module from :mod:`bacpredict.apps.pa.fit_catalogue_call_heads`
-------------------------------------------------------------------------------------
That module is the catalogue's *own* comparator: every call of the drug, at three scopes, one
read-out, pinned ``C``. This one exists to sit **beside the gene-subset ESM arms**, so it borrows
their shape rather than that module's:

- the same three read-outs (``holdout`` / ``test_thinned`` / ``holdout_st``), from the same
  :data:`bacpredict.engine.segment_amr_lr.node_set_mean_lr.READOUTS` definition, so no second
  spelling of "held out" can drift from the first;
- the same :func:`~bacpredict.engine.segment_amr_lr.fit_lr.fit_score_step`, standardised L2
  logistic, with the penalty selectable on **validate**;
- the same output columns, manifest and per-sample ``.npz``, so an ESM arm's table and a one-hot
  arm's table concatenate, and a paired bootstrap can run across the two on the same genomes.

It reuses :func:`~bacpredict.apps.pa.fit_catalogue_call_heads.catalogue_call_matrix` for the design
matrix itself, so the one-hot encoding is the catalogue comparator's, not a second implementation.

What a column is
----------------
One column per ``gene:variant`` the catalogue tags for this drug at the chosen effect, restricted to
``--genes``. A genome's cell is 1 when ARDaP tagged that exact call in it, 0 otherwise.

``--interactions`` adds one column per **pair** of those calls, valued 1 where a genome carries both.
That is the only kind of interaction a presence/absence model can express, and it is the thing the
ESM arms are being asked to beat: the mean and the concatenation of ESM vectors are both *linear in
each gene's embedding* (``apps/pa/gene_subset_prediction_methods.md`` §10.1), so if ESM wins it is
not by representing co-occurrence, which this arm has and they do not.

⚠ **Three things that make the comparison honest, and one that does not**
-------------------------------------------------------------------------
1. **No missing values, and none imputed.** Every genome of the split table gets a row, and a genome
   ARDaP tagged nowhere is a row of zeros. That is only sound because **ARDaP called every genome**:
   an untagged genome is a no-hit, not an unrun one. :func:`assert_every_genome_was_called` checks
   that against the calls table and refuses to run otherwise — a zero row for a genome ARDaP never
   saw would be a missing value wearing the costume of a negative.
2. **The gene set is the ESM arms' gene set**, so the two see the same genes. The acquired
   fluoroquinolone determinants (``aac(6')-Ib-cr``, the *qnr* family) are therefore **excluded**:
   they are gene presence, not a change within *gyrA* / *gyrB* / *parC*, and no ESM arm here sees
   them either. This handicaps the one-hot arm against the whole-catalogue head of record, by
   design.
3. **The penalty is selected on validate**, as the concatenation arms' is, because an interaction
   arm is several times wider than its base arm and a fixed ``C`` would confound width with
   representation.
4. ⚠ **What it does not fix: the catalogue is not the genotype.** ARDaP files an off-catalogue change
   as ``natural_variation``, which never reaches the tag table. So a zero means "no *catalogued*
   change", not "no change" — while the ESM vector sees the residue whatever the catalogue thinks of
   it. That asymmetry **is** the experiment, not a flaw in it, but it is the reason a win for ESM
   cannot by itself be read as "embeddings represent structure": seeing an uncatalogued variant at
   all would explain it just as well. §13.4's product terms on ESM principal components are what
   separate those two.

ARDaP calls against a **PAO1** reference, so every statement here is relative to PAO1.

Reproduce
---------
::

    python -m bacpredict.apps.pa.fit_catalogue_onehot_arms \\
        --hit-tags .../ardap/db_8f113a9/ardap_hit_tags.parquet \\
        --calls .../ardap/db_8f113a9/ardap_calls.parquet \\
        --split-table .../sketchlib_prune_k6/splits/ciprofloxacin_split.csv \\
        --drug ciprofloxacin --arm onehot_fq3 --genes gyrA gyrB parC \\
        --select-c "0.001 0.01 0.1 1 10 100" \\
        --out-dir .../sketchlib_prune_k6/gene_subset_heads
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.apps.pa.fit_catalogue_call_heads import EFFECTS, catalogue_call_matrix
from bacpredict.engine.segment_amr_lr.fit_lr import LOGREG_KW, fit_score_step
from bacpredict.engine.segment_amr_lr.node_set_mean_lr import READOUTS
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids

logger = logging.getLogger(__name__)

#: Separator between the two calls of an interaction column, e.g. ``gyrA:Thr83Ile*parC:Ser87Leu``.
PAIR_SEP = "*"


def assert_every_genome_was_called(calls_table: Path, universe: list[str]) -> int:
    """Refuse to build a design matrix over genomes ARDaP never called.

    A genome absent from the hit tags becomes a row of zeros, which is correct **only** when ARDaP
    ran on it and tagged nothing. For a genome ARDaP never saw, the same row asserts "carries no
    catalogue variant" on no evidence, and nothing downstream can tell the two apart.

    Parameters
    ----------
    calls_table : pathlib.Path
        ``ardap_calls.parquet`` — one row per genome per drug, written for every genome ARDaP ran.
    universe : list of str
        Every genome that will get a row.

    Returns
    -------
    int
        How many of ``universe`` ARDaP called — equal to ``len(universe)`` when it returns.

    Raises
    ------
    ValueError
        If any genome of ``universe`` is missing from the calls table.
    """
    called = set(pd.read_parquet(calls_table, columns=["Sample"])["Sample"].astype(str))
    missing = [s for s in universe if s not in called]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(universe)} genomes are not in {calls_table}, so ARDaP never called "
            f"them and a zero row would be a missing value, not a negative. First few: {missing[:5]}"
        )
    return len(universe)


def add_pairwise_interactions(matrix: pd.DataFrame, *, min_carriers: int = 1) -> tuple[pd.DataFrame, list[str]]:
    """Append one column per pair of calls, 1 where a genome carries both.

    Pairs *within* a gene are kept as well as pairs across genes: two changes in the same protein
    co-occurring is as much a combination as one in each.

    Parameters
    ----------
    matrix : pandas.DataFrame
        The one-hot call matrix, genomes x ``gene:variant``.
    min_carriers : int, optional
        Drop a product column carried by fewer than this many genomes of ``matrix``. Default 1, which
        drops only the pairs that never co-occur — a column of zeros is not a feature, and leaving it
        in would inflate ``n_features`` without changing the fit.

    Returns
    -------
    pandas.DataFrame
        ``matrix`` with the surviving product columns appended.
    list of str
        The names of those columns, ``a*b`` with ``a < b``.
    """
    values = matrix.to_numpy(dtype=float)
    cols = list(matrix.columns)
    products: dict[str, np.ndarray] = {}
    for i, j in combinations(range(len(cols)), 2):
        both = values[:, i] * values[:, j]
        if both.sum() >= min_carriers:
            products[f"{cols[i]}{PAIR_SEP}{cols[j]}"] = both
    if not products:
        return matrix, []
    extra = pd.DataFrame(products, index=matrix.index)
    return pd.concat([matrix, extra], axis=1), list(extra.columns)


def _md5(path: Path) -> str:
    """MD5 of a file, so a result can say which table it was built from."""
    h = hashlib.md5()  # provenance fingerprint, not a security primitive
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha() -> str:
    """Short SHA of the checkout this ran from, or ``"unknown"``."""
    try:
        # fixed argv, no shell
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(
    *,
    hit_tags: Path,
    calls_table: Path,
    split_table: Path,
    out_dir: Path,
    drug: str,
    arm: str,
    genes: tuple[str, ...],
    effects: tuple[str, ...] = EFFECTS,
    interactions: bool = False,
    select_c: tuple[float, ...] | None = None,
    species: str | None = None,
) -> pd.DataFrame:
    """Fit one catalogue one-hot arm and score it on every read-out.

    Returns the long result frame (one row per read-out), which is also written to
    ``<out_dir>/<arm>_catalogue_onehot_<drug>.csv`` beside a manifest and per-sample scores. The
    columns match an ESM arm's row for row, so the two tables concatenate.
    """
    label_map, train_ids, validate_ids, holdout_ids = load_splits(split_table, species=species)
    readout_ids: dict[str, list[str]] = {}
    for name, (split_value, thinned_only) in READOUTS.items():
        try:
            ids = (
                load_thinned_split_ids(split_table, split_value, species=species)
                if thinned_only
                else load_split_ids(split_table, split_value, species=species)
            )
        except ValueError as exc:  # an unthinned table has no thinned_keep; holdout_st may be absent
            logger.warning("read-out %s unavailable: %s", name, exc)
            continue
        if ids:
            readout_ids[name] = ids

    universe = sorted({*train_ids, *validate_ids, *holdout_ids, *(s for ids in readout_ids.values() for s in ids)})
    n_called = assert_every_genome_was_called(calls_table, universe)
    logger.info(
        "splits: train %d, validate %d, holdout %d; read-outs %s; ARDaP called all %d",
        len(train_ids), len(validate_ids), len(holdout_ids),
        {k: len(v) for k, v in readout_ids.items()}, n_called,
    )

    tags = pd.read_parquet(hit_tags)
    matrix = catalogue_call_matrix(tags, drug, universe, effects=effects, genes=genes)
    call_columns = list(matrix.columns)
    pair_columns: list[str] = []
    if interactions:
        matrix, pair_columns = add_pairwise_interactions(matrix)
    carriers = int((matrix[call_columns].to_numpy().max(axis=1) > 0).sum()) if call_columns else 0
    per_call = {c: int(matrix[c].sum()) for c in call_columns}
    logger.info(
        "design: %d calls + %d pairs over %d genomes; %d carry at least one call; per call %s",
        len(call_columns), len(pair_columns), len(matrix), carriers, per_call,
    )
    if not call_columns:
        raise ValueError(f"no catalogue calls for {drug} at effects {effects} in genes {genes}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # The penalty, when asked for. Selected on VALIDATE — never on a read-out — exactly as the ESM arms'.
    chosen_c = None
    if select_c:
        scored = []
        for candidate in select_c:
            probe = fit_score_step(
                matrix, kind="numeric", standardise=True, label_map=label_map,
                train_ids=train_ids, validate_ids=validate_ids, evaluate_ids=validate_ids, c=candidate,
            )
            scored.append((probe.get("metrics", {}).get("auroc", float("nan")), candidate))
        chosen_c = max(scored, key=lambda pair: (pair[0] if pair[0] == pair[0] else -1.0))[1]
        logger.info("penalty chosen on validate: C=%s from %s", chosen_c,
                    [(round(a, 4), c) for a, c in scored])

    records: list[dict] = []
    scores: dict[str, np.ndarray] = {}
    for readout, ids in readout_ids.items():
        step = fit_score_step(
            matrix, kind="numeric", standardise=True, label_map=label_map,
            train_ids=train_ids, validate_ids=validate_ids, evaluate_ids=ids, c=chosen_c,
        )
        if "error" in step:
            logger.warning("arm %s / %s: %s", arm, readout, step["error"])
            records.append({"arm": arm, "drug": drug, "store": "ardap_catalogue",
                            "denominator": "onehot", "readout": readout, "error": step["error"]})
            continue
        metrics, op = step["metrics"], step["operating_point"] or {}
        records.append({
            "arm": arm, "drug": drug, "store": "ardap_catalogue", "denominator": "onehot",
            "combine": "onehot_x" if interactions else "onehot",
            "c": chosen_c if chosen_c is not None else LOGREG_KW["C"],
            "c_selected_on": "validate" if chosen_c is not None else "pinned",
            "n_features": step["n_features"],
            "readout": readout, "n_selected_nodes": len(genes),
            "n_train": step["n_train"], "n_validate": step["n_validate"], "n_eval": step["n_evaluate"],
            "n_eval_pos": int(sum(step["eval_labels"].values())),
            "auroc": metrics.get("auroc"), "auprc": metrics.get("auprc"),
            "balanced_accuracy": op.get("balanced_accuracy"),
            "sensitivity": op.get("sensitivity"), "specificity": op.get("specificity"),
            "threshold": op.get("threshold"), "threshold_selected_on": op.get("selected_on"),
            # A genome with no catalogue call is the one-hot analogue of a genome carrying none of the
            # pooled nodes, so it is reported in the same column the ESM arms use for that.
            "n_empty_genomes": int(len(matrix) - carriers), "n_unreadable_genomes": 0,
            "n_calls": len(call_columns), "n_interactions": len(pair_columns),
        })
        key = f"onehot__{readout}"
        scores[f"{key}__ids"] = np.array(list(step["eval_probs"]), dtype=object).astype(str)
        scores[f"{key}__prob"] = np.array(list(step["eval_probs"].values()), dtype=float)
        scores[f"{key}__label"] = np.array(list(step["eval_labels"].values()), dtype=int)

    result = pd.DataFrame.from_records(records)
    result.to_csv(out_dir / f"{arm}_catalogue_onehot_{drug}.csv", index=False)
    np.savez_compressed(out_dir / f"{arm}_catalogue_onehot_scores_{drug}.npz", **scores)
    manifest = {
        "arm": arm, "drug": drug, "genes": list(genes), "effects": list(effects),
        "interactions": interactions, "hit_tags": str(hit_tags), "hit_tags_md5": _md5(Path(hit_tags)),
        "calls_table": str(calls_table), "split_table": str(split_table),
        "split_table_md5": _md5(Path(split_table)), "species": species,
        "call_columns": call_columns, "n_interaction_columns": len(pair_columns),
        "carriers_per_call": per_call, "n_genomes": len(matrix), "n_carrying_any_call": carriers,
        "select_c_grid": list(select_c) if select_c else None, "c_chosen": chosen_c,
        "splits": {"train": len(train_ids), "validate": len(validate_ids),
                   **{k: len(v) for k, v in readout_ids.items()}},
        "head": "StandardScaler + LogisticRegression(L2, lbfgs) — segment_amr_lr.fit_lr.LOGREG_KW",
        "git_sha": _git_sha(),
    }
    (out_dir / f"{arm}_catalogue_onehot_{drug}_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str)
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    """CLI for one catalogue one-hot arm."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hit-tags", type=Path, required=True, help="ardap_hit_tags.parquet.")
    p.add_argument("--calls", type=Path, required=True, dest="calls_table",
                   help="ardap_calls.parquet — read only to prove every genome was called.")
    p.add_argument("--split-table", type=Path, required=True, help="The drug's <drug>_split.csv.")
    p.add_argument("--out-dir", type=Path, required=True, help="Where the arm's table, scores and manifest go.")
    p.add_argument("--drug", required=True, help="Our drug name, e.g. ciprofloxacin.")
    p.add_argument("--arm", required=True, help="Arm name; names the output files.")
    p.add_argument("--genes", nargs="+", required=True, help="Genes whose calls become columns.")
    p.add_argument("--effect", nargs="+", default=list(EFFECTS), dest="effects",
                   help="Direction tags that may become columns. Default: all of r i s, which is what the "
                        "catalogue head of record used.")
    p.add_argument("--interactions", action="store_true",
                   help="Add one column per PAIR of calls, 1 where a genome carries both — the only "
                        "interaction a presence/absence model can express.")
    p.add_argument("--select-c", type=lambda s: tuple(float(x) for x in s.replace(",", " ").split()), default=None,
                   help="Choose the L2 penalty from this grid by VALIDATE AUROC instead of the pinned C=1. "
                        "A selected C is not comparable with a pinned one; every row records which ran.")
    p.add_argument("--species", default=None, help="Species filter of the split table, if it has one.")
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    frame = run(
        hit_tags=args.hit_tags, calls_table=args.calls_table, split_table=args.split_table,
        out_dir=args.out_dir, drug=args.drug, arm=args.arm, genes=tuple(args.genes),
        effects=tuple(args.effects), interactions=args.interactions, select_c=args.select_c,
        species=args.species,
    )
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        cols = [c for c in ("arm", "readout", "combine", "n_calls", "n_interactions", "n_features",
                            "c", "n_eval", "auroc", "auprc", "balanced_accuracy") if c in frame.columns]
        print(frame[cols].to_string(index=False))


if __name__ == "__main__":
    main()
