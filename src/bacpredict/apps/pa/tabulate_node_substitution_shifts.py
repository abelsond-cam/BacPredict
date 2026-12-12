r"""What the substitution did, every node beside every other node.

One node's shift is not a result. A gene whose substitution moves the prediction by 0.4 dilutions
has said nothing until an uninvolved gene's shift is known, which is why the run is an array over a
determinant and its chromosomal neighbours and why this reads them together. It joins each run's
per-genome CSV to the plan, to the per-node head ranking the plan was drawn from, and to the
neighbourhood table, and writes one row per node.

⚠ **The substitution is not the same size at every node, and the table says so.** The donor is the
susceptible consensus, so how far a genome's own copy sits from it depends on how variable that
gene is: for a conserved gene most carriers are *at* the consensus and the swap is a fraction of a
percent of the vector's length. Comparing raw shifts between nodes therefore mixes "the model uses
this gene" with "this gene's swap was bigger", so ``median_donor_distance`` and ``donor_l2`` are
reported beside every shift. Dividing one by the other would be a choice about how the two combine
and is **not made here**.

⚠ **``max_base_gap`` is the check that the run is on the right model.** Each genome's unsubstituted
score must equal the IG run's own ``base_logit`` for that genome, because the plan pins substitution
to the model IG attributed so the two sit side by side. A gap that is not ~0 means they do not.

Nothing here fits anything, no null is drawn and no p-value is produced: these are descriptive
statistics arranged by node.

Example
-------
::

    python -m bacpredict.apps.pa.tabulate_node_substitution_shifts \
        --plan results/substitution/psa/ciprofloxacin/node_substitution_plan.csv \
        --runs results/substitution/psa/ciprofloxacin/nodes \
        --recipients results/IG_attribution/psa/inputs/ciprofloxacin_ig_genome_bookkeeping.csv \
        --neighbourhood results/linear_heads/psa/ciprofloxacin/determinant_neighbourhood_node_ranks.csv \
        --out-dir results/substitution/psa/ciprofloxacin
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

#: Per-genome columns every run writes; a run missing one of them is refused rather than read around.
REQUIRED_COLUMNS = ("Sample", "ast_label", "group", "status", "base_score", "substituted_score",
                    "delta_score", "prediction_flipped", "donor_distance")

#: Manifest keys carried into the table, because they say whether a node's wild type means anything.
MANIFEST_KEYS = ("n_donor_pool", "n_donors_used", "donor_l2", "donor_pool_rms", "link", "checkpoint")


def run_paths(plan: pd.DataFrame, runs_dir: Path) -> list[tuple[pd.Series, Path, Path]]:
    """Each plan row with the CSV and manifest it should have produced.

    Parameters
    ----------
    plan : pandas.DataFrame
        The plan written by :mod:`bacpredict.apps.pa.build_node_substitution_plan`.
    runs_dir : pathlib.Path
        Where the array wrote its outputs.

    Returns
    -------
    list
        ``(row, csv_path, manifest_path)`` per plan row, whether or not the files exist.
    """
    out = []
    for row in plan.itertuples():
        stem = f"{row.label}_{row.mode}_substitution"
        out.append((row, runs_dir / f"{stem}.csv", runs_dir / f"{stem}_manifest.json"))
    return out


def summarise_run(frame: pd.DataFrame, manifest: dict, base_logit: dict[str, float]) -> dict:
    """One node's row: how big the swap was, how far the prediction moved, and on what model.

    Parameters
    ----------
    frame : pandas.DataFrame
        The run's per-genome CSV.
    manifest : dict
        Its manifest.
    base_logit : dict
        ``Sample -> base_logit`` from the IG run's bookkeeping; empty to skip the check.

    Returns
    -------
    dict
        The summary row.

    Raises
    ------
    ValueError
        If a required column is missing.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"the run is missing {missing}")
    ok = frame[frame["status"] == "ok"]
    row: dict = {
        "n_rows": len(frame),
        "n_ok": len(ok),
        "n_not_ok": int((frame["status"] != "ok").sum()),
        "median_donor_distance": _median(ok["donor_distance"]),
        "p90_donor_distance": _quantile(ok["donor_distance"], 0.90),
        "median_delta": _median(ok["delta_score"]),
        "median_abs_delta": _median(ok["delta_score"].abs()),
        "max_abs_delta": float(ok["delta_score"].abs().max()) if len(ok) else None,
        "n_flipped": _n_flipped(ok["prediction_flipped"]) if len(ok) else 0,
    }
    for group in ("hit", "none"):
        part = ok[ok["group"].astype(str) == group]
        row[f"n_{group}"] = len(part)
        row[f"median_delta_{group}"] = _median(part["delta_score"])
        row[f"median_donor_distance_{group}"] = _median(part["donor_distance"])
    for key in MANIFEST_KEYS:
        row[key] = manifest.get(key)
    if base_logit:
        gaps = [abs(float(r.base_score) - base_logit[str(r.Sample)])
                for r in ok.itertuples() if str(r.Sample) in base_logit]
        row["n_base_compared"] = len(gaps)
        row["max_base_gap"] = max(gaps) if gaps else None
    return row


def _n_flipped(series: pd.Series) -> int:
    """How many predictions crossed zero, whether the column came back bool or as text.

    pandas reads ``True``/``False`` from a CSV as bool but ``true``/``1`` as something else, so the
    comparison is made on the string form. Counting with a truthiness test instead would score the
    *string* ``"False"`` as a flip, which is non-zero and silently wrong.

    Parameters
    ----------
    series : pandas.Series
        The ``prediction_flipped`` column.

    Returns
    -------
    int
        The count.
    """
    text = series.astype(str).str.strip().str.lower()
    return int(text.isin({"true", "1"}).sum())


def _median(series: pd.Series) -> float | None:
    """Median as a plain float, or None when there is nothing to take it over.

    Parameters
    ----------
    series : pandas.Series
        Values.

    Returns
    -------
    float or None
        The median.
    """
    return float(series.median()) if len(series) else None


def _quantile(series: pd.Series, q: float) -> float | None:
    """One quantile as a plain float, or None when the series is empty.

    Parameters
    ----------
    series : pandas.Series
        Values.
    q : float
        The quantile.

    Returns
    -------
    float or None
        The quantile.
    """
    return float(series.quantile(q)) if len(series) else None


def by_group_table(frame: pd.DataFrame, node_id: int, label: str) -> pd.DataFrame:
    """The long form: one row per (recipient catalogue group, phenotype label).

    The recipient labelling is the same table in every node's run, so a node's breakdown is
    comparable with the next node's.

    Parameters
    ----------
    frame : pandas.DataFrame
        The run's per-genome CSV.
    node_id : int
        The node.
    label : str
        Its display label.

    Returns
    -------
    pandas.DataFrame
        ``node_id, label, group, ast_label, n, median_delta, q1_delta, q3_delta, n_flipped``.
    """
    ok = frame[frame["status"] == "ok"]
    if ok.empty:
        return pd.DataFrame()
    ok = ok.assign(_flipped=ok["prediction_flipped"].astype(str).str.strip().str.lower()
                   .isin({"true", "1"}).astype(int))
    out = ok.groupby(["group", "ast_label"], dropna=False).agg(
        n=("Sample", "size"),
        median_delta=("delta_score", "median"),
        q1_delta=("delta_score", lambda s: s.quantile(0.25)),
        q3_delta=("delta_score", lambda s: s.quantile(0.75)),
        median_donor_distance=("donor_distance", "median"),
        n_flipped=("_flipped", "sum"),
    ).reset_index()
    out.insert(0, "label", label)
    out.insert(0, "node_id", node_id)
    return out


def build_parser() -> argparse.ArgumentParser:
    """The CLI.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True, help="The array plan.")
    parser.add_argument("--runs", type=Path, required=True, help="Directory the array wrote into.")
    parser.add_argument("--recipients", type=Path, default=None,
                        help="The IG bookkeeping CSV, for the base_score check.")
    parser.add_argument("--neighbourhood", type=Path, default=None,
                        help="determinant_neighbourhood_node_ranks.csv, for pa / anchor / distance.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Where the tables are written.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Write the per-node table, the long by-group table and a manifest.

    Parameters
    ----------
    argv : list of str or None
        Command line, or None for ``sys.argv``.
    """
    args = build_parser().parse_args(argv)
    plan = pd.read_csv(args.plan)

    base_logit: dict[str, float] = {}
    if args.recipients is not None:
        recipients = pd.read_csv(args.recipients)
        if "base_logit" in recipients.columns:
            base_logit = {str(r.Sample): float(r.base_logit) for r in recipients.itertuples()}

    rows, long_parts, missing = [], [], []
    for row, csv_path, manifest_path in run_paths(plan, args.runs):
        if not csv_path.exists() or not manifest_path.exists():
            missing.append(row.label)
            continue
        frame = pd.read_csv(csv_path)
        manifest = json.loads(manifest_path.read_text())
        summary = {"node_id": int(row.node_id), "label": row.label, "mode": row.mode,
                   "head_rank": int(row.head_rank), "head_auroc": float(row.head_auroc),
                   "prevalence": float(row.prevalence)}
        summary.update(summarise_run(frame, manifest, base_logit))
        rows.append(summary)
        long_parts.append(by_group_table(frame, int(row.node_id), row.label))

    if not rows:
        raise SystemExit(f"no run output found under {args.runs}")
    table = pd.DataFrame(rows)

    if args.neighbourhood is not None and args.neighbourhood.exists():
        nb = pd.read_csv(args.neighbourhood)
        keep = [c for c in ("node_id", "pa", "nearest_anchor", "signed_distance", "distance",
                            "display_name") if c in nb.columns]
        table = table.merge(nb[keep].drop_duplicates(subset=["node_id"]), on="node_id", how="left")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    table = table.sort_values("head_rank")
    table.to_csv(args.out_dir / "node_substitution_shifts.csv", index=False)
    long_table = pd.concat([p for p in long_parts if not p.empty], ignore_index=True)
    long_table.to_csv(args.out_dir / "node_substitution_shifts_by_group.csv", index=False)
    (args.out_dir / "node_substitution_shifts_manifest.json").write_text(json.dumps({
        "plan": str(args.plan),
        "runs": str(args.runs),
        "recipients": str(args.recipients) if args.recipients else None,
        "n_planned": int(len(plan)),
        "n_read": int(len(table)),
        "missing_runs": missing,
        "base_check_available": bool(base_logit),
        "checkpoints": sorted({str(c) for c in table["checkpoint"].dropna().unique()}),
        "note": "descriptive only; nothing fitted, no null, no p-value",
    }, indent=2) + "\n")

    if missing:
        print(f"⚠ {len(missing)} planned runs have no output: {', '.join(missing)}")
    shown = [c for c in ("head_rank", "node_id", "label", "nearest_anchor", "signed_distance",
                         "n_ok", "median_donor_distance", "median_delta", "median_delta_hit",
                         "median_delta_none", "n_flipped", "donor_pool_rms", "max_base_gap")
             if c in table.columns]
    print(table[shown].to_string(index=False))


if __name__ == "__main__":
    main()
