r"""Compare the same model family across two or more *holdout designs*, drug by drug.

This is not an arm-vs-arm comparison — :mod:`bacpredict.apps.pa.collect_mic_arms` does that, for arms that
share one split table. Here the split table is the thing that changes: a random holdout, in which most
held-out genomes belong to a sequence type the model also trained on, against an ST-disjoint holdout, in which
none do. The drop between them is what lineage membership was contributing to the score.

Every panel is a directory of ``<drug>/results.json`` written by ``finetune_amr``. Metrics are read from
``holdouts.<name>.metrics`` so that a panel predating the ``holdouts`` block and one written after it are read
through the same key. A drug with no ``results.json`` in a panel is rendered as a missing cell, never dropped:
a half-finished array must not read as a complete comparison.

**Prevalence guard.** AUPRC's baseline is the positive rate, so an AUPRC difference across panels whose
holdouts differ in prevalence is partly just that difference. The rendered table carries a comparability
block, and any drug whose prevalence moves by more than ``--prevalence-tol`` between a panel and the baseline
is flagged, with its AUPRC marked. AUROC and balanced accuracy are not flagged, being prevalence-free and
threshold-local respectively.

Usage::

    python -m bacpredict.apps.pa.build_holdout_design_table \
        --panel "random=$R/processed/cross_species_psaonly_v2/models/{drug}/results.json" \
        --panel "ST-disjoint=$R/processed/psa_st_disjoint_ardap/models/bce_all_cells/{drug}/results.json" \
        --baseline random --drugs amikacin aztreonam ... --out-md table.md --out-csv table.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

#: Metrics rendered in the table, in column order. AUPRC is prevalence-sensitive; see the module docstring.
METRICS = ("auroc", "auprc", "balanced_accuracy")
METRIC_LABELS = {"auroc": "AUROC", "auprc": "AUPRC", "balanced_accuracy": "bal.acc"}


def read_panel(pattern: str, drugs: list[str], holdout: str) -> dict[str, dict | None]:
    """Read one panel's metrics for every drug.

    Parameters
    ----------
    pattern
        Path to a ``results.json``, containing a ``{drug}`` placeholder.
    drugs
        Drugs to read, in the order they should appear.
    holdout
        Key within the results' ``holdouts`` block, e.g. ``"holdout"``.

    Returns
    -------
    dict
        Drug to its metrics mapping, or ``None`` where the run has not produced a ``results.json``.
    """
    out: dict[str, dict | None] = {}
    for drug in drugs:
        path = Path(pattern.format(drug=drug))
        if not path.exists():
            logger.info("missing: %s", path)
            out[drug] = None
            continue
        payload = json.loads(path.read_text())
        block = (payload.get("holdouts") or {}).get(holdout)
        metrics = block.get("metrics") if block else payload.get("metrics")
        if metrics is None:
            logger.warning("no metrics for %s at %s", drug, path)
            out[drug] = None
            continue
        split = payload.get("split") or {}
        out[drug] = {
            **{m: metrics.get(m) for m in METRICS},
            "prevalence": metrics.get("prevalence"),
            "n_samples": metrics.get("n_samples"),
            "split_table": split.get("table"),
            "split_table_md5": split.get("table_md5"),
            "results_json": str(path),
        }
    return out


def render(panels: dict[str, dict[str, dict | None]], baseline: str, drugs: list[str],
           prevalence_tol: float) -> str:
    """Render the comparison as GitHub-flavoured Markdown.

    Parameters
    ----------
    panels
        Panel label to the mapping returned by :func:`read_panel`.
    baseline
        Label of the panel every delta is measured against.
    drugs
        Drugs in display order.
    prevalence_tol
        Absolute prevalence difference above which a panel's AUPRC is flagged for that drug.

    Returns
    -------
    str
        The Markdown table and its comparability block.
    """
    others = [label for label in panels if label != baseline]
    lines: list[str] = []
    header = ["drug"]
    for metric in METRICS:
        header.append(f"{METRIC_LABELS[metric]} · {baseline}")
        for label in others:
            header.append(f"{METRIC_LABELS[metric]} · {label}")
            header.append(f"Δ {label}")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))

    flagged: list[str] = []
    sums: dict[tuple[str, str], list[float]] = {(label, m): [] for label in others for m in METRICS}
    for drug in drugs:
        base = panels[baseline].get(drug)
        row = [drug]
        for metric in METRICS:
            row.append(f"{base[metric]:.3f}" if base and base.get(metric) is not None else "—")
            for label in others:
                cur = panels[label].get(drug)
                if not cur or cur.get(metric) is None:
                    row.extend(["*running*", "—"])
                    continue
                mark = ""
                if metric == "auprc" and base and base.get("prevalence") is not None \
                        and abs(cur["prevalence"] - base["prevalence"]) > prevalence_tol:
                    mark = " ⚠"
                    note = f"{drug} / {label}: prevalence {base['prevalence']:.3f} → {cur['prevalence']:.3f}"
                    if note not in flagged:
                        flagged.append(note)
                row.append(f"{cur[metric]:.3f}{mark}")
                if base and base.get(metric) is not None:
                    delta = cur[metric] - base[metric]
                    sums[(label, metric)].append(delta)
                    row.append(f"{delta:+.3f}")
                else:
                    row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    mean_row = ["**mean Δ**"]
    for metric in METRICS:
        mean_row.append("")
        for label in others:
            values = sums[(label, metric)]
            mean_row.append("")
            mean_row.append(f"**{sum(values) / len(values):+.3f}**" if values else "—")
    lines.append("| " + " | ".join(mean_row) + " |")

    lines.append("")
    n_complete = len(sums[(others[0], "auroc")]) if others else 0
    lines.append(f"Mean Δ is over the **{n_complete}** drug(s) complete in every panel.")
    if flagged:
        lines.append("")
        lines.append(f"⚠ **AUPRC not comparable** where prevalence moves by more than {prevalence_tol:.2f}:")
        lines.extend(f"- {note}" for note in flagged)
    return "\n".join(lines)


def write_csv(panels: dict[str, dict[str, dict | None]], drugs: list[str], out: Path) -> None:
    """Write the long-form table, one row per panel x drug, including provenance."""
    fields = ["panel", "drug", "status", *METRICS, "prevalence", "n_samples", "split_table_md5", "split_table",
              "results_json"]
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label, by_drug in panels.items():
            for drug in drugs:
                row = by_drug.get(drug)
                writer.writerow({"panel": label, "drug": drug, "status": "ok" if row else "missing",
                                 **(row or {})})


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", action="append", required=True, metavar="LABEL=PATTERN",
                        help="a results.json path pattern containing {drug}; repeat for each holdout design")
    parser.add_argument("--baseline", required=True, help="label of the panel deltas are measured against")
    parser.add_argument("--drugs", nargs="+", required=True)
    parser.add_argument("--holdout", default="holdout", help="key inside the results' holdouts block")
    parser.add_argument("--prevalence-tol", type=float, default=0.05)
    parser.add_argument("--out-md")
    parser.add_argument("--out-csv")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    panels = {}
    for spec in args.panel:
        label, _, pattern = spec.partition("=")
        panels[label] = read_panel(pattern, args.drugs, args.holdout)
    if args.baseline not in panels:
        parser.error(f"--baseline {args.baseline!r} is not one of {sorted(panels)}")

    table = render(panels, args.baseline, args.drugs, args.prevalence_tol)
    print(table)
    if args.out_md:
        Path(args.out_md).write_text(table + "\n")
    if args.out_csv:
        write_csv(panels, args.drugs, Path(args.out_csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
