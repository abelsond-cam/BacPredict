r"""Size the arms of a cross-species cohort: training genomes, and the genomes that still need an embedding.

For deciding whether to embed a cohort's other species on this cluster or wait for the store that holds them
(David, 2026-12-12). For each arm (a directory of ``<drug>_split.csv``) and drug it counts, through ``load_splits``:

- the train, validate and holdout genomes, and train by species;
- optimizer steps per epoch at the trainers' batch (``ceil(n_train / 8)``) and, given ``--seconds-per-step``, the
  GPU-hours one epoch costs;
- the genomes with no ``<Sample>_esm_embeddings.pt`` in ``--esm-dir``, split by whether their annotation can be had
  here: ``atb_bakta`` (a PASS row in the AllTheBacteria Bakta status tables, so the proteins are on this cluster) or
  ``needs_annotation``; their CDS count (``n_cds`` of ``--annotation``, our own annotation table) and, given
  ``--ms-per-protein``, the GPU-hours ESM-C needs for them.

The last rows give the same for the union of each arm's drugs and for the union of every arm.

Usage::

    python -m bacpredict.apps.pa.count_genomes_to_embed_per_arm --arm null=$T/unthinned_balanced/splits \
        --arm k4=$T/sketchlib_prune_k4/splits --drugs meropenem ciprofloxacin --esm-dir $P/esm \
        --annotation $G/bakta_annotation_embedding_input_unfiltered.csv --atb-status $W/atb_bakta_status_of_cohort.tsv \
        --ms-per-protein 2.8 --seconds-per-step 3 --out $T/genomes_to_embed_per_arm.csv
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

from bacpredict.engine.splits.load_splits import _read_clean_rows, load_splits

BATCH = 8  # batch 1 x gradient accumulation 8, every fine-tune of record


def _row(name: str, drug: str, need: set[str], have: set[str], n_cds: dict, atb: set[str], args) -> dict:
    missing = need - have
    with_atb = missing & atb
    cds = sum(n_cds.get(s, 0) for s in missing)
    no_count = sum(s not in n_cds for s in missing)
    out = {
        "arm": name, "drug": drug, "n_genomes": len(need), "n_embedded": len(need & have),
        "n_to_embed": len(missing), "to_embed_atb_bakta": len(with_atb),
        "to_embed_needs_annotation": len(missing - atb), "to_embed_n_cds": cds, "to_embed_no_cds_count": no_count,
    }  # fmt: skip
    if args.ms_per_protein is not None:
        out["esm_gpu_hours"] = round(cds * args.ms_per_protein / 3.6e6, 1)
    return out


def main(argv: list[str] | None = None) -> int:
    """Count every arm and drug, then the unions, and write one table."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=SPLIT_DIR")
    ap.add_argument("--drugs", nargs="+", required=True)
    ap.add_argument("--esm-dir", required=True, type=Path)
    ap.add_argument("--annotation", action="append", default=[], type=Path, help="CSV with Sample and n_cds")
    ap.add_argument("--atb-status", type=Path, default=None, help="TSV with Sample and atb_bakta_status")
    ap.add_argument("--ms-per-protein", type=float, default=None, help="measured ESM-C time per protein")
    ap.add_argument("--seconds-per-step", type=float, default=None, help="measured training time per optimizer step")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    have = {f[: -len("_esm_embeddings.pt")] for f in os.listdir(args.esm_dir) if f.endswith("_esm_embeddings.pt")}
    n_cds: dict[str, int] = {}
    for path in args.annotation:
        a = pd.read_csv(path, usecols=["Sample", "n_cds"], dtype={"Sample": str})
        a = a[pd.to_numeric(a["n_cds"], errors="coerce").notna()]  # a genome with no count is reported, not guessed
        n_cds.update(zip(a["Sample"], a["n_cds"].astype(float).astype(int), strict=True))
    atb: set[str] = set()
    if args.atb_status is not None:
        t = pd.read_csv(args.atb_status, sep="\t", dtype=str)
        atb = set(t.loc[t["atb_bakta_status"] == "PASS", "Sample"])

    rows, every = [], set()
    for item in args.arm:
        name, split_dir = item.split("=", 1)
        arm_union: set[str] = set()
        for drug in args.drugs:
            table = Path(split_dir) / f"{drug}_split.csv"
            labels, train, validate, holdout = load_splits(table)
            clean = _read_clean_rows(table)
            by_species = clean.loc[clean["split"] == "train", "species"].value_counts().to_dict()
            need = set(train) | set(validate) | set(holdout)
            row = _row(name, drug, need, have, n_cds, atb, args)
            steps = -(-len(train) // BATCH)
            row.update(n_train=len(train), n_validate=len(validate), n_holdout=len(holdout),
                       train_pct_R=round(100 * sum(labels[s] for s in train) / len(train), 2),
                       steps_per_epoch=steps, **{f"train_{sp}": n for sp, n in sorted(by_species.items())})  # fmt: skip
            if args.seconds_per_step is not None:
                row["train_gpu_hours_per_epoch"] = round(steps * args.seconds_per_step / 3600, 2)
            rows.append(row)
            arm_union |= need
        rows.append(_row(name, "union of drugs", arm_union, have, n_cds, atb, args))
        every |= arm_union
    rows.append(_row("union of arms", "union of drugs", every, have, n_cds, atb, args))
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(out.fillna("").to_string(index=False))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
