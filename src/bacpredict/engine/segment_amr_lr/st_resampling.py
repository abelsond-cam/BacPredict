"""Lineage units of a split table's train genomes, and resamples that drop whole lineages.

Stability selection asks how often the layer-2 lasso keeps a gene when the cohort is drawn again. Drawn
genome by genome, a gene that only marks one lineage is kept every time: most of its lineage is still
there. Drawn **unit by unit** it is not, so the frequency measures what survives the population structure
rather than what tracks it.

A **unit** is one ``st_key`` of the split table. A genome the MLST scheme could not type (``st_key`` ending
in :data:`UNTYPED_SUFFIX`, or empty) is its own unit: it has no lineage we know of, so it may neither be
grouped with the other untyped genomes nor silently dropped.

Two things are built from the same units, and both belong to one resample:

* its **fit set** — the train genomes of the units drawn, which layer 1 fits on;
* its **held-out lineages** — the rest of train, which no head of that resample ever sees, so they score
  as a zero-shot read-out of that resample beside the cohort's own fixed ones.

Nothing here writes or reads a ``<drug>_split.csv``. A resample is a mask over the train genomes of the
split table of record, so the holdout, ``test_thinned`` and ``holdout_st`` of every arm stay exactly as
they are and nothing downstream of ``engine.splits`` is invalidated.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.segment_amr_lr.node_set_mean_lr import _git_sha, _md5
from bacpredict.engine.splits.load_splits import load_split_annotation, load_splits

logger = logging.getLogger(__name__)

#: An ``st_key`` ending in this is a genome the MLST scheme could not type — not a lineage.
UNTYPED_SUFFIX = ":-"


def unit_of_genome(st_of: dict[str, str], ids: list[str]) -> dict[str, str]:
    """One unit label per genome: its ``st_key``, or a label of its own where it is untyped.

    Parameters
    ----------
    st_of
        ``Sample -> st_key``, as :func:`~bacpredict.engine.splits.load_splits.load_split_annotation`
        returns it.
    ids
        The genomes to label. Each must be in ``st_of``.
    """
    missing = [s for s in ids if s not in st_of]
    if missing:
        raise ValueError(f"{len(missing)} genomes have no st_key in the split table (e.g. {missing[:5]})")
    out: dict[str, str] = {}
    for s in ids:
        st = str(st_of[s]).strip()
        out[s] = f"untyped:{s}" if st == "" or st.endswith(UNTYPED_SUFFIX) else st
    return out


@dataclass(frozen=True)
class Resample:
    """One draw: which train genomes are fitted on, and which lineages were held out whole."""

    index: int
    seed: int
    fit_ids: list[str]
    heldout_ids: list[str]
    kept_units: list[str]
    dropped_units: list[str]

    def summary(self) -> dict:
        """Counts, for the manifest."""
        return {
            "resample": self.index, "seed": self.seed,
            "n_fit": len(self.fit_ids), "n_heldout": len(self.heldout_ids),
            "n_units_kept": len(self.kept_units), "n_units_dropped": len(self.dropped_units),
        }


def draw_resample(unit_of: dict[str, str], ids: list[str], *, index: int, seed: int,
                  keep_probability: float = 0.5) -> Resample:
    """Keep each unit whole with probability ``keep_probability``, and split ``ids`` by that draw.

    The draw is over **units**, not genomes, so the fit set's size varies: on PsA ciprofloxacin's k6 train
    (741 units over 2,429 genomes) a half-draw holds about 1,214 genomes with a standard deviation of 154.
    Refuses a draw that leaves either side empty or the fit labels single-class is the caller's business:
    this function only draws.
    """
    if not 0.0 < keep_probability < 1.0:
        raise ValueError(f"keep_probability must be strictly between 0 and 1; got {keep_probability}")
    units = sorted({unit_of[s] for s in ids})
    rng = np.random.default_rng(seed)
    keep = rng.random(len(units)) < keep_probability
    kept = {u for u, k in zip(units, keep, strict=True) if k}
    fit = [s for s in ids if unit_of[s] in kept]
    held = [s for s in ids if unit_of[s] not in kept]
    if not fit or not held:
        raise ValueError(f"resample {index} (seed {seed}) left one side empty: "
                         f"{len(fit)} fit and {len(held)} held-out genomes")
    return Resample(index=index, seed=seed, fit_ids=fit, heldout_ids=held,
                    kept_units=sorted(kept), dropped_units=sorted(set(units) - kept))


def draw_resamples(unit_of: dict[str, str], ids: list[str], *, n_resamples: int, seed: int,
                   keep_probability: float = 0.5) -> list[Resample]:
    """``n_resamples`` independent draws, resample *i* seeded ``seed + i`` so each is reproducible alone."""
    return [draw_resample(unit_of, ids, index=i, seed=seed + i, keep_probability=keep_probability)
            for i in range(n_resamples)]


def masks_path(out_dir: Path, drug: str) -> Path:
    """Where the resample masks are written."""
    return Path(out_dir) / f"st_resample_masks_{drug}.csv"


def write_masks(resamples: list[Resample], ids: list[str], unit_of: dict[str, str], out_dir: Path, drug: str,
                *, extra: dict | None = None) -> dict:
    """Write one row per train genome with its unit and its role in each resample, and a manifest.

    The CSV is ``Sample, unit, resample_0 … resample_<n-1>``, each resample column ``fit`` or ``heldout``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"Sample": ids, "unit": [unit_of[s] for s in ids]})
    for r in resamples:
        fit = set(r.fit_ids)
        frame[f"resample_{r.index}"] = ["fit" if s in fit else "heldout" for s in ids]
    dest = masks_path(out_dir, drug)
    frame.to_csv(dest, index=False)
    sizes = [len(r.fit_ids) for r in resamples]
    manifest = {
        "analysis": "st_resampling.write_masks",
        "drug": drug,
        "masks": str(dest),
        "unit": "st_key; an untyped genome is a unit of its own",
        "n_genomes": len(ids),
        "n_units": len({unit_of[s] for s in ids}),
        "n_resamples": len(resamples),
        "fit_size": {"min": int(min(sizes)), "max": int(max(sizes)), "mean": float(np.mean(sizes))},
        "resamples": [r.summary() for r in resamples],
        "dropped_units": {str(r.index): r.dropped_units for r in resamples},
        **(extra or {}),
    }
    dest.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def fit_ids_path(out_dir: Path, index: int) -> Path:
    """Where one resample's fit-id list is written, for layer 1 to read."""
    return Path(out_dir) / f"fit_ids_r{index}.txt"


def write_fit_id_lists(resamples: list[Resample], out_dir: Path) -> list[Path]:
    """One file of Sample ids per resample: what ``--fit-ids-file`` of layer 1 reads."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for r in resamples:
        dest = fit_ids_path(out_dir, r.index)
        dest.write_text("\n".join(r.fit_ids) + "\n")
        written.append(dest)
    return written


def read_masks(path: Path, index: int) -> tuple[list[str], list[str]]:
    """One resample's fit and held-out genomes, back from the mask CSV."""
    frame = pd.read_csv(path, dtype=str)
    column = f"resample_{index}"
    if column not in frame.columns:
        raise ValueError(f"{path} has no {column!r}; it has {[c for c in frame.columns if c.startswith('resample_')]}")
    fit = frame.loc[frame[column] == "fit", "Sample"].tolist()
    held = frame.loc[frame[column] == "heldout", "Sample"].tolist()
    unknown = set(frame[column]) - {"fit", "heldout"}
    if unknown:
        raise ValueError(f"{path} column {column!r} holds values that are neither fit nor heldout: {sorted(unknown)}")
    return fit, held


def build_parser() -> argparse.ArgumentParser:
    """CLI: draw the resamples of one split table's train genomes and write their masks."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-table", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drug", required=True)
    p.add_argument("--n-resamples", type=int, required=True)
    p.add_argument("--seed", type=int, default=0, help="Resample i is seeded seed + i.")
    p.add_argument("--keep-probability", type=float, default=0.5, help="How often a unit is kept, per draw.")
    p.add_argument("--unit-column", default="st_key", help="The split-table column one unit is one value of.")
    p.add_argument("--species", default=None)
    return p


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    _labels, train_ids, _validate, _holdout = load_splits(args.split_table, species=args.species)
    unit_of = unit_of_genome(load_split_annotation(args.split_table, args.unit_column, species=args.species),
                             train_ids)
    resamples = draw_resamples(unit_of, train_ids, n_resamples=args.n_resamples, seed=args.seed,
                               keep_probability=args.keep_probability)
    write_fit_id_lists(resamples, args.out_dir)
    manifest = write_masks(resamples, train_ids, unit_of, args.out_dir, args.drug, extra={
        "split_table": str(args.split_table), "split_table_md5": _md5(Path(args.split_table)),
        "unit_column": args.unit_column, "keep_probability": args.keep_probability,
        "seed": args.seed, "species": args.species, "git_sha": _git_sha(),
    })
    logger.info("drew %d resamples over %d units of %d train genomes; fit sets %d-%d",
                manifest["n_resamples"], manifest["n_units"], manifest["n_genomes"],
                manifest["fit_size"]["min"], manifest["fit_size"]["max"])


if __name__ == "__main__":  # pragma: no cover - the `-m` entry point
    from bacpredict.engine.segment_amr_lr import st_resampling

    st_resampling.main()
