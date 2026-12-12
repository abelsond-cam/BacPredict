r"""How often a held-out genome's nearest training genome has the same R/S call, under eight genome measures.

For each held-out genome with a call, find the nearest called **train** genome under the measure and ask whether
its call is the same. Concordance is the share of held-out genomes for which it is. When several train genomes
tie for nearest, the genome scores the share of them that carry its call (the rule of
:mod:`holdout_lookup_baseline`). ``validate`` is not used.

The arms (a–f David 2026-12-11, g–h 2026-12-12):

====  =============  ==================================================================================
arm   source         distance
====  =============  ==================================================================================
a     sketchlib      core and accessory combined: each divided by its largest value over the cohort's
                     pairs, then the straight-line distance (PopPUNK's scaling of the two axes)
b     sketchlib      accessory distance
c     sketchlib      core distance
d     bacformer      1 − cosine of the mean embedding over all genes
e     bacformer      1 − cosine of the mean over genes in families carried by ≤ 99 % of genomes
f     bacformer      1 − cosine of the mean over genes in families carried by > 99 % of genomes
g     bacformer_p95  the same as e, at the 95 % cut: families carried by < 95 % of genomes
h     bacformer_p95  the same as f, at the 95 % cut: families carried by ≥ 95 % of genomes
====  =============  ==================================================================================

An arm's source names where its distances come from: ``sketchlib`` a
:mod:`bacpredict.engine.genomes.sketch_assemblies` ``.npz``, and each ``bacformer*`` key a directory of
genome means from Nuna's ``population_bias.penetrance_genome_means``. The penetrance cut is a property of that
directory, not of this module, so the two cuts are two directories and ``--means-dir`` is given once per cut
as ``KEY=PATH`` (a bare path is the ``bacformer`` key). Each directory's ``summary.json`` records its own cut.

Calls and splits come from :func:`load_splits` and nowhere else. A genome a source has no vector or sketch for
is dropped from that arm, and counted.

Example
-------
::

    python -m bacpredict.engine.splits.nearest_neighbour_call_concordance \
        --split-table $SPLITS/meropenem_split.csv --species paeruginosa \
        --sketch-npz $OUT/sketchlib/sketchlib_dists.npz \
        --means-dir bacformer=$OUT/bacformer_means --means-dir bacformer_p95=$OUT/bacformer_means_p95 \
        --out concordance.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.splits.load_splits import load_splits

#: The source key a bare ``--means-dir`` path is given.
DEFAULT_MEANS_KEY = "bacformer"

#: arm -> (source key, measure within the source)
ARMS = {
    "a": ("sketchlib", "core_accessory"),
    "b": ("sketchlib", "accessory"),
    "c": ("sketchlib", "core"),
    "d": ("bacformer", "all"),
    "e": ("bacformer", "accessory"),
    "f": ("bacformer", "core"),
    "g": ("bacformer_p95", "accessory"),
    "h": ("bacformer_p95", "core"),
}

#: Two distances closer than this are a tie. Identical genomes give cosine distances of ~1e-16, not 0.
TIE_ATOL = 1e-9


def cohort_samples(split_dir: str | Path, species: str | None = None) -> list[str]:
    """Every genome with a clean call in any ``<drug>_split.csv`` under ``split_dir``, sorted."""
    tables = sorted(Path(split_dir).glob("*_split.csv"))
    if not tables:
        raise FileNotFoundError(f"no *_split.csv under {split_dir}")
    out: set[str] = set()
    for t in tables:
        out |= set(load_splits(t, species=species)[0])
    return sorted(out)


class SketchDistances:
    """Square core / accessory / combined distances over the samples of a ``sketchlib_dists.npz``."""

    def __init__(self, npz: str | Path) -> None:
        from scipy.spatial.distance import squareform

        z = np.load(npz)
        self.samples = [str(s) for s in z["samples"]]
        core, acc = z["core"].astype(np.float64), z["accessory"].astype(np.float64)
        self.max_core, self.max_accessory = float(core.max()), float(acc.max())
        self._square = {"core": squareform(core), "accessory": squareform(acc)}
        self._pos = {s: i for i, s in enumerate(self.samples)}

    def distance(self, measure: str, rows: list[str], cols: list[str]) -> np.ndarray:
        """``[len(rows), len(cols)]`` distances under ``core``, ``accessory`` or ``core_accessory``."""
        r = np.array([self._pos[s] for s in rows])
        c = np.array([self._pos[s] for s in cols])
        if measure == "core_accessory":
            core = self._square["core"][np.ix_(r, c)] / self.max_core
            acc = self._square["accessory"][np.ix_(r, c)] / self.max_accessory
            return np.sqrt(core**2 + acc**2)
        return self._square[measure][np.ix_(r, c)]


class BacformerMeans:
    """Unit genome-mean vectors written by Nuna's ``penetrance_genome_means``; distance = 1 − cosine."""

    def __init__(self, means_dir: str | Path, rep: str = "bacformer") -> None:
        self.dir, self.rep = Path(means_dir), rep
        self.samples = pd.read_parquet(self.dir / "genomes.parquet")["sample_id"].astype(str).tolist()
        self._pos = {s: i for i, s in enumerate(self.samples)}
        self._v: dict[str, np.ndarray] = {}

    def vectors(self, measure: str) -> np.ndarray:
        """The ``[n, D]`` unit vectors of ``all``, ``accessory`` or ``core``, in ``self.samples`` order."""
        if measure not in self._v:
            self._v[measure] = np.load(self.dir / f"{self.rep}_mean_{measure}.npy").astype(np.float64)
        return self._v[measure]

    def distance(self, measure: str, rows: list[str], cols: list[str]) -> np.ndarray:
        """``[len(rows), len(cols)]`` of 1 − cosine under ``measure``."""
        V = self.vectors(measure)
        r = np.array([self._pos[s] for s in rows])
        c = np.array([self._pos[s] for s in cols])
        return 1.0 - V[r] @ V[c].T


def parse_means_dirs(values: list[str] | str | Path | None) -> dict[str, Path]:
    """``KEY=PATH`` strings (or one bare path, under :data:`DEFAULT_MEANS_KEY`) → ``{key: path}``."""
    if values is None:
        return {}
    if isinstance(values, (str, Path)):
        values = [str(values)]
    out: dict[str, Path] = {}
    for v in values:
        key, sep, path = str(v).partition("=")
        if not sep:
            key, path = DEFAULT_MEANS_KEY, str(v)
        if key in out:
            raise ValueError(f"--means-dir {key} given twice")
        out[key] = Path(path)
    return out


def load_sources(sketch_npz: str | Path | None, means_dirs: dict[str, Path] | str | Path | None) -> dict:
    """``{"sketchlib": SketchDistances, <means key>: BacformerMeans, …}`` for the inputs given.

    ``means_dirs`` is a ``{key: dir}`` mapping, or one bare path under :data:`DEFAULT_MEANS_KEY`.
    """
    out: dict = {}
    if sketch_npz is not None:
        out["sketchlib"] = SketchDistances(sketch_npz)
    if not isinstance(means_dirs, dict):
        means_dirs = parse_means_dirs(means_dirs)
    for key, d in means_dirs.items():
        out[key] = BacformerMeans(d)
    return out


def nearest_set_scores(D: np.ndarray, call_query: np.ndarray, call_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per query row: the share of its nearest reference genomes (all ties) carrying its call, and how many tied."""
    dmin = D.min(axis=1, keepdims=True)
    tied = D <= dmin + TIE_ATOL
    same = call_ref[None, :] == call_query[:, None]
    n_tied = tied.sum(axis=1)
    return (tied & same).sum(axis=1) / n_tied, n_tied


def concordance_table(split_table: str | Path, species: str | None, sources: dict, arms=tuple(ARMS)) -> pd.DataFrame:
    """One row per arm: n, concordance overall and among R and S held-out genomes, chance, tie sizes."""
    label_map, train_ids, _validate, holdout_ids = load_splits(split_table, species=species)
    rows = []
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"no arm {arm!r}; the arms are {', '.join(ARMS)}")
        source, measure = ARMS[arm]
        if source not in sources:
            raise ValueError(f"arm {arm} needs the {source!r} source, which was not given")
        src = sources[source]
        have = set(src.samples)
        train = [s for s in train_ids if s in have]
        hold = [s for s in holdout_ids if s in have]
        y_train = np.array([label_map[s] for s in train])
        y_hold = np.array([label_map[s] for s in hold])
        score, n_tied = nearest_set_scores(src.distance(measure, hold, train), y_hold, y_train)
        p_train, p_hold = y_train.mean(), y_hold.mean()
        rows.append(
            {
                "arm": arm,
                "source": source,
                "measure": measure,
                "n_holdout": len(hold),
                "n_train": len(train),
                "n_holdout_dropped": len(holdout_ids) - len(hold),
                "n_train_dropped": len(train_ids) - len(train),
                "concordance": score.mean(),
                "concordance_R": score[y_hold == 1].mean(),
                "concordance_S": score[y_hold == 0].mean(),
                "chance": p_train * p_hold + (1 - p_train) * (1 - p_hold),
                "share_R_holdout": p_hold,
                "share_R_train": p_train,
                "nearest_set_mean": n_tied.mean(),
                "nearest_set_max": int(n_tied.max()),
                "share_with_tie": float((n_tied > 1).mean()),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Write the concordance table for one drug's split table."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split-table", required=True, type=Path)
    ap.add_argument("--species", default=None)
    ap.add_argument("--sketch-npz", type=Path, default=None)
    ap.add_argument(
        "--means-dir",
        action="append",
        default=None,
        metavar="KEY=PATH",
        help=f"a genome-means dir, once per penetrance cut; a bare path is {DEFAULT_MEANS_KEY!r}",
    )
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    sources = load_sources(args.sketch_npz, parse_means_dirs(args.means_dir))
    table = concordance_table(args.split_table, args.species, sources, args.arms.split(","))
    table.insert(0, "split_table", str(args.split_table))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(table.drop(columns="split_table").round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
