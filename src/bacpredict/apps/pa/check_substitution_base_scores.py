r"""Does a substitution run's unsubstituted score reproduce the model's own evaluation?

A substitution run's first number is the model's output *before* anything is replaced. It must
equal what that model already recorded for the same genome, or the run is not on the model it says
it is. That is not a theoretical worry: a run pointed at the wrong checkpoint completes, writes
plausible shifts, and the only thing that says so is this comparison (measured 2026-12-12 on a
10-genome smoke against the binary model instead of the censored-MIC arm: max |diff| 4.62).

For the arm the IG runs attributed, the reference is IG's own ``base_logit`` and the agreement is
exact. **For any other model there is no IG run**, so the reference is that model's own
``eval_scores.npz`` — ``sample_ids`` against ``score``, the raw scalar before the link.

⚠ **Those two references do not have the same resolution.** IG ran in fp32, as substitution does,
so the two agree bit for bit. A fine-tune evaluates in **bf16**, so its ``score`` is rounded to the
bf16 grid — 7 mantissa bits, a spacing of 0.0625 at a score near 8. A perfect fp32 recomputation
therefore differs from it by up to half that, and a tolerance of 0.01 would fail every genome. The
gate is **multiples of the bf16 ULP at each genome's own score**, which is scale-free, and the
report says what fraction of the reference values sit exactly on the bf16 grid so the reader can
see which regime they are in rather than take this docstring's word for it.

Nothing is derived from the shifts here. This asks one question: is it the right model?

Example
-------
::

    python -m bacpredict.apps.pa.check_substitution_base_scores \
        --runs results/substitution/psa/ciprofloxacin/nodes \
        --eval-scores .../models/censored_interval/ciprofloxacin/eval_scores.npz
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#: bf16 keeps 8 bits of significand (1 implicit + 7 stored), so its ULP is 2**(e - 7).
BF16_MANTISSA_BITS = 7

#: A genome may differ from a bf16 reference by half a ULP from rounding alone; 2 leaves room for
#: one further rounding without admitting a genuinely different model, whose gaps are O(1).
DEFAULT_MAX_ULP = 2.0


def bf16_ulp(value: float) -> float:
    """The spacing of the bf16 grid at ``value``.

    Parameters
    ----------
    value : float
        A model score.

    Returns
    -------
    float
        The distance to the next representable bf16 value. Subnormal and zero inputs return the
        spacing at 1.0 scaled down to the smallest normal exponent, which is a floor, not a lie:
        no real score sits there.
    """
    magnitude = abs(float(value))
    if magnitude == 0.0 or not math.isfinite(magnitude):
        return 2.0 ** (-126 - BF16_MANTISSA_BITS)
    exponent = math.floor(math.log2(magnitude))
    return 2.0 ** (max(exponent, -126) - BF16_MANTISSA_BITS)


def on_bf16_grid(values: np.ndarray) -> float:
    """What fraction of the reference values are exactly representable in bf16.

    This is how the report tells an fp32 reference from a bf16 one without being told.

    Parameters
    ----------
    values : numpy.ndarray
        The reference scores.

    Returns
    -------
    float
        The fraction, 0.0 when there is nothing to measure.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0
    as_f32 = finite.astype(np.float32)
    # bf16 is the top 16 bits of a float32, so a round trip through that truncation is exact
    # precisely for values already on the grid.
    bits = as_f32.view(np.uint32) & np.uint32(0xFFFF0000)
    return float(np.mean(bits.view(np.float32) == as_f32))


def load_reference(path: Path) -> pd.DataFrame:
    """``Sample -> score`` from a model's ``eval_scores.npz``.

    Parameters
    ----------
    path : pathlib.Path
        The npz written by the trainer's evaluation.

    Returns
    -------
    pandas.DataFrame
        Columns ``Sample`` and ``reference_score``.

    Raises
    ------
    ValueError
        If the file lacks ``sample_ids`` or ``score``.
    """
    data = np.load(path, allow_pickle=True)
    missing = [k for k in ("sample_ids", "score") if k not in data]
    if missing:
        raise ValueError(f"{path} has no {missing}; keys are {sorted(data.keys())}")
    return pd.DataFrame({"Sample": [str(s) for s in data["sample_ids"]],
                         "reference_score": np.asarray(data["score"], dtype=float)})


def compare(frame: pd.DataFrame, reference: pd.DataFrame) -> dict:
    """One run against the reference, in absolute terms and in bf16 ULPs.

    Parameters
    ----------
    frame : pandas.DataFrame
        A run's per-genome CSV; ``status``, ``Sample`` and ``base_score`` are read.
    reference : pandas.DataFrame
        From :func:`load_reference`.

    Returns
    -------
    dict
        ``n_compared``, ``max_abs_diff``, ``median_abs_diff``, ``max_ulp``, ``worst_sample``.
        ``n_compared`` is 0 when the two share no genome, which is itself a finding.
    """
    ok = frame[frame["status"] == "ok"].copy()
    ok["Sample"] = ok["Sample"].astype(str)
    merged = ok.merge(reference, on="Sample", how="inner")
    if merged.empty:
        return {"n_compared": 0, "max_abs_diff": None, "median_abs_diff": None,
                "max_ulp": None, "worst_sample": None}
    diff = (merged["base_score"] - merged["reference_score"]).abs()
    ulps = diff / merged["reference_score"].map(bf16_ulp)
    worst = int(ulps.idxmax())
    return {"n_compared": int(len(merged)),
            "max_abs_diff": float(diff.max()),
            "median_abs_diff": float(diff.median()),
            "max_ulp": float(ulps.max()),
            "worst_sample": str(merged.loc[worst, "Sample"])}


def build_parser() -> argparse.ArgumentParser:
    """The CLI.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True,
                        help="Directory of *_substitution.csv files.")
    parser.add_argument("--eval-scores", type=Path, required=True,
                        help="The model's own eval_scores.npz.")
    parser.add_argument("--max-ulp", type=float, default=DEFAULT_MAX_ULP,
                        help=f"Fail above this many bf16 ULPs (default {DEFAULT_MAX_ULP}).")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Compare every run in a directory against one model's evaluation.

    Parameters
    ----------
    argv : list of str or None
        Command line, or None for ``sys.argv``.

    Returns
    -------
    int
        0 when every run agrees within the tolerance, 1 otherwise.
    """
    args = build_parser().parse_args(argv)
    reference = load_reference(args.eval_scores)
    grid = on_bf16_grid(reference["reference_score"].to_numpy())
    print(f"reference: {args.eval_scores}\n"
          f"           {len(reference)} genomes, {grid:.1%} of scores exactly on the bf16 grid "
          f"({'bf16 evaluation' if grid > 0.9 else 'fp32 or mixed'})")

    paths = sorted(args.runs.glob("*_substitution.csv"))
    if not paths:
        print(f"no run output under {args.runs}")
        return 1

    rows, failed = [], False
    for path in paths:
        result = compare(pd.read_csv(path), reference)
        result["run"] = path.stem.replace("_substitution", "")
        rows.append(result)
        if result["n_compared"] == 0 or result["max_ulp"] > args.max_ulp:
            failed = True
    table = pd.DataFrame(rows)[["run", "n_compared", "median_abs_diff", "max_abs_diff",
                                "max_ulp", "worst_sample"]]
    print(table.to_string(index=False))
    print(f"\nVERDICT: {'PROBLEMS ABOVE' if failed else 'ALL RUNS MATCH THE MODEL'} "
          f"(tolerance {args.max_ulp} bf16 ULP)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
