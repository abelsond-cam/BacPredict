r"""P4: how far the pseudogene-inclusive store moves the rung-2 PsA fine-tunes, genome by genome.

PROJECT_STATE §3.9. Reads three score sets per (drug, split):

- the **recorded** scores the trainer wrote (``<recorded>/<drug>/eval_scores.npz`` for ``holdout``,
  ``eval_scores_holdout_st.npz`` for ``holdout_st``; probabilities only);
- the **re-score on the store without pseudogenes** (``<rescore-dir>/without_pseudogenes/<split>/<drug>_<split>_scores.npz``,
  ``engine/finetune/score_split``: logits kept);
- the **re-score on the store with pseudogenes** (``…/with_pseudogenes/…``), same code, same SHA.

The two re-scores differ only in the store, so ``Δlogit = with − without`` is the store's effect. The re-score without
pseudogenes is checked against the recorded probabilities (``max_abs_dprob_vs_recorded``), which is what licenses it as
their stand-in. Genomes are also split by the protein-store comparison: ``x_differs`` marks the genomes whose old
proteins differ from the new store's by ambiguity codes as well as pseudogene rows (``subseq_ok`` false), and
``n_pseudo`` is how many rows the new store adds.

Writes ``store_effect.csv`` (one row per drug × split × stratum: n, AUROC recorded / without / with, the Δlogit
distribution, how many genomes cross p = 0.5, and the Spearman correlation of |Δlogit| with ``n_pseudo``) and
``per_genome.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

RECORDED = {"holdout": "eval_scores.npz", "holdout_st": "eval_scores_holdout_st.npz"}


def _npz(path: Path, logits: bool) -> pd.DataFrame:
    z = np.load(path)
    d = {"Sample": z["sample_ids"].astype(str), "y": z["y_true"].astype(int), "p": z["y_prob"].astype(float)}
    if logits:
        d["logit"] = z["score"].astype(float)
    out = pd.DataFrame(d)
    if not out["Sample"].is_unique:
        raise ValueError(f"{path}: repeated sample_ids")
    return out


def per_genome(recorded: Path, rescore: Path, drug: str, split: str) -> pd.DataFrame | None:
    """One row per genome: label, recorded p, and both re-scores' p and logit. None if any file is missing."""
    paths = (recorded / drug / RECORDED[split], rescore / "without_pseudogenes" / split / f"{drug}_{split}_scores.npz",
             rescore / "with_pseudogenes" / split / f"{drug}_{split}_scores.npz")
    if not all(p.exists() for p in paths):
        return None
    rec, old, new = _npz(paths[0], False), _npz(paths[1], True), _npz(paths[2], True)
    if not (set(rec["Sample"]) == set(old["Sample"]) == set(new["Sample"])):
        raise ValueError(f"{drug} {split}: the three score sets cover different genomes")
    m = rec.rename(columns={"p": "p_recorded"}).merge(
        old.rename(columns={"p": "p_without", "logit": "logit_without", "y": "y_without"}), on="Sample").merge(
        new.rename(columns={"p": "p_with", "logit": "logit_with", "y": "y_with"}), on="Sample")
    if not ((m["y"] == m["y_without"]) & (m["y"] == m["y_with"])).all():
        raise ValueError(f"{drug} {split}: the three score sets disagree on labels")
    m["dlogit"] = m["logit_with"] - m["logit_without"]
    return m.drop(columns=["y_without", "y_with"]).assign(drug=drug, split=split)


def _auroc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def summarise(m: pd.DataFrame) -> dict:
    """The store effect over one set of genomes."""
    y, d = m["y"].to_numpy(), m["dlogit"].to_numpy()
    cross = (m["p_without"] >= 0.5) != (m["p_with"] >= 0.5)
    rho = spearmanr(np.abs(d), m["n_pseudo"]).statistic if len(m) > 2 and m["n_pseudo"].nunique() > 1 else np.nan
    return {"n": len(m), "n_R": int(y.sum()), "auroc_recorded": _auroc(y, m["p_recorded"].to_numpy()),
            "auroc_without": _auroc(y, m["p_without"].to_numpy()), "auroc_with": _auroc(y, m["p_with"].to_numpy()),
            "max_abs_dprob_vs_recorded": float(np.abs(m["p_without"] - m["p_recorded"]).max()),
            "dlogit_median": float(np.median(d)), "abs_dlogit_median": float(np.median(np.abs(d))),
            "abs_dlogit_p95": float(np.quantile(np.abs(d), 0.95)), "abs_dlogit_max": float(np.abs(d).max()),
            "n_cross_p05": int(cross.sum()), "spearman_absdlogit_npseudo": float(rho)}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--recorded", type=Path, required=True, help="the rung-2 models dir (<drug>/eval_scores*.npz)")
    ap.add_argument("--rescore-dir", type=Path, required=True)
    ap.add_argument("--protein-store-comparison", type=Path, required=True)
    ap.add_argument("--drugs", nargs="+", default=["amikacin", "tobramycin", "ciprofloxacin", "meropenem", "imipenem",
                                                   "piperacillin-tazobactam", "ceftazidime", "cefepime"])
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    psc = pd.read_csv(a.protein_store_comparison, dtype={"Sample": str})
    psc = psc.assign(x_differs=~psc["subseq_ok"].astype(bool))[["Sample", "n_pseudo", "x_differs"]]
    frames, missing = [], []
    for drug in a.drugs:
        for split in RECORDED:
            m = per_genome(a.recorded, a.rescore_dir, drug, split)
            if m is None:
                missing.append(f"{drug}/{split}")
                continue
            m = m.merge(psc, on="Sample", how="left")
            if m["n_pseudo"].isna().any():
                raise ValueError(f"{drug} {split}: genomes absent from the protein-store comparison")
            frames.append(m)
    if missing:
        print(f"not yet scored: {', '.join(missing)}", file=sys.stderr)
    if not frames:
        return 1
    g = pd.concat(frames, ignore_index=True)
    rows = []
    for (drug, split), m in g.groupby(["drug", "split"], sort=False):
        for stratum, s in (("all", m), ("x_differs", m[m["x_differs"]]), ("pseudogene_rows_only", m[~m["x_differs"]])):
            if len(s):
                rows.append({"drug": drug, "split": split, "stratum": stratum, **summarise(s)})
    out = pd.DataFrame(rows)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out_dir / "store_effect.csv", index=False)
    g.to_csv(a.out_dir / "per_genome.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(out.to_string(index=False))
    return 0 if not missing else 3


if __name__ == "__main__":
    sys.exit(main())
