r"""ARDaP's two arms against a fine-tune, genome for genome, overall and in named groups of genomes.

PROJECT_STATE §3.9, step E. Reads each arm's per-genome scores (``ardap_scores_<drug>.csv`` from
:mod:`bacpredict.apps.pa.ardap_determinant_lr`) and the fine-tune's own score files (``<models-dir>/<drug>/
eval_scores.npz`` for ``holdout``, ``eval_scores_holdout_st.npz`` for ``holdout_st``), pairs them on the shared
genomes, and reports both AUROCs, ``delta = ft − arm`` and a paired bootstrap CI (the same genome draws for both
scores; :func:`bacpredict.apps.pa.compare_card_ceiling_to_ft.paired_delta_ci`).

**The label is the arm file's**, so one fine-tune score file serves both label sets: under ``eucast`` it must equal
the fine-tune's own ``y_true`` on every shared genome (``labels_agree``); under ``clsi`` it differs by design and
the count is reported (``n_label_differs_from_ft``). AUROC needs no threshold, so a model trained on EUCAST labels
is read against CLSI labels without retraining — for the interval-censored MIC arm the score is a monotone function
of the predicted MIC, so its ranking is the same whichever breakpoint is applied.

**Groups** (each a subset of a split's paired genomes; a group with one class gets no AUROC):

- ``all`` — every paired genome.
- ``st:<st_key>`` — one named ST, kept as its own group as well as inside ``all`` (``--own-group-st``; default
  ST621, David 2026-12-01: it carries much of the CAZ and TZP false-R calls).
- ``stratum:<name>`` — genomes whose ST falls in a stratum of an ST→stratum table (``--st-strata``, columns
  ``st_key, stratum``; e.g. ``apps/pa/ardap_st_strata``'s clean / ardap_global / ardap_validation / unattributed).
  Genomes with no ST are ``stratum:untyped``.
- ``R_mech:<m>`` — the resistant genomes whose ARDaP call rests on mechanism *m* (acquired, chromosomal, mixed,
  none) **against every susceptible genome**: §0.4's mechanism stratification, read without a threshold. ``none``
  (resistant, no catalogue hit) is the cell where a fine-tune can show what the catalogue misses.

Genome STs come from the split table's own ``st_key`` column. One row per (drug, split, arm, group).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from bacpredict.apps.pa.ardap_calls_report import DRUGS
from bacpredict.apps.pa.compare_card_ceiling_to_ft import SCORE_FILES, paired_delta_ci

logger = logging.getLogger(__name__)


def ft_scores(models_dir: Path, drug: str, split: str) -> pd.DataFrame | None:
    """``Sample, y_ft, p_ft`` from a fine-tune's score file for one split, or None if it has none."""
    f = Path(models_dir) / drug / SCORE_FILES[split]
    if not f.exists():
        return None
    z = np.load(f)
    ft = pd.DataFrame({"Sample": z["sample_ids"].astype(str), "y_ft": z["y_true"].astype(int),
                       "p_ft": z["y_prob"].astype(float)})
    if not ft["Sample"].is_unique:
        raise ValueError(f"{f}: repeated sample_ids")
    return ft


def groups(m: pd.DataFrame, own_sts: list[str], strata: pd.Series | None) -> dict[str, np.ndarray]:
    """Boolean masks over the paired frame ``m`` (needs ``st_key``, ``y``, ``mechanism``)."""
    g = {"all": np.ones(len(m), dtype=bool)}
    for st in own_sts:
        g[f"st:{st}"] = m["st_key"].eq(st).to_numpy()
    if strata is not None:
        # an untyped genome (no st_key, or the `<species>:-` key) is untyped whatever the table calls that key
        untyped = m["st_key"].isna() | m["st_key"].astype(str).str.endswith(":-")
        s = m["st_key"].map(strata).fillna("untyped").mask(untyped, "untyped").to_numpy()
        for name in sorted(set(s)):
            g[f"stratum:{name}"] = s == name
    is_s = m["y"].eq(0).to_numpy()
    for mech in ("acquired", "chromosomal", "mixed", "none"):
        g[f"R_mech:{mech}"] = is_s | (m["y"].eq(1) & m["mechanism"].eq(mech)).to_numpy()
    return g


def compare_drug(arm_scores: pd.DataFrame, ft_by_split: dict[str, pd.DataFrame], st_key: pd.Series,
                 mechanism: pd.Series, labels: str, own_sts: list[str], strata: pd.Series | None,
                 n_boot: int = 1000) -> pd.DataFrame:
    """One row per (split, arm, group) for one drug."""
    out = []
    for (split, arm), a in arm_scores.groupby(["split", "arm"], sort=False):
        ft = ft_by_split.get(split)
        if ft is None:
            logger.warning("%s: no fine-tune scores for %s", arm, split)
            continue
        m = a.merge(ft, on="Sample", how="inner").rename(columns={"y_true": "y"})
        m["st_key"] = m["Sample"].map(st_key)
        m["mechanism"] = m["Sample"].map(mechanism)
        differs = int((m["y"] != m["y_ft"]).sum())
        base = {"split": split, "arm": arm, "labels": labels, "n_arm": len(a), "n_ft": len(ft),
                "n_shared": len(m), "arm_set_within_ft": set(a["Sample"]) <= set(ft["Sample"]),
                "sets_identical": set(a["Sample"]) == set(ft["Sample"]), "n_label_differs_from_ft": differs,
                "labels_agree": differs == 0}
        if labels == "eucast" and differs:
            logger.warning("%s %s: %d shared genomes carry a different EUCAST label from the fine-tune's", arm,
                           split, differs)
        for name, mask in groups(m, own_sts, strata).items():
            sub = m[mask]
            y = sub["y"].to_numpy()
            rec = base | {"group": name, "n": len(sub), "n_R": int(y.sum())}
            if 0 < y.sum() < len(y) and (labels != "eucast" or not differs):
                p_ft, p_arm = sub["p_ft"].to_numpy(), sub["y_score"].to_numpy()
                lo, hi, nv = paired_delta_ci(y, p_ft, p_arm, n_boot=n_boot)
                fa, aa = roc_auc_score(y, p_ft), roc_auc_score(y, p_arm)
                rec |= {"ft_auroc": fa, "arm_auroc": aa, "delta": fa - aa, "delta_lo": lo, "delta_hi": hi,
                        "n_boot_valid": nv}
            out.append(rec)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arms-dir", type=Path, required=True,
                    help="ardap_determinant_lr's <out-dir>/<labels>/ (ardap_scores_<drug>.csv)")
    ap.add_argument("--labels", choices=["eucast", "clsi"], required=True, help="the label set the arms were scored on")
    ap.add_argument("--models-dir", type=Path, required=True, help="<drug>/eval_scores*.npz of the fine-tune")
    ap.add_argument("--split-dir", type=Path, required=True, help="the <drug>_split.csv tables (for st_key)")
    ap.add_argument("--ardap-calls", type=Path, required=True, help="ardap_calls.parquet (the call's mechanism)")
    ap.add_argument("--st-strata", type=Path, default=None, help="TSV/CSV with st_key and stratum columns")
    ap.add_argument("--own-group-st", action="append", default=None, help="st_key kept as its own group; repeatable")
    ap.add_argument("--drugs", nargs="+", default=list(DRUGS))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    own = a.own_group_st or ["paeruginosa:621"]
    strata = None
    if a.st_strata is not None:
        s = pd.read_csv(a.st_strata, sep=None, engine="python", dtype=str)
        strata = s.drop_duplicates("st_key").set_index("st_key")["stratum"]
    calls = pd.read_parquet(a.ardap_calls, columns=["Sample", "drug", "mechanism"])
    frames = []
    for drug in a.drugs:
        st = pd.read_csv(a.split_dir / f"{drug}_split.csv", dtype=str, usecols=["Sample", "st_key"])
        mech = calls[calls["drug"] == DRUGS[drug]].set_index("Sample")["mechanism"]
        arm_scores = pd.read_csv(a.arms_dir / f"ardap_scores_{drug}.csv", dtype={"Sample": str})
        ft = {sp: f for sp in SCORE_FILES if (f := ft_scores(a.models_dir, drug, sp)) is not None}
        frames.append(compare_drug(arm_scores, ft, st.drop_duplicates("Sample").set_index("Sample")["st_key"],
                                   mech, a.labels, own, strata, a.n_boot).assign(drug=drug))
    df = pd.concat(frames, ignore_index=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    logger.info("wrote %d rows → %s", len(df), a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
