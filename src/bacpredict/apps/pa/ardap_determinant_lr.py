r"""ARDaP's catalogue as two prediction arms on a deployed split table: its rule as published, and its hits one-hot.

PROJECT_STATE §3.9, step E. Both arms read the calls of record (``apps/pa/ardap_calls``) and are scored on the
genomes of one ``<drug>_split.csv``, read through :mod:`bacpredict.engine.splits.load_splits` and nothing else, so
they land on the same genomes the fine-tune is scored on (:mod:`bacpredict.apps.pa.compare_ardap_to_finetune`).

**A1 — the rule, nothing fitted.** ARDaP's call for the drug (R if any hit carries the drug's ``r`` tag, else I if
any carries ``i``, else S) and its Level (the summed tag weights, ``s`` tags negative). Scored by AUROC/AUPRC of the
Level, and sensitivity / specificity / balanced accuracy of the call with **I counted S** (David, 2026-12-01).
Train genomes are not used.

**A2 — the catalogue one-hot, fitted.** One feature per catalogue hit that carries an ``r``, ``i`` or ``s`` tag
for the drug (a SNP/indel, a gene loss or upregulation, or a ResFinder gene, one feature per gene), a genome with
none being an all-zero row. Natural-variation rows carry no tag and are not features. Fit on ``train`` and scored on
each held-out split by the shared primitive (:func:`bacpredict.engine.ref_catalogues.base.score_onehot_frame`, L2
logistic, C = 1), with tie-exact metrics — the CARD ceiling's estimator
(:mod:`bacpredict.engine.ref_catalogues.card_rgi_ceiling`) on ARDaP's determinants.

**Labels.** ``eucast``: the split table's ``ast_label`` (the labels of record). ``clsi``: the CLSI M100-Ed32 relabel
of the same tests (``scripts/build_pa_ast_labels_clsi.sh``): every genome keeps its split, takes its CLSI label, and
is dropped if it has none. A2 is refit on the CLSI labels; A1 does not change, only what it is scored against.

**Held-out splits scored:** ``holdout``, and ``holdout_st`` where the table has one.

Writes into ``<out-dir>/<labels>/``:

``ardap_arms_<drug>.csv``    one row per (arm, split): n, n_R, AUROC, AUPRC; A1 adds the call's sensitivity,
                             specificity, balanced accuracy; A2 adds n_features and n_train.
``ardap_scores_<drug>.csv``  one row per (arm, split, genome): ``arm, split, Sample, y_true, y_score`` (A1's score
                             is the Level; A2's the fitted probability), for the paired comparison.

Example (CSD3)::

    python -m bacpredict.apps.pa.ardap_determinant_lr \
        --ardap-dir $AMR/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9 \
        --split-dir $AMR/processed/cross_species_psaonly_v2/splits --labels eucast \
        --out-dir   $AMR/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9/arms_psaonly_v2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from bacpredict.apps.pa.ardap_calls_report import DRUGS, split_resfinder
from bacpredict.engine.ref_catalogues.base import score_onehot_frame
from bacpredict.engine.ref_catalogues.card_rgi_ceiling import TIE_DECIMALS, tie_exact_metrics
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits

logger = logging.getLogger(__name__)

HELDOUT = ("holdout", "holdout_st")
TAGGED = ("r", "i", "s")


def clsi_labels(clsi_dir: Path, drug: str) -> dict[str, int]:
    """``Sample -> 0/1`` from the CLSI build's ``label_provenance.csv`` for one drug (our naming); 0/1 means only."""
    p = pd.read_csv(clsi_dir / "label_provenance.csv", dtype={"Sample": str}, usecols=["Sample", "drug", "y"])
    p = p[(p["drug"] == drug) & p["y"].isin([0, 1])]
    return dict(zip(p["Sample"], p["y"].astype(int), strict=True))


def labelled_splits(split_table: Path, labels: str, clsi_dir: Path | None, drug: str
                    ) -> tuple[dict[str, int], dict[str, list[str]]]:
    """``(label_map, {split: ids})`` for train and each held-out split, under the chosen label set."""
    label_map, train, _validate, holdout = load_splits(split_table)
    ids = {"train": train, "holdout": holdout, "holdout_st": load_split_ids(split_table, "holdout_st")}
    if labels == "clsi":
        if clsi_dir is None:
            raise ValueError("--labels clsi needs --clsi-dir")
        clsi = clsi_labels(clsi_dir, drug)
        label_map = {s: clsi[s] for s in label_map if s in clsi}
        ids = {k: [s for s in v if s in label_map] for k, v in ids.items()}
    elif labels != "eucast":
        raise ValueError(f"unknown label set {labels!r}")
    return label_map, ids


def determinant_features(tags: pd.DataFrame, abbr: str) -> pd.DataFrame:
    """``Sample, feature`` for every hit tagged r/i/s for the drug; ResFinder genes one feature per gene."""
    t = split_resfinder(tags[(tags["drug"] == abbr) & tags["effect"].isin(TAGGED)])
    cat = t["source"].ne("resfinder")
    feat = np.where(cat, t["gene"].astype(str) + "|" + t["locus"].fillna("").astype(str) + "|"
                    + t["variant"].fillna("").astype(str), "resfinder|" + t["gene"].astype(str))
    return pd.DataFrame({"Sample": t["Sample"].to_numpy(), "feature": feat}).drop_duplicates()


def call_metrics(y: np.ndarray, call_r: np.ndarray) -> dict:
    """Sensitivity, specificity and balanced accuracy of a binary call (NaN where a class is absent)."""
    sens = float(call_r[y == 1].mean()) if (y == 1).any() else np.nan
    spec = float(1 - call_r[y == 0].mean()) if (y == 0).any() else np.nan
    return {"sensitivity": sens, "specificity": spec, "balanced_accuracy": (sens + spec) / 2,
            "n_call_R": int(call_r.sum())}


def score_drug(calls: pd.DataFrame, tags: pd.DataFrame, split_table: Path, drug: str, labels: str,
               clsi_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both arms for one drug → ``(arms, scores)`` (see the module docstring)."""
    abbr = DRUGS[drug]
    label_map, ids = labelled_splits(split_table, labels, clsi_dir, drug)
    c = calls[calls["drug"] == abbr].set_index("Sample")
    universe = list(label_map)
    if missing := [s for s in universe if s not in c.index]:
        raise ValueError(f"{drug}: {len(missing)} labelled genomes have no ARDaP call (e.g. {missing[:3]})")
    feats = determinant_features(tags, abbr)
    feats = feats[feats["Sample"].isin(set(universe))]
    oh = pd.crosstab(feats["Sample"], feats["feature"]).clip(upper=1).astype(np.int8).reindex(index=universe,
                                                                                               fill_value=0)
    arms, scores = [], []
    for split in HELDOUT:
        e = ids[split]
        if not e:
            continue
        y = np.array([label_map[s] for s in e], dtype=int)
        level = c.loc[e, "level"].to_numpy(dtype=float)
        two_class = 0 < y.sum() < len(y)
        arms.append({"arm": "A1_rule", "split": split, "n": len(e), "n_R": int(y.sum()),
                     "auroc": roc_auc_score(y, level) if two_class else np.nan,
                     "auprc": average_precision_score(y, level) if two_class else np.nan,
                     **call_metrics(y, c.loc[e, "status"].eq("R").to_numpy())})
        scores.append(pd.DataFrame({"arm": "A1_rule", "split": split, "Sample": e, "y_true": y, "y_score": level}))
        res = score_onehot_frame(oh, label_map, ids["train"], e, return_probs=True) if oh.shape[1] else None
        if res is None:
            arms.append({"arm": "A2_onehot", "split": split, "n": len(e), "n_R": int(y.sum()),
                         "n_features": oh.shape[1]})
            continue
        ev = list(res["eval_prob"])
        yv = np.array([label_map[s] for s in ev], dtype=int)
        p = np.round(np.array([res["eval_prob"][s] for s in ev], dtype=float), TIE_DECIMALS)
        auroc, auprc = tie_exact_metrics(yv, p)
        arms.append({"arm": "A2_onehot", "split": split, "n": len(ev), "n_R": int(yv.sum()), "auroc": auroc,
                     "auprc": auprc, "n_features": oh.shape[1], "n_train": res["n_train"]})
        scores.append(pd.DataFrame({"arm": "A2_onehot", "split": split, "Sample": ev, "y_true": yv, "y_score": p}))
    out = pd.DataFrame(arms).assign(drug=drug, labels=labels)
    return out, pd.concat(scores, ignore_index=True) if scores else pd.DataFrame()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ardap-dir", type=Path, required=True, help="holds ardap_calls.parquet, ardap_hit_tags.parquet")
    ap.add_argument("--split-dir", type=Path, required=True, help="<drug>_split.csv tables")
    ap.add_argument("--labels", choices=["eucast", "clsi"], default="eucast")
    ap.add_argument("--clsi-dir", type=Path, default=None, help="the CLSI M100-Ed32 label build (--labels clsi)")
    ap.add_argument("--drugs", nargs="+", default=list(DRUGS))
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    calls = pd.read_parquet(a.ardap_dir / "ardap_calls.parquet", columns=["Sample", "drug", "status", "level"])
    tags = pd.read_parquet(a.ardap_dir / "ardap_hit_tags.parquet")
    out = a.out_dir / a.labels
    out.mkdir(parents=True, exist_ok=True)
    allrows = []
    for drug in a.drugs:
        arms, scores = score_drug(calls, tags, a.split_dir / f"{drug}_split.csv", drug, a.labels, a.clsi_dir)
        arms.to_csv(out / f"ardap_arms_{drug}.csv", index=False)
        scores.to_csv(out / f"ardap_scores_{drug}.csv", index=False)
        allrows.append(arms)
    summary = pd.concat(allrows, ignore_index=True)
    summary.to_csv(out / "ardap_arms_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
