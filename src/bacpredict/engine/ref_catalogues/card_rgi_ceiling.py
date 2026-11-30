"""The CARD catalogue ceiling from RGI calls: per drug, a determinant one-hot fit on train, scored on the holdouts.

The organism-agnostic counterpart of :mod:`bacpredict.apps.kleb.card_determinant_lr`, for organisms with no
Kleborate: its determinants are RGI's calls (:mod:`bacpredict.engine.ref_catalogues.card_rgi`), and CARD's own
ontology decides which determinants belong to which drug. Scoring is the shared primitive
(:func:`bacpredict.engine.ref_catalogues.base.score_onehot_frame`) on the drug's deployed ``<drug>_split.csv``,
read through :mod:`bacpredict.engine.splits.load_splits` and nothing else: fit on ``train``, scored on ``holdout``,
and again on ``holdout_st`` (the held-out ST) where the table has one. So the ceiling lands on the genomes the
fine-tune is scored on.

**Determinants.** One feature per RGI call, at two grains:

=====================================  ===========================  =====================================
RGI model type                         ``family``                   ``allele``
=====================================  ===========================  =====================================
protein homolog (gene present)         ``AMR Gene Family``          ``Best_Hit_ARO`` (e.g. ``PDC-30``)
protein variant / overexpression,      ``<Best_Hit_ARO> (mut)``     ``<Best_Hit_ARO>:<SNP>``, one per
rRNA variant — only with a curated                                  curated SNP (e.g. ``…gyrA…:T83I``)
SNP in ``SNPs_in_Best_Hit_ARO``
=====================================  ===========================  =====================================

A variant-model hit without a curated SNP is not a determinant: the gene is intrinsic, and only its mutant confers
resistance.

**Which determinants belong to a drug** (:data:`DRUG_CARD_CLASSES`, :data:`DRUG_CARD_ANTIBIOTICS`): a determinant
counts for a drug if any of its calls lists one of the drug's CARD drug classes in ``Drug Class`` **or** names the
drug in ``Antibiotic``. Inclusive, as the Kp ceiling is: a ceiling should hold every plausible determinant and let the
regression weight them. The drug → class map is a pharmacological judgment and a review point.

**Rows written per drug and grain** (``<out>/<drug>/card_determinant_lr_<drug>_<grain>.csv``, the Kp schema that
:mod:`bacpredict.engine.ref_catalogues.build_ceiling_panel` reads, plus ``st_*`` and carrier columns):

- ``__ALL_CARD__`` — every determinant of the drug: **the ceiling**.
- ``__CARD_HOMOLOG_ONLY__`` — the drug's protein-homolog determinants alone: gene presence/absence.
- ``__CARD_VARIANT_ONLY__`` — the drug's curated-mutation determinants alone.
- ``__ALL_CARD_ANY_CLASS__`` — every determinant RGI called, whatever its drug: a sensitivity row. A determinant of
  another drug that predicts this one does so by co-carriage or lineage, not mechanism, so this row is not a ceiling.
- one row per determinant of the drug carried by at least ``min_carriers`` scored genomes.

The four aggregate rows' per-genome probabilities go to ``card_ceiling_scores_<drug>_<grain>.csv`` (``row, split,
Sample, y_true, y_prob``), so the ceiling can be compared with a fine-tune genome for genome.

The measured ceiling is a **lower bound** on the true one: a catalogue can under-call, never over-call. Beating it
is weaker evidence than it looks; failing to reach it is stronger.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from bacpredict.engine.ref_catalogues.base import score_onehot_frame
from bacpredict.engine.ref_catalogues.card_rgi import md5
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits

logger = logging.getLogger(__name__)

ALL_KEY = "__ALL_CARD__"
HOMOLOG_KEY = "__CARD_HOMOLOG_ONLY__"
VARIANT_KEY = "__CARD_VARIANT_ONLY__"
ANY_CLASS_KEY = "__ALL_CARD_ANY_CLASS__"
MIN_CARRIERS = 10
GRAINS = ("family", "allele")

# CARD drug classes (the ``Drug Class`` vocabulary of the ARO) per drug. REVIEW POINT: a pharmacological judgment.
DRUG_CARD_CLASSES: dict[str, tuple[str, ...]] = {
    "ciprofloxacin": ("fluoroquinolone antibiotic",),
    "levofloxacin": ("fluoroquinolone antibiotic",),
    "ceftazidime": ("cephalosporin",),
    "cefepime": ("cephalosporin",),
    "meropenem": ("carbapenem",),
    "imipenem": ("carbapenem",),
    "piperacillin-tazobactam": ("penicillin beta-lactam",),
    "aztreonam": ("monobactam",),
    "tobramycin": ("aminoglycoside antibiotic",),
    "amikacin": ("aminoglycoside antibiotic",),
}
# CARD antibiotic names (the ``Antibiotic`` column) per drug.
DRUG_CARD_ANTIBIOTICS: dict[str, tuple[str, ...]] = {
    "piperacillin-tazobactam": ("piperacillin", "piperacillin-tazobactam"),
    **{d: (d,) for d in DRUG_CARD_CLASSES if d != "piperacillin-tazobactam"},
}

_VARIANT_MODEL = r"variant|overexpression"


def _tokens(s: pd.Series) -> pd.Series:
    """``'a; b;c'`` → ``{'a', 'b', 'c'}`` (lower-case), per cell."""
    return s.fillna("").str.lower().str.split(";").map(lambda xs: {x.strip() for x in xs if x.strip()})


def determinant_table(calls: pd.DataFrame, grain: str) -> pd.DataFrame:
    """RGI calls → one row per (Sample, determinant) call, with the call's model type and ontology fields.

    Columns: ``Sample, feature, kind ('homolog'|'variant'), Model_type, Resistance Mechanism, AMR Gene Family,
    Drug Class, Antibiotic``. Variant-type calls without a curated SNP are dropped (see the module docstring).
    """
    if grain not in GRAINS:
        raise ValueError(f"grain must be one of {GRAINS}, not {grain!r}")
    is_variant = calls["Model_type"].str.contains(_VARIANT_MODEL, case=False, regex=True)
    snps = calls["SNPs_in_Best_Hit_ARO"].fillna("").str.strip()
    has_snp = snps.ne("") & snps.str.lower().ne("n/a")
    hom = calls[~is_variant].copy()
    var = calls[is_variant & has_snp].copy()
    hom["kind"], var["kind"] = "homolog", "variant"
    if grain == "family":
        hom["feature"] = hom["AMR Gene Family"]
        var["feature"] = var["Best_Hit_ARO"] + " (mut)"
    else:
        hom["feature"] = hom["Best_Hit_ARO"]
        var["snp"] = var["SNPs_in_Best_Hit_ARO"].str.split(",")
        var = var.explode("snp")
        var["feature"] = var["Best_Hit_ARO"] + ":" + var["snp"].str.strip()
    keep = ["Sample", "feature", "kind", "Model_type", "Resistance Mechanism", "AMR Gene Family", "Drug Class",
            "Antibiotic"]
    return pd.concat([hom[keep], var[keep]], ignore_index=True)


def feature_meta(det: pd.DataFrame) -> pd.DataFrame:
    """Per determinant: its kind, the modal ontology fields, and the union of its drug classes and antibiotics."""
    def modal(s: pd.Series) -> str:
        return s.value_counts().index[0] if len(s) else ""
    g = det.groupby("feature", sort=True)
    meta = g.agg(**{c: (c, modal) for c in ("kind", "Model_type", "Resistance Mechanism", "AMR Gene Family")})
    meta["drug_classes"] = g["Drug Class"].agg(lambda s: set().union(*_tokens(s)))
    meta["antibiotics"] = g["Antibiotic"].agg(lambda s: set().union(*_tokens(s)))
    return meta


def features_for_drug(meta: pd.DataFrame, drug: str) -> list[str]:
    """The determinants that belong to ``drug``: a CARD drug class or antibiotic of the drug's, in any call."""
    if drug not in DRUG_CARD_CLASSES:
        raise KeyError(f"{drug!r} has no CARD drug-class mapping; add it to DRUG_CARD_CLASSES")
    classes, abx = set(DRUG_CARD_CLASSES[drug]), set(DRUG_CARD_ANTIBIOTICS[drug])
    hit = meta["drug_classes"].map(lambda s: bool(s & classes)) | meta["antibiotics"].map(lambda s: bool(s & abx))
    return sorted(meta.index[hit])


def onehot(det: pd.DataFrame, universe: list[str]) -> pd.DataFrame:
    """0/1 frame, rows = ``universe`` (genomes with no call are all-zero rows), columns = every determinant."""
    d = det[det["Sample"].isin(set(universe))]
    oh = pd.crosstab(d["Sample"], d["feature"]).clip(upper=1).astype(np.int8)
    return oh.reindex(index=universe, fill_value=0)


TIE_DECIMALS = 12


def tie_exact_metrics(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """AUROC and AUPRC with probabilities rounded to :data:`TIE_DECIMALS`, so equal evidence is an exact tie.

    A one-hot fit gives every genome with the same determinant profile the same probability in exact arithmetic,
    but not always in floating point: on CSD3 (OpenBLAS, SkylakeX kernels) identical rows came back one ULP apart
    (gap 5.6e-17), and AUROC then ordered those genomes arbitrarily instead of tying them — up to 0.0046 AUROC in 10
    of 160 PsA cells. Rounding far below any real difference between profiles restores the ties. NaN for a
    single-class set.
    """
    p = np.round(np.asarray(p, dtype=float), TIE_DECIMALS)
    y = np.asarray(y, dtype=int)
    if not 0 < y.sum() < len(y):
        return float("nan"), float("nan")
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def _score_both(frame: pd.DataFrame, label_map: dict, train: list, holdout: list, st: list,
                probs: list | None = None, row: str = "") -> dict:
    """Held-out and held-out-ST AUROC/AUPRC of one one-hot frame (fit on ``train`` in both).

    The fit is the shared primitive's (:func:`score_onehot_frame`); the metrics are recomputed tie-exact from its
    per-genome probabilities (:func:`tie_exact_metrics`). With ``probs`` (a list), appends one
    ``{row, split, Sample, y_true, y_prob}`` record per scored genome, ``y_prob`` rounded as scored.
    """
    out = {"mut_auroc_sd": 0.0, "mut_auprc_sd": 0.0}
    for split, ids, pre in (("holdout", holdout, "mut"), ("holdout_st", st, "st")):
        res = score_onehot_frame(frame, label_map, train, ids, return_probs=True) if ids else None
        e = list(res["eval_prob"]) if res else []
        y = np.array([label_map[s] for s in e], dtype=int)
        p = np.round(np.array([res["eval_prob"][s] for s in e], dtype=float), TIE_DECIMALS) if res else np.array([])
        auroc, auprc = tie_exact_metrics(y, p) if res else (float("nan"), float("nan"))
        out |= {f"{pre}_auroc": auroc, f"{pre}_auprc": auprc}
        if split == "holdout":
            out |= {"n_eval": len(e), "n_train": res["n_train"] if res else 0}
        else:
            out["n_eval_st"] = len(e)
        if probs is not None:
            probs.extend({"row": row, "split": split, "Sample": s, "y_true": int(t), "y_prob": float(q)}
                         for s, t, q in zip(e, y, p, strict=True))
    return out


def score_drug(det: pd.DataFrame, meta: pd.DataFrame, genomes: set[str], split_table: Path, drug: str, *,
               min_carriers: int = MIN_CARRIERS, probs: list | None = None) -> pd.DataFrame | None:
    """Every row of the module docstring for one drug and grain.

    With ``probs`` (a list), the aggregate rows' per-genome holdout probabilities are appended to it.
    """
    label_map, train, _validate, holdout = load_splits(split_table)
    st = load_split_ids(split_table, "holdout_st")
    universe = list(label_map)
    missing = [s for s in universe if s not in genomes]
    if missing:
        raise ValueError(f"{drug}: {len(missing)} labelled genomes of {split_table.name} have no RGI run "
                         f"(e.g. {missing[:3]}); absence from the calls is not absence of determinants")
    oh = onehot(det, universe)
    drug_feats = [f for f in features_for_drug(meta, drug) if f in oh.columns]
    if not drug_feats:
        logger.warning("%s: no CARD determinant of the drug is called in any labelled genome", drug)
        return None
    kinds = meta["kind"]
    scored = [s for s in universe if s in set(train) | set(holdout) | set(st)]
    y = pd.Series(label_map)

    def carriers(cols: list[str]) -> dict:
        has = oh.loc[scored, cols].to_numpy().sum(axis=1) > 0
        lab = y.loc[scored].to_numpy()
        return {"n_genomes_with_determinant": int(has.sum()), "n_carriers_R": int((has & (lab == 1)).sum()),
                "n_carriers_S": int((has & (lab == 0)).sum())}

    groups = {
        ALL_KEY: drug_feats,
        HOMOLOG_KEY: [f for f in drug_feats if kinds[f] == "homolog"],
        VARIANT_KEY: [f for f in drug_feats if kinds[f] == "variant"],
        ANY_CLASS_KEY: list(oh.columns),
    }
    rows = []
    for key, cols in groups.items():
        if not cols:
            continue
        rows.append({"gene_name": key, "category": "aggregate", "n_determinants": len(cols), **carriers(cols),
                     **_score_both(oh[cols], label_map, train, holdout, st, probs, key)})
    for f in drug_feats:
        c = carriers([f])
        if c["n_genomes_with_determinant"] < min_carriers:
            continue
        m = meta.loc[f]
        rows.append({"gene_name": f, "category": m["kind"], "model_type": m["Model_type"],
                     "resistance_mechanism": m["Resistance Mechanism"], "amr_gene_family": m["AMR Gene Family"],
                     "drug_classes": "; ".join(sorted(m["drug_classes"])), "n_determinants": 1, **c,
                     **_score_both(oh[[f]], label_map, train, holdout, st)})
    out = pd.DataFrame(rows)
    agg = out[out["category"] == "aggregate"]
    bars = out[out["category"] != "aggregate"].sort_values("mut_auroc", ascending=False)
    return pd.concat([agg, bars], ignore_index=True)


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(calls_dir: Path, splits_dir: Path, out_dir: Path, drugs: list[str] | None, grains: list[str],
        min_carriers: int = MIN_CARRIERS) -> pd.DataFrame:
    """Score every (drug, grain); write the per-drug CSVs, ``card_ceiling_summary.csv`` and ``manifest.json``."""
    calls = pd.read_parquet(Path(calls_dir) / "rgi_calls.parquet")
    genomes = set(pd.read_csv(Path(calls_dir) / "rgi_genomes.csv", dtype={"Sample": str})["Sample"])
    drugs = drugs or sorted(d for d in DRUG_CARD_CLASSES if (Path(splits_dir) / f"{d}_split.csv").exists())
    out_dir = Path(out_dir)
    summary, tables = [], {}
    for grain in grains:
        det = determinant_table(calls, grain)
        meta = feature_meta(det)
        for drug in drugs:
            table = Path(splits_dir) / f"{drug}_split.csv"
            tables[drug] = table
            probs: list = []
            df = score_drug(det, meta, genomes, table, drug, min_carriers=min_carriers, probs=probs)
            if df is None:
                continue
            (out_dir / drug).mkdir(parents=True, exist_ok=True)
            df.to_csv(out_dir / drug / f"card_determinant_lr_{drug}_{grain}.csv", index=False)
            pd.DataFrame(probs).to_csv(out_dir / drug / f"card_ceiling_scores_{drug}_{grain}.csv", index=False)
            for r in df[df["category"] == "aggregate"].itertuples(index=False):
                summary.append({"drug": drug, "grain": grain, "row": r.gene_name, "holdout_auroc": r.mut_auroc,
                                "holdout_auprc": r.mut_auprc, "n_holdout": r.n_eval, "st_auroc": r.st_auroc,
                                "st_auprc": r.st_auprc, "n_holdout_st": r.n_eval_st, "n_train": r.n_train,
                                "n_determinants": r.n_determinants, "n_carriers": r.n_genomes_with_determinant})
            ceil = df[df["gene_name"] == ALL_KEY].iloc[0]
            logger.info("%s (%s): ceiling %.4f (n=%d), ST %.4f (n=%d), %d determinants", drug, grain,
                        ceil["mut_auroc"], ceil["n_eval"], ceil["st_auroc"], ceil["n_eval_st"], ceil["n_determinants"])
    summ = pd.DataFrame(summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out_dir / "card_ceiling_summary.csv", index=False)
    rgi_manifest = json.loads((Path(calls_dir) / "manifest.json").read_text())
    manifest = {
        "estimator": "deployment_holdout (score_onehot_frame: fit on train, scored on holdout / holdout_st)",
        "rgi_calls": str(Path(calls_dir) / "rgi_calls.parquet"), "rgi_calls_md5": md5(Path(calls_dir) / "rgi_calls.parquet"),
        "card_version": rgi_manifest.get("card_version"), "rgi_version": rgi_manifest.get("rgi_version"),
        "rgi_flags": rgi_manifest.get("flags"),
        "split_tables": {d: {"path": str(p), "md5": md5(p)} for d, p in tables.items()},
        "drug_card_classes": DRUG_CARD_CLASSES, "drug_card_antibiotics": DRUG_CARD_ANTIBIOTICS,
        "min_carriers": min_carriers, "grains": grains, "git_sha": _git_sha(),
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return summ


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calls-dir", type=Path, required=True,
                   help="card_rgi collate output: rgi_calls.parquet, rgi_genomes.csv, manifest.json")
    p.add_argument("--splits-dir", type=Path, required=True, help="dir of deployed <drug>_split.csv tables")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drugs", nargs="+", default=None, help="default: every mapped drug with a split table")
    p.add_argument("--grains", nargs="+", default=list(GRAINS), choices=GRAINS)
    p.add_argument("--min-carriers", type=int, default=MIN_CARRIERS)
    a = p.parse_args(argv)
    run(a.calls_dir, a.splits_dir, a.out_dir, a.drugs, a.grains, a.min_carriers)


if __name__ == "__main__":
    main()
