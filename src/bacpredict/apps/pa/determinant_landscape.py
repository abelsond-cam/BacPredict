"""The *P. aeruginosa* determinant landscape: what a catalogue calls in this cohort, by lineage and by drug.

Descriptive. Nothing here is fitted and nothing is held out — this is the cohort-level picture the catalogue
ceiling (:mod:`bacpredict.engine.ref_catalogues.card_rgi_ceiling`) is a *model* of, and the thing an
attribution result has to be compared against. The write-up that reads these tables is
``apps/pa/RESISTANCE_DETERMINANTS.md``; status and headline AUROCs live in ``PROJECT_STATE.md``.

**Catalogue-agnostic by construction.** Everything below takes one long frame

``Sample | feature | kind | drug_classes``

where ``kind`` is ``acquired`` (a gene the genome either has or lacks) or ``mutation`` (a curated allele of a
gene every genome has), and ``drug_classes`` is a ``;``-separated set of CARD drug-class tokens. CARD/RGI is
the first provider (:func:`card_determinants`); ARDaP is intended to be the second, so that the same tables
can be built for both and compared row for row.

**Why the background cut exists.** A determinant carried by nearly every genome in the species cannot
separate resistant from susceptible, whatever the ontology says it confers. In this cohort that is not a
corner case: CARD's PsA mutation calls are dominated by near-fixed polymorphisms, so the "mutation" channel
reads as informative until the near-fixed ones are set aside. :func:`explained_fraction` therefore reports
the same quantity at several prevalence cuts rather than picking one, so the sensitivity is visible in the
artifact instead of hidden in a constant.

Outputs (one directory, one ``manifest.json``):

====================================  ==================================================================
``cohort_by_st.csv``                  genomes per ST, and the ST's share of the cohort
``resistance_by_st.csv``              per ST × drug: labelled, resistant, % resistant
``determinant_prevalence_by_st.csv``  per determinant × ST: % of that ST's genomes carrying it
``allele_by_st.csv``                  the dominant allele of an intrinsic family per ST (a lineage barcode)
``explained_fraction.csv``            per drug × cut: % of R and of S genomes carrying any determinant
``catalogue_coverage.csv``            per locus: models in the catalogue vs calls actually emitted
====================================  ==================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from bacpredict.engine.ref_catalogues.card_rgi import md5

logger = logging.getLogger(__name__)

# The ten-drug panel (PROJECT_STATE §6, 2026-11-18) and the CARD drug class each is read through. Shared with
# card_rgi_ceiling.DRUG_CARD_CLASSES — kept as one class per drug here because this module reports per class.
DRUG_CLASS = {
    "amikacin": "aminoglycoside antibiotic", "tobramycin": "aminoglycoside antibiotic",
    "ciprofloxacin": "fluoroquinolone antibiotic", "levofloxacin": "fluoroquinolone antibiotic",
    "ceftazidime": "cephalosporin", "cefepime": "cephalosporin",
    "piperacillin-tazobactam": "penicillin beta-lactam", "aztreonam": "monobactam",
    "meropenem": "carbapenem", "imipenem": "carbapenem",
}
# Prevalence cuts for explained_fraction: 1.0 keeps everything, the others drop determinants at or above the cut.
CUTS = (1.0, 0.85, 0.50)
MIN_ST = 150          # an ST with at least this many genomes is reported in its own right
OTHER = "other"       # every smaller ST, pooled
UNTYPED = "-"         # genome_qc's value for a genome MLST could not type
# Intrinsic families whose allele is worth reporting per ST: present in ~every genome, so the allele identity
# — not the presence — is what varies, and it varies with lineage.
BARCODE_FAMILIES = ("PDC beta-lactamase", "OXA-50-like beta-lactamase")
_VARIANT_MODEL = r"variant|overexpression"


def card_determinants(calls: pd.DataFrame) -> pd.DataFrame:
    """RGI calls → the long ``Sample | feature | kind | drug_classes`` frame this module works on.

    A protein-homolog call is ``acquired`` and its feature is the ``AMR Gene Family``. A variant or
    overexpression call is ``mutation`` and contributes one feature per curated SNP, ``<gene> <SNP>``; a
    variant-model call with no curated SNP is not a determinant (the gene is intrinsic and only its mutant
    is called), so it is dropped. Matches :mod:`bacpredict.engine.ref_catalogues.card_rgi_ceiling`'s
    ``family`` grain for homologs, which is what makes the two comparable.
    """
    is_var = calls["Model_type"].str.contains(_VARIANT_MODEL, case=False, regex=True)
    hom = calls[~is_var].copy()
    hom["feature"], hom["kind"] = hom["AMR Gene Family"], "acquired"
    var = calls[is_var].copy()
    var["snp"] = var["SNPs_in_Best_Hit_ARO"].fillna("").str.split(",")
    var = var.explode("snp")
    var["snp"] = var["snp"].str.strip()
    var = var[var["snp"].ne("") & var["snp"].str.lower().ne("n/a")].copy()
    gene = (var["Best_Hit_ARO"].str.replace("Pseudomonas aeruginosa ", "", regex=False)
            .str.replace(r" conferring resistance to .*| with mutation .*", "", regex=True))
    var["feature"], var["kind"] = gene + " " + var["snp"], "mutation"
    out = pd.concat([hom, var], ignore_index=True)
    out["drug_classes"] = out["Drug Class"].fillna("").str.lower()
    return out[["Sample", "feature", "kind", "drug_classes"]].drop_duplicates(["Sample", "feature"])


def st_groups(cohort: pd.DataFrame, min_st: int = MIN_ST) -> pd.DataFrame:
    """``Sample | st | grp`` — ``grp`` is the ST itself when it has ``min_st`` genomes, else ``other``."""
    c = cohort.copy()
    big = c.loc[c["st"].ne(UNTYPED), "st"].value_counts()
    keep = set(big.index[big >= min_st])
    c["grp"] = c["st"].where(c["st"].isin(keep), OTHER)
    return c[["Sample", "st", "grp"]]


def _order(grp: pd.Series) -> list[str]:
    """Main STs by descending size, then ``other`` — the column order every table here uses."""
    n = grp.value_counts()
    return [s for s in n.index if s != OTHER] + ([OTHER] if OTHER in n.index else [])


def resistance_by_st(labels: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Per ST × drug: genomes labelled, genomes resistant, % resistant. ``ALL`` is the whole cohort."""
    lab = labels.merge(groups[["Sample", "grp"]], on="Sample", how="left")
    if lab["grp"].isna().any():
        raise ValueError(f"{int(lab['grp'].isna().sum())} labelled genomes are not in the cohort table")
    g = lab.groupby(["grp", "drug"])["ast_label"].agg(n_labelled="size", n_resistant="sum").reset_index()
    allrow = lab.groupby("drug")["ast_label"].agg(n_labelled="size", n_resistant="sum").reset_index()
    allrow["grp"] = "ALL"
    out = pd.concat([g, allrow], ignore_index=True)
    out["pct_resistant"] = (out["n_resistant"] / out["n_labelled"] * 100).round(1)
    return out[["grp", "drug", "n_labelled", "n_resistant", "pct_resistant"]]


def determinant_prevalence_by_st(det: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Per determinant: % of each ST's genomes carrying it, plus the cohort-wide prevalence and its kind."""
    n_by_grp = groups["grp"].value_counts()
    d = det.merge(groups[["Sample", "grp"]], on="Sample")
    wide = d.groupby(["feature", "grp"])["Sample"].nunique().unstack(fill_value=0)
    wide = (wide.reindex(columns=_order(groups["grp"]), fill_value=0) / n_by_grp * 100).round(1)
    wide.insert(0, "pct_cohort", (det.groupby("feature")["Sample"].nunique() / len(groups) * 100).round(2))
    meta = det.drop_duplicates("feature").set_index("feature")
    wide.insert(0, "drug_classes", meta["drug_classes"])
    wide.insert(0, "kind", meta["kind"])
    return wide.sort_values(["kind", "pct_cohort"], ascending=[True, False]).reset_index()


def allele_by_st(calls: pd.DataFrame, groups: pd.DataFrame,
                 families: tuple[str, ...] = BARCODE_FAMILIES) -> pd.DataFrame:
    """Per intrinsic family × ST: the commonest allele and what share of the ST's carriers hold it.

    A family carried by ~every genome cannot separate R from S by presence. Its *allele* still varies, and if
    that variation is lineage-determined the allele is a barcode — which is why a per-allele one-hot can score
    well in-distribution and collapse on an unseen ST.
    """
    rows = []
    for fam in families:
        h = (calls[calls["AMR Gene Family"] == fam].drop_duplicates("Sample")
             .merge(groups[["Sample", "grp"]], on="Sample"))
        for grp, x in h.groupby("grp"):
            vc = x["Best_Hit_ARO"].value_counts(normalize=True)
            rows.append({"family": fam, "grp": grp, "n_genomes": len(x), "top_allele": vc.index[0],
                         "pct_of_carriers": round(vc.iloc[0] * 100, 1), "n_distinct_alleles": x["Best_Hit_ARO"].nunique()})
    return pd.DataFrame(rows)


def explained_fraction(det: pd.DataFrame, labels: pd.DataFrame, cuts: tuple[float, ...] = CUTS) -> pd.DataFrame:
    """Per drug × prevalence cut: the share of R and of S genomes carrying a drug-relevant determinant.

    A determinant counts for a drug when its ``drug_classes`` contain the drug's class, and when its
    cohort-wide prevalence is **below** ``cut`` (``cut = 1.0`` keeps everything). ``pct_R_none`` — the share of
    resistant genomes carrying nothing the catalogue can see — is the headline: it is the part of the
    phenotype a determinant model has no way to reach, and it bounds that model from above far more tightly
    than any fitting choice does.
    """
    n_cohort = det["Sample"].nunique()
    prev = det.groupby("feature")["Sample"].nunique() / n_cohort
    rows = []
    for cut in cuts:
        keep = det[det["feature"].map(prev) < cut] if cut < 1.0 else det
        for drug, cls in DRUG_CLASS.items():
            rel = keep[keep["drug_classes"].str.contains(cls, regex=False)]
            carriers = {k: set(rel.loc[rel["kind"] == k, "Sample"]) for k in ("acquired", "mutation")}
            both = carriers["acquired"] | carriers["mutation"]
            lab = labels[labels["drug"] == drug]
            r, s = set(lab.loc[lab["ast_label"] == 1, "Sample"]), set(lab.loc[lab["ast_label"] == 0, "Sample"])
            if not r or not s:
                continue
            rows.append({
                "drug": drug, "cut": cut, "n_determinants": rel["feature"].nunique(), "n_R": len(r), "n_S": len(s),
                "pct_R_acquired": round(len(r & carriers["acquired"]) / len(r) * 100, 1),
                "pct_S_acquired": round(len(s & carriers["acquired"]) / len(s) * 100, 1),
                "pct_R_mutation": round(len(r & carriers["mutation"]) / len(r) * 100, 1),
                "pct_S_mutation": round(len(s & carriers["mutation"]) / len(s) * 100, 1),
                "pct_R_any": round(len(r & both) / len(r) * 100, 1),
                "pct_S_any": round(len(s & both) / len(s) * 100, 1),
                "pct_R_none": round((1 - len(r & both) / len(r)) * 100, 1),
            })
    return pd.DataFrame(rows)


def catalogue_coverage(card_json: Path, calls: pd.DataFrame, loci: tuple[str, ...]) -> pd.DataFrame:
    """Per locus: what CARD holds (models, by model type) against what RGI actually emitted in this cohort.

    A locus with a model but no call is the interesting row: the catalogue claims the mechanism and the run
    produced nothing, so the gap is in detection, not in the ontology. A locus with no model at all is a gap
    in the catalogue itself. Both bound what any CARD-derived model can explain, and neither is visible from
    the calls alone.
    """
    card = json.loads(Path(card_json).read_text())
    models = pd.DataFrame([{"name": v["model_name"], "model_type": v.get("model_type", "")}
                           for v in card.values() if isinstance(v, dict) and "model_name" in v])
    n_genomes = calls["Sample"].nunique()
    rows = []
    for locus in loci:
        m = models[models["name"].str.contains(locus, case=False, regex=False)]
        psa = m[m["name"].str.contains("aeruginosa", case=False, regex=False)]
        hit = calls[calls["Best_Hit_ARO"].str.contains(locus, case=False, regex=False)]
        rows.append({"locus": locus, "n_models": len(m), "n_models_psa": len(psa),
                     "model_types": "; ".join(sorted(set(m["model_type"]))) or "—",
                     "psa_model_types": "; ".join(sorted(set(psa["model_type"]))) or "—",
                     "n_calls": len(hit), "pct_genomes_called": round(hit["Sample"].nunique() / n_genomes * 100, 1)})
    return pd.DataFrame(rows)


def read_labels(splits_dir: Path, drugs: list[str]) -> pd.DataFrame:
    """``Sample | drug | ast_label`` over every drug's split table — clean 0/1 rows, first row per Sample.

    Labels only. The split column is deliberately not read: this module reports on the whole cohort, and
    anything that needs a holdout must go through ``engine.splits.load_splits`` instead.
    """
    out = []
    for d in drugs:
        t = pd.read_csv(Path(splits_dir) / f"{d}_split.csv", dtype={"Sample": str}, low_memory=False)
        t["ast_label"] = pd.to_numeric(t["ast_label"], errors="coerce")
        t = t[t["ast_label"].isin([0, 1])].drop_duplicates("Sample")
        out.append(t[["Sample", "ast_label"]].assign(drug=d))
    return pd.concat(out, ignore_index=True).astype({"ast_label": int})


def run(calls_dir: Path, cohort_csv: Path, qc_csv: Path, splits_dir: Path, card_json: Path, out_dir: Path,
        min_st: int = MIN_ST, loci: tuple[str, ...] = ("oprD", "ampD", "parC", "parE", "gyrA", "PDC", "nalC",
                                                       "mexR", "mexZ", "ampR")) -> dict[str, pd.DataFrame]:
    """Build every table and write them, with a manifest naming the inputs and their md5s."""
    calls = pd.read_parquet(Path(calls_dir) / "rgi_calls.parquet",
                            columns=["Sample", "Model_type", "Best_Hit_ARO", "SNPs_in_Best_Hit_ARO",
                                     "AMR Gene Family", "Drug Class"])
    cohort = pd.read_csv(cohort_csv, usecols=["Sample"], dtype=str).merge(
        pd.read_csv(qc_csv, usecols=["Sample", "st"], dtype=str), on="Sample", how="left")
    if cohort["st"].isna().any():
        raise ValueError(f"{int(cohort['st'].isna().sum())} cohort genomes have no row in {qc_csv}")
    groups = st_groups(cohort, min_st)
    det = card_determinants(calls)
    labels = read_labels(splits_dir, list(DRUG_CLASS))
    missing = set(labels["Sample"]) - set(cohort["Sample"])
    if missing:
        raise ValueError(f"{len(missing)} labelled genomes are not in the cohort (e.g. {sorted(missing)[:3]})")

    n = groups["grp"].value_counts()
    tables = {
        "cohort_by_st": (groups.groupby(["grp", "st"]).size().rename("n_genomes").reset_index()
                         .assign(pct_cohort=lambda x: (x["n_genomes"] / len(groups) * 100).round(2))
                         .sort_values("n_genomes", ascending=False)),
        "resistance_by_st": resistance_by_st(labels, groups),
        "determinant_prevalence_by_st": determinant_prevalence_by_st(det, groups),
        "allele_by_st": allele_by_st(calls, groups),
        "explained_fraction": explained_fraction(det, labels),
        "catalogue_coverage": catalogue_coverage(card_json, calls, loci),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)
    rgi_manifest = json.loads((Path(calls_dir) / "manifest.json").read_text())
    (out_dir / "manifest.json").write_text(json.dumps({
        "catalogue": "CARD/RGI", "card_version": rgi_manifest.get("card_version"),
        "rgi_version": rgi_manifest.get("rgi_version"), "rgi_flags": rgi_manifest.get("flags"),
        "rgi_calls": str(Path(calls_dir) / "rgi_calls.parquet"),
        "rgi_calls_md5": md5(Path(calls_dir) / "rgi_calls.parquet"),
        "cohort": str(cohort_csv), "cohort_md5": md5(Path(cohort_csv)),
        "genome_qc": str(qc_csv), "genome_qc_md5": md5(Path(qc_csv)),
        "splits_dir": str(splits_dir), "card_json_md5": md5(Path(card_json)),
        "n_genomes": len(cohort), "n_untyped": int((cohort["st"] == UNTYPED).sum()),
        "n_distinct_st": int(cohort["st"].nunique()), "min_st": min_st,
        "main_st": [s for s in n.index if s != OTHER], "cuts": list(CUTS),
        "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1) + "\n")
    logger.info("%d genomes, %d distinct STs, %d main STs (>= %d) holding %d (%.1f%%) → %s",
                len(cohort), cohort["st"].nunique(), len(n) - (OTHER in n), min_st,
                int(len(groups) - n.get(OTHER, 0)), (1 - n.get(OTHER, 0) / len(groups)) * 100, out_dir)
    return tables


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--calls-dir", type=Path, required=True, help="card_rgi collate output (rgi_calls.parquet)")
    p.add_argument("--cohort-csv", type=Path, required=True, help="genomes/bakta_annotation.csv")
    p.add_argument("--qc-csv", type=Path, required=True, help="genomes/genome_qc.csv (the st column)")
    p.add_argument("--splits-dir", type=Path, required=True, help="dir of <drug>_split.csv (labels only)")
    p.add_argument("--card-json", type=Path, required=True, help="raw/card/v<release>/card.json")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--min-st", type=int, default=MIN_ST)
    a = p.parse_args(argv)
    run(a.calls_dir, a.cohort_csv, a.qc_csv, a.splits_dir, a.card_json, a.out_dir, a.min_st)


if __name__ == "__main__":
    main()
