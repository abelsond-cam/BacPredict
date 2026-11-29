r"""The ARDaP calls, set beside our phenotypes for review with David before anything uses them (PROJECT_STATE §3.9, CP-A).

Descriptive only: counts and rates, no model, no fitting, no verdict. Reads the collate's three tables
(``ardap_calls.parquet``, ``ardap_hits.parquet``, ``ardap_hit_tags.parquet``; ``apps/pa/ardap_calls.py``), rung 2's
labels (``<drug>_split.csv``: every labelled genome, all splits) and where each genome came from, and writes one CSV
per table plus ``summary.md`` into ``--out``:

``coverage``           cohort genomes with a call for every catalogue drug; calls for genomes outside the cohort
``call_rates``         per catalogue drug: R/I/S over every called genome, and over our labelled genomes beside the
                       labelled R fraction
``confusion``          per drug: call (R/I/S) × phenotype (R/S) counts, and P(call R | phenotype), P(call R or I | ·)
``r_without_hit``      phenotype-R genomes the catalogue calls S, and their commonest STs
``mechanism``          for R calls: acquired / chromosomal / mixed × phenotype
``top_hits``           every hit tagged r or i for a drug, with its carriers split by phenotype
``resfinder``          acquired genes (ResFinder rows): genomes carrying each
``natural_variation``  the catalogue's untagged "natural variation" rows: genomes carrying each
``by_source``          the confusion rates per genome source (BakRep, ATB, NCBI GCA, our shovill assemblies)
``by_study``           the same per PubMed ID (studies with >= ``--min-study`` labelled genomes for the drug, and every
                       study of ARDaP's Global Dataset), flagged ``ardap_global``
``ardap_table``        where ARDaP's own table and the stripped-tag rule differ (ardap_calls.py's docstring)
``worked_examples``    up to 3 genomes per drug from each of call R / phenotype S, call S / phenotype R and call R /
                       phenotype R (seed 1), with the hits behind the call
``read_calls``, ``read_hits``   with ``--reads-run-dir`` (the read-vs-assembly concordance run, collated the same way):
                       per genome × drug the call from its reads beside the call from its assembly; every hit found in
                       only one of the two

Phenotypes are rung 2's binary EUCAST v15 labels; ARDaP was built against CLSI 2022, and calls I separately. Nothing
here decides how I is scored.

    python -m bacpredict.apps.pa.ardap_calls_report --run-dir $AMR/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9 \
        --split-dir $AMR/processed/cross_species_psaonly_v2/splits \
        --genomes-dir $AMR/processed/paeruginosa_cabbage_v2/genomes --cabbage docs/cabbage_v2.csv.bz2 --out <dir>
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

# Our drug name → the catalogue's abbreviation, for the 8 drugs both have (PROJECT_STATE §3.9).
DRUGS = {"amikacin": "AMK", "tobramycin": "TOB", "ciprofloxacin": "CIP", "meropenem": "MEM", "imipenem": "IPM",
         "piperacillin-tazobactam": "TZP", "ceftazidime": "CAZ", "cefepime": "FEP"}

# ARDaP's Global Dataset (Madden et al. 2024, Genome Med 16:78; PMC11157771): the n = 1,877 collection cited in Methods
# as refs [9, 21, 28, 31, 50, 52, 93-99] and labelled "(Global Dataset)" in Data availability, BioProject by BioProject.
# Checked against the paper's reference list on 2026-11-29: all 12 PubMed IDs below are those references; the 13th study,
# the CDC & FDA AR Isolate Bank (ref 95, PRJNA317143), has no paper. Six of the twelve match no cabbage_v2 BioSample by
# PubMed ID, so a by-PMID match is a lower bound; ARDAP_GLOBAL_BIOPROJECTS is the complete key once BioSamples are
# mapped to BioProjects.
ARDAP_GLOBAL_PMIDS = {
    "32048461": "Khaledi 2020", "25367914": "Kos 2015", "31570397": "Wardell 2019", "28273168": "Sherrard 2017",
    "27736752": "Cabot 2016", "28874376": "Del Barrio-Tofino 2017", "26604259": "van Belkum 2015",
    "31440214": "Buhl 2019", "28797043": "Ramanathan 2017", "33416461": "Tsang 2021", "34015532": "Cortes-Lara 2021",
    "37079456": "Sun 2023",
}
ARDAP_GLOBAL_BIOPROJECTS = {
    "PRJNA526797": "Khaledi 2020", "PRJNA264310": "Kos 2015", "PRJNA542028": "Wardell 2019",
    "PRJEB14771": "Sherrard 2017", "PRJEB15036": "Cabot 2016", "PRJEB21341": "Del Barrio-Tofino 2017",
    "PRJNA297679": "van Belkum 2015", "PRJEB29539": "Buhl 2019", "PRJNA317143": "CDC & FDA AR Isolate Bank",
    "PRJNA388357": "Ramanathan 2017", "PRJNA532924": "Tsang 2021", "PRJEB40140": "Cortes-Lara 2021",
    "PRJNA793523": "Sun 2023",
}


def load_phenotypes(split_dir: Path) -> pd.DataFrame:
    """Every labelled genome of rung 2's split tables.

    Columns ``Sample, drug`` (abbreviation), ``drug_ours``, ``phenotype`` (R/S), ``split``, ``st_key``.
    """
    frames = []
    for name, abbr in DRUGS.items():
        t = pd.read_csv(split_dir / f"{name}_split.csv", dtype={"Sample": str, "st_key": str, "split": str})
        t = t[t["ast_label"].isin([0, 1])]
        frames.append(pd.DataFrame({"Sample": t["Sample"], "drug": abbr, "drug_ours": name,
                                    "phenotype": t["ast_label"].map({1: "R", 0: "S"}), "split": t["split"],
                                    "st_key": t["st_key"]}))
    return pd.concat(frames, ignore_index=True)


def genome_sources(genomes_dir: Path) -> pd.DataFrame:
    """Each cohort genome's assembly source and annotation origin: ``Sample, source, origin``.

    ``source`` is where the contigs ARDaP read came from (atb, ncbi_gca, shovill: our own assembly from reads), from
    the genome manifest, else ``reused_genomes.csv`` (genomes carried over from v1), else ``unknown``; a ``drop`` row is
    used only if nothing else names the genome. ``origin`` is bakta_annotation.csv's (bakrep or bakta_run).
    """
    b = pd.read_csv(genomes_dir / "bakta_annotation.csv", dtype=str, usecols=["Sample", "origin"])
    named = [pd.read_csv(genomes_dir / f, dtype=str, usecols=["Sample", "source"])
             for f in ("genome_manifest.csv", "reused_genomes.csv") if (genomes_dir / f).exists()]
    src = pd.concat(named, ignore_index=True).dropna()
    src = pd.concat([src[src["source"] != "drop"], src[src["source"] == "drop"]]).drop_duplicates("Sample")
    out = b.merge(src, on="Sample", how="left")
    out["source"] = out["source"].fillna("unknown")
    return out[["Sample", "source", "origin"]]


def split_resfinder(df: pd.DataFrame) -> pd.DataFrame:
    """One row per acquired gene.

    ResFinder's phenotype line lists every gene behind a drug in one field
    (``blaOXA-2 (blaOXA-2_DQ112222), blaPER-1 (blaPER-1_GU944725)``); the gene is the name before its accession.
    """
    rf = df["source"].eq("resfinder")
    genes = df.loc[rf, "gene"].map(lambda g: [x.rsplit(" (", 1)[0].strip() for x in re.split(r"(?<=\)),\s+", g)])
    return pd.concat([df[~rf], df[rf].assign(gene=genes).explode("gene")], ignore_index=True)


def study_ids(cabbage: Path, samples: pd.Index) -> pd.DataFrame:
    """``Sample, pmid``, one row per genome × PubMed ID (``none`` for a genome with no ID), from cabbage_v2."""
    c = pd.read_csv(cabbage, dtype=str, usecols=["BioSample_ID", "Pubmed_ID"])
    c = c[c["BioSample_ID"].isin(samples)]
    c = c.assign(pmid=c["Pubmed_ID"].fillna("").str.split("|")).explode("pmid")
    c["pmid"] = c["pmid"].str.strip()
    ids = c.loc[c["pmid"] != "", ["BioSample_ID", "pmid"]].drop_duplicates()
    ids = ids.rename(columns={"BioSample_ID": "Sample"})
    none = pd.DataFrame({"Sample": samples.difference(ids["Sample"]), "pmid": "none"})
    return pd.concat([ids, none], ignore_index=True)


def rates(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Confusion rates per group of labelled genome × drug rows.

    n, phenotype-R fraction, P(call R | R), P(call R or I | R), P(call R | S), P(call R or I | S).
    """
    d = df.assign(is_r=df["phenotype"].eq("R"), call_r=df["status"].eq("R"), call_ri=df["status"].isin(["R", "I"]))
    g = d.groupby(by)
    out = pd.DataFrame({"n_labelled": g.size(), "n_pheno_R": g["is_r"].sum(), "pheno_R_frac": g["is_r"].mean()})
    for pheno, mask in (("R", d["is_r"]), ("S", ~d["is_r"])):
        gp = d[mask].groupby(by)
        out[f"p_callR_given_{pheno}"] = gp["call_r"].mean()
        out[f"p_callRI_given_{pheno}"] = gp["call_ri"].mean()
    return out.reset_index()


def build_report(calls: pd.DataFrame, hits: pd.DataFrame, tags: pd.DataFrame, pheno: pd.DataFrame,
                 cohort: pd.DataFrame, studies: pd.DataFrame, min_study: int = 30) -> dict[str, pd.DataFrame]:
    """Every table named in the module docstring, from the collate's tables and our labels."""
    out: dict[str, pd.DataFrame] = {}
    n_drugs = calls["drug"].nunique()
    per_genome = calls.groupby("Sample")["drug"].nunique()
    out["coverage"] = pd.DataFrame([
        {"what": "cohort genomes", "n": len(cohort)},
        {"what": "cohort genomes with a call for every catalogue drug",
         "n": int(cohort["Sample"].map(per_genome).eq(n_drugs).sum())},
        {"what": "cohort genomes with no call", "n": int((~cohort["Sample"].isin(per_genome.index)).sum())},
        {"what": "called genomes outside the cohort", "n": int((~per_genome.index.isin(cohort["Sample"])).sum())},
        {"what": "catalogue drugs", "n": n_drugs},
        *({"what": f"cohort genomes from source {k}", "n": int(v)} for k, v in cohort["source"].value_counts().items()),
    ])
    called = calls[calls["Sample"].isin(cohort["Sample"])]

    allc = called.groupby("drug")["status"].value_counts(normalize=True).unstack(fill_value=0)
    allc = allc.reindex(columns=["R", "I", "S"], fill_value=0).add_prefix("all_call_").reset_index()
    allc["n_called"] = allc["drug"].map(called.groupby("drug").size())
    lab = called.merge(pheno, on=["Sample", "drug"], how="inner")
    labc = lab.groupby("drug")["status"].value_counts(normalize=True).unstack(fill_value=0)
    labc = labc.reindex(columns=["R", "I", "S"], fill_value=0).add_prefix("labelled_call_").reset_index()
    out["call_rates"] = (allc.merge(rates(lab, ["drug"])[["drug", "n_labelled", "pheno_R_frac"]], on="drug", how="left")
                         .merge(labc, on="drug", how="left"))

    conf = lab.groupby(["drug", "status", "phenotype"]).size().unstack(fill_value=0)
    out["confusion"] = conf.reset_index().merge(rates(lab, ["drug"]), on="drug")

    rs = lab[lab["phenotype"].eq("R") & lab["status"].eq("S")]
    top_st = rs.groupby("drug")["st_key"].agg(lambda s: "; ".join(f"{k} ({v})" for k, v in
                                                                  s.value_counts().head(5).items()))
    n_r = lab[lab["phenotype"].eq("R")].groupby("drug").size()
    out["r_without_hit"] = (pd.DataFrame({"n_pheno_R": n_r, "n_called_S": rs.groupby("drug").size()})
                            .fillna(0).astype(int))
    out["r_without_hit"]["frac_called_S"] = out["r_without_hit"]["n_called_S"] / out["r_without_hit"]["n_pheno_R"]
    out["r_without_hit"] = (out["r_without_hit"].join(top_st.rename("top_STs")).fillna({"top_STs": ""})
                            .reset_index(names="drug"))

    rcalls = lab[lab["status"].eq("R")]
    out["mechanism"] = rcalls.groupby(["drug", "mechanism", "phenotype"]).size().unstack(fill_value=0).reset_index()

    ri = split_resfinder(tags[tags["effect"].isin(["r", "i"]) & tags["Sample"].isin(cohort["Sample"])])
    ri = ri.merge(pheno[["Sample", "drug", "phenotype"]], on=["Sample", "drug"], how="left")
    ri["phenotype"] = ri["phenotype"].fillna("unlabelled")
    key = ["drug", "gene", "locus", "variant", "source", "hit_class", "effect"]
    th = ri.drop_duplicates(key + ["Sample"]).groupby(key + ["phenotype"]).size().unstack(fill_value=0)
    th = th.reindex(columns=["R", "S", "unlabelled"], fill_value=0).add_prefix("carriers_")
    th.insert(0, "carriers", th.sum(axis=1))
    th["frac_R_of_labelled"] = th["carriers_R"] / (th["carriers_R"] + th["carriers_S"])
    out["top_hits"] = th.reset_index().sort_values(["drug", "carriers"], ascending=[True, False])

    coh_hits = hits[hits["Sample"].isin(cohort["Sample"])]
    rf = split_resfinder(coh_hits[coh_hits["source"].eq("resfinder")])
    rf_tags = rf.assign(tag=rf["tags"].str.split(";")).explode("tag")
    out["resfinder"] = pd.DataFrame({
        "n_genomes": rf.groupby("gene")["Sample"].nunique(),
        "drug_tags": rf_tags.groupby("gene")["tag"].agg(lambda t: ";".join(sorted(set(t.dropna().str.strip()) - {""}))),
    }).sort_values("n_genomes", ascending=False).reset_index()
    nv = coh_hits[coh_hits["natural_variation"]]
    out["natural_variation"] = (nv.groupby(["gene", "locus", "variant"])["Sample"].nunique().rename("n_genomes")
                                .sort_values(ascending=False).reset_index())

    out["by_source"] = rates(lab.merge(cohort[["Sample", "source"]], on="Sample", how="left"), ["drug", "source"])

    bs = rates(lab.merge(studies, on="Sample", how="inner"), ["drug", "pmid"])
    bs["ardap_global"] = bs["pmid"].map(ARDAP_GLOBAL_PMIDS).fillna("")
    out["by_study"] = (bs[(bs["n_labelled"] >= min_study) | bs["ardap_global"].ne("") | bs["pmid"].eq("none")]
                       .sort_values(["drug", "n_labelled"], ascending=[True, False]))

    t = called.assign(agree=called["agrees_with_ardap"])
    out["ardap_table"] = (t[~t["agree"]].groupby(["drug", "status", "status_ardap"]).size().rename("n_genomes")
                          .reset_index())

    behind = (ri.assign(hit=(ri["gene"] + " " + ri["variant"].fillna("")).str.strip() + " (" + ri["effect"] + ")")
              .groupby(["Sample", "drug"])["hit"].agg("; ".join))
    cells = {"callR_phenoS": ("R", "S"), "callS_phenoR": ("S", "R"), "callR_phenoR": ("R", "R")}
    ex = []
    for _drug, d in lab.merge(cohort[["Sample", "source"]], on="Sample", how="left").groupby("drug"):
        for cell, (call, ph) in cells.items():
            pick = d[d["status"].eq(call) & d["phenotype"].eq(ph)]
            pick = pick.sample(n=min(3, len(pick)), random_state=1)
            ex.append(pick.assign(cell=cell))
    ex = pd.concat(ex, ignore_index=True)
    ex["hits_behind_call"] = [behind.get((s, d), "") for s, d in zip(ex["Sample"], ex["drug"], strict=True)]
    out["worked_examples"] = ex[["drug", "cell", "Sample", "status", "level", "phenotype", "split", "st_key", "source",
                                 "mechanism", "hits_behind_call"]]
    return out


def read_concordance(asm_calls: pd.DataFrame, asm_hits: pd.DataFrame, rd_calls: pd.DataFrame,
                     rd_hits: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The same genomes called from their reads and from their assemblies.

    ``read_calls``: Sample, drug, status_assembly, status_reads, agree (every genome × drug of the read run).
    ``read_hits``: each hit (gene, locus, variant, source) present in only one of the two, with its class and whether it
    is a natural-variation row.
    """
    samples = rd_calls["Sample"].unique()
    calls = rd_calls[["Sample", "drug", "status"]].merge(
        asm_calls.loc[asm_calls["Sample"].isin(samples), ["Sample", "drug", "status"]], on=["Sample", "drug"],
        how="left", suffixes=("_reads", "_assembly"))
    calls["agree"] = calls["status_reads"].eq(calls["status_assembly"])
    key = ["Sample", "gene", "locus", "variant", "source"]
    a = split_resfinder(asm_hits[asm_hits["Sample"].isin(samples)])
    r = split_resfinder(rd_hits)
    both = (a[key + ["hit_class", "natural_variation"]].drop_duplicates(key).assign(in_assembly=True)
            .merge(r[key + ["hit_class", "natural_variation"]].drop_duplicates(key).assign(in_reads=True),
                   on=key, how="outer", suffixes=("", "_r")))
    both["hit_class"] = both["hit_class"].fillna(both.pop("hit_class_r"))
    both["natural_variation"] = both["natural_variation"].where(both["in_assembly"].notna(),
                                                                both.pop("natural_variation_r")).astype(bool)
    both[["in_assembly", "in_reads"]] = both[["in_assembly", "in_reads"]].notna()
    hits = both[both["in_assembly"] != both["in_reads"]].sort_values(key).reset_index(drop=True)
    return {"read_calls": calls[["Sample", "drug", "status_assembly", "status_reads", "agree"]], "read_hits": hits}


def markdown(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """A GitHub-flavoured markdown table (no tabulate dependency)."""
    cells = df.map(lambda v: floatfmt.format(v) if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(row) + " |" for row in cells.itertuples(index=False)]
    return "\n".join(lines)


def summary_md(tables: dict[str, pd.DataFrame]) -> str:
    """The headline tables; the rest are in the CSVs."""
    top = tables["top_hits"].groupby("drug").head(5)
    parts = ["# ARDaP calls against rung 2's phenotypes (descriptive; for review)\n",
             "## Coverage\n", markdown(tables["coverage"]),
             "\n## Call rates\n", markdown(tables["call_rates"]),
             "\n## Call × phenotype\n", markdown(tables["confusion"]),
             "\n## Phenotype R, called S\n", markdown(tables["r_without_hit"]),
             "\n## Mechanism behind R calls\n", markdown(tables["mechanism"]),
             "\n## Five commonest r/i hits per drug\n", markdown(top),
             "\n## By genome source\n", markdown(tables["by_source"]),
             "\n## Where ARDaP's own table differs from the stripped-tag rule\n", markdown(tables["ardap_table"]),
             "\n## ResFinder genes (top 15)\n", markdown(tables["resfinder"].head(15))]
    if "read_calls" in tables:
        rc, rh = tables["read_calls"], tables["read_hits"]
        per_drug = rc.groupby("drug")["agree"].agg(genomes="size", agree="sum").reset_index()
        by_class = (rh.assign(only_in=rh["in_reads"].map({True: "reads", False: "assembly"}))
                    .groupby(["hit_class", "natural_variation", "only_in"]).size().rename("n_hits").reset_index())
        parts += ["\n## Reads vs assembly: calls\n", markdown(per_drug),
                  "\n### Calls that differ\n", markdown(rc[~rc["agree"]]),
                  "\n## Reads vs assembly: hits found by one only\n", markdown(by_class)]
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="holds the collate's three parquets")
    ap.add_argument("--split-dir", type=Path, required=True, help="rung 2's <drug>_split.csv tables")
    ap.add_argument("--genomes-dir", type=Path, required=True, help="bakta_annotation.csv and genome_manifest.csv")
    ap.add_argument("--cabbage", type=Path, required=True, help="cabbage_v2.csv(.bz2), for PubMed IDs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-study", type=int, default=30, help="labelled genomes for a study to get its own row")
    ap.add_argument("--reads-run-dir", type=Path, default=None,
                    help="the read-vs-assembly concordance run's collate (its calls and hits parquets)")
    a = ap.parse_args(argv)
    calls, hits, tags = (pd.read_parquet(a.run_dir / f"ardap_{n}.parquet") for n in ("calls", "hits", "hit_tags"))
    cohort = genome_sources(a.genomes_dir)
    tables = build_report(calls, hits, tags, load_phenotypes(a.split_dir), cohort,
                          study_ids(a.cabbage, pd.Index(cohort["Sample"])), a.min_study)
    if a.reads_run_dir is not None:
        rd_calls, rd_hits = (pd.read_parquet(a.reads_run_dir / f"ardap_{n}.parquet") for n in ("calls", "hits"))
        tables |= read_concordance(calls, hits, rd_calls, rd_hits)
    a.out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(a.out / f"{name}.csv", index=False)
    (a.out / "summary.md").write_text(summary_md(tables))
    print(tables["coverage"].to_string(index=False))
    print(f"wrote {len(tables)} tables and summary.md to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
