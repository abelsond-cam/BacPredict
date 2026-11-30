"""Collate ARDaP's batch tars into the PsA catalogue-call tables (PROJECT_STATE §3.9).

Reads every ``raw/batch_<NNNN>.tar.gz`` that ``scripts/run_ardap_catalogue_calls.sh`` wrote and writes, beside them:

``ardap_hits.parquet``
    One row per catalogue hit per genome, as ARDaP reports it in ``<Sample>.AbR_output.final.txt``
    (``gene|locus|variant|drug tags|weights|description``): ``source`` (``catalogue`` or ``resfinder``),
    ``hit_class`` (``acquired`` for a ResFinder gene; for a catalogue row ``loss``, ``upregulation`` or
    ``snp_indel`` by its variant), ``natural_variation`` (a row carrying no drug tag: the catalogue's
    natural-variation entries, weight 0).
``ardap_hit_tags.parquet``
    The same hits exploded to one row per (hit, drug tag): ``drug`` (the catalogue's abbreviation), ``effect``
    (``r``, ``i`` or ``s``) and ``weight``.
``ardap_calls.parquet``
    One row per genome × catalogue drug: ``status`` (R/I/S) and ``level`` by ARDaP's published rule — R if any hit
    carries the drug's ``r`` tag, else I if any carries its ``i`` tag, else S; level = the summed weights of the
    drug's ``r``, ``i`` and ``s`` tags — re-derived here from the hits; ``mechanism`` (``acquired``,
    ``chromosomal``, ``mixed`` or ``none``) and ``mechanism_classes`` from the hits behind an R (or I) call; and
    ARDaP's own call table beside it (``status_ardap``, ``level_ardap``, ``details_ardap``).

**Why the call is re-derived.** ARDaP master's ``AbR_reports.sh`` splits a hit's tag field on ``","`` and then
compares each tag exactly, but the catalogue writes multi-drug tags as ``"CAZr, FEPr, PIPr, TZPr"``: every tag after
the first keeps its leading space and never matches. Its own table therefore honours only the first drug of a
multi-drug hit (seen in the smoke: ``oprD`` loss tagged ``MEMr, IPMr`` gives MEM R but IPM S; ``ampC`` upregulation
gives CAZ R and FEP/PIP/TZP S). The paper-era code matched tags as substrings and so had no such loss. Here tags are
stripped before matching; ``agrees_with_ardap`` marks every genome × drug where the two differ, and nothing is
silently replaced. The drug list (names, abbreviations, line) is read from the install's own database.

    python -m bacpredict.apps.pa.ardap_calls --run-dir $AMR/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9
        --ardap-dir $AMR/tools/ardap/5790e0f_db8f113a9
"""

from __future__ import annotations

import argparse
import io
import sqlite3
import sys
import tarfile
from pathlib import Path

import pandas as pd

DB = Path("Databases") / "Pseudomonas_aeruginosa_pao1" / "Pseudomonas_aeruginosa_pao1.db"
NO_HITS = "No antibiotic resistance identified"
CHROMOSOMAL = {"snp_indel", "loss", "upregulation"}


def catalogue_drugs(ardap_dir: Path) -> pd.DataFrame:
    """The catalogue's drugs (``drug`` abbreviation, ``drug_name``, ``drug_class``), from the install's database."""
    with sqlite3.connect(f"file:{ardap_dir / DB}?mode=ro", uri=True) as con:
        drugs = pd.read_sql('SELECT Abbreviation AS drug, Antibiotic AS drug_name, "Drug_class" AS drug_class '
                            "FROM Antibiotics", con)
    drugs = drugs.apply(lambda c: c.str.strip())
    if drugs["drug_class"].str.contains("intrinsic", case=False).any():
        raise ValueError("an 'intrinsic' drug class: ARDaP calls those by a different rule, not implemented here")
    return drugs


def parse_hits(sample: str, text: str) -> list[dict]:
    """``<Sample>.AbR_output.final.txt`` → one dict per hit (tags stripped, weights as floats).

    Tags and weights pair by position, as ARDaP's own level code pairs them (``split($4, d, ","); split($5, s, ",")``
    then ``s[x]`` for ``d[x]``): a weight with no tag is dropped and a tag with no weight weighs 0. The paper-era
    catalogue has one such entry, ``ampD`` loss (``PA4522_a`` and ``_b``), tagged ``CAZi, PIPi`` but weighted
    ``50,50,50`` — its description also names TZP, which carries no tag and so is not called. Such hits are marked
    ``weight_count_mismatch``; no tag is added.
    """
    hits = []
    for line in text.splitlines():
        if not line.strip() or line.startswith(NO_HITS):
            continue
        f = line.split("|", 5)
        f += [""] * (6 - len(f))
        gene, locus, variant, tags_raw, weights_raw, description = (x.strip() for x in f)
        tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
        weights = [w.strip() for w in weights_raw.split(",") if w.strip()]
        if tags == ["None"]:
            tags, weights = [], []
        mismatch = len(tags) != len(weights)
        weights = (weights + ["0"] * len(tags))[: len(tags)]
        source = "resfinder" if gene == "Resfinder" else "catalogue"
        if source == "resfinder":
            hit_class = "acquired"
        elif variant in {"loss", "upregulation"}:
            hit_class = variant
        else:
            hit_class = "snp_indel"
        hits.append({"Sample": sample, "gene": locus if source == "resfinder" else gene,
                     "locus": "" if source == "resfinder" else locus, "variant": variant,
                     "tags": tags, "weights": [float(w) for w in weights], "description": description,
                     "source": source, "hit_class": hit_class, "natural_variation": not tags,
                     "weight_count_mismatch": mismatch})
    return hits


def derive_calls(sample: str, hits: list[dict], drugs: pd.DataFrame) -> list[dict]:
    """ARDaP's rule on stripped tags: one dict per catalogue drug."""
    rows = []
    for d in drugs.itertuples(index=False):
        by_effect: dict[str, list[dict]] = {"r": [], "i": [], "s": []}
        level = 0.0
        for h in hits:
            for tag, w in zip(h["tags"], h["weights"], strict=True):
                if tag[:-1] == d.drug and tag[-1:] in by_effect:
                    by_effect[tag[-1]].append(h)
                    level += w
        status = "R" if by_effect["r"] else "I" if by_effect["i"] else "S"
        behind = by_effect["r"] or by_effect["i"]
        classes = sorted({h["hit_class"] for h in behind})
        if not classes:
            mechanism = "none"
        elif set(classes) == {"acquired"}:
            mechanism = "acquired"
        elif set(classes) <= CHROMOSOMAL:
            mechanism = "chromosomal"
        else:
            mechanism = "mixed"
        rows.append({"Sample": sample, "drug": d.drug, "drug_name": d.drug_name, "drug_class": d.drug_class,
                     "status": status, "level": level, "mechanism": mechanism,
                     "mechanism_classes": ";".join(classes), "n_hits_behind_call": len(behind)})
    return rows


def ardap_own_calls(sample: str, text: str) -> pd.DataFrame:
    """ARDaP's ``patientDrugSusceptibilityData.csv`` → Sample, drug_name, status_ardap (R/I/S), level, details."""
    t = pd.read_csv(io.StringIO(text), dtype=str).rename(columns=str.strip)
    if not t["ID"].eq(sample).all():
        raise ValueError(f"{sample}: its call table names {sorted(set(t['ID']))}")
    return pd.DataFrame({"Sample": sample, "drug_name": t["Drug"].str.strip(),
                         "status_ardap": t["Status"].str.strip().str[0],
                         "level_ardap": pd.to_numeric(t["Level"]), "details_ardap": t["Details"]})


def read_batch(tar_path: Path) -> dict[str, dict[str, str]]:
    """One batch tar → {Sample: {"hits": text, "calls": text}} for the genomes that have both files."""
    found: dict[str, dict[str, str]] = {}
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            parts = Path(m.name).parts
            if not m.isfile() or len(parts) < 2:
                continue
            sample, name = parts[-2], parts[-1]
            if name == f"{sample}.AbR_output.final.txt":
                found.setdefault(sample, {})["hits"] = t.extractfile(m).read().decode()
            elif name == "patientDrugSusceptibilityData.csv":
                found.setdefault(sample, {})["calls"] = t.extractfile(m).read().decode()
    return {s: v for s, v in found.items() if {"hits", "calls"} <= v.keys()}


def collate(run_dir: Path, ardap_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Every batch tar → (calls, hits, hit_tags, genomes listed in a batch but without outputs)."""
    drugs = catalogue_drugs(ardap_dir)
    listed: list[str] = []
    for f in sorted((run_dir / "batches").glob("batch_*.tsv")):
        listed += pd.read_csv(f, sep="\t", dtype=str)["Sample"].tolist()
    hits, calls, own = [], [], []
    for tar in sorted((run_dir / "raw").glob("batch_*.tar.gz")):
        for sample, v in read_batch(tar).items():
            h = parse_hits(sample, v["hits"])
            for x in h:
                x["batch"] = tar.name.removesuffix(".tar.gz")
            hits += h
            calls += derive_calls(sample, h, drugs)
            own.append(ardap_own_calls(sample, v["calls"]))
    calls_df = pd.DataFrame(calls)
    if own:
        own_df = pd.concat(own, ignore_index=True)
        calls_df = calls_df.merge(own_df, on=["Sample", "drug_name"], how="left", validate="one_to_one")
        if calls_df["status_ardap"].isna().any():
            bad = calls_df.loc[calls_df["status_ardap"].isna(), ["Sample", "drug_name"]].head()
            raise ValueError(f"ARDaP's own table lacks catalogue drugs, e.g.\n{bad}")
        calls_df["agrees_with_ardap"] = calls_df["status"].eq(calls_df["status_ardap"])
    hits_df = pd.DataFrame(hits)
    tag_rows = [{"Sample": h["Sample"], "gene": h["gene"], "locus": h["locus"], "variant": h["variant"],
                 "source": h["source"], "hit_class": h["hit_class"], "drug": t[:-1], "effect": t[-1:], "weight": w}
                for h in hits for t, w in zip(h["tags"], h["weights"], strict=True)]
    tags_df = pd.DataFrame(tag_rows, columns=["Sample", "gene", "locus", "variant", "source", "hit_class", "drug",
                                              "effect", "weight"])
    if len(hits_df):
        hits_df = hits_df.assign(tags=hits_df["tags"].str.join(";"),
                                 weights=hits_df["weights"].map(lambda w: ";".join(f"{x:g}" for x in w)))
    called = set(calls_df["Sample"]) if len(calls_df) else set()
    missing = sorted(set(listed) - called)
    return calls_df, hits_df, tags_df, missing


def main(argv: list[str] | None = None) -> int:
    """CLI: write the three tables; exit 1 if any listed genome has no outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="holds batches/ and raw/")
    ap.add_argument("--ardap-dir", type=Path, required=True, help="the install (its database names the drugs)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: --run-dir")
    a = ap.parse_args(argv)
    out = a.out_dir or a.run_dir
    calls, hits, tags, missing = collate(a.run_dir, a.ardap_dir)
    out.mkdir(parents=True, exist_ok=True)
    calls.to_parquet(out / "ardap_calls.parquet", index=False)
    hits.to_parquet(out / "ardap_hits.parquet", index=False)
    tags.to_parquet(out / "ardap_hit_tags.parquet", index=False)
    n = calls["Sample"].nunique() if len(calls) else 0
    print(f"{n} genomes collated, {len(missing)} listed without outputs; {len(hits)} hits → {out}")
    if len(calls):
        tab = calls.pivot_table(index="drug", columns="status", values="Sample", aggfunc="count", fill_value=0)
        print("calls (stripped tags, the published rule):\n" + tab.to_string())
        dis = calls[~calls["agrees_with_ardap"]]
        print(f"genome × drug cells where ARDaP's own table differs: {len(dis)} of {len(calls)}")
        if len(dis):
            print(dis.groupby(["drug", "status_ardap", "status"]).size().to_string())
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
