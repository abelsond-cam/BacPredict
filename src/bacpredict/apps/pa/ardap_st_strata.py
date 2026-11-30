r"""Which STs did ARDaP's own data touch? The input that steers the ST-disjoint holdout.

**The question this answers.** We want to compare our models against the ARDaP catalogue on a holdout the
catalogue was never tuned on. ARDaP's tuning set is thirteen public BioProjects (its "Global Dataset"); it
also has 102 "external" validation isolates which are not external to us — 99 are in this cohort
(``PROJECT_STATE.md`` §3.9). Because the holdout is **ST-disjoint**, the test is at ST level: an ST is unusable
for a clean comparison if *any* of its genomes is in ARDaP's data.

**Two keys, because each misses what the other catches.**

``BioProject``
    from ENA, per BioSample (:mod:`bacpredict.apps.pa.ena_biosample_studies`). It is the key the papers' own
    Data-availability sections use, and the only one that can reach the CDC & FDA AR Isolate Bank, which has no
    paper. Its gap: a BioSample registered with an assembly and no ENA-mirrored run has no study link at all.
``PubMed ID / author``
    from ``cohort.csv``'s ``study`` column. Its gap: the column is blank for hundreds of genomes, and four of
    the twelve cited studies match nothing by PMID.

A genome is ARDaP's if **either** key says so. Neither key alone is sound and the union is still a lower
bound — which is why the fourth stratum below exists rather than being quietly folded into "clean".

**Both keys only see ARDaP through genomes we hold.** 722 of the 2,038 BioSamples ARDaP's studies name are
outside this cohort, so neither key can attach them to an ST and an ST can look clean here while one of
ARDaP's own isolates carries it. ``--out-of-cohort-sts`` closes that: it takes the STs of those genomes, typed
by ``apps/pa/scripts/type_ardap_out_of_cohort_genomes.sh`` with the same ``mlst`` and scheme as the cohort's
own, and counts them into the ST they belong to before the stratum is decided. Without it ``clean`` is an
upper bound, which matters because ``--prefer-holdout-sts`` acts when the holdout is **drawn**: a preferred ST
that later turns out dirty cannot be swapped out without re-splitting (David, 2026-11-30). The residual after
it is the genomes that could not be typed at all, which the run reports.

**Four strata, per ST.** ``ardap_global`` (a genome of it is in the tuning set) · ``ardap_validation`` (none in
the tuning set, but one is an ARDaP validation isolate) · ``clean`` (no genome in either, **and every genome
attributable to some study**) · ``unattributed`` (no genome in either, but at least one we cannot place at
all). ``clean`` is a positive claim and is kept to genomes we can actually vouch for; ``unattributed`` is the
honest name for "we do not know", and it is **not** treated as clean.

**What the splitter does with them** (`engine/splits --st-disjoint`): ``clean`` → ``--prefer-holdout-sts``, so
the holdout holds as many of them as its size bands allow; ``ardap_validation`` → ``--no-holdout-sts``, kept
out of the holdout but usable in validate or train (David, 2026-11-29: an ARDaP holdout isolate may have been
curated against, so it does not belong in ours). ``ardap_global`` and ``unattributed`` carry no constraint —
they fill the holdout's larger size bands, which the clean pool cannot reach, and they are simply not part of
the clean stratum the ARDaP comparison is read on.

Writes ``ardap_st_strata.tsv`` (the reviewable record, one row per ST) and the two one-column lists the
splitter consumes, all from one pass so they cannot drift.

Example::

    uv run --no-sync python -m bacpredict.apps.pa.ardap_st_strata \
      --biosample-studies $AMR/raw/paeruginosa/biosample_studies.tsv \
      --cohort $AMR/processed/paeruginosa_cabbage_v2/cohort.csv \
      --qc $AMR/processed/paeruginosa_cabbage_v2/genomes/genome_qc.csv \
      --out-dir src/bacpredict/apps/pa/ardap/
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from bacpredict.apps.pa.ardap_calls_report import ARDAP_GLOBAL_BIOPROJECTS, ARDAP_GLOBAL_PMIDS
from bacpredict.engine.splits.build_amr_holdout_splits import _st_keys

logger = logging.getLogger(__name__)

#: Madden et al. 2024's own validation isolates: the paper's PMID and the BioProject its reads sit under.
ARDAP_VALIDATION_PMID = "38849863"
ARDAP_VALIDATION_BIOPROJECT = "PRJNA761496"
#: surname + year each Global study is cited by, for rows whose ``study`` carries a name and no PMID
ARDAP_GLOBAL_NAME_PATTERNS = {
    "Khaledi 2020": r"khaledi", "Kos 2015": r"\bkos\b", "Wardell 2019": r"wardell", "Sherrard 2017": r"sherrard",
    "Cabot 2016": r"\bcabot\b", "Del Barrio-Tofino 2017": r"barrio[- ]?tofi", "van Belkum 2015": r"belkum",
    "Buhl 2019": r"\bbuhl\b", "Ramanathan 2017": r"ramanathan", "Tsang 2021": r"\btsang\b",
    "Cortes-Lara 2021": r"cortes[- ]?lara", "Sun 2023": r"\bsun\b",
}
STRATA = ("ardap_global", "ardap_validation", "clean", "unattributed")


def classify_genomes(studies: pd.DataFrame, cohort: pd.DataFrame) -> pd.DataFrame:
    """Per genome → ``Sample, is_global, is_validation, attributable, why``, over the cohort's rows."""
    df = cohort[["Sample", "study"]].copy()
    df["study"] = df["study"].fillna("").astype(str)
    df = df.merge(studies[["Sample", "study_accessions"]], on="Sample", how="left")
    df["study_accessions"] = df["study_accessions"].fillna("").astype(str)

    projects = df["study_accessions"].apply(lambda s: {p.strip() for p in s.split(";") if p.strip()})
    pmids = df["study"].apply(lambda s: {t for t in re.split(r"[;,\s]+", s) if t.isdigit() and len(t) >= 7})
    low = df["study"].str.lower()
    by_name = [sorted(n for n, pat in ARDAP_GLOBAL_NAME_PATTERNS.items() if re.search(pat, s)) for s in low]

    df["by_project"] = [sorted(ARDAP_GLOBAL_BIOPROJECTS[p] for p in ps & set(ARDAP_GLOBAL_BIOPROJECTS))
                        for ps in projects]
    df["by_pmid"] = [sorted(ARDAP_GLOBAL_PMIDS[t] for t in ts & set(ARDAP_GLOBAL_PMIDS)) for ts in pmids]
    df["by_name"] = by_name
    df["is_global"] = [bool(a or b or c) for a, b, c in zip(df.by_project, df.by_pmid, df.by_name, strict=True)]
    df["is_validation"] = [
        (ARDAP_VALIDATION_BIOPROJECT in ps) or (ARDAP_VALIDATION_PMID in ts) or bool(re.search(r"madden", s))
        for ps, ts, s in zip(projects, pmids, low, strict=True)
    ]
    # "we know where this genome came from": a study link in ENA, or any study string of our own
    df["attributable"] = [bool(ps) or bool(s.strip()) for ps, s in zip(projects, df["study"], strict=True)]
    return df


def strata_by_st(genomes: pd.DataFrame, st_of: dict[str, str],
                 out_of_cohort: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per ST → one row of :data:`STRATA` with the counts behind it, for the STs that have eligible genomes.

    ``out_of_cohort`` (``st_key, n_genomes, n_global, n_validation``) is the ARDaP-seen genomes this cohort does
    not hold, typed separately. Their counts decide the stratum alongside the cohort's own, so an ST ARDaP
    touched only outside the cohort is not called clean. An out-of-cohort ST with no eligible genome here has
    no row to demote and is simply absent.
    """
    df = genomes[genomes["Sample"].isin(st_of)].copy()
    df["st_key"] = df["Sample"].map(st_of)
    g = df.groupby("st_key").agg(
        n_genomes=("Sample", "size"), n_global=("is_global", "sum"), n_validation=("is_validation", "sum"),
        n_unattributable=("attributable", lambda s: int((~s).sum())),
        studies=("by_project", lambda v: ";".join(sorted({x for xs in v for x in xs}))),
    ).reset_index()
    oc = (out_of_cohort if out_of_cohort is not None else
          pd.DataFrame(columns=["st_key", "n_genomes", "n_global", "n_validation"]))
    oc = oc.rename(columns={"n_genomes": "n_out_of_cohort", "n_global": "n_out_of_cohort_global",
                            "n_validation": "n_out_of_cohort_validation"})
    cols = ["n_out_of_cohort", "n_out_of_cohort_global", "n_out_of_cohort_validation"]
    g = g.merge(oc[["st_key", *cols]], on="st_key", how="left")
    g[cols] = g[cols].astype("float64").fillna(0).astype(int)  # an empty merge gives object dtype
    g["stratum"] = [
        "ardap_global" if ng + og else "ardap_validation" if nv + ov else "unattributed" if nu else "clean"
        for ng, og, nv, ov, nu in zip(g.n_global, g.n_out_of_cohort_global, g.n_validation,
                                      g.n_out_of_cohort_validation, g.n_unattributable, strict=True)
    ]
    return g.sort_values(["stratum", "n_genomes"], ascending=[True, False]).reset_index(drop=True)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI: build the strata table and the two splitter inputs (see the module docstring)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--biosample-studies", type=Path, required=True, help="ena_biosample_studies output TSV")
    ap.add_argument("--cohort", type=Path, required=True, help="cohort.csv, for its study column")
    ap.add_argument("--qc", type=Path, required=True, help="genome_qc.csv (Sample, mlst_scheme, st)")
    ap.add_argument("--eligible", type=Path, default=None,
                    help="restrict to these genomes (a CSV with a Sample column); default is every QC row")
    ap.add_argument("--out-of-cohort-sts", type=Path, default=None,
                    help="ardap_out_of_cohort_sts.tsv (st_key, n_genomes, n_global, n_validation): the STs of "
                         "ARDaP-seen genomes this cohort does not hold. Without it `clean` is an upper bound")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    studies = pd.read_csv(args.biosample_studies, sep="\t", dtype=str, keep_default_na=False, comment="#")
    cohort = pd.read_csv(args.cohort, dtype=str, keep_default_na=False)
    qc = pd.read_csv(args.qc, dtype=str, keep_default_na=False)
    if args.eligible is not None:
        keep = set(pd.read_csv(args.eligible, dtype=str, keep_default_na=False)["Sample"])
        qc = qc[qc["Sample"].isin(keep)]
    # the SAME keying the splitter uses, so an st_key here is an st_key there
    st_of = dict(zip(qc["Sample"], _st_keys(qc["mlst_scheme"], qc["st"]), strict=True))

    oc = None
    if args.out_of_cohort_sts is not None:
        oc = pd.read_csv(args.out_of_cohort_sts, sep="\t", comment="#",
                         dtype={"st_key": str, "n_genomes": int, "n_global": int, "n_validation": int})
        logger.info("%d out-of-cohort STs (%d genomes, %d in ARDaP's tuning set) from %s",
                    len(oc), int(oc.n_genomes.sum()), int(oc.n_global.sum()), args.out_of_cohort_sts)

    genomes = classify_genomes(studies, cohort)
    missing = sorted(set(st_of) - set(genomes["Sample"]))
    if missing:
        logger.warning("%d genomes have an ST but no cohort row, so nothing can attribute them: %s",
                       len(missing), missing[:5])
    table = strata_by_st(genomes, st_of, oc)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "ardap_st_strata.tsv"
    out.write_text(table.to_csv(sep="\t", index=False, lineterminator="\n"))
    for stratum, name in (("clean", "ardap_clean_sts.tsv"), ("ardap_validation", "ardap_validation_sts.tsv")):
        keys = table.loc[table["stratum"] == stratum, "st_key"].tolist()
        (args.out_dir / name).write_text(
            f"# {stratum} STs, from ardap_st_strata.tsv — written by bacpredict.apps.pa.ardap_st_strata\n"
            + "".join(f"{k}\n" for k in keys))
        print(f"{name}: {len(keys)} STs")

    in_cohort = genomes[genomes["Sample"].isin(st_of)]
    print(f"\n{len(in_cohort)} genomes with an ST; {int(in_cohort.is_global.sum())} in ARDaP's tuning set, "
          f"{int(in_cohort.is_validation.sum())} ARDaP validation isolates, "
          f"{int((~in_cohort.attributable).sum())} attributable to no study at all")
    for key in ("by_project", "by_pmid", "by_name"):
        n = int(in_cohort[key].str.len().gt(0).sum())
        print(f"  reached by {key:<11}: {n} genomes")
    if oc is not None:
        demoted = int((table.n_global.eq(0) & table.n_out_of_cohort_global.gt(0)).sum())
        demoted_v = int((table.n_global.eq(0) & table.n_out_of_cohort_global.eq(0)
                         & table.n_validation.eq(0) & table.n_out_of_cohort_validation.gt(0)).sum())
        print(f"\nout-of-cohort genomes moved {demoted} STs into ardap_global and {demoted_v} into "
              f"ardap_validation that the cohort's own genomes alone would have left clean")
    print("\nper stratum:")
    print(table.groupby("stratum").agg(n_sts=("st_key", "size"), n_genomes=("n_genomes", "sum")).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
