r"""The PsA labels under EUCAST v15 against CLSI M100-Ed32, and ARDaP's calls read against each — descriptive.

A sensitivity read for the ARDaP comparison (PROJECT_STATE §3.9): ARDaP's catalogue was built against CLSI 2022 and
our labels are EUCAST v15, so a call that looks wrong under one may be right under the other. Both label sets come
from ``engine.ast_labels.build_binary_ast_labels`` over the same tests (``apps/pa/scripts/build_pa_ast_labels_clsi.sh``);
this module refuses unless the two manifests name identical inputs by md5, so the breakpoint table is the only
difference between them.

**The genomes** are rung 2's split tables, every split — the labelled genomes of record, as the CP-A report read
them (``ardap_calls_report.load_phenotypes``). Each genome's EUCAST label is its ``ast_label``; its CLSI label is the
CLSI build's per-(genome, drug) mean, kept only when it is 0 or 1. ARDaP's calls and the comparisons are made on the
genomes labelled under **both**, so only the label moves. This is not the holdout comparison (step E): nothing here is
fitted, and every split is read.

Writes into ``--out-dir``:

``label_flips.csv``        per drug: genomes in the split tables, how many CLSI labels (and why not), resistant
                           share under each standard on the genomes labelled under both, R→S and S→R flips, and
                           the share of each flip that ARDaP calls R.
``flips_by_mic.csv``       per drug × the genome's highest reported MIC: counts of each (EUCAST, CLSI) label pair,
                           so every flip traces to a breakpoint.
``ardap_by_standard.csv``  per drug × standard, on the genomes labelled under both: n, n_R, P(call R | R),
                           P(call R | S), balanced accuracy. ARDaP's I counts as S (David, 2026-12-01).
``rebuild_check.csv``      only with ``--eucast-rebuild-dir``: the labels of record rebuilt by today's code, cell by
                           cell; any difference is an error.

Example (CSD3; ``build_pa_ast_labels_clsi.sh compare`` runs this)::

    python -m bacpredict.apps.pa.compare_label_standards \
        --eucast-dir $AMR/processed/paeruginosa_cabbage_v2 \
        --clsi-dir   $AMR/processed/paeruginosa_cabbage_v2/labels_clsi_m100_ed32 \
        --split-dir  $AMR/processed/cross_species_psaonly_v2/splits \
        --ardap-calls $AMR/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9/ardap_calls.parquet \
        --out-dir    $AMR/processed/paeruginosa_cabbage_v2/labels_clsi_m100_ed32/comparison
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.apps.pa.ardap_calls_report import DRUGS, load_phenotypes


def manifest_inputs(label_dir: Path) -> dict[str, str]:
    """The ``inputs`` block (path → md5) of a label build's ``manifest.json``."""
    return json.loads((label_dir / "manifest.json").read_text())["inputs"]


def require_same_inputs(eucast_dir: Path, clsi_dir: Path) -> None:
    """Raise unless both builds read the same input files with the same md5s."""
    a, b = manifest_inputs(eucast_dir), manifest_inputs(clsi_dir)
    if a != b:
        raise ValueError(f"the two label builds read different inputs:\n  EUCAST {a}\n  CLSI   {b}")


def read_provenance(label_dir: Path) -> pd.DataFrame:
    """``label_provenance.csv`` for the 8 drugs: ``Sample, drug_ours, y`` (y the per-genome mean)."""
    p = pd.read_csv(label_dir / "label_provenance.csv", dtype={"Sample": str},
                    usecols=["Sample", "drug", "y", "n_called"])
    p = p[p["drug"].isin(DRUGS)].rename(columns={"drug": "drug_ours"})
    return p.reset_index(drop=True)


def rebuild_check(record: pd.DataFrame, rebuild: pd.DataFrame) -> pd.DataFrame:
    """Per drug: cells in each, cells only in one, cells whose label or call count differs. Raises on any difference."""
    m = record.merge(rebuild, on=["Sample", "drug_ours"], how="outer", suffixes=("_record", "_rebuild"),
                     indicator=True)
    same_y = np.isclose(m["y_record"], m["y_rebuild"], equal_nan=True)
    m["differs"] = m["_merge"].ne("both") | ~same_y | m["n_called_record"].ne(m["n_called_rebuild"])
    out = m.groupby("drug_ours").agg(n_record=("y_record", "size"), n_only_one=("_merge", lambda s: int(s.ne("both").sum())),
                                     n_differ=("differs", "sum")).reset_index()
    if out["n_differ"].any():
        raise ValueError(f"the labels of record do not rebuild with today's code:\n{out.to_string(index=False)}")
    return out


def highest_mic(called: pd.DataFrame) -> pd.DataFrame:
    """Per (Sample, drug_ours): the highest reported MIC (mg/L) among tests the rule read as an MIC, with its sign."""
    t = called[called["basis"].isin(["mic", "mic_undecided"]) & called["mic_value"].notna()]
    t = t.sort_values("mic_value").drop_duplicates(["Sample", "drug"], keep="last")
    return t.rename(columns={"drug": "drug_ours"})[["Sample", "drug_ours", "mic_sign", "mic_value"]].rename(
        columns={"mic_sign": "mic_max_sign", "mic_value": "mic_max"})


def paired_labels(pheno: pd.DataFrame, clsi: pd.DataFrame, calls: pd.DataFrame | None,
                  mic: pd.DataFrame | None) -> pd.DataFrame:
    """One row per split-table genome × drug: EUCAST label, CLSI label (NaN unless 0/1), ARDaP's call, highest MIC."""
    d = pheno.assign(eucast=pheno["phenotype"].map({"R": 1, "S": 0}))
    c = clsi.assign(clsi=clsi["y"].where(clsi["y"].isin([0, 1])))
    d = d.merge(c[["Sample", "drug_ours", "y", "clsi"]].rename(columns={"y": "clsi_mean"}),
                on=["Sample", "drug_ours"], how="left")
    if calls is not None:
        d = d.merge(calls[["Sample", "drug", "status"]], on=["Sample", "drug"], how="left")
    if mic is not None:
        d = d.merge(mic, on=["Sample", "drug_ours"], how="left")
    return d


def label_flips(d: pd.DataFrame, clsi: pd.DataFrame) -> pd.DataFrame:
    """Per drug: how the CLSI labels sit against the EUCAST labels of record (see the module docstring)."""
    split_genomes = set(d["Sample"])
    rows = []
    for (drug, abbr), g in d.groupby(["drug_ours", "drug"], sort=False):
        both = g[g["clsi"].notna()]
        r2s, s2r = both[(both.eucast == 1) & (both.clsi == 0)], both[(both.eucast == 0) & (both.clsi == 1)]
        outside = clsi[(clsi["drug_ours"] == drug) & clsi["y"].isin([0, 1]) & clsi["Sample"].isin(split_genomes)
                       & ~clsi["Sample"].isin(g["Sample"])]
        row = {"drug": abbr, "drug_ours": drug, "n_split": len(g), "n_both": len(both),
               "n_no_clsi_label": int(g["clsi_mean"].isna().sum()),
               "n_clsi_conflict": int((g["clsi_mean"].notna() & g["clsi"].isna()).sum()),
               "n_clsi_only_outside_split": len(outside),
               "R_share_eucast": both["eucast"].mean(), "R_share_clsi": both["clsi"].mean(),
               "n_R_to_S": len(r2s), "n_S_to_R": len(s2r)}
        if "status" in g:
            row["ardap_callR_of_R_to_S"] = r2s["status"].eq("R").mean() if len(r2s) else np.nan
            row["ardap_callR_of_S_to_R"] = s2r["status"].eq("R").mean() if len(s2r) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def flips_by_mic(d: pd.DataFrame) -> pd.DataFrame:
    """Per drug × highest MIC (sign + value; ``none`` for a label with no MIC): counts of each (EUCAST, CLSI) pair."""
    both = d[d["clsi"].notna()].copy()
    both["mic_max"] = both["mic_max_sign"].fillna("").astype(str) + both["mic_max"].map(
        lambda v: "none" if pd.isna(v) else f"{v:g}")
    both["pair"] = "E" + both["eucast"].astype(int).astype(str) + "_C" + both["clsi"].astype(int).astype(str)
    t = both.pivot_table(index=["drug", "mic_max"], columns="pair", values="Sample", aggfunc="size", fill_value=0)
    t = t.reindex(columns=["E0_C0", "E0_C1", "E1_C0", "E1_C1"], fill_value=0).reset_index()
    t["_v"] = pd.to_numeric(t["mic_max"].str.lstrip("<>="), errors="coerce")
    return t.sort_values(["drug", "_v", "mic_max"]).drop(columns="_v").reset_index(drop=True)


def ardap_by_standard(d: pd.DataFrame) -> pd.DataFrame:
    """Per drug × standard on genomes labelled under both: ARDaP's call (I counted S) against the label."""
    both = d[d["clsi"].notna()]
    call_r = both["status"].eq("R")
    rows = []
    for standard in ("eucast", "clsi"):
        y = both[standard].astype(int)
        for abbr, idx in both.groupby("drug", sort=False).groups.items():
            yy, cc = y.loc[idx], call_r.loc[idx]
            sens = cc[yy == 1].mean() if (yy == 1).any() else np.nan
            fpr = cc[yy == 0].mean() if (yy == 0).any() else np.nan
            rows.append({"drug": abbr, "standard": standard, "n": len(idx), "n_R": int(yy.sum()),
                         "p_callR_given_R": sens, "p_callR_given_S": fpr, "balanced_accuracy": (sens + 1 - fpr) / 2})
    return pd.DataFrame(rows).sort_values(["drug", "standard"], ascending=[True, False]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eucast-dir", type=Path, required=True, help="the labels of record (EUCAST v15 build)")
    ap.add_argument("--clsi-dir", type=Path, required=True, help="the CLSI M100-Ed32 build of the same tests")
    ap.add_argument("--split-dir", type=Path, required=True, help="rung 2's <drug>_split.csv tables")
    ap.add_argument("--ardap-calls", type=Path, default=None, help="ardap_calls.parquet (calls of record)")
    ap.add_argument("--eucast-rebuild-dir", type=Path, default=None,
                    help="the EUCAST build redone by today's code; every cell must equal the record's")
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)

    require_same_inputs(a.eucast_dir, a.clsi_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    record, clsi = read_provenance(a.eucast_dir), read_provenance(a.clsi_dir)
    if a.eucast_rebuild_dir is not None:
        require_same_inputs(a.eucast_dir, a.eucast_rebuild_dir)
        rebuild_check(record, read_provenance(a.eucast_rebuild_dir)).to_csv(a.out_dir / "rebuild_check.csv",
                                                                           index=False)
    pheno = load_phenotypes(a.split_dir)
    # the split tables' labels are the record's — read back, never assumed
    chk = pheno.merge(record, on=["Sample", "drug_ours"], how="left")
    bad = chk["y"].ne(chk["phenotype"].map({"R": 1.0, "S": 0.0}))
    if bad.any():
        raise ValueError(f"{int(bad.sum())} split-table labels disagree with {a.eucast_dir}/label_provenance.csv")
    calls = None
    if a.ardap_calls is not None:
        calls = pd.read_parquet(a.ardap_calls, columns=["Sample", "drug", "status"])
    called = pd.read_parquet(a.clsi_dir / "ast_tests_called.parquet",
                             columns=["Sample", "drug", "basis", "mic_sign", "mic_value"])
    d = paired_labels(pheno, clsi, calls, highest_mic(called))
    tables = {"label_flips": label_flips(d, clsi), "flips_by_mic": flips_by_mic(d)}
    if calls is not None:
        missing = d["status"].isna().sum()
        if missing:
            raise ValueError(f"{missing} labelled genome × drug rows have no ARDaP call")
        tables["ardap_by_standard"] = ardap_by_standard(d)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        for name, t in tables.items():
            t.to_csv(a.out_dir / f"{name}.csv", index=False)
            if name != "flips_by_mic":
                print(f"\n{name}\n{t.to_string(index=False)}")
    print(f"\nwrote {', '.join(tables)} → {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
