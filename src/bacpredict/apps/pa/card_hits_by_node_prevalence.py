"""What a node-prevalence floor would drop: every CARD hit mapped to its Nuna node.

The two-layer gene head fits one head per Nuna node and needs a node floor, because a head fitted on a
handful of carriers is noise. The floor of record is **train prevalence above 1 %** (``PROJECT_STATE.md``
§6, 2026-12-17). This module measures what that floor costs in determinant terms: it takes every RGI call
in the cohort, locates the CDS the call sits on, reads that protein's Nuna node, and reports the calls and
the carriers by the node's train prevalence.

**The node is the unit, not the CARD family and not the allele.** A catalogue splits one transferred gene
into dozens of named subvariants — ``blaCTX-M-15``, ``blaCTX-M-27``, … — each of them rare on its own.
Nuna is supposed to put them in one node, which is then as common as the gene is. So a determinant's own
rarity says nothing about whether the floor drops it, and the question this module exists to answer is the
other one: **where does the grouping fail**, leaving a gene the cohort carries scattered over nodes that are
each too small to fit a head on.

That gives the two causes a dropped determinant can have, which the read-out separates by construction:

``rare``
    the gene itself is carried by under 1 % of train genomes. No clustering can lift it over the floor,
    and no head fitted on that many carriers would be worth having.
``fragmented``
    the gene is carried by **over** 1 % of train genomes, but its copies are spread over nodes that are each
    under it. This is the failure the floor would actually cost us, and it is the number to read first.

Stages (each writes its own artifact, so a later one can be re-run without redoing the first):

====================  =========================================================================
``locate``            RGI call → Bakta CDS ``flat_index`` by contig + coordinate overlap
``nodes``             ``flat_index`` → ``node_id``, plus per-drug train prevalence per node
``tabulate``          the read-out tables, per drug and per CARD gene family
``verify-contigs``    the contig-name → ``contig_idx`` assumption, checked against the GFF3s
====================  =========================================================================

⚠ **The one assumption, and why it is checked.** The protein store records a contig only as ``contig_idx``,
its encounter order in the Bakta GFF3; RGI names contigs ``<Sample>.contig00001``. This module maps the
name to ``contig_idx = <number> - 1`` and then checks it three ways rather than trusting it: the share of
calls that find any CDS at all, the three verified ciprofloxacin node ids (*gyrA* 1762, *parC* 2204,
*gyrB* 3116 — ``apps/pa/CLAUDE.md``), and ``verify-contigs``, which re-reads the GFF3s of a sample of
genomes and rebuilds the mapping from encounter order. A wrong mapping cannot survive any of the three.

The store must be ``processed/{protein_sequences,esm}_with_pseudogenes`` — the one the Nuna PsA build is
defined on. ``flat_index`` is a row offset, so a store built under different filters is not index-compatible
with the assignment parquet and every node id would be wrong without anything raising.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import random
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from bacpredict.engine.ref_catalogues.card_rgi_ceiling import (
    DRUG_CARD_ANTIBIOTICS,
    DRUG_CARD_CLASSES,
)
from bacpredict.engine.splits.load_splits import load_splits

logger = logging.getLogger(__name__)

# The node floor of record (PROJECT_STATE §6, 2026-12-17: "limit to nodes with 1% in first instance").
FLOOR = 0.01
# Bands the read-out reports, so the sensitivity to the floor is visible instead of assumed.
BANDS = ((0.01, "ge_1pct"), (0.001, "1e-3_to_1pct"), (0.0, "lt_1e-3"))
# Verified by PAO1 coordinate in both reference genomes, one-to-one in both directions (apps/pa/CLAUDE.md).
KNOWN_NODES = {"gyrA": 1762, "parC": 2204, "gyrB": 3116}
# A call must overlap the CDS it is assigned to by at least this share of the shorter of the two.
MIN_OVERLAP_FRAC = 0.5
RGI_COLUMNS = ["Sample", "Contig", "Start", "Stop", "Cut_Off", "Model_type", "Best_Hit_ARO",
               "AMR Gene Family", "Drug Class", "Antibiotic", "SNPs_in_Best_Hit_ARO"]


def _contig_position(contig: str) -> int:
    """``'SAMEA123.contig00007'`` → ``6``, the 0-based encounter position the store is keyed on."""
    return int(contig.rsplit(".contig", 1)[1]) - 1


def flat_cds_frame(protein_parquet: Path) -> pd.DataFrame:
    """One row per CDS of one genome: ``contig_pos, start, end, gene_name, flat_index``.

    ``flat_index`` is the row offset in the flattened protein list — contigs in the order the parquet's
    outer lists hold them, genes in the order within each contig. That is the order the embedding store
    and the Nuna assignment are both defined on.
    """
    row = pd.read_parquet(protein_parquet).iloc[0]
    contig_idx, starts, ends, genes = row["contig_idx"], row["start"], row["end"], row["gene_name"]
    if list(contig_idx) != list(range(len(contig_idx))):
        raise ValueError(f"{protein_parquet.name}: contig_idx is not 0..n-1; flat order is not reconstructable")
    frames = []
    offset = 0
    for pos in range(len(contig_idx)):
        n = len(starts[pos])
        frames.append(pd.DataFrame({
            "contig_pos": np.full(n, pos, dtype=np.int32),
            "start": np.asarray(starts[pos], dtype=np.int64),
            "end": np.asarray(ends[pos], dtype=np.int64),
            "gene_name": np.asarray(genes[pos], dtype=object),
            "flat_index": np.arange(offset, offset + n, dtype=np.int32),
        }))
        offset += n
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["contig_pos", "start", "end", "gene_name", "flat_index"])


def locate_calls(calls: pd.DataFrame, cds: pd.DataFrame) -> pd.DataFrame:
    """Assign each RGI call of one genome to the CDS it overlaps most.

    RGI calls genes itself, on the same contigs Bakta annotated, so the join is a coordinate overlap on
    the same sequence — not a name match. A call that overlaps no CDS, or overlaps its best one by less
    than :data:`MIN_OVERLAP_FRAC` of the shorter of the two, keeps ``flat_index = -1``: it is a real call
    with no embedding row, and it has to stay countable rather than be dropped.
    """
    out_idx = np.full(len(calls), -1, dtype=np.int64)
    out_frac = np.zeros(len(calls), dtype=np.float64)
    out_gene = np.full(len(calls), "", dtype=object)
    by_contig = dict(cds.groupby("contig_pos", sort=False).__iter__())
    for i, (pos, lo, hi) in enumerate(zip(calls["contig_pos"].to_numpy(), calls["Start"].to_numpy(),
                                          calls["Stop"].to_numpy(), strict=True)):
        g = by_contig.get(pos)
        if g is None:
            continue
        cs, ce = g["start"].to_numpy(), g["end"].to_numpy()
        overlap = np.minimum(hi, ce) - np.maximum(lo, cs) + 1
        j = int(np.argmax(overlap))
        if overlap[j] <= 0:
            continue
        shorter = min(hi - lo + 1, ce[j] - cs[j] + 1)
        frac = float(overlap[j]) / float(shorter) if shorter > 0 else 0.0
        if frac < MIN_OVERLAP_FRAC:
            continue
        out_idx[i] = int(g["flat_index"].to_numpy()[j])
        out_frac[i] = frac
        out_gene[i] = g["gene_name"].to_numpy()[j]
    return calls.assign(flat_index=out_idx, overlap_frac=out_frac, cds_gene_name=out_gene)


def _locate_one(args: tuple[str, pd.DataFrame, str]) -> pd.DataFrame:
    sample, calls, store = args
    try:
        cds = flat_cds_frame(Path(store) / f"{sample}_protein_sequences.parquet")
    except Exception as exc:  # noqa: BLE001 - a genome with no readable store row is reported, not fatal
        logger.warning("%s: %s", sample, exc)
        return calls.assign(flat_index=-1, overlap_frac=0.0, cds_gene_name="", n_cds=0)
    return locate_calls(calls, cds).assign(n_cds=len(cds))


def stage_locate(rgi_parquet: Path, store: Path, out: Path, workers: int) -> pd.DataFrame:
    """Map every RGI call to a CDS ``flat_index`` and write the per-call table."""
    calls = pd.read_parquet(rgi_parquet, columns=RGI_COLUMNS)
    calls["Start"] = calls["Start"].astype(np.int64)
    calls["Stop"] = calls["Stop"].astype(np.int64)
    lo = np.minimum(calls["Start"], calls["Stop"])
    hi = np.maximum(calls["Start"], calls["Stop"])
    calls["Start"], calls["Stop"] = lo, hi
    calls["contig_pos"] = calls["Contig"].map(_contig_position).astype(np.int32)
    logger.info("%d calls over %d genomes", len(calls), calls["Sample"].nunique())
    jobs = [(s, g.reset_index(drop=True), str(store)) for s, g in calls.groupby("Sample", sort=True)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        located = list(pool.map(_locate_one, jobs, chunksize=16))
    df = pd.concat(located, ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    hit = (df["flat_index"] >= 0).mean()
    logger.info("located %.4f of calls on a CDS -> %s", hit, out)
    return df


def _assignment_arrays(assignment_parquet: Path) -> tuple[pd.Index, np.ndarray, np.ndarray, np.ndarray]:
    """``(genomes, genome_code, flat_index, node_id)`` for the whole assignment, as flat arrays."""
    cols = pd.read_parquet(assignment_parquet, columns=["genome_id", "flat_index", "node_id"])
    gid = cols["genome_id"].astype("category")
    return (gid.cat.categories, gid.cat.codes.to_numpy(np.int32),
            cols["flat_index"].to_numpy(np.int32), cols["node_id"].to_numpy(np.int32))


_KEY_MULT = np.int64(1_000_000)


def _keys(codes: np.ndarray, flat: np.ndarray) -> np.ndarray:
    return codes.astype(np.int64) * _KEY_MULT + flat.astype(np.int64)


def node_prevalence(codes: np.ndarray, nodes: np.ndarray, keep: np.ndarray) -> pd.Series:
    """Prevalence of each node over the genomes ``keep`` marks: the share carrying at least one copy.

    ``keep`` is a boolean over the assignment rows. The denominator is the number of distinct genomes
    among those rows, so it is the genome set asked for and not the whole cohort.
    """
    c, n = codes[keep], nodes[keep]
    pairs = np.unique(c.astype(np.int64) * _KEY_MULT + n.astype(np.int64))
    node_of_pair = (pairs % _KEY_MULT).astype(np.int32)
    uniq, counts = np.unique(node_of_pair, return_counts=True)
    denom = len(np.unique(c))
    return pd.Series(counts / denom, index=pd.Index(uniq, name="node_id"), name="prevalence")


def stage_nodes(located: Path, assignment_parquet: Path, splits_dir: Path, out_dir: Path,
                drugs: list[str]) -> None:
    """Attach ``node_id`` to every located call, and write per-drug node prevalence."""
    df = pd.read_parquet(located)
    genomes, codes, flat, nodes = _assignment_arrays(assignment_parquet)
    logger.info("assignment: %d rows, %d genomes, %d nodes", len(codes), len(genomes), len(np.unique(nodes)))
    order = np.argsort(_keys(codes, flat), kind="stable")
    sorted_keys = _keys(codes, flat)[order]
    sorted_nodes = nodes[order]

    code_of = pd.Series(np.arange(len(genomes), dtype=np.int32), index=genomes)
    call_code = df["Sample"].map(code_of).to_numpy()
    want = df["flat_index"].to_numpy() >= 0
    want &= ~pd.isna(call_code)
    node_id = np.full(len(df), -1, dtype=np.int64)
    if want.any():
        k = _keys(call_code[want].astype(np.int32), df["flat_index"].to_numpy()[want])
        pos = np.searchsorted(sorted_keys, k)
        ok = (pos < len(sorted_keys)) & (sorted_keys[np.minimum(pos, len(sorted_keys) - 1)] == k)
        idx = np.flatnonzero(want)
        node_id[idx[ok]] = sorted_nodes[pos[ok]]
    df["node_id"] = node_id
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "card_calls_with_nodes.parquet", index=False)

    prev_rows = []
    for drug in drugs:
        table = splits_dir / f"{drug}_split.csv"
        if not table.exists():
            logger.warning("no split table for %s", drug)
            continue
        _labels, train_ids, _val, _hold = load_splits(table)
        train = set(train_ids)
        keep = np.isin(codes, code_of.reindex(sorted(train)).dropna().to_numpy().astype(np.int32))
        prev = node_prevalence(codes, nodes, keep)
        prev_rows.append(prev.rename("prevalence").reset_index().assign(drug=drug, n_train=len(train)))
        logger.info("%s: %d train genomes, %d nodes, %d at or above the floor",
                    drug, len(train), len(prev), int((prev >= FLOOR).sum()))
    pd.concat(prev_rows, ignore_index=True).to_parquet(out_dir / "node_prevalence_by_drug.parquet", index=False)

    cohort = node_prevalence(codes, nodes, np.ones(len(codes), dtype=bool))
    cohort.reset_index().assign(n_genomes=len(genomes)).to_parquet(
        out_dir / "node_prevalence_cohort.parquet", index=False)


def drug_mask(calls: pd.DataFrame, drug: str) -> np.ndarray:
    """The ceiling's own rule: a call counts for a drug if its ``Drug Class`` or ``Antibiotic`` says so."""
    classes = {c.lower() for c in DRUG_CARD_CLASSES[drug]}
    abx = {a.lower() for a in DRUG_CARD_ANTIBIOTICS[drug]}

    def toks(s: pd.Series) -> pd.Series:
        return s.fillna("").str.lower().str.split(";").map(lambda xs: {x.strip() for x in xs if x.strip()})

    return (toks(calls["Drug Class"]).map(lambda t: bool(t & classes))
            | toks(calls["Antibiotic"]).map(lambda t: bool(t & abx))).to_numpy()


def band_of(prev: float) -> str:
    """Which reporting band a node prevalence falls in; ``unassigned`` for a call with no node."""
    if prev < 0:
        return "unassigned"
    for cut, name in BANDS:
        if prev >= cut:
            return name
    return "lt_1e-3"


def tabulate_drug(calls: pd.DataFrame, prev: pd.Series, n_train: int, train: set[str]) -> tuple[pd.DataFrame,
                                                                                                pd.DataFrame]:
    """``(per-family table, per-band summary)`` for one drug, over that drug's train genomes only.

    Everything is counted on **train**, because that is the set the floor is applied to and the set a
    layer-1 head is fitted on. A call in a holdout genome says nothing about whether the head exists.
    """
    c = calls[calls["Sample"].isin(train)].copy()
    c["node_prevalence"] = c["node_id"].map(prev).fillna(-1.0)
    c.loc[c["node_id"] < 0, "node_prevalence"] = -1.0
    c["band"] = c["node_prevalence"].map(band_of)

    bands = (c.groupby("band").agg(n_calls=("Sample", "size"), n_carriers=("Sample", "nunique"))
             .reindex([n for _, n in BANDS] + ["unassigned"]).fillna(0).astype(int).reset_index())
    bands["share_of_calls"] = bands["n_calls"] / max(len(c), 1)

    rows = []
    for fam, g in c.groupby("AMR Gene Family"):
        carriers = g["Sample"].nunique()
        placed = g[g["node_id"] >= 0]
        nodes = placed["node_id"].value_counts()
        top = int(nodes.index[0]) if len(nodes) else -1
        top_prev = float(prev.get(top, -1.0)) if top >= 0 else -1.0
        kept = placed[placed["node_prevalence"] >= FLOOR]
        rows.append({
            "amr_gene_family": fam,
            "n_calls": len(g), "n_carriers": carriers, "carrier_prevalence": carriers / max(n_train, 1),
            "n_alleles": g["Best_Hit_ARO"].nunique(),
            "n_nodes": int(len(nodes)), "n_unassigned_calls": int((g["node_id"] < 0).sum()),
            "top_node": top, "top_node_prevalence": top_prev,
            "top_node_share_of_calls": float(nodes.iloc[0] / len(g)) if len(nodes) else 0.0,
            "n_nodes_at_floor": int((placed.drop_duplicates("node_id")["node_prevalence"] >= FLOOR).sum()),
            "calls_kept_at_floor": int(len(kept)),
            "carriers_kept_at_floor": int(kept["Sample"].nunique()),
        })
    fam = pd.DataFrame(rows).sort_values("n_carriers", ascending=False, ignore_index=True)
    fam["share_calls_kept"] = fam["calls_kept_at_floor"] / fam["n_calls"]
    # The two causes of a loss, kept apart: a gene the cohort barely carries, against one it carries
    # that the clustering did not hold together.
    fam["verdict"] = np.where(
        fam["share_calls_kept"] >= 0.5, "kept",
        np.where(fam["carrier_prevalence"] < FLOOR, "rare", "fragmented"))
    return fam, bands


def stage_tabulate(nodes_dir: Path, splits_dir: Path, out_dir: Path, drugs: list[str]) -> None:
    """Write the per-drug band summary, the per-family tables and the headline CSV."""
    calls = pd.read_parquet(nodes_dir / "card_calls_with_nodes.parquet")
    prev_all = pd.read_parquet(nodes_dir / "node_prevalence_by_drug.parquet")
    out_dir.mkdir(parents=True, exist_ok=True)
    head, band_rows = [], []
    for drug in drugs:
        p = prev_all[prev_all["drug"] == drug]
        if p.empty:
            continue
        prev = p.set_index("node_id")["prevalence"]
        n_train = int(p["n_train"].iloc[0])
        _labels, train_ids, _val, _hold = load_splits(splits_dir / f"{drug}_split.csv")
        train = set(train_ids)
        sub = calls[drug_mask(calls, drug)]
        fam, bands = tabulate_drug(sub, prev, n_train, train)
        fam.to_csv(out_dir / f"card_families_by_node_prevalence_{drug}.csv", index=False)
        band_rows.append(bands.assign(drug=drug))
        kept = int(fam["calls_kept_at_floor"].sum())
        total = int(fam["n_calls"].sum())
        head.append({
            "drug": drug, "n_train": n_train, "n_calls_train": total,
            "n_calls_kept_at_1pct": kept, "share_calls_kept": kept / max(total, 1),
            "n_families": len(fam),
            "n_families_kept": int((fam["verdict"] == "kept").sum()),
            "n_families_rare": int((fam["verdict"] == "rare").sum()),
            "n_families_fragmented": int((fam["verdict"] == "fragmented").sum()),
            "n_carriers_lost_to_fragmentation": int(
                fam.loc[fam["verdict"] == "fragmented", "n_carriers"].sum()),
        })
    pd.concat(band_rows, ignore_index=True).to_csv(out_dir / "card_calls_by_node_prevalence_band.csv",
                                                   index=False)
    pd.DataFrame(head).to_csv(out_dir / "card_node_floor_headline.csv", index=False)
    logger.info("wrote %s", out_dir / "card_node_floor_headline.csv")


def stage_check(nodes_dir: Path, out_dir: Path) -> dict:
    """The three verified node ids, read back through the whole join. A wrong contig map fails here."""
    calls = pd.read_parquet(nodes_dir / "card_calls_with_nodes.parquet")
    report = {"located_share": float((calls["flat_index"] >= 0).mean()),
              "node_share": float((calls["node_id"] >= 0).mean())}
    for gene, node in KNOWN_NODES.items():
        hit = calls[calls["Best_Hit_ARO"].str.lower().str.contains(gene.lower(), na=False)
                    & (calls["node_id"] >= 0)]
        report[gene] = {"n_calls": int(len(hit)), "expected_node": node,
                        "share_on_expected_node": float((hit["node_id"] == node).mean()) if len(hit) else None,
                        "modal_node": int(hit["node_id"].mode().iloc[0]) if len(hit) else None}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "join_check.json").write_text(json.dumps(report, indent=2))
    logger.info("join check: %s", json.dumps(report))
    return report


def gff_contig_order(gff_gz: Path) -> list[str]:
    """The seqids of a Bakta GFF3 in CDS encounter order — what ``contig_idx`` actually counts."""
    seen: list[str] = []
    mark = set()
    with gzip.open(gff_gz, "rt") as fh:
        for line in fh:
            if line.startswith("##FASTA"):
                break
            if line.startswith("#"):
                continue
            f = line.split("\t")
            if len(f) > 2 and f[2] == "CDS" and f[0] not in mark:
                mark.add(f[0])
                seen.append(f[0])
    return seen


def stage_verify_contigs(bakta_dir: Path, store: Path, out_dir: Path, n: int, seed: int) -> dict:
    """Check ``contig_idx = <contig number> - 1`` against the GFF3s of a random sample of genomes."""
    samples = sorted(p.name.split("_protein_sequences")[0] for p in store.glob("*_protein_sequences.parquet"))
    rng = random.Random(seed)
    pick = rng.sample(samples, min(n, len(samples)))
    bad, checked, missing = [], 0, 0
    for s in pick:
        gff = bakta_dir / f"{s}.bakta.gff3.gz"
        if not gff.exists():
            missing += 1
            continue
        order = gff_contig_order(gff)
        if any(_contig_position(c) != i for i, c in enumerate(order)):
            bad.append(s)
        checked += 1
    report = {"n_sampled": len(pick), "n_checked": checked, "n_missing_gff": missing,
              "n_mismatched": len(bad), "mismatched": bad[:20], "seed": seed}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "contig_order_check.json").write_text(json.dumps(report, indent=2))
    logger.info("contig order check: %s", json.dumps(report))
    return report


def main(argv: list[str] | None = None) -> None:
    """CLI. ``--stage`` runs one step; the artifacts chain through ``--out-dir``."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True,
                   choices=["locate", "nodes", "tabulate", "check", "verify-contigs", "all"])
    p.add_argument("--rgi-parquet", type=Path)
    p.add_argument("--store", type=Path, help="processed/protein_sequences_with_pseudogenes")
    p.add_argument("--assignment", type=Path, help="the Nuna assignment parquet")
    p.add_argument("--splits-dir", type=Path)
    p.add_argument("--bakta-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--drugs", nargs="*", default=sorted(DRUG_CARD_CLASSES))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--verify-n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    located = a.out_dir / "card_calls_located.parquet"
    if a.stage in ("locate", "all"):
        stage_locate(a.rgi_parquet, a.store, located, a.workers)
    if a.stage in ("nodes", "all"):
        stage_nodes(located, a.assignment, a.splits_dir, a.out_dir, a.drugs)
    if a.stage in ("check", "all"):
        stage_check(a.out_dir, a.out_dir)
    if a.stage in ("tabulate", "all"):
        stage_tabulate(a.out_dir, a.splits_dir, a.out_dir, a.drugs)
    if a.stage in ("verify-contigs", "all"):
        stage_verify_contigs(a.bakta_dir, a.store, a.out_dir, a.verify_n, a.seed)
    (a.out_dir / "manifest.json").write_text(json.dumps({
        "stage": a.stage, "when": datetime.now(timezone.utc).isoformat(), "floor": FLOOR,
        "min_overlap_frac": MIN_OVERLAP_FRAC, "drugs": a.drugs,
        "inputs": {k: str(v) for k, v in vars(a).items() if isinstance(v, Path)},
    }, indent=2))


if __name__ == "__main__":
    main()
