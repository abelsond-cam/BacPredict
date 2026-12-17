"""The joins the CARD-hit → Nuna-node read-out rests on, pinned on built data.

Each test fixes one thing that would be silently wrong rather than loud: the flat index a store row is
addressed by, the overlap that decides which CDS a call sits on, the denominator a prevalence is taken
over, and the rare-vs-fragmented verdict the whole read-out turns on.
"""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa.card_hits_by_node_prevalence import (
    FLOOR,
    band_of,
    contig_map_reproduces_store,
    flat_cds_frame,
    gff_cds_counts,
    gff_contig_index,
    locate_calls,
    node_prevalence,
    tabulate_drug,
)


def _write_store(tmp_path, sample="SAMEA1", contigs=((100, 200, "gyrA"), ), second=((10, 50, "x"), )):
    """A one-genome protein parquet in the store's nested shape: lists per contig, genes within."""
    groups = [contigs, second]
    df = pd.DataFrame([{
        "sample_id": sample,
        "contig_idx": np.arange(len(groups)),
        "gene_name": [[g[2] for g in grp] for grp in groups],
        "start": [[g[0] for g in grp] for grp in groups],
        "end": [[g[1] for g in grp] for grp in groups],
        "protein_id": [[None for _ in grp] for grp in groups],
        "protein_sequence": [["M" for _ in grp] for grp in groups],
    }])
    path = tmp_path / f"{sample}_protein_sequences.parquet"
    df.to_parquet(path, index=False)
    return path


def _write_gff(tmp_path, rows, name="S.bakta.gff3.gz"):
    """A minimal Bakta-shaped GFF3: ``rows`` is (seqid, feature_type) in file order, then a ##FASTA block."""
    path = tmp_path / name
    body = "##gff-version 3\n"
    for seqid, kind in rows:
        body += f"{seqid}\tBakta\t{kind}\t1\t99\t.\t+\t0\tID=x\n"
    body += "##FASTA\n>S.contig00001\nACGT\n"
    with gzip.open(path, "wt") as fh:
        fh.write(body)
    return path


def test_gff_contig_index_is_cds_encounter_order_not_the_contig_number(tmp_path):
    gff = _write_gff(tmp_path, [("S.contig00001", "CDS"), ("S.contig00002", "tRNA"),
                                ("S.contig00003", "CDS"), ("S.contig00007", "CDS")])
    assert gff_contig_index(gff) == {"S.contig00001": 0, "S.contig00003": 1, "S.contig00007": 2}


def test_gff_cds_counts_ignores_other_features_and_the_fasta_block(tmp_path):
    gff = _write_gff(tmp_path, [("S.contig00001", "CDS"), ("S.contig00001", "CDS"),
                                ("S.contig00001", "tRNA"), ("S.contig00003", "CDS")])
    assert gff_cds_counts(gff) == {"S.contig00001": 2, "S.contig00003": 1}


def test_contig_map_must_rebuild_the_store(tmp_path):
    """A map with the right contigs but the wrong CDS counts is refused: it is not the store's key."""
    cds = flat_cds_frame(_write_store(tmp_path, contigs=((1, 9, "a"), (20, 29, "b")), second=((5, 15, "c"), )))
    index = {"S.contig00001": 0, "S.contig00004": 1}
    assert contig_map_reproduces_store(index, {"S.contig00001": 2, "S.contig00004": 1}, cds)
    assert not contig_map_reproduces_store(index, {"S.contig00001": 1, "S.contig00004": 2}, cds)
    assert not contig_map_reproduces_store({"S.contig00001": 0}, {"S.contig00001": 2}, cds)


def test_flat_index_counts_across_contigs_in_order(tmp_path):
    """flat_index is a row offset over the whole genome, not a per-contig one."""
    path = _write_store(tmp_path, contigs=((1, 9, "a"), (20, 29, "b")), second=((5, 15, "c"), ))
    cds = flat_cds_frame(path)
    assert list(cds["flat_index"]) == [0, 1, 2]
    assert list(cds["contig_pos"]) == [0, 0, 1]
    assert list(cds["gene_name"]) == ["a", "b", "c"]


def test_flat_cds_refuses_a_store_row_whose_contig_idx_is_not_the_order(tmp_path):
    """A reordered contig_idx would silently shift every flat_index, so it must raise."""
    df = pd.DataFrame([{
        "sample_id": "S", "contig_idx": np.array([1, 0]), "gene_name": [["a"], ["b"]],
        "start": [[1], [1]], "end": [[9], [9]], "protein_id": [[None], [None]],
        "protein_sequence": [["M"], ["M"]],
    }])
    p = tmp_path / "S_protein_sequences.parquet"
    df.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="not reconstructable"):
        flat_cds_frame(p)


def _calls(rows):
    return pd.DataFrame(rows, columns=["Sample", "contig_pos", "Start", "Stop"])


def test_locate_picks_the_most_overlapping_cds_on_the_same_contig(tmp_path):
    cds = flat_cds_frame(_write_store(tmp_path, contigs=((100, 200, "a"), (205, 400, "b")),
                                      second=((100, 200, "wrong_contig"), )))
    got = locate_calls(_calls([("SAMEA1", 0, 210, 395)]), cds)
    assert got["flat_index"].iloc[0] == 1
    assert got["cds_gene_name"].iloc[0] == "b"


def test_locate_does_not_reach_across_contigs(tmp_path):
    """The same coordinates on another contig are a different gene; a contig-blind join would take them."""
    cds = flat_cds_frame(_write_store(tmp_path, contigs=((100, 200, "a"), ), second=((100, 200, "b"), )))
    got = locate_calls(_calls([("SAMEA1", 1, 100, 200)]), cds)
    assert got["cds_gene_name"].iloc[0] == "b"


def test_locate_refuses_a_marginal_overlap(tmp_path):
    """A call that clips the edge of a CDS is not that CDS; it stays countable as unlocated."""
    cds = flat_cds_frame(_write_store(tmp_path, contigs=((100, 200, "a"), ), second=((1, 2, "b"), )))
    got = locate_calls(_calls([("SAMEA1", 0, 190, 400)]), cds)
    assert got["flat_index"].iloc[0] == -1


def test_prevalence_denominator_is_the_genomes_asked_for_not_the_cohort():
    """Two of four genomes carry node 7; over a two-genome train set that is 1.0, not 0.5."""
    codes = np.array([0, 0, 1, 2, 3], dtype=np.int32)
    nodes = np.array([7, 8, 7, 9, 9], dtype=np.int32)
    whole = node_prevalence(codes, nodes, np.ones(len(codes), bool))
    assert whole[7] == pytest.approx(0.5)
    train = np.isin(codes, [0, 1])
    assert node_prevalence(codes, nodes, train)[7] == pytest.approx(1.0)


def test_prevalence_counts_a_genome_once_however_many_copies_it_has():
    codes = np.array([0, 0, 0, 1], dtype=np.int32)
    nodes = np.array([5, 5, 5, 6], dtype=np.int32)
    assert node_prevalence(codes, nodes, np.ones(4, bool))[5] == pytest.approx(0.5)


def test_band_boundaries():
    assert band_of(FLOOR) == "ge_1pct"
    assert band_of(FLOOR - 1e-9) == "1e-3_to_1pct"
    assert band_of(0.0) == "lt_1e-3"
    assert band_of(-1.0) == "unassigned"


def _call_rows(fam, samples, nodes, aro="X"):
    return pd.DataFrame({
        "Sample": samples, "AMR Gene Family": fam, "Best_Hit_ARO": aro, "node_id": nodes,
    })


def test_verdict_separates_a_rare_gene_from_a_fragmented_one():
    """The distinction the read-out exists to make, built as two cohorts that differ only in grouping."""
    n_train = 1000
    train = {f"g{i}" for i in range(n_train)}
    # Rare: 5 carriers (0.5 %), all in one node, so the node is below the floor because the gene is.
    rare = _call_rows("RareFam", [f"g{i}" for i in range(5)], [100] * 5)
    # Fragmented: 200 carriers (20 %), split over 40 nodes of 5 genomes each — every node at 0.5 %.
    frag_samples, frag_nodes = [], []
    for k in range(40):
        frag_samples += [f"g{200 + k * 5 + j}" for j in range(5)]
        frag_nodes += [200 + k] * 5
    frag = _call_rows("FragFam", frag_samples, frag_nodes)
    calls = pd.concat([rare, frag], ignore_index=True)
    prev = pd.Series({100: 5 / n_train, **{200 + k: 5 / n_train for k in range(40)}})
    fam, bands = tabulate_drug(calls, prev, n_train, train)
    v = fam.set_index("amr_gene_family")["verdict"]
    assert v["RareFam"] == "rare"
    assert v["FragFam"] == "fragmented"
    assert fam.set_index("amr_gene_family").loc["FragFam", "n_nodes"] == 40
    assert bands.set_index("band").loc["ge_1pct", "n_calls"] == 0


def test_a_grouped_gene_is_kept_even_when_every_allele_is_rare():
    """The point of the node: 30 one-off alleles in one node is a 30 % gene, not 30 rare ones."""
    n_train = 100
    train = {f"g{i}" for i in range(n_train)}
    calls = pd.DataFrame({
        "Sample": [f"g{i}" for i in range(30)], "AMR Gene Family": "CTX-M",
        "Best_Hit_ARO": [f"CTX-M-{i}" for i in range(30)], "node_id": 42,
    })
    fam, _ = tabulate_drug(calls, pd.Series({42: 0.30}), n_train, train)
    row = fam.iloc[0]
    assert row["n_alleles"] == 30 and row["n_nodes"] == 1
    assert row["verdict"] == "kept" and row["carriers_kept_at_floor"] == 30


def test_only_train_genomes_are_counted():
    """A holdout carrier says nothing about whether a layer-1 head exists, so it must not be counted."""
    calls = _call_rows("F", ["g0", "holdout1", "holdout2"], [1, 1, 1])
    fam, _ = tabulate_drug(calls, pd.Series({1: 0.5}), 10, {"g0"})
    assert fam["n_calls"].iloc[0] == 1 and fam["n_carriers"].iloc[0] == 1


def test_an_unassigned_call_is_reported_not_dropped():
    calls = _call_rows("F", ["g0", "g1"], [-1, 5])
    fam, bands = tabulate_drug(calls, pd.Series({5: 0.9}), 10, {"g0", "g1"})
    assert fam["n_unassigned_calls"].iloc[0] == 1
    assert bands.set_index("band").loc["unassigned", "n_calls"] == 1


def _aro_calls(rows):
    """``(aro, sample, node)`` triples as the allele table reads them."""
    return pd.DataFrame([{"Best_Hit_ARO": a, "Sample": s, "node_id": n,
                          "Model_type": "protein homolog model", "AMR Gene Family": "F"}
                         for a, s, n in rows])


def test_allele_table_counts_nodes_per_allele_not_per_family():
    """One family of two different genes is two nodes and is not fragmentation; the allele says so."""
    from bacpredict.apps.pa.card_hits_by_node_prevalence import allele_table
    calls = _aro_calls([("mexB", "g0", 1), ("mexB", "g1", 1), ("oprM", "g0", 2), ("oprM", "g1", 2)])
    t = allele_table(calls, pd.Series({1: 0.9, 2: 0.9}), 10, {"g0", "g1"}).set_index("best_hit_aro")
    assert set(t["n_nodes"]) == {1}
    assert t.loc["mexB", "share_calls_kept"] == 1.0


def test_allele_table_marks_an_intrinsic_gene_as_not_accessory():
    from bacpredict.apps.pa.card_hits_by_node_prevalence import allele_table
    calls = _aro_calls([("PDC-3", f"g{i}", 5) for i in range(10)])
    t = allele_table(calls, pd.Series({5: 1.0}), 10, {f"g{i}" for i in range(10)})
    assert not bool(t["accessory"].iloc[0]) and bool(t["acquired"].iloc[0])


def test_accessory_summary_counts_only_a_common_allele_the_floor_drops():
    """A rare allele under the floor is not a grouping failure and must not be counted as one."""
    from bacpredict.apps.pa.card_hits_by_node_prevalence import accessory_floor_summary, allele_table
    rare = [("SPM-1", f"r{i}", 90 + i) for i in range(3)]          # 3 of 1000 genomes, scattered
    common = [("aadA6", f"c{i}", 200 + i % 40) for i in range(190)]  # 19 % of genomes, 40 tiny nodes
    train = {f"r{i}" for i in range(3)} | {f"c{i}" for i in range(190)}
    prev = pd.Series({**{90 + i: 3 / 1000 for i in range(3)}, **{200 + k: 5 / 1000 for k in range(40)}})
    t = allele_table(_aro_calls(rare + common), prev, 1000, train)
    row = next(r for r in accessory_floor_summary(t, "ciprofloxacin") if r["accessory_cut"] == 0.20)
    assert row["n_rare_alleles_below_floor"] == 1
    assert row["n_common_alleles"] == 1 and row["n_common_alleles_losing_most"] == 1
