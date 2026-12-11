"""End-to-end tests for the ``node`` segment type — real stores, a real assignment table, the real sweep.

Unlike the sibling module, nothing here is monkeypatched: a tiny cohort is written to disk as ESM and
frozen-Bacformer stores plus a Nuna assignment parquet, and ``run`` is driven through the whole chain. That
is deliberate — the value of this screen rests entirely on row *i* of a store being protein *i* of the
table, and only an end-to-end test can hold that.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")
pytest.importorskip("pyarrow")
pd = pytest.importorskip("pandas")

import bacpredict.engine.segment_amr_lr.per_segment_lr as psl  # noqa: E402

DIM = 6
DRUG = "ciprofloxacin"
SIGNAL_NODE, NOISE_NODE, RARE_NODE = 1762, 2204, 9999


def _build_cohort(tmp_path: Path, n: int = 40, *, store_kind: str = "esm") -> dict:
    """A cohort where exactly one node carries the label and the others do not.

    Every genome holds three proteins: flat 0 in ``NOISE_NODE``, flat 1 in ``SIGNAL_NODE``, flat 2 in a
    genome-specific node (so it is rare). Only the ``SIGNAL_NODE`` row is shifted by class, so a head that
    reads the right row separates and a head reading a neighbour cannot.
    """
    rng = np.random.default_rng(0)
    ids = [f"R{i}" for i in range(n // 2)] + [f"S{i}" for i in range(n // 2)]
    label_map = {s: int(s.startswith("R")) for s in ids}
    embed_dir = tmp_path / store_kind
    embed_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for g in ids:
        vecs = rng.normal(size=(3, DIM)).astype(np.float32)
        vecs[1, 0] += 6.0 if label_map[g] else -6.0  # the signal lives on flat index 1 only
        t = torch.from_numpy(vecs)
        if store_kind == "bacformer":
            torch.save({"protein_embeddings": t}, embed_dir / f"{g}_bacformer_embeddings.pt")
        else:
            torch.save({"protein_embeddings": t.unsqueeze(0),
                        "attention_mask": torch.ones(1, 3), "contig_ids": torch.zeros(1, 3)},
                       embed_dir / f"{g}_esm_embeddings.pt")
        rows += [(g, 0, NOISE_NODE), (g, 1, SIGNAL_NODE), (g, 2, RARE_NODE + ids.index(g))]

    nuna = tmp_path / "nuna.parquet"
    pd.DataFrame(rows, columns=["genome_id", "flat_index", "node_id"]).to_parquet(nuna)

    split_of = {s: ("train" if i % 2 == 0 else "holdout") for i, s in enumerate(ids)}
    split_table = tmp_path / f"{DRUG}_split.csv"
    split_table.write_text("Sample,ast_label,split\n"
                           + "".join(f"{s},{label_map[s]},{split_of[s]}\n" for s in ids))
    return {"ids": ids, "label_map": label_map, "embed_dir": embed_dir,
            "nuna": nuna, "split_table": split_table}


def _run(c: dict, out_dir: Path, **kw) -> dict:
    return psl.run("node", split_table=c["split_table"], drug=DRUG, out_dir=out_dir,
                   embed_dir=c["embed_dir"], nuna_assignments=c["nuna"], n_folds=3, seed=1, **kw)


def test_node_screen_finds_the_signal_node_and_names_its_files(tmp_path: Path):
    """The whole chain: table → store rows → one head per node → the planned filenames."""
    c = _build_cohort(tmp_path)
    out = tmp_path / "out"
    summary = _run(c, out, min_prevalence=0.10)

    assert (out / f"per_node_lr_{DRUG}.csv").exists()
    assert (out / "node_prevalence.csv").exists()
    assert (out / "per_node_lr_build_summary.json").exists()

    table = pd.read_csv(out / f"per_node_lr_{DRUG}.csv")
    assert list(table.columns)[:2] == ["node_id", "prevalence"], "node id is the whole identity; no extra id cols"
    by_node = table.set_index("node_id")
    assert by_node.loc[SIGNAL_NODE, f"lr_auroc_{DRUG}"] > 0.9
    assert by_node.loc[SIGNAL_NODE, f"eval_auroc_{DRUG}"] > 0.9
    assert by_node.loc[NOISE_NODE, f"lr_auroc_{DRUG}"] < 0.8, "a neighbouring node must not carry the signal"
    assert summary["segment_type"] == "node" and summary["embedding_store"] == "esm"


def test_the_rare_nodes_are_outside_the_prevalence_band(tmp_path: Path):
    """One-genome nodes are in the prevalence table for provenance but are never fitted."""
    c = _build_cohort(tmp_path)
    out = tmp_path / "out"
    _run(c, out, min_prevalence=0.10)
    fitted = set(pd.read_csv(out / f"per_node_lr_{DRUG}.csv")["node_id"])
    prevalent = set(pd.read_csv(out / "node_prevalence.csv")["node_id"])
    assert fitted == {SIGNAL_NODE, NOISE_NODE}
    assert len(prevalent) > len(fitted)


def test_segments_argument_fits_exactly_those_nodes(tmp_path: Path):
    """``--segments`` is the three-node run, and it overrides the band rather than intersecting it."""
    c = _build_cohort(tmp_path)
    out = tmp_path / "out"
    summary = _run(c, out, min_prevalence=0.99, only_segments={str(SIGNAL_NODE)})
    table = pd.read_csv(out / f"per_node_lr_{DRUG}.csv")
    assert list(table["node_id"]) == [SIGNAL_NODE], "named even though min_prevalence excludes the band"
    assert summary["only_segments"] == [str(SIGNAL_NODE)]
    assert table.loc[0, f"lr_auroc_{DRUG}"] > 0.9


def test_a_named_node_no_genome_carries_is_dropped_not_fabricated(tmp_path: Path):
    """Asking for a node that is not there must leave an empty table, never an invented row."""
    c = _build_cohort(tmp_path)
    out = tmp_path / "out"
    summary = _run(c, out, only_segments={"404404"})
    assert pd.read_csv(out / f"per_node_lr_{DRUG}.csv").empty
    assert summary["n_fitted"] == 0


def test_named_nodes_match_the_all_node_run_exactly(tmp_path: Path):
    """The three-node run must be a slice of the all-node run, or the two reports cannot be compared."""
    c = _build_cohort(tmp_path)
    all_out, named_out = tmp_path / "all", tmp_path / "named"
    _run(c, all_out, min_prevalence=0.10)
    _run(c, named_out, min_prevalence=0.10, only_segments={str(SIGNAL_NODE)})
    a = pd.read_csv(all_out / f"per_node_lr_{DRUG}.csv").set_index("node_id").loc[SIGNAL_NODE]
    b = pd.read_csv(named_out / f"per_node_lr_{DRUG}.csv").set_index("node_id").loc[SIGNAL_NODE]
    for col in (f"lr_auroc_{DRUG}", f"eval_auroc_{DRUG}", "n_train", "n_pos", "n_eval", "n_eval_pos"):
        assert a[col] == pytest.approx(b[col]), col


def test_the_frozen_bacformer_store_runs_through_the_same_screen(tmp_path: Path):
    """Only ``--store-kind`` differs between the ESM and the Bacformer heads."""
    c = _build_cohort(tmp_path, store_kind="bacformer")
    out = tmp_path / "out"
    summary = _run(c, out, store_kind="bacformer", min_prevalence=0.10)
    table = pd.read_csv(out / f"per_node_lr_{DRUG}.csv").set_index("node_id")
    assert table.loc[SIGNAL_NODE, f"lr_auroc_{DRUG}"] > 0.9
    assert summary["embedding_store"] == "bacformer"


def test_the_summary_records_the_assignment_table_it_read(tmp_path: Path):
    """A head's provenance includes which Nuna build located its gene."""
    c = _build_cohort(tmp_path)
    out = tmp_path / "out"
    _run(c, out, min_prevalence=0.10)
    summary = json.loads((out / "per_node_lr_build_summary.json").read_text())
    assert summary["nuna"]["nuna_assignments"] == str(c["nuna"].resolve())
    assert summary["nuna"]["n_genomes"] == len(c["ids"])
    assert summary["nuna"]["n_excluded_genomes"] == 0


def test_node_without_its_inputs_is_a_clear_error(tmp_path: Path):
    """A missing assignment table must fail at the top, not as a None deep inside the sweep."""
    c = _build_cohort(tmp_path)
    with pytest.raises(ValueError, match="nuna_assignments"):
        psl.run("node", split_table=c["split_table"], drug=DRUG, out_dir=tmp_path / "o",
                embed_dir=c["embed_dir"], nuna_assignments=None)
