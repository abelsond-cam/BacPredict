"""The three attribution CLIs opened to *P. aeruginosa* (``--organism pa``), and TB/Kp left as they were.

What must hold for PsA:

- the cohort is the split table's random ``holdout``, resolved through ``load_splits`` (asked for the
  ``paeruginosa`` rows) and through nothing else — never ``holdout_st``, never a fractional label;
- there is no default split table, because the species folder's ``splits/`` is a different arm;
- the stratification lineage is the split table's ``st_key``;
- an explicit ``--esm-dir`` / ``--parquet-dir`` is what is read, so a second (pseudogene-inclusive) store can be
  attributed without the flat-index guard comparing it against the first store's parquets.

And for TB/Kp: the same defaults and the same outputs as before the change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("torch")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from bacpredict.engine.explain import build_cohort_mean_protein as baseline_cli
from bacpredict.engine.explain import gene_attribution as attribution_cli
from bacpredict.engine.explain import select_attribution_cohort as cohort_cli
from bacpredict.engine.splits.load_splits import load_splits as real_load_splits


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Point both data-root resolvers at empty temp dirs, so a default path is visibly the default."""
    data_root = tmp_path / "data_root"
    amr_root = tmp_path / "amr_root"
    monkeypatch.setenv("BACPREDICT_DATA_ROOT", str(data_root))
    monkeypatch.delenv("SCRATCHDIR", raising=False)
    monkeypatch.setenv("BACPREDICT_AMR_ROOT", str(amr_root))
    return {"data": data_root, "amr": amr_root}


@pytest.fixture
def load_splits_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Record every call the cohort selector makes to ``load_splits``, passing it through to the real reader."""
    calls: list[dict] = []
    assert cohort_cli.load_splits is real_load_splits  # the selector reads through the one reader

    def spy(path, **kwargs):
        calls.append({"path": Path(path), **kwargs})
        return real_load_splits(path, **kwargs)

    monkeypatch.setattr(cohort_cli, "load_splits", spy)
    return calls


# --------------------------------------------------------------------------------------------------------------
# select_attribution_cohort
# --------------------------------------------------------------------------------------------------------------

def _pa_split_table(path: Path, *, n: int = 240, enterobacterales: int = 0) -> Path:
    """A ``build_amr_holdout_splits``-shaped table: ``Sample, species, st_key, ast_label, split``.

    PsA rows rotate through train / validate / holdout over six STs plus untyped; ST235 is ``holdout_st``.
    One holdout row carries a fractional (conflicting) label, which must never be drawn.
    """
    rows = []
    sts = ["paeruginosa:244", "paeruginosa:253", "paeruginosa:308", "paeruginosa:111", "paeruginosa:175",
           "paeruginosa:-"]
    for i in range(n):
        split = ("holdout", "validate", "train", "train")[i % 4]
        rows.append({"Sample": f"SAMPA{i:04d}", "species": "paeruginosa", "st_key": sts[(i // 4) % len(sts)],
                     "ast_label": float((i // 4) % 2), "split": split})
    for i in range(20):
        rows.append({"Sample": f"SAMST{i:04d}", "species": "paeruginosa", "st_key": "paeruginosa:235",
                     "ast_label": float(i % 2), "split": "holdout_st"})
    for i in range(enterobacterales):
        rows.append({"Sample": f"SAMEN{i:04d}", "species": "enterobacterales", "st_key": "ecoli_achtman_4:131",
                     "ast_label": float(i % 2), "split": "holdout"})
    rows[0]["ast_label"] = 0.5
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _tb_split_table(path: Path, n: int = 300) -> Path:
    """A TB/Kp-shaped table (``Sample, ast_label, split``; no species, no ST)."""
    rows = [{"Sample": f"S{i:03d}", "ast_label": i % 2,
             "split": ("holdout", "validate", "train")[i % 3]} for i in range(n)]
    rows[0]["ast_label"] = 0.5
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_pa_has_no_default_split_table(roots, tmp_path: Path) -> None:
    """``processed/paeruginosa/splits`` is §3.6's arm, not rung 2's: pa must name its table or stop."""
    with pytest.raises(ValueError, match="--split-table is required"):
        cohort_cli.default_split_table("pa", "ciprofloxacin")
    with pytest.raises(SystemExit):
        cohort_cli.main(["--organism", "pa", "--drug", "ciprofloxacin", "--out-csv", str(tmp_path / "o.csv")])
    assert not (tmp_path / "o.csv").exists()


def test_pa_cohort_is_the_random_holdout_read_through_load_splits(roots, tmp_path, load_splits_calls) -> None:
    """Drawn only from clean ``holdout`` rows, via one ``load_splits`` call asked for the PsA rows."""
    table = _pa_split_table(tmp_path / "psaonly_v2" / "splits" / "ciprofloxacin_split.csv")
    out = tmp_path / "cohort.csv"
    cohort_cli.main(["--organism", "pa", "--drug", "ciprofloxacin", "--split-table", str(table),
                     "--n-genomes", "30", "--seed", "1", "--out-csv", str(out)])

    assert load_splits_calls == [{"path": table, "species": "paeruginosa"}]
    raw = pd.read_csv(table)
    clean_holdout = set(raw.loc[(raw["split"] == "holdout") & raw["ast_label"].isin([0, 1]), "Sample"])
    cohort = pd.read_csv(out)
    assert len(cohort) == 30
    assert set(cohort["Sample"]) <= clean_holdout
    assert not cohort["Sample"].str.startswith("SAMST").any()      # holdout_st is never the pool
    assert "SAMPA0000" not in set(cohort["Sample"])                # the fractional label is never drawn


def test_pa_cohort_stratifies_on_the_split_tables_st_key(roots, tmp_path) -> None:
    """The lineage is each genome's own ``st_key``; an untyped genome is its own stratum, not 'unknown'."""
    table = _pa_split_table(tmp_path / "splits" / "amikacin_split.csv")
    out = tmp_path / "cohort.csv"
    cohort_cli.main(["--organism", "pa", "--drug", "amikacin", "--split-table", str(table), "--out-csv", str(out)])

    cohort = pd.read_csv(out, keep_default_na=False)
    st_of = pd.read_csv(table, keep_default_na=False).set_index("Sample")["st_key"]
    assert (cohort["lineage"] == cohort["Sample"].map(st_of)).all()
    assert (cohort["stratum"] == cohort["ast_label"].astype(str) + "|" + cohort["lineage"]).all()
    assert "paeruginosa:-" in set(cohort["lineage"])
    assert cohort_cli.UNKNOWN_LINEAGE not in set(cohort["lineage"])


def test_pa_cohort_takes_only_psa_rows_of_a_cross_species_table(roots, tmp_path) -> None:
    """A pooled table's other species are dropped by the reader, not by a filter here."""
    table = _pa_split_table(tmp_path / "xspecies" / "meropenem_split.csv", enterobacterales=40)
    out = tmp_path / "cohort.csv"
    cohort_cli.main(["--organism", "pa", "--drug", "meropenem", "--split-table", str(table), "--out-csv", str(out)])
    cohort = pd.read_csv(out)
    assert cohort["Sample"].str.startswith("SAMPA").all()
    assert len(cohort) == 59  # 60 PsA holdout rows, less the one fractional label


def test_pa_cohort_is_reproducible_from_its_seed(roots, tmp_path) -> None:
    """The committed CSV must be regenerable byte for byte from (table, n, seed)."""
    table = _pa_split_table(tmp_path / "splits" / "tobramycin_split.csv")
    outs = [tmp_path / "a.csv", tmp_path / "b.csv"]
    for out in outs:
        cohort_cli.main(["--organism", "pa", "--drug", "tobramycin", "--split-table", str(table),
                         "--n-genomes", "25", "--seed", "1", "--out-csv", str(out)])
    assert outs[0].read_bytes() == outs[1].read_bytes()


def test_pa_cohort_refuses_another_drugs_split_table(roots, tmp_path) -> None:
    """--drug ciprofloxacin with meropenem's table would draw meropenem's labels under ciprofloxacin's name."""
    table = _pa_split_table(tmp_path / "splits" / "meropenem_split.csv")
    with pytest.raises(SystemExit):
        cohort_cli.main(["--organism", "pa", "--drug", "ciprofloxacin", "--split-table", str(table),
                         "--out-csv", str(tmp_path / "o.csv")])
    assert not (tmp_path / "o.csv").exists()


def test_cohort_records_what_it_was_drawn_from(roots, tmp_path) -> None:
    """Beside the CSV: drug, split table and its md5, species, lineage source, n and seed."""
    table = _pa_split_table(tmp_path / "splits" / "amikacin_split.csv")
    out = tmp_path / "amikacin.csv"
    cohort_cli.main(["--organism", "pa", "--drug", "amikacin", "--split-table", str(table), "--n-genomes", "20",
                     "--seed", "1", "--out-csv", str(out)])
    record = json.loads(out.with_suffix(".json").read_text())
    assert record["drug"] == "amikacin" and record["split_table"] == str(table) and record["seed"] == 1
    assert record["split_table_md5"] == hashlib.md5(table.read_bytes()).hexdigest()
    assert (record["species"], record["lineage_column"], record["n_genomes"]) == ("paeruginosa", "st_key", 20)


@pytest.mark.parametrize(("organism", "task"), [("tb", "train_tb_ast"), ("kp", "train_kleb_ast")])
def test_tb_kp_cohort_defaults_are_unchanged(roots, tmp_path, load_splits_calls, organism, task) -> None:
    """Default table under the data root, no species filter, no lineage table → phenotype-only strata."""
    table = _tb_split_table(roots["data"] / "processed" / task / "splits" / "rifampin_split.csv")
    assert cohort_cli.default_split_table(organism, "rifampin") == table
    out = tmp_path / "cohort.csv"
    cohort_cli.main(["--organism", organism, "--drug", "rifampin", "--n-genomes", "40", "--out-csv", str(out)])

    assert load_splits_calls[0] == {"path": table, "species": None}
    expected = cohort_cli.select_cohort(table, n_genomes=40, lineage_csv=None, lineage_column="main_lineage", seed=0)
    pd.testing.assert_frame_equal(pd.read_csv(out), expected.reset_index(drop=True), check_dtype=False)
    assert set(expected["lineage"]) == {cohort_cli.UNKNOWN_LINEAGE}


def test_tb_lineage_csv_still_defaults_to_main_lineage(roots, tmp_path) -> None:
    """Giving only --lineage-csv on TB still stratifies on its ``main_lineage`` column."""
    table = _tb_split_table(roots["data"] / "processed" / "train_tb_ast" / "splits" / "rifampin_split.csv")
    lineage = tmp_path / "tbprofiler_lineage.csv"
    pd.DataFrame({"Sample": [f"S{i:03d}" for i in range(300)],
                  "main_lineage": [f"lineage{i % 4 + 1}" for i in range(300)]}).to_csv(lineage, index=False)
    out = tmp_path / "cohort.csv"
    cohort_cli.main(["--organism", "tb", "--drug", "rifampin", "--lineage-csv", str(lineage), "--n-genomes", "40",
                     "--out-csv", str(out)])
    expected = cohort_cli.select_cohort(table, n_genomes=40, lineage_csv=lineage, lineage_column="main_lineage",
                                        seed=0)
    pd.testing.assert_frame_equal(pd.read_csv(out), expected.reset_index(drop=True), check_dtype=False)


def test_resolve_sources_leaves_tb_kp_exactly_as_given(tmp_path) -> None:
    """The only defaults that move are pa's."""
    table = tmp_path / "x_split.csv"
    for organism in ("tb", "kp"):
        assert cohort_cli.resolve_sources(organism, lineage_csv=None, lineage_column=None, species=None,
                                          split_table=table) == (None, "main_lineage", None)
    assert cohort_cli.resolve_sources("pa", lineage_csv=None, lineage_column=None, species=None,
                                      split_table=table) == (table, "st_key", "paeruginosa")
    other = tmp_path / "other.csv"
    assert cohort_cli.resolve_sources("pa", lineage_csv=other, lineage_column="sublineage", species="x",
                                      split_table=table) == (other, "sublineage", "x")


# --------------------------------------------------------------------------------------------------------------
# build_cohort_mean_protein
# --------------------------------------------------------------------------------------------------------------

def _write_pt(directory: Path, sample: str, embeddings: torch.Tensor) -> None:
    """A plain per-protein store as ``generate_embeddings`` writes it (``[1, T, D]``)."""
    directory.mkdir(parents=True, exist_ok=True)
    n = embeddings.shape[0]
    torch.save({"protein_embeddings": embeddings.unsqueeze(0), "attention_mask": torch.ones(1, n),
                "contig_ids": torch.zeros(1, n)}, directory / f"{sample}_esm_embeddings.pt")


def _cohort_csv(path: Path, samples: list[str]) -> Path:
    pd.DataFrame({"Sample": samples, "ast_label": [i % 2 for i in range(len(samples))]}).to_csv(path, index=False)
    return path


GENOMES = {
    "SAMA": torch.tensor([[0.0, 1.0], [2.0, 3.0]]),
    "SAMB": torch.tensor([[4.0, 5.0], [6.0, 7.0], [8.0, 9.0]]),
    "SAMC": torch.tensor([[10.0, 11.0]]),
}


def test_pa_baseline_reads_the_esm_dir_override(roots, tmp_path) -> None:
    """With --esm-dir, the second store is averaged and the shared store (a decoy here) is not touched."""
    second = tmp_path / "esm_with_pseudogenes"
    shared = roots["amr"] / "processed" / "esm"   # store_paths("pa").esm_dir
    for sample, embeddings in GENOMES.items():
        _write_pt(second, sample, embeddings)
        _write_pt(shared, sample, embeddings + 100.0)
    cohort = _cohort_csv(tmp_path / "cohort.csv", list(GENOMES))
    out = tmp_path / "baseline.pt"
    baseline_cli.main(["--organism", "pa", "--cohort-csv", str(cohort), "--esm-dir", str(second), "--out", str(out)])

    expected = torch.cat(list(GENOMES.values())).mean(dim=0)
    np.testing.assert_allclose(torch.load(out).numpy(), expected.numpy(), rtol=1e-6)
    manifest = json.loads(out.with_suffix(".json").read_text())
    assert manifest["organism"] == "pa"
    assert manifest["esm_dir"] == str(second)
    assert manifest["n_proteins"] == 6


def test_pa_baseline_must_name_its_store(roots, tmp_path) -> None:
    """pa has two stores, so --esm-dir is required, and it must exist."""
    cohort = str(_cohort_csv(tmp_path / "c.csv", list(GENOMES)))
    with pytest.raises(SystemExit):
        baseline_cli.main(["--organism", "pa", "--cohort-csv", cohort, "--out", str(tmp_path / "b.pt")])
    with pytest.raises(SystemExit):
        baseline_cli.main(["--organism", "pa", "--cohort-csv", cohort, "--esm-dir", str(tmp_path / "nope"),
                           "--out", str(tmp_path / "b.pt")])


def test_pa_baseline_refuses_an_incomplete_store(roots, tmp_path) -> None:
    """A pa baseline over a store still being built is an error, not a mean over whatever is there."""
    store = tmp_path / "esm"
    _write_pt(store, "SAMA", GENOMES["SAMA"])
    with pytest.raises(SystemExit, match="2 of 3 cohort genomes have no store"):
        baseline_cli.main(["--organism", "pa", "--cohort-csv", str(_cohort_csv(tmp_path / "c.csv", list(GENOMES))),
                           "--esm-dir", str(store), "--out", str(tmp_path / "b.pt")])
    assert not (tmp_path / "b.pt").exists()


def test_tb_baseline_records_the_genomes_it_skipped(roots, tmp_path) -> None:
    """tb still averages over the genomes present (an archive restore may be partial) but now says how many."""
    store = roots["data"] / "processed" / "train_tb_ast" / "esm"
    _write_pt(store, "SAMA", GENOMES["SAMA"])
    out = tmp_path / "b.pt"
    baseline_cli.main(["--organism", "tb", "--cohort-csv", str(_cohort_csv(tmp_path / "c.csv", list(GENOMES))),
                       "--out", str(out)])
    manifest = json.loads(out.with_suffix(".json").read_text())
    assert (manifest["n_genomes"], manifest["n_genomes_missing"]) == (3, 2)


def test_baseline_over_a_union_of_cohorts_counts_each_genome_once(roots, tmp_path) -> None:
    """One baseline for all drugs: a genome held out for two drugs is averaged once, not twice."""
    store = tmp_path / "esm"
    for sample, embeddings in GENOMES.items():
        _write_pt(store, sample, embeddings)
    first = _cohort_csv(tmp_path / "amikacin.csv", ["SAMA", "SAMB"])
    second = _cohort_csv(tmp_path / "tobramycin.csv", ["SAMB", "SAMC"])
    out = tmp_path / "baseline.pt"
    baseline_cli.main(["--organism", "pa", "--cohort-csv", str(first), str(second), "--esm-dir", str(store),
                       "--out", str(out)])

    manifest = json.loads(out.with_suffix(".json").read_text())
    assert manifest["n_genomes"] == 3
    assert manifest["n_proteins"] == 6
    assert manifest["cohort_csv"] == [str(first), str(second)]
    expected = torch.cat(list(GENOMES.values())).mean(dim=0)  # SAMB once
    np.testing.assert_allclose(torch.load(out).numpy(), expected.numpy(), rtol=1e-6)


def test_tb_baseline_defaults_are_unchanged(roots, tmp_path) -> None:
    """TB reads its own store under the data root, and the manifest still records one cohort path as a string."""
    store = roots["data"] / "processed" / "train_tb_ast" / "esm"
    for sample, embeddings in GENOMES.items():
        _write_pt(store, sample, embeddings)
    cohort = _cohort_csv(tmp_path / "rifampin.csv", list(GENOMES))
    out = tmp_path / "baseline.pt"
    baseline_cli.main(["--organism", "tb", "--cohort-csv", str(cohort), "--out", str(out)])

    manifest = json.loads(out.with_suffix(".json").read_text())
    assert manifest["cohort_csv"] == str(cohort)
    assert manifest["esm_dir"] == str(store)
    assert manifest["n_genomes"] == 3
    np.testing.assert_allclose(torch.load(out).numpy(), torch.cat(list(GENOMES.values())).mean(dim=0).numpy(),
                               rtol=1e-6)


# --------------------------------------------------------------------------------------------------------------
# gene_attribution
# --------------------------------------------------------------------------------------------------------------

class _ToyOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _ToyModel(torch.nn.Module):
    """Logit = sum over proteins of the first embedding dimension: linear, so IG is exact."""

    def forward(self, protein_embeddings, attention_mask=None, contig_ids=None, return_dict=True):
        return _ToyOutput(protein_embeddings[:, :, 0].sum(dim=1, keepdim=True))


def _write_parquet(directory: Path, sample: str, n_proteins: int) -> None:
    """A one-contig protein parquet with ``n_proteins`` proteins (all ``flatten_proteins`` needs)."""
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"sample_id": sample, "contig_idx": [0], "protein_sequence": [["M"] * n_proteins]}]).to_parquet(
        directory / f"{sample}_protein_sequences.parquet", index=False)


@pytest.fixture
def toy_classifier(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Replace checkpoint loading with the toy model; record which checkpoint path was asked for."""
    asked: list[Path] = []

    def fake_load(checkpoint, device, dtype):
        asked.append(Path(checkpoint))
        return _ToyModel()

    monkeypatch.setattr(attribution_cli, "load_classifier", fake_load)
    return asked


def _pseudogene_layout(tmp_path: Path, roots: dict[str, Path]) -> dict[str, Path]:
    """Two PsA stores: the shared one (5 proteins per genome) and a second one with one pseudogene row more."""
    shared_esm = roots["amr"] / "processed" / "esm"
    shared_pq = roots["amr"] / "processed" / "protein_sequences"
    second_esm = tmp_path / "esm_with_pseudogenes"
    second_pq = tmp_path / "protein_sequences_with_pseudogenes"
    for i, sample in enumerate(("SAMN0001", "SAMN0002")):
        base = torch.arange(5 * 3, dtype=torch.float32).reshape(5, 3) + i
        _write_pt(shared_esm, sample, base)
        _write_parquet(shared_pq, sample, 5)
        _write_pt(second_esm, sample, torch.cat([base, torch.full((1, 3), 7.0)]))
        _write_parquet(second_pq, sample, 6)
    baseline = tmp_path / "baseline.pt"
    torch.save(torch.tensor([0.5, 0.5, 0.5]), baseline)
    baseline.with_suffix(".json").write_text(json.dumps({"esm_dir": str(second_esm)}))  # as build_cohort_mean_protein
    cohort = _cohort_csv(tmp_path / "ciprofloxacin.csv", ["SAMN0001", "SAMN0002"])
    return {"second_esm": second_esm, "second_pq": second_pq, "baseline": baseline, "cohort": cohort,
            "shared_esm": shared_esm, "shared_pq": shared_pq}


def _ig_argv(layout: dict[str, Path], out_dir: Path, *extra: str) -> list[str]:
    return ["--organism", "pa", "--cohort-csv", str(layout["cohort"]),
            "--checkpoint", "cross_species_psaonly_v2/models/ciprofloxacin", "--out-dir", str(out_dir),
            "--method", "integrated_gradients", "--dtype", "fp32", "--n-steps", "200",
            "--baseline", str(layout["baseline"]), *extra]


def test_pa_attribution_reads_both_store_overrides(roots, tmp_path, toy_classifier) -> None:
    """IG on the second store: every genome has its pseudogene row attributed and completeness holds."""
    pytest.importorskip("captum")
    layout = _pseudogene_layout(tmp_path, roots)
    out_dir = tmp_path / "attribution"
    attribution_cli.main(_ig_argv(layout, out_dir, "--esm-dir", str(layout["second_esm"]),
                                  "--parquet-dir", str(layout["second_pq"])))

    assert toy_classifier == [Path("cross_species_psaonly_v2/models/ciprofloxacin")]
    for sample in ("SAMN0001", "SAMN0002"):
        table = pq.read_table(out_dir / f"{sample}_attribution.parquet")
        assert table.schema.metadata[b"bacpredict_method"] == b"integrated_gradients"
        assert table.schema.metadata[b"bacpredict_dtype"] == b"fp32"
        assert table.schema.metadata[b"bacpredict_esm_dir"] == str(layout["second_esm"].resolve()).encode()
        assert table.schema.metadata[b"bacpredict_parquet_dir"] == str(layout["second_pq"].resolve()).encode()
        assert len(table.schema.metadata[b"bacpredict_baseline_sha256"]) == 64
        frame = table.to_pandas()
        assert len(frame) == 6                                         # 5 proteins + the pseudogene row
        gap = frame["base_logit"].iloc[0] - frame["baseline_logit"].iloc[0]
        assert frame["attribution_logit"].sum() == pytest.approx(gap, rel=1e-6)
        assert frame["attribution_logit"].iloc[-1] == pytest.approx(7.0 - 0.5, rel=1e-6)
    manifest = json.loads((out_dir / "attribution_manifest_all.json").read_text())
    assert [row["status"] for row in manifest] == ["ok", "ok"]


def test_pa_attribution_with_mismatched_stores_fails_every_genome_loudly(roots, tmp_path, toy_classifier) -> None:
    """The pseudogene ESM store checked against the parquets without pseudogenes fails at the flat-index guard.

    Also the regression test for the failure path: the first genome failing at the guard used to raise
    UnboundLocalError from the handler and kill the shard; now every genome is recorded and the shard exits.
    """
    pytest.importorskip("captum")
    layout = _pseudogene_layout(tmp_path, roots)
    out_dir = tmp_path / "attribution"
    with pytest.raises(SystemExit, match="2 genome"):
        attribution_cli.main(_ig_argv(layout, out_dir, "--esm-dir", str(layout["second_esm"]),
                                      "--parquet-dir", str(layout["shared_pq"])))
    manifest = json.loads((out_dir / "attribution_manifest_all.json").read_text())
    assert all(row["status"] == "failed" and "flat index is not trustworthy" in row["error"] for row in manifest)
    assert all(row["baseline_logit"] is None and row["completeness_abs_err"] is None for row in manifest)
    assert not list(out_dir.glob("*_attribution.parquet"))


@pytest.mark.parametrize("which", ["neither", "esm only", "parquet only", "missing parquet dir"])
def test_pa_attribution_must_name_an_existing_store(roots, tmp_path, toy_classifier, which) -> None:
    """pa names both halves of its store, and a mistyped directory is refused before any genome is read."""
    layout = _pseudogene_layout(tmp_path, roots)
    extra = {"neither": [], "esm only": ["--esm-dir", str(layout["second_esm"])],
             "parquet only": ["--parquet-dir", str(layout["second_pq"])],
             "missing parquet dir": ["--esm-dir", str(layout["second_esm"]),
                                     "--parquet-dir", str(tmp_path / "protein_sequences_with_pseudogene")]}[which]
    with pytest.raises(SystemExit):
        attribution_cli.main(_ig_argv(layout, tmp_path / "attribution", *extra))
    assert not toy_classifier                                          # refused before loading the model


def test_pa_attribution_refuses_a_baseline_from_another_store(roots, tmp_path, toy_classifier) -> None:
    """A baseline averaged over the shared store must not be used on the pseudogene store (or one with no record)."""
    layout = _pseudogene_layout(tmp_path, roots)
    argv = _ig_argv(layout, tmp_path / "attribution", "--esm-dir", str(layout["second_esm"]),
                    "--parquet-dir", str(layout["second_pq"]))
    layout["baseline"].with_suffix(".json").write_text(json.dumps({"esm_dir": str(layout["shared_esm"])}))
    with pytest.raises(SystemExit, match="was averaged over"):
        attribution_cli.main(argv)
    layout["baseline"].with_suffix(".json").unlink()
    with pytest.raises(SystemExit, match="cannot check which store"):
        attribution_cli.main(argv)


def test_pa_resume_recomputes_a_genome_attributed_from_another_store(roots, tmp_path, toy_classifier) -> None:
    """An output dir holding the shared store's attributions is not 'already done' for a pseudogene-store run."""
    pytest.importorskip("captum")
    layout = _pseudogene_layout(tmp_path, roots)
    out_dir = tmp_path / "attribution"
    shared_baseline = tmp_path / "shared_baseline.pt"
    torch.save(torch.tensor([0.5, 0.5, 0.5]), shared_baseline)
    shared_baseline.with_suffix(".json").write_text(json.dumps({"esm_dir": str(layout["shared_esm"])}))
    first = _ig_argv(layout, out_dir, "--esm-dir", str(layout["shared_esm"]), "--parquet-dir", str(layout["shared_pq"]))
    first[first.index("--baseline") + 1] = str(shared_baseline)
    attribution_cli.main(first)
    assert len(pd.read_parquet(out_dir / "SAMN0001_attribution.parquet")) == 5
    attribution_cli.main(_ig_argv(layout, out_dir, "--esm-dir", str(layout["second_esm"]),
                                  "--parquet-dir", str(layout["second_pq"])))
    assert len(pd.read_parquet(out_dir / "SAMN0001_attribution.parquet")) == 6     # recomputed, not skipped
    attribution_cli.main(_ig_argv(layout, out_dir, "--esm-dir", str(layout["second_esm"]),
                                  "--parquet-dir", str(layout["second_pq"])))
    assert json.loads((out_dir / "attribution_manifest_all.json").read_text()) == []  # same inputs: skipped


def test_tb_attribution_defaults_are_unchanged(roots, tmp_path, toy_classifier) -> None:
    """TB still reads its .pt and parquets from ``store_paths("tb")`` under the data root, by ablation (the default)."""
    pytest.importorskip("captum")
    task = roots["data"] / "processed" / "train_tb_ast"
    _write_pt(task / "esm", "ERR0001", torch.arange(8, dtype=torch.float32).reshape(4, 2))
    _write_parquet(task / "protein_sequences", "ERR0001", 4)
    out_dir = tmp_path / "attribution"
    attribution_cli.main(["--organism", "tb", "--cohort-csv", str(_cohort_csv(tmp_path / "c.csv", ["ERR0001"])),
                          "--checkpoint", "ckpt", "--out-dir", str(out_dir), "--dtype", "fp32"])
    table = pq.read_table(out_dir / "ERR0001_attribution.parquet")
    assert table.schema.metadata[b"bacpredict_method"] == b"ablation"
    np.testing.assert_allclose(table.column("attribution_logit").to_numpy(), [0.0, 2.0, 4.0, 6.0], atol=1e-6)


def test_baseline_manifest_records_a_resolved_store(roots, tmp_path, monkeypatch) -> None:
    """--esm-dir given relative is recorded absolute, so a run from another directory compares the right store."""
    store = tmp_path / "esm"
    for sample, embeddings in GENOMES.items():
        _write_pt(store, sample, embeddings)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "b.pt"
    baseline_cli.main(["--organism", "pa", "--cohort-csv", str(_cohort_csv(tmp_path / "c.csv", list(GENOMES))),
                       "--esm-dir", "esm", "--out", str(out)])
    assert json.loads(out.with_suffix(".json").read_text())["esm_dir"] == str(store.resolve())


def test_pa_attribution_refuses_a_baseline_manifest_with_a_relative_store(roots, tmp_path, toy_classifier) -> None:
    """A relative esm_dir (an older manifest) cannot be resolved from here: pa refuses rather than guess."""
    layout = _pseudogene_layout(tmp_path, roots)
    layout["baseline"].with_suffix(".json").write_text(json.dumps({"esm_dir": "esm_with_pseudogenes"}))
    with pytest.raises(SystemExit, match="relative esm_dir"):
        attribution_cli.main(_ig_argv(layout, tmp_path / "attribution", "--esm-dir", str(layout["second_esm"]),
                                      "--parquet-dir", str(layout["second_pq"])))


def test_pa_store_switch_with_a_genome_missing_fails_instead_of_keeping_its_old_output(
        roots, tmp_path, toy_classifier) -> None:
    """A genome absent from the new store must not leave its old-store parquet looking like this run's."""
    pytest.importorskip("captum")
    layout = _pseudogene_layout(tmp_path, roots)
    out_dir = tmp_path / "attribution"
    shared_baseline = tmp_path / "shared_baseline.pt"
    torch.save(torch.tensor([0.5, 0.5, 0.5]), shared_baseline)
    shared_baseline.with_suffix(".json").write_text(json.dumps({"esm_dir": str(layout["shared_esm"])}))
    first = _ig_argv(layout, out_dir, "--esm-dir", str(layout["shared_esm"]), "--parquet-dir", str(layout["shared_pq"]))
    first[first.index("--baseline") + 1] = str(shared_baseline)
    attribution_cli.main(first)
    (layout["second_esm"] / "SAMN0002_esm_embeddings.pt").unlink()
    with pytest.raises(SystemExit, match="1 genome"):
        attribution_cli.main(_ig_argv(layout, out_dir, "--esm-dir", str(layout["second_esm"]),
                                      "--parquet-dir", str(layout["second_pq"])))
    manifest = {r["Sample"]: r for r in json.loads((out_dir / "attribution_manifest_all.json").read_text())}
    assert manifest["SAMN0001"]["status"] == "ok"
    assert manifest["SAMN0002"]["status"] == "failed" and "other inputs" in manifest["SAMN0002"]["error"]


def test_resume_recomputes_after_a_checkpoint_change(roots, tmp_path, toy_classifier) -> None:
    """The checkpoint is part of what a finished genome depends on."""
    pytest.importorskip("captum")
    layout = _pseudogene_layout(tmp_path, roots)
    out_dir = tmp_path / "attribution"
    argv = _ig_argv(layout, out_dir, "--esm-dir", str(layout["second_esm"]), "--parquet-dir", str(layout["second_pq"]))
    attribution_cli.main(argv)
    argv[argv.index("--checkpoint") + 1] = "cross_species_psaonly_v2/models/meropenem"
    attribution_cli.main(argv)
    manifest = json.loads((out_dir / "attribution_manifest_all.json").read_text())
    assert [r["status"] for r in manifest] == ["ok", "ok"]                # recomputed, not skipped


def test_pa_attribution_with_an_empty_parquet_dir_fails_rather_than_skipping_the_guard(
        roots, tmp_path, toy_classifier) -> None:
    """For pa a missing parquet is a failure: the guard is what ties a .pt to its store's flat_index."""
    pytest.importorskip("captum")
    layout = _pseudogene_layout(tmp_path, roots)
    empty = tmp_path / "empty"
    empty.mkdir()
    out_dir = tmp_path / "attribution"
    with pytest.raises(SystemExit, match="2 genome"):
        attribution_cli.main(_ig_argv(layout, out_dir, "--esm-dir", str(layout["second_esm"]),
                                      "--parquet-dir", str(empty)))
    assert not list(out_dir.glob("*_attribution.parquet"))


def test_tb_baseline_from_another_directory_only_warns(roots, tmp_path, toy_classifier, caplog) -> None:
    """TB's baseline of record was averaged over an attribution subset of its store: tb warns, as before."""
    pytest.importorskip("captum")
    task = roots["data"] / "processed" / "train_tb_ast"
    _write_pt(task / "esm", "ERR0001", torch.arange(8, dtype=torch.float32).reshape(4, 2))
    _write_parquet(task / "protein_sequences", "ERR0001", 4)
    baseline = tmp_path / "b.pt"
    torch.save(torch.tensor([0.5, 0.5]), baseline)
    baseline.with_suffix(".json").write_text(json.dumps({"esm_dir": str(task / "attribution" / "esm_subset")}))
    out_dir = tmp_path / "attribution"
    attribution_cli.main(["--organism", "tb", "--cohort-csv", str(_cohort_csv(tmp_path / "c.csv", ["ERR0001"])),
                          "--checkpoint", "ckpt", "--out-dir", str(out_dir), "--dtype", "fp32",
                          "--method", "integrated_gradients", "--baseline", str(baseline)])
    assert "was averaged over" in caplog.text
    assert (out_dir / "ERR0001_attribution.parquet").exists()
