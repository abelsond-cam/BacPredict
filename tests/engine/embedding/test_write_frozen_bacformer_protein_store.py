"""Unit tests for the frozen-Bacformer per-protein store writer (CPU, synthetic stores)."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from bacpredict.engine.embedding import write_frozen_bacformer_protein_store as wfb  # noqa: E402
from bacpredict.engine.embedding.segment_locator import EMBEDDING_STORES  # noqa: E402


class _DoublingModel(torch.nn.Module):
    """Stands in for Bacformer: ``last_hidden_state = 2 * protein_embeddings``, so rows stay identifiable."""

    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=dtype))
        self.seen: list[dict] = []

    def forward(self, protein_embeddings=None, return_dict=True, **kwargs):
        self.seen.append({"protein_embeddings": protein_embeddings, **kwargs})
        return {"last_hidden_state": protein_embeddings.float() * 2}


def _write_esm_store(esm_dir, sample_id: str, *, n_proteins: int = 6, dim: int = 4, contig_max: int = 2):
    """A plain per-protein ESM store — the layout the PsA cohort is held in (no ``special_tokens_mask``)."""
    esm_dir.mkdir(parents=True, exist_ok=True)
    emb = torch.arange(n_proteins * dim, dtype=torch.float32).reshape(1, n_proteins, dim)
    contig = (torch.arange(n_proteins, dtype=torch.float32) % (contig_max + 1))
    torch.save(
        {
            "protein_embeddings": emb,
            "attention_mask": torch.ones(1, n_proteins, dtype=torch.float32),
            "contig_ids": contig.unsqueeze(0),
        },
        esm_dir / f"{sample_id}{wfb.ESM_SUFFIX}",
    )
    return emb


# --------------------------------------------------------------------------- shard arithmetic


def test_shard_bounds_partitions_exactly_and_balances():
    """Every item belongs to exactly one shard, and shard sizes differ by at most one."""
    n, k = 9044, 8
    spans = [wfb.shard_bounds(n, i, k) for i in range(k)]
    assert spans[0][0] == 0 and spans[-1][1] == n
    assert all(spans[i][1] == spans[i + 1][0] for i in range(k - 1)), "shards must tile the list with no gap"
    sizes = [e - s for s, e in spans]
    assert sum(sizes) == n
    assert max(sizes) - min(sizes) <= 1


def test_shard_bounds_rejects_bad_arguments():
    """A shard index outside the array, or a non-positive shard count, is an error, not a silent empty slice."""
    with pytest.raises(ValueError):
        wfb.shard_bounds(10, 0, 0)
    with pytest.raises(ValueError):
        wfb.shard_bounds(10, 3, 3)


def test_shard_bounds_more_shards_than_items():
    """Extra shards get empty slices rather than overlapping ones."""
    spans = [wfb.shard_bounds(3, i, 5) for i in range(5)]
    assert [e - s for s, e in spans] == [1, 1, 1, 0, 0]


# --------------------------------------------------------------------------- discovery


def test_discover_samples_is_sorted_and_suffix_stripped(tmp_path):
    """The work list is the sorted sample ids, so two array tasks agree on who owns what."""
    for sid in ("SAMN3", "SAMN1", "SAMN2"):
        _write_esm_store(tmp_path, sid)
    (tmp_path / "notes.txt").write_text("ignored")
    assert wfb.discover_samples(tmp_path) == ["SAMN1", "SAMN2", "SAMN3"]


# --------------------------------------------------------------------------- one genome


def test_write_one_genome_writes_plain_flat_rows(tmp_path):
    """The store holds ``[n_proteins, dim]`` in flat order — the layout the segment locator reads."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    emb = _write_esm_store(esm, "SAMN1", n_proteins=6, dim=4)
    out.mkdir()
    row = wfb.write_one_genome(_DoublingModel(), "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)

    assert row["status"] == "ok" and row["n_proteins"] == 6 and row["dim"] == 4
    store = torch.load(out / f"SAMN1{wfb.STORE_SUFFIX}", map_location="cpu")
    assert set(store) == {"protein_embeddings"}
    got = store["protein_embeddings"]
    assert got.shape == (6, 4), "no batch dim, no padding rows"
    torch.testing.assert_close(got, emb[0] * 2)


def test_written_store_suffix_matches_the_locator_registry():
    """The writer and the reader must agree on the file name, or the screen silently finds no genomes."""
    assert EMBEDDING_STORES["bacformer"] == wfb.STORE_SUFFIX


def test_write_one_genome_records_a_missing_esm_store(tmp_path):
    """A genome with no ESM store is recorded, not raised — one gap must not kill a shard."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    esm.mkdir()
    out.mkdir()
    row = wfb.write_one_genome(_DoublingModel(), "ABSENT", esm, out, device="cpu", store_dtype=torch.float32)
    assert row["status"] == "missing_esm"
    assert not list(out.iterdir())


def test_write_one_genome_records_a_forward_failure(tmp_path):
    """A model that raises leaves a manifest row with the error, no output file, and no exception."""

    class _Boom(_DoublingModel):
        def forward(self, *a, **k):
            raise RuntimeError("CUDA out of memory")

    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1")
    out.mkdir()
    row = wfb.write_one_genome(_Boom(), "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)
    assert row["status"] == "error" and "CUDA out of memory" in row["error"]
    assert not list(out.iterdir()), "a failed genome must not leave a partial .pt for --skip-existing to trust"


def test_non_finite_output_is_refused(tmp_path):
    """A NaN in the forward is caught here rather than surfacing as a silent head failure weeks later."""

    class _Nan(_DoublingModel):
        def forward(self, protein_embeddings=None, return_dict=True, **kwargs):
            out = protein_embeddings.float() * 2
            out[0, 0, 0] = float("nan")
            return {"last_hidden_state": out}

    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1")
    out.mkdir()
    row = wfb.write_one_genome(_Nan(), "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)
    assert row["status"] == "error" and "non-finite" in row["error"]
    assert not list(out.iterdir())


# --------------------------------------------------------------------------- the contig-id guard


def test_contig_id_guard_passes_when_ids_are_unchanged():
    """The plain store's contig ids reach the model un-cast, so the guard is silent."""
    store = {"contig_ids": torch.tensor([[0.0, 1.0, 300.0]])}
    wfb._assert_contig_ids_exact(store, {"contig_ids": store["contig_ids"].clone()})


def test_contig_id_guard_catches_a_bf16_rounded_id():
    """bf16 rounds contig 257 to 256; Bacformer would then add contig 256's embedding to 257's proteins."""
    store = {"contig_ids": torch.tensor([[0.0, 1.0, 257.0]])}
    rounded = store["contig_ids"].to(torch.bfloat16)
    assert int(rounded[0, 2]) == 256, "precondition: bf16 keeps 8 significant bits, so 257 is not exact"
    with pytest.raises(ValueError, match="contig_ids changed value"):
        wfb._assert_contig_ids_exact(store, {"contig_ids": rounded})


def test_contig_id_guard_is_silent_without_contig_ids():
    """A store that carries no contig ids is not an error — the model simply skips that embedding."""
    wfb._assert_contig_ids_exact({}, {})


# --------------------------------------------------------------------------- the run loop


def test_run_writes_a_manifest_and_skips_existing(tmp_path, monkeypatch):
    """``--skip-existing`` resumes a shard, and the manifest records the model, dtype and every genome."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    for sid in ("SAMN1", "SAMN2", "SAMN3"):
        _write_esm_store(esm, sid)
    monkeypatch.setattr(wfb, "load_bacformer_model", lambda device, dtype: _DoublingModel(dtype))

    manifest = tmp_path / "m1.json"
    rows = wfb.run(["SAMN1", "SAMN2"], esm, out, device="cpu", dtype_key="fp32",
                   skip_existing=True, manifest_path=manifest)
    assert [r["status"] for r in rows] == ["ok", "ok"]
    first = json.loads(manifest.read_text())
    assert first["n_ok"] == 2 and first["n_skipped_existing"] == 0
    assert first["revision"] == wfb.BACFORMER_REVISION and first["dtype"] == "fp32" and first["mode"] == "frozen"

    manifest2 = tmp_path / "m2.json"
    rows2 = wfb.run(["SAMN1", "SAMN2", "SAMN3"], esm, out, device="cpu", dtype_key="fp32",
                    skip_existing=True, manifest_path=manifest2)
    assert [r["Sample"] for r in rows2] == ["SAMN3"], "the two already written are not redone"
    assert json.loads(manifest2.read_text())["n_skipped_existing"] == 2


def test_run_with_nothing_to_do_never_loads_the_model(tmp_path, monkeypatch):
    """A fully-written shard costs no GPU time at all."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1")
    out.mkdir(parents=True)
    torch.save({"protein_embeddings": torch.zeros(6, 4)}, out / f"SAMN1{wfb.STORE_SUFFIX}")

    def _explode(*a, **k):
        raise AssertionError("the model must not be loaded when there is nothing to do")

    monkeypatch.setattr(wfb, "load_bacformer_model", _explode)
    manifest = tmp_path / "m.json"
    assert wfb.run(["SAMN1"], esm, out, device="cpu", dtype_key="bf16",
                   skip_existing=True, manifest_path=manifest) == []
    assert json.loads(manifest.read_text())["n_skipped_existing"] == 1


def test_run_stores_the_requested_dtype(tmp_path, monkeypatch):
    """``--dtype bf16`` halves the store; the values are the forward's, cast once on the way out."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1")
    monkeypatch.setattr(wfb, "load_bacformer_model", lambda device, dtype: _DoublingModel(dtype))
    wfb.run(["SAMN1"], esm, out, device="cpu", dtype_key="bf16", skip_existing=False, manifest_path=None)
    assert torch.load(out / f"SAMN1{wfb.STORE_SUFFIX}", map_location="cpu")["protein_embeddings"].dtype is torch.bfloat16
