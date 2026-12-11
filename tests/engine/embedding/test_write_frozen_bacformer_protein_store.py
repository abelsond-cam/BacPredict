"""Unit tests for the frozen-Bacformer per-protein store writer (CPU, synthetic stores)."""

from __future__ import annotations

import json
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bacpredict.engine.embedding import write_frozen_bacformer_protein_store as wfb  # noqa: E402
from bacpredict.engine.embedding.segment_locator import EMBEDDING_STORES  # noqa: E402


class _DoublingModel(torch.nn.Module):
    """Stands in for Bacformer: ``last_hidden_state = 2 * protein_embeddings``, so rows stay identifiable."""

    def __init__(self, dtype: torch.dtype = torch.float32, hidden_size: int = 4) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=dtype))
        self.seen: list[dict] = []
        # The real model carries both: hidden_size catches a transposed output, max_token_type_embeddings
        # is the size of the contig embedding table an out-of-range contig id would index past.
        self.config = types.SimpleNamespace(hidden_size=hidden_size, max_token_type_embeddings=1000)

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
    wfb._assert_contig_ids_usable(store, {"contig_ids": store["contig_ids"].clone()}, max_contig_id=1000)


def test_contig_id_guard_catches_a_bf16_rounded_id():
    """bf16 rounds contig 257 to 256; Bacformer would then add contig 256's embedding to 257's proteins."""
    store = {"contig_ids": torch.tensor([[0.0, 1.0, 257.0]])}
    rounded = store["contig_ids"].to(torch.bfloat16)
    assert int(rounded[0, 2]) == 256, "precondition: bf16 keeps 8 significant bits, so 257 is not exact"
    with pytest.raises(ValueError, match="contig_ids changed value"):
        wfb._assert_contig_ids_usable(store, {"contig_ids": rounded}, max_contig_id=1000)


def test_contig_id_guard_is_silent_without_contig_ids():
    """A store that carries no contig ids is not an error — the model simply skips that embedding."""
    wfb._assert_contig_ids_usable({}, {}, max_contig_id=1000)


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


# --------------------------------------------------------------------------- alignment, end to end


def test_padding_rows_are_dropped_and_flat_order_is_preserved(tmp_path):
    """Only ``attention_mask == 1`` rows are written, in order — an off-by-one or a reorder fails this."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    esm.mkdir()
    out.mkdir()
    emb = torch.arange(6 * 4, dtype=torch.float32).reshape(1, 6, 4)
    torch.save({"protein_embeddings": emb,
                "attention_mask": torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 1.0]]),
                "contig_ids": torch.zeros(1, 6)}, esm / f"SAMN1{wfb.ESM_SUFFIX}")

    row = wfb.write_one_genome(_DoublingModel(), "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)
    assert row["status"] == "ok" and row["n_proteins"] == 4 and row["input_len"] == 6
    got = torch.load(out / f"SAMN1{wfb.STORE_SUFFIX}", map_location="cpu")["protein_embeddings"]
    torch.testing.assert_close(got, emb[0][[0, 1, 3, 5]] * 2)


def test_an_output_longer_than_the_input_is_refused(tmp_path):
    """An injected CLS would shift every flat index, so the length guard must stop the write."""

    class _ExtraRow(_DoublingModel):
        def forward(self, protein_embeddings=None, return_dict=True, **kwargs):
            out = protein_embeddings.float() * 2
            return {"last_hidden_state": torch.cat([out[:, :1], out], dim=1)}

    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1", n_proteins=6)
    out.mkdir()
    row = wfb.write_one_genome(_ExtraRow(), "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)
    assert row["status"] == "error" and "misaligned" in row["error"]
    assert not list(out.iterdir())


def test_a_transposed_output_is_refused(tmp_path):
    """A ``[1, dim, n]`` output is caught by the length guard whenever n != dim.

    ⚠ A *square* transpose (exactly ``hidden_size`` proteins — 960 here) is invisible to any shape check
    and is **not** caught. It is left uncaught deliberately: the model returns ``(B, S, D)`` unchanged at
    the pinned revision, so the only route to it is an upstream API change, which would break the
    non-square genomes of the same run loudly and immediately.
    """

    class _Transposed(_DoublingModel):
        def forward(self, protein_embeddings=None, return_dict=True, **kwargs):
            return {"last_hidden_state": (protein_embeddings.float() * 2).transpose(1, 2)}

    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1", n_proteins=6, dim=4)
    out.mkdir()
    row = wfb.write_one_genome(_Transposed(), "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)
    assert row["status"] == "error" and "misaligned" in row["error"]
    assert not list(out.iterdir())


def test_an_output_of_the_wrong_width_is_refused(tmp_path):
    """Right number of rows, wrong hidden size — a truncated or re-projected output must not be stored."""

    class _Narrow(_DoublingModel):
        def forward(self, protein_embeddings=None, return_dict=True, **kwargs):
            return {"last_hidden_state": (protein_embeddings.float() * 2)[:, :, :2]}

    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1", n_proteins=6, dim=4)
    out.mkdir()
    row = wfb.write_one_genome(_Narrow(), "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)
    assert row["status"] == "error" and "hidden size" in row["error"]
    assert not list(out.iterdir())


def test_the_model_receives_the_mask_and_the_contig_ids(tmp_path):
    """The forward must be the full one — a bare embedding matrix would drop the genome's structure."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1", n_proteins=6)
    out.mkdir()
    model = _DoublingModel()
    wfb.write_one_genome(model, "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)

    assert len(model.seen) == 1
    seen = model.seen[0]
    assert set(seen) >= {"protein_embeddings", "attention_mask", "contig_ids"}
    assert seen["protein_embeddings"].shape == (1, 6, 4)
    np.testing.assert_array_equal(seen["contig_ids"][0].numpy(), np.array([0, 1, 2, 0, 1, 2]))


def test_an_out_of_range_contig_id_is_refused_before_the_forward(tmp_path):
    """Past the contig embedding table, CUDA raises a *sticky* assert that would kill the whole shard."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    esm.mkdir()
    out.mkdir()
    torch.save({"protein_embeddings": torch.zeros(1, 3, 4), "attention_mask": torch.ones(1, 3),
                "contig_ids": torch.tensor([[0.0, 1.0, 5000.0]])}, esm / f"SAMN1{wfb.ESM_SUFFIX}")
    model = _DoublingModel()
    row = wfb.write_one_genome(model, "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)
    assert row["status"] == "error" and "contig id 5000" in row["error"]
    assert not model.seen, "refused before the forward, not after it"


def test_a_zero_row_output_is_refused(tmp_path):
    """A store with no proteins is right-shaped, finite and silently useless; it must not be written."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    esm.mkdir()
    out.mkdir()
    torch.save({"protein_embeddings": torch.zeros(1, 3, 4), "attention_mask": torch.zeros(1, 3),
                "contig_ids": torch.zeros(1, 3)}, esm / f"SAMN1{wfb.ESM_SUFFIX}")
    row = wfb.write_one_genome(_DoublingModel(), "SAMN1", esm, out, device="cpu", store_dtype=torch.float32)
    assert row["status"] == "error"
    assert not list(out.iterdir())


# --------------------------------------------------------------------------- the CLI's ordering


def test_main_applies_limit_then_shard_then_skip_existing(tmp_path, monkeypatch):
    """Skip-existing must act INSIDE an already-fixed slice, or concurrent tasks disagree on who owns what."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    samples = [f"SAMN{i:02d}" for i in range(10)]
    for sid in samples:
        _write_esm_store(esm, sid)
    out.mkdir()
    # Pre-write one genome that falls in shard 0's slice of the first 8; a naive implementation that
    # filtered before sharding would pull SAMN04 into shard 0 and leave shard 1 overlapping it.
    torch.save({"protein_embeddings": torch.zeros(6, 4)}, out / f"SAMN00{wfb.STORE_SUFFIX}")
    monkeypatch.setattr(wfb, "load_bacformer_model", lambda device, dtype: _DoublingModel(dtype))
    monkeypatch.setattr("sys.argv", [
        "prog", "--esm-dir", str(esm), "--out-dir", str(out), "--dtype", "fp32", "--skip-existing",
        "--device", "cpu", "--limit", "8", "--shard-index", "0", "--n-shards", "2",
        "--manifest", str(tmp_path / "m.json"),
    ])
    wfb.main()

    manifest = json.loads((tmp_path / "m.json").read_text())
    assert manifest["n_requested"] == 4, "limit 8 then shard 0 of 2 == SAMN00..03, before skip-existing"
    assert manifest["n_skipped_existing"] == 1
    assert [r["Sample"] for r in manifest["genomes"]] == ["SAMN01", "SAMN02", "SAMN03"]


def test_main_rejects_a_zero_limit(tmp_path, monkeypatch):
    """``--limit 0`` used to be falsy and silently mean "all"; it is now an error."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1")
    monkeypatch.setattr("sys.argv", ["prog", "--esm-dir", str(esm), "--out-dir", str(out), "--limit", "0"])
    with pytest.raises(SystemExit):
        wfb.main()


def test_manifest_records_the_input_row_count_for_every_genome(tmp_path, monkeypatch):
    """Without input_len beside n_proteins, a manifest cannot say whether rows were dropped."""
    esm, out = tmp_path / "esm", tmp_path / "bacformer"
    _write_esm_store(esm, "SAMN1", n_proteins=6)
    monkeypatch.setattr(wfb, "load_bacformer_model", lambda device, dtype: _DoublingModel(dtype))
    manifest = tmp_path / "m.json"
    wfb.run(["SAMN1"], esm, out, device="cpu", dtype_key="fp32", skip_existing=False, manifest_path=manifest)
    row = json.loads(manifest.read_text())["genomes"][0]
    assert row["input_len"] == 6 and row["n_proteins"] == 6


def test_atomic_save_uses_a_writer_unique_temp_name(tmp_path):
    """A shared .part name lets two writers splice one file; the pid makes os.replace the only race."""
    import os

    from bacpredict.engine.embedding.generate_embeddings import _atomic_torch_save

    target = tmp_path / "x.pt"
    seen = []
    real_save = torch.save

    def _spy(obj, path, *a, **k):
        seen.append(str(path))
        return real_save(obj, path, *a, **k)

    original = torch.save
    try:
        torch.save = _spy
        _atomic_torch_save({"protein_embeddings": torch.zeros(2, 2)}, target)
    finally:
        torch.save = original
    assert seen and str(os.getpid()) in seen[0] and seen[0].endswith(".part")
    assert target.exists() and not list(tmp_path.glob("*.part"))
