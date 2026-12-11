r"""GPU — the **frozen** Bacformer's contextualised per-protein vectors for a cohort, one forward per genome.

Reads each genome's existing ESM-C store (``<Sample>_esm_embeddings.pt``), runs **one** forward of the
never-fine-tuned complete-genomes model, and writes its ``last_hidden_state`` real-protein rows, in flat
protein order, to ``<Sample>_bacformer_embeddings.pt``. Nothing is re-embedded: ESM-C is not loaded.

Why this store exists
---------------------
The per-segment linear-head screen (:mod:`bacpredict.engine.segment_amr_lr.per_segment_lr`) asks whether a
drug's signal is present in a *single* gene's vector. ESM-C answers that for the protein in isolation;
Bacformer answers it for the protein **in its genomic context**, which is the representation a fine-tune
actually starts from. Running the screen on both says whether a signal the model misses was ever in its
input. One forward per genome serves every segment, so the store is built once and reused by every drug.

Layout — what one file holds
----------------------------
A dict with a single tensor, ``protein_embeddings``, of shape ``[n_proteins, hidden]`` (960 for
bacformer-large), one row per real protein **in flat order** — the same order as
:func:`bacpredict.engine.gene_lr.locate_gene.flatten_proteins`, the parquet's CDS order, and a Nuna
assignment table's ``flat_index``. This is the plain ``[n, dim]`` layout
:data:`bacpredict.engine.embedding.segment_locator.EMBEDDING_STORES` reads as ``store_kind="bacformer"``,
and it is deliberately **not** the padded/interleaved bundle the ESM store uses: special-token and padding
rows are dropped here, once, so no downstream reader has to re-derive which rows are real.

⚠ It is also **not** the layout ``generate_embeddings --bacformer-embeddings`` writes under the same file
name (that one keeps the full ``[1, T, dim]`` output, special tokens and all). Keep the two in separate
directories; this writer's manifest records which it is.

Precision
---------
``--dtype`` sets both the forward and the stored values. ``bf16`` (default) is the precision every
Bacformer fine-tune trains in and the one the GPU pipeline has always used; ``fp32`` is the precision
check. **Never load Bacformer with** ``dtype="auto"`` — it resolves to fp32 for bacformer-large and has
cost 7.4 pp of holdout AUROC when it slipped into a training path (root ``CLAUDE.md`` §0.2).

Reproduce
---------
A 10-genome smoke, then the cohort, on one A100::

    python -m bacpredict.engine.embedding.write_frozen_bacformer_protein_store \\
        --esm-dir  $AMR/processed/esm_with_pseudogenes \\
        --out-dir  $AMR/processed/bacformer_frozen_with_pseudogenes \\
        --dtype bf16 --skip-existing --limit 10 \\
        --manifest $AMR/processed/bacformer_frozen_with_pseudogenes/manifest_smoke.json

    python -m bacpredict.engine.embedding.write_frozen_bacformer_protein_store \\
        --esm-dir  $AMR/processed/esm_with_pseudogenes \\
        --out-dir  $AMR/processed/bacformer_frozen_with_pseudogenes \\
        --dtype bf16 --skip-existing \\
        --shard-index $SLURM_ARRAY_TASK_ID --n-shards 8 \\
        --manifest $OUT/manifests/shard_$SLURM_ARRAY_TASK_ID.json

Each shard takes a contiguous block of the sorted work list, so a genome belongs to exactly one shard
however late that shard is scheduled, and ``--skip-existing`` makes a resubmit resume rather than redo.
Every file is written through a ``.part`` sibling and renamed, so a wall-time kill never leaves a
truncated ``.pt`` that ``--skip-existing`` would then trust.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch

from bacpredict.engine.concat.bacformer_genome_vectors import forward_inputs
from bacpredict.engine.embedding.generate_embeddings import (
    BACFORMER_MODEL_ID,
    BACFORMER_REVISION,
    _atomic_torch_save,
    bacformer_last_hidden_state,
    load_bacformer_model,
)
from bacpredict.engine.embedding.protein_pooling import real_protein_indices, real_protein_rows
from bacpredict.engine.embedding.sample_list import read_samples_file

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

ESM_SUFFIX = "_esm_embeddings.pt"
STORE_SUFFIX = "_bacformer_embeddings.pt"

#: ``--dtype`` → the dtype the model runs in *and* the store holds. bf16 is what every fine-tune trains in.
DTYPES: dict[str, torch.dtype] = {"bf16": torch.bfloat16, "fp32": torch.float32}


def discover_samples(esm_dir: Path, *, suffix: str = ESM_SUFFIX) -> list[str]:
    """Every sample with an ESM store in ``esm_dir``, sorted — the default work list.

    Sorting is what makes a shard's membership reproducible: :func:`shard_bounds` cuts this order, so two
    tasks of one array agree on who owns which genome without talking to each other.
    """
    return sorted(p.name[: -len(suffix)] for p in Path(esm_dir).glob(f"*{suffix}"))


def shard_bounds(n_items: int, shard_index: int, n_shards: int) -> tuple[int, int]:
    """``(start, end)`` of one contiguous shard of ``n_items``, balanced to within one item.

    The first ``n_items % n_shards`` shards take one extra item. Contiguous rather than strided so a
    shard's slice is a readable range in the log, and so a half-finished array leaves a contiguous gap
    that ``--skip-existing`` closes on resubmit.

    Raises
    ------
    ValueError
        If ``n_shards`` is not positive, or ``shard_index`` is outside ``[0, n_shards)``.
    """
    if n_shards <= 0:
        raise ValueError(f"--n-shards must be positive, got {n_shards}")
    if not 0 <= shard_index < n_shards:
        raise ValueError(f"--shard-index {shard_index} is outside [0, {n_shards})")
    base, extra = divmod(n_items, n_shards)
    start = shard_index * base + min(shard_index, extra)
    return start, start + base + (1 if shard_index < extra else 0)


def _assert_contig_ids_usable(store: dict, inputs: dict, *, max_contig_id: int | None) -> None:
    """Fail unless the contig ids reaching the model are the store's, value for value, and in range.

    Bacformer uses them as a lookup index — ``x = x + self.contig_embeddings(contig_ids.long())`` — so a
    contig id that changed value on the way in adds **another contig's** embedding to every protein of
    that contig. bf16 keeps 8 significant bits, so it represents every integer exactly only up to 256:
    257 becomes 256, and in the 512–1,024 range only multiples of 4 survive. *P. aeruginosa* draft
    assemblies routinely run past that — 1,358 of the 9,291 QC'd genomes have more than 256 contigs —
    so a float cast is not a theoretical risk here.

    :func:`~bacpredict.engine.concat.bacformer_genome_vectors.forward_inputs` passes contig ids through
    un-cast for the plain per-protein store this writer reads, so in practice this guard never fires.
    It is here because the *other* branch of that function — the padded/interleaved bundle — does cast
    every floating tensor to the model dtype, and nothing but this check stands between a future bundle
    store and a silently mis-contextualised embedding.

    Raises
    ------
    ValueError
        If the store carries contig ids and the forward kwargs' differ from them as integers.
    """
    source = store.get("contig_ids", store.get("contig_idx", store.get("token_type_ids")))
    passed = inputs.get("contig_ids", inputs.get("token_type_ids"))
    if source is None or passed is None:
        return
    if not torch.equal(source.detach().cpu().long(), passed.detach().cpu().long()):
        raise ValueError(
            "contig_ids changed value in the cast to the model dtype: Bacformer indexes its contig "
            "embedding table with them, so this genome would be contextualised against the wrong "
            f"contigs (store max {int(source.max())}; bf16 is exact only up to 256)."
        )
    # Out of range is an nn.Embedding index error, which on CUDA is a *sticky device-side assert*: every
    # later call in the process fails, including the cache clear, so one bad genome would take the rest of
    # the shard's wall time with it. Caught here it is one recorded per-genome failure.
    if max_contig_id is not None and int(source.max()) > max_contig_id:
        raise ValueError(
            f"contig id {int(source.max())} exceeds the model's contig embedding table "
            f"(max index {max_contig_id}); the forward would raise a device-side assert."
        )


@torch.no_grad()
def write_one_genome(
    model: torch.nn.Module,
    sample_id: str,
    esm_dir: Path,
    out_dir: Path,
    *,
    device: str,
    store_dtype: torch.dtype,
) -> dict:
    """One genome: read its ESM store, run one frozen forward, write its real-protein rows.

    Returns
    -------
    dict
        A manifest row — ``Sample``, ``status`` (``ok`` / ``missing_esm`` / ``error``), ``n_proteins``,
        ``dim``, ``seconds`` and, on failure, ``error``. A genome that fails is **recorded, never dropped
        silently**: the shard still exits 0 and the manifest is what the check reads.
    """
    row: dict = {"Sample": sample_id, "status": "error", "n_proteins": None, "dim": None,
                 "input_len": None, "seconds": None}
    started = time.time()
    esm_path = Path(esm_dir) / f"{sample_id}{ESM_SUFFIX}"
    if not esm_path.exists():
        row["status"], row["error"] = "missing_esm", f"no {esm_path}"
        row["seconds"] = round(time.time() - started, 3)
        return row
    try:
        store = torch.load(esm_path, map_location="cpu", weights_only=False)
        input_len = int(store["protein_embeddings"].shape[1])
        row["input_len"] = input_len
        real_idx = real_protein_indices(store, input_len)
        config = getattr(model, "config", None)
        model_dtype = next(model.parameters()).dtype
        inputs = forward_inputs(store, device, model_dtype)
        _assert_contig_ids_usable(store, inputs,
                                  max_contig_id=getattr(config, "max_token_type_embeddings", None))
        lhs = bacformer_last_hidden_state(model, inputs)
        # real_protein_rows carries the day-one guard: the output must align 1:1 with the input rows, or
        # every flat index (and so every Nuna node id) is off by an injected CLS.
        rows = real_protein_rows(lhs, real_idx.to(lhs.device), input_len=input_len)
        out = rows.to(store_dtype).cpu().contiguous()
        # The row count is the whole contract with the Nuna flat index, so it is asserted, not assumed —
        # a zero-row or short store is right-shaped, finite, and silently wrong.
        if out.dim() != 2 or int(out.shape[0]) != int(real_idx.numel()) or out.shape[0] == 0:
            raise ValueError(f"wrote {tuple(out.shape)} for {int(real_idx.numel())} real proteins")
        hidden = getattr(config, "hidden_size", None)
        if hidden is not None and int(out.shape[1]) != int(hidden):
            raise ValueError(f"width {int(out.shape[1])} is not the model's hidden size {int(hidden)} "
                             "— the output is transposed or truncated")
        if not torch.isfinite(out.float()).all():
            raise ValueError("non-finite values in last_hidden_state")
        _atomic_torch_save({"protein_embeddings": out}, Path(out_dir) / f"{sample_id}{STORE_SUFFIX}")
        row.update(status="ok", n_proteins=int(out.shape[0]), dim=int(out.shape[1]))
    except Exception as exc:  # noqa: BLE001 — one bad genome must not kill the shard; it is recorded instead
        row["error"] = f"{type(exc).__name__}: {exc}"
        logger.warning("%s FAILED: %s", sample_id, row["error"])
    finally:
        if device.startswith("cuda"):
            try:
                torch.cuda.empty_cache()
            except RuntimeError as exc:  # a sticky device-side assert would otherwise escape the except
                logger.error("%s: CUDA is wedged (%s); this shard will fail every remaining genome",
                             sample_id, exc)
    row["seconds"] = round(time.time() - started, 3)
    return row


def run(
    samples: list[str],
    esm_dir: Path,
    out_dir: Path,
    *,
    device: str,
    dtype_key: str,
    skip_existing: bool,
    manifest_path: Path | None,
    log_every: int = 25,
) -> list[dict]:
    """Write the store for ``samples``; return the manifest rows (also written to ``manifest_path``).

    The model is loaded **once**, after the skip-existing filter, so a shard with nothing to do costs no
    GPU time at all.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = samples
    skipped = 0
    if skip_existing:
        todo = [s for s in samples if not (out_dir / f"{s}{STORE_SUFFIX}").exists()]
        skipped = len(samples) - len(todo)
        logger.info("skip-existing: %d of %d already written", skipped, len(samples))
    if not todo:
        logger.info("nothing to do")
        rows: list[dict] = []
    else:
        store_dtype = DTYPES[dtype_key]
        logger.info("loading frozen Bacformer %s@%s in %s", BACFORMER_MODEL_ID, BACFORMER_REVISION[:8], dtype_key)
        model = load_bacformer_model(device, dtype=store_dtype)
        rows = []
        for i, sample_id in enumerate(todo, 1):
            rows.append(write_one_genome(model, sample_id, esm_dir, out_dir, device=device, store_dtype=store_dtype))
            if i % log_every == 0 or i == len(todo):
                done = [r for r in rows if r["status"] == "ok"]
                per = sum(r["seconds"] for r in rows) / len(rows)
                logger.info("%d/%d written (%d ok), %.2f s/genome", i, len(todo), len(done), per)

    if manifest_path is not None:
        manifest = {
            "model": BACFORMER_MODEL_ID,
            "revision": BACFORMER_REVISION,
            "mode": "frozen",
            "dtype": dtype_key,
            "layout": "last_hidden_state real-protein rows, flat order, [n_proteins, dim]",
            "esm_dir": str(Path(esm_dir).resolve()),
            "out_dir": str(out_dir.resolve()),
            "n_requested": len(samples),
            "n_skipped_existing": skipped,
            "n_ok": sum(r["status"] == "ok" for r in rows),
            "n_failed": sum(r["status"] != "ok" for r in rows),
            "genomes": rows,
        }
        Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
        Path(manifest_path).write_text(json.dumps(manifest, indent=2))
        logger.info("manifest → %s", manifest_path)
    return rows


def main() -> None:
    """CLI — see the module docstring for the two commands this is run with."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--esm-dir", type=Path, required=True, help="dir of <Sample>_esm_embeddings.pt (read-only).")
    ap.add_argument("--out-dir", type=Path, required=True, help="dir for <Sample>_bacformer_embeddings.pt.")
    ap.add_argument("--samples-file", type=Path, default=None,
                    help="work list: one Sample per non-blank line, sorted and unique (engine/embedding/sample_list). "
                         "Default: every sample with an ESM store in --esm-dir, sorted.")
    ap.add_argument("--samples-md5", default=None, help="with --samples-file: the md5 the list must have.")
    ap.add_argument("--limit", type=int, default=None, help="take only the first N of the work list (the smoke).")
    ap.add_argument("--shard-index", type=int, default=None, help="this task's shard of the work list (0-based).")
    ap.add_argument("--n-shards", type=int, default=None, help="how many contiguous shards the work list is cut into.")
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="bf16",
                    help="precision of BOTH the forward and the stored values (default bf16, as every fine-tune "
                         "trains in; fp32 is the precision check).")
    ap.add_argument("--skip-existing", action="store_true", help="skip genomes already in --out-dir (resume).")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--manifest", type=Path, default=None, help="where this run's manifest JSON is written.")
    args = ap.parse_args()

    if (args.shard_index is None) != (args.n_shards is None):
        ap.error("--shard-index and --n-shards go together")
    if args.samples_md5 is not None and args.samples_file is None:
        ap.error("--samples-md5 needs --samples-file")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1 (omit it to take the whole work list)")

    if args.samples_file is not None:
        samples = read_samples_file(args.samples_file, md5=args.samples_md5)
    else:
        samples = discover_samples(args.esm_dir)
    if not samples:
        raise SystemExit(f"no samples: nothing matching *{ESM_SUFFIX} in {args.esm_dir}")
    if args.limit:
        samples = samples[: args.limit]
    if args.n_shards is not None:
        start, end = shard_bounds(len(samples), args.shard_index, args.n_shards)
        logger.info("shard %d/%d: samples [%d, %d) of %d", args.shard_index, args.n_shards, start, end, len(samples))
        samples = samples[start:end]

    run(samples, args.esm_dir, args.out_dir, device=args.device, dtype_key=args.dtype,
        skip_existing=args.skip_existing, manifest_path=args.manifest)


if __name__ == "__main__":
    main()
