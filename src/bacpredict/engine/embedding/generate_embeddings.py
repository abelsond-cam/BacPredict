"""Generate ESM-C embeddings for genome assemblies (GPU).

Processes pre-generated protein sequences through ESM-C (ESM++) and saves the
Bacformer-input tensors as `{sample_id}_esm_embeddings.pt`. This is the format
downstream fine-tuning consumes (`LabelInjectingFileDataset`).

Pass `--bacformer-embeddings` to additionally run those tensors through the
Bacformer model and save its contextualised outputs to
`{sample_id}_bacformer_embeddings.pt`. ESM-C-only is the default (~99 % of
downstream uses). Models are loaded once and reused across genomes.
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import torch
from bacformer.pp import (
    compute_genome_protein_embeddings,
    protein_embeddings_to_inputs,
)
from tqdm import tqdm
from transformers import AutoModel

from bacpredict.engine.embedding.sample_list import read_samples_file

# The refreshed Bacformer complete-genomes model (not the MAG-trained one).
BACFORMER_MODEL_ID = "macwiatrak/bacformer-large-masked-complete-genomes"

# ⛔ PIN THE REVISION. This repo is loaded with `trust_remote_code=True`, so the *modelling code*
# (`modeling_bacformer.py`) can change under us on `main` while the weights do not — and it has, twice:
#   aeb56c93 (2026-04-28) -> ab3a91a2 (2026-05-25) -> 84f85c37 (2026-08-11)
# All three resolve to the SAME `model.safetensors` (one physical file, sha256 f48fc313…, 1,727,103,188 B);
# `config.json` is one shared blob too. ONLY `modeling_bacformer.py` differs. So an unpinned load silently
# changes what an embedding MEANS while every checksum you would think to compare stays equal.
#   * ab3a91a2 is the fix the model card documents ("a bug … which resulted in a significant drop in the
#     quality of the output embeddings … re-download and use the latest model revision").
#   * 84f85c37 is `choijein0410:fix-rope-buffer-reinit` (Bacformer#33), and is NOT in the model card:
#     RoPE `inv_freq` is registered `persistent=False`, so it is absent from the checkpoint and was never
#     reinitialised on load — NaN/garbage buffers, inf attention scores. ⚠ It is scoped to transformers >= 5,
#     so at our 4.57.6 it is LATENT, not dormant: a transformers upgrade would activate it on an unpinned
#     revision with nothing failing. That is why the revision is pinned even though today's version is safe.
# Measured consequence of not pinning: the Klebsiella Bacformer store held TWO representations at once —
# mean row norm 22.22 vs 17.37, cosine 0.037 between them, and not a permutation.
BACFORMER_REVISION = "84f85c37a05e55559142b842c1569e265183b554"

# ESM-C (protein LM, 960-d) — PIN the revision. `bacformer.pp.load_plm`'s unpinned
# `esmc` default now resolves to a broken `main` (commit 286a9db NameErrors at import)
# and is not in our HF cache. `0c0b9c57` is the exact 960-d upload that produced the
# CSD3 production store (byte-match proven: cosine 0.999 = bf16 rounding). Loading it
# here reproduces that store and works from the pre-cached $HF_HOME on a GPU node with
# no egress. Mirrors nuna's load_models.load_esmc + esm_residue_level's pin.
ESMC_MODEL_PATH = "Synthyra/ESMplusplus_small"
ESMC_REVISION = "0c0b9c57a7c3da867c8512176ecddb3922816f80"


def load_esmc_pinned(device: str, dtype=torch.bfloat16):
    """Load the pinned 960-d ESM-C on ``device`` in eval mode; return ``(model, tokenizer)``.

    Exactly ``load_plm(model_type="esmc")`` minus the broken-``main`` default: pins
    :data:`ESMC_REVISION`. ``model.tokenizer`` is the model's own tokenizer (as `load_plm`
    uses); feed both to ``compute_genome_protein_embeddings``.
    """
    model = (
        AutoModel.from_pretrained(ESMC_MODEL_PATH, revision=ESMC_REVISION, trust_remote_code=True)
        .to(device)
        .eval()
        .to(dtype)
    )
    return model, model.tokenizer


def load_bacformer_model(device: str, dtype="auto") -> torch.nn.Module:
    """Load the frozen Bacformer complete-genomes model, on ``device``, in eval mode.

    Single source of truth for loading Bacformer — reused by this script's
    embedding pipeline and by :mod:`bacpredict.engine.concat.bacformer_genome_vectors`.
    ``dtype="auto"`` lets HF pick the checkpoint dtype (works on CPU for Stage-A
    smoke); pass ``torch.bfloat16`` to force the GPU pipeline's historical dtype.

    **Pinned to** :data:`BACFORMER_REVISION` — see the comment there for why an unpinned load is a silent
    correctness hazard rather than a reproducibility nicety. Every Bacformer embedding in either project
    comes through this function, so this is the one place the pin has to hold.
    """
    model = AutoModel.from_pretrained(
        BACFORMER_MODEL_ID, revision=BACFORMER_REVISION, trust_remote_code=True, torch_dtype=dtype
    )
    return model.to(device).eval()


def bacformer_last_hidden_state(model: torch.nn.Module, inputs: dict) -> torch.Tensor:
    """Run a frozen Bacformer forward and return its ``last_hidden_state`` tensor.

    ``inputs`` is the Bacformer-input bundle (``protein_embeddings``,
    ``special_tokens_mask``/``attention_mask``, ``token_type_ids`` …) already on
    the model's device.
    """
    with torch.no_grad():
        outputs = model(**inputs, return_dict=True)
    return outputs["last_hidden_state"]


def bacformer_attention_weights(model: torch.nn.Module, inputs: dict) -> list[torch.Tensor]:
    """Run a frozen Bacformer forward and return its **intrinsic** self-attention weights.

    Mirrors the method Maciej uses in Bacformer's operon-prediction analysis
    (``run_collect_attention_weight_layers_by_distance``): set ``return_attn_weights=True``
    so ``BacformerModelOutput.attentions`` is populated. The ``BacformerLarge`` model threads
    the flag through every forward down to ``RotaryMultiHeadAttention``, which then computes
    the explicit softmax (instead of fused SDPA) and returns the per-layer weights.

    Parameters
    ----------
    model : torch.nn.Module
        A frozen ``BacformerLargeModel`` (from :func:`load_bacformer_model`).
    inputs : dict
        The forward kwargs (``protein_embeddings`` / ``attention_mask`` / ``contig_ids``),
        already on the model device.

    Returns
    -------
    list of torch.Tensor
        One tensor per layer, each shape ``(batch, n_heads, n_tokens, n_tokens)`` — the
        attention from every query token (dim −2) to every key token (dim −1). Restrict to
        protein tokens with the flat index, and average over heads / layers downstream.
    """
    with torch.no_grad():
        outputs = model(**inputs, return_attn_weights=True, return_dict=True)
    return outputs["attentions"]

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("bacformer_embeddings_processing.log"),
    ],
)
logger = logging.getLogger(__name__)


def find_protein_sequence_files(input_dir: Path, limit: int | None = None) -> list[Path]:
    """Find all protein sequence parquet files in the input directory.

    Args:
        input_dir: Directory to search for protein sequence parquet files
        limit: Optional limit on number of files (takes first n if set)

    Returns
    -------
        List of paths to protein sequence parquet files
    """
    logger.info(f"Finding all *_protein_sequences.parquet files in {input_dir}")
    protein_files = sorted(input_dir.glob("*_protein_sequences.parquet"))

    logger.info(f"Found {len(protein_files)} total files")

    if limit:
        protein_files = protein_files[:limit]
        logger.info(f"Processing first {limit} files")

    return protein_files


def protein_files_from_samples_file(input_dir: Path, samples_file: Path, limit: int | None = None,
                                    md5: str | None = None) -> list[Path]:
    """The parquets of a sample list, in list order: ``input_dir / f"{s}_protein_sequences.parquet"``.

    Used instead of :func:`find_protein_sequence_files` when the parquet directory is a store shared across
    cohorts (see :mod:`bacpredict.engine.embedding.sample_list`). The list must be sorted and unique; whether
    each parquet exists is checked by the caller, after slicing, so an array task stats only its own slice.

    Parameters
    ----------
    input_dir : Path
        Directory holding ``<Sample>_protein_sequences.parquet``.
    samples_file : Path
        One sample per non-blank line, sorted and unique.
    limit : int, optional
        Take only the first ``limit`` samples (falsy: all, as for :func:`find_protein_sequence_files`).
    md5 : str, optional
        The md5 the list must have, checked against the bytes that are parsed (``--samples-md5``).

    Returns
    -------
    list of Path
        One parquet path per listed sample, whether or not each exists.

    Raises
    ------
    ValueError
        If the list's md5 is not ``md5``, or it is empty, unsorted or holds a duplicate.
    """
    samples = read_samples_file(samples_file, md5=md5)
    if limit:
        samples = samples[:limit]
    return [input_dir / f"{s}_protein_sequences.parquet" for s in samples]


def extract_sample_id(filepath: Path) -> str:
    """Extract sample ID from protein sequence parquet filepath.

    Example: /path/to/SAMD00052611_protein_sequences.parquet -> SAMD00052611

    Args:
        filepath: Path to the protein sequence parquet file

    Returns
    -------
        Sample ID string
    """
    # The sample ID is the filename without _protein_sequences.parquet suffix
    return filepath.stem.replace("_protein_sequences", "")


def check_embeddings_exist(sample_id: str, esm_dir: Path, bacformer_dir: Path | None) -> bool:
    """Check if embeddings already exist as .pt files.

    Args:
        sample_id: Sample ID to check
        esm_dir: Directory containing ESM embeddings
        bacformer_dir: Directory containing Bacformer embeddings, or None to
            skip the Bacformer-side check (ESM-only mode)

    Returns
    -------
        True if the ESM `.pt` exists (and, when `bacformer_dir` is provided, the
        Bacformer `.pt` also exists); False otherwise
    """
    if not (esm_dir / f"{sample_id}_esm_embeddings.pt").exists():
        return False
    if bacformer_dir is None:
        return True
    return (bacformer_dir / f"{sample_id}_bacformer_embeddings.pt").exists()


def _atomic_torch_save(obj, path: Path) -> None:
    """``torch.save`` to a unique sibling ``.part`` file, then rename it into place.

    ``--skip-existing`` trusts any file at the final name, so a save cut short by a wall-time kill must never
    leave one there: it would be skipped on every rerun and fail only inside a later fine-tune's DataLoader.
    The ``.part`` name matches no ``*_embeddings.pt`` glob.

    ⚠ **The temp name carries the writer's pid.** With a shared ``<name>.part`` two processes writing the same
    genome interleave their bytes into one file that is the right shape and dtype, loads without error, and is
    rows of both — measured 2 of 3 times on a 4-way race. The losing writer also hits ``FileNotFoundError``
    when the winner's ``finally`` unlinks the shared temp under it. ``os.replace`` is atomic per *source*, so
    a per-process source makes the last writer win whole, which is the worst case this can have. (A store
    directory should still never have two arrays writing it at once — see ``apps/pa/CLAUDE.md`` — this makes
    the accident survivable rather than silent.)
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_protein_sequences(protein_seq_path: Path) -> tuple[str, list]:
    """Load protein sequences from parquet file.

    Args:
        protein_seq_path: Path to the protein sequences parquet file

    Returns
    -------
        Tuple of (sample_id, protein_sequences)
    """
    df = pd.read_parquet(protein_seq_path)
    sample_id = df["sample_id"].iloc[0]
    protein_sequences = df["protein_sequence"].iloc[0]
    return sample_id, protein_sequences


def process_genome_from_protein_sequences(
    protein_seq_path: Path,
    esm_model: torch.nn.Module,
    esm_tokenizer,
    bacformer_model: torch.nn.Module | None,
    device: str,
    esm_dir: Path,
    bacformer_dir: Path | None,
    batch_size: int = 128,
    max_proteins: int = 6000,
    max_contigs: int = 1000,
    save_dtype: torch.dtype = torch.float32,
) -> tuple[str, bool, str]:
    """Process a single genome from pre-generated protein sequences.

    Always saves the ESM-C embeddings (Bacformer-input tensor format). If
    `bacformer_model` and `bacformer_dir` are both provided, also runs the
    Bacformer forward pass and saves its contextualised output.

    Args:
        protein_seq_path: Path to the protein sequences parquet file
        esm_model: Loaded ESM model for protein embeddings
        esm_tokenizer: ESM tokenizer
        bacformer_model: Loaded Bacformer model, or None to skip the Bacformer stage
        device: Device to run inference on
        esm_dir: Directory to save ESM embeddings
        bacformer_dir: Directory to save Bacformer embeddings, or None to skip
        batch_size: Batch size for ESM embedding computation
        max_proteins: Maximum number of proteins per genome
        max_contigs: Maximum number of contigs per genome
        save_dtype: dtype the embedding tensors are stored in (``protein_embeddings`` and the Bacformer
            output). ``torch.bfloat16`` halves the store; ESM-C already runs in bf16, and the trainer casts its
            weights to bf16. Masks and contig ids keep their historical float32 either way — contig ids in
            bf16 would round above 256.

    Returns
    -------
        Tuple of (sample_id, success, error_message)
    """
    sample_id = extract_sample_id(protein_seq_path)

    try:
        # Load protein sequences from parquet
        logger.debug(f"Processing {sample_id}: Loading protein sequences")
        _, protein_sequences = load_protein_sequences(protein_seq_path)

        # Generate protein embeddings using ESM model (GPU)
        logger.debug(f"Processing {sample_id}: Generating protein embeddings with ESM")
        protein_embeddings = compute_genome_protein_embeddings(
            model=esm_model,
            tokenizer=esm_tokenizer,
            protein_sequences=protein_sequences,
            model_type="esmc",
            batch_size=batch_size,
            max_prot_seq_len=1024,
            genome_pooling_method=None,
        )

        # Pack into Bacformer-input tensors (also the schema downstream training expects)
        logger.debug(f"Processing {sample_id}: Converting to Bacformer inputs")
        bacformer_inputs = protein_embeddings_to_inputs(
            protein_embeddings=protein_embeddings,
            max_n_proteins=max_proteins,
            max_n_contigs=max_contigs,
            bacformer_model_type="large",
        )

        # Move inputs to device
        bacformer_inputs = {k: v.to(device) for k, v in bacformer_inputs.items()}

        # Save ESM embeddings (bacformer_inputs) as .pt file
        esm_output_path = esm_dir / f"{sample_id}_esm_embeddings.pt"
        logger.debug(f"Processing {sample_id}: Saving ESM embeddings to {esm_output_path}")
        esm_embeddings_cpu = {k: v.float().cpu() for k, v in bacformer_inputs.items()}
        esm_embeddings_cpu["protein_embeddings"] = esm_embeddings_cpu["protein_embeddings"].to(save_dtype)
        _atomic_torch_save(esm_embeddings_cpu, esm_output_path)

        # Optional Bacformer stage
        if bacformer_model is not None and bacformer_dir is not None:
            logger.debug(f"Processing {sample_id}: Generating Bacformer embeddings")
            last_hidden_state = bacformer_last_hidden_state(bacformer_model, bacformer_inputs)
            bacformer_output_path = bacformer_dir / f"{sample_id}_bacformer_embeddings.pt"
            logger.debug(f"Processing {sample_id}: Saving Bacformer embeddings to {bacformer_output_path}")
            bacformer_embeddings_cpu = last_hidden_state.float().cpu().to(save_dtype)
            _atomic_torch_save(bacformer_embeddings_cpu, bacformer_output_path)

        return sample_id, True, ""

    except Exception as e:  # noqa: BLE001
        error_msg = f"Error processing {sample_id}: {str(e)}"
        logger.error(error_msg)
        return sample_id, False, error_msg


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description="Generate ESM-C embeddings for genome assemblies "
        "(opt-in Bacformer outputs via --bacformer-embeddings)."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Limit number of genomes to process (for testing)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for ESM embedding computation (default: 128)",
    )
    parser.add_argument(
        "--max-proteins",
        type=int,
        default=6000,
        help="Maximum number of proteins per genome (default: 6000)",
    )
    parser.add_argument(
        "--save-dtype",
        choices=["float32", "bfloat16"],
        default="float32",
        help="dtype of the stored embeddings (default float32; bfloat16 halves the store — protein "
        "embeddings and Bacformer outputs only, masks and contig ids stay float32)",
    )
    parser.add_argument(
        "--esm-dtype",
        choices=["bfloat16", "float32"],
        default="bfloat16",
        help="dtype ESM-C's weights and arithmetic run in (default bfloat16, as bacformer.pp.load_plm casts it and "
        "as every store so far was made). float32 is the precision check: pair it with --save-dtype float32 and a "
        "separate --esm-dir, since its values are not bf16 values",
    )
    parser.add_argument(
        "--max-contigs",
        type=int,
        default=1000,
        help="Maximum number of contigs per genome (default: 1000)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip genomes that have already been processed",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to use for inference (default: cuda:0)",
    )
    parser.add_argument(
        "--start-idx",
        type=int,
        default=None,
        help="Start index for processing files (for array jobs)",
    )
    parser.add_argument(
        "--end-idx",
        type=int,
        default=None,
        help="End index for processing files (for array jobs)",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        required=True,
        help="Directory of *_protein_sequences.parquet files (e.g. "
        "$BACPREDICT_DATA_ROOT/processed/train_kleb_ast/protein_sequences; see docs/ISAMBARD_DATA.md).",
    )
    parser.add_argument(
        "--samples-file",
        type=Path,
        default=None,
        help="Embed these samples only: one per non-blank line, sorted and unique. The work list becomes "
        "<input-dir>/<Sample>_protein_sequences.parquet in list order instead of the directory's whole listing "
        "(needed where the directory is shared across cohorts); --n, --start-idx and --end-idx slice it, and a "
        "listed parquet missing from the slice exits before the model loads.",
    )
    parser.add_argument(
        "--samples-md5",
        default=None,
        help="With --samples-file: exit before the model loads unless the list's md5 is this. Checked against the "
        "very bytes that are parsed, so a list rewritten after the array script's own md5 check is still caught.",
    )
    parser.add_argument(
        "--esm-dir",
        type=Path,
        default=None,
        required=True,
        help="Output directory for ESM embeddings (e.g. "
        "$BACPREDICT_DATA_ROOT/processed/train_kleb_ast/esm).",
    )
    parser.add_argument(
        "--bacformer-dir",
        type=Path,
        default=None,
        help="Output directory for Bacformer embeddings (required with --bacformer-embeddings; e.g. "
        "$BACPREDICT_DATA_ROOT/processed/train_kleb_ast/bacformer).",
    )
    parser.add_argument(
        "--bacformer-embeddings",
        action="store_true",
        help="Also generate Bacformer contextualised embeddings alongside the "
        "ESM-C embeddings (off by default).",
    )

    args = parser.parse_args()
    if args.samples_md5 is not None and args.samples_file is None:
        parser.error("--samples-md5 needs --samples-file")

    # Setup input directory path
    input_dir = args.input_dir
    logger.info(f"Input directory: {input_dir}")

    # Setup output directories
    esm_dir = args.esm_dir
    esm_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"ESM embeddings directory: {esm_dir}")

    if args.bacformer_embeddings and args.bacformer_dir is None:
        parser.error("--bacformer-dir is required when --bacformer-embeddings is set")
    bacformer_dir: Path | None = args.bacformer_dir if args.bacformer_embeddings else None
    if bacformer_dir is not None:
        bacformer_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Bacformer embeddings directory: {bacformer_dir}")
    else:
        logger.info("Bacformer stage disabled (pass --bacformer-embeddings to enable)")

    # Find all protein sequence parquet files (takes first n if --n is set), or a sample list's.
    # The new paths' errors go through sys.exit, not the logger: logging here is configured after bacformer's
    # import has already configured the root logger, so its records can be lost.
    if args.samples_file is not None:
        try:
            protein_files = protein_files_from_samples_file(input_dir, args.samples_file, limit=args.n,
                                                            md5=args.samples_md5)
        except (OSError, ValueError) as e:
            sys.exit(f"--samples-file: {e}")
    else:
        protein_files = find_protein_sequence_files(input_dir, limit=args.n)

    if not protein_files:
        logger.error(f"No protein sequence parquet files found in {input_dir}")
        logger.error("Please run generate_protein_sequences.py first to generate protein sequences")
        sys.exit(1)

    # Apply array job slicing BEFORE --skip-existing. Each task's slice indexes
    # the full sorted parquet list, so its responsibility set is fixed regardless
    # of when the task is scheduled or how many `.pt` files siblings have written
    # in the meantime. Slicing after --skip-existing introduced a race where
    # late-starting tasks indexed a shrunken list and left gaps no task covered.
    if args.start_idx is not None and args.end_idx is not None:
        total_files = len(protein_files)
        protein_files = protein_files[args.start_idx:args.end_idx]
        logger.info(f"Array job slice: processing files {args.start_idx} to {args.end_idx} of {total_files}")
        logger.info(f"Files in this slice: {len(protein_files)}")

    # A listed genome without its parquet would otherwise fail per genome, inside a task that still exits 0.
    # Only this slice is checked: every listed sample is in exactly one task's slice, and a stat per sample of a
    # ~68k list in every task would cost each GPU task minutes on cold Lustre metadata.
    if args.samples_file is not None:
        missing = [f.name for f in protein_files if not f.exists()]
        if missing:
            sys.exit(f"{len(missing)} listed samples have no parquet in {input_dir} (e.g. {missing[:5]}); "
                     "run the protein stage for them first")

    # Filter out files that already have embeddings if requested (within slice)
    if args.skip_existing:
        original_count = len(protein_files)
        protein_files = [
            f for f in protein_files
            if not check_embeddings_exist(extract_sample_id(f), esm_dir, bacformer_dir)
        ]
        skipped = original_count - len(protein_files)
        if skipped > 0:
            logger.info(f"Skipping {skipped} genomes that already have embeddings")

    if not protein_files:
        logger.info("Nothing to do in this slice (all already have embeddings)")
        return

    # Setup device
    device = args.device
    logger.info(f"Using device: {device}")

    # Load ESM model (protein language model) - ONCE, pinned revision (see load_esmc_pinned)
    logger.info(f"Loading pinned ESM-C ({ESMC_MODEL_PATH}@{ESMC_REVISION[:8]}) in {args.esm_dtype}...")
    esm_model, esm_tokenizer = load_esmc_pinned(device, dtype=getattr(torch, args.esm_dtype))
    logger.info("ESM model loaded")

    # Load Bacformer model - ONCE (only when --bacformer-embeddings is set)
    bacformer_model: torch.nn.Module | None = None
    if args.bacformer_embeddings:
        logger.info("Loading Bacformer model...")
        bacformer_model = load_bacformer_model(device, dtype=torch.bfloat16)
        logger.info("Bacformer model loaded")

    # Process genomes
    results = {"success": [], "failed": []}
    error_log = []
    genome_times = []

    # Record start time
    overall_start_time = time.time()
    logger.info("=" * 80)
    logger.info(f"STARTING PROCESSING: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"Total genomes to process: {len(protein_files)}")
    logger.info("=" * 80)

    for idx, protein_file in enumerate(tqdm(protein_files, desc="Processing genomes"), 1):
        genome_start = time.time()

        sample_id, success, error_msg = process_genome_from_protein_sequences(
            protein_file,
            esm_model,
            esm_tokenizer,
            bacformer_model,
            device,
            esm_dir,
            bacformer_dir,
            batch_size=args.batch_size,
            max_proteins=args.max_proteins,
            max_contigs=args.max_contigs,
            save_dtype=getattr(torch, args.save_dtype),
        )

        genome_elapsed = time.time() - genome_start
        genome_times.append(genome_elapsed)

        if success:
            results["success"].append(sample_id)
            logger.info(f"[{idx}/{len(protein_files)}] {sample_id}: SUCCESS ({genome_elapsed:.1f}s)")
        else:
            results["failed"].append(sample_id)
            error_log.append({"sample_id": sample_id, "error": error_msg})
            logger.warning(f"[{idx}/{len(protein_files)}] {sample_id}: FAILED ({genome_elapsed:.1f}s)")

        # Log timing estimates every 10 genomes
        if idx % 10 == 0 and genome_times:
            avg_time = sum(genome_times) / len(genome_times)
            remaining = len(protein_files) - idx
            est_remaining = timedelta(seconds=int(avg_time * remaining))
            logger.info(f"Average time per genome: {avg_time:.1f}s, Estimated time remaining: {est_remaining}")

    # Calculate total elapsed time
    overall_elapsed = time.time() - overall_start_time

    # Summary
    logger.info("=" * 80)
    logger.info(f"PROCESSING COMPLETE: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)
    logger.info(f"Total time elapsed: {timedelta(seconds=int(overall_elapsed))}")
    logger.info(f"Successfully processed: {len(results['success'])} genomes")
    logger.info(f"Failed: {len(results['failed'])} genomes")

    if genome_times:
        avg_time = sum(genome_times) / len(genome_times)
        min_time = min(genome_times)
        max_time = max(genome_times)
        logger.info("Timing statistics:")
        logger.info(f"  - Average: {avg_time:.1f}s per genome")
        logger.info(f"  - Min: {min_time:.1f}s")
        logger.info(f"  - Max: {max_time:.1f}s")
        logger.info(f"  - Total genomes processed: {len(genome_times)}")

    if error_log:
        error_log_path = Path("bacformer_embeddings_errors.log")
        with open(error_log_path, "w") as f:
            for entry in error_log:
                f.write(f"{entry['sample_id']}: {entry['error']}\n")
        logger.info(f"Error details saved to {error_log_path}")

    logger.info("=" * 80)


if __name__ == "__main__":
    main()
