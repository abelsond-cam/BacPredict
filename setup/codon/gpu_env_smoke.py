"""GPU smoke for EBI Codon: torch reaches the GPU in bf16, and Bacformer runs one forward pass offline.

Bacformer is loaded through the engine's own loader, so the revision pin and the dtype are the ones every
real job uses: bf16, cast explicitly. Never ``dtype="auto"``, which resolves to fp32 for Bacformer-large.
The genome is synthetic (random 960-d protein embeddings), sized like a real *P. aeruginosa* genome, so the
peak memory and forward time printed are indicative of a real one. Run via ``gpu_env_smoke.sbatch``.
"""

import argparse
import platform
import time

import numpy as np
import torch
from bacformer.pp import protein_embeddings_to_inputs

from bacpredict.engine.embedding.generate_embeddings import (
    BACFORMER_REVISION,
    bacformer_last_hidden_state,
    load_bacformer_model,
)

GIB = 1024**3


def main() -> None:
    """Run the checks in order; any failure raises."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-proteins", type=int, default=6500, help="synthetic genome size (default ~PsA)")
    args = parser.parse_args()

    print(f"python {platform.python_version()} | torch {torch.__version__} | built for CUDA {torch.version.cuda}")
    assert torch.cuda.is_available(), "torch cannot see a GPU"
    props = torch.cuda.get_device_properties(0)
    print(f"device: {props.name} | {props.total_memory / GIB:.1f} GiB | compute capability {props.major}.{props.minor}")

    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        b = a @ a
    torch.cuda.synchronize()
    tflops = 10 * 2 * 8192**3 / (time.perf_counter() - t0) / 1e12
    assert torch.isfinite(b.float()).all()
    print(f"bf16 matmul: OK, ~{tflops:.0f} TFLOP/s")
    del a, b

    t0 = time.perf_counter()
    model = load_bacformer_model("cuda", dtype=torch.bfloat16)
    dtypes = {p.dtype for p in model.parameters()}
    assert dtypes == {torch.bfloat16}, f"Bacformer parameters are {dtypes}, not bf16"
    print(f"Bacformer @ {BACFORMER_REVISION[:8]} loaded offline in {time.perf_counter() - t0:.1f}s, all params bf16")

    rng = np.random.default_rng(0)
    genome = [rng.standard_normal(960).astype(np.float32) for _ in range(args.n_proteins)]
    inputs = protein_embeddings_to_inputs(
        protein_embeddings=[genome], max_n_proteins=9000, bacformer_model_type="large"
    )
    inputs = {k: v.to("cuda") for k, v in inputs.items()}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    hidden = bacformer_last_hidden_state(model, inputs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    assert torch.isfinite(hidden.float()).all(), "non-finite Bacformer output"
    print(
        f"forward: {args.n_proteins} proteins -> {tuple(hidden.shape)} {hidden.dtype} in {elapsed:.2f}s, "
        f"peak GPU memory {torch.cuda.max_memory_allocated() / GIB:.1f} GiB"
    )
    print("GPU SMOKE PASS")


if __name__ == "__main__":
    main()
