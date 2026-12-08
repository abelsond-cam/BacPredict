"""Cache the pinned embedding models in ``$HF_HOME``, so GPU jobs can load them with ``HF_HUB_OFFLINE=1``.

The revisions come from the engine's own pins (``generate_embeddings.BACFORMER_REVISION`` and
``ESMC_REVISION``), never ``main``: Bacformer is loaded with ``trust_remote_code``, and its modelling code
has changed under an unchanged weights file. Fine-tuned checkpoints need none of this (each ships its own
``modeling_bacformer.py``); the cache serves new fine-tunes and new embeddings.

Run inside a CPU job with network access: ``sbatch setup/codon/cache_models.sbatch``.
"""

import os
from pathlib import Path

from huggingface_hub import snapshot_download

from bacpredict.engine.embedding.generate_embeddings import (
    BACFORMER_MODEL_ID,
    BACFORMER_REVISION,
    ESMC_MODEL_PATH,
    ESMC_REVISION,
)


def main() -> None:
    """Download each pinned model snapshot and record what was cached beside the cache."""
    hf_home = os.environ.get("HF_HOME")
    if not hf_home:
        raise SystemExit("HF_HOME is not set; source ~/.bashrc.d/codon_env.sh first")
    pins = [(BACFORMER_MODEL_ID, BACFORMER_REVISION), (ESMC_MODEL_PATH, ESMC_REVISION)]
    for repo_id, revision in pins:
        path = snapshot_download(repo_id=repo_id, revision=revision)
        print(f"{repo_id}@{revision[:8]} -> {path}")
    manifest = Path(hf_home) / "bacpredict_model_revisions.tsv"
    manifest.write_text("".join(f"{repo_id}\t{revision}\n" for repo_id, revision in pins))
    print(f"revisions recorded in {manifest}")


if __name__ == "__main__":
    main()
