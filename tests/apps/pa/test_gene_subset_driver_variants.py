"""One knob picks the store, and the same knob names the output directory.

The three arms of the two-layer gene head differ only in what fills each gene's slot: ESM's 960
columns, frozen Bacformer's 960, or both end to end. They write the same filenames, so if a
Bacformer run could be pointed at the ESM directory it would overwrite the matrices of record
without a word. It cannot, because the variant that chooses the store is the variant that names the
directory — and these tests hold those two together.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

DRIVER = (
    Path(__file__).resolve().parents[3]
    / "src/bacpredict/apps/pa/scripts/run_pa_gene_subset_heads.sh"
)
VARIANTS = ["esm", "bacformer", "esm_bacformer"]


def _resolve(variant: str | None, *, extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Source the driver's settings and read back what one variant resolves to.

    The driver dispatches on its first argument, so an unknown one exits after the settings block —
    which is exactly the part under test, and runs nothing.
    """
    env = {
        "PA_DRUG": "ciprofloxacin",
        "BACPREDICT_AMR_ROOT": "/amr",
        "BACPREDICT_CPU_ACCOUNT": "acct",
        "BACPREDICT_CPU_PARTITION": "",
        "BACPREDICT_LOGS": "/logs",
        "PATH": "/usr/bin:/bin",
        **({"PA_EMBEDDING_VARIANT": variant} if variant else {}),
        **(extra_env or {}),
    }
    # The driver's settings run at the top and its dispatch at the bottom, where an unknown stage
    # exits 2 — and `source` makes that exit this shell. The trap fires on the way out, when every
    # setting is still in scope, so what is read back is the driver's own, never a copy.
    script = (
        "trap 'printf \"STORE_KIND=%s\\nSTORE_DIR=%s\\nEXTRA_FLAGS=%s\\nLAYERED_OUT=%s\\n"
        "LAYER1_BATCH=%s\\n\" \"$STORE_KIND\" \"$STORE_DIR\" \"$EXTRA_FLAGS\" "
        "\"$LAYERED_OUT\" \"$LAYER1_BATCH\"' EXIT\n"
        f'source "{DRIVER}" __settings_only__ >/dev/null 2>&1\n'
    )
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
    resolved = dict(
        line.split("=", 1) for line in out.stdout.splitlines() if "=" in line
    )
    assert "LAYERED_OUT" in resolved, f"driver did not resolve: {out.stdout}\n{out.stderr}"
    return resolved


def test_the_default_is_esm_and_its_paths_are_unchanged() -> None:
    """No variant set must be the arm of record, down to the directory every number was read from."""
    default, explicit = _resolve(None), _resolve("esm")
    assert default == explicit
    assert default["STORE_KIND"] == "esm"
    assert default["STORE_DIR"] == "/amr/processed/esm_with_pseudogenes"
    assert default["EXTRA_FLAGS"] == ""
    assert default["LAYERED_OUT"].endswith("/gene_subset_heads/layered_gene_head")
    assert default["LAYER1_BATCH"] == "500"


def test_bacformer_swaps_the_store_and_nothing_else() -> None:
    resolved = _resolve("bacformer")
    assert resolved["STORE_KIND"] == "bacformer"
    assert resolved["STORE_DIR"] == "/amr/processed/bacformer_frozen_with_pseudogenes"
    assert resolved["EXTRA_FLAGS"] == ""
    assert resolved["LAYERED_OUT"].endswith("/layered_gene_head_bacformer")


def test_the_concatenated_arm_reads_esm_first_then_bacformer() -> None:
    """Column order is part of the arm: ESM is --embed-dir, Bacformer the appended store."""
    resolved = _resolve("esm_bacformer")
    assert resolved["STORE_KIND"] == "esm"
    assert resolved["STORE_DIR"] == "/amr/processed/esm_with_pseudogenes"
    assert resolved["EXTRA_FLAGS"] == (
        "--extra-store '/amr/processed/bacformer_frozen_with_pseudogenes:bacformer'"
    )
    assert resolved["LAYERED_OUT"].endswith("/layered_gene_head_esm_bacformer")
    # Twice the columns, so half the batch by default — the memory per batch is what is held constant.
    assert resolved["LAYER1_BATCH"] == "250"


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_variant_writes_somewhere_of_its_own(variant: str) -> None:
    """The guarantee that matters: no two variants can be made to share an output directory."""
    others = [v for v in VARIANTS if v != variant]
    mine = _resolve(variant)["LAYERED_OUT"]
    assert mine not in {_resolve(other)["LAYERED_OUT"] for other in others}


def test_an_unknown_variant_refuses_rather_than_falling_back_to_esm() -> None:
    """A typo must not silently write Bacformer scores into the ESM directory."""
    env = {
        "PA_DRUG": "ciprofloxacin", "BACPREDICT_AMR_ROOT": "/amr", "BACPREDICT_CPU_ACCOUNT": "acct",
        "BACPREDICT_CPU_PARTITION": "", "BACPREDICT_LOGS": "/logs", "PATH": "/usr/bin:/bin",
        "PA_EMBEDDING_VARIANT": "bacfromer",
    }
    out = subprocess.run(["bash", str(DRIVER), "__settings_only__"],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 2
    assert "PA_EMBEDDING_VARIANT" in out.stderr
