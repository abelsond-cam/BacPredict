"""The driver must spell a penalty strength exactly as the layer-1 writer names its file.

The writer builds its stem with Python's ``{c:g}``; the driver builds every path it hands to
layer 2 from the strength as typed on the command line. A literal ``0.000001`` therefore looked
for ``..._c0.000001.npz`` while layer 1 had written ``..._c1e-06.npz``, and six layer-2 jobs died
in four seconds on a file that was sitting right beside the one they asked for.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from bacpredict.engine.segment_amr_lr.write_per_node_cross_fit_scores import scores_path

DRIVER = (
    Path(__file__).resolve().parents[3]
    / "src/bacpredict/apps/pa/scripts/run_pa_gene_subset_heads.sh"
)
# Every strength any arm has used, plus the two spellings of the same number.
STRENGTHS = ["1", "0.1", "0.01", "0.001", "0.0001", "0.00001", "0.000001", "1e-05", "1e-06"]


def _c_tag_definition() -> str:
    """The driver's own ``c_tag``, lifted out so the test runs it rather than a copy of it."""
    text = DRIVER.read_text()
    match = re.search(r"^c_tag\(\) \{.*\}$", text, flags=re.MULTILINE)
    assert match, "the driver no longer defines c_tag on one line"
    return match.group(0)


@pytest.mark.parametrize("strength", STRENGTHS)
def test_driver_spells_a_strength_as_the_writer_names_it(strength: str) -> None:
    out = subprocess.run(
        ["bash", "-c", f'{_c_tag_definition()}; c_tag "{strength}"'],
        capture_output=True, text=True, check=True,
    )
    assert out.stdout == f"{float(strength):g}"


def test_the_whole_filename_matches_the_writer() -> None:
    """Not just the tag: the path the driver builds is the path the writer wrote."""
    definition = _c_tag_definition()
    for strength in STRENGTHS:
        built = subprocess.run(
            ["bash", "-c", f'{definition}; echo "/out/per_node_cross_fit_logits_cipro_c$(c_tag "{strength}").npz"'],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert built == str(scores_path(Path("/out"), "cipro", float(strength)))
