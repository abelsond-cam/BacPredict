"""Unit tests for the single-protein substitution counterfactual."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from bacpredict.engine.explain.substitute_wt_protein import (
    DONOR_MODES,
    GeneSelector,
    NodeSelector,
    build_parser,
    donor_embedding,
    gene_rows,
    read_genome_groups,
    read_mic_sigma,
    resolve_donor_pool,
    score_to_prob,
)

ESM_SUFFIX = "_esm.pt"
PARQUET_SUFFIX = "_proteins.parquet"


def _write_genome(tmp_path, sample, genes, embeddings):
    """Write one genome's protein parquet (nested, one contig) and its embedding store."""
    pd.DataFrame([{
        "contig_idx": [0],
        "gene_name": [list(genes)],
        "protein_name": [[g or "" for g in genes]],
        "protein_sequence": [["M" * 10] * len(genes)],
        "start": [list(range(len(genes)))],
        "end": [[i + 9 for i in range(len(genes))]],
        "protein_id": [[f"{sample}_{i}" for i in range(len(genes))]],
    }]).to_parquet(tmp_path / f"{sample}{PARQUET_SUFFIX}")
    torch.save({"prot_embeddings": embeddings}, tmp_path / f"{sample}{ESM_SUFFIX}")


class _Assignments:
    """Minimal stand-in for NunaAssignments: per genome, the node of each protein in flat order."""

    def __init__(self, mapping):
        self._mapping = {k: np.asarray(v, dtype=np.int32) for k, v in mapping.items()}

    def node_ids(self, genome_id):
        """The genome's per-protein node array, or ``None`` when it is not in the table."""
        return self._mapping.get(genome_id)


# ---------------------------------------------------------------------------------------------
# Selecting the protein
# ---------------------------------------------------------------------------------------------
def test_gene_rows_returns_the_flat_index(tmp_path) -> None:
    """The returned index must be the embedding tensor's row, in flat contig order."""
    _write_genome(tmp_path, "S1", ["dnaA", "rpoB", "gyrA"], torch.zeros(3, 4))
    assert gene_rows("S1", "rpoB", tmp_path, PARQUET_SUFFIX) == [1]
    assert gene_rows("S1", "RPOB", tmp_path, PARQUET_SUFFIX) == [1], "match must ignore case"
    assert gene_rows("S1", "katG", tmp_path, PARQUET_SUFFIX) == []


def test_gene_rows_reports_every_copy(tmp_path) -> None:
    """A multi-copy gene returns all its indices so the caller can refuse, not silently pick one."""
    _write_genome(tmp_path, "S2", ["rpoB", "dnaA", "rpoB"], torch.zeros(3, 4))
    assert gene_rows("S2", "rpoB", tmp_path, PARQUET_SUFFIX) == [0, 2]


def test_the_two_selectors_agree_on_the_same_protein(tmp_path) -> None:
    """A Nuna node and a Bakta symbol naming the same gene must give the same flat index.

    This is the whole point of making the selector an interface: everything downstream — the donor,
    the splice, the manifest — is identical, and only the way the protein was named differs.
    """
    _write_genome(tmp_path, "S1", ["dnaA", "gyrA", "parC"], torch.zeros(3, 4))
    by_gene = GeneSelector("gyrA", tmp_path, PARQUET_SUFFIX)
    by_node = NodeSelector(1762, _Assignments({"S1": [9, 1762, 2204]}))
    assert by_gene.rows("S1") == by_node.rows("S1") == [1]


def test_node_selector_reports_every_copy_and_an_absent_genome() -> None:
    """Absence and multi-copy are different findings; neither may be silently coerced to the other."""
    assignments = _Assignments({"S1": [1762, 5, 1762], "S2": [5, 6]})
    selector = NodeSelector(1762, assignments)
    assert selector.rows("S1") == [0, 2], "both copies, so the caller can refuse"
    assert selector.rows("S2") == [], "absent"
    assert selector.rows("S_unknown") == [], "not in the assignment table at all"


def test_selectors_describe_themselves_for_the_manifest(tmp_path) -> None:
    """The manifest must say which protein was substituted and how it was named."""
    assert GeneSelector("rpoB", tmp_path, PARQUET_SUFFIX).describe() == "gene=rpoB"
    assert NodeSelector(1762, _Assignments({})).describe() == "nuna_node=1762"


# ---------------------------------------------------------------------------------------------
# The donor
# ---------------------------------------------------------------------------------------------
def test_donor_embedding_averages_only_single_copy_genomes(tmp_path) -> None:
    """A paralogue must not be blended into the counterfactual.

    Averaging a two-copy genome's gene would mean the donor is partly a different protein, which
    blurs exactly the comparison the substitution exists to make.
    """
    _write_genome(tmp_path, "W1", ["rpoB", "dnaA"], torch.tensor([[1.0, 1.0], [9.0, 9.0]]))
    _write_genome(tmp_path, "W2", ["dnaA", "rpoB"], torch.tensor([[9.0, 9.0], [3.0, 3.0]]))
    _write_genome(tmp_path, "W3", ["rpoB", "rpoB"], torch.tensor([[99.0, 99.0], [99.0, 99.0]]))

    donor, n_donors, _ = donor_embedding(
        ["W1", "W2", "W3"], GeneSelector("rpoB", tmp_path, PARQUET_SUFFIX),
        tmp_path, ESM_SUFFIX, "cpu", torch.float32)

    assert n_donors == 2, "the two-copy genome must be skipped"
    np.testing.assert_allclose(donor.numpy(), np.array([2.0, 2.0]), rtol=1e-6)


def test_donor_pool_rms_reports_how_tight_the_consensus_is(tmp_path) -> None:
    """A donor mean says nothing on its own; the spread is what says whether it is a blur.

    Identical donors must give exactly zero, and the measured value must be the RMS distance from
    the mean, so a later run can be compared against this one.
    """
    _write_genome(tmp_path, "T1", ["rpoB"], torch.tensor([[5.0, 0.0]]))
    _write_genome(tmp_path, "T2", ["rpoB"], torch.tensor([[5.0, 0.0]]))
    selector = GeneSelector("rpoB", tmp_path, PARQUET_SUFFIX)
    _, _, tight = donor_embedding(["T1", "T2"], selector, tmp_path, ESM_SUFFIX, "cpu", torch.float32)
    assert tight == pytest.approx(0.0)

    _write_genome(tmp_path, "B1", ["rpoB"], torch.tensor([[0.0, 0.0]]))
    _write_genome(tmp_path, "B2", ["rpoB"], torch.tensor([[6.0, 8.0]]))  # L2 10 from B1, mean halfway
    _, _, blurred = donor_embedding(["B1", "B2"], selector, tmp_path, ESM_SUFFIX, "cpu", torch.float32)
    assert blurred == pytest.approx(5.0)


def test_donor_embedding_raises_when_no_donor_has_the_gene(tmp_path) -> None:
    """Silently returning a zero vector here would look like a valid no-op result."""
    _write_genome(tmp_path, "N1", ["dnaA"], torch.zeros(1, 2))
    with pytest.raises(ValueError, match="no donor genome carried exactly one copy"):
        donor_embedding(["N1"], GeneSelector("rpoB", tmp_path, PARQUET_SUFFIX),
                        tmp_path, ESM_SUFFIX, "cpu", torch.float32)


def test_donor_embedding_skips_a_row_past_the_store(tmp_path) -> None:
    """A parquet longer than its embedding store must not index out of bounds into another gene."""
    _write_genome(tmp_path, "P1", ["dnaA", "rpoB"], torch.tensor([[1.0, 1.0]]))  # store has 1 row
    _write_genome(tmp_path, "P2", ["rpoB"], torch.tensor([[4.0, 4.0]]))
    donor, n_donors, _ = donor_embedding(
        ["P1", "P2"], GeneSelector("rpoB", tmp_path, PARQUET_SUFFIX),
        tmp_path, ESM_SUFFIX, "cpu", torch.float32)
    assert n_donors == 1
    np.testing.assert_allclose(donor.numpy(), np.array([4.0, 4.0]))


# ---------------------------------------------------------------------------------------------
# Who the donors are
# ---------------------------------------------------------------------------------------------
def _pool_args(**overrides):
    """A stand-in argparse namespace for :func:`resolve_donor_pool`."""
    base = {"donor": "susceptible", "donor_group": None, "donor_sample": None, "donor_pool_splits": None}
    base.update(overrides)
    return type("Args", (), base)()


SPLIT_IDS = {"train": ["A", "B"], "validate": ["C"], "holdout": ["D", "E"]}
LABELS = {"A": 0, "B": 1, "C": 0, "D": 1, "E": 0}
GROUPS = {"A": "none", "B": "Thr83Ile", "C": "none", "D": "Thr83Ile", "E": "Asp87Asn+Thr83Ile"}


def test_susceptible_donor_pool_is_every_label_zero_genome() -> None:
    """The default pool is the phenotype, read from the split table — not a catalogue."""
    pool = resolve_donor_pool(_pool_args(), ["A"], LABELS, SPLIT_IDS, GROUPS, build_parser())
    assert pool == ["A", "C", "E"]


def test_no_donor_pool_is_defined_by_the_resistant_label() -> None:
    """A pool of resistant genomes would differ from a susceptible one by lineage, not a determinant.

    The pool a gene no catalogue names gets is its **Nuna node's own membership** (``all`` under
    ``--nuna-node``), which is a statement about the genes. This is a deliberate absence, so it is
    pinned: an added ``resistant`` mode would make the lineage-confounded donor reachable again.
    """
    assert "resistant" not in DONOR_MODES
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--organism", "pa", "--nuna-node", "1", "--cohort-csv", "c.csv",
                                   "--checkpoint", "k", "--out", "o.csv", "--donor", "resistant"])


def test_donor_pool_can_be_narrowed_to_named_splits() -> None:
    """A wild-type consensus drawn only from train must not quietly include the holdout."""
    pool = resolve_donor_pool(
        _pool_args(donor="all", donor_pool_splits=["train"]), ["A"], LABELS, SPLIT_IDS, GROUPS, build_parser())
    assert pool == ["A", "B"]


def test_group_donor_pool_is_the_converse_test() -> None:
    """Splicing a *mutant* copy in is the stronger direction, and it runs through the same path."""
    pool = resolve_donor_pool(
        _pool_args(donor="group", donor_group="Thr83Ile"), ["A"], LABELS, SPLIT_IDS, GROUPS, build_parser())
    assert pool == ["B", "D"], "only the exact group, not every genome carrying Thr83Ile among others"


def test_sample_donor_pool_is_one_genome() -> None:
    """The unaveraged comparison: no mean at all."""
    pool = resolve_donor_pool(
        _pool_args(donor="sample", donor_sample="Z"), ["A"], LABELS, SPLIT_IDS, GROUPS, build_parser())
    assert pool == ["Z"]


def test_a_misspelt_split_is_refused_not_read_as_empty() -> None:
    """Silently returning an empty pool here would make the donor come from nowhere."""
    with pytest.raises(SystemExit):
        resolve_donor_pool(
            _pool_args(donor="all", donor_pool_splits=["evaluate"]), ["A"], LABELS, SPLIT_IDS, GROUPS,
            build_parser())


def test_an_unknown_donor_group_is_refused() -> None:
    """A typo'd group would otherwise give an empty pool and then a cryptic donor error."""
    with pytest.raises(SystemExit):
        resolve_donor_pool(
            _pool_args(donor="group", donor_group="Thr83Leu"), ["A"], LABELS, SPLIT_IDS, GROUPS, build_parser())


def test_a_pool_mode_without_a_split_table_is_refused() -> None:
    """Every pool but ``sample`` is drawn from the split table; without one there is nothing to draw."""
    with pytest.raises(SystemExit):
        resolve_donor_pool(_pool_args(donor="susceptible"), ["A"], {}, {}, {}, build_parser())


# ---------------------------------------------------------------------------------------------
# The model's own link
# ---------------------------------------------------------------------------------------------
def test_sigmoid_and_mic_links_share_a_decision_boundary_at_zero() -> None:
    """``prediction_flipped`` is a sign change, so it must mean the same thing under both links."""
    assert score_to_prob(0.0, "sigmoid", None) == pytest.approx(0.5)
    assert score_to_prob(0.0, "mic", 2.3) == pytest.approx(0.5)
    assert score_to_prob(2.0, "sigmoid", None) == pytest.approx(1 / (1 + math.exp(-2.0)))
    # Phi(mu / sigma): one sigma above the breakpoint is the standard normal's 0.8413.
    assert score_to_prob(2.3, "mic", 2.3) == pytest.approx(0.8413447, abs=1e-6)
    assert score_to_prob(-2.3, "mic", 2.3) == pytest.approx(1 - 0.8413447, abs=1e-6)


def test_the_mic_link_refuses_a_missing_sigma() -> None:
    """Falling back to the sigmoid would silently rescale every probability in the table."""
    with pytest.raises(ValueError, match="positive sigma"):
        score_to_prob(1.0, "mic", None)


def test_mic_sigma_is_found_beside_or_inside_the_checkpoint(tmp_path) -> None:
    """A run dir holds the file only inside its checkpoints; both layouts must resolve."""
    assert read_mic_sigma(tmp_path) is None, "a binary fine-tune has no sigma, and that is not an error"
    (tmp_path / "checkpoint-500").mkdir()
    (tmp_path / "checkpoint-500" / "mic_sigma.json").write_text(json.dumps({"sigma": 2.3058}))
    assert read_mic_sigma(tmp_path) == pytest.approx(2.3058)
    (tmp_path / "mic_sigma.json").write_text(json.dumps({"sigma": 1.5}))
    assert read_mic_sigma(tmp_path) == pytest.approx(1.5), "the checkpoint's own file wins"


def test_mic_sigma_accepts_the_stored_log_sigma(tmp_path) -> None:
    """The trainer keeps the parameter as log sigma; a checkpoint written that way must still read."""
    (tmp_path / "mic_sigma.json").write_text(json.dumps({"log_sigma": math.log(2.0)}))
    assert read_mic_sigma(tmp_path) == pytest.approx(2.0)


# ---------------------------------------------------------------------------------------------
# The catalogue-free group table
# ---------------------------------------------------------------------------------------------
def test_genome_groups_round_trip(tmp_path) -> None:
    """The engine's only knowledge of a variant is this two-column table."""
    path = tmp_path / "groups.csv"
    pd.DataFrame({"Sample": ["A", "B"], "group": ["none", "Thr83Ile"]}).to_csv(path, index=False)
    assert read_genome_groups(path) == {"A": "none", "B": "Thr83Ile"}
    assert read_genome_groups(None) == {}


def test_a_group_table_missing_its_columns_is_refused(tmp_path) -> None:
    """A silently empty group map would send every genome into one unlabelled bucket."""
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Sample": ["A"], "variant": ["Thr83Ile"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="needs columns Sample,group"):
        read_genome_groups(path)


# ---------------------------------------------------------------------------------------------
# The splice itself
# ---------------------------------------------------------------------------------------------
def test_substitution_changes_only_the_target_row(tmp_path) -> None:
    """The splice must touch one row and leave the rest of the genome byte-identical.

    This is the whole validity of the counterfactual: any other change and the shift in the model's
    output is not attributable to the gene.
    """
    original = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    _write_genome(tmp_path, "S1", ["dnaA", "rpoB", "gyrA"], original[0])
    index = gene_rows("S1", "rpoB", tmp_path, PARQUET_SUFFIX)[0]

    donor = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    substituted = original.clone()
    substituted[0, index] = donor

    assert torch.equal(substituted[0, index], donor)
    untouched = [i for i in range(3) if i != index]
    assert torch.equal(substituted[0, untouched], original[0, untouched])


# ---------------------------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------------------------
def test_the_cli_refuses_naming_the_protein_two_ways() -> None:
    """``--gene`` and ``--nuna-node`` select different things; taking both would silently prefer one."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--organism", "pa", "--gene", "gyrA", "--nuna-node", "1762",
                           "--cohort-csv", "c.csv", "--checkpoint", "ck", "--out", "o.csv"])


def test_the_cli_requires_naming_the_protein_at_all() -> None:
    """Neither flag would otherwise run a substitution of nothing."""
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--organism", "pa", "--cohort-csv", "c.csv", "--checkpoint", "ck", "--out", "o.csv"])


def test_the_cli_defaults_are_the_ones_the_method_depends_on() -> None:
    """fp32 and the susceptible donor are method choices, not conveniences: pin them in a test."""
    args = build_parser().parse_args(
        ["--organism", "pa", "--nuna-node", "1762", "--cohort-csv", "c.csv",
         "--checkpoint", "ck", "--out", "o.csv"])
    assert args.dtype == "fp32", "bf16 would quantise a small substitution shift to zero"
    assert args.donor == "susceptible"
    assert args.link == "auto"
