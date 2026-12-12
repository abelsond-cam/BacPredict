r"""The substitution plan: which Nuna nodes get substituted, with which donor pool, in which job.

Substitution asks the model directly — replace one gene's input vector with a donor one and
re-predict — so unlike an attribution method it needs no assumption about how the model reads the
genome. Running it on **one** gene answers nothing on its own: a shift of 0.4 dilutions means
nothing without knowing what an uninvolved gene's shift is. The comparison *is* the measurement,
which is why this writes a plan over many nodes rather than a command for one.

The nodes come from a per-node linear-head ranking (``per_node_lr_<drug>.csv``), top ``--top-n`` by
holdout AUROC. For the frozen-Bacformer ranking that is a determinant and its chromosomal
neighbours, so the neighbours are the control arm, drawn by the same rule as the determinant and
not chosen by hand.

**The wild type is the ESM consensus over the node's syntelogues in susceptible genomes**
(David, 2026-12-12: *"The donor pool is calculated by nuna ... we are using nuna to define the
syntelogues at each of these positions and that tells us how to calculate a wild type from ESM"*,
then *"I would prefer the wild type to be the ESM consensus over the syntelogue set from the
sensitive genomes only"*). Two things define it, and they are different things:

* **Nuna says which genes are the same gene.** The node is the syntelogue set at that chromosomal
  position — a statement about the genes, with no phenotype and no catalogue in it. That is what
  makes a donor available for all 20 nodes by one rule, including the 18 no catalogue names.
* **Susceptible genomes say which of those copies are wild type.** The mean is taken over the
  members carried by label-0 genomes only, so the consensus is not diluted by the very alleles the
  substitution is meant to remove.

The engine mode is ``--donor susceptible``, which under ``--nuna-node`` means exactly that: the
node's members, from susceptible genomes. ⚠ The converse — a pool of *resistant* genomes — is NOT
available and that is deliberate: it would differ by everything separating resistant genomes from
susceptible ones, lineage above all, and not only by a determinant. A test pins its absence. Where
a catalogue *does* name the gene, ``run_pa_node_substitution.sh submit <gene>`` splits the node's
own members into hit and no-hit pools, which stays a statement about the genes, and the two runs
are read against each other.

The pool is drawn from every split of the drug's split table, as the approved plan specifies. The
donor is an input, not a fitted object, and carries no label beyond "susceptible";
``--donor-pool-splits train`` narrows it to the training genomes if that is ever wanted.

⚠ **``donor_pool_rms`` in each run's manifest is the reading that says whether its wild type means
anything.** A node whose members agree has a tight consensus; a node that is a blur of two alleles
has a mean that is neither of them, and a substitution toward it is then not the counterfactual it
looks like. Nuna also names one real member per node
(``attribution/nuna/node_representative.tsv``), which ``--donor sample`` takes unaveraged — the
comparison to make wherever the RMS says the mean is a blur.

The plan's first six columns are positional and are read by ``pa_substitution_task.sh`` with
``IFS=, read``; every later column is provenance for a human and is ignored by the task. No field
may contain a comma, and ``label`` is used in a filename, so it is restricted to
``node<id>[_<symbol>]``.

Example
-------
The frozen-Bacformer top 20, one wild-type donor each, 20 array tasks::

    python -m bacpredict.apps.pa.build_node_substitution_plan \
        --ranking results/linear_heads/psa/ciprofloxacin/bacformer_frozen_imputed_zero/per_node_lr_ciprofloxacin.csv \
        --drug ciprofloxacin --top-n 20 \
        --labels results/linear_heads/psa/ciprofloxacin/determinant_neighbourhood_node_ranks.csv \
        --out results/substitution/psa/ciprofloxacin/node_substitution_plan.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

#: Donor pools this plan can ask for, and the engine ``--donor`` mode each becomes. There is one.
#: ``susceptible`` is the engine's name for "every label-0 genome of the pool splits", and under
#: ``--nuna-node`` the copy taken from each is that node's — so the pair is Nuna for *which gene*
#: and the phenotype for *which copies are wild type*. ``nodewt`` names the result, not the flag.
DONOR_MODES = {"nodewt": "susceptible"}

#: The six positional columns ``pa_substitution_task.sh`` reads. Order is part of the interface.
PLAN_COLUMNS = ("task_id", "node_id", "label", "donor", "donor_group", "mode")

_SYMBOL_OK = re.compile(r"[^0-9A-Za-z]")


def node_label(node_id: int, symbol: str | None) -> str:
    """``node<id>`` plus a sanitised gene symbol, for a filename and a job name.

    The node id is the identity and comes first; the symbol is a reading aid only, so anything that
    is not alphanumeric is dropped rather than escaped. A display name like ``locus 2546`` carries
    no symbol and yields the bare ``node2546``.

    Parameters
    ----------
    node_id : int
        The Nuna node id.
    symbol : str or None
        A gene symbol to append, or None.

    Returns
    -------
    str
        The label.
    """
    stem = f"node{int(node_id)}"
    if not symbol or not isinstance(symbol, str):
        return stem
    cleaned = _SYMBOL_OK.sub("", symbol)
    if not cleaned or cleaned.casefold().startswith("locus"):
        return stem
    return f"{stem}_{cleaned}"


def select_nodes(ranking: pd.DataFrame, drug: str, top_n: int) -> pd.DataFrame:
    """The top ``top_n`` nodes of a per-node head ranking, by holdout AUROC.

    Parameters
    ----------
    ranking : pandas.DataFrame
        A ``per_node_lr_<drug>.csv`` frame.
    drug : str
        Names the ``eval_auroc_<drug>`` column.
    top_n : int
        How many nodes to take.

    Returns
    -------
    pandas.DataFrame
        ``node_id, rank, auroc, prevalence``, best first.

    Raises
    ------
    ValueError
        If the AUROC column is missing, or the frame holds a node id twice.
    """
    column = f"eval_auroc_{drug}"
    if column not in ranking.columns:
        raise ValueError(f"{column} is not a column of the ranking ({sorted(ranking.columns)})")
    if ranking["node_id"].duplicated().any():
        raise ValueError("the ranking holds a node id more than once")
    ordered = ranking.sort_values(column, ascending=False).reset_index(drop=True)
    chosen = ordered.head(top_n).copy()
    chosen["rank"] = chosen.index + 1
    chosen["auroc"] = chosen[column]
    return chosen[["node_id", "rank", "auroc", "prevalence"]]


def build_plan(nodes: pd.DataFrame, donors: list[str], labels: dict[int, str]) -> pd.DataFrame:
    """One row per (node, donor pool) — the array task table.

    Parameters
    ----------
    nodes : pandas.DataFrame
        From :func:`select_nodes`.
    donors : list of str
        Keys of :data:`DONOR_MODES`, in the order the tasks should be numbered.
    labels : dict
        ``node_id -> gene symbol`` for the label; a node absent here gets the bare ``node<id>``.

    Returns
    -------
    pandas.DataFrame
        The plan, ``task_id`` numbered from 0 so it indexes a SLURM array directly.

    Raises
    ------
    ValueError
        If a donor key is unknown, or a built field would contain a comma.
    """
    unknown = [d for d in donors if d not in DONOR_MODES]
    if unknown:
        raise ValueError(f"unknown donor pools {unknown} (known: {sorted(DONOR_MODES)})")
    rows = []
    for _, node in nodes.iterrows():
        label = node_label(node["node_id"], labels.get(int(node["node_id"])))
        for donor in donors:
            rows.append({
                "task_id": len(rows),
                "node_id": int(node["node_id"]),
                "label": label,
                "donor": DONOR_MODES[donor],
                "donor_group": "",
                "mode": donor,
                "head_rank": int(node["rank"]),
                "head_auroc": round(float(node["auroc"]), 6),
                "prevalence": round(float(node["prevalence"]), 6),
            })
    plan = pd.DataFrame(rows)
    for column in PLAN_COLUMNS:
        if plan[column].astype(str).str.contains(",").any():
            raise ValueError(f"a comma in {column} would break the task script's positional read")
    return plan[list(PLAN_COLUMNS) + ["head_rank", "head_auroc", "prevalence"]]


def read_labels(path: Path | None) -> dict[int, str]:
    """``node_id -> display_name`` from a table that carries both, or an empty map.

    Parameters
    ----------
    path : pathlib.Path or None
        A CSV with ``node_id`` and ``display_name`` columns.

    Returns
    -------
    dict
        The map.
    """
    if path is None:
        return {}
    frame = pd.read_csv(path)
    if "node_id" not in frame.columns or "display_name" not in frame.columns:
        return {}
    frame = frame.dropna(subset=["node_id"]).drop_duplicates(subset=["node_id"])
    return {int(r.node_id): str(r.display_name) for r in frame.itertuples()}


def build_parser() -> argparse.ArgumentParser:
    """The CLI.

    Returns
    -------
    argparse.ArgumentParser
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ranking", type=Path, required=True, help="A per_node_lr_<drug>.csv.")
    parser.add_argument("--drug", required=True, help="Names the eval_auroc_<drug> column.")
    parser.add_argument("--top-n", type=int, default=20, help="How many nodes. Default 20.")
    parser.add_argument("--labels", type=Path, default=None,
                        help="A CSV with node_id and display_name, for readable job and file names.")
    parser.add_argument("--donors", nargs="+", default=["nodewt"],
                        help=f"Donor pools, in task order. Known: {sorted(DONOR_MODES)}.")
    parser.add_argument("--out", type=Path, required=True, help="Where the plan CSV is written.")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Write the plan and a manifest beside it.

    Parameters
    ----------
    argv : list of str or None
        Command line, or None for ``sys.argv``.
    """
    args = build_parser().parse_args(argv)
    ranking = pd.read_csv(args.ranking)
    nodes = select_nodes(ranking, args.drug, args.top_n)
    plan = build_plan(nodes, args.donors, read_labels(args.labels))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plan.to_csv(args.out, index=False)
    manifest = {
        "ranking": str(args.ranking),
        "drug": args.drug,
        "top_n": args.top_n,
        "donors": args.donors,
        "donor_modes": {d: DONOR_MODES[d] for d in args.donors},
        "n_nodes": int(len(nodes)),
        "n_tasks": int(len(plan)),
        "array_range": f"0-{len(plan) - 1}",
        "nodes": [int(n) for n in nodes["node_id"]],
    }
    args.out.with_name(f"{args.out.stem}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(plan.to_string(index=False))
    print(f"\n{len(plan)} tasks over {len(nodes)} nodes -> {args.out}  (--array=0-{len(plan) - 1})")


if __name__ == "__main__":
    main()
