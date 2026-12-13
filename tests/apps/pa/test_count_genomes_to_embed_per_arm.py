"""Sizing an arm: what trains, and what still needs an embedding."""

from __future__ import annotations

import pandas as pd

from bacpredict.apps.pa.count_genomes_to_embed_per_arm import main


def test_counts_missing_embeddings_by_annotation_source(tmp_path):
    arm = tmp_path / "arm"
    esm = tmp_path / "esm"
    arm.mkdir()
    esm.mkdir()
    rows = [(f"p{i}", "paeruginosa", "1" if i % 2 else "0", "train" if i < 6 else "validate" if i < 8 else "holdout")
            for i in range(10)]  # fmt: skip
    rows += [(f"e{i}", "ecoli", "1" if i % 2 else "0", "train") for i in range(10)]
    pd.DataFrame(rows, columns=["Sample", "species", "ast_label", "split"]).to_csv(arm / "drugx_split.csv", index=False)
    for i in range(10):
        (esm / f"p{i}_esm_embeddings.pt").touch()
    (esm / "e0_esm_embeddings.pt").touch()
    annotation = tmp_path / "annotation.csv"
    pd.DataFrame({"Sample": [f"e{i}" for i in range(9)], "n_cds": [1000.0] * 9}).to_csv(annotation, index=False)
    status = tmp_path / "status.tsv"
    pd.DataFrame({"Sample": ["e1", "e2", "e3"], "atb_bakta_status": ["PASS", "PASS", "FAIL"]}).to_csv(
        status, sep="\t", index=False
    )
    out = tmp_path / "out.csv"
    assert main(["--arm", f"a={arm}", "--drugs", "drugx", "--esm-dir", str(esm), "--annotation", str(annotation),
                 "--atb-status", str(status), "--ms-per-protein", "3.6", "--seconds-per-step", "3",
                 "--out", str(out)]) == 0  # fmt: skip
    t = pd.read_csv(out)
    r = t[(t["arm"] == "a") & (t["drug"] == "drugx")].iloc[0]
    assert (r["n_train"], r["n_validate"], r["n_holdout"]) == (16, 2, 2)
    assert (r["train_paeruginosa"], r["train_ecoli"], r["steps_per_epoch"]) == (6, 10, 2)
    assert (r["n_genomes"], r["n_embedded"], r["n_to_embed"]) == (20, 11, 9)
    assert (r["to_embed_atb_bakta"], r["to_embed_needs_annotation"]) == (2, 7)
    assert (r["to_embed_n_cds"], r["to_embed_no_cds_count"]) == (8000, 1)  # e9 has no count
    assert r["esm_gpu_hours"] == round(8000 * 3.6 / 3.6e6, 1)
    assert set(t["arm"]) == {"a", "union of arms"}
