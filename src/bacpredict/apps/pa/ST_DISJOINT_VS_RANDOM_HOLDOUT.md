# ST-disjoint vs random holdout — how much of AMR prediction was lineage

**What this is for.** Choosing which *P. aeruginosa* drug models are worth taking into attribution and
causal-gene work. A model predicting resistance from the determinant should survive being tested on lineages
it has never seen. A model reading clone membership should not. The drop between a random holdout and an
ST-disjoint one is that difference, measured per drug.

> ⛔ [`PROJECT_STATE.md`](../../../PROJECT_STATE.md) is the authority on status and what is in flight.
> **The table below is generated, not hand-written — regenerate it (§6), never edit it.** Every number names
> the artifact it was read from. The holdout itself is specified in
> [`PSA_ST_DISJOINT_HOLDOUT.md`](PSA_ST_DISJOINT_HOLDOUT.md).

## 1. The two panels

Root `$R = /home/dca36/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction`. Both panels are **arm 0** —
BCE on the R/S call, every cell — on the **same Bacformer checkpoint and revision**
(`macwiatrak/bacformer-large-masked-complete-genomes` @ `84f85c37`), bf16, same LR, batch and grad-accum.

| panel | holdout | artifacts |
|---|---|---|
| **random holdout** | random draw; **89–92 % of held-out genomes sit in an ST the model also trained on** | `$R/processed/cross_species_psaonly_v2/{splits,models}/` |
| **ST-disjoint holdout** | the lineage is the unit; **0 % ST overlap with train, on every drug** | `$R/processed/psa_st_disjoint_ardap/{splits,models/bce_all_cells}/` |

The seen-ST figure is recomputed from the split tables, not quoted: 88.7 % (tobramycin) to 91.8 %
(meropenem). On the ST-disjoint side all three pairwise ST intersections are **0** — `train ∩ holdout`,
`train ∩ validate`, `holdout ∩ validate`.

## 2. The table

Ordered by ST-disjoint AUROC — by how much signal survives once lineage is taken away.

| drug | AUROC · random holdout | AUROC · ST-disjoint holdout | Δ ST-disjoint holdout | AUPRC · random holdout | AUPRC · ST-disjoint holdout | Δ ST-disjoint holdout | bal.acc · random holdout | bal.acc · ST-disjoint holdout | Δ ST-disjoint holdout |
|---|---|---|---|---|---|---|---|---|---|
| imipenem | 0.915 | 0.882 | -0.033 | 0.943 | 0.915 | -0.027 | 0.868 | 0.828 | -0.040 |
| levofloxacin | 0.886 | 0.869 | -0.017 | 0.916 | 0.905 | -0.011 | 0.801 | 0.787 | -0.014 |
| ciprofloxacin | 0.866 | 0.837 | -0.029 | 0.926 | 0.900 | -0.026 | 0.742 | 0.772 | +0.029 |
| tobramycin | 0.941 | 0.910 | -0.031 | 0.915 | 0.838 ⚠ | -0.077 | 0.891 | 0.880 | -0.011 |
| meropenem | 0.881 | 0.826 | -0.055 | 0.853 | 0.745 | -0.108 | 0.794 | 0.688 | -0.106 |
| piperacillin-tazobactam | 0.860 | 0.807 | -0.053 | 0.885 | 0.815 | -0.071 | 0.786 | 0.741 | -0.045 |
| amikacin | 0.895 | 0.778 | -0.117 | 0.789 | 0.490 | -0.299 | 0.782 | 0.567 | -0.214 |
| cefepime | 0.820 | 0.776 | -0.044 | 0.828 | 0.765 | -0.063 | 0.739 | 0.707 | -0.032 |
| ceftazidime | 0.827 | 0.766 | -0.061 | 0.810 | 0.716 | -0.094 | 0.756 | 0.684 | -0.072 |
| aztreonam | 0.755 | 0.582 | -0.173 | 0.757 | 0.473 | -0.285 | 0.689 | 0.546 | -0.143 |
| **mean Δ** |  |  | **-0.061** |  |  | **-0.106** |  |  | **-0.065** |

Mean Δ is over the **10** drug(s) complete in every panel.

⚠ **AUPRC not comparable** where prevalence moves by more than 0.05:
- tobramycin / ST-disjoint holdout: prevalence 0.350 → 0.291

## 3. What the comparison controls, and what it does not

**Controlled.** Same base model and revision, same precision, same LR / batch / grad-accum / warmup / seed,
same label standard, same ten drugs. Holdout prevalence moves by less than 0.05 on nine of the ten drugs, so
AUROC *and* AUPRC are comparable there. **Tobramycin is the exception** (0.350 → 0.291) and the generator
flags it: read tobramycin's AUROC and balanced accuracy, **not** its AUPRC, whose baseline is the positive
rate.

**Not controlled — read the deltas as a bound, not a point estimate.**

1. **The training sets differ.** The ST-disjoint design withholds whole lineages, so the two models are not
   trained on the same genomes. This is unavoidable: you cannot hold a lineage out and also train on it.
2. **Early-stopping patience was halved** between the panels — 30 evaluations at `eval_steps` 230 in the
   random panel, 15 at 250 in the ST-disjoint one. Read from each run's `trainer_state.json`, the best
   checkpoint landed at **2,180–6,693 steps (random)** and **2,000–6,000 (ST-disjoint)**, and in every case
   training continued past its best by the full patience budget. So no run was truncated before its optimum;
   what cannot be excluded is a *second*, later optimum beyond the shorter budget.
3. **Code SHA differs** — `7c366ba` (random) vs `2579f26` (ST-disjoint).
4. **`pooling` is not recorded in the ST-disjoint run block**; the random panel records `mean`. Unverified,
   not known to differ.
5. **Untyped genomes are all forced to train** (394 of them). They have no ST, so one could in principle
   belong to a holdout lineage — unquantifiable by construction.

## 4. The read-out

Ranked by what survives on unseen lineages — AUROC on the ST-disjoint holdout, with the cost of getting
there and the R/S call alongside:

| | ST-disjoint AUROC | Δ AUROC | ST-disjoint bal.acc | Δ bal.acc |
|---|--:|--:|--:|--:|
| **tobramycin** | **0.910** | −0.031 | **0.880** | **−0.011** |
| **imipenem** | 0.882 | −0.033 | 0.828 | −0.040 |
| levofloxacin | 0.869 | **−0.017** | 0.787 | −0.014 |
| ciprofloxacin | 0.837 | −0.029 | 0.772 | **+0.029** |
| meropenem | 0.826 | −0.055 | 0.688 | −0.106 |
| piperacillin-tazobactam | 0.807 | −0.053 | 0.741 | −0.045 |
| amikacin | 0.778 | −0.117 | 0.567 | −0.214 |
| cefepime | 0.776 | −0.044 | 0.707 | −0.032 |
| ceftazidime | 0.766 | −0.061 | 0.684 | −0.072 |
| aztreonam | 0.582 | −0.173 | 0.546 | −0.143 |

**A clean top of the table.** Tobramycin and imipenem keep the most signal on lineages the model has never
seen, and both lose little getting there; levofloxacin pays the smallest cost of any drug. Those are the
models whose predictions are most likely to rest on a determinant rather than on clone membership, and so
the ones worth attributing.

**A clean bottom.** Aztreonam collapses (0.582) and amikacin loses most of its R/S call (bal.acc −0.214 to
0.567, barely above chance) while keeping a mid-table AUROC — a model that still ranks but no longer
separates at threshold. Ceftazidime and cefepime sit low in absolute terms and fall further than the top
group. Single-causal-gene attribution on these is unlikely to find anything stable.

**Decision of record (David, 2026-12-02)** — taken on the nine drugs available at the time, before
tobramycin completed: only one or two of these models hold up as predicting from the mutation rather than
the clone. **Attribution and causal-gene work starts with imipenem. Ceftazidime is much less likely to be
predicting from single causal genes and does not lead.** ⚠ **Tobramycin landed afterwards at the top of the
table** (0.910 / −0.031, the best surviving model in the set on both AUROC and balanced accuracy); whether
it joins or displaces imipenem as the starting point has not been decided.

Two patterns are offered as **hypotheses, not findings** — neither has been tested:

- **Mechanism may track the loss, but drug class does not.** The fluoroquinolones lose least
  (levofloxacin −0.017, ciprofloxacin −0.029), consistent with PsA fluoroquinolone resistance being largely
  chromosomal *gyrA*/*parC* point mutation — convergent, arising repeatedly across unrelated lineages. ⚠ But
  **the two aminoglycosides land at opposite ends**: tobramycin survives best of all (0.910, −0.031) and
  amikacin is among the worst (−0.117, bal.acc −0.214). Same class, same broad mechanism, opposite
  behaviour — so whatever is driving this is not class, and any mechanism story has to explain that split
  first. Testable against the CARD / ARDaP acquired-vs-point-mutation stratification, which separates
  tobramycin and amikacin determinants where class does not.
- **Balanced accuracy falls further than AUROC on the drugs that fall at all** (amikacin −0.214 vs −0.117;
  meropenem −0.106 vs −0.055), while the top of the table barely moves on either. That is consistent with
  the 0.5 threshold going miscalibrated on unseen lineages rather than the ranking collapsing — the
  operating point moving, not the model. Testable by re-fitting the threshold on the ST-disjoint validate
  split.

## 5. Supplementing this table

Each supplement is **the same comparison with one panel added**, so the deltas stay on one baseline.

- **Arm B** (`censored_interval`, interval-censored Gaussian on log₂ MIC, σ 0.5) — add
  `--panel "ST-disjoint arm B=$R/processed/psa_st_disjoint_ardap/models/censored_interval/{drug}/results.json"`.
- **Pseudomonadales** (the cross-order training set) — add its `models/<arm>/{drug}/results.json` as a
  further panel. Its validate rows are byte-identical to the PsA arms' on all ten drugs, so the panels are
  paired.

Keep `--baseline "random holdout"`: it is the only panel in which lineage was *not* controlled, so it is the
reference the others are being measured against.

## 6. Regenerating

```bash
WT=/rds/user/dca36/hpc-work/worktrees/BacPredict-<sha>   # a detached worktree, never the pinned run tree
R=/home/dca36/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction
OUT=$R/processed/psa_st_disjoint_ardap
cd "$WT"; export PYTHONPATH="$WT/src"
uv run --no-sync python -m bacpredict.apps.pa.build_holdout_design_table \
  --panel "random holdout=$R/processed/cross_species_psaonly_v2/models/{drug}/results.json" \
  --panel "ST-disjoint holdout=$OUT/models/bce_all_cells/{drug}/results.json" \
  --baseline "random holdout" \
  --drugs imipenem levofloxacin ciprofloxacin meropenem piperacillin-tazobactam \
          amikacin cefepime ceftazidime aztreonam tobramycin \
  --out-md $OUT/holdout_design_arm0.md --out-csv $OUT/holdout_design_arm0.csv
```

`--no-sync` is required in a detached worktree (plain `uv run` fails on the relative editable `../BacHGT`).
The long-form CSV carries prevalence, n, the split-table md5 and the `results.json` path for every cell.
A drug with no `results.json` renders as *running*, never as an absent row.

## 7. Retired comparator — do not resurrect

The old split tables carry a `holdout_st` block, and its metrics are in every random-panel `results.json`.
**It is one sequence type — ST155 — on all ten drugs** (99–207 genomes each; recomputed from
`cross_species_psaonly_v2/splits/<drug>_split.csv`). The sampling unit is the lineage and there is exactly
one, so it cannot estimate variance across lineages at all: every number from it is a property of ST155's
particular resistance profile, not of lineage generalisation. It is not a smaller version of this
comparison and must not be reported as one.

The new split tables also carry a `holdout_st` block; it is **empty by construction** and
`n_samples = 0` on every run, which is correct and not a failure. See
[`PSA_ST_DISJOINT_HOLDOUT.md`](PSA_ST_DISJOINT_HOLDOUT.md) § 2.
