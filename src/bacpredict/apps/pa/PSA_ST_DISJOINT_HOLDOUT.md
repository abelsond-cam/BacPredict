# The *P. aeruginosa* ST-disjoint, ARDaP-steered holdout

**Read this before training or scoring anything on it.** Several models now share this holdout, which is
the only reason their numbers can be put beside each other. It is also easy to use wrongly in ways that
produce a plausible number and no warning.

> **Numbers — every count, fraction and prevalence — live in `PROJECT_STATE.md` §3.8, not here.** This
> document is the *contract*: where the tables are, what they assert, and what they do not. A count
> repeated in two documents is how two documents come to disagree.

---

## 1. Where it is, and the one way to read it

```
$R/amr_prediction/processed/psa_st_disjoint_ardap/splits/
    <drug>_split.csv        one per drug, ten drugs
    split_manifest.json     the inputs, their md5s, and every argument of the draw
```

`$R` = `/home/dca36/rds/rds-floto-bacterial-4k08a2yyQLw/david` (CSD3).

**Read it with `bacpredict.engine.splits.load_splits` and nothing else.**

```python
from bacpredict.engine.splits.load_splits import load_splits, load_split_ids
train, validate, holdout = load_splits(f"{SPLITS}/{drug}_split.csv")
```

There is no `train_val_eval` fallback and no per-module k-fold derivation. Resolving a holdout any other
way is precisely the 2026-07 read-out leak, in which 81 % of the genomes scored as held-out for one drug
were in the model's own training set and its reported AUROC was inflated by more than a tenth. If you find
yourself filtering a `split` column by hand, stop.

Columns: `Sample`, `species`, `st_key`, `ast_label`, `split`.

---

## 2. What is held out

**The unit of holdout is the lineage, not the genome.** `st_key` is `<mlst_scheme>:<st>`, from the cohort's
own `genome_qc.csv`. A whole ST goes to one split or another; it is never divided.

| split | what it is |
|---|---|
| `holdout` | ~20 % of genomes. **Every ST in it is absent from train and from validate.** |
| `validate` | fold 0 of a 5-fold partition of the non-holdout pool, drawn the same way. **Also ST-disjoint from train.** |
| `train` | everything else, plus every genome that could not be typed. |
| `holdout_st` | **empty, by construction, on every drug.** |

**Validate is ST-disjoint from train as well**, which is not the usual arrangement and is deliberate: if
validate shares clones with train, early stopping selects for a model that uses lineage, and the holdout
then tests something the checkpoint was never penalised for.

`holdout_st` exists in the schema as the old zero-shot side-holdout (one ST, on the random-split design).
Here the *entire* holdout is held-out STs, so that split is empty and `load_split_ids(..., "holdout_st")`
returns nothing. **An empty `holdout_st` block in a results JSON is correct, not a failure.**

**Verified off the written tables, not trusted from the builder:** no ST appears in two splits on any of the
ten drugs; no sample takes a different split, or a different `st_key`, between any two drug tables. One ST
partition serves all ten drugs, so the drugs are comparable to each other. Re-run it yourself with
`train_pa_mic_models.sh check-st-disjoint`.

### The draw

Stratified by **clone size**, never by the label. Resistance rises monotonically with clone size, so size
bands control that confound indirectly; matching prevalence directly would select the evaluation set on an
aggregate of the outcome. No single clone may exceed **one third** of holdout or validate (`--max-st-share`),
which is what keeps the largest clone in train. Seed 1, fixed in advance — **never shop for a seed on the
prevalence gap.**

---

## 3. What is *not* held out — read this part twice

- **Untyped genomes are all in train.** A genome whose `st_key` ends `:-` could not be MLST-typed, so it has
  no lineage to hold out and is forced to train. Some of those are novel STs, not failures.
- **The holdout is not ARDaP-clean.** See §4 — that is a *reporting stratum*, not a split boundary.
- **Bacformer / ESM-C pre-training overlap is not addressed and cannot be.** Holdout genomes may well have
  been in the pre-training corpus. Sample splitting cannot fix representation-level leakage.
- **Duplicate isolates are handled, but only as far as the group file knows.** `duplicate_isolate_groups.csv`
  merges known duplicate groups into one lineage unit. An isolate deposited twice under accessions that file
  does not link will be split independently. That is an upstream metadata problem, not a split bug.
- **A small number of genomes are excluded outright** by two exclude lists; the manifest names every one.
- **Nothing here says the labels are right.** The split partitions genomes; `ast_label` comes from the label
  build and has its own provenance.

---

## 4. The ARDaP strata — what `clean` does and does not assert

The holdout was **steered**, within each clone-size band, toward STs that ARDaP never saw, so that
comparisons against the ARDaP catalogue have genomes ARDaP could not have been tuned on. Steering reorders
candidates *inside* a band: it never changes a band's target, never moves a barred clone, and never looks at
a label. The clone-size composition is therefore unchanged by it.

Three tables, **checked into this repo** because the splitter reads two of them at draw time — the split is
reproducible only if they are:

```
src/bacpredict/apps/pa/ardap/ardap_st_strata.tsv        every ST, its evidence, its stratum
src/bacpredict/apps/pa/ardap/ardap_clean_sts.tsv        --prefer-holdout-sts
src/bacpredict/apps/pa/ardap/ardap_validation_sts.tsv   --no-holdout-sts
```

| stratum | what it asserts |
|---|---|
| `ardap_global` | an ST that ARDaP's Global Dataset saw |
| `ardap_validation` | seen only in ARDaP's validation set (PRJNA761496) |
| `unattributed` | ARDaP-linked genomes we cannot attribute to a study — an honest *don't know* |
| `clean` | **every genome of that ST is attributable, and none of it to ARDaP** |

**`unattributed` is never folded into `clean`.** The positive claim is only ever made where it can be made.

> ### ⚠ The trap: ST count and genome count tell opposite stories
>
> The great majority of holdout **STs** are ARDaP-clean, yet only about a **third of holdout genomes** are —
> because every large clone is one ARDaP saw, and the clean STs are small. Quoting the ST fraction as though
> it were the genome fraction overstates the clean comparison by a wide margin. **Report the genome count.**

Steering is **best-effort and conservative**. If a late-typed genome demotes an ST already drawn into the
holdout, the split stays valid — the ST is still ST-disjoint and no model saw it — and the clean stratum is
**subtracted at report time**. That is not a reason to re-draw.

---

## 5. If you are bringing another model to this holdout

1. **Do not re-draw.** The tables are final. Regenerating them invalidates every model already trained
   against them, which is the whole reason they are shared.
2. **Pin the manifest.** Record `split_manifest.json`'s md5 with your results, as the trainer array does via
   `SPLIT_MANIFEST_MD5`, so a silent substitution fails loudly instead of quietly.
3. **Add data to train, never to holdout or validate.** An extra-species or extra-cohort arm uses
   `--all-train <species>` and gates itself with `--assert-same-as paeruginosa=<this splits dir>`, which
   compares the PsA rows row for row.
4. **Match the arm you compare against, not just the trainer.** The arms differ in their *loss*
   (`bce_all_cells` vs `censored_interval`). Comparing across a loss boundary confounds whatever else you
   changed. Model paths are under `psa_st_disjoint_ardap/models/<arm>/<drug>/` — note the **arm** level.
5. **Scoring a frozen external model?** Score it on the same holdout rows, and say which stratum you are
   reporting on.

---

## 6. ⚠ The caveat that must travel with every number from this design

**An ST-disjoint holdout is statistically far smaller than its genome count.** Resistance is clonal, so
moving whole clones makes the holdout's resistant share a function of a couple of hundred clone-level draws,
not of its genome count. Measured over eight seeds (`psa_st_disjoint/splits/draw_variability.csv`,
`apps/pa/st_disjoint_draw_variability`), the holdout's resistant share sits several points from the cohort's
and sometimes far more. Consequences:

- **Paired contrasts on this holdout are clean** — both arms see the same tables and the same genomes, so
  the pairing absorbs the draw. That is what the design is for.
- **Absolute AUROC from this design is not comparable to the random-split numbers** in `PROJECT_STATE.md`
  §3.7, and a single seed's absolute value carries clone-level noise that no confidence interval computed on
  the holdout's *n* will show.
- **Calibration transfer validate → holdout is the thing to distrust first.** Checkpoint selection on
  `eval_auroc` is prevalence-independent in expectation, but a fitted σ or a logit temperature is not.
- **If a contrast comes out marginal, the answer is more seeds**, not a wider interval on one draw.
- **A harder cap makes this worse, not better** — measured, not assumed. Lowering `--max-st-share` bars the
  mid-size clones too, leaving a holdout of small clones, which are systematically more susceptible. 1/3 was
  the best of five values tested.

---

## 7. Where everything else lives

| | |
|---|---|
| Counts, fractions, prevalence, what is training now | `PROJECT_STATE.md` §3.8 |
| Why the random split could not answer the question | `PROJECT_STATE.md` §3.8, and `MIC_CENSORED_REGRESSION.md` §9.1 |
| The ARDaP catalogue comparison itself | `PROJECT_STATE.md` §3.9 |
| The builder | `engine/splits/build_amr_holdout_splits.py` (`--st-disjoint`, `--max-st-share`, `--prefer-holdout-sts`, `--no-holdout-sts`, `--all-train`, `--assert-same-as`) |
| The one reader | `engine/splits/load_splits.py` |
| The strata builder | `apps/pa/ardap_st_strata.py` (`--out-of-cohort-sts`) |
| Driver and the disjointness check | `apps/pa/scripts/train_pa_mic_models.sh` (`st-disjoint-splits`, `check-st-disjoint`) |
