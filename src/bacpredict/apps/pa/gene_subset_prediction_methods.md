# Gene-subset prediction — pooling the determinants instead of the whole genome

**What this is for.** The PsA fine-tunes predict resistance well and do not appear to read the causal
determinants. This document holds the argument and the mechanics of an alternative: instead of pooling every
gene in the genome, pool only genes selected by **Nuna** gene family, and ask whether the determinant signal
survives better. Worked on *P. aeruginosa* ciprofloxacin, where we know what the answer should be (*gyrA*).

> ⛔ [`PROJECT_STATE.md`](../../../../PROJECT_STATE.md) is the authority on status, what is in flight and what
> has run. **This file holds mechanics and argument only, and deliberately records no state.** Every number
> below names the artifact it was read from; a number without a path is a quotation, not a fact. Where this
> file and `PROJECT_STATE.md` disagree, the state file wins.

Root `$AMR = $BACPREDICT_AMR_ROOT`. Design set by David, 2026-12-16.

---

## 1. The premise — a mean over ~6,400 genes buries the determinant

Bacformer's genome classification head pools **every** protein in the genome into one vector and reads a
linear classifier off it. A *P. aeruginosa* genome has about 6,400 CDS, so a determinant enters that mean at a
weight of roughly 1/6,400, with the rest contributing variance that is not about the drug. The hypothesis is
that this makes the causal gene hard for the head to find — and that restricting what is pooled should help.

Two measurements already support it. Both are read from
`results/linear_heads/psa/ciprofloxacin/{esm,bacformer_frozen}_imputed_zero/per_node_lr_ciprofloxacin.csv`
(the per-node screen of `PROJECT_STATE.md` §3.9, zero-imputed, 7,724 nodes, fit on the 4,522-genome unthinned
train split and scored on its 1,393-genome holdout at a 63.3 % base rate):

| node | gene | ESM-C holdout AUROC | frozen Bacformer holdout AUROC | prevalence |
|---|---|--:|--:|--:|
| 1762 | *gyrA* | **0.8423** (rank 1 of 7,724) | 0.8273 | 0.998 |
| 2204 | *parC* | 0.7656 (rank 2) | 0.7626 | 0.997 |
| 3116 | *gyrB* | 0.5753 | **0.7036** | 0.995 |

Against the whole-genome fine-tunes on that same holdout, from
`$AMR/processed/thinned_random_holdout/psaonly/readout_binary.csv` (`PROJECT_STATE.md` §3.11, Phase 1c):

| model | full holdout | `test_thinned` k6 |
|---|--:|--:|
| unthinned binary | 0.8659 | 0.8405 |
| k6-thinned binary | 0.8156 | 0.8001 |

**One gene through a logistic head scores 0.8423, above the k6 whole-genome fine-tune's 0.8156 and 2.4 pp
under the unthinned one's 0.8659.** The information is in what the model is shown; the question is whether the
architecture can use it.

The second measurement is the smearing. On frozen Bacformer, 19 of the top 20 nodes lie within 5 PAO1 PA
numbers of *gyrA*, *parC*, *mexZ* or *oprD*, against 43 of 5,496 (0.56 %) PA-numbered nodes genome-wide, and
the determinant leads none of its own loci (`PROJECT_STATE.md` §3.9). **Frozen Bacformer ranks loci, not
genes.** That is why ESM-C and Bacformer are both carried below rather than one being assumed better.

## 2. A gene is a Nuna node, never a Bakta symbol

Every gene set here is a set of **Nuna node ids**. A node is a set of syntelogues — homology *and* genomic
context — so it carries at most one gene per genome and names the same gene in every assembly. A Bakta symbol
is an annotation label and can name different things in different genomes; a CD-HIT/BLAST cluster can hold
several paralogues of one genome. Neither is usable as a cross-genome unit.

The reader is [`engine/embedding/nuna_assignments.py`](../../engine/embedding/nuna_assignments.py) — the one
reader of an assignment table — with `NunaNodeLocator` in
[`engine/embedding/segment_locator.py`](../../engine/embedding/segment_locator.py). Assignment table:
`$AMR/processed/paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet`.

**`flat_index` is the whole contract**: it is the protein's position in the genome's flat protein order, which
is also `gene_lr.locate_gene.flatten_proteins`' order and row *i* of the embedding store. If it slips by one,
every node's vectors come from the neighbouring gene and nothing downstream notices.

**The three ciprofloxacin node ids are verified, not assumed.** Each was matched to PAO1 by genomic coordinate
in `results/IG_attribution/psa/annotation/pao1_stover_node_pa_numbers.csv`, in both PAO1-reference genomes it
covers, one-to-one in both directions: **1762 ↔ PA3168 *gyrA*, 2204 ↔ PA4964 *parC*, 3116 ↔ PA0004 *gyrB***.
Re-verify the same way before trusting a new id.

## 3. Two stages, and what each is a baseline for

| stage | representation | what it asks |
|---|---|---|
| **A** — frozen ESM mean + pinned head | mean of the selected genes' ESM-C vectors; no Bacformer | Is the signal linearly readable from the selected genes alone? CPU-only. |
| **B** — pooling-masked fine-tune | whole genome through Bacformer with **full attention**; the genome head pools **only** the selected rows | Does fine-tuning through Bacformer add anything over the frozen mean? GPU. |

**Stage A is the baseline Stage B is measured against** (David, 2026-12-16) — arm for arm, same gene set, same
split table, same read-outs, so only the representation and the fine-tuning differ. That comparison carries no
confound, which is what makes it the comparison of record.

Stage B's question, in David's words, is *whether the fine-tuning mechanism through Bacformer is any help*. It
is not expected to help for a single gene, but it may recover ESM's 0.8423 against frozen Bacformer's 0.8273
at *gyrA* — and once several genes enter the mean it is the point of the exercise.

## 4. Cohort, splits and read-outs

Split table: `$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/splits/ciprofloxacin_split.csv`
— PsA only, thinned by genome neighbours at sketchlib `prune` k 6 (`PROJECT_STATE.md` §3.11). It is the
cleanest, fastest cohort for a method test.

⛔ **Read it only through `bacpredict.engine.splits.load_splits` and `load_thinned_split_ids`.** Nothing else
may resolve a holdout — resolving one any other way is the 2026-07 read-out leak (root `CLAUDE.md`,
*Data-leakage guarantees*). Never filter `split` or `thinned_keep` by hand.

Counts, from that directory's `split_manifest.json` (`tables.ciprofloxacin.counts`), usable as a reader gate:
**train 2,429 · validate 600 · holdout 1,393 · `test_thinned` k 6 758 · ST155 `holdout_st` 123.**

**Three read-outs for every arm**, all of record:

- the **full holdout** (1,393) — comparable to every PsA number already published internally;
- **`test_thinned` k 6** (758) — the de-duplicated subset, cluster-disjoint from thinned train. The full test
  set is *not*: a test genome that is not its cluster's representative can have its representative in train
  (`PROJECT_STATE.md` §3.11), so the full-holdout score still contains same-cluster, same-call pairs;
- **ST155** (123) — a lineage held out of training whole. An arm leaning on lineage has nothing to lean on.

**Primary metric AUROC**, threshold-free and comparable to everything of record. AUPRC, balanced accuracy,
sensitivity and specificity are also reported, at a **validate-derived** Youden threshold —
`compute_full_metrics` and `youden_threshold` in
[`engine/finetune/metrics.py`](../../engine/finetune/metrics.py) already produce all of them. ⚠ Balanced
accuracy is **reported, never used to select**: it is an operating point, not the model, and a thinned
training set shifts calibration without changing ranking (`PROJECT_STATE.md` §3.11 measured both moving in
opposite directions).

## 5. The gene sets

| arm | node set | size | stages |
|---|---|--:|---|
| `pool_gyra` | 1762 | 1 | A, B |
| `pool_gyra_gyrb` | 1762, 3116 (*gyrA*, *gyrB*) | 2 | A, B |
| `pool_gyra_parc` | 1762, 2204 (*gyrA*, *parC*) | 2 | A — the matched control for the row above |
| `pool_fq3` | 1762, 3116, 2204 (*gyrA*, *gyrB*, *parC*) | 3 | A, B |
| `pool_top100` | the top 100 by train out-of-fold AUROC | 100 | A, B |
| `pool_allgenes` | every gene the genome carries — the comparator, **Stage A only** | ~6,400 | A |

The two concatenation arms — `concat_gyra_gyrb` and `concat_fq3` — use the same node sets and are described
in §10.1; they are Stage A only, because Bacformer's genome head pools and does not concatenate.

**Selection.** The top 100 are ranked by `fit_one_segment_imputed` out-of-fold AUROC computed **on the k6
train split alone**, with the holdout passed as `eval_ids` so it never participates. Selecting on train and
reporting on holdout is clean. The train-OOF figure of an already-selected set is optimistic and is never
quoted as a result.

**The set is chosen once, on ESM, and reused unchanged in Stage B.** If Stage B re-selected on Bacformer it
would be a different experiment and B could not be read against A. Selecting on Bacformer instead is a
separate question — §13.2.

⚠ **`pool_gyra_gyrb` was added after the first three.** Stage A's decomposition found *gyrA* + *gyrB*
carrying essentially all of `pool_fq3`'s gain while *gyrA* + *parC* adds nothing (`PROJECT_STATE.md` §3.11),
so it is the sharpest two-gene set in the plan and it is a Stage B arm (David, 2026-12-16). §10.1 argues how
that result should and should not be read. `pool_gyra_parc` stays a Stage A arm only: it exists to make the
*parC*-vs-*gyrB* contrast matched, and there is nothing to fine-tune about a control.

⚠ **Arms (ii) and (iii) are not nested.** On ESM, *gyrB* ranks 4,344 of 7,724 and is nowhere near the top-100
cut, so `pool_top100` **excludes a gene `pool_fq3` deliberately includes**. Say so whenever they are compared.
See §10.

**The top-100 band is flat.** From the same per-node CSV, ranked by train-OOF AUROC: rank 1 = 0.8442, rank 2 =
0.7680, rank 3 = 0.7339, **rank 100 = 0.7006** — 98 of the top 100 inside a 0.033-wide band. Prevalence across
the 100: min 0.755, median 0.987, **42 of 100 core (> 0.99)**. Two consequences, to be tested rather than
assumed:

1. A plain mean over 100 genes still weights *gyrA* at **1/100**. That is ~64× its weight in the 6,400-gene
   mean, but `pool_top100` may still score below `pool_gyra`. If it does, that is the dilution hypothesis
   confirming itself at a smaller *n*, not a failure of the approach.
2. **58 of the top 100 are accessory**, so the absence rule below genuinely bites for `pool_top100`. It is
   near-irrelevant for the other arms, whose genes are all > 0.99 prevalent.

## 6. Absence, and the denominator

For node set `S` and genome `g`, with `present(g) = S ∩ nodes(g)`:

- **Primary — fixed denominator** (David's preference, 2026-12-16):
  `mean = Σ_{n ∈ present(g)} v_n / |S|`. An absent gene contributes a zero vector and pulls the mean toward
  the origin, so **presence/absence is encoded** alongside sequence variation.
- **Secondary — present-only denominator**: `… / |present(g)|`. Sees sequence variance only and is blind to
  presence. Run as a second row for `pool_top100`, the only arm where the two can differ materially.

At `|S| = 1` the two coincide, except that an absent genome gets a zero vector rather than being dropped —
which is the `impute_absent_zero` mode already of record as the ranking mode (David, 2026-12-11: *"for rank,
really we have to do impute absent zero"*). The alternative of a mean-embedding donor for absent genomes was
considered and rejected by him in that same turn.

⚠ **Do not confuse this with the per-node screen's `carrier_only` mode**, which fits and scores each node on
its own carrier population, so AUROCs are not comparable across nodes.

## 7. Stage A mechanics

**Ranking.** [`scripts/run_pa_node_linear_heads.sh`](scripts/run_pa_node_linear_heads.sh) `heads-all esm`
with `HEADS_IMPUTE=1`, pointed at the k6 split directory. Its store, Nuna parquet, min-prevalence, folds and
seed defaults are already the right ones.

**Set means.** `engine/segment_amr_lr/node_set_mean_lr.py` — ⚠ **shared engine**, so a change there touches
every organism. It takes a node-set spec (explicit ids, or top *N* from a ranking CSV), the Nuna parquet, the
store directory, the split table and the denominator mode; builds one mean vector per genome through
`NunaNodeLocator.records()` rather than opening `.pt` files a second way; and fits with the **pinned head,
unchanged** — `LOGREG_KW` (`C=1`, lbfgs, L2, no class weights) plus `StandardScaler`, via `fit_one_segment` /
`fit_score_step` in [`engine/segment_amr_lr/fit_lr.py`](../../engine/segment_amr_lr/fit_lr.py).

Keeping the head pinned is the point: **only the feature set differs** between a single-node head, a set mean
and the whole-genome mean, which is what makes the arms comparable to each other and to the catalogue heads of
`fit_catalogue_call_heads.py`.

Output: one row per (arm, denominator mode, read-out) with the full metric set, and a manifest recording the
node ids, store path, store md5s, split md5 and git SHA.

Driver: `scripts/run_pa_gene_subset_heads.sh`, stages `rank` / `heads` / `collect`, shaped on the existing
node-head driver (pinned worktree, `EXPECT_SHA`, logs off `$HOME`).

`pool_allgenes` is the same module with the node set = every node the genome carries. It costs nothing extra
and is **not optional**: without it there is no frozen whole-genome reference to say a subset beat the mean.

## 8. Stage B mechanics — separating the pooling mask from the attention mask

Bacformer's `BacformerGenomeClassificationHead` is:

```python
x = einsum("ijk,ij->ik", features, padding_mask) / padding_mask.sum(1).unsqueeze(1)   # mask-normalised mean
x = self.norm(x)        # LayerNorm
x = self.dropout(x)
x = self.out_proj(x)    # Linear -> 1 logit
```

and `BacformerLargeForGenomeClassification.forward` passes **the same `attention_mask`** to the encoder and to
that head. One tensor does both jobs: it masks attention *and* weights the pool. **Separating them is the
whole change.**

`engine/finetune/pooled_subset_model.py` — ⚠ **shared engine** — subclasses the stock model with
`forward(..., pool_mask=None)`: the encoder is called with the **full** `attention_mask`, then
`self.classifier(last_hidden_state, pool_mask)`. Loss handling is untouched
(`problem_type="binary_classification"`).

- **Empty-mask guard.** A genome carrying none of the selected nodes gives `pool_mask.sum() == 0`, a divide by
  zero, and a NaN that poisons the run. Clamp the denominator to ≥ 1 so the pooled vector is exactly 0;
  `LayerNorm(0)` is well defined and yields the head's bias — a consistent "absent" representation and the
  direct analogue of §6's zero imputation. At *gyrA*'s 0.998 prevalence this fires on roughly 5 of 2,429 train
  genomes: rare enough to go unnoticed, frequent enough to matter.
- **Dataset.** `LabelInjectingFileDataset` ([`engine/finetune/datasets.py`](../../engine/finetune/datasets.py))
  attaches `pool_mask` from `NunaAssignments.node_ids(sample)` against the selected set. `collate_fn` in
  [`engine/finetune/finetune_amr.py`](../../engine/finetune/finetune_amr.py) pads it with `0.0`, the pattern
  the surprisal `panel` key already uses.
- **Alignment guard, per genome.** Assert the assignment's node count equals the `.pt`'s real-protein row
  count, reusing `real_protein_indices` / `real_protein_rows` from
  [`engine/embedding/protein_pooling.py`](../../engine/embedding/protein_pooling.py), which already carry the
  "off by an injected CLS" length guard. One mismatched genome silently shifts the mask.
- **CLI.** `finetune_amr --nuna-parquet … --pool-nodes <ids | ranking.csv:N>`, refusing to run unless
  `--embeddings-dir` is the with-pseudogenes store (§9.1), and recording the node ids in `results.json`.

Arms `pool_gyra`, `pool_fq3`, `pool_top100`, all on the same store, split table and stopping rule, so **only
the pooled gene set differs between them** — and each is read against its own Stage A arm.

**Stage A smoke → Stage B overfit → Stage C**, per root `CLAUDE.md` §0.2. ⚠ The new `pool_mask` path needs its
own smoke: a smoke that passes on the stock path proves nothing about it. GPU sizing and the account cap are
in `PROJECT_STATE.md` §5 and the active cluster's doc — read that before tuning any `#SBATCH` directive.

## 9. Traps

**9.1 The store mismatch — a silent row misalignment.** Nuna's `flat_index` for PsA is defined on
`$AMR/processed/esm_with_pseudogenes` (the pseudogene-inclusive build added **128,697 pseudogene CDS** across
9,044 genomes — `PROJECT_STATE.md` §3.9), while the thinned fine-tune reads `$AMR/processed/esm`, built
**without** them (`ESM=$P/esm` in [`scripts/train_pa_thinned_models.sh`](scripts/train_pa_thinned_models.sh)).
A pseudogene anywhere in a genome shifts every later protein's flat index. **Every arm here reads
`esm_with_pseudogenes`.** Read the wrong store and each node picks up a neighbouring gene's vector, with no
error anywhere.

**9.2 The whole-genome fine-tune of record is not a clean comparator.** The k6 binary model's 0.8156 differs
from these arms in **store** (no pseudogenes) *and* **stopping rule** (it predates the 12-epoch patience of
`PROJECT_STATE.md` §3.11). A matched whole-genome re-train on the pseudogene store would settle both and is
**deferred to publication** (David, 2026-12-16: *"The model with pseudogenes included will be almost identical
to current random set. For publication we should do this, but not as part of initial model development."*).
Until it exists: **0.8156 is a rough reference, never an attribution** — a difference against it cannot be
assigned to the gene subset. Stage A, arm for arm, is the comparator that can.

**9.3 Restricting the pooling does not prevent a lineage shortcut.** The encoder keeps full attention, so
*gyrA*'s output token can read lineage-marking neighbours. The frozen-Bacformer evidence says this happens:
the 19-of-20 locus clustering in §1, and *gyrB* gaining +0.158 on context alone. **A `pool_gyra` fine-tune's
*gyrA* token is not "*gyrA* alone".** This is the central interpretive caveat for Stage B. The read-outs that
can see it are `test_thinned`, ST155, and Stage B against Stage A.

**9.4 Naming.** `PROJECT_STATE.md` §3.11 already uses *arm i / ii / iii* for its three species cohorts
(PsA-only, Pseudomonadales, three-order). These arms are named for what they pool — `pool_gyra`, `pool_fq3`,
`pool_top100`, `pool_allgenes` — and never "arm i" in a path, a job name or a table.

## 10. Limitation — *gyrB* is invisible to the ESM screen

*gyrB* is usually thought of as a causal fluoroquinolone driver. A data-driven top-100 selection does not pick
it up. Ranks from the per-node CSVs of §1 (the unthinned screen):

| store | *gyrA* (1762) | *parC* (2204) | *gyrB* (3116) | rank-100 cut, train OOF |
|---|--:|--:|--:|--:|
| ESM-C | rank 1 · 0.8442 | rank 2 · 0.7680 | **rank 4,344** · 0.5564 | 0.7006 |
| frozen Bacformer | rank 1 · 0.8329 | rank 13 · 0.7530 | **rank 123** · 0.7142 | 0.7152 |

- **On ESM, *gyrB* is near chance** — rank 4,344 of 7,724. Hence §5's non-nesting warning.
- ⚠ **And yet it is what the three-gene mean gains from.** Stage A's two-gene arms (`PROJECT_STATE.md` §3.11)
  found *gyrA* + *gyrB* carrying essentially all of `pool_fq3`'s increment over *gyrA* alone, while
  *gyrA* + *parC* adds nothing — though *parC* is rank 2 and *gyrB* rank 3,783. **So a gene's solo screen
  AUROC does not predict what it contributes to a pooled mean**, and this limitation is not a footnote about
  one missing determinant: it is a limitation of ranking genes one at a time in order to pool them together.
  §13.2 (select on Bacformer, score against the catalogues) is the follow-up that can test it.
- **On frozen Bacformer it misses the cut by 0.0010**, after gaining **+0.158** over ESM: the largest ESM →
  Bacformer move of the three determinants, and the only positive one.
- ⚠ Whether that gain is *gyrB* itself becoming readable in genomic context, or its PA0001–PA0005
  replication-gene neighbourhood bleeding in through the measured locus effect of §1, **is not resolved and
  must not be asserted either way.**

**This needs addressing** (David, 2026-12-16). A determinant a screen cannot see is a limit on every
selection-driven arm, not only this one. The follow-up is §13.2.

### 10.1 What the pooled mean can and cannot represent

Stage A's two-gene arms raise a mechanistic question (David, 2026-12-16): *gyrB* predicts poorly alone yet
carries almost the whole gain when averaged with *gyrA*, which looks like **interaction** — *gyrB* acting by
changing *gyrA*'s conformation — rather than two independent linear contributions. The biology is plausible and
the result is the most interesting one in Stage A. **This subsection is about what the Stage A estimator can
represent, and the answer constrains what that result can be evidence of.**

**The arm, written out.** The head is `StandardScaler` then `LogisticRegression`, so the logit is affine in the
pooled vector. With `fixed` denominator over the set {A, B}, coordinate *k* of the feature is
`(v_A,k + v_B,k)/2`, and standardisation is the per-coordinate affine map `(x_k − μ_k)/σ_k`. So

```
logit  =  Σ_k w_k · ( (v_A,k + v_B,k)/2 − μ_k ) / σ_k  +  b
       =  a·v_A  +  a·v_B  +  const,            where a_k = w_k / (2 σ_k)
```

**Three consequences, none of them optional:**

1. **There is no interaction term anywhere in it.** The logit is *additive and separable* in the two genes'
   vectors. No product, no gating, no cross-coordinate coupling. Whatever is producing the gain, this model
   cannot be reading an interaction, because it has nowhere to put one.
2. **The pooled mean is strictly *less* expressive than a separate linear model on the two genes**, not more.
   A concatenation head fits `a_A·v_A + a_B·v_B + const` with independent coefficient vectors; the mean is the
   special case `a_A = a_B`. Every function the mean can represent, the concatenation can represent exactly.
   So "the mean captures something a linear model on *gyrA* and on *gyrB* cannot" is the wrong way round: the
   mean is a **restriction** of that model, with the two genes' weights tied.
3. **The gain nevertheless proves that *gyrB*'s sequence varies informatively.** If `v_B` were constant across
   genomes, then `Var[(v_A,k + c_k)/2] = Var[v_A,k]/4` and the centring absorbs `c_k`, so the standardised
   feature would equal standardised `v_A` **exactly** and the arm would reproduce `pool_gyra` to every digit.
   It does not (`PROJECT_STATE.md` §3.11). The variation is doing the work, not the mere presence of a second
   gene. (*gyrB* is 99.5 %-prevalent, so this is not a presence/absence effect either.)

⚠ **And experiment A has now been run, so the bound is no longer hypothetical.** Concatenation neither beats
the mean nor loses to it on either gene set, at a penalty selected on validate for both sides; every paired
bootstrap interval straddles zero and the sign flips between read-outs (`PROJECT_STATE.md` §3.11). Since
concatenation **is** the additive ceiling, reaching it and going no further says the pooled mean is already
taking everything an additive model can take from these genes. **Nothing in Stage A requires an interaction to
explain it.** That bounds what Stage A can show; it says nothing about whether a *gyrA* × *gyrB* interaction
exists, which is what Stage B and §13.4 test.

**What the result *is* evidence of, and what it is called.** A single shared linear functional `a`, applied to
*gyrB*'s variation, adds information to what it extracts from *gyrA* — while no linear functional of *gyrB* alone
separates R from S well (its solo AUROC is near chance). In an additive model that is a statement about how the
two genes' scores co-vary **within a phenotype class**, and it has a name: **enhancement**.

Put each gene's solo score on the discriminability scale, `d_X = √2·Φ⁻¹(AUROC_X)`, oriented so that both are
positive, and let `ρ` be the correlation of the two scores *within* a class. Under a Gaussian model with one
within-class covariance, the best linear combination reaches

```
d′²  =  (d_A² + d_B² − 2ρ·d_A·d_B) / (1 − ρ²)
```

(Cochran 1964 for the linear discriminant; Su & Liu 1993 for AUROC). `ρ = 0` is conditional independence, and
the evidence then adds in quadrature, `d′² = d_A² + d_B²`. The excess over that is

```
d′² − (d_A² + d_B²)  =  ρ·[(d_A² + d_B²)·ρ − 2·d_A·d_B] / (1 − ρ²)
```

and its sign, with the sign of the weak gene's weight (`∝ d_B − ρ·d_A`), cuts `ρ` into four regions:

| region | within-class ρ | weight on the weak gene | joint against quadrature | name |
|---|---|---|---|---|
| I | `ρ < 0` | positive | **above** | **enhancement** (Currie & Korabinski 1984); "synergism" (Hamilton 1987); "cooperative" or "reciprocal" suppression in the older taxonomy (Cohen & Cohen 1975; Conger 1974) |
| II | `0 < ρ < d_B/d_A` | positive | below | redundancy |
| III | `d_B/d_A < ρ < 2·d_A·d_B/(d_A² + d_B²)` | negative | below | net (negative) suppression |
| IV | `ρ > 2·d_A·d_B/(d_A² + d_B²)` | negative | **above** | suppression with enhancement; **classical suppression** (Horst 1941) is its `d_B = 0` limit |

The boundaries are algebra on the formula. The region numbering follows Friedman & Wall (2005), who draw the same
map for `R²` in two-predictor regression (`R² > r²_y1 + r²_y2` is their enhancement); ⚠ it is cited here from
recall and a secondary source, so check the paper before quoting it. Cochran (1964) states the practical
consequence for exactly this plan: dropping weak variates before fitting a discriminant is usually safe,
**except a weak variate that is negatively correlated with the good discriminators** — which is the *gyrB*
limitation of §10 in one sentence, and the reason a per-gene screen cannot be trusted to find such a gene.

**The sign of `ρ` is the whole argument, and it is not arbitrary.** A score whose solo AUROC is above 0.5 is
oriented by the phenotype, so `ρ` between two such scores has a meaningful sign; flipping a score flips `d_X` and
`ρ` together and leaves the formula unchanged. Only at `d_B = 0` exactly does the formula depend on `ρ²` alone.
Which region the measured genes fall in is in `PROJECT_STATE.md` §3.11.

**The project's word for it is *synergism*** (David, 2026-12-17: it is used in the mathematical literature
and fits how biologists think). It names the within-class dependence component only — the part of a two-gene
gain the permutation null below attributes to the genes' joint structure — not the weak gene's own
contribution.

**Three things the name does not say.**

1. **Enhancement is not interaction.** "Interaction" has two meanings and they must be kept apart.
   *Model* interaction (effect modification, epistasis) is non-additivity on the model's scale: the logit needs
   a product term. *Information* synergy is the pair carrying more about the phenotype than the two genes'
   separate contributions sum to, `I(A,B;Y) = I(A;Y) + I(B;Y) + [I(A;B|Y) − I(A;B)]`, where the bracket is
   positive exactly when the scores depend on each other more within a class than they do overall. Enhancement
   is the second kind, read on the `d′²` scale, and a purely additive logit delivers it. The first kind is
   what experiment B below (§13.4) and the product terms of §10.2 test.
2. **The formula is a model, and a gap above it is the model failing, not a further effect.** It assumes each
   score is Gaussian within a class with the same covariance in both classes, and it converts a solo AUROC into
   a uniform shift `d_X` of every genome. A feature that moves **a few genomes a long way** — a rare,
   highly specific marker — has the same solo AUROC as one that moves every genome slightly, and combines very
   differently: the conversion cannot tell them apart. When the fitted combination beats the formula evaluated
   at the measured `ρ`, the excess has no name of its own; it is the binormal model's lack of fit.
3. **Synergism of predictors is not synergy of effects.** What is measured is that two genes *predict*
   more together than apart. Synergy in the biological sense — two changes in one genome conferring more
   resistance than their separate effects sum to — is a statement about the phenotype's scale and needs a
   quantitative phenotype to test (an interaction term on log2 MIC). The two can even run opposite ways:
   two **alternative** causes of resistance are negatively dependent among resistant genomes, because
   conditioning on an outcome makes its causes compete, and that substitution shows up as predictive
   synergism in an additive model.

**The assumption-free form of the same decomposition** replaces the Gaussian yardstick with a permutation null.
Permute the weak gene's score **within each phenotype class**: both genes' class-conditional distributions are
kept exactly and every within-class dependence between them is destroyed, which is conditional independence
given the phenotype with nothing assumed about shape. Refit the same two-score combination on the permuted data.
Then, as AUROCs on one read-out, `AUROC(A, B permuted) − AUROC(A)` is what the weak gene's own distribution
contributes, and `AUROC(A, B) − AUROC(A, B permuted)` is what the within-class joint structure adds — of any
form, not only a correlation. Averaged over permutations, with the permutation spread as its interval.

⚠ **The contrast itself is clean.** `pool_gyra_parc` and `pool_gyra_gyrb` pool the same number of genes, have the
same number of genomes carrying none of the set, and the same median carried count (`PROJECT_STATE.md` §3.11), so
*parC*-vs-*gyrB* is a matched comparison. Only the step from one gene to two moves the empty count, and it moves
it by nine genomes in a 4,545-genome universe — too few to produce the observed gap, but worth stating.

**So the open question is sharp, and two cheap experiments separate the candidates.** Both are
frozen-embedding work, CPU-only, on the cohort already built. **Experiment A is in the plan** (David,
2026-12-16: *"Run concat first. Just on gyrA/gyrB and gyrA/B/parC"*); experiment B is not, and is §13.4.

| experiment | features | what each outcome would mean |
|---|---|---|
| **A. Concatenate** | `[v_A ; v_B]`, 1,920 | ≥ the mean → the contribution is purely additive and the mean is just a cheap additive combiner. < the mean → **tying the weights helps**, which is a *regularisation* result (a 2× cut in free parameters under the pinned `C=1`), still not an interaction. Either way it is **the ceiling of any additive use of the two genes.** |
| **B. An explicit interaction term** | top-*k* PCs of each gene plus their `k²` pairwise products (`k ≈ 20` → ~440 features, well posed on 2,429 train genomes) | A gain **over** experiment A is direct evidence of multiplicative *gyrA* × *gyrB* structure in ESM space — the thing the conformational hypothesis predicts — with no Bacformer involved. No gain over A argues the complementarity is linear. |

⚠ Experiment A must not be read naively: 1,920 features on 2,429 train genomes under a fixed `C = 1` can lose to
the tied model through variance alone. The comparison needs the penalty handled deliberately — otherwise
"concatenation lost" means "concatenation overfitted". Choosing that penalty is a statistical decision, not an
implementation detail.

#### How experiment A is run

`run_pa_gene_subset_heads.sh concat` submits **four** arms, not two, because the penalty has to be handled on
both sides of the comparison:

| arm | node set | combine | penalty |
|---|---|---|---|
| `concat_gyra_gyrb` | 1762, 3116 | `concat` (1,920 features) | selected on **validate** |
| `concat_fq3` | 1762, 3116, 2204 | `concat` (2,880 features) | selected on **validate** |
| `pool_gyra_gyrb_selc` | 1762, 3116 | `mean` (960 features) | selected on **validate** |
| `pool_fq3_selc` | 1762, 3116, 2204 | `mean` (960 features) | selected on **validate** |

- **The grid is `0.001 0.01 0.1 1 10 100`**, and `C` is chosen by **validate** AUROC — never on a read-out,
  exactly as the node set is chosen on train. `--select-c` in
  [`node_set_mean_lr.py`](../../engine/segment_amr_lr/node_set_mean_lr.py) does this; every output row records
  `c` and `c_selected_on`, and the `collect` stage prints both and warns when a table mixes them.
- **The mean arms are re-run with a selected `C` rather than reused from §5.** `pool_gyra_gyrb` at the pinned
  `C = 1` is not comparable with a concat arm at a selected one: the difference would be representation *and*
  penalty at once. The four arms above share one rule, so only `combine` differs between the pairs.
- ⚠ **These four are therefore not comparable with the pinned-`C` arms of §5 either.** The pinned arms stay the
  numbers of record for the gene-set question; these answer the mean-vs-concat question only.
- **Estimator.** The same `StandardScaler` + L2 `LogisticRegression` on both sides — only `C` moves. A
  **grouped-sparse** estimator (one group per Nuna node) is the right tool at 100 nodes / 96,000 features and is
  §13.1, not this; at two or three genes an L2 head with a selected penalty is well posed and keeps the arms
  on one estimator.

#### 10.2 The presence/absence comparator — what a one-hot of the catalogue can and cannot represent

David, 2026-12-16: *"what I was thinking of, in 'interaction' was … one hot encoded mutations of gyrA, gyrB,
parC from ARDaP. The concatenated vector of these can 'interact' in a presence absence state, but they can't
interact in the way ESM embeddings can … They don't capture the particular changes in the structure. So the
question is, does the use of ESM in mean = concat help to capture this, vs a presence/absence model."*

**The arm.** One column per `gene:variant` ARDaP tags for the drug, restricted to the ESM arms' own gene set;
a genome's cell is 1 where ARDaP tagged that exact call. `--interactions` adds one column per **pair** of
calls, 1 where a genome carries both — the only interaction a presence/absence model can express.
[`fit_catalogue_onehot_arms.py`](fit_catalogue_onehot_arms.py) borrows the ESM arms' shape rather than
[`fit_catalogue_call_heads.py`](fit_catalogue_call_heads.py)'s: the same `READOUTS`, the same
`fit_score_step`, the same output columns, so the two tables concatenate and a paired bootstrap runs across
them on the same genomes.

**Three things that keep it honest.**

1. **No missing values, and none imputed** — every genome gets a row and an untagged genome is zeros. That is
   sound **only** because ARDaP called every genome of the cohort; `assert_every_genome_was_called` checks it
   against the calls table and refuses otherwise. A zero row for a genome ARDaP never ran on would be a
   missing value wearing the costume of a negative.
2. **The gene set is the ESM arms' gene set**, so the acquired FQ determinants (`aac(6')-Ib-cr`, the *qnr*
   family) are excluded: they are gene presence, not a change within *gyrA* / *gyrB* / *parC*, and no ESM arm
   sees them either. This handicaps the one-hot arm against the whole-catalogue head of record, by design.
3. **The penalty is selected on validate**, because an interaction arm is several times wider than its base
   arm and a fixed `C` would confound width with representation.

⚠ **What it does not fix, and what that costs an interpretation.** ARDaP files an off-catalogue change as
`natural_variation`, which never reaches the tag table, so a zero means *no catalogued change*, not *no
change* — while the ESM vector sees the residue whatever the catalogue thinks of it. **That asymmetry is the
experiment, not a flaw in it**, but it is the reason a win for ESM cannot by itself be read as "embeddings
represent structure": seeing an uncatalogued variant at all explains it just as well, and so does *gyrB*
sequence marking lineage. The results are in `PROJECT_STATE.md` §3.11; the three candidate explanations are
separated by §13.4's explicit product terms on ESM principal components, not by this arm.

**Where an interaction genuinely *can* live: Stage B.** Bacformer's attention makes *gyrA*'s output row a function
of *gyrB*'s input row — a real interaction, computed **before** anything is pooled. That is the one place in this
plan where the conformational hypothesis is representable at all. Two things follow:

- **`pool_gyra_gyrb` is a Stage B arm** (David, 2026-12-16). It is the most interesting two-gene set in the
  plan, and §5's first three arms were chosen before the decomposition was run.
- **The comparison that isolates interaction is Stage B against the best *additive* frozen model — experiment A —
  not against the mean.** Stage B beating the pooled mean would show only that it beat a weight-tied additive
  model. Stage B beating concatenation is the result that cannot be explained additively.

⚠ **And a caution on selection.** That *gyrB* sits at rank 123 on frozen Bacformer and rank 4,344 on ESM (§10) is
suggestive, but it is a single gene on a single drug in a single organism. It motivates §13.2's catalogue
screen; it does not establish that Bacformer ranking selects determinants better, and nothing here should be
written up as though it did (David, 2026-12-16: *"we need much more testing than n = 1 to conclude on that"*).

## 11. Verification gates

Nothing downstream is trusted until these pass.

1. **End-to-end regression against a known number.** `pool_gyra` through the *new* set-mean module on the
   **unthinned** v2 splits must reproduce **0.8423** holdout AUROC exactly. One test exercising the store, the
   Nuna index, the node→row mapping and the pinned head together.
2. **All-ones pooling equivalence.** With `pool_mask == attention_mask`, the subclass's logits must equal the
   stock `BacformerLargeForGenomeClassification`'s **bit for bit** on the same input. If they differ, the
   wrapper is wrong.
3. **Empty-mask finiteness.** `pool_mask` all zeros → a finite logit equal to `out_proj(LayerNorm(0))`, no
   NaN, finite gradient.
4. **Split-reader gate.** `load_splits` on the k6 ciprofloxacin table returns the §4 counts. If train is not
   2,429, stop and resolve before anything else.
5. **Row alignment.** On ≥ 20 random genomes, the Nuna node count equals the `.pt`'s real-protein row count,
   and node 1762's vector drawn through the Stage B mask equals the one `NunaNodeLocator.records()` returns.

Unit tests under `tests/engine/`: the empty-mask guard, the all-ones equivalence, fixed-vs-present
denominator, and a `pool_mask` surviving `collate_fn` padding in a mixed-length batch.

## 12. Variants available but not run by default

- **(b) Balanced accuracy as a *selection* metric.** It is reported for every arm already (§4). Using it to
  select a checkpoint (HF `metric_for_best_model`) changes the estimator and needs its own decision.
- **(c) LayerNorm before the linear head.** Bacformer's head already does `LayerNorm(mean) → Linear` (§8),
  while the pinned LR head does per-feature `StandardScaler` on train statistics. Both normalise, differently:
  per sample across dimensions, against per dimension across samples. A LayerNorm-head variant of the Stage A
  arms is the exact match if wanted.
- **(d) Centring ± whitening of the ESM vectors.** Centring is **already in** the pinned head via
  `StandardScaler`. Whitening — the full 960 × 960 covariance, ZCA or PCA — is the genuinely new part and is
  cheap at this dimension.

**On the frozen mean of three being a strange object.** Averaging three unrelated protein families blends
unrelated directions in ESM space and attenuates each gene by 1/3, so the expectation written here before
Stage A ran was that `pool_fq3` might score *below* `pool_gyra`. ⚠ **Stage A refuted that** — and the
two-gene decomposition showed the gain is *gyrB*'s, not *parC*'s, which is the reverse of what each gene's
solo AUROC predicts (the numbers are `PROJECT_STATE.md` §3.11; no mechanism is claimed for it yet). Read
§10 with that in mind: the gene the ESM screen cannot see is the gene that carries the increment. The arm
is kept because it is cheap to compute and trivial to fit — and because
**Stage A → Stage B on that arm is the sharpest single contrast here** (David, 2026-12-16: *"in the finetune
we hope it will not. That is the point of FT."*). If fine-tuning can make a pooled mean of three informative
where the frozen mean is not, that is the fine-tune earning its keep, measured directly.

## 13. Open directions

Each comes **after** this method has been shown to work at all.

**13.1 Concatenate the top 100** — the part of concatenation that is *not* in the plan. The two- and
three-gene case was promoted into it by §10.1 and runs as the `concat` stage (David, 2026-12-16: *"a separate
and very interesting idea … It may perform better than taking the mean"*, then *"Run concat first"*). What
stays open is the scale: `pool_top100` concatenated is 100 × 960 = **96,000 features**, p/n ≈ 40, where an L2
head with a selected `C` is no longer the right tool. It needs a penalised estimator with **gene-level
groups**, one group per node, 960 dimensions per group. **§14 is that design**: the two-layer gene head first,
then the joint group lasso. ⚠ [`gene_array_lasso`](../../gene_array_lasso/)'s skglm fit is not a drop-in for
it: on sparse input it is squared loss, not logistic (§14.6). Concatenation has **no Stage B counterpart** at any size: Bacformer's genome head pools, it does not
concatenate, so this is frozen-embedding work or it needs its own head design.

**13.2 Select on Bacformer rather than ESM, and score the selection against the catalogues** (David,
2026-12-16: *"Bacformer embeddings see the top hits well and also see some of the interactions better than
ESM."*). §10's *gyrB* result is the prompt. The question: does a top-*N* chosen on frozen Bacformer recover
more known causal elements than the same *N* chosen on ESM, at *N* = 100 and larger (500 was raised)? **The
read-out is catalogue recall, not AUROC** — how much of the drug's catalogue lands inside the selected *N*,
per store, per *N*. That is what says whether the selection step drops known biology before the model sees it.
Inputs exist: ARDaP via [`ardap_variant_groups.py`](ardap_variant_groups.py) and `ardap_hit_tags.parquet`;
CARD via `paeruginosa_cabbage_v2/card_rgi/rgi_calls.parquet` and
[`engine/ref_catalogues/card_rgi_ceiling.py`](../../engine/ref_catalogues/card_rgi_ceiling.py); both frozen
rankings are written.

⚠ **A Bacformer-selected set may not be a set of genes.** Given the locus clustering of §1, higher recall
could mean it sees the gene, or that it sees the neighbourhood and sweeps the gene in. Recall alone cannot
separate those.

**13.3 The join is the weak point, and on PsA it cannot be fixed — so screen more than one organism** (David,
2026-12-16: *"This is a limitation of ARDaP. It can't be avoided on PsA. But means we should also use CARD on
Kp AMR, TbProfiler on Tb AMR. That allows us to better assess how we are choosing."*).

A catalogue names a *gene*; a ranking names a *node*. The existing route is the PAO1 coordinate map of §2.
**Determinants with no PAO1 CDS — acquired genes on plasmids and integrons — do not join at all**, so a
PsA-only recall figure is biased toward chromosomal genes and cannot be de-biased on PsA.

| organism | catalogue | what it adds |
|---|---|---|
| PsA | ARDaP, with CARD/RGI beside it | the fluoroquinolone case this document starts from |
| **Kp** | **CARD**, Kleborate as comparator | **the acquired, plasmid-borne determinants PsA's join cannot reach** — carbapenemases, ESBLs, aminoglycoside-modifying enzymes |
| TB | TB-Profiler / WHO v2 | the opposite extreme — an almost purely chromosomal-SNP catalogue against a clean H37Rv join |

- **Kp is the leg that tests the gap**, and CARD is already its ceiling of record with Kleborate as
  comparator, so the comparator question is settled before the screen starts. A practical bonus: Nuna's
  kp-71k reads the Kp protein store built *without* pseudogenes — the same store the Kp AST models use — so
  §9.1 does not apply there.
- **TB needs a Nuna build first**, and is heavily lineage-confounded: the precedent of record is the TB
  mini-set at 0.977 collapsing to 0.574 once its clonal marker was removed. Any TB recall figure needs a
  within-lineage control before it means anything.

**13.4 An explicit interaction term on frozen ESM** — experiment B of §10.1, the one that tests the
conformational hypothesis without Bacformer. Features: the top-*k* principal components of each gene's
vectors plus their *k*² pairwise products (*k* ≈ 20 → ~440 features, well posed on 2,429 train genomes). A
gain **over the concatenation arm** is direct evidence of multiplicative *gyrA* × *gyrB* structure in ESM
space; no gain over it argues the complementarity is linear. ⚠ It is a different estimator from every arm of
record and shares none of their numbers — and a PC basis fitted on train is one more thing the holdout must
not see.

**13.5 Cross-species prediction** of PsA with *A. baumannii* / Pseudomonadota / Enterobacterales, and **13.6
adding samples back** — whether the cohort needs to stay thinned at all.

---

## 14. The two-layer gene head, and the joint group lasso it approximates

Design agreed with David, 2026-12-17. §10.1 left three facts: two genes on frozen ESM beat every other arm;
the pooled mean does not scale past a handful of genes, because it ties every gene to one weight; and a
per-gene screen cannot choose the genes, because *gyrB* ranks 3,783 alone and is the gene that adds. The
model that follows has to **weigh genes beside each other, not one at a time.**

### 14.1 Terms

- **Group.** One gene: one Nuna node and its 960 ESM dimensions.
- **Layer.** One of the model's two levels. Layer 1 is one head per group. Layer 2 combines the heads'
  outputs. Each layer has its own penalty.
- **Input set (of groups).** The genes given to the model. Every input set of groups generates a complete
  two-layer model.
- **Ridge** shrinks every weight and zeroes none. **Lasso** sets most weights to exactly zero, so it returns
  a gene list. They are written in full here: "L1" and "L2" would read as "layer 1" and "layer 2".
- **C.** scikit-learn's penalty strength, inverted: the fit minimises `error + (1/C) × penalty`, so a small C
  is a strong penalty. C cannot be learned from the training genomes, because training always prefers no
  penalty. It is chosen by fitting at several values and keeping the one that predicts validate best. C₁ is
  layer 1's strength, C₂ layer 2's. A **path** is a sweep of C₂ from strong to weak.
- **Cross-fitting.** Each train genome is scored by a head that never saw it. Without it, layer 2 would
  reward genes for memorising.

### 14.2 The model

```
genome g     gene 1: x1 (960)    gene 2: x2 (960)   ...   gene G: xG (960, zeros if absent)
                  |                   |                        |
LAYER 1        head 1              head 2            ...    head G     ridge logistic per Nuna node,
(strength C1)  s1 = w1.x1 + b1     s2 = w2.x2 + b2          sG         each gene fitted ALONE on train
                  |                   |                        |
                  +-------------------+-----------+------------+
LAYER 2                logit = b + a1.s1 + a2.s2 + ... + aG.sG         one logistic on raw logits,
(strength C2)                                    |                     G weights: ridge, or lasso
                                           P(resistant)
```

| fit | genomes | gives |
|---|---|---|
| layer 1, cross-fitted | train, 5 folds, the same folds for every gene | an out-of-fold logit per train genome per gene |
| layer 1, full fit | all of train | the heads that score validate and every read-out |
| layer 2 | the out-of-fold train logits | one weight per gene |
| C₁ and C₂ | validate, by AUROC | two numbers per input set and penalty |
| read-out | holdout, `test_thinned`, ST155 | reported once |

There are no epochs: each layer is a convex fit solved once. It is one linear model with no nonlinearity, so
it is stacked generalisation (late fusion), not a multi-layer perceptron. A gene's effective block of
weights is `β_g = a_g · w_g`: its direction `w_g` is fixed by the gene alone, and only its size `a_g` is set
beside the other genes.

**It is not a joint fit.** "Group ridge" is a fair name in that every gene is a group with a ridge penalty,
but the groups are fitted one at a time. Alternating the two layers to convergence, with ridge on both,
would instead be the joint group lasso of §14.6: for `β = a·w`, the smallest `(a² + ‖w‖²)/2` is `‖β‖₂`.

### 14.3 Which genes enter — a train-prevalence floor, and why

Nodes carried by more than 1 % of **train** genomes. On k6 PsA ciprofloxacin that is 14,007 of 41,408, read
from `$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/linear_heads/ciprofloxacin/esm_imputed_zero/node_prevalence.csv`:

| train prevalence above | nodes | fewest carriers | share of a genome's genes covered |
|---|--:|--:|--:|
| 10 % (the per-node screen) | 7,729 | 243 | 95.6 % |
| **1 %** | **14,007** | **25** | **99.4 %** |
| 0.5 % | 16,094 | 13 | 99.6 % |
| 0.2 % | 19,600 | 5 | 99.8 % |

- **The floor is measured on train only.** Validate and the holdouts must not shape which genes enter. A
  node at exactly 1 % of train is absent from all 600 validate genomes with probability 0.2 %, so no
  "present in validate" rule is needed.
- **The reason is cross-fitting, not memory.** A gene with 25 carriers leaves about 20 to fit on in each
  fold. 16,151 nodes have exactly one train carrier and cannot be scored out-of-fold at all, so "every node"
  is not available to this design.
- **Memory does not depend on the floor.** A genome carries about 6,144 nodes however many are admitted.

### 14.4 Settings shared by both layer-2 penalties

- **Layer 1:** `StandardScaler` + ridge `LogisticRegression(lbfgs)`, zero-imputed over every genome, 5
  stratified folds, seed 1: the per-node screen's settings with C₁ set by the run
  (`engine/segment_amr_lr/fit_lr.cross_fit_segment_logits`). Scores are logits, intercept included.
- **Layer 2:** logistic regression on the raw logits, not standardised, so a near-chance gene's small scores
  are not inflated to unit variance (`engine/segment_amr_lr/fit_layered_gene_head.py`). Each column is
  centred on its train mean. That is a shift, not a rescaling: with an unpenalised intercept it changes the
  intercept and nothing else — no gene weight, no prediction — and it is what lets the solvers converge.
- **Input sets:** *gyrA*+*gyrB*; +*parC*; the 100 nodes of `pool_top100`; every node above the floor.
- **C₁:** 0.01 first, the value the two-gene fit of record used, then 0.001, 0.1 and 1. 1 is the per-node
  screen's pinned value; 0.01 and 0.1 are what validate chose for the concatenation and mean arms; 0.001 is
  the low end of the grid those arms used. One C₁ serves every gene. **A best C₁ at an end of the grid
  extends the grid one decade that way** (`PA_LAYER1_C` takes the list; `layer1-scores` writes only the
  matrices that are missing), and the model is read at the extended grid.
- **C₁ is swept before the model is judged**, because a fixed C₁ can make a many-gene model fit badly in two
  ways. *Noise:* too weak a penalty lets each head overfit its share of train, and the out-of-fold scores of
  thousands of genes are then mostly noise. *Scale:* C₁ sets how large each gene's logits are, and layer 2
  penalises weights on raw logits, so C₁ changes what each gene costs. C₁ and C₂ are chosen together.
- **BLAS threads are pinned to 1** for every fit that is compared (§10.1).

### 14.5 The two layer-2 penalties

| | ridge at layer 2 | lasso at layer 2 |
|---|---|---|
| objective | logistic loss + `(1/C₂) × ½ Σ a_g²` | logistic loss + `(1/C₂) × Σ \|a_g\|` |
| solver | scikit-learn `lbfgs` | skglm `SparseLogisticRegression` (the same objective as scikit-learn's `saga`) |
| where the path starts | 1,000 times stronger than the lasso's start | the exact point below which every gene weight is zero |
| where it ends | 1,000,000 times weaker than the lasso's start | the same |
| reports beyond the read-out table | where *gyrA*, *parC* and *gyrB* rank by weight | genes kept, and whether those three are among them |

- **The starting points are derived from the data, not fixed numbers.** The lasso's is exact: with every
  gene weight at zero the fitted probability is the resistant fraction `p`, so no gene enters while
  `C₂ × max_g |Σ_i s_ig (y_i − p)| ≤ 1`. (`sklearn.svm.l1_min_c` answers the same question for a *penalised*
  intercept and is not this value: it came out 17 % lower on a synthetic test matrix.) Ridge has no such point;
  starting it 1,000 times stronger is glmnet's convention, which builds a ridge path from the largest
  penalty of an elastic net with mixing 0.001 ([glmnet reference](https://glmnet.stanford.edu/reference/glmnet.html)).
- **The span (a factor of 10⁶) and the spacing (4 values per factor of ten) are a choice.** A guard extends
  the path by a factor of 100, up to three times, while the best point sits on an end *and* validate AUROC
  is still climbing towards that end. The second condition matters at ridge's strong end: as the penalty
  grows a ridge fit's direction converges, so the curve goes flat and a best point there is a tie the
  strongest penalty wins, not a path cut short. Every table records the extensions and whether the chosen
  point is at an end.
- **Why the lasso is not solved by `saga`.** It is the same objective, and `saga` is correct, but it does
  not scale to every gene: on a synthetic matrix of the real size (2,429 × 14,007) it needed 474 s for the
  first point of the path, where skglm's working-set solver fits the whole path in about five minutes.
  skglm is therefore the lasso solver for every input set, and each chosen point is refitted by a second
  solver with the difference written beside the result: `saga` and `liblinear` on the three small input
  sets, `liblinear` on every gene. (`liblinear` penalises the intercept; it is run with the intercept
  scaled so that penalty is negligible, and it agrees with skglm to about 10⁻³ in the weights.)
- **Lasso reuses ridge's layer-1 scores**, so it costs no layer-1 run.
- **What is written per arm** (an input set and a penalty), under `gene_subset_heads/layered_gene_head/`:
  the read-out table, one row per C₁ at that C₁'s validate-best C₂ with the pair validate prefers overall
  flagged; the whole (C₁, C₂) path with validate AUROC and, for the record only, each read-out's; every
  gene's weight, ranked by `|weight| ×` the train standard deviation of its logit; and per-genome
  probabilities in the layout `paired_arm_bootstrap` reads.

### 14.6 The joint group lasso — the same model, fitted jointly

| | two-layer gene head | joint group lasso |
|---|---|---|
| what is fitted | layer 1: one 960-weight head per gene, each gene alone; layer 2: one weight per gene | every gene's 960 weights together |
| objective | per gene: logistic loss + ridge (C₁); then logistic loss + ridge or lasso on the gene weights (C₂) | logistic loss + `λ · Σ_g ‖β_g‖₂`, gene-level penalty only |
| a gene's block | `β_g = a_g · w_g`, direction fixed by the gene alone | `β_g` free |
| weights fitted jointly | one per gene (14,007) | 960 per gene (13.4 million) |
| features | each ESM dimension standardised on train; absent gene = zero vector; layer 2 takes raw logits | the same standardised features as layer 1 (centre and scale from train, absent gene = zero vector before standardising). Centring changes only the unpenalised intercept, so the fit is the same with or without it; it is kept because the solver converges far faster on centred columns (§14.10) |
| how the zero blocks are handled | the wide matrix is never built: each gene is fitted on its own genomes × 960 matrix, 500 genes loaded at a time | only present blocks are stored; a product with the data is a sum over them, less the gene's mean times the sum of the residuals |
| solver | scikit-learn, no estimator code of our own | our own (PyTorch, GPU): working sets, each solved by accelerated proximal gradient; the group update is a reshape and a norm (§14.10) |
| what it cannot do | adapt a gene's direction to the other genes | nothing in this family; it is the costly end |

- **Why our own solver.** The pinned skglm 0.5 refuses sparse input for a logistic group fit: `GroupBCD`
  needs a sparse group gradient that `LogisticGroup` lacks, and `GroupProxNewton` rejects sparse matrices.
  The sparse fit in [`gene_array_lasso/fit_skglm_sgl.py`](../../gene_array_lasso/fit_skglm_sgl.py) is
  squared loss, a different estimator.
- **Memory** = `n_train_genomes × mean_nodes_per_genome × embedding_width × bytes_per_value` = 2,429 × 6,105 ×
  960 × 4 = 57 GB at float32, 28 GB at float16. `mean_nodes_per_genome` = `n_nodes × mean_prevalence` =
  14,007 × 0.4358. Stored densely it would be 2,429 × 14,007 × 960 × 4 = 131 GB. The two-layer head's layer 2
  needs `n_genomes × n_nodes × 4` = 4,545 × 14,007 × 4 = 255 MB.
- **Its strength, λ, is always fitted as a path**, from the λ that zeroes every gene downward.
- **Gates:** optimality conditions checked at every solution, which needs no library; agreement with a
  reference fit on a small dense problem; every gene zero at the top of the path.
- **It is built only after the two-layer head has been read**, and is compared with it on the same nodes and
  read-outs. As built: §14.10.

### 14.7 Gates for the two-layer head

Two commands: `run_pa_gene_subset_heads.sh layer1-verify` (a job of minutes) rebuilds *gyrA*'s and *gyrB*'s
heads through the pooled arms' feature path (`node_set_mean_lr.build_set_mean_features`) instead of the
segment sweep, and `layer2-gate` reads its report and exits 1 on any failed line.

1. **The matrix equals that second build, genome by genome.** For both genes, every scored genome's logit
   (validate, holdout, ST155) within 10⁻⁴. Measured difference between two correct float32 builds: 5 × 10⁻⁶.
2. **The second build is the computation of record.** In that computation's own arithmetic — float64, each
   read-out's genomes scored as their own batch, `transform(x) @ coef` as `decompose_two_gene_arm.py` wrote
   it — it must return that table's solo AUROCs and its two-gene fit (layer 2 on validate, standardised,
   C = 1) within 10⁻⁴: `…/gene_subset_heads/two_gene_decomposition_ciprofloxacin.csv`.
3. **The split reader** returns the counts of §4, the node count above the floor is the one in §14.3, and no
   layer-1 fit stopped on its iteration cap.

Gates 1 and 2 rebuild two genes. The other columns have one check, and it is not a command: **the C₁ = 1
matrix against the per-node screen of record, node by node.** That screen (`per_node_lr_<drug>.csv`, written
through `fit_one_segment` at the pinned C = 1) holds each node's pooled out-of-fold AUROC on train and its
holdout AUROC from a head fitted on all of train; the C₁ = 1 matrix holds the logits of the same heads,
written through `cross_fit_segment_logits`. The two share the segment sweep and nothing after it. Their
agreement is recorded in `PROJECT_STATE.md` §3.11.

**Why the gate is on logits and not on AUROC.** The first design compared AUROCs within 0.001 and it
failed on a correct matrix. Genomes that carry the same allele get the same score only to floating-point
precision; the last bit depends on the float width of the fit and on where a genome's row sat in the
batch. AUROC counts a last-bit difference as a full ordering. On a small clonal read-out that is most of
the pairs: *gyrA* alone separates the 123 ST155 genomes into five to seven distinct scores, and three
computations of that one head read **0.9054** (float64, the value of record), **0.9100** and **0.9148**
(two float32 fits whose logits agree to 5 × 10⁻⁶). The value of record itself reads 0.9100 once its scores
are rounded to three places. Float width is not needed to see it: one float64 fit reads 0.9054 when the
ST155 rows are multiplied as their own batch and 0.9101 when they are multiplied with the other genomes,
which is why gate 2 has to repeat the record's batching to return its numbers. So:

- **An ST155 AUROC of a one- or two-gene head carries about ±0.005 of pure arithmetic.** Differences of
  that size between such arms on ST155 are not evidence of anything. The 1,393-genome holdout is not
  affected at the fourth place for *gyrA*; a near-chance gene (*gyrB* alone) moves by up to 0.002.
- **Every layered read-out is therefore written twice**: the AUROC as computed, and with the final logits
  rounded to four places so that scores within arithmetic of each other tie (`auroc_ties_at_4_places`).
  Where the two differ, the plain one is partly arithmetic.
- ⚠ **Layer 1 treats a genome that carries a node twice as lacking it** (the per-node screen's single-copy
  rule), where the pooled arms of record average the copies. A node with such carriers will differ between
  the two builds on those genomes, and the report counts them. In the k6 PsA cohort the rule never fires:
  at Nuna level L7n00 no train genome carries any node twice (`PROJECT_STATE.md` §3.11).

### 14.8 What it leaves open

- **A lower floor** (0.5 %, 0.2 %). Below about 5 carriers cross-fitting cannot score a node; rarer genes need
  another representation (presence/absence, or pooled), which is its own design question.
- **Elastic net at layer 2** was reserved for the case where ridge and lasso disagree materially. They did,
  over every gene, and it is now §14.9.
- **Random folds reward lineage** the way the random holdout does. `test_thinned` and ST155 are the read-outs
  that can see thousands of weak scores assembling a lineage classifier.
- **One C₁ for every gene.** A per-gene C₁ chosen on the same out-of-fold scores layer 2 trains on would
  favour noisy genes.

### 14.9 Elastic net at layer 2, and two refits that question the all-gene lasso

**Elastic net** (`run_pa_gene_subset_heads.sh layer2-elastic-net`). An elastic net is a mix of the two
penalties. Its objective, in the same form as §14.5:

    logistic loss + (1/C₂) × [ share × Σ |a_g|  +  (1 − share) × ½ Σ a_g² ]

- **`share` is the lasso share**: 0 would be ridge, 1 lasso. It is run at 0.1, 0.5 and 0.9 (`PA_LASSO_SHARES`):
  one value near each pure penalty and the midpoint. The values are a choice; each is its own arm
  (`enet10_…`, `enet50_…`, `enet90_…`), so the table shows the whole line from ridge to lasso and nothing
  chooses between shares.
- **What it is for.** A lasso keeps one of a set of correlated genes, somewhat arbitrarily; the ridge part
  lets correlated genes stay in together. If the lasso's advantage is its dropping of thousands of noise
  genes, a mostly-lasso mix should match it; if some of it is lost by dropping correlated genes, a mix
  should beat it.
- **Input sets:** the 100-gene set and every gene, the two where ridge and lasso differ.
- **The path starts at the mix's own all-zero point**, which is exact: no gene enters while
  `C₂ × max_g |Σ_i s_ig (y_i − p)| ≤ share`, so it is the lasso's starting point times the share.
- **Solver:** skglm's `SparseLogisticRegression`, which takes the mix as `l1_ratio`; the same objective as
  scikit-learn's `saga`, which cross-checks the 100-gene arms. Over every gene `saga` cannot be afforded
  and `liblinear` cannot fit a mix.
- **So every arm now carries a check that needs no solver** (`optimality_violation`): from the weights and
  the data alone, the largest breach of the fit's own first-order conditions — the intercept's gradient is
  zero, every kept gene has `C₂·g + (1 − share)·a + share·sign(a) = 0`, every dropped gene has
  `|C₂·g| ≤ share` — as a fraction of the bound `share` (for ridge, of its largest weight). A converged fit
  reads about 10⁻⁴ or less.

**Two refits** (`layer2-refits`). Each asks one question of the all-gene lasso by changing its input set
and nothing else. The gene lists are read off that model's kept genes at its chosen point; they are
settings of the driver (`PA_EFFLUX_QNR_NODES`, `PA_OTHER_CLASS_NODES`).

| refit | input set | the question |
|---|---|---|
| `gyra_gyrb_efflux_qnr` (ridge, lasso) | *gyrA*, *gyrB* and the kept efflux-regulator and quinolone-protection genes: *mexR*, *nalD*, *mexZ*, *qnrVC1* | how much of the all-gene model's gain over two genes do these six loci carry? |
| `allgenes_without_other_class` (lasso) | every gene except the kept determinants of resistance to other drug classes: *oprD*, *bla*OXA-4, *msr(E)*, the IS6100 transposase | does the model need those genes, or do other genes stand in for them? |

- **What each can and cannot show.** The first is a ceiling for those six genes under this model: reaching
  the all-gene number says the gain sits in them, falling short says it does not, or not only. The second
  is weaker. A lasso replaces a dropped gene with its correlates, so an unchanged AUROC says the *named*
  genes are not needed, not that what they mark is unused; a fall says they carry something no other gene
  among the 14,003 does.
- **A node to leave out must be in the input set** (`--exclude-nodes` refuses one that is not), so a
  mistyped node id cannot turn the refit into a silent copy of the model it questions.
- **Neither is a new estimator.** Same layer-1 matrices, same layer 2, same choice of C₁ and C₂ on validate.

### 14.10 The joint group lasso as built

Three modules and four driver commands (`run_pa_gene_subset_heads.sh joint-blocks`, `joint-fit-small`,
`joint-fit`, `joint-collect`). The estimator is §14.6's and nothing else:

    minimise over b and β:   mean_i loss(y_i, b + Σ_g x_ig · β_g)  +  λ Σ_g ‖β_g‖₂

**The block store** ([`write_node_block_store.py`](../../engine/segment_amr_lr/write_node_block_store.py)).
Every in-band node's vectors, written once, node by node: a row per (node, genome that carries it), train
genomes and the other genomes in separate files. Float32, the precision layer 1 read, so the two models are
fitted on the same numbers; 57 GB for train and 50 GB for the rest. It takes its nodes, genomes and vectors
from the same sweep as layer 1 (`sweep_train_band`, `collect_core_subset`).

- **Gate: the store is layer 1's numbers.** `joint-blocks` rebuilds six nodes' layer-1 columns from the
  blocks — *gyrA*, *gyrB*, *parC*, and a 76 %, a 21 % and a 1.4 % node — with layer 1's own fitting function,
  and compares every genome's logit with the C₁ = 0.01 matrix, within 10⁻⁴. A block on the wrong genome or
  node moves a logit. The fit refuses a store that has not passed.

**The fit** ([`fit_joint_group_lasso.py`](../../engine/segment_amr_lr/fit_joint_group_lasso.py)).

- **Standardising without storing the zeros.** A gene's centre and scale are `StandardScaler`'s on its
  zero-imputed train matrix (absent genomes counted as zeros, a dimension that never varies left unscaled).
  Centring turns an absent genome's zeros into the constant row `−mean/scale`, which is never stored: the
  gradient on gene *g* is `(Σ_carriers r_i x_ig − mean_g Σ_i r_i) / (n · scale_g)`.
- **Working sets.** At one λ the fit is solved on a set of genes only, as a dense float64 matrix on the
  GPU. Then
  every gene's gradient is computed from the blocks, and any gene outside the set whose gradient norm
  exceeds λ is added and the fit repeated. It ends when no outside gene violates. That is the optimality
  condition of the whole problem, so the answer is the joint optimum over all 14,007 genes, not an
  approximation to it.
- **The restricted fit** is accelerated proximal gradient (FISTA) with restarts. The penalty's proximal
  step shrinks each gene's block towards zero by its norm. The step size is exact: a quarter of the top
  eigenvalue of the working matrix's Gram matrix, intercept included.
- **Float64 for the fit, float32 for the store.** The blocks stay at the precision they were written at;
  the working matrix is built from them in float64 and every iterate is float64. In float32 the fit
  stalled: on the 100-gene input set three path points in a row ran to the 100,000-iteration cap with the
  breach held near 10⁻⁴ in absolute terms, and in float64 the same three converged in 750 to 1,025
  iterations. A fit that stops on the cap logs which gene breaches most and that gene's block norm.
- **The working set is capped at 800 genes** (15 GB at float64, beside the 57 GB of train blocks on an
  80 GB GPU). A λ that needs more ends the path, and the tables say so.
- **Every path point is checked against the optimality conditions of the whole problem**, in float64, from
  the blocks: a kept gene needs `gradient + λ β_g/‖β_g‖ = 0`, a dropped one `‖gradient‖ ≤ λ`, the intercept
  a zero gradient. `optimality_violation` is the largest breach as a fraction of λ; a point is accepted at
  10⁻³.
- **The path** starts at `λ_max`, the largest gene gradient norm at the intercept-only fit, where every
  gene is exactly zero, and weakens by ten values per factor of ten for three factors of ten. The grid is
  a choice.
- **When it stops.** λ is chosen on validate by AUROC, the first maximum. Unlike the two-layer paths, this
  one does not run whole by default: its weak end is the expensive end, each further point keeping more
  genes at 18.7 MB a gene. It stops once validate has gone a factor of ten of λ without a new best, or
  before a working set of more than 800 genes, or when a time budget set inside the job's wall time
  runs out. A point being fitted when the budget runs out is discarded. Every table says why the path ended.
- **Gates for the solver** (`joint-fit-small`, the 100-gene input set): three path points are refitted by
  skglm's dense group prox-Newton, an independent solver given the same standardised matrix; the two must
  keep the same genes and agree on the weights. The reference fits run after the tables are written and
  are recorded one at a time, because skglm can take longer on one point than the whole path takes here
  (measured on the 100-gene set: 24 min for the 35-gene point, against 42 s for the 25-point path). Unit
  tests hold the standardisation against `StandardScaler`, the block gradient against a dense product, and
  a working set grown one gene at a time against the default.

**What the joint model can and cannot do that the two-layer head cannot, stated before the run.**

- It can turn a gene's direction to suit the other genes. The two-layer head fixes each direction alone.
- **It has one strength, λ, where the two-layer head has two.** λ decides both how many genes are kept and
  how hard each kept gene's 960 weights are shrunk. In the two-layer head those are C₂ and C₁, and
  validate chose a very strong C₁ (0.001) for every gene. A group lasso cannot shrink a kept gene's block
  that hard without also dropping most genes. If the joint model falls short of the two-layer lasso, this
  is the first thing to test: a ridge term inside the blocks (a group elastic net) is the estimator that
  restores the second strength. It is not in this plan and is not run.
- **Comparison of record:** `joint_allgenes` against `lasso_allgenes`, same 14,007 nodes, same read-outs,
  paired bootstrap (`joint-collect`).

---

## 15. Which of the 97 genes are real — order of entry, and ST-holdout stability selection

Agreed with David at Checkpoint 2 (2026-12-18). The two-layer lasso over 14,007 genes is the model of
record (holdout 0.9164). The joint group lasso is parked and the elastic net is closed (`PROJECT_STATE.md`
§6). The model is to be used for **causal investigation**, so the question is no longer "how high does it
score" but **which genes it keeps for a reason that survives the population structure**.

**What the lasso reports about a gene, and what it does not.** A weight (zero if dropped), the order in
which genes enter as the penalty weakens, and nothing else: no p-value, no interval. A zero does not mean
irrelevant — among correlated genes the lasso keeps one somewhat arbitrarily. The refits at §14.9 show it:
remove four named genes and 50 of 92 kept genes are new, with another node BacAtlas also calls *oprD*
entering in their place. **Subset refits are a sufficiency check, not a screen.** Selection frequency over
resamples is the nearest thing to a per-gene chance, and that is what Run B measures.

### Run A — a finer path, for the order of entry

The layer-2 lasso over all 14,007 genes on the existing C₁ = 0.001 score matrix, at 40 strengths per
factor of ten instead of 4, over the region that spans 1 to ~300 genes (C₂ ≈ 5 × 10⁻⁴ to 0.2, ~100 points).
Genes then enter close to one at a time. Reports each gene's **first** C₂ at which its weight is non-zero,
its entry rank, and the AUROC after each entry; and flags any gene that enters and later leaves. Minutes
of CPU, no new layer 1. It is the cheap, deterministic half of the question: what the one fit of record
would rank first.

### Run B — stability selection over held-out STs

**Ten resamples.** Each draws the 741 **units** of train — 598 typed `st_key` values plus each of the 143
untyped genomes as its own unit — keeping each whole with probability ½: about 1,214 train genomes, sd 154
(counts from `splits/ciprofloxacin_split.csv`, md5 `648b8ce6…`). A unit is kept or dropped entire, so a
gene that only marks a lineage cannot be selected when its lineage is out. Each resample then gets **its
own layer 1** — its own train-prevalence floor, its own heads, its own cross-fit folds, those folds also
grouped by ST — and its own layer-2 lasso path at C₁ = 0.001.

- **The dropped STs are that resample's zero-shot test set**, scored alongside the fixed read-outs
  (validate 600, holdout 1,393, `test_thinned` 758, ST155 123), which never move.
- **The resample is a mask over train, not a new split table.** `engine/splits` and every `<drug>_split.csv`
  are untouched, so nothing downstream is invalidated.
- **Selection frequency:** how often a gene is among the first 10, 20, 30 and 50 to enter, out of the ten.
  **The prevalence floor is measured over all of train, not over each resample's draw** — changed while
  building, and worth stating: a floor per draw would admit a different gene set each time, so every
  frequency would need its own eligibility denominator and no two would be comparable. The floor uses
  gene presence only, never a label, and holding it fixed is what makes "7 of 10" mean one thing. Each
  resample's layer 1 is still fitted only on its own draw.
- **Ten, not the hundred first discussed.** A hundred was costed when a resample was layer 2 only. With its
  own layer 1 each resample is ~20 min of CPU, so ten is the honest number and the frequencies are coarse
  (tenths). *My proposal, not yet agreed:* also run 100 layer-2-only resamples on the single existing score
  matrix — minutes — purely as a comparator; the gap between the two says how much layer 1's random folds
  inflate a lineage marker's apparent stability.
- **This is a model for genes acting across PsA**, not within one lineage. A determinant confined to a
  single ST is selected at most about half the time by construction. The within-ST version (39 of the 40
  STs with ≥10 train genomes hold both resistant and susceptible genomes) is a later experiment.

### Run C — ST-grouped folds on the full train

One layer-1 run over all 2,429 train genomes at C₁ = 0.001, with the five cross-fit folds grouped by ST so
no ST spans two folds, then the layer-2 lasso exactly as the model of record. **Why:** today's folds are
random, so every train genome was scored by heads that had already seen its own ST, and a lineage marker
can carry an inflated score into layer 2. Comparing the two gene lists is the direct measurement of that.
~30 min of CPU.

### Reports

Per run: the kept-gene table with entry rank and weight; for Run B the selection-frequency table at 10, 20,
30 and 50, with eligibility denominators, and per-resample AUROC on its own held-out STs and on the four
fixed read-outs; for Run C the two gene lists side by side with the rank each gene moved.

### Build, and what it touches

1. **Fold grouping (shared engine, additive):** `cross_fit_segment_logits` and
   `write_per_node_cross_fit_scores` gain an optional group label per genome; absent, folds are built
   exactly as now, so every number of record stays byte-identical.
2. **Resample masks:** a module that draws ST units with a seed and writes the mask, the dropped STs and
   the counts.
3. **Order of entry and frequency:** a reader over the path files, and a collect step.
4. **Driver:** commands in `apps/pa/scripts/run_pa_gene_subset_heads.sh`, writing under
   `…/sketchlib_prune_k6/gene_subset_heads/gene_stability/`.

### Housekeeping

The joint model's block store
(`…/sketchlib_prune_k6/gene_subset_heads/joint_group_lasso/node_blocks_ciprofloxacin/`, 107 GB) is deleted
on David's word (2026-12-18). It held no original data — only the raw ESM vectors of
`processed/esm_with_pseudogenes` regrouped gene-major, which `joint-blocks` rebuilds in 36 minutes from the
unchanged store and Nuna's assignment parquet.

### Caution for causal reading

A gene the lasso keeps is **predictive**, which is not the same as causal: it may mark a lineage or
co-resistance. The negative weights (*mnmG*, *polA*, *ndk*) are the clearest case — a negative weight can
be correcting another gene's score rather than acting itself. Stability over held-out STs removes one
confound, not all of them.

### How the frequency table is ordered, and why it needed changing

The first version ordered the genes by how often each reached a resample's first ten. That cannot order
them: a gene 11th in all ten resamples scores zero at that cut-off and reads as less stable than a gene
that reached the first ten once. Two summed ranks now do the ordering, both smallest-is-best:

* `sum_of_ranks` adds each resample's entry rank, and gives a resample a gene never entered that
  resample's last rank plus one — so missing a resample costs about as much as entering it last. The
  table is ordered by this one; it rewards entering every path, wherever in it.
* `sum_of_capped_ranks` counts any rank past `RANK_CAP` (50) as 50, a missed resample included, so it
  asks only how near the front a gene gets when it gets there.

Read them together. Where they disagree, a gene owes its place to ranks too deep to carry meaning: a gene
that entered one resample at rank 6 and missed nine scores 456 capped against about 1,100 uncapped. The
manifest records `rank_cap`, `ordered_by` and each resample's `absent_rank_per_resample`.

### What the resampling actually penalises

It is not a rare determinant. For ciprofloxacin, *gyrB*'s ARDaP call is carried by 70 of 2,429 train
genomes (2.9 %) against *gyrA*'s 1,073 (44.2 %), yet *gyrB* enters all ten resamples and places fifth; its
rank tracks how many carriers each draw kept only weakly. *parC*, with 702 carriers of which every draw
keeps 183–534, enters only five, at ranks from 2 to 55, with no relation to carriers kept.

The quantity that matters is **how many lineage units carry the determinant**, because a draw keeps or
drops whole units: *gyrA* 212 units, *parC* 86, *gyrB* 35, *mexR* 10 with 77 % of its carriers in three of
them. A determinant spread thinly over many units survives a draw; one concentrated in a few does not,
however many genomes carry it. That is the design working as intended — a gene confined to few lineages
cannot be told from a lineage marker — and it is the limitation to quote beside any list it produces.

### The same model for the other PsA drugs

`fine-chain` runs one drug end to end: layer 1 at each C₁ of `PA_LAYER1_C`, then the all-gene lasso at
`PA_FINE_PER_DECADE` C₂ values per decade behind them, with C₁ and C₂ chosen together on validate. It is
`entry-order` generalised — that stage reads one already-chosen strength, which only ciprofloxacin has.
Outputs are `lasso_allgenes_fine_*` under `layered_gene_head/`; ciprofloxacin's equivalent is Run A, which
sits under `gene_stability/` because it was run as part of this section's work.

### Where the inference work is written down

Giving every node a p-value is a separate piece of work, parked at David's direction on 2026-12-18 and
briefed in [`docs/two_layer_gene_head/attribution_vs_population.md`](docs/two_layer_gene_head/attribution_vs_population.md):
the three questions it could answer, the three obstacles, a ladder of methods with costs, and the
decisions still open. Nothing in it has been run.

## 16. Which store a concatenated slot actually leans on — the weight split

The concatenated arm fills each gene's slot with its ESM vector and its Bacformer vector end to end
(960 + 960 = 1,920 columns) and fits one ridge head over the pair. §3.11 records what that arm scores;
it does not record **which half the head uses**, because layer 1 keeps the logit and throws the head
away. David's hypothesis (2026-12-18): *"the ridge within modelling each esm|bacformer concat grouped
gene will probably favour the ESM side more strongly, but still like having the extra info."*

[`concat_head_weight_split.py`](concat_head_weight_split.py) refits a named handful of genes' full-fit
heads — the same `StandardScaler` + `LogisticRegression(lbfgs)` at the same C₁ that layer 1 uses for the
head that scores the read-outs — and reports four things per store.

| statistic | what it answers |
|---|---|
| `w_norm`, `penalty_share` | how the ridge's budget was spent. Columns are standardised before the fit, so a weight is "per train sd" and the two stores are on one scale; ridge charges `½‖w‖²`, so the share is of the squared norms |
| `logit_sd`, `var_share` | what the head got for it: the spread of `z_block @ w_block` over train, and its share of the logit's variance. `cov_share` is the cross term, and the three sum to 1 by construction; a negative one means the stores partly cancel |
| `half_auroc_<split>` | that store's contribution alone, on genomes no head saw — validate, holdout, and the **ST holdout**, where a contribution that is really lineage must fall, because within one clone there is no between-lineage variance left to read |
| `cosine_to_solo` | how far the joint head's block has turned from the head fitted on that store alone — near 1 means the joint fit kept the store's own direction |

**The control, without which a share cannot be read.** A share near a half is *not* evidence that the
ridge is indifferent: ridge spreads weight across correlated columns, so two stores carrying the same
information would also split near evenly. The floor comes from permuting one store's rows among the
genomes that carry the gene, **within each split**, which destroys that store's gene-specific signal
and keeps its scale, its covariance and the gene's presence/absence pattern exactly. The share the
other store takes under that permutation is the share it takes when its partner is noise. Reported at
the two C₁ of record, five permutations each.

**The gene set is two groups, and the contrast between them is the measurement.** Eight determinants —
the cipro arms' own top kept genes (*gyrA*, *gyrB*, *parC*, *oprD*, *mexR*, *nalD*, *mexZ*, the IS6100
transposase) — against twelve controls the lasso keeps in no arm, each carried by ≥ 95 % of train with
an ESM solo AUROC inside [0.48, 0.52]. The controls are every such node taken at a fixed stride by node
id, so the choice is a rule and not a pick. §3.11's slot-gain table found Bacformer lifts a gene's solo
AUROC by ~0.116 even more than 20 genes from any determinant; if that global lift is lineage, a control
gene's head has nowhere to lean but the Bacformer half, while *gyrA*'s has real ESM signal. The two
groups' splits are therefore what separates "the ridge prefers ESM" from "the ridge prefers whichever
store carries signal for this gene".

**Gate.** `fit_head(...).logit(x_score)` must equal `cross_fit_segment_logits(...)["score_logit"]` at
the same C — the same head, the same scores, so the split belongs to the arm of record and not to a
re-implementation. Tested on a synthetic cohort; threads are pinned and there is no worker pool, since
every layer-1 number of record was fitted single-threaded and an lbfgs fit reproduces only to ~1e-3
across thread counts.

Driver: `run_pa_gene_subset_heads.sh weight-split` with `PA_EMBEDDING_VARIANT=esm_bacformer` (it refuses
a single-store variant, where there is nothing to split). Output
`layered_gene_head_esm_bacformer/concat_head_weight_split_<drug>.csv`, one row per
(node, C₁, fit, permutation, block).
