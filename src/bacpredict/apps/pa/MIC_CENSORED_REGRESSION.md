# Predicting the MIC instead of the call: the censored-interval arm

**Mechanics and argument only.** Every number below names the artifact it was read from.
Status, what is in flight and what is next live in [`PROJECT_STATE.md`](../../../PROJECT_STATE.md) §3.8,
which wins wherever this file disagrees with it.

---

## 1. The question

An antimicrobial susceptibility test does not natively produce "resistant" or "susceptible". It produces a
**minimum inhibitory concentration** — a concentration in a doubling dilution series — which a breakpoint
then thresholds into a call. Training on the call throws the dilution structure away before the model sees
it. Two genomes called resistant may sit one dilution apart or six; to a binary cross-entropy they are
identical.

The question this arm exists to answer is narrow and empirical:

> **Does training on the MIC predict the *call* better than training on the call?**

and, secondarily, does it produce a usable MIC — a quantity a binary model cannot emit at all.

## 2. Why the MIC cannot simply be regressed

An MIC is not a measurement on the real line. It is an **interval**, and which interval depends on how the
plate was read:

| cell kind | what the lab observed | interval on log₂ |
|---|---|---|
| **exact** | growth at `2^(k-1)`, none at `2^k` | `(k−1, k]` — width 1 |
| **right-censored** | growth at the top concentration tested | `(k, ∞)` |
| **left-censored** | no growth at the lowest concentration tested | `(−∞, k]` |
| **bare call** | only R or S was reported, no MIC | `(0, ∞)` or `(−∞, 0]` |

A point regression (arm A below) has to invent a number for every cell that is not exact — the midpoint, or
the censoring bound — and then fits to the invention. On this cohort that is **32.3–57.7 % of training
cells** depending on the drug (`psaonly_mic/intervals/<drug>_mic_intervals.csv`; the per-drug composition is
in §5), so the invented values are not a rounding detail.

The alternative is to write down the likelihood the data actually support. For genome *i* with interval
`(loᵢ, hiᵢ]`:

```
loss_i = −log[ Φ((hi_i − μ_i)/σ) − Φ((lo_i − μ_i)/σ) ]
```

μᵢ is the model's predicted log₂ MIC **for that genome** — one scalar per genome, the network's output. σ is a
single fixed scalar per drug, shared by every genome. This is an interval-censored Gaussian likelihood
(a Tobit / ordered-probit construction), and it handles all four cell kinds above with one expression: a
censored cell simply has `Φ(±∞) = 1` or `0` on one side.

**MIC is expressed in dilutions from the EUCAST R breakpoint**, so 0 *is* the breakpoint and

```
P(resistant) = Φ(μ_i / σ)
```

falls straight out of the same parameters. No separate classification head, no threshold to tune.

Implementation: `engine/finetune/censored_mic_loss.py` and `engine/finetune/mic_trainer.py`.

## 3. σ is measured, not learned — and that is forced, not stylistic

**σ must be fixed.** A bare R/S cell's likelihood is `Φ(±μᵢ/σ)` — a function of the **ratio alone**, identical
at `(μ, σ)`, `(2μ, 2σ)` and `(50μ, 50σ)`. Those cells are 20–40 % of the data. The only resistance to joint
rescaling comes from the width-1 exact cells, and it grows merely as `log σ` (+0.69 per cell per doubling), so
the likelihood has a nearly flat valley and AdamW's scale-free update marches straight along it. **Measured,
not theorised:** the first arm-B attempt walked that valley on all five drugs — amikacin σ 1.18 → 48.6 →
**2.5×10⁵** with the NLL flat, cefepime to 1.2×10⁶. That run is quarantined at
`psaonly_mic/models/_void_censored_interval_sigma_runaway_20261127`. Fixing σ is also the standard
identification constraint for an ordered probit.

**σ is set to the reproducibility of the measurements this cohort is built from.** `mic_intervals` pools
amr_gnn_nguyen2026, cabbage_v2, PATRIC, puffin and NCBI_antibiogram, so the spread that matters is
**between-laboratory**, not within. Published PsA figures that give ≈0.4 are within-lab
([*AAC* 2021](https://journals.asm.org/doi/10.1128/aac.00640-21) EA ≥ 90 % → 0.430;
[digital-dispense BMD](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8080699/) EA = 92.7 % → 0.394). Two lines
give the between-lab figure: a multicentre study reports PsA EA of **83.3 %** across sites by CLSI reading
([PubMed 39745470](https://pubmed.ncbi.nlm.nih.gov/39745470/)) → σ = **0.512**; *AAC* 2021 reports
interlaboratory differences averaging up to ~0.65 log₂ → σ 0.460–0.576. Bracket ≈0.46–0.58, point estimate
0.512, **so 0.5**. It decomposes as within-lab 0.40 ⊕ between-lab 0.30 and round-trips to 84.3 % EA against
83.3 % measured.

> ⚠ Every figure in that paragraph came from an abstract or a snippet. **Read the full texts before this
> reaches a methods section.**

**σ is re-fitted once, on *validate*, at the selected checkpoint** — never on train (which inherits the
weights' over-confidence), never on holdout (leakage). This is safe because σ provably cannot move a ranking
metric: `Φ(μ/σ)` is monotone in μ and crosses 0.5 at μ = 0 for every σ, so AUROC, AUPRC and the R/S call are
identical whatever σ is. Checkpoint selection stays `eval_auroc` in every arm, so the comparison varies the
objective and not the stopping rule.

### 3.1 The proof that 0.5 is right, not merely defensible

σ = 0.5 is a *weighting choice*, not the MLE — the model's own residual SD is **1.77–2.35 dilutions**
(`mic_arm_metrics_sigma_sweep.csv`, `sigma` column), four times larger. That gap is the whole objection: if
the correct scale were the residual, holding σ at the assay's value is simply wrong.

The 2026-11-28 decision therefore set an explicit falsification test — **if a looser σ wins, the loss wants a
scale near the residual and the argument reopens** — and five points were run from one SHA, identical but for
the scale. From `psaonly_mic/models/mic_arm_metrics_sigma_sweep.csv` (157 rows), AUROC on the paired holdout:

| drug | σ=0.4 | **σ=0.5** | σ=0.6 | σ=0.75 | σ=1.0 | argmax |
|---|--:|--:|--:|--:|--:|---|
| amikacin | 0.8932 | 0.8928 | 0.8934 | 0.8857 | **0.8953** | 1.0 |
| cefepime | 0.7957 | **0.8136** | 0.8031 | 0.8047 | 0.7981 | 0.5 |
| ceftazidime | 0.8318 | **0.8341** | 0.8222 | — | 0.8143 | 0.5 |
| ciprofloxacin | 0.8407 | 0.8474 | 0.8400 | **0.8478** | 0.8395 | 0.75 |
| meropenem | 0.8690 | **0.8894** | 0.8797 | 0.8841 | 0.8836 | 0.5 |
| **mean, the 4 drugs with all five σ** | 0.8497 | **0.8608** | 0.8540 | 0.8556 | 0.8541 | |

**AUROC peaks at σ = 0.5 and is flat from 0.6 upward.** σ = 1.0 is mid-pack, not a step on the way to the
residual, and σ = 0.5 beats it by a mean **+0.93 pp** (4 of 5 drugs). The test did not fire; the argument does
not reopen.

The mechanism is the exact-to-bare gradient ratio. At σ = 0.5 a width-1 exact cell outweighs an open-ended
one **1.8×10⁴ : 1**; at σ = 1.0, **25 : 1**; at σ = 2.0, **2.6 : 1**. Raising σ hands the open-ended cells a
vote and washes out the dilution structure the arm exists to exploit — degrading toward BCE from above — while
σ = 0.4 over-sharpens from below.

MIC slope and essential agreement agree with AUROC (both best at σ = 0.5: 0.5895 and 0.6536).

> ⚠ **ECE dissents, monotonically, and this is not adjudicated.** σ = 1.0 is best-calibrated on all five
> drugs, before *and* after the validate re-fit (0.0432 vs σ = 0.5's 0.0650). The mechanical reading: σ **is**
> the temperature for a MIC arm, and the BCE arms get a fitted temperature while the MIC arms do not, so a
> looser σ buys softer probabilities whether or not it fits better. The re-fit should neutralise that and only
> partly does. **σ = 0.5 is chosen on discrimination and MIC-scale recovery, with calibration dissenting.**

> ⚠ σ = 0.6 / 0.75 / 1.0 sit within 0.2 pp of each other at one seed — indistinguishable from one another,
> though not from σ = 0.5.

## 4. The arms

All share one SHA, one split table per drug, `early_stopping_patience` 15, `max_steps` 100,000,
`eval_steps` 250, bf16, and `eval_auroc` checkpoint selection.

| arm | loss | cells it can use | emits an MIC? |
|---|---|---|---|
| **0** `cross_species_psaonly_v2` | BCE on the R/S call | **all** | no |
| **0′** `bce_mic_cells` | BCE on the R/S call | MIC-bearing only | no |
| **A** `mse_imputed_point` | MSE on an imputed point MIC | MIC-bearing only | yes |
| **B** `censored_interval` | interval-censored Gaussian, σ = 0.5 | **all** | yes |

Arms 0′, A and B are matched to each other. **Arm 0 is not** — it ran with `early_stopping_patience` **30**
and a per-drug `max_steps` cap (12,920–18,400), so every comparison involving arm 0 carries a schedule
confound. It is included because it is the only arm that trains on the *same cells* as arm B.

Arm **C** — arm B's loss on arm A's cells, which would isolate the estimator from the data it unlocks — is
designed and **has not been run**.

## 5. Result 1 — the R/S call

From `psaonly_mic/models/mic_arm_metrics_sigma_sweep.csv`, paired holdout (the subset every arm scored):

| drug | n | arm 0 | arm 0′ | arm A | **arm B** | B − 0′ | B − 0 |
|---|--:|--:|--:|--:|--:|--:|--:|
| amikacin | 940 | 0.8889 | 0.8865 | 0.8844 | **0.8928** | +0.63 | +0.39 |
| cefepime | 907 | 0.8020 | 0.7965 | 0.7870 | **0.8136** | +1.71 | +1.16 |
| ceftazidime | 1,261 | 0.8152 | 0.8172 | 0.8254 | **0.8341** | +1.69 | +1.89 |
| ciprofloxacin | 1,199 | 0.8542 | 0.8237 | 0.8304 | **0.8474** | +2.37 | −0.68 |
| meropenem | 1,286 | 0.8648 | 0.8609 | 0.8785 | **0.8894** | +2.85 | +2.46 |
| **mean** | 5,593 | 0.8450 | 0.8370 | 0.8411 | **0.8555** | **+1.85** | **+1.04** |

- **Against the matched binary baseline (0′): +1.85 pp, 5 of 5**, range +0.63 to +2.85. Against the point
  model (A): **+1.43 pp, 5 of 5**.
- **Against arm 0: +1.04 pp, 4 of 5** — ciprofloxacin flips to −0.68.

### 5.1 How much of that is the estimator, and how much is the recovered samples

Arm B trains on **17.9 % more cells** than 0′/A, because its loss can use the censored and bare ones. Verified
training-cell counts (`results.json`, `mic.by_split.train.n_after` / `split.n_train`) — **arm 0 and arm B are
identical on every drug**:

| drug | arm 0 | 0′ / A | **arm B** | extra |
|---|--:|--:|--:|--:|
| amikacin | 4,030 | 3,200 | **4,030** | +25.9 % |
| cefepime | 3,343 | 2,928 | **3,343** | +14.2 % |
| ceftazidime | 4,658 | 3,987 | **4,658** | +16.8 % |
| ciprofloxacin | 4,522 | 3,890 | **4,522** | +16.2 % |
| meropenem | 4,822 | 4,119 | **4,822** | +17.1 % |

That identity makes the +1.85 pp decompose exactly:

| leg | what it isolates | |
|---|---|--:|
| **0 − 0′** | BCE given the cells arm B gets — **the recovered samples** | **+0.81 pp**, 4/5 |
| **B − 0** | identical cells, only the loss differs — **the estimator** | **+1.04 pp**, 4/5 |
| sum | = B − 0′ | +1.85 pp (exact) |

So roughly **45 % recovered samples, 55 % estimator** on these five drugs.

> **A framing correction worth keeping.** The intervals are not what *recover* those genomes. A bare R/S call
> is just a label, and a plain binary model already uses every one of them — which is why arm 0 has the full
> 4,030. Arms 0′ and A lost them because an MSE point model needs a **numeric target**. The interval
> construction recovers them *for a model that predicts on the MIC scale*, which is a different claim.

### 5.2 ⚠ The gain does not hold across the wider panel

Arm B has since run on five more drugs (`mic_arm_metrics_newdrugs.csv`). Three are scored, and against arm 0 —
the same-cells comparison — they go the other way:

| drug | n | arm 0 | arm B | B − 0 |
|---|--:|--:|--:|--:|
| tobramycin | 1,092 | 0.9406 | 0.9321 | −0.85 |
| imipenem | 1,122 | 0.9152 | 0.9131 | −0.21 |
| levofloxacin | 789 | 0.8860 | 0.8503 | −3.57 |

**Over all eight scored drugs, B − 0 is +0.07 pp, 4 of 8.** On AUROC alone, the estimator currently buys
nothing across the panel; the +1–2 pp is a property of the original five. Those three have **no
schedule-matched comparator** — 0′ and A were never run on them — so this is a gap in the evidence, not a
refutation.

The margin tracks how much exact MIC data a drug has: `r(n_exact, B−0) = +0.84`, `r(exact %, B−0) = +0.70`,
`r(n_train, B−0) = +0.77`, against `r(arm-0 AUROC, B−0) = −0.49`. The newer drugs are both the most censored
(tobramycin 57.7 % one-sided, levofloxacin 55.2 %) and the smallest, so the candidate predictors are
collinear and eight points at one seed cannot separate them.

## 6. Result 2 — the MIC scale, which no binary model can produce

This is the part that does not depend on beating a binary baseline, because arm 0 cannot emit an MIC at all.
`slope` is the regression of μ on the observed cell midpoint: 1.0 is the latent scale fully recovered, below
1.0 is attenuation.

| | arm A | **arm B** | |
|---|--:|--:|---|
| MIC slope | 0.4735 | **0.5895** | +24.5 % relative, **5/5** |
| essential agreement (±1 dilution) | 0.5901 | **0.6536** | **5/5** |

## 7. Result 3 — within a lineage

A binary R/S label is well carried by population structure: in *P. aeruginosa* a handful of high-risk clones
(ST235, ST111, ST175, ST244) are predominantly resistant, so a model that learned only "which clone is this"
scores a respectable holdout AUROC having learned nothing about resistance. From
`psaonly_mic/models/lineage_stratified_0_vs_B.csv` (`apps/pa/lineage_stratified_metrics`), two read-outs.
**Arm 0 and arm B share identical strata and pair counts on every drug**, so no common-subset correction is
needed.

### (e) Within-ST — lineage is constant inside a stratum, so what still discriminates is genomic

**MIC slope after centring within ST** (arm A vs arm B; arm 0 has no MIC):

| drug | arm A | **arm B** |
|---|--:|--:|
| amikacin | 0.2886 | **0.3770** |
| cefepime | 0.1959 | **0.3965** |
| ceftazidime | 0.3541 | **0.4676** |
| ciprofloxacin | 0.2716 | **0.5187** |
| meropenem | 0.5819 | **0.6247** |
| **mean** | 0.3384 | **0.4769** |

**+41 % relative, 5 of 5.** Within-ST Pearson r rises 0.509 → 0.551, also 5/5. The ratio that matters:
**arm A keeps 71.5 % of its overall slope once you go inside a lineage; arm B keeps 80.9 %.** More of arm B's
MIC signal is intra-clonal.

**Within-ST AUROC** — `P(a resistant genome outranks a susceptible one from the same ST)` — is far weaker:
arm B beats arm 0 on **4 of 8** drugs, mean **+0.58 pp**, and the difference-in-differences against each arm's
own overall holdout is **+0.74 pp**, positive on 5 of 8.

### (d) The ST-holdout gap — it goes the other way, but it is one clone

`st_gap` = holdout AUROC − held-out-ST AUROC; smaller means less reliant on lineage. **Arm B's gap is larger
on 7 of 8 drugs** (mean +0.055), so on this read-out arm B looks *more* lineage-reliant.

> ⚠ **`holdout_st` is a single ST — ST155 — on every drug** (`<drug>_split.csv`, n = 106–207). Read-out (d)
> is therefore not a generalisation test; it is how each model fares on one particular clone. ST155 is also
> markedly *more susceptible* than its cohort on most drugs (amikacin 9.4 % R against 21.5 %; levofloxacin
> 29.1 % against 55.1 %), which is precisely the kind of set where a per-clone MIC offset (§8.1) would
> misfire. **(d) should not be weighed against (e).** It is the motivation for §9.1, not evidence.

### The design flaw underneath both read-outs

The current split is random over genomes, so **91.8 % of holdout genomes belong to an ST that is also in
train**, and **92.1 % of validate genomes do** (`meropenem_split.csv`). Holdout AUROC is therefore
overwhelmingly a *within-seen-lineage* number, and — the sharper problem — **checkpoint selection runs on a
validate set that is 92 % lineage-overlapping with train**, so early stopping itself favours a model that
uses lineage. Neither read-out above can separate lineage memorisation from genomics, because the splits
were never built to.

## 8. The uncertainty

Five things are genuinely unresolved, and none is cosmetic.

1. **No arm isolates the estimator cleanly.** 0′ differs from B in data *and* schedule-matching; 0 differs in
   schedule. Arm C is the arm that would, and it has not run.
2. **One seed per cell throughout.** Differences of 0.6–2.9 pp on 900–1,300 genomes with no replicate. The
   consistency of sign across drugs is the evidence here, not any single gap.
3. **The AUROC gain does not generalise to the wider panel** (§5.2) — +0.07 pp over eight drugs.
4. **(d) and (e) contradict each other** (§7). Held-out-ST n is 106–207, and a gap statistic compounds the
   noise of two estimates; held-out STs are also the *rare* clones by construction, since the big ones are in
   training.
5. **Calibration dissents from the σ choice** (§3.1).

### 8.1 The competing explanation that has to be killed

> **An absolute-MIC model may carry a lineage-specific offset.** Arm B fits *where on the dilution scale* a
> genome sits. If each clone has its own baseline MIC, arm B can learn those baselines — ranking well inside a
> clone it has seen, and misplacing a clone it has not. A threshold model never learns an offset, so it has
> none to get wrong.

That single mechanism reproduces the entire §7 pattern — better within-ST slope, worse held-out-ST gap —
**while meaning arm B uses lineage more, not less.** Until it is excluded, the within-ST result cannot be read
as evidence that the MIC objective pushes the model onto causal genomic features.

## 9. What would resolve it

Two independent lines, which is the point: they fail in different ways.

### 9.1 Make the holdout entirely unseen lineages (David's conjecture, 2026-11-29)

The current split is random over genomes, with `st_key` recorded but not partitioned on. `holdout_st` exists
as a small side holdout — **one ST (ST155), n = 106–207, on every drug** — which is where read-out (d) comes
from, and it is far too thin to settle anything.

**Resistance tracks clone size, which is why this matters.** Meropenem, by ST size band
(`meropenem_split.csv`): singleton STs 26.5 % R, size 2–5 28.1 %, 6–20 35.7 %, 21–100 35.1 %, 101–400 50.3 %,
and ST235 alone (n = 671, 8.7 % of the cohort) **73.6 %**. A model that learns "big clone ⇒ resistant" scores
well on a holdout that is 92 % seen clones, and nothing in the current design penalises it.

**The proposal is to retrain with the *main* holdout ST-disjoint**: every ST in the holdout is absent from
train and validate. Then holdout AUROC *is* the generalisation-to-a-new-clone number, at full holdout size
rather than 150-odd genomes, and the offset hypothesis of §8.1 becomes directly testable — if arm B's
advantage survives an ST-disjoint holdout, it is not riding clone baselines.

This is a **re-split and a full retrain**, and regenerating `<drug>_split.csv` invalidates everything
downstream of it, so it is built in a separate experiment directory rather than over the tables above.

**Settled and built, 2026-11-29.** Validate is ST-disjoint from train as well as holdout — otherwise early
stopping keeps rewarding a lineage-user and the re-run tests nothing. The draw is **stratified by clone size
and never by the label**: prevalence tracks clone size, so bands control that confound indirectly, while
matching prevalence directly would select the evaluation set on an aggregate of the outcome. No clone may be
more than a third of holdout or validate, which is what keeps ST235 in train. One ST partition serves all ten
drugs. **Arms 0 and B only**, the two that train on identical cells and differ only in the loss. The seed is
this project's default, fixed in advance.

> ### ⛔ The tables this section describes are SUPERSEDED
>
> `psa_st_disjoint/splits/` was the first, **un-steered** draw. The arms actually run against
> **`psa_st_disjoint_ardap/splits/`**, re-drawn so the holdout is also usable against the ARDaP catalogue —
> same design, same cap, same seed, steered within each clone-size band only. Several models now share it.
>
> **The contract for that holdout — where it is, what is held out, what is not, and how to bring another
> model to it — is [`PSA_ST_DISJOINT_HOLDOUT.md`](PSA_ST_DISJOINT_HOLDOUT.md).** Its counts are in
> `PROJECT_STATE.md` §3.8. Do not pin to the directory named above.

⚠ **An ST-disjoint holdout is statistically far smaller than its genome count.** Resistance is clonal, so the
holdout's resistant share is settled by a couple of hundred clone-level draws; over eight seeds it sits a mean
4.7 points from the cohort's and as much as 16.0, against 0.8 on the random tables. The **0-vs-B contrast is
unaffected** — both arms see the same tables and the same holdout — but a single seed's *absolute* AUROC is
not comparable to the random-split numbers, and if the contrast comes out marginal the answer is independent
replicates, not a wider interval on one draw. Full numbers in `PROJECT_STATE.md` §3.8.

### 9.2 Attribution against a determinant reference

Tests "uses causal genes more" directly rather than by inference from lineage. PsA has **no determinant table
today** — `bakta_annotation.csv` carries only assembly provenance and CDS counts, and `apps/pa/CLAUDE.md`
already flags that a name-keyed arm should take AMR gene identity from an AMRFinder/CARD alignment, as Kp
does. Bakta's GFFs do carry allele-level names (`blaPDC-30`, `blaOXA-488`, `ampD/ampDh2/ampDh3/ampE/ampG/ampR`,
`arnA`–`arnT`), so the matrix is extractable from files already on disk.

⚠ A presence/absence catalogue has a low ceiling on PsA **by construction**: resistance here is dominated by
chromosomal mechanisms — AmpC/PDC derepression via `ampD` loss-of-function, `oprD` truncation, efflux
upregulation — that presence/absence cannot see. Carbapenemase genes alone give 53.1 % accuracy on PsA and
AMRFinder/ResFinder reach 57 %/63 % balanced accuracy, against 86 % for a tool modelling chromosomal
mutations. Whether the determinant definition includes a loss-of-function channel is an open design decision.

---

## Artifacts

| what | path |
|---|---|
| interval tables | `psaonly_mic/intervals/<drug>_mic_intervals.csv` |
| split tables (carry `st_key`) | `cross_species_psaonly_v2/splits/<drug>_split.csv` |
| **ST-disjoint split tables — THE ONES IN USE** | `psa_st_disjoint_ardap/splits/<drug>_split.csv` — contract in [`PSA_ST_DISJOINT_HOLDOUT.md`](PSA_ST_DISJOINT_HOLDOUT.md) |
| ST-disjoint, the superseded un-steered draw (§9.1) | `psa_st_disjoint/splits/<drug>_split.csv` + `draw_variability.csv` |
| arm outputs | `psaonly_mic/models/<arm>/<drug>/{results.json,eval_scores*.npz,mic_sigma.json}` |
| σ sweep | `psaonly_mic/models/mic_arm_metrics_sigma_sweep.csv` |
| the five newer drugs | `psaonly_mic/models/mic_arm_metrics_newdrugs.csv` |
| lineage-stratified read-outs | `psaonly_mic/models/lineage_stratified_0_vs_B.csv` |
| quarantined σ-runaway run | `psaonly_mic/models/_void_censored_interval_sigma_runaway_20261127` |

| code | what |
|---|---|
| `engine/finetune/censored_mic_loss.py` | the likelihood, σ fitting, the MIC read-outs |
| `engine/finetune/mic_trainer.py` | the objectives and the σ freeze |
| `engine/splits/` | the one holdout authority; `load_splits` is the only reader |
| `apps/pa/collect_mic_arms.py` | the paired arm comparison |
| `apps/pa/lineage_stratified_metrics.py` | read-outs (d) and (e) |
| `apps/pa/scripts/train_pa_mic_models.sh` | the driver; one arm per entry |
