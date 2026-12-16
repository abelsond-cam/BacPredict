# PsA sampling tiers: what each one removes, and what it leaves

Three sampling tiers now exist for the four attribution drugs — ciprofloxacin, ceftazidime, meropenem,
tobramycin — across three cohorts. This measures what the sampling did. Nothing here builds a cohort or
trains a model: every table it reads was already on disk, and every number names the artifact it came from.

The question is how much of a training set's apparent predictability is available without biology at all.
Three shortcuts are measured on the same held-out genomes a model is scored on:

| shortcut | what a predictor is allowed to see |
|---|---|
| **species** | the genome's species, and nothing else |
| **lineage** | the genome's `st_key`, and nothing else |
| **near-clone** | the genome's whole sketch, used only to copy the nearest training genome's call |

> **Per the standing rule, this gathers and hypothesises; it does not conclude.** The last section is
> hypotheses and an explicit ask for direction. No downstream experiment is planned off these numbers.

**Where each requested analysis is.** This is the only place the original numbering appears; everything
after it is named rather than numbered.

| the analysis as asked for | section |
|---|---|
| R/S rates within PsA lineage, and within species | §3 |
| how R/S rates change with balancing, then with thinning | §4 |
| nearest-neighbour AUROC per tier; lineage-label AUROC; AUROC after shuffling labels within lineage | §5 |
| how the nearest-neighbour AUROC changes after that selection | §6 |
| what residual effects remain within PsA lineages | §7 |
| appendix: sketchlib against Bacformer frozen means — total, core, accessory | §8 |

Artifacts, all under `$AMR/processed/`:

| what | where |
|---|---|
| composition tables | `psa_sampling_bias/composition/{by_species,by_st,st_summary,tier_deltas}.csv` |
| species-only AUROC | `psa_sampling_bias/species_only_auroc.csv` |
| lookup baselines | `psa_sampling_bias/lookups/all_lookup_summary.csv`, `*_shuffle_draws.csv` |
| appendix | `psa_sampling_bias/appendix_concordance_random.csv`, `psa_genome_neighbours/concordance_random_<drug>.csv` |
| the sketch | `psa_genome_neighbours/sketchlib/sketchlib_dists.npz` — 9,017 genomes, 40,648,636 pairs, core max 0.0277, accessory max 0.422 |

Code: `engine/splits/split_composition.py`, `engine/splits/lookup_baselines.py`, driver
`apps/pa/scripts/run_psa_sampling_bias.sh`. Jobs `57147706–09` (appendix) and `57154712` (lookups), 8 cores
/ 32 G / 1 h each, each finishing in under 80 s.

---

## 1. The three tiers, and the three cohorts

Two things vary, and they vary independently. **A tier is how a training set was sampled. A cohort is
which species it contains.** Nine training sets exist: three tiers built on each of three cohorts.

### The tiers

**All samples.** The cohort as assembled, with a random holdout and validate.

**Balanced** — balanced at species level, so no species' R/S odds sit more than a factor of two from PsA's.
`balance_species_to_reference_rate --odds-band 2`, seed 0, PsA the reference. With PsA's resistance odds `o`
for a split, a species is left alone while its own odds lie in `[o/2, o·2]`; one outside is thinned **at
random, from the class it holds in excess, only as far as the nearer edge** — never all the way to `o`. The
reference is never thinned. Rounded inwards.

**Balanced + thinned** — then one genome per cluster, at k 6. The balanced set, then CPM thinning: a mutual
6-nearest graph on the species' own sketchlib core+accessory distance, every discordant-call edge pruned,
unweighted CPM at **γ 0.70**, one medoid kept per cluster. Applied to **train and validate**; holdout and
`holdout_st` keep every row and carry a `thinned_keep` flag instead.

### The cohorts

| cohort | what it holds | the repo's name for it |
|---|---|---|
| **PsA only** | *P. aeruginosa* alone | `cross_species_psaonly_v2` |
| **PsA + *Acinetobacter*** | those two | `pseudomonadales` |
| **All three orders** | those two, plus five Enterobacterales units — salmonella, ecoli_shigella, kpsc, entero_minor, enterobacter | `pseudomonadales_enterobacterales` |

### Where the nine training sets are

| cohort | all samples | balanced | balanced + thinned |
|---|---|---|---|
| **PsA only** | `cross_species_psaonly_v2/splits` | — one species, nothing to balance | `thinned_random_holdout/psaonly/sketchlib_prune_k6/splits` |
| **PsA + *Acinetobacter*** | `pseudomonadales_random_holdout/splits` | `$HPC_WORK/armii_odds_band2/unthinned` ⚠ | `thinned_random_holdout/pseudomonadales/sketchlib_prune_k6/splits_odds_band2` |
| **All three orders** | `…_enterobacterales_random_holdout/splits_embeddable` | `thinned_random_holdout/pseudomonadales_enterobacterales/unthinned_odds_band2_embeddable/splits` | `…/sketchlib_prune_k6/splits_odds_band2_embeddable` |

The three-orders cohort's all-samples tier is the **embeddable** table, because the other two tiers are
built from it (filter, then thin, then balance). The unfiltered table is carried as a tenth training set,
`iii/tier1_raw` in the artifacts, so the filter's own cost stays visible: for ciprofloxacin it drops 3,011
of 111,570 training genomes and moves pooled %R by 0.8 points.

⚠ The **PsA + *Acinetobacter*** cohort's balanced tables are in scratch. They were never written into the
processed tree and were never checked by the independent route the others went through. Every number from
that one training set below carries this mark.

---

## 2. The verification gate, and two assumptions that needed correcting

Before anything was measured, every training set's tables were read and three assumptions checked in code.
Two were nearly right and needed stating precisely.

**Every PsA genome of every split of every training set has a sketch — 0 missing, in all 128 training-set ×
drug × split combinations.** Nothing is dropped from the nearest-neighbour arm anywhere.

**Balancing never touches a PsA row.** Checked directly, not assumed: in both multi-species cohorts, for all
four drugs and all four splits, the PsA rows before and after balancing are the same genomes with the same
labels and the same STs — 0 added, 0 dropped, 0 relabelled. PsA is the reference the band is measured
against, so this is by construction, and it means **the all-samples and balanced tiers are one training set
as far as any PsA-only read-out is concerned.**

**The two multi-species cohorts are identical for PsA**, every split, every drug, every tier — 0
differences. **The PsA-only cohort is one or two genomes smaller**: the three-orders ciprofloxacin train
holds `SAMEA7296430` and `SAMN05463124` and its holdout `SAMEA7290820`, which the PsA-only cohort's does
not; meropenem differs by one training genome, tobramycin by two training and one held-out. Ceftazidime is
identical everywhere. So the PsA holdout is byte-identical across all nine training sets for ceftazidime and
meropenem, and differs by exactly one genome in 1,393 / 1,092 for ciprofloxacin and tobramycin.

**The consequence, which shapes everything in §5.** Sketches are built per species unit — there is no
PsA↔*Salmonella* distance anywhere — so a nearest-neighbour lookup for a held-out PsA genome can only reach
PsA training genomes. Combined with the two facts above, **the PsA training set takes only two forms across
all nine training sets**: before thinning and after it. The nearest-neighbour baseline therefore yields
**two numbers per drug, not nine**, and they came back identical to four decimal places between the PsA-only
and three-orders cohorts. That is a finding about what the sampling can and cannot reach, not a limitation
of the measurement: *the species dimension is invisible to a within-PsA lookup, and is carried entirely by
the species-only AUROC of §4.*

Also recorded, per split: PsA genomes the MLST scheme could not type (`st_key` ending `:-`) — 229 of 4,522
ciprofloxacin training genomes (5.1 %) and 57 of 1,393 held out (4.1 %). They are counted on their own line
everywhere below, never pooled into a lineage, and never shuffled as one.

---

## 3. What the cohorts are made of

### 3.1 Within species

**Ciprofloxacin** — training rows that are scoreable, and %R, for the **all three orders** cohort at each
of its three tiers. `psa_sampling_bias/composition/by_species.csv`.

| species | all samples | %R | balanced | %R | balanced + thinned | %R |
|---|---:|---:|---:|---:|---:|---:|
| salmonella | 44,230 | 24.8 | 24,532 | 44.7 | 15,648 | 43.8 |
| ecoli_shigella | 33,289 | 35.9 | 26,755 | 44.7 | 15,326 | 43.8 |
| kpsc | 17,121 | 57.0 | 17,121 | 57.0 | 8,729 | 56.7 |
| acinetobacter | 4,997 | 81.9 | 3,818 | 76.4 | 1,618 | 75.7 |
| **paeruginosa** | **4,522** | **61.8** | **4,522** | **61.8** | **2,429** | **60.9** |
| entero_minor | 2,547 | 49.9 | 2,547 | 49.9 | 1,223 | 48.9 |
| enterobacter | 1,853 | 49.2 | 1,853 | 49.2 | 929 | 48.5 |
| **pooled** | **108,559** | **38.5** | **81,148** | **50.0** | **45,902** | **48.5** |

**Meropenem**, the same cohort and the same three tiers — the drug where the band does the most work,
because the Enterobacterales are almost uniformly susceptible to it:

| species | all samples | %R | balanced | %R | balanced + thinned | %R |
|---|---:|---:|---:|---:|---:|---:|
| ecoli_shigella | 28,095 | 4.3 | **4,364** | 27.8 | 2,469 | 28.6 |
| salmonella | 23,335 | **0.1** | **118** | 28.0 | 115 | 28.7 |
| kpsc | 21,458 | 32.4 | 21,458 | 32.4 | 10,964 | 33.1 |
| acinetobacter | 5,601 | 77.6 | 3,182 | 60.6 | 1,555 | 61.5 |
| **paeruginosa** | **4,822** | **43.5** | **4,822** | **43.5** | **2,627** | **44.5** |
| entero_minor | 2,090 | 14.2 | 1,065 | 27.8 | 531 | 28.6 |
| enterobacter | 1,761 | 18.5 | 1,173 | 27.8 | 668 | 28.6 |
| **pooled** | **87,162** | **17.5** | **36,182** | **35.5** | **18,929** | **36.1** |

Salmonella's meropenem cohort goes from **23,335 genomes to 118** — from 27 % of the training set to 0.3 %.
Read straight off the two tables, the mechanism is exact: all **33** resistant genomes are kept and the
susceptible ones are cut from 23,302 to **85**, giving odds 33/85 = **0.388** against the band's lower edge
of 0.385 (PsA's odds are 43.5/56.5 = 0.770). The band is satisfied by one genome's margin, rounded inwards,
exactly as the rule specifies — and the cost of satisfying it is 23,217 training genomes. With only 33
resistant *Salmonella* in the cohort there is no other way to reach the edge.

Ceftazidime and tobramycin are the quiet cases. Tobramycin's three-orders training set loses 2.3 % of its
rows to balancing (32,243 → 31,486), because every species but *Acinetobacter* already sat inside the band.

### 3.2 Within PsA lineage

PsA training genomes, by lineage. The balanced tier is omitted throughout this section because for PsA it
is the all-samples tier exactly (§2). `by_st.csv` and `st_summary.csv`.

| drug | tier | lineages | typed genomes | untyped | ≥90 %R lineages (genomes) | ≤10 %R lineages (genomes) | share in a single-call lineage | largest lineage's share | %R IQR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ciprofloxacin | all samples | 772 | 4,293 | 229 | 257 (1,207) | 295 (436) | **0.383** | 0.085 | 47.4 |
| ciprofloxacin | balanced + thinned | 598 | 2,286 | 143 | 224 (664) | 224 (259) | **0.404** | 0.080 | 45.3 |
| ceftazidime | all samples | 722 | 4,442 | 216 | 163 (349) | 351 (598) | 0.213 | 0.095 | 48.2 |
| ceftazidime | balanced + thinned | 563 | 2,444 | 126 | 159 (229) | 253 (312) | 0.221 | 0.098 | 44.4 |
| meropenem | all samples | 746 | 4,608 | 214 | 137 (448) | 422 (802) | 0.271 | 0.092 | 48.9 |
| meropenem | balanced + thinned | 559 | 2,493 | 134 | 121 (260) | 289 (372) | 0.254 | 0.095 | 45.5 |
| tobramycin | all samples | 661 | 3,380 | 182 | 66 (389) | 482 (1,201) | **0.470** | 0.078 | **75.4** |
| tobramycin | balanced + thinned | 478 | 1,690 | 97 | 74 (230) | 307 (495) | 0.429 | 0.083 | 69.4 |

*A single-call lineage is one that is ≥90 %R or ≤10 %R. "Share" is the fraction of that split's typed
genomes sitting in one.*

**Lineage structure in PsA is extreme, and it is not an artifact of rare lineages.** Ciprofloxacin training
genomes, broken down by how many genomes a lineage holds:

| lineage size | all samples: lineages / genomes | single-call | balanced + thinned: lineages / genomes | single-call |
|---|---|---|---|---|
| 1 | 419 / 419 | 419 (100 %) | 403 / 403 | 403 (100 %) |
| 2–4 | 221 / 554 | 111 (46 % of genomes) | 126 / 302 | 34 (28 %) |
| 5–9 | 67 / 446 | 7 (10 %) | 29 / 186 | 5 (18 %) |
| ≥10 | 65 / 2,874 | 15 (**32 %**) | 40 / 1,395 | 6 (**29 %**) |

*PsA ciprofloxacin training genomes grouped by how large their lineage is. "single-call" counts the
genomes of that group sitting in a ≥90 %R or ≤10 %R lineage.*

A singleton lineage is single-call by arithmetic, not by biology; 419 of the 772 lineages are singletons and
they contribute 9.8 % of the training set. But **32 % of the genomes in lineages of ten or more are still in
a lineage that is ≥90 %R or ≤10 %R** — and thinning barely touches that (29 %). The largest lineages carry
it:

| lineage | all samples: n | %R | balanced + thinned: n | %R |
|---|---:|---:|---:|---:|
| ST 235 | 367 | 94.3 | 183 | 91.3 |
| ST 621 | 173 | **100.0** | 87 | **100.0** |
| ST 111 | 142 | 89.4 | 78 | 84.6 |
| ST 17 | 137 | 67.9 | 92 | 70.7 |
| ST 253 | 121 | 47.9 | 74 | 50.0 |
| ST 175 | 114 | 98.2 | 61 | 96.7 |

*PsA ciprofloxacin training genomes, the six largest lineages.*

ST 621 holds 173 ciprofloxacin training genomes and every one of them is resistant. After thinning it holds
87, and every one of them is still resistant. **The thinning halves the lineage and leaves its bias exactly
where it was.** The holdout is no different: 1,336 typed ciprofloxacin held-out genomes across 378
lineages, 50.4 % of them in a single-call lineage.

---

## 4. What each tier changed, measured as the species shortcut

Score every training genome by its **own species' resistance rate in that same training set**, and take the
AUROC (Mann-Whitney, ties at 0.5). That is the best any predictor could do seeing only the species. A
single-species training set gives exactly 0.500 by construction. `psa_sampling_bias/species_only_auroc.csv`.

| cohort | tier | training rows (cipro) | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---|---:|---:|---:|---:|---:|
| PsA only | all samples (= balanced) | 4,522 | 0.500 | 0.500 | 0.500 | 0.500 |
| PsA only | balanced + thinned | 2,429 | 0.500 | 0.500 | 0.500 | 0.500 |
| PsA + *Acinetobacter* | all samples | 9,690 | 0.627 | 0.642 | 0.683 | 0.648 |
| PsA + *Acinetobacter* | balanced ⚠ | 8,438 | 0.584 | 0.582 | 0.582 | 0.576 |
| PsA + *Acinetobacter* | balanced + thinned | 4,047 | 0.580 | 0.581 | 0.580 | 0.576 |
| All three orders | all samples | 108,559 | 0.672 | 0.701 | **0.869** | 0.628 |
| All three orders | balanced | 81,148 | 0.577 | 0.635 | 0.587 | 0.606 |
| All three orders | balanced + thinned | 45,902 | 0.571 | 0.629 | 0.586 | 0.602 |

*⚠ marks the scratch tables of §1. The AUROC is of the training set against itself: it is what the species
label alone is worth to a predictor trained on these rows, not a held-out score.*

These values reproduce `PROJECT_STATE.md` §3.11's recorded numbers to the third decimal in all eight
three-orders rows and both PsA + *Acinetobacter* rows, computed here from the tables themselves by an
independently written estimator.

**Balancing is what removes the species shortcut; thinning does not touch it.** Three orders, meropenem:
**0.869 → 0.587** on balancing, then 0.587 → 0.586 on thinning. The whole effect is in the balancing step,
and 0.869 is what the shortcut was worth before it: a predictor that knows only "this is a *Salmonella*"
scores better than most published AMR models.

**Thinning's effect on the species shortcut is at most 0.006 in any training set.** It removes genomes, not
imbalance. Confirmed at species level too: in the three-orders ciprofloxacin set the odds move 0.8085 →
0.7798 (*E. coli*), 3.2328 → 3.1170 (*Acinetobacter*), 1.6169 → 1.5595 (PsA) — every species shrinks by
about the same factor, so the ratios survive.

**What each step costs in rows**, three-orders training set (ciprofloxacin / ceftazidime / meropenem /
tobramycin):

| step | rows removed | % |
|---|---|---|
| embeddable filter | 3,011 / 2,241 / 2,687 / 595 | 2.7 / 3.4 / 3.0 / 1.8 |
| balancing | 27,411 / 8,033 / **50,980** / 757 | 25.2 / 12.6 / **58.5** / 2.3 |
| thinning at k 6 | 35,246 / 24,747 / 17,253 / 14,777 | 43.4 / 44.6 / 47.7 / 46.9 |

*Rows removed at each step, and what share of the rows entering that step they are. The steps run in this
order, so each % is of a smaller set than the one above it.*

Thinning removes a near-constant 43–48 % whatever the drug. Balancing removes between 2 % and 59 %,
entirely according to how far that drug's Enterobacterales sit from PsA.

---

## 5. The three lookup baselines on the PsA holdout

All three are fitted on the training set and scored on the **same** PsA holdout, with
`engine.finetune.metrics.compute_full_metrics` — the function that wrote every model number in this repo.
`psa_sampling_bias/lookups/all_lookup_summary.csv`.

- **Nearest neighbour** (`nn` in the artifact) — a held-out genome scores the share of its nearest training
  genomes that are resistant, under sketchlib core+accessory (each axis ÷ its cohort maximum, Euclidean).
  Every genome tied for nearest votes (`TIE_ATOL` 1e-9), so the score is a share in [0, 1].
- **Lineage label** (`st`) — a held-out genome scores the resistance rate of its `st_key` among training
  genomes. No sequence at all. An unseen lineage, or an untyped genome, scores the overall training rate.
- **The shuffled counterparts of both** (`nn_shuffled`, `st_shuffled`) — 200 permutations of `ast_label`
  within each `st_key`, over training and held-out genomes pooled, seed 0. Untyped genomes keep their own
  labels. Each lineage's pooled R count is asserted unchanged on every draw.

Throughout §§5–7, **before thinning** and **after thinning** name the two forms the PsA training set takes.
Balancing removes no PsA genome (§2), so *before thinning* is both the all-samples and the balanced tier,
and *after thinning* is balanced + thinned.

### Nearest neighbour against the lineage label

| | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---:|---:|---:|---:|
| held-out genomes | 1,393 | 1,472 | 1,507 | 1,092 |
| held-out prevalence | 0.633 | 0.463 | 0.428 | 0.350 |
| **nearest neighbour**, before thinning | **0.7022** | **0.7382** | **0.7409** | **0.8104** |
| **lineage label**, before thinning | **0.7330** | 0.7109 | **0.7709** | **0.8155** |
| nearest neighbour, after thinning | 0.6382 | 0.6789 | 0.6790 | 0.7544 |
| lineage label, after thinning | 0.6785 | 0.6729 | 0.7442 | 0.7823 |

*AUROC on the PsA holdout, which is the same set of genomes in every row.*

**The ST number alone predicts PsA resistance as well as the whole genome sketch does, and for three of the
four drugs better.** For meropenem a bare lineage label scores 0.771 against the sketch's 0.741. Only
ceftazidime has the sketch ahead (0.738 against 0.711).

**The nearest-neighbour score is effectively binary, so its AUROC is a balanced accuracy.** Tie sets average
1.01–1.04 members and are almost always label-unanimous — for ciprofloxacin only 13 of 1,393 held-out
genomes have a tie at all, and every one of those 13 is unanimous — so the score takes only the values 0
and 1. The consequence is exact: `auroc` equals `balanced_accuracy` to four decimals in 14 of the 16 cells
of the table above, and differs by 0.0002 in the two ceftazidime cells, where one tie set is split. Read
these numbers as *how often copying the nearest training genome's call is right, averaged over the two
classes*, not as the area under a graded ranking. (Ciprofloxacin, before thinning: sensitivity 0.753,
specificity 0.652.)

The nearest-neighbour figure is identical to four decimal places between the PsA-only and three-orders
cohorts, as §2 predicted. Supporting detail: the mean nearest distance is 0.0846 (ciprofloxacin, before
thinning) rising to 0.1067 after; ties are rare (0.9 % of held-out genomes, falling to 0.6 %); 772 lineages
are present in the ciprofloxacin training set, 130 of the 1,393 held-out genomes are of a lineage it has
never seen, and 57 are untyped — 187 of 1,393 (13 %) therefore score at the base rate and tie at 0.5 under
the lineage-label baseline. After thinning that rises to 239 (17 %), which is part of why the lineage label
falls.

### The within-lineage null

| training set | | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---|---|---|---|---|
| before thinning | nearest neighbour, observed | 0.7022 | 0.7382 | 0.7409 | 0.8104 |
| | nearest neighbour, null: mean [2.5, 97.5] | 0.625 [0.604, 0.645] | 0.607 [0.587, 0.628] | 0.641 [0.618, 0.664] | 0.711 [0.687, 0.733] |
| | **margin** | **+0.078** | **+0.132** | **+0.100** | **+0.099** |
| | lineage label, observed | 0.7330 | 0.7109 | 0.7709 | 0.8155 |
| | lineage label, null: mean [2.5, 97.5] | 0.736 [0.718, 0.752] | 0.708 [0.693, 0.727] | 0.767 [0.750, 0.783] | 0.830 [0.812, 0.849] |
| after thinning | nearest neighbour, observed | 0.6382 | 0.6789 | 0.6790 | 0.7544 |
| | nearest neighbour, null: mean [2.5, 97.5] | 0.587 [0.563, 0.611] | 0.568 [0.546, 0.590] | 0.604 [0.580, 0.623] | 0.677 [0.651, 0.705] |
| | **margin** | **+0.051** | **+0.110** | **+0.075** | **+0.077** |

*The null is 200 permutations of the label within each lineage, over training and held-out genomes pooled.
The margin is observed minus the null's mean.*

Two readings, and they are different findings.

**The observed nearest-neighbour AUROC sits outside its own null's 97.5th percentile in all eight cases.**
The sketch does carry information the lineage label does not. That margin is what a genome's own sequence
buys.

**But most of what the lookup scores is lineage.** Splitting the lift over chance, before thinning:

| drug | lift over 0.5 | of which lineage (the null's lift) | of which within-lineage |
|---|---:|---:|---:|
| ciprofloxacin | 0.202 | 0.125 (62 %) | 0.078 (38 %) |
| ceftazidime | 0.238 | 0.107 (45 %) | 0.132 (55 %) |
| meropenem | 0.241 | 0.141 (58 %) | 0.100 (42 %) |
| tobramycin | 0.310 | 0.211 (68 %) | 0.099 (32 %) |

*The nearest-neighbour lookup, before thinning, decomposed against its within-lineage null.*

Ceftazidime is the one drug where the sequence carries most of the signal. Tobramycin is the worst:
two-thirds of what the nearest-neighbour lookup achieves is reproduced by shuffling labels within lineages.

**The lineage-label baseline comes back at its null, in every case** — observed 0.733 against a null mean of
0.736 for ciprofloxacin, 0.711 against 0.708 for ceftazidime, 0.771 against 0.767 for meropenem, 0.816
against 0.830 for tobramycin, each inside the null's interval. That is the right behaviour and it is worth
stating plainly: the lineage-only predictor measures lineage composition and nothing else, so destroying the
within-lineage label structure leaves it where it was. It is a check on the null, not a result.

> **A correction worth recording.** This was first written as a hard gate — assert that the within-lineage
> shuffle leaves the lineage-label AUROC unchanged — and it fired on tobramycin (0.8155 observed, 0.8298
> shuffled). The claim was wrong, not the shuffle. A within-lineage permutation fixes each lineage's R count
> over training and held-out genomes **together**; the lineage-label baseline reads a lineage's rate off the
> training set alone and scores held-out genomes with it, and a permutation moves labels across exactly that
> boundary. The gate now asserts what the null actually claims — each lineage's pooled R count unchanged, no
> untyped label moved — exactly, on every one of the 200 draws. The lineage-label AUROC under the null is
> reported with its own interval.

---

## 6. What the selection changed

| drug | nearest neighbour, before → after thinning | Δ | lineage label, before → after | Δ | species shortcut: all samples → balanced → thinned |
|---|---|---:|---|---:|---|
| ciprofloxacin | 0.7022 → 0.6382 | **−0.064** | 0.7330 → 0.6785 | −0.055 | 0.672 → 0.577 → 0.571 |
| ceftazidime | 0.7382 → 0.6789 | **−0.059** | 0.7109 → 0.6729 | −0.038 | 0.701 → 0.635 → 0.629 |
| meropenem | 0.7409 → 0.6790 | **−0.062** | 0.7709 → 0.7442 | −0.027 | 0.869 → 0.587 → 0.586 |
| tobramycin | 0.8104 → 0.7544 | **−0.056** | 0.8155 → 0.7823 | −0.033 | 0.628 → 0.606 → 0.602 |

*The first four columns are AUROC on the PsA holdout; the last is the species shortcut on the three-orders
training set (§4), which no PsA-only lookup can see.*

**The three shortcuts are removed by different steps, and the two steps do not overlap.**

- **Balancing removes the species shortcut and nothing else.** It is a no-op on every PsA-only number
  above, by construction. Its effect on the species shortcut is −0.095 to −0.282.
- **Thinning removes the near-clone shortcut and nothing else.** −0.056 to −0.064 on the nearest-neighbour
  lookup, against at most −0.006 on the species shortcut.

The mechanism is visible directly: thinning raises the mean distance from a held-out genome to its nearest
training genome from 0.0846 to 0.1067 (ciprofloxacin), 0.0797 to 0.1018 (ceftazidime), 0.0764 to 0.0982
(meropenem), 0.0953 to 0.1197 (tobramycin) — +26, +28, +29 and +26 % respectively. It is pushing the
holdout's nearest neighbour away, and the lookup's AUROC follows.

**The lineage-label baseline falls too, by 0.027–0.055 — but §3.2 shows lineage bias did not go down.**
Hypothesis in §10.

---

## 7. What remains inside PsA lineages

Split the nearest-neighbour result by whether a held-out genome's nearest training genome is of **its own
lineage**. Untyped held-out genomes are in neither row.

| training set | the nearest training genome is… | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---|---|---|---|---|
| before thinning | of the same lineage | **0.724** (n 1,149) | **0.759** (n 1,259) | **0.764** (n 1,297) | **0.836** (n 895) |
| | of a different lineage | 0.593 (n 187) | 0.537 (n 163) | **0.516** (n 165) | 0.541 (n 160) |
| after thinning | of the same lineage | 0.670 (n 1,103) | 0.715 (n 1,193) | 0.703 (n 1,237) | 0.793 (n 836) |
| | of a different lineage | **0.487** (n 233) | **0.432** (n 229) | **0.476** (n 225) | **0.472** (n 219) |

*AUROC within each subset of the PsA holdout; n is how many held-out genomes fall in it.*

**Across lineages the sketch lookup predicts nothing.** 0.516–0.593 before thinning, and 0.432–0.487 — at
or below chance — after it. Every bit of the lookup's apparent skill comes from the 84–89 % of held-out
genomes that find a training genome inside their own lineage.

That share is what thinning fails to move: 86.0 % of held-out ciprofloxacin genomes have a same-lineage
nearest training genome before thinning, and still 82.6 % after. Thinning pushes the nearest neighbour
further away in distance without pushing it out of the lineage.

**The one selection that does move it is on the holdout side.** The same lookup, scored on the holdout's
`thinned_keep` subset — the held-out genomes a CPM thinning would itself have kept, that is, those that do
not share a cluster with anything:

| held-out genomes scored | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---:|---:|---:|---:|
| the whole holdout | 0.6382 (n 1,393) | 0.6789 (n 1,472) | 0.6790 (n 1,507) | 0.7544 (n 1,092) |
| the cluster-disjoint subset | **0.544** (n 758) | **0.599** (n 807) | **0.559** (n 802) | **0.664** (n 540) |

*Both rows use the thinned PsA training set; only the set of held-out genomes differs.*

The full ladder, for ciprofloxacin: a nearest-neighbour lookup scores **0.702** on the unthinned training
set; **0.638** once the training set is thinned at k 6; **0.544** if the held-out genome is itself
cluster-disjoint; and **0.487** if it has to reach across a lineage. The shortcut is removed one constraint
at a time, and only the last two take it to chance.

---

## 8. Appendix — sketchlib against Bacformer frozen means: total, core, accessory

Eight measures from `engine.splits.nearest_neighbour_call_concordance`, unchanged, on the PsA rows of the
**all-samples** random-holdout tables — the same genomes as everything above. For each held-out genome,
does its nearest training genome share its call? `psa_sampling_bias/appendix_concordance_random.csv`.

| | distance measure | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---|---:|---:|---:|---:|
| **a** | sketchlib **total** (core+accessory) | 0.716 | **0.738** | **0.749** | **0.835** |
| b | sketchlib accessory | 0.718 | 0.728 | 0.741 | 0.824 |
| c | sketchlib **core** | 0.644 | 0.611 | 0.644 | 0.717 |
| d | Bacformer mean, all genes | 0.714 | 0.704 | 0.721 | 0.816 |
| e | Bacformer accessory (≤ 99 % penetrance) | **0.734** | 0.719 | 0.740 | 0.821 |
| f | Bacformer core (> 99 %) | 0.729 | 0.715 | 0.716 | 0.807 |
| g | Bacformer accessory (< 95 %) | 0.724 | 0.736 | 0.739 | 0.821 |
| h | Bacformer core (≥ 95 %) | **0.734** | 0.711 | 0.723 | 0.813 |
| | *chance* | 0.531 | 0.501 | 0.509 | 0.545 |

*Call concordance, not AUROC: the share of held-out genomes whose nearest training genome has the same
R/S call. The letters are the concordance module's own names for these eight measures, kept only so the
rows can be matched to `PROJECT_STATE.md` §3.11; nothing below refers to them.*

Within each drug all eight measures share the same number of held-out genomes (1,393 / 1,472 / 1,507 /
1,092), the same training-set size, and the same prevalence, and no genome was dropped for want of a sketch
or a mean — the invariant the comparison needs.

**Three readings.**

1. **For the sketch, the core/accessory split matters enormously.** Core alone loses 0.07–0.13 of
   concordance against total. The reason is resolution, not biology: **50.5–53.2 % of held-out genomes have
   a *tied* nearest training genome under core distance**, with a mean tie set of 9.4–12.8 and a largest of
   229–356. Core distance in a cohort this clonal cannot separate half the holdout from hundreds of
   training genomes at once. Under core+accessory the tie rate is 0.9 % or less — 0 for tobramycin — and
   the mean tie set is 1.04.

2. **For Bacformer genome means, the core/accessory split barely matters.** The five Bacformer measures
   span 0.704–0.734 for ciprofloxacin and 0.704–0.736 for ceftazidime — about 0.02–0.03 — and the ordering
   is not even stable (accessory beats core at the 99 % cut for meropenem, core edges it at the 95 % cut for
   ciprofloxacin). The Bacformer means have **no ties at all**: a mean over thousands of 960-dim embeddings
   is a continuous vector, and averaging appears to wash out the core/accessory distinction the k-mer sketch
   preserves.

3. **The best Bacformer measure is within 0.014 of the best sketchlib measure in every drug** — 0.736
   against 0.738 (ceftazidime), 0.740 against 0.749 (meropenem), 0.821 against 0.835 (tobramycin) — and for
   ciprofloxacin it is *ahead*, 0.734 against 0.718. The frozen means are a competitive genome-distance
   measure on this task; they are not the reason the sketch is used for thinning. (The sketch is.)

**The cross-lineage contrast.** The same eight measures on the **ST-disjoint** meropenem holdout, where 0 of
1,600 held-out genomes share an ST with a training genome (`psa_genome_neighbours/concordance_meropenem.csv`,
`PROJECT_STATE.md` §3.11): sketchlib total **0.683** against this random holdout's **0.749**, sketchlib core
0.556 against 0.644, Bacformer all genes 0.588 against 0.721. The two holdouts differ in exactly one thing
— whether a near-relative may sit in the training set — and that difference is worth 0.07–0.13 of
concordance. It is the §7 result seen from the other side.

---

## 9. Verification

Before any number above was written down, a verifier recomputed the ciprofloxacin headline figures on
Codon from the raw `.npz` and the raw split table, with fresh code written from the definitions, **without
the reported values, without this document, and without reading either module under test**.

| quantity | this document | independent recompute |
|---|---|---|
| nearest-neighbour AUROC, before thinning | 0.7022 | **0.702249** |
| mean nearest distance | 0.0846 | **0.084621** |
| share of holdout with a tie | 0.0093 | **0.009332** (13 of 1,393) |
| lineage-label AUROC, before thinning | 0.7330 | **0.732965** (U = 330,349 / 450,702) |
| held-out genomes of a lineage absent from the training set | 130 | **130** |
| untyped held-out genomes | 57 | **57** |
| typed lineages in the training set | 772 | **772** |
| held-out genomes / prevalence | 1,393 / 0.633 | **1,393 / 0.633166** |
| ST 235 training genomes: n / resistant | 367 / 94.3 %R | **367 / 346** |

The lineage-label figure was computed by the Mann-Whitney rank identity rather than any library call, and
then cross-checked against `scipy.stats.mannwhitneyu`. The nearest-neighbour figure was computed by
condensed-index arithmetic and then recomputed a second, structurally different way with
`scipy.spatial.distance.squareform` — identical in every digit. Two separately written code paths also agree
on the lineage counts: this document's `split_composition` and `lookup_baselines` give the same 772 / 722 /
746 / 661 before thinning and 598 / 563 / 559 / 478 after.

Two caveats the verifier raised, both worth keeping:

- **The row-selection rules were never exercised by this table.** `cross_species_psaonly_v2`'s
  ciprofloxacin table has no fractional labels, no duplicate `Sample`, and no non-PsA rows, so dropping
  ambiguous labels, de-duplicating and filtering by species each removed zero rows. Agreement on this drug
  is therefore not evidence that two implementations agree on a table where those rules bite.
- **Ten of the 1,393 held-out ciprofloxacin genomes sit at sketch distance exactly 0** from a training
  genome. The sketch cannot tell them apart from it at all.

Also checked: within each drug all eight appendix measures share the same number of held-out genomes,
training-set size and prevalence (§8); and the species-only AUROCs of §4 reproduce `PROJECT_STATE.md`
§3.11's recorded values to the third decimal in all ten training sets where §3.11 has one.

---

## 10. What this says, what it does not, and what I would like direction on

### What the numbers support

**The two sampling steps do two different jobs and neither substitutes for the other.** Balancing takes the
species shortcut from as high as 0.869 down to 0.586 and leaves PsA untouched; thinning takes the near-clone
shortcut down by 0.056–0.064 and leaves the species shortcut alone. A training system that did only one of
them would still be carrying the other.

**Thinning's mechanism is distance, and it is measurable.** +26 % on the mean distance to the nearest
training genome, in every drug, and the lookup's AUROC falls with it.

**What is left is lineage.** All three of these survive every tier:

- A bare `st_key` predicts the PsA holdout at 0.711–0.816 — as well as, or better than, the whole sketch.
- 32 % of the genomes in PsA lineages of ten or more are in a lineage that is ≥90 %R or ≤10 %R, and
  thinning leaves that at 29 %. ST 621 is 100 %R before and after.
- 83–85 % of held-out genomes still find their nearest training genome inside their own lineage after
  thinning.

### Hypotheses, offered as hypotheses

1. **The lineage signal may be largely real rather than a sampling artifact.** ST 235, ST 111 and ST 175
   are globally disseminated high-risk clones that genuinely carry fixed resistance determinants, so a
   lineage label is partly a determinant label. If so, a lineage-label AUROC of 0.77 is not purely a
   shortcut to be removed — it is a ceiling that any honest model has to beat *within* lineages, which is
   what the same-lineage row of §7 (0.670–0.836) is measuring. **Testing this is a question about
   determinants, not about sampling**, and I have not touched it.

2. **The lineage label falling by 0.027–0.055 under thinning is probably estimation noise, not bias
   removal.** §3.2 shows lineage composition barely moved, and the single-call share rose for two drugs;
   meanwhile the number of held-out genomes whose lineage the training set has never seen rises from 130 to
   182 (ciprofloxacin), each falling back to the base rate. The predictor is getting noisier, not fairer. If
   that reading is right, the lineage-label fall in §6 should not be quoted as bias removal.

3. **Cross-lineage AUROC below 0.5 after thinning may be anti-correlation, not noise.** Four drugs, all
   below chance (0.432–0.487), each on 219–233 genomes. If a held-out genome has to reach outside its own
   lineage, the training genome it reaches may systematically be the *wrong* kind — a sister lineage with
   the opposite phenotype. That would be a real statement about PsA population structure, and it is the one
   result here I would most want a second pair of eyes on. **I have not tested whether any of the four
   departures from 0.5 is significant** — that would be an extra test, and I would rather you decided
   whether it is worth running than have me decide for you.

4. **Meropenem's 0.869 suggests the balancing rule should be checked per drug, not set once.** The band is
   one rule applied to every drug, and for meropenem it has to delete 99.5 % of the training *Salmonella*
   to satisfy it. Whether that is the right trade against 50,980 lost training rows is a judgement about
   what the model is for, not something these numbers settle.

### What I would like you to decide

- **Which of §§3–8 carries the argument**, so the condensed report and the slide artefacts are built from
  the right three or four numbers rather than all of them.
- **Whether hypothesis 3 is worth pursuing** — and if so, whether as a question about population structure
  or about determinants.
- **Whether the lineage-label baseline should be reported as a shortcut to remove or as a ceiling to
  beat.** The framing changes what the whole document is arguing, and it is your call, not mine.
- **Whether the PsA + *Acinetobacter* balanced numbers should stay.** They are from scratch tables that
  were never independently verified; everything they contribute is already carried by the three-orders
  cohort.

### Known limits of what is here

- **Each species unit's sketch is scaled by its own maxima**, so for *Acinetobacter* and the
  Enterobacterales "core+accessory" is in effect accessory distance. It does not touch the PsA-only lookups
  above, but the thinning that produced the thinned tier rests on it.
- **The PsA + *Acinetobacter* balanced tables are in scratch**, never written to the processed tree and
  never independently verified.
- **A within-PsA lookup cannot see the species dimension at all** (§2). The species shortcut is measured
  by the species-only AUROC of §4 and by nothing else here.
- **γ is 0.70**, read from the thinned lists' own filenames, not 0.80. γ was separately shown inert between
  0.80, 0.85 and 0.90 (§3.11), so this is a correction to the record rather than to the result.
