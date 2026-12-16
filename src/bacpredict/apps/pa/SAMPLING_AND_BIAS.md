# PsA sampling tiers: what each one removes, and what it leaves

Three sampling tiers now exist for the four attribution drugs — ciprofloxacin, ceftazidime, meropenem,
tobramycin — across three cohorts. This measures what the sampling did. Nothing here builds a cohort or
trains a model: every table it reads was already on disk, and every number names the artifact it came from.

The question is how much of a training set's apparent predictability is available without biology at all.
Three shortcuts are measured on the same held-out genomes a model is scored on:

| shortcut | what a predictor is allowed to see |
|---|---|
| **species** | the genome's species, and nothing else |
| **sequence type (ST)** | the genome's `st_key` — its MLST sequence type — and nothing else |
| **near-clone** | the genome's whole sketch, used only to copy the nearest training genome's call (§4) |

> **Per the standing rule, this gathers and hypothesises; it does not conclude.** The last section is
> hypotheses and an explicit ask for direction. No downstream experiment is planned off these numbers.

**How it is ordered.** The PsA-only work comes first, because that is where the bias that matters sits.
Part 1 defines the tiers and cohorts both halves rely on. **Part 2 is PsA alone**: what each ST is made of and
what thinning does to it, then what a nearest-neighbour or ST-label lookup can still do, then what is left.
Part 3 turns to the other species: balancing, and the species shortcut. **The thinning of the species other than
PsA has not been assessed yet; it follows Part 2.** The appendix, the verification and the closing hypotheses
come last.

**Where each requested analysis is.** This is the only place the original numbering appears; everything
after it is named rather than numbered.

| the analysis as asked for | section |
|---|---|
| R/S rates within PsA ST, and how thinning changes them | §3 |
| R/S rates within species, and how balancing then thinning change them | §7 |
| nearest-neighbour AUROC per tier; ST-label AUROC; AUROC after shuffling labels within ST | §4 |
| how the nearest-neighbour AUROC changes after that selection | §5 |
| what residual effects remain within PsA STs | §6 |
| appendix: sketchlib against Bacformer frozen means — total, core, accessory | §9 |

Artifacts, all under `$AMR/processed/`:

| what | where |
|---|---|
| composition tables | `psa_sampling_bias/composition/{by_species,by_st,st_summary,tier_deltas}.csv` |
| the figures of §3 | `src/bacpredict/visualisations/pa/sampling_and_bias/` — two PNGs, and `st_size_vs_resistance_points.csv`, the points drawn |
| species-only AUROC | `psa_sampling_bias/species_only_auroc.csv` |
| lookup baselines | `psa_sampling_bias/lookups/all_lookup_summary.csv`, `*_shuffle_draws.csv` |
| appendix | `psa_sampling_bias/appendix_concordance_random.csv`, `psa_genome_neighbours/concordance_random_<drug>.csv` |
| the sketch | `psa_genome_neighbours/sketchlib/sketchlib_dists.npz` — 9,017 genomes, 40,648,636 pairs, core max 0.0277, accessory max 0.422 |

Code: `engine/splits/split_composition.py`, `engine/splits/lookup_baselines.py`, `apps/pa/plot_st_size_vs_resistance.py` (the figures of §3), driver
`apps/pa/scripts/run_psa_sampling_bias.sh`. Jobs `57147706–09` (appendix) and `57154712` (lookups), 8 cores
/ 32 G / 1 h each, each finishing in under 80 s.

---

# Part 1 — The tiers and cohorts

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
6-nearest graph on the species' own sketchlib core+accessory distance (defined in §4), every discordant-call
edge pruned, unweighted CPM at **γ 0.70**, one medoid kept per cluster. Applied to **train and validate**;
holdout and `holdout_st` keep every row and carry a `thinned_keep` flag instead, so a thinned model is scored
on exactly the genomes its unthinned comparator was.

⚠ **The clusters were drawn over every split, the holdout included.** Which training genome survives a cluster
therefore depends in part on the held-out genomes that fell in it, and on their calls — the constraint that
forbids an edge between two different calls used the holdout's calls too. That cost was accepted with the
design (`apply_thinning_to_split_tables`'s own docstring; `PROJECT_STATE.md` §3.11). It is a property of how
the thinned training set was **built**. It is not a property of the lookups of §4, which search the training
genomes and nothing else (§10).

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

**The consequence, which shapes everything in §4.** Sketches are built per species unit — there is no
PsA↔*Salmonella* distance anywhere — so a nearest-neighbour lookup for a held-out PsA genome can only reach
PsA training genomes. Combined with the two facts above, **the PsA training set takes only two forms across
all nine training sets**: before thinning and after it. The nearest-neighbour baseline therefore yields
**two numbers per drug, not nine**, and they came back identical to four decimal places between the PsA-only
and three-orders cohorts. That is a finding about what the sampling can and cannot reach, not a limitation
of the measurement: *the species dimension is invisible to a within-PsA lookup, and is carried entirely by
the species-only AUROC of §8.*

Also recorded, per split: PsA genomes the MLST scheme could not type (`st_key` ending `:-`) — 229 of 4,522
ciprofloxacin training genomes (5.1 %) and 57 of 1,393 held out (4.1 %). They are never pooled into an
ST and never shuffled as one. The scatter of §3 does not draw them, and each of its panels says how many it leaves out.

---

# Part 2 — Within PsA: the STs, and what thinning does to them

Everything in this part concerns *P. aeruginosa* alone. Balancing acts per species and PsA is the species it is
measured against, so it changes no PsA genome (§2): the one sampling step that changes PsA is thinning. This
part therefore compares **before thinning** (all samples, which is also the balanced tier) with **after
thinning** (balanced + thinned), on the PsA-only cohort.

## 3. Within PsA ST: what the training set is made of, and what thinning does to it

Each **blue point is one ST** holding more than 10 PsA training genomes that carry a 0/1 label: its x is how
many genomes, its y is the percentage of them that are resistant. **Every other ST is pooled into a single
orange point** — x is the genomes of all those STs together, y is their pooled resistance rate — so no training
genome falls out of the picture because its ST is small. Genomes the MLST scheme could not type are not an ST
and are not drawn; each panel says how many it leaves out. The dashed line is the resistance rate of the whole
PsA training set, untyped genomes included. The three largest STs of each panel are named. The threshold is
applied within each figure, so the STs drawn in Figure 2 are those still above 10 genomes *after* thinning.

The balanced tier is omitted, because for PsA it is the all-samples tier exactly (§2): Figure 1 is both.
Source: `psa_sampling_bias/composition/by_st.csv`, PsA-only cohort, train split, md5 `2f226f8400b36cdcee7d9c468fa51440`;
drawn by `apps/pa/plot_st_size_vs_resistance.py`; the points drawn are in
`src/bacpredict/visualisations/pa/sampling_and_bias/st_size_vs_resistance_points.csv`.

**Figure 1 — before thinning (all samples, which is also the balanced tier).**

![PsA training set before thinning: ST size against resistance, one panel per drug](../../visualisations/pa/sampling_and_bias/st_size_vs_resistance_1_before_thinning.png)

**Figure 2 — after thinning (balanced + thinned, k 6).**

![PsA training set after thinning: ST size against resistance, one panel per drug](../../visualisations/pa/sampling_and_bias/st_size_vs_resistance_2_after_thinning.png)

What the two figures contain, in numbers:

| drug | training set | STs above 10 (genomes) | %R of those | other STs (genomes) | %R of those | %R of the whole set |
|---|---|---|---:|---|---:|---:|
| ciprofloxacin | before thinning | 63 (2,854) | 67.8 | 709 (1,439) | 49.9 | 61.8 |
| ciprofloxacin | after thinning | 39 (1,385) | 68.1 | 559 (901) | 49.6 | 60.9 |
| ceftazidime | before thinning | 61 (3,069) | 53.8 | 661 (1,373) | 37.7 | 48.4 |
| ceftazidime | after thinning | 41 (1,603) | 54.6 | 522 (841) | 41.1 | 49.9 |
| meropenem | before thinning | 64 (3,210) | 49.5 | 682 (1,398) | 30.2 | 43.5 |
| meropenem | after thinning | 40 (1,644) | 49.6 | 519 (849) | 34.9 | 44.5 |
| tobramycin | before thinning | 51 (2,140) | 44.8 | 610 (1,240) | 18.0 | 35.0 |
| tobramycin | after thinning | 28 (959) | 48.2 | 450 (731) | 25.9 | 38.8 |

*Scoreable PsA training genomes with a typed ST. "Other STs" are all typed STs of 10 genomes or fewer, pooled. The
whole set includes untyped genomes, so it is the rate the dashed line shows.*

**Four readings, none of them a test.**

**The resistance sits in the large STs.** In every panel of both figures the orange point is below the dashed
line, and the STs above 10 genomes taken together are above it (table). The pooled small STs are the susceptible
end of the training set: before thinning they are 49.9 %R against 61.8 for ciprofloxacin, 18.0 against 35.0 for
tobramycin.

**Thinning moves the points left, and hardly moves them up or down.** The STs still above 10 genomes after
thinning are all STs that were above 10 before it; the table compares those, ST by ST.

| drug | STs above 10 before thinning | still above 10 after | median size after ÷ before | median absolute change in an ST's %R (points) | largest absolute change (points) |
|---|---:|---:|---:|---:|---:|
| ciprofloxacin | 63 | 39 | 0.55 | 3.0 | 18.3 |
| ceftazidime | 61 | 41 | 0.58 | 3.5 | 16.2 |
| meropenem | 64 | 40 | 0.59 | 3.6 | 16.0 |
| tobramycin | 51 | 28 | 0.54 | 2.6 | 22.7 |

*Computed from the points of the two figures. The STs that drop to 10 genomes or fewer are pooled into the orange
point, so that point's genome count and %R are not comparable between the figures ST for ST.*

A typical ST keeps a little over half its genomes and its resistance rate moves by about three points. Two
ciprofloxacin examples: ST 621 holds **173 training genomes, every one resistant; after thinning it holds
87, and every one is still resistant.** ST 235 goes from 367 to 183 genomes and from 94.3 to 91.3 %R.
Nothing in balancing or in k 6 thinning is constrained within an ST, so neither is aimed at an ST's rate; the
table shows what each did to it.

**The large STs are the part of each panel that means something, and they are far apart.** An ST of 100 or more
genomes is big enough that its position is not mostly chance. Before thinning, those STs span: ciprofloxacin 8 STs, 46–100 %R; ceftazidime 9 STs, 28–89 %R; meropenem 10 STs, 17–95 %R; tobramycin 5 STs, 15–98 %R.

**The spread at the left of each panel is partly chance.** An ST of 11 genomes whose true rate were the whole set's
61 % would be drawn anywhere within about ±30 points of it in 95 % of draws; one of 100 genomes, within about ±10.
That is arithmetic about small samples, not a result: it says the cloud of points at the left cannot be read ST by
ST, and the same applies to thinning's changes to them in the second table, which tend to be larger for the
smaller STs.

---

## 4. The three lookup baselines on the PsA holdout

All three are fitted on the training set and scored on the **same** PsA holdout, with
`engine.finetune.metrics.compute_full_metrics` — the function that wrote every model number in this repo.
`psa_sampling_bias/lookups/all_lookup_summary.csv`.

- **Nearest neighbour** (`nn` in the artifact) — a held-out genome scores the share of its nearest training
  genomes that are resistant, under sketchlib core+accessory (each axis ÷ its cohort maximum, Euclidean).
  Every genome tied for nearest votes (`TIE_ATOL` 1e-9), so the score is a share in [0, 1]. Which genomes
  are searched, and how the distance is built, is set out under *How the nearest-neighbour lookup is run*
  below.
- **ST label** (`st`) — a held-out genome scores the resistance rate of its `st_key` among training
  genomes. No sequence at all. An unseen ST, or an untyped genome, scores the overall training rate.
- **The shuffled counterparts of both** (`nn_shuffled`, `st_shuffled`) — 200 permutations of `ast_label`
  within each `st_key`, over training and held-out genomes pooled, seed 0. Untyped genomes keep their own
  labels. Each ST's pooled R count is asserted unchanged on every draw.

Throughout §§3–6, **before thinning** and **after thinning** name the two forms the PsA training set takes.
Balancing removes no PsA genome (§2), so *before thinning* is both the all-samples and the balanced tier,
and *after thinning* is balanced + thinned.

### How the nearest-neighbour lookup is run

**It is a lookup from the held-out genomes into the training set. There are no folds, and no genome is
compared with another genome of its own split.** Each drug has one fixed split table (`<drug>_split.csv`,
read through `load_splits`, the repo's one reader of a holdout). The lookup uses two of its three splits:

| role | which genomes | ciprofloxacin, before thinning | ciprofloxacin, after thinning |
|---|---|---:|---:|
| **query** — the genome being predicted | every PsA genome in the **holdout** split | 1,393 | 1,393 |
| **reference** — the genomes searched | every PsA genome in the **train** split | 4,522 | 2,429 |
| not used | the validate split | — | — |

*The other three drugs have the same structure; their holdout sizes are in the first row of the table below.
Every one of these genomes has a sketch (§2), so none is dropped — `n_train_dropped` and `n_holdout_dropped`
are 0 in every row of `psa_sampling_bias/lookups/all_lookup_summary.csv`.*

The search runs **from holdout to train**. A held-out genome is not compared with another held-out genome,
and this lookup does not compare training genomes with each other. The thinning of §1 does — its 6-nearest
graph is built among the training and validate genomes, on **the same distance as below** — but that is how
the training set was made, not how it is scored. The holdout is the same 1,393 genomes before and after
thinning; only the set that is searched changes.

**The distance is sketchlib, with core and accessory distance combined.**

1. **Sketch.** Each PsA assembly is sketched with pp-sketchlib at k-mer lengths 15, 19, 23, 27 and 31, sketch
   size 100,000 (PopPUNK's default is 10,000), random matches corrected. One sketch covers all 9,017 PsA
   genomes, so every drug and every tier reads the same distances.
2. **Core and accessory, for each pair.** As in PopPUNK (Lees et al. 2019), the log of the Jaccard index
   between two sketches is fitted against k. The slope — how fast matching k-mers are lost as k grows — gives
   the **core distance**, 1 − exp(slope), divergence within sequence the two genomes share. The intercept
   gives the **accessory distance**, 1 − exp(intercept), sequence one has and the other lacks. Over the
   40,648,636 pairs, core reaches at most 0.0277 and accessory at most 0.422. (No pair took the fall-back
   value of 1 for a failed fit: either maximum would then be 1.)
3. **Combined.** Each axis is divided by its own largest value over all pairs of the sketch, and the two are
   joined as a straight-line distance:

   `d = √( (core ÷ 0.0277)² + (accessory ÷ 0.422)² )`

   Without the division the accessory axis would swamp the core, whose largest value is about fifteen times
   smaller. This is PopPUNK's scaling, and the "sketchlib total" measure of §9. The distances quoted in §5
   (a mean nearest distance of 0.0846 for ciprofloxacin before thinning) are on this scale.

   The divisors are fixed by the whole PsA sketch, not by one drug or one tier, so a distance means the same
   thing in every cell of every table here. Every lookup row of the artifact records `measure =
   core_accessory`; none uses core or accessory alone.

**The score.** For each held-out genome:

1. Compute its distance to every training genome — a 1,393 × 4,522 matrix for ciprofloxacin before thinning,
   1,393 × 2,429 after.
2. Take the smallest distance. Every training genome within 1e-9 of it is **tied nearest**, and every one of
   them votes. A tie needs several training genomes to be exactly as close, and with the combined distance it
   is rare: 13 of the 1,393 held-out ciprofloxacin genomes have one before thinning, and 8 after
   (`share_with_tie` in the same artifact).
3. The score is the **share of its tied-nearest training genomes that are resistant** — 0, 1, or a fraction
   when a tie set is split.
4. The AUROC is taken over those scores against the held-out genomes' true calls, by `compute_full_metrics`,
   the function that wrote every model number in this repo.

Nothing is fitted or tuned: it is the single nearest training genome (with its ties), not a vote among the k
nearest, with no distance weighting, and nothing is chosen using the holdout. Because the score is almost
always 0 or 1, the AUROC reads as a balanced accuracy (below).

**In the within-ST null**, the tied-nearest sets are computed once and kept. Each draw permutes the calls
within every ST over training and held-out genomes pooled, and the lookup is scored again: every genome keeps
its neighbours, and what changes is the call they carry.

**Where else the lookup appears.** §6 scores it on two subsets of the holdout — by whether the nearest
training genome is of the held-out genome's own ST, and on the `thinned_keep` subset. §9 runs the same lookup
under eight distances and reports concordance (how often the nearest training genome carries the same call)
in place of AUROC. The three cohorts give one lookup, because sketches are built per species (§2): the
training genomes a PsA genome can reach are PsA genomes in all of them.

### Nearest neighbour against the ST label

| | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---:|---:|---:|---:|
| held-out genomes | 1,393 | 1,472 | 1,507 | 1,092 |
| held-out prevalence | 0.633 | 0.463 | 0.428 | 0.350 |
| **nearest neighbour**, before thinning | **0.7022** | **0.7382** | **0.7409** | **0.8104** |
| **ST label**, before thinning | **0.7330** | 0.7109 | **0.7709** | **0.8155** |
| nearest neighbour, after thinning | 0.6382 | 0.6789 | 0.6790 | 0.7544 |
| ST label, after thinning | 0.6785 | 0.6729 | 0.7442 | 0.7823 |

*AUROC on the PsA holdout, which is the same set of genomes in every row.*

**The ST number alone predicts PsA resistance as well as the whole genome sketch does, and for three of the
four drugs better.** For meropenem a bare ST label scores 0.771 against the sketch's 0.741. Only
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
thinning) rising to 0.1067 after; ties are rare (0.9 % of held-out genomes, falling to 0.6 %); 772 STs
are present in the ciprofloxacin training set, 130 of the 1,393 held-out genomes are of an ST it has
never seen, and 57 are untyped — 187 of 1,393 (13 %) therefore score at the base rate and tie at 0.5 under
the ST-label baseline. After thinning that rises to 239 (17 %), which is part of why the ST label
falls.

### The within-ST null

| training set | | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---|---|---|---|---|
| before thinning | nearest neighbour, observed | 0.7022 | 0.7382 | 0.7409 | 0.8104 |
| | nearest neighbour, null: mean [2.5, 97.5] | 0.625 [0.604, 0.645] | 0.607 [0.587, 0.628] | 0.641 [0.618, 0.664] | 0.711 [0.687, 0.733] |
| | **margin** | **+0.078** | **+0.132** | **+0.100** | **+0.099** |
| | ST label, observed | 0.7330 | 0.7109 | 0.7709 | 0.8155 |
| | ST label, null: mean [2.5, 97.5] | 0.736 [0.718, 0.752] | 0.708 [0.693, 0.727] | 0.767 [0.750, 0.783] | 0.830 [0.812, 0.849] |
| after thinning | nearest neighbour, observed | 0.6382 | 0.6789 | 0.6790 | 0.7544 |
| | nearest neighbour, null: mean [2.5, 97.5] | 0.587 [0.563, 0.611] | 0.568 [0.546, 0.590] | 0.604 [0.580, 0.623] | 0.677 [0.651, 0.705] |
| | **margin** | **+0.051** | **+0.110** | **+0.075** | **+0.077** |

*The null is 200 permutations of the label within each ST, over training and held-out genomes pooled.
The margin is observed minus the null's mean.*

Two readings, and they are different findings.

**The observed nearest-neighbour AUROC sits outside its own null's 97.5th percentile in all eight cases.**
The sketch does carry information the ST label does not. That margin is what a genome's own sequence
buys.

**But most of what the lookup scores is which ST a genome belongs to.** Splitting the lift over chance, before thinning:

| drug | lift over 0.5 | of which ST (the null's lift) | of which within-ST |
|---|---:|---:|---:|
| ciprofloxacin | 0.202 | 0.125 (62 %) | 0.078 (38 %) |
| ceftazidime | 0.238 | 0.107 (45 %) | 0.132 (55 %) |
| meropenem | 0.241 | 0.141 (58 %) | 0.100 (42 %) |
| tobramycin | 0.310 | 0.211 (68 %) | 0.099 (32 %) |

*The nearest-neighbour lookup, before thinning, decomposed against its within-ST null.*

Ceftazidime is the one drug where the sequence carries most of the signal. Tobramycin is the worst:
two-thirds of what the nearest-neighbour lookup achieves is reproduced by shuffling labels within STs.

**The ST-label baseline comes back at its null, in every case** — observed 0.733 against a null mean of
0.736 for ciprofloxacin, 0.711 against 0.708 for ceftazidime, 0.771 against 0.767 for meropenem, 0.816
against 0.830 for tobramycin, each inside the null's interval. That is the right behaviour and it is worth
stating plainly: the ST-only predictor measures ST composition and nothing else, so destroying the
within-ST label structure leaves it where it was. It is a check on the null, not a result.

> **A correction worth recording.** This was first written as a hard gate — assert that the within-ST
> shuffle leaves the ST-label AUROC unchanged — and it fired on tobramycin (0.8155 observed, 0.8298
> shuffled). The claim was wrong, not the shuffle. A within-ST permutation fixes each ST's R count
> over training and held-out genomes **together**; the ST-label baseline reads an ST's rate off the
> training set alone and scores held-out genomes with it, and a permutation moves labels across exactly that
> boundary. The gate now asserts what the null actually claims — each ST's pooled R count unchanged, no
> untyped label moved — exactly, on every one of the 200 draws. The ST-label AUROC under the null is
> reported with its own interval.

---

## 5. What the thinning changed

| drug | nearest neighbour, before → after thinning | Δ | ST label, before → after | Δ |
|---|---|---:|---|---:|
| ciprofloxacin | 0.7022 → 0.6382 | **−0.064** | 0.7330 → 0.6785 | −0.055 |
| ceftazidime | 0.7382 → 0.6789 | **−0.059** | 0.7109 → 0.6729 | −0.038 |
| meropenem | 0.7409 → 0.6790 | **−0.062** | 0.7709 → 0.7442 | −0.027 |
| tobramycin | 0.8104 → 0.7544 | **−0.056** | 0.8155 → 0.7823 | −0.033 |

*AUROC on the PsA holdout, which is the same set of genomes in every row.*

**Thinning removes the near-clone shortcut.** The nearest-neighbour AUROC falls by 0.056–0.064 in every drug.
Balancing cannot move any number in this table, because it changes no PsA genome (§2); its effect is on the
species shortcut, in §8, where thinning's is at most 0.006.

The mechanism is visible directly: thinning raises the mean distance from a held-out genome to its nearest
training genome from 0.0846 to 0.1067 (ciprofloxacin), 0.0797 to 0.1018 (ceftazidime), 0.0764 to 0.0982
(meropenem), 0.0953 to 0.1197 (tobramycin) — +26, +28, +29 and +26 % respectively. It is pushing the
holdout's nearest neighbour away, and the lookup's AUROC follows.

**The ST-label baseline falls too, by 0.027–0.055 — but the STs of §3 sit at much the same resistance rates after
thinning as before.** A typical ST's rate moves by about three points (§3). Hypothesis in §11.

---

## 6. What remains inside PsA STs

Split the nearest-neighbour result by whether a held-out genome's nearest training genome is of **its own
ST**. Untyped held-out genomes are in neither row.

| training set | the nearest training genome is… | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---|---|---|---|---|
| before thinning | of the same ST | **0.724** (n 1,149) | **0.759** (n 1,259) | **0.764** (n 1,297) | **0.836** (n 895) |
| | of a different ST | 0.593 (n 187) | 0.537 (n 163) | **0.516** (n 165) | 0.541 (n 160) |
| after thinning | of the same ST | 0.670 (n 1,103) | 0.715 (n 1,193) | 0.703 (n 1,237) | 0.793 (n 836) |
| | of a different ST | **0.487** (n 233) | **0.432** (n 229) | **0.476** (n 225) | **0.472** (n 219) |

*AUROC within each subset of the PsA holdout; n is how many held-out genomes fall in it.*

**Across STs the sketch lookup predicts nothing.** 0.516–0.593 before thinning, and 0.432–0.487 — at
or below chance — after it. Every bit of the lookup's apparent skill comes from the 85–89 % of held-out genomes (79–85 % after thinning)
that find a training genome inside their own ST.

That share is what thinning fails to move: 86.0 % of held-out ciprofloxacin genomes have a same-ST
nearest training genome before thinning, and still 82.6 % after. Thinning pushes the nearest neighbour
further away in distance without pushing it out of the ST.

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
cluster-disjoint; and **0.487** if it has to reach across an ST. The shortcut is removed one constraint
at a time, and only the last two take it to chance.

---

# Part 3 — Across species: balancing and the species shortcut

Balancing acts per species, so this is where it is assessed. **It does what the rule says:** in each balanced
three-orders table below (ciprofloxacin and meropenem) each species' R/S odds lies inside the band around PsA's
— those at an edge are at it to within the rounding of the displayed %R.

**The thinning of the species other than PsA has not been assessed.** The balanced + thinned columns are
reported as they were built, with their counts and %R, but whether k 6 thinning leaves residual bias *within*
the other species — by ST or by cluster, the question Part 2 asks of PsA — is the next piece of work, after Part
2 has been read.

## 7. Within species: R/S rates at each tier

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

**Meropenem**, the same cohort and the same three tiers — the drug where the balanced band stratified selection does the most work, because the Enterobacterales are almost uniformly susceptible to it:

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

---

## 8. What each tier changed, measured as the species shortcut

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
and 0.869 is what the shortcut was worth before it. Across the four drugs, balancing lowers the three-orders
species shortcut by 0.095 (ciprofloxacin), 0.066 (ceftazidime), 0.282 (meropenem) and 0.022 (tobramycin).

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

**What this section does not assess.** It measures the species shortcut only. Whether k 6 thinning leaves residual
bias *within* the species other than PsA is not assessed here, and follows Part 2.

---

## 9. Appendix — sketchlib against Bacformer frozen means: total, core, accessory

Eight measures from `engine.splits.nearest_neighbour_call_concordance`, unchanged, on the PsA rows of the
**all-samples** random-holdout tables — the same genomes as everything above. For each held-out genome,
does its nearest training genome share its call? The search is the one set out in §4: holdout into train, the
sketchlib total being that section's distance. `psa_sampling_bias/appendix_concordance_random.csv`.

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

**The cross-ST contrast.** The same eight measures on the **ST-disjoint** meropenem holdout, where 0 of
1,600 held-out genomes share an ST with a training genome (`psa_genome_neighbours/concordance_meropenem.csv`,
`PROJECT_STATE.md` §3.11): sketchlib total **0.683** against this random holdout's **0.749**, sketchlib core
0.556 against 0.644, Bacformer all genes 0.588 against 0.721. The two holdouts differ in exactly one thing
— whether a near-relative may sit in the training set — and that difference is worth 0.07–0.13 of
concordance. It is the §6 result seen from the other side.

---

## 10. Verification

Before any number above was written down, a verifier recomputed the ciprofloxacin headline figures on
Codon from the raw `.npz` and the raw split table, with fresh code written from the definitions, **without
the reported values, without this document, and without reading either module under test**.

| quantity | this document | independent recompute |
|---|---|---|
| nearest-neighbour AUROC, before thinning | 0.7022 | **0.702249** |
| mean nearest distance | 0.0846 | **0.084621** |
| share of holdout with a tie | 0.0093 | **0.009332** (13 of 1,393) |
| ST-label AUROC, before thinning | 0.7330 | **0.732965** (U = 330,349 / 450,702) |
| held-out genomes of an ST absent from the training set | 130 | **130** |
| untyped held-out genomes | 57 | **57** |
| typed STs in the training set | 772 | **772** |
| held-out genomes / prevalence | 1,393 / 0.633 | **1,393 / 0.633166** |
| ST 235 training genomes: n / resistant | 367 / 94.3 %R | **367 / 346** |

The ST-label figure was computed by the Mann-Whitney rank identity rather than any library call, and
then cross-checked against `scipy.stats.mannwhitneyu`. The nearest-neighbour figure was computed by
condensed-index arithmetic and then recomputed a second, structurally different way with
`scipy.spatial.distance.squareform` — identical in every digit. Two separately written code paths also agree
on the ST counts: this document's `split_composition` and `lookup_baselines` give the same 772 / 722 /
746 / 661 before thinning and 598 / 563 / 559 / 478 after.

**Which genomes the lookup searches was itself checked, by recomputing it both ways.** The holdout is
deliberately left unthinned, so it holds near-clones of itself; the question is whether a held-out genome can
reach one of them instead of a training genome. Recomputed from the raw sketch and the raw ciprofloxacin
split tables, independently of both modules
(`hpc_work/sampling_bias/check_nn_reference_set.py`):

| what the held-out genome is allowed to search | before thinning | after thinning |
|---|---:|---:|
| **the training genomes only** — what §4 reports | **0.702249** | **0.638167** |
| the training and held-out genomes pooled, itself excluded | 0.719714 | 0.685561 |
| held-out genomes whose nearest would be another held-out genome, under that pooled search | 358 of 1,393 (25.7 %) | 540 of 1,393 (38.8 %) |

The reported figures are the first row, to six decimals; the second row is not what is reported anywhere here.
The distinction is not cosmetic. Were the holdout able to search itself, thinning would appear to cost
**−0.034** rather than −0.064 — because after thinning more than a third of held-out genomes would find their
nearest genome inside the holdout, where thinning removed nothing, rather than in the training set they are
meant to be scored against.

Two caveats the verifier raised, both worth keeping:

- **The row-selection rules were never exercised by this table.** `cross_species_psaonly_v2`'s
  ciprofloxacin table has no fractional labels, no duplicate `Sample`, and no non-PsA rows, so dropping
  ambiguous labels, de-duplicating and filtering by species each removed zero rows. Agreement on this drug
  is therefore not evidence that two implementations agree on a table where those rules bite.
- **Ten of the 1,393 held-out ciprofloxacin genomes sit at sketch distance exactly 0** from a training
  genome. The sketch cannot tell them apart from it at all.

Also checked: within each drug all eight appendix measures share the same number of held-out genomes,
training-set size and prevalence (§9); and the species-only AUROCs of §8 reproduce `PROJECT_STATE.md`
§3.11's recorded values to the third decimal in all ten training sets where §3.11 has one.

**The figures of §3 have only partly been independently recomputed.**

- *What has.* An earlier verifier recomputed the ciprofloxacin STs of more than 50 training genomes from the
  two raw ciprofloxacin split tables — `cross_species_psaonly_v2/splits/` and
  `thinned_random_holdout/psaonly/sketchlib_prune_k6/splits/` — with the values withheld and the derived
  composition artifacts off-limits, by two implementations (pandas and a separate awk pass) that agreed exactly.
  It matched all fifteen STs' genome counts and %R before and after thinning (15 STs holding 1,762 genomes before
  thinning), including ST 235's 367 genomes and 346 resistant. Those fifteen STs are points in the ciprofloxacin
  panel of each figure, and are the same rows of `by_st.csv`.
- *What has not.* The ciprofloxacin STs of 11 to 50 genomes, the pooled orange points, and all three other
  drugs. An independent recompute of all eight panels from the raw tables was started and **did not complete**;
  it is outstanding. The two derived columns of the second table of §3 (the size ratio and the change in %R) are
  arithmetic on the points and have not been recomputed either.
- *What stands behind them in the meantime.* `by_st.csv` agreed with that raw-table recompute for those fifteen
  STs, and its typed-ST counts were cross-checked by two separately written code paths (772 / 722 / 746 / 661
  before thinning, 598 / 563 / 559 / 478 after). The collation behind the figures — the strict "more than 10" threshold, the
  pooling of the rest, the exclusion of untyped genomes, and that no genome is lost or counted twice — is
  unit-tested (`tests/apps/pa/test_plot_st_size_vs_resistance.py`).

Two further facts from the earlier check still hold: `holdout` and `holdout_st` are row-identical between the
unthinned and thinned tables, so thinning touched only `train` and `validate`; and neither ciprofloxacin
table holds a duplicate `Sample`, a non-PsA row or a fractional label, so the scoreable filter removes nothing
on either (the same caveat as above).

---

## 11. What this says, what it does not, and what I would like direction on

### What the numbers support

**Within PsA, what is left is the ST.** Neither sampling step removes it:

- In Figures 1 and 2 the STs of PsA spread over most of the 0–100 %R axis before thinning, and still do after it. Thinning keeps a typical ST a little over half its genomes and moves its resistance rate by about
  three points (§3). ST 621 is 100 %R for ciprofloxacin before and after.
- A bare `st_key` predicts the PsA holdout at 0.711–0.816 — as well as, or better than, the whole sketch (§4).
- 85–89 % of held-out genomes find their nearest training genome inside their own ST before thinning, and
  79–85 % still do after it (§6).

**Thinning's mechanism is distance, and it is measurable.** +26 to +29 % on the mean distance to the nearest
training genome, depending on the drug, and the lookup's AUROC falls with it (§5).

**Across species, the two sampling steps do two different jobs and neither substitutes for the other.**
Balancing takes the species shortcut from as high as 0.869 down to 0.586 and leaves PsA untouched; thinning takes
the near-clone shortcut down by 0.056–0.064 and leaves the species shortcut alone (§8). A training system that
did only one of them would still be carrying the other.

### Hypotheses, offered as hypotheses

1. **The ST signal may be largely real rather than a sampling artifact.** ST 235, ST 111 and ST 175
   are globally disseminated high-risk clones that genuinely carry fixed resistance determinants, so an
   ST label is partly a determinant label. If so, an ST-label AUROC of 0.77 is not purely a
   shortcut to be removed — it is a ceiling that any honest model has to beat *within* STs, which is
   what the same-ST row of §6 (0.670–0.836) is measuring. **Testing this is a question about
   determinants, not about sampling**, and I have not touched it.

2. **The ST label falling by 0.027–0.055 under thinning is probably estimation noise, not bias
   removal.** §3 shows that an ST's resistance rate barely moves under thinning — a median of about three
   points — so what the label knows about an ST is much as it was; meanwhile the number of held-out
   genomes whose ST the training set has never seen rises from 130 to 182 (ciprofloxacin), each
   falling back to the base rate. The predictor is getting noisier, not fairer. If that reading is right,
   the ST-label fall in §5 should not be quoted as bias removal.

3. **Cross-ST AUROC below 0.5 after thinning may be anti-correlation, not noise.** Four drugs, all
   below chance (0.432–0.487), each on 219–233 genomes. If a held-out genome has to reach outside its own
   ST, the training genome it reaches may systematically be the *wrong* kind — a sister ST with
   the opposite phenotype. That would be a real statement about PsA population structure, and it is the one
   result here I would most want a second pair of eyes on. **I have not tested whether any of the four
   departures from 0.5 is significant** — that would be an extra test, and I would rather you decided
   whether it is worth running than have me decide for you.

4. **Meropenem's 0.869 suggests the balancing rule should be checked per drug, not set once.** The band is
   one rule applied to every drug, and for meropenem it has to delete 99.5 % of the training *Salmonella*
   to satisfy it. Whether that is the right trade against 50,980 lost training rows is a judgement about
   what the model is for, not something these numbers settle.

### What I would like you to decide

- **Which of §§3–9 carries the argument**, so the condensed report and the slide artefacts are built from
  the right three or four numbers rather than all of them.
- **Whether hypothesis 3 is worth pursuing** — and if so, whether as a question about population structure
  or about determinants.
- **Whether the ST-label baseline should be reported as a shortcut to remove or as a ceiling to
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
  by the species-only AUROC of §8 and by nothing else here.
- **The thinning that built the thinned tier clustered every split together**, so the held-out genomes and
  their calls influenced which training genomes were dropped (§1). Accepted with the design, and separate from
  the lookups, which search training genomes only (§10).
- **The thinning of the species other than PsA has not been assessed** — Part 3 reports their balanced + thinned
  columns as built, and says nothing about residual bias within them.
- **The ST scatter of §3 is only partly independently recomputed** (§10), and its threshold of 10 genomes is a
  choice: it decides which STs are drawn alone and which are pooled into the orange point.
- **γ is 0.70**, read from the thinned lists' own filenames, not 0.80. γ was separately shown inert between
  0.80, 0.85 and 0.90 (§3.11), so this is a correction to the record rather than to the result.
