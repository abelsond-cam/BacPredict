# PsA sampling tiers: what each one removes, and what it leaves

Three sampling tiers now exist for the four attribution drugs — ciprofloxacin, ceftazidime, meropenem,
tobramycin — across three cohorts. This measures what the sampling did. Nothing here builds a cohort or
trains a model: every table it reads was already on disk, and every number names the artifact it came from.

The question is how much of a training set's apparent predictability is available without biology at all.
Three shortcuts are measured, the first two on the same held-out genomes a model is scored on:

| shortcut | what a predictor is allowed to see | where |
|---|---|---|
| **near-clone** | the genome's whole sketch, used only to copy the nearest training genome's call | §5 |
| **sequence type (ST)** | the genome's `st_key` — its MLST sequence type — and nothing else | §5 |
| **species** | the genome's species, and nothing else | §9 |

> **Per the standing rule, this gathers and hypothesises; it does not conclude.** The last section is
> hypotheses and an explicit ask for direction. No downstream experiment is planned off these numbers.

## What it shows, in three numbers

**One — k 6 thinning does its job.** Judged on a test set thinned on the same clusters, a nearest-neighbour
lookup into the thinned training set scores **0.544–0.664**, a little above chance; across STs it is at or
below chance, 0.415–0.449. Very little near-clone signal is left (§5, §7).

**Two — an ST bias remains, and thinning reduces its severity.** A bare ST number still scores **0.607–0.716**,
because sequence types genuinely differ in how resistant they are and nothing in the thinning is aimed at that.
But the differences narrow: each ST's rate is pulled **8–15 % of the way** towards an even split, and the
share of genomes sitting in an ST that is at least 90:10 one way falls by about a third — 36.3 % → 25.4 % for
ciprofloxacin, 30.0 % → 25.2 % for tobramycin. Against the right comparison — a random subsample of the same
per-ST sizes, since thinning keeps the same number of genomes and differs only in *choosing* them — thinning
leaves **0.85–0.92** of the spread of ST rates and **0.67–0.84** of the extreme mass (§4, Figure 3).

**Three — the models are doing far more work than either shortcut.** Scored on exactly the same held-out
genomes, the k 6 fine-tunes read **0.759–0.881** AUROC:

| drug | nearest neighbour | ST label | **k 6 model, binary** | k 6 model, MIC interval | model − ST label |
|---|---:|---:|---:|---:|---:|
| ciprofloxacin | 0.544 | 0.607 | **0.800** | 0.804 | **+0.193** |
| ceftazidime | 0.599 | 0.620 | **0.759** | 0.751 | **+0.139** |
| meropenem | 0.559 | 0.674 | **0.832** | 0.827 | **+0.158** |
| tobramycin | 0.664 | 0.716 | **0.881** | 0.887 | **+0.164** |

*AUROC on the thinned test set — the same 758 / 807 / 802 / 540 genomes, one per cluster, in every column, with
the same labels. Lookups from `psa_sampling_bias/lookups/all_lookup_summary.csv`; models from
`thinned_random_holdout/psaonly/readout_{binary,censored_interval}.csv`, the rows with `model = k6` and
`scored_on = k6` (`PROJECT_STATE.md` §3.11). Set out in full in §6.*

**A model trained on the thinned set clears the best shortcut by 0.14–0.19 of AUROC.** That is the case for
the sampling system: what the thinning takes away is the part a lookup could have exploited, and what the model
keeps is most of its score.

**How it is ordered.** Part 1 defines the tiers and cohorts. **Part 2 is PsA alone**, because that is where
the bias that matters sits. Part 3 turns to the other species: balancing, and the species shortcut. **The
thinning of the species other than PsA has not been assessed yet.**

| the analysis as asked for | section |
|---|---|
| which genomes are compared, and why the test set has to be thinned too | §3 |
| R/S rates within PsA ST, and how thinning changes them | §4 |
| nearest-neighbour AUROC per tier, and ST-label AUROC | §5 |
| how the nearest-neighbour AUROC changes after that selection | §6 |
| what the k 6 models score on the same genomes | §6 |
| what residual effects remain within PsA STs | §7 |
| R/S rates within species, and how balancing then thinning change them | §8–§9 |
| appendix: sketchlib against Bacformer frozen means — total, core, accessory | §10 |

Artifacts, all under `$AMR/processed/`:

| what | where |
|---|---|
| composition tables | `psa_sampling_bias/composition/{by_species,by_st,st_summary,tier_deltas}.csv` |
| the figures of §4 | `src/bacpredict/visualisations/pa/sampling_and_bias/` — three PNGs, `st_size_vs_resistance_points.csv` and `st_resistance_change_points.csv` (the points drawn), and `st_resistance_change_null.csv` (Figure 3's subsample null) |
| the k 6 models | `thinned_random_holdout/psaonly/readout_{binary,censored_interval}.csv` — not produced here; read for §6 |
| species-only AUROC | `psa_sampling_bias/species_only_auroc.csv` |
| lookup baselines | `psa_sampling_bias/lookups/all_lookup_summary.csv` |
| appendix | `psa_sampling_bias/appendix_concordance_random.csv`, `psa_genome_neighbours/concordance_random_<drug>.csv` |
| the sketch | `psa_genome_neighbours/sketchlib/sketchlib_dists.npz` — 9,017 genomes, 40,648,636 pairs, core max 0.0277, accessory max 0.422 |

Code: `engine/splits/split_composition.py`, `engine/splits/lookup_baselines.py`,
`apps/pa/plot_st_size_vs_resistance.py` and `apps/pa/plot_st_resistance_change.py`, driver
`apps/pa/scripts/run_psa_sampling_bias.sh`. Jobs `57147706–09` (appendix) and `57789784` (lookups), 8 cores /
32 G / 1 h each.

---

# Part 1 — The tiers and cohorts

## 1. The three tiers, and the three cohorts

Two things vary, and they vary independently. **A tier is how a training set was sampled. A cohort is
which species it contains.** Nine training sets exist: three tiers built on each of three cohorts.

**All samples.** The cohort as assembled, with a random holdout and validate.

**Balanced** — balanced at species level, so no species' R/S odds sit more than a factor of two from PsA's.
`balance_species_to_reference_rate --odds-band 2`, seed 0, PsA the reference. With PsA's resistance odds `o`
for a split, a species is left alone while its own odds lie in `[o/2, o·2]`; one outside is thinned **at
random, from the class it holds in excess, only as far as the nearer edge** — never all the way to `o`. The
reference is never thinned. Rounded inwards.

**Balanced + thinned** — then one genome per cluster, at k 6. A mutual 6-nearest graph on the species' own
sketchlib core+accessory distance (defined in §5), every discordant-call edge pruned, unweighted CPM at
**γ 0.70**, one medoid kept per cluster. Applied to **train and validate**; holdout and `holdout_st` keep
every row and carry a `thinned_keep` flag instead, so a thinned model is scored on exactly the genomes its
unthinned comparator was.

⚠ **The clusters were drawn over every split, the holdout included.** Which training genome survives a cluster
therefore depends in part on the held-out genomes that fell in it, and on their calls — the constraint that
forbids an edge between two different calls used the holdout's calls too. That cost was accepted with the
design (`apply_thinning_to_split_tables`'s own docstring; `PROJECT_STATE.md` §3.11). It is a property of how
the thinned training set was **built**, not of the lookups below, which search training genomes and nothing
else (§11).

| cohort | all samples | balanced | balanced + thinned |
|---|---|---|---|
| **PsA only** — *P. aeruginosa* alone | `cross_species_psaonly_v2/splits` | — one species, nothing to balance | `thinned_random_holdout/psaonly/sketchlib_prune_k6/splits` |
| **PsA + *Acinetobacter*** | `pseudomonadales_random_holdout/splits` | `$HPC_WORK/armii_odds_band2/unthinned` ⚠ | `thinned_random_holdout/pseudomonadales/sketchlib_prune_k6/splits_odds_band2` |
| **All three orders** — those two plus salmonella, ecoli_shigella, kpsc, entero_minor, enterobacter | `…_enterobacterales_random_holdout/splits_embeddable` | `thinned_random_holdout/pseudomonadales_enterobacterales/unthinned_odds_band2_embeddable/splits` | `…/sketchlib_prune_k6/splits_odds_band2_embeddable` |

The three-orders cohort's all-samples tier is the **embeddable** table, because the other two tiers are built
from it. The unfiltered table is carried as a tenth training set, `iii/tier1_raw` in the artifacts, so the
filter's own cost stays visible: for ciprofloxacin it drops 3,011 of 111,570 training genomes and moves pooled
%R by 0.8 points.

⚠ The **PsA + *Acinetobacter*** cohort's balanced tables are in scratch. They were never written into the
processed tree and were never checked by the independent route the others went through. Every number from
that one training set below carries this mark.

## 2. The gate: what was checked before anything was measured

**Every PsA genome of every split of every training set has a sketch — 0 missing**, in all 128 training-set ×
drug × split combinations. Nothing is dropped from the nearest-neighbour arm anywhere.

**Balancing never touches a PsA row.** Checked directly, not assumed: in both multi-species cohorts, for all
four drugs and all four splits, the PsA rows before and after balancing are the same genomes with the same
labels and the same STs — 0 added, 0 dropped, 0 relabelled. PsA is the reference the band is measured against,
so this is by construction, and it means **the all-samples and balanced tiers are one training set as far as
any PsA-only read-out is concerned.**

**The PsA holdout is effectively the same genomes in all nine training sets.** The two multi-species cohorts
are identical for PsA everywhere; the PsA-only cohort differs by one or two genomes for ciprofloxacin,
meropenem and tobramycin, and not at all for ceftazidime.

**The consequence, which shapes Part 2.** Sketches are built per species unit — there is no PsA↔*Salmonella*
distance anywhere — so a nearest-neighbour lookup for a held-out PsA genome can only reach PsA training
genomes. With the two facts above, **the PsA training set takes only two forms across all nine training sets**:
before thinning and after it. The nearest-neighbour baseline therefore yields **two numbers per drug, not
nine**, and they came back identical to four decimal places between the PsA-only and three-orders cohorts.
That is a finding about what the sampling can and cannot reach: *the species dimension is invisible to a
within-PsA lookup, and is carried entirely by the species-only AUROC of §9.*

Also recorded: PsA genomes the MLST scheme could not type (`st_key` ending `:-`) — 229 of 4,522 ciprofloxacin
training genomes (5.1 %) and 57 of 1,393 held out (4.1 %). They are never pooled into an ST, and the figures
of §4 do not draw them.

---

# Part 2 — Within PsA: the STs, and what thinning does to them

Everything in this part concerns *P. aeruginosa* alone. Balancing acts per species and PsA is the species it is
measured against, so it changes no PsA genome (§2): **the one sampling step that changes PsA is thinning.**

## 3. Which genomes are compared — the test set is itself part thinned and part not

**The holdout was deliberately left unthinned**, so that a thinned model is scored on exactly the genomes its
unthinned comparator was (§1). The consequence has to be faced before any number below can be read: the test
set holds both the representatives of its clusters **and their near-clones**. For ciprofloxacin, 758 of the
1,393 held-out genomes are their CPM cluster's representative and 635 are not; of those 635, **540 have a
cluster-mate sitting in the training set**.

| | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---:|---:|---:|---:|
| the full test set | 1,393 | 1,472 | 1,507 | 1,092 |
| **the thinned test set** | **758** (54 %) | **807** (55 %) | **802** (53 %) | **540** (49 %) |
| its %R, against the full test set's | 61.7 / 63.3 | 46.3 / 46.3 | 43.0 / 42.8 | 38.9 / 35.0 |

*The thinned test set is about half the holdout, and its resistance rate is within a point of the whole
holdout's for three drugs of four. Counted from the `thinned_keep` column of
`thinned_random_holdout/psaonly/sketchlib_prune_k6/splits/<drug>_split.csv`.*

Thinning the training set therefore does two different things at once, and a single AUROC on the whole test set
mixes them: it removes clonal duplication from what the model learns, and it leaves untouched the clonal
duplication inside what the model is judged on. So there are four configurations, not three:

| | what is searched | what is scored | ciprofloxacin |
|---|---|---|---:|
| **a** | unthinned train, 4,522 | full test, 1,393 | 0.702 |
| **b** | thinned train, 2,429 | full test, 1,393 | 0.638 |
| **a′** | unthinned train, 4,522 | **thinned test, 758** | **0.625** |
| **c** | thinned train, 2,429 | **thinned test, 758** | **0.544** |

*Nearest-neighbour AUROC. `psa_sampling_bias/lookups/all_lookup_summary.csv`; the `_thintest` labels carry the
two right-hand rows.*

**a → b is the comparison that was quoted first, and it is the wrong one for this question.** It changes the
training set while leaving half the test set's clonal duplicates in place, so part of what it measures is a
property of the holdout that no sampling touched. **a′ → c holds the test genomes fixed** — the same 758
genomes, one per cluster — and varies only the training set. That is what "thinning helps" has to mean.

**Everything in §§4–7 is therefore judged on the thinned test set.** It is cluster-disjoint from the thinned
training set by construction: a held-out genome is kept only if it is its own cluster's representative, which
means every other genome of that cluster — training genomes included — was dropped. Of the 758, **250 still
have a cluster-mate in the *unthinned* training set** (238, 231 and 183 for the other three drugs) and 433 sit
alone in a cluster. Those 250 are exactly what a′ → c takes away, and why a′ is the honest "before".

Judged this way, thinning does more than the full-test comparison suggested:

| drug | a → b (full test) | **a′ → c (thinned test)** |
|---|---:|---:|
| ciprofloxacin | −0.064 | **−0.081** |
| ceftazidime | −0.059 | **−0.062** |
| meropenem | −0.062 | **−0.086** |
| tobramycin | −0.056 | **−0.071** |

*Change in nearest-neighbour AUROC when the training set is thinned, with the test set held fixed in each column.*

---

## 4. Within PsA ST: what the thinned world is made of

Three figures. **Figures 1 and 2 are the same picture before and after thinning**: what each ST holds and how
resistant it is. **Figure 3 pairs them ST by ST**, so the movement between them can be read directly.

All three are drawn on **every labelled PsA genome of the splits in play** — train, validate and test
together — so that Figure 2 is the thinned world entire. Each **blue point is one ST** holding more than 10
such genomes: x is how many, y is the percentage of them that are resistant. **Every other ST is pooled into a
single orange point.** Untyped genomes are not an ST and are not drawn; each panel says how many it leaves
out. The dashed line is the resistance rate of everything shown, untyped included. The balanced tier is
omitted, because for PsA it is the all-samples tier exactly (§2): Figure 1 is both.

Source: `psa_sampling_bias/composition/by_st.csv`, PsA-only cohort, md5 `2d1a1a090a2e7e95dbda7a3adedb3efb`.
The points drawn are in `src/bacpredict/visualisations/pa/sampling_and_bias/{st_size_vs_resistance,st_resistance_change}_points.csv`.

**Figure 1 — before thinning: train + validate + test.**

![PsA before thinning: ST size against resistance, one panel per drug](../../visualisations/pa/sampling_and_bias/st_size_vs_resistance_1_before_thinning.png)

**Figure 2 — after thinning: thinned train + validate + thinned test.**

![PsA after thinning: ST size against resistance, one panel per drug](../../visualisations/pa/sampling_and_bias/st_size_vs_resistance_2_after_thinning.png)

| drug | | STs above 10 (genomes) | other STs (genomes) | %R of those | %R of everything shown |
|---|---|---|---|---:|---:|
| ciprofloxacin | before thinning | 88 (4,792) | 871 (1,917) | 48.4 | 62.2 |
| ciprofloxacin | after thinning | 50 (2,280) | 745 (1,289) | 51.7 | 61.8 |
| ceftazidime | before thinning | 92 (5,209) | 812 (1,757) | 34.9 | 48.1 |
| ceftazidime | after thinning | 49 (2,618) | 694 (1,207) | 41.3 | 49.5 |
| meropenem | before thinning | 95 (5,434) | 839 (1,780) | 29.2 | 43.5 |
| meropenem | after thinning | 50 (2,702) | 701 (1,191) | 36.6 | 44.6 |
| tobramycin | before thinning | 77 (3,662) | 755 (1,605) | 17.1 | 35.2 |
| tobramycin | after thinning | 42 (1,667) | 590 (944) | 25.2 | 39.5 |

*Scoreable PsA genomes with a typed ST, over the splits each figure draws. "Other STs" are all typed STs of 10
genomes or fewer, pooled. The last column includes untyped genomes, so it is the rate the dashed line shows.*

**The resistance sits in the large STs**, and stays there after thinning: in every panel of both figures the
orange point is below the dashed line — 51.7 %R against 61.8 for ciprofloxacin, 25.2 against 39.5 for
tobramycin. **Thinning moves the points left, and inwards.** A typical ST keeps a little over half its genomes
(median after ÷ before 0.54–0.59) and its resistance rate moves by a median of only 3.5–4.3 points, at most
13.2–16.2. Those few points are not scattered symmetrically, and that is the whole of Figure 3.

**The left of each panel is partly chance; the large STs are not.** An ST of 11 genomes whose true rate were
the cohort's 62 % would be drawn anywhere within about ±30 points of it in 95 % of draws; one of 100 genomes,
within about ±10. Before thinning the STs of 100 or more genomes span 36–100 %R (ciprofloxacin, 12 STs),
17–92 (ceftazidime, 14), 17–95 (meropenem, 16) and 8–97 (tobramycin, 9) — far enough apart to be read. The
cloud at the left is not, and neither are its changes under thinning.

### Figure 3 — what thinning does to each ST's resistance rate

![PsA: what k 6 thinning does to each ST's resistance rate, one panel per drug](../../visualisations/pa/sampling_and_bias/st_resistance_change_3.png)

Each blue point is one ST that held more than 10 labelled genomes **before** thinning, placed at its
resistance rate before thinning (x) against the change, after minus before (y); marker area is how many
genomes it held before. ST membership is fixed before thinning and tracked through, so every ST of Figure 1 is
here even when it fell below the threshold afterwards.

**The slope of the fit is the shrinkage, read off directly.** `change = m · before + c` is the same statement
as `after = (1 + m) · before + c`, so an ST is pulled |m| of the way from wherever it sat towards the fit's
fixed point, `−c / m`. Plotting the change against the rate **before** is what makes that reading available.

| drug | STs drawn | shrinkage, the fit's slope | pulled towards | spread of ST %R, sd | genomes in an ST at least 90:10 one way |
|---|---:|---:|---:|---:|---:|
| ciprofloxacin | 88 | **−0.153** | 63.0 %R | 26.4 → 23.5 | **36.3 % → 25.4 %** |
| ceftazidime | 92 | −0.135 | 60.6 %R | 25.9 → 24.1 | 8.6 % → 5.5 % |
| meropenem | 95 | −0.143 | 56.6 %R | 27.1 → 24.7 | 13.8 % → 11.0 % |
| tobramycin | 77 | −0.083 | 53.0 %R | 29.6 → 28.3 | 30.0 % → 25.2 % |

*Descriptive statistics of the figure, over the STs drawn, unweighted. The last column is the share of those
STs' genomes, not of all PsA genomes. The same fit read the other way round — after on before, `1 + m` — is
0.847, 0.865, 0.857 and 0.917. `st_resistance_change_points.csv`.*

**Every panel tilts the same way.** Each ST is pulled **8–15 % of the way in**: ciprofloxacin 15 %, meropenem
14 %, ceftazidime 14 %, tobramycin 8 %. The point it is pulled towards sits near an even split in every drug —
63.0, 60.6, 56.6 and 53.0 %R — and for three drugs of four that sits above the cohort's own rate, so for most
STs "inwards" is upwards: the mean change is positive in every panel, +1.0 to +2.6 points. For ciprofloxacin
the share of these STs' genomes in an ST at least 90:10 one way falls from 36.3 % to 25.4 % (20 → 11 STs,
1,738 → 654 genomes).

#### What chance alone would have done — the subsample null, and the ratio

Thinning keeps a fixed number of genomes per ST; the only thing it does differently from chance is **choose**
them. So the null is a random subsample of each ST down to exactly the size thinning left it, drawn 2,000
times per drug, with the figure's statistics recomputed on each draw.

| drug | shrinkage, observed | shrinkage by chance (mean, 95 % of draws) | spread after ÷ chance | extreme share after ÷ chance |
|---|---:|---:|---:|---:|
| ciprofloxacin | **−0.153** | +0.001 (−0.053 to +0.056) | **0.846** | **0.782** |
| ceftazidime | −0.135 | −0.001 (−0.056 to +0.053) | 0.873 | 0.666 |
| meropenem | −0.143 | +0.000 (−0.057 to +0.058) | 0.860 | 0.835 |
| tobramycin | −0.083 | +0.000 (−0.065 to +0.060) | 0.916 | 0.826 |

*`st_resistance_change_null.csv`, 2,000 draws, seed 0. The last two columns are the observed value divided by
the null's mean. No ratio is written for the shrinkage, because a ratio to an expectation of zero is noise.*

**None of the narrowing is a subsampling artefact.** A random subsample leaves each ST's rate unbiased, so the
expected shrinkage is **zero** however small the subsample, and the measured null bears that out: ±0.06 of
noise around zero in every drug. Every observed slope falls outside that band — ciprofloxacin by some way
(−0.153 against a lower limit of −0.053), **tobramycin only just** (−0.083 against −0.065).

**As a ratio: thinning leaves 0.85–0.92 of the spread, and 0.67–0.84 of the extreme mass, that chance would
have left.** That is what the selection rule buys over the same number of genomes drawn at random — the
comparison that matters, because part of the raw before-to-after narrowing is simply a smaller sample.
Measured the raw way ciprofloxacin's spread falls from 26.4 to 23.5, but noise alone would have pushed it
**up** to 27.8: against chance the narrowing is 4.3 points of standard deviation, not 2.9.

**The mechanism is visible in the rule.** Thinning keeps one genome per cluster and forbids a cluster from
straddling an R/S boundary, so a clonal expansion that is uniformly one call collapses to a single genome while
an ST's diverse minority survives genome for genome. The minority call gains weight inside its own ST.

**What it does not do is empty the extremes.** The *count* of STs at exactly 0 or 100 %R goes up, not down —
4 → 5 for ciprofloxacin, 6 → 7 for ceftazidime, 7 → 7 for meropenem, 15 → 17 for tobramycin — while the genomes
they hold roughly halve (329 → 160, 109 → 48, 150 → 68, 285 → 135) and their median size falls from 15–24
genomes to 6–8. After thinning a single-call ST is typically a handful of genomes that happen to agree. The
bias that matters moved; the tail did not disappear.

**The whole cohort barely moves**, so thinning redistributes within STs without resetting prevalence: pooled
%R goes 62.2 → 61.8, 48.1 → 49.5, 43.5 → 44.6 and 35.2 → 39.5.

---

## 5. The two lookups, on the thinned test set

Both are fitted on the training set and scored on the **thinned test set**, with
`engine.finetune.metrics.compute_full_metrics` — the function that wrote every model number in this repo.
`psa_sampling_bias/lookups/all_lookup_summary.csv`.

- **Nearest neighbour** (`nn` in the artifact) — a held-out genome scores the share of its nearest training
  genomes that are resistant, under sketchlib core+accessory. Every genome tied for nearest votes
  (`TIE_ATOL` 1e-9), so the score is a share in [0, 1].
- **ST label** (`st`) — a held-out genome scores the resistance rate of its `st_key` among training genomes.
  No sequence at all. An unseen ST, or an untyped genome, scores the overall training rate.

Throughout §§4–7, **before thinning** and **after thinning** name the two forms the PsA training set takes.
Balancing removes no PsA genome (§2), so *before thinning* is both the all-samples and the balanced tier.

### How the nearest-neighbour lookup is run

**It is a lookup from the test genomes into the training set. There are no folds, and no genome is compared
with another genome of its own split.** Each drug has one fixed split table (`<drug>_split.csv`, read through
`load_splits`, the repo's one reader of a holdout). The lookup uses two of its three splits:

| role | which genomes | ciprofloxacin, before thinning | ciprofloxacin, after thinning |
|---|---|---:|---:|
| **query** — the genome being predicted | the **thinned test** set: held-out PsA genomes flagged `thinned_keep` | 758 | 758 |
| **reference** — the genomes searched | every PsA genome in the **train** split | 4,522 | 2,429 |
| not used | the validate split, and the 635 held-out genomes a thinning would have dropped | — | — |

*The other three drugs have the same structure; their thinned-test sizes are 807, 802 and 540. Every one of
these genomes has a sketch (§2), so none is dropped — `n_train_dropped` and `n_holdout_dropped` are 0 in
every row of the summary.*

A test genome is never compared with another test genome. The thinning of §1 does compare training genomes
with each other — its 6-nearest graph is built over every split, on the same distance — but that is how the
sets were made, not how they are scored.

**The distance is sketchlib, with core and accessory distance combined.**

1. **Sketch.** Each PsA assembly is sketched with pp-sketchlib at k-mer lengths 15, 19, 23, 27 and 31, sketch
   size 100,000 (PopPUNK's default is 10,000), random matches corrected. One sketch covers all 9,017 PsA
   genomes, so every drug and every tier reads the same distances.
2. **Core and accessory, for each pair.** As in PopPUNK (Lees et al. 2019), the log of the Jaccard index
   between two sketches is fitted against k: the slope gives the **core distance**, 1 − exp(slope), divergence
   within sequence the two genomes share; the intercept gives the **accessory distance**, 1 − exp(intercept),
   sequence one has and the other lacks. Over the 40,648,636 pairs core reaches at most 0.0277 and accessory
   at most 0.422, and no pair took the fall-back value of 1 for a failed fit.
3. **Combined** — each axis divided by its own largest value over all pairs, the two joined as a straight-line
   distance: `d = √( (core ÷ 0.0277)² + (accessory ÷ 0.422)² )`. Without the division the accessory axis would
   swamp the core, whose largest value is about fifteen times smaller. This is PopPUNK's scaling, and the
   "sketchlib total" measure of §10. The divisors are fixed by the whole PsA sketch, not by one drug or one
   tier, and every lookup row records `measure = core_accessory`.

**The score.** For each test genome: compute its distance to every training genome; take the smallest; every
training genome within 1e-9 of it is **tied nearest** and votes; the score is the **share of those that are
resistant**. Ties are rare — 9 of the 758 ciprofloxacin thinned-test genomes before thinning, 7 after. Nothing
is fitted or tuned: the single nearest training genome with its ties, no k, no distance weighting, and nothing
chosen using the test set.

### Nearest neighbour against the ST label

| | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---:|---:|---:|---:|
| thinned-test genomes | 758 | 807 | 802 | 540 |
| their prevalence | 0.617 | 0.463 | 0.430 | 0.389 |
| nearest neighbour, before thinning | 0.6251 | 0.6613 | 0.6451 | 0.7344 |
| ST label, before thinning | **0.6683** | 0.6541 | **0.7082** | **0.7539** |
| **nearest neighbour, after thinning** | **0.5437** | **0.5992** | **0.5588** | **0.6636** |
| **ST label, after thinning** | **0.6068** | **0.6197** | **0.6735** | **0.7164** |

*AUROC on the thinned test set, which is the same set of genomes in every row. For the full test set, see §3.*

**Both lookups are weak once everything is thinned, and the sketch is the weaker.** The nearest-neighbour
lookup falls to **0.544–0.664** and the ST label to **0.607–0.716**; the k 6 models scored on these same
genomes read 0.759–0.881 (§6). The near-clone shortcut is close to spent, and what survives it is the ST.

*That the ST label ends up ahead of the sketch in all four drugs is a secondary observation, and it follows from
how the thinning was built rather than from anything about the two predictors.* Thinning collapses clonal
duplication, which is exactly what the sketch lookup reads; it is not constrained within an ST, so an ST's
composition survives it (§4) and the ST label keeps most of its score. On the full test set the ST label won in
three drugs of four; on the thinned test set, four of four. The ordering is a consequence of the design, not a
claim that an MLST number carries more information than a genome.

**The nearest-neighbour score is effectively binary, so its AUROC is a balanced accuracy.** Tie sets average
1.00–1.06 members and are almost always label-unanimous, so the score takes only the values 0 and 1: `auroc`
equals `balanced_accuracy` to four decimals in 14 of the 16 cells, and differs by 0.0002 in two ceftazidime
cells. Read these as *how often copying the nearest training genome's call is right, averaged over the two
classes*, not as the area under a graded ranking. (Ciprofloxacin, after thinning: sensitivity 0.605,
specificity 0.483.)

Part of why the ST label falls is that thinning takes STs away: 772 STs are in the unthinned ciprofloxacin
training set and 598 in the thinned one, so the thinned-test genomes scoring at nothing better than the base
rate — an unseen ST, or untyped — rise from 126 of 758 (17 %) to 161 (21 %).

---

## 6. What the thinning changed

| drug | nearest neighbour, before → after | Δ | ST label, before → after | Δ |
|---|---|---:|---|---:|
| ciprofloxacin | 0.6251 → 0.5437 | **−0.081** | 0.6683 → 0.6068 | −0.062 |
| ceftazidime | 0.6613 → 0.5992 | **−0.062** | 0.6541 → 0.6197 | −0.034 |
| meropenem | 0.6451 → 0.5588 | **−0.086** | 0.7082 → 0.6735 | −0.035 |
| tobramycin | 0.7344 → 0.6636 | **−0.071** | 0.7539 → 0.7164 | −0.038 |

*AUROC on the thinned test set, which is the same set of genomes in every row.*

**Thinning removes the near-clone shortcut, and removes it from the sketch far more than from the ST label.**
The nearest-neighbour AUROC falls by 0.062–0.086; the ST-label AUROC by only 0.034–0.062, and in three of four
drugs by about half as much. Balancing cannot move any number in this table, because it changes no PsA genome
(§2); its effect is on the species shortcut, in §9.

The mechanism is direct: thinning raises the mean distance from a test genome to its nearest training genome
by +26, +26, +29 and +26 % (0.1009 → 0.1275 for ciprofloxacin, 0.0963 → 0.1213, 0.0912 → 0.1173, 0.1141 →
0.1436). It pushes the nearest neighbour away, and the lookup follows.

**What it does not do is reset what the STs are made of.** §4 measured that: a typical ST keeps half its
genomes and its resistance rate moves by about four points, inwards but not far. So the ST-label baseline has
much the same table to read from after thinning as before. Nothing in the thinning is aimed at an ST's
composition, and this is what that costs.

### What the models score on the same genomes

The k 6 PsA fine-tunes were scored on exactly the genomes every lookup above is scored on — the
`scored_on = k6` rows of `thinned_random_holdout/psaonly/readout_{binary,censored_interval}.csv`, carried as
numbers of record in `PROJECT_STATE.md` §3.11. Their n and their resistant counts match this document's row for
row: 758 / 807 / 802 / 540 genomes, 468 / 374 / 345 / 210 resistant.

| drug | nearest neighbour | ST label | **k 6 model, binary** | k 6 model, MIC interval | model − ST label | model − nearest neighbour |
|---|---:|---:|---:|---:|---:|---:|
| ciprofloxacin | 0.5437 | 0.6068 | **0.8001** | 0.8038 | **+0.193** | +0.256 |
| ceftazidime | 0.5992 | 0.6197 | **0.7589** | 0.7505 | **+0.139** | +0.160 |
| meropenem | 0.5588 | 0.6735 | **0.8319** | 0.8266 | **+0.158** | +0.273 |
| tobramycin | 0.6636 | 0.7164 | **0.8806** | 0.8870 | **+0.164** | +0.217 |

*AUROC, all on the same thinned test set with the same labels. The binary model and both lookups predict the
same binary call, so that column is the like-for-like comparison; the MIC-interval model is carried beside it.*

**A model trained on the thinned set clears the better shortcut by 0.139–0.193 of AUROC**, and the weaker one by
0.160–0.273. Whatever residual ST structure the thinned training set still carries, the model is not merely
reading it back.

⚠ **This bounds the shortcuts; it does not show the margin is causal biology.** A fine-tune sees the genome, so
it can learn an ST's signature along with everything else. Separating those is a question about determinants,
and nothing here touches it.

Two things to keep straight when quoting these. **They are the thinned models on the thinned test set**, the
hardest of the four cells `PROJECT_STATE.md` §3.11 reports: the same models read 0.798–0.913 on the *full*
holdout and their unthinned comparators 0.827–0.941, so a band of "0.82–0.92" belongs to the unthinned models
on the full holdout, not here. And **the unthinned comparator is still ahead of the thinned model on these same
genomes** — 0.841 / 0.793 / 0.839 / 0.912 against 0.800 / 0.759 / 0.832 / 0.881 — an advantage §3.11 reads as
the shortcut itself and records as small, a median of about 0.02 AUROC across its sixteen comparisons.

---

## 7. What remains inside PsA STs

Split the nearest-neighbour result by whether a test genome's nearest training genome is of **its own ST**.
Untyped test genomes are in neither row.

| training set | the nearest training genome is… | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---|---|---|---|---|
| before thinning | of the same ST | 0.645 (n 598) | 0.677 (n 665) | 0.665 (n 670) | 0.769 (n 432) |
| | of a different ST | 0.526 (n 125) | 0.534 (n 109) | 0.487 (n 107) | 0.515 (n 84) |
| after thinning | of the same ST | 0.575 (n 565) | 0.638 (n 625) | 0.572 (n 635) | 0.715 (n 393) |
| | of a different ST | **0.416** (n 158) | **0.415** (n 149) | **0.449** (n 142) | **0.422** (n 123) |

*AUROC within each subset of the thinned test set; n is how many of its genomes fall in it.*

**Across STs the sketch lookup predicts nothing, and after thinning it predicts worse than nothing** —
0.487–0.534 before thinning, **0.415–0.449** after. Every bit of the lookup's apparent skill comes from the
test genomes that find a training genome inside their own ST: 83–86 % of them before thinning, and still
76–82 % after.

**That share is what thinning fails to move.** 82.7 % of thinned-test ciprofloxacin genomes have a same-ST
nearest training genome before thinning, and still 78.1 % after. Thinning pushes the nearest neighbour further
away in distance without pushing it out of the ST — which is the mechanism behind §6, and the reason the ST
label survives thinning so much better than the sketch does.

**The full ladder, for ciprofloxacin**, each step a constraint added: a nearest-neighbour lookup scores
**0.702** with an unthinned training set on the whole test set; **0.625** when the test genomes are themselves
cluster-disjoint; **0.544** when the training set is thinned too; and **0.416** when it has to reach across an
ST. The ST label, on the same fully thinned sets, still scores **0.607** — and the k 6 model, on those same 758
genomes, scores **0.800** (§6). Every shortcut this document can measure is spent well below where the model
sits.

---

# Part 3 — Across species: balancing and the species shortcut

Balancing acts per species, so this is where it is assessed. **It does what the rule says:** in each balanced
three-orders table below each species' R/S odds lies inside the band around PsA's — those at an edge are at it
to within the rounding of the displayed %R.

**The thinning of the species other than PsA has not been assessed.** The balanced + thinned columns are
reported as they were built, but whether k 6 thinning leaves residual bias *within* the other species — the
question Part 2 asks of PsA — is the next piece of work.

## 8. Within species: R/S rates at each tier

**Ciprofloxacin** — training rows that are scoreable, and %R, for the **all three orders** cohort at each of
its three tiers. `psa_sampling_bias/composition/by_species.csv`.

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

**Meropenem**, the same cohort and tiers — the drug where the balanced band stratified selection does the most work, because the Enterobacterales are almost uniformly susceptible to it:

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

Salmonella's meropenem cohort goes from **23,335 genomes to 118** — 27 % of the training set to 0.3 %. The
mechanism is exact: all **33** resistant genomes are kept and the susceptible cut from 23,302 to **85**, giving
odds 33/85 = **0.388** against the band's lower edge of 0.385 (PsA's are 43.5/56.5 = 0.770). The band is
satisfied by one genome's margin, rounded inwards, and the cost is 23,217 training genomes; with only 33
resistant *Salmonella* there is no other way to reach the edge. Ceftazidime and tobramycin are the quiet cases
— tobramycin loses 2.3 % of its rows (32,243 → 31,486), every species but *Acinetobacter* already inside.

## 9. What each tier changed, measured as the species shortcut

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

*⚠ marks the scratch tables of §1. The AUROC is of the training set against itself: what the species label
alone is worth to a predictor trained on these rows, not a held-out score. These values reproduce
`PROJECT_STATE.md` §3.11's recorded numbers to the third decimal in all ten training sets where it has one.*

**Balancing is what removes the species shortcut; thinning does not touch it.** Three orders, meropenem:
**0.869 → 0.587** on balancing, then 0.587 → 0.586 on thinning. Across the four drugs balancing lowers the
three-orders shortcut by 0.095, 0.066, 0.282 and 0.022, while **thinning's effect is at most 0.006 in any
training set** — it removes genomes, not imbalance. In the three-orders ciprofloxacin set every species' odds
shrink by about the same factor (0.8085 → 0.7798 *E. coli*, 3.2328 → 3.1170 *Acinetobacter*, 1.6169 → 1.5595
PsA), so the ratios survive.

**What each step costs in rows**, three-orders training set (ciprofloxacin / ceftazidime / meropenem /
tobramycin):

| step | rows removed | % |
|---|---|---|
| embeddable filter | 3,011 / 2,241 / 2,687 / 595 | 2.7 / 3.4 / 3.0 / 1.8 |
| balancing | 27,411 / 8,033 / **50,980** / 757 | 25.2 / 12.6 / **58.5** / 2.3 |
| thinning at k 6 | 35,246 / 24,747 / 17,253 / 14,777 | 43.4 / 44.6 / 47.7 / 46.9 |

*The steps run in this order, so each % is of a smaller set than the one above it.*

Thinning removes a near-constant 43–48 % whatever the drug. Balancing removes between 2 % and 59 %, entirely
according to how far that drug's Enterobacterales sit from PsA.

---

## 10. Appendix — sketchlib against Bacformer frozen means: total, core, accessory

Eight measures from `engine.splits.nearest_neighbour_call_concordance`, unchanged, on the PsA rows of the
**all-samples** random-holdout tables. For each held-out genome, does its nearest training genome share its
call? `psa_sampling_bias/appendix_concordance_random.csv`.

⚠ **This appendix is scored on the whole unthinned holdout, not the thinned test set of §3**, and with the
unthinned training set: it is configuration **a**. It asks which genome measure puts the most concordant
neighbour nearest, so the comparison between the eight rows is what matters. The absolute levels are the
inflated ones, not comparable with §§5–7.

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

*Call concordance, not AUROC: the share of held-out genomes whose nearest training genome has the same R/S
call. The letters are the concordance module's own names, kept only so the rows can be matched to
`PROJECT_STATE.md` §3.11. Within each drug all eight share the same held-out genomes (1,393 / 1,472 / 1,507 /
1,092), training-set size and prevalence, and none was dropped for want of a sketch or a mean.*

1. **For the sketch, the core/accessory split matters enormously.** Core alone loses 0.07–0.13 of concordance
   against total, and the reason is resolution, not biology: **50.5–53.2 % of held-out genomes have a *tied*
   nearest training genome under core distance**, mean tie set 9.4–12.8, largest 229–356. Core distance in a
   cohort this clonal cannot separate half the holdout from hundreds of training genomes at once. Under
   core+accessory the tie rate is 0.9 % or less — 0 for tobramycin — and the mean tie set is 1.04.

2. **For Bacformer genome means, the core/accessory split barely matters.** The five Bacformer measures span
   about 0.02–0.03 within a drug and the ordering is not even stable. They have **no ties at all**: a mean over
   thousands of 960-dim embeddings is a continuous vector, and averaging appears to wash out the core/accessory
   distinction the k-mer sketch preserves.

3. **The best Bacformer measure is within 0.014 of the best sketchlib measure in every drug**, and for
   ciprofloxacin it is *ahead* (0.734 against 0.718). The frozen means are a competitive genome-distance
   measure on this task; they are not the reason the sketch is used for thinning.

**The cross-ST contrast.** The same eight measures on the **ST-disjoint** meropenem holdout, where 0 of 1,600
held-out genomes share an ST with a training genome (`psa_genome_neighbours/concordance_meropenem.csv`,
`PROJECT_STATE.md` §3.11): sketchlib total **0.683** against this random holdout's **0.749**, sketchlib core
0.556 against 0.644, Bacformer all genes 0.588 against 0.721. The two holdouts differ in exactly one thing —
whether a near-relative may sit in the training set — and that difference is worth 0.07–0.13 of concordance.
It is the §7 result seen from the other side.

---

## 11. Verification

**The ciprofloxacin headline figures were recomputed independently** on Codon from the raw `.npz` and the raw
split table, with fresh code written from the definitions, without the reported values, without this document,
and without reading either module under test.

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

The ST-label figure was computed by the Mann-Whitney rank identity rather than any library call; the
nearest-neighbour figure by condensed-index arithmetic and then a second, structurally different way with
`scipy.spatial.distance.squareform` — identical in every digit.

**The whole four-cell grid of §3 was recomputed the same way, and matched** — nearest-neighbour and ST-label
AUROC, four drugs, four cells each, **32 figures**, computed from the raw sketch and the raw split tables by
code written from the definitions (`hpc_work/sampling_bias/thinned_world_grid.py`). **All 32 agree to four
decimal places**, and the two implementations share no code.

**Which genomes the lookup searches was itself checked, by recomputing it both ways**
(`hpc_work/sampling_bias/check_nn_reference_set.py`). Searching the training genomes only — what every lookup
here does — gives 0.702249 and 0.638167, the full-test pair of §3 to six decimals. Pooling the holdout into the
reference set instead, each genome excluding itself, gives 0.719714 and 0.685561, because 25.7 % of held-out
genomes before thinning and **38.8 % after** would then find their nearest genome inside the holdout, where
thinning removed nothing. Thinning would appear to cost **−0.034** rather than −0.064.

**Figure 3's statistics were recomputed; Figures 1 and 2 have not been.** A second implementation importing
nothing from the plotting module — a hand-rolled OLS rather than `polyfit`, and the null an explicit
genome-level permutation per ST rather than a hypergeometric variate — returned the same four shrinkage slopes
(−0.1529, −0.1349, −0.1430, −0.0830), spreads after thinning (23.5094, 24.1086, 24.6617, 28.2533) and extreme
shares (25.4475, 5.4870, 11.0299, 25.1998). That checks the arithmetic on top of `by_st.csv`, not the file.

**What stands behind `by_st.csv`, and what does not.** Its **train** rows are established: a verifier
recomputed the ciprofloxacin STs of more than 50 training genomes from the two raw split tables, values
withheld, by two implementations that agreed exactly — fifteen STs holding 1,762 genomes, including ST 235's
367 and 346 resistant. The figures also use its `validate` and `holdout_thinned` rows, which that check never
saw, and an independent recompute of all eight panels was started and **did not complete**. The collation
behind the figures — the threshold, the pooling, the exclusion of untyped genomes, that no genome is lost or
counted twice — is unit-tested (`tests/apps/pa/test_plot_st_size_vs_resistance.py`). `holdout_thinned` is a
**view** of `holdout`, not a fourth split; the two must never be added together.

**The model AUROCs of §6 were not computed here — they are quoted**, read straight from
`readout_{binary,censored_interval}.csv`. What *was* checked is that they are scored on the same genomes: the
`scored_on = k6` rows carry n 758 / 807 / 802 / 540 and 468 / 374 / 345 / 210 resistant, matching
`all_lookup_summary.csv`'s `_thintest` rows and their prevalences exactly.

Two caveats the verifier raised, both worth keeping:

- **The row-selection rules were never exercised by this table.** `cross_species_psaonly_v2`'s ciprofloxacin
  table has no fractional labels, no duplicate `Sample` and no non-PsA rows, so dropping ambiguous labels,
  de-duplicating and filtering by species each removed zero rows. Agreement on this drug is not evidence that
  two implementations agree on a table where those rules bite.
- **Ten of the 1,393 held-out ciprofloxacin genomes sit at sketch distance exactly 0** from a training genome.
  The sketch cannot tell them apart from it at all.

---

## 12. What this says, what it does not, and what I would like direction on

### What the numbers support

The three numbers at the top are the argument, and the sections behind them carry it. Four things worth adding
to them:

- **The residual ST bias is bounded, not merely present.** 0.607–0.716 after thinning, against 0.654–0.754
  with an unthinned training set on the very same genomes (§5), and it *should* be non-zero: STs genuinely
  differ in how resistant they are, those differences have different drivers, and nothing in the thinning is
  aimed at them.
- **The two sampling steps do different jobs and neither substitutes for the other.** Balancing takes the
  species shortcut from as high as 0.869 down to 0.586 and leaves PsA untouched; thinning takes the near-clone
  shortcut down and leaves the species shortcut alone (§9). A system doing only one would still carry the other.
- **The comparison that holds the scored genomes fixed is the one that counts.** Measured on the whole
  unthinned test set, thinning looks like it costs the lookup 0.056–0.064; measured on genomes that are
  themselves cluster-disjoint, 0.062–0.086 (§3).
- **It bounds the shortcuts; it does not prove the margin is biology.** A fine-tune sees the genome and can
  learn an ST's signature along with everything else. The 0.14–0.19 says the model is not merely reading the
  ST back — not that what it adds is determinant-driven.

### Hypotheses, offered as hypotheses

1. **The ST signal may be largely real rather than a sampling artifact.** ST 235, ST 111 and ST 175 are
   globally disseminated high-risk clones that genuinely carry fixed resistance determinants, so an ST label is
   partly a determinant label. If so, an ST-label AUROC of 0.607–0.716 is not purely a shortcut to be removed —
   it is a ceiling any honest model has to beat *within* STs, which is what the same-ST row of §7 (0.572–0.715
   after thinning) is measuring. **Testing this is a question about determinants, not about sampling**, and I
   have not touched it.

2. **The ST label's fall of 0.034–0.062 is part real narrowing and part estimation noise, and the subsample
   null separates most of them.** The real part is measured — a shrinkage of 0.00 ± 0.06 under chance, every
   observed slope outside it — so the narrowing is about *which* genomes thinning keeps, not how many. The
   noisy part remains: the thinned-test genomes falling back to the base rate rise from 126 to 161, and the STs
   that end at exactly 0 or 100 %R after thinning are mostly handfuls of 6–8 genomes. **Tobramycin is the weak
   case** — its slope of −0.083 clears a null limit of −0.065 only just, and it is also the drug whose ST label
   falls least.

3. **Cross-ST AUROC below 0.5 after thinning may be anti-correlation, not noise.** Four drugs, all below chance
   and further below it on the thinned test set (**0.415–0.449**), each on 123–158 genomes. If a test genome has
   to reach outside its own ST, the training genome it reaches may systematically be the *wrong* kind — a sister
   ST with the opposite phenotype. That would be a real statement about PsA population structure. **I have not
   tested whether any of the four departures from 0.5 is significant** — that would be an extra test, and I would
   rather you decided whether it is worth running.

4. **Meropenem's 0.869 suggests the balancing rule should be checked per drug, not set once.** One rule is
   applied to every drug, and for meropenem it has to delete 99.5 % of the training *Salmonella*. Whether that
   is the right trade against 50,980 lost training rows is a judgement about what the model is for, not
   something these numbers settle.

### What I would like you to decide

- **Whether the three-number lead is the argument**, so the condensed report and the slides are built on
  *thinning works · a bounded ST bias remains · the models clear it by 0.14–0.19* and the rest becomes
  supporting detail.
- **Whether hypothesis 3 is worth pursuing** — and if so, whether as a question about population structure or
  about determinants.
- **Whether the ST-label baseline should be reported as a shortcut to remove or as a ceiling to beat.** The
  framing changes what the whole document is arguing, and it is your call, not mine.
- **Whether the PsA + *Acinetobacter* balanced numbers should stay.** They are from scratch tables that were
  never independently verified; everything they contribute is already carried by the three-orders cohort.

### Known limits of what is here

- **The thinning that built the thinned tier clustered every split together**, so the held-out genomes and
  their calls influenced which training genomes were dropped (§1). Accepted with the design, and separate from
  the lookups, which search training genomes only (§11).
- **The thinning of the species other than PsA has not been assessed** — Part 3 reports their balanced + thinned
  columns as built, and says nothing about residual bias within them.
- **A within-PsA lookup cannot see the species dimension at all** (§2). The species shortcut is measured by the
  species-only AUROC of §9 and by nothing else here.
- **Each species unit's sketch is scaled by its own maxima**, so for *Acinetobacter* and the Enterobacterales
  "core+accessory" is in effect accessory distance. It does not touch the PsA-only lookups, but the thinning
  that produced the thinned tier rests on it.
- **The PsA + *Acinetobacter* balanced tables are in scratch**, never written to the processed tree and never
  independently verified.
- **The ST figures of §4 are only partly independently recomputed** (§11), and their threshold of 10 genomes is
  a choice. Figure 3 fixes ST membership *before* thinning; Figures 1 and 2 apply the threshold within each
  figure. Figure 3's slope is a least-squares description, not a test: the subsample null says what chance
  would have done with the same per-ST sizes, and is not a confidence interval on the slope.
- **The model AUROCs of §6 are quoted, not computed here** (§11).
- **γ is 0.70**, read from the thinned lists' own filenames, not 0.80. γ was separately shown inert between
  0.80, 0.85 and 0.90 (§3.11), so this is a correction to the record rather than to the result.
