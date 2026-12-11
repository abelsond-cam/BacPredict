# What explains resistance in *P. aeruginosa* — catalogues, lineage, and the model

**Mechanics and argument only.** Every number below names the artifact it was read from.
Status, what is in flight and what is next live in [`PROJECT_STATE.md`](../../../../PROJECT_STATE.md) §3.9
(ARDaP) and §3.10 (CARD), which win wherever this file disagrees with them.

---

## 1. The question this document exists to hold

Three things claim to explain which *P. aeruginosa* genome is resistant, and we are measuring all three on
one cohort, one set of holdouts and one set of labels:

| | what it is | where it lives |
|---|---|---|
| **CARD**, via RGI | a species-general catalogue of resistance genes and curated alleles | §3.10, and §3–5 below |
| **ARDaP** | a *P. aeruginosa*-specific catalogue — chromosomal SNPs, indels and gene loss | §3.9, and §6 below |
| **Attribution** | what the fine-tuned Bacformer itself keys on, by integrated gradients | §3.9, and §7 below |

Each is a different claim about the same genomes, so the comparison is only worth making if they are read
the same way. This file is where that common reading is defined, and where the three are put side by side.

The reason to do it at all is that a catalogue's **coverage** and a model's **score** are different
quantities and get confused constantly. A catalogue that cannot see a mechanism will fail on genomes that
carry it, no matter how it is fitted; a model that beats such a catalogue has not thereby been shown to
have learnt biology. Separating the two needs the coverage measured directly, which is §5.

---

## 2. The cohort, and why lineage is in every table here

9,044 genomes, **1,072 distinct STs**, 404 untyped
(`determinant_landscape/manifest.json`, built from `genomes/genome_qc.csv`). Eleven STs hold at least 150
genomes and account for **3,084 genomes, 34.1 %** of the cohort; the remaining two-thirds are a long tail
(`cohort_by_st.csv`).

Resistance is far from evenly spread across those lineages (`resistance_by_st.csv`, % resistant):

| ST | genomes | AMK | TOB | CIP | LVX | CAZ | FEP | TZP | ATM | MEM | IPM |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 235 | 722 | 53 | 76 | 94 | 91 | 81 | 78 | 86 | 64 | 74 | 87 |
| 111 | 336 | 43 | 77 | 91 | 91 | 68 | 67 | 78 | 29 | 65 | 90 |
| 621 | 272 | 7 | 94 | 100 | 100 | 47 | 54 | 62 | 94 | 95 | 87 |
| 17 | 245 | 9 | 9 | 72 | 29 | 41 | 34 | 73 | 77 | 26 | 38 |
| 244 | 241 | 14 | 17 | 52 | 53 | 47 | 43 | 51 | 40 | 36 | 63 |
| 253 | 227 | 3 | 17 | 49 | 32 | 28 | 29 | 37 | 26 | 35 | 48 |
| 155 | 225 | 9 | 27 | 62 | 29 | 25 | 27 | 41 | 32 | 35 | 69 |
| 175 | 217 | 7 | 97 | 98 | 86 | 87 | 74 | 89 | 34 | 58 | 89 |
| 274 | 214 | 12 | 17 | 44 | 43 | 42 | 48 | 42 | 35 | 34 | 64 |
| 179 | 196 | 8 | 24 | 41 | 22 | 46 | 42 | 27 | 26 | 17 | 38 |
| 308 | 189 | 44 | 37 | 70 | 89 | 46 | 60 | 59 | 37 | 65 | 81 |
| *other* | 5,960 | 20 | 24 | 55 | 50 | 42 | 46 | 46 | 41 | 37 | 58 |
| **ALL** | **9,044** | 22 | 35 | 62 | 55 | 47 | 49 | 53 | 45 | 43 | 64 |

**The consequence for everything downstream.** A feature that merely identifies ST235 predicts resistance to
eight of these ten drugs well above base rate, while explaining nothing. So no determinant's apparent
performance can be read without knowing how lineage-restricted it is, which is why every table in
`determinant_landscape/` is broken out by ST, and why the holdout that matters is the one that holds out a
whole ST (`PROJECT_STATE.md` §6, 2026-11-21).

---

## 3. What CARD holds for *P. aeruginosa*

CARD 4.0.2 names exactly **nine** models for *P. aeruginosa* (`catalogue_coverage.csv`, read from
`raw/card/v4.0.2/card.json`, md5 `b73e9f02206e13f02af3809a1ebdf5b5`): five protein-homolog models
(`catB6`, `catB7`, `emrE`, `CpxR`, `soxR`) and four protein-variant models (`gyrA`, `parE`, `ampR`, `oprD`).
Everything else RGI calls in a PsA genome comes from a species-general model.

Per locus, what CARD holds against what RGI 6.0.8 actually emitted on these 9,044 genomes:

| Locus | models | PsA models | model types | calls | % genomes called |
|---|--:|--:|---|--:|--:|
| `gyrA` | 23 | 1 | protein variant | 3,932 | 43.5 |
| `parE` | 5 | 1 | protein variant | 250 | 2.8 |
| `ampR` | 1 | 1 | protein variant | 159 | 1.8 |
| **`oprD`** | 2 | **1** | protein variant; protein knockout | **0** | **0.0** |
| **`parC`** | 11 | **0** | protein variant | **0** | **0.0** |
| **`ampD`** | **0** | **0** | — | **0** | **0.0** |
| `PDC` (AmpC) | 639 | 0 | protein homolog | 9,017 | 99.7 |
| `nalC` | 1 | 0 | protein overexpression | 8,786 | 97.1 |
| `mexR` | 1 | 0 | protein overexpression | 8,575 | 94.8 |
| `mexZ` | 1 | 0 | protein overexpression | 7,555 | 83.5 |

Three gaps, and they are not the same kind of gap:

- **`ampD` is absent from CARD entirely** — no model under any organism. AmpD loss is the canonical route to
  stable AmpC derepression, so this is a mechanism the catalogue cannot represent at all.
- **`parC` has eleven models and none for *P. aeruginosa***, so the second-step fluoroquinolone target is
  invisible here while the first (`gyrA`) is well covered.
- **`oprD` has a PsA model that emitted nothing** — 0 calls in 553,707 hits. This is the one worth
  understanding, because it is a *detection* gap rather than an ontology gap: the catalogue claims the
  mechanism, the run produced nothing. **Why is unresolved.** It is not a general property of variant models
  — `gyrA`'s fires on 43.5 % of genomes, and `parE`'s and `ampR`'s fire too. Candidate explanations, none
  tested: the model is keyed to a reference allele our contigs rarely match at Strict; porin loss presents as
  truncation or frameshift that a protein-level BLAST hit does not reach; or RGI treats this model
  differently from the other three. One run against a genome with a known `oprD` truncation would separate
  these.
- **AmpC is present only as presence/absence of a PDC allele** (639 homolog models, 99.7 % of genomes). There
  is no up-regulation channel, so the mechanism that actually matters clinically — derepression — is not
  representable, only the allele's identity.

---

## 4. What CARD calls in this cohort, and what kind of thing each call is

Determinants are built by [`determinant_landscape.py`](determinant_landscape.py) at the `family` grain, matching
[`card_rgi_ceiling.py`](../../engine/ref_catalogues/card_rgi_ceiling.py): a protein-homolog call is **acquired**
and keyed by its `AMR Gene Family`; a variant or overexpression call is a **mutation** and contributes one
feature per curated SNP. A variant-model call carrying no curated SNP is not a determinant — the gene is
intrinsic and only its mutant confers anything.

The calls fall into three groups that behave completely differently.

### 4a. Acquired genes — real, and strongly lineage-structured

`determinant_prevalence_by_st.csv`, % of each ST's genomes carrying the family:

| Family | 235 | 111 | 621 | 17 | 175 | 308 | other | ALL |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ANT(3'') | 76 | 42 | 92 | 1 | 9 | 7 | 9 | 19 |
| AAC(6') | 56 | 31 | 91 | 52 | 6 | 39 | 8 | 17 |
| ANT(2'') | 29 | 3 | 0 | 0 | **95** | 3 | 3 | 7 |
| OXA-2-like | 27 | 1 | 91 | 0 | 8 | 3 | 2 | 6 |
| OXA-10-like | 10 | 4 | 0 | 52 | 0 | 7 | 5 | 6 |
| VIM | 16 | 33 | 0 | 0 | 11 | 3 | 3 | 5 |
| CARB | 2 | 40 | 0 | 0 | 0 | 0 | 1 | 2 |
| GES | 17 | 0 | 0 | 0 | 1 | 2 | 1 | 2 |
| NDM | 1 | 0 | 0 | 0 | 0 | **30** | 3 | 3 |
| qnr | 2 | 1 | 0 | 0 | 0 | **32** | 4 | 4 |

These are genuine horizontally-acquired determinants, and they are the part of CARD that works here. But
their distribution is clonal — ST175 is nearly defined by ANT(2''), ST308 carries a distinct NDM + qnr +
AAC(3) + APH block, ST111 by CARB and VIM — so **carriage and lineage are confounded by construction**, and a
determinant model's in-distribution score partly reflects that. This is exactly what the held-out-ST
evaluation is for.

### 4b. Intrinsic families — allele identity is a lineage barcode

PDC (AmpC) is in 99.7 % of genomes and OXA-50-like in 99.4 %, so presence separates nothing. Their *alleles*
vary, and that variation is almost perfectly lineage-determined (`allele_by_st.csv`):

> **Reading the artifact.** Both families carry `kind = acquired` in
> `determinant_prevalence_by_st.csv`, because that column records the *model type* RGI used (protein
> homolog), not whether the gene is native to the species. "Intrinsic" here is a statement about prevalence
> — 99.7 % — read from `pct_cohort`. The same holds for the efflux families in §5.

| ST | top PDC allele | distinct PDC alleles | top OXA-50-like | distinct |
|---|---|--:|---|--:|
| 235 | PDC-35 (98 %) | 9 | OXA-488 (100 %) | 2 |
| 111 | PDC-3 (91 %) | 8 | OXA-395 (96 %) | 2 |
| 621 | PDC-5 (100 %) | 1 | OXA-914 (100 %) | 1 |
| 17 | PDC-8 (99 %) | 3 | OXA-50 (100 %) | 1 |
| 175 | PDC-1 (94 %) | 6 | OXA-50 (100 %) | 1 |
| 253 | PDC-34 (99 %) | 2 | OXA-488 (100 %) | 1 |
| 308 | PDC-19a (96 %) | 5 | OXA-488 (98 %) | 2 |
| *other* | PDC-3 (23 %) | **204** | OXA-494 (15 %) | **76** |

One to nine PDC alleles inside a main ST against 204 across the tail. **A per-allele one-hot therefore
carries lineage information whether or not that is intended** — which is the most likely reading of why the
allele-grain CARD ceiling scores well on a random holdout and collapses on a held-out ST (tobramycin: 0.843
random, 0.206 on ST155; `PROJECT_STATE.md` §3.10). Treat an allele-grain result as an upper bound containing
a lineage component, and the family grain as the more conservative read.

### 4c. Curated mutations — mostly near-fixed background

CARD's PsA mutation calls are dominated by polymorphisms carried by most of the species:
`nalC G71E` 92 %, `nalC S209R` 72 %, `basR L71R` 71 %, and `folP R228S` 99.7 % — the last from a *Neisseria
gonorrhoeae* model matching the PsA `folP` (`determinant_prevalence_by_st.csv`). Set those aside and little
is left: for the β-lactams the only curated mutations below 50 % prevalence are `nalC A186T` (8.3 %),
`ampR D135N` (1.5 %), `MexZ G195E` (2.3 %) and a handful of `MexR` alleles under 0.5 %.

Fluoroquinolones are the exception, and the only drug class where CARD's mutation channel does real work:
`gyrA T83I` at 41.8 % of the cohort, `gyrA D87N` 7.6 %, `parE A473V` 2.8 %.

---

## 5. How much of the phenotype a catalogue can reach at all

This is the quantity that bounds every determinant model, and it is independent of how one is fitted.
`explained_fraction.csv` gives, per drug, the share of resistant and of susceptible genomes carrying **any**
drug-relevant determinant, at several prevalence cuts.

**The cut is not a tuning knob, and the uncut row shows why.** With no cut at all, 100 % of resistant *and*
100 % of susceptible genomes carry a "drug-relevant determinant" for all ten drugs — because CARD classes the
intrinsic RND efflux families under every drug class, and every genome has them. An uncut coverage number is
therefore meaningless. Reporting the same quantity at several cuts keeps that choice visible in the artifact
rather than buried in a constant.

At the **< 50 % cohort-prevalence** cut (`explained_fraction.csv`, `cut = 0.5`):

| Drug | n R | n S | R acquired | S acquired | R mutation | S mutation | **R with nothing** |
|---|--:|--:|--:|--:|--:|--:|--:|
| ATM | 2,482 | 3,088 | 12.9 | 0.4 | 11.8 | 10.2 | **75.9** |
| IPM | 3,693 | 2,104 | 27.9 | 1.9 | 11.8 | 9.2 | **62.9** |
| MEM | 3,347 | 4,392 | 38.1 | 2.7 | 11.7 | 11.2 | **54.0** |
| FEP | 2,612 | 2,753 | 44.9 | 8.3 | 14.2 | 8.5 | **45.1** |
| TZP | 3,269 | 2,898 | 48.9 | 6.2 | 10.4 | 8.5 | **44.4** |
| CAZ | 3,556 | 3,936 | 44.2 | 8.0 | 15.8 | 7.2 | **44.0** |
| AMK | 1,358 | 4,956 | 64.1 | 20.1 | 1.0 | 2.4 | **35.6** |
| TOB | 1,979 | 3,672 | 71.2 | 6.4 | 7.7 | 0.1 | **28.5** |
| CIP | 4,467 | 2,716 | 5.4 | 0.3 | 76.0 | 17.6 | **23.0** |
| LVX | 2,300 | 1,875 | 7.7 | 0.4 | 78.3 | 17.5 | **20.4** |

Read down the last column: **CARD has nothing at all to say about three-quarters of aztreonam-resistant
genomes and roughly half to two-thirds of carbapenem-resistant ones.** The drugs it does reach, it reaches
by two different routes — acquired genes for the aminoglycosides (AMK 64 % of R against 20 % of S; TOB 71 %
against 6 %), curated mutations for the fluoroquinolones (CIP 76 % against 18 %).

The β-lactam and carbapenem mutation columns are the tell: R and S carriage are within a point or two of each
other (MEM 11.7 vs 11.2; ATM 11.8 vs 10.2), so that channel is contributing no separation whatever.

### What this does and does not license

It **does** bound a CARD-derived model from above, and the bound is tight: the AUROC of a determinant model
on a drug where 54 % of resistant genomes carry no determinant is limited by that, not by the estimator.

It **does not** establish what the missing explanation is. `oprD` loss, AmpD-mediated derepression and MexAB
up-regulation are the textbook candidates for exactly these drugs, and §3's coverage table shows CARD cannot
represent any of them — but *consistent with* is not *demonstrated by*. Deciding that needs a catalogue that
does call loss, which is what ARDaP is for (§6).

---

## 6. ARDaP

ARDaP (Madden et al. 2024, *Genome Med* 16:78) is *P. aeruginosa*-specific and calls gene loss, indels and
up-regulation, so it addresses precisely the gaps §3 identifies. Mechanics, the install, the re-derived call
rule and the run status are in `PROJECT_STATE.md` §3.9.

### 6a. What its calls predict, fitted — all eight drugs

⚠ **This is a score, not coverage.** §5's quantity bounds a catalogue from above whatever estimator is used;
this one says how far a particular catalogue, read a particular way, gets on held-out genomes. The two are
the pair §1 warns are constantly confused, and both are needed: a score below a model's is only interesting
once the coverage says whether the catalogue could ever have reached it.

**Method.** One column per catalogue call — `gyrA:Thr83Ile` for a change within a gene, `rmtF:present` for
an acquired gene, which has no variant — one-hot over every genome of the split table, so a genome ARDaP
never tagged is a row of zeros rather than a missing row. Then the head pinned for every read-out step
([`fit_lr.LOGREG_KW`](../../engine/segment_amr_lr/fit_lr.py): standardise, L2 logistic, `C = 1`, lbfgs, no
class weights), fit on `train` and scored on `holdout`, both resolved through `engine.splits.load_splits`.
It calls the identical `fit_one_segment` the per-node embedding screen calls, so **only the feature set
differs** between this and an embedding read-out. [`fit_catalogue_call_heads.py`](fit_catalogue_call_heads.py);
tables in `results/linear_heads/psa/<drug>/catalogue_call_head_auroc.csv`.

**Direction filter: `r i s`, the standard** (David, 2026-12-11). ARDaP tags each entry `<DRUG><direction>` —
`CIPr`, `CAZi`, `TOBs`. All three become features; the head is fitted, so an `s` column is free to take a
negative coefficient, and nothing here calls a genome I. `s` moves nothing above 0.007 on any drug and the
whole difference is `i` (`catalogue_effect_filter_decomposition.csv`): ceftazidime **+0.067** from its 16 `i`
determinants, led by `ampD` loss, and amikacin **+0.044** from three, which lift 25 holdout genomes out of
the all-zero tied block — 22 of them resistant. Drop those 25 and the `r` and `r+i` models are
indistinguishable (0.8098 against 0.8099).

**Three readings of the same determinants on one holdout**
(`results/linear_heads/psa/catalogue_vs_finetune_by_drug.csv`). `ARDaP Level` is the catalogue's own score;
`fitted head` is the method above; the fine-tune columns are the PsA-only v2 arms, and per drug the three are
scored on the identical genomes (holdout `n` and `n_R` match the fine-tune's own exactly).

| drug | n (R) | calls | ARDaP Level | fitted head | fine-tune, binary | fine-tune, censored MIC |
|---|---|--:|--:|--:|--:|--:|
| ciprofloxacin | 1,393 (882) | 50 | 0.8665 | **0.8826** | 0.8659 | 0.8559 |
| tobramycin | 1,092 (382) | 56 | 0.8820 | 0.8833 | **0.9406** | 0.9321 |
| imipenem | 1,122 (694) | 101 | 0.8368 | 0.8454 | **0.9152** | — |
| amikacin | 1,200 (258) | 52 | 0.8069 | 0.8215 | **0.8946** | — |
| meropenem | 1,507 (645) | 109 | 0.8192 | 0.8506 | 0.8809 | **0.8994** |
| piperacillin-tazobactam | 1,199 (648) | 126 | 0.7361 | 0.7659 | **0.8601** | — |
| ceftazidime | 1,472 (682) | 160 | 0.7934 | **0.8304** | 0.8268 | 0.8421 |
| cefepime | 1,019 (511) | 140 | 0.7231 | 0.7176 | **0.8204** | — |

**Ciprofloxacin is the only drug where the catalogue beats the model**, by +0.017 over the binary arm and
+0.027 over the censored-MIC arm. Ceftazidime edges the binary arm by +0.004 and loses to the MIC arm.
Everywhere else the fine-tune leads by 0.03 to 0.10.

**Fitting buys very little over ARDaP's own scoring** — +0.001 (tobramycin) to +0.037 (ceftazidime), and on
cefepime it *loses* 0.006, which on 140 sparse columns, 3,343 train genomes and 276 holdout carriers reads as
overfitting rather than as a property of the catalogue. *Hypothesis, not a result:* if learning a coefficient
per determinant on four thousand genomes adds under 0.04, then what limits a catalogue arm is which
determinants are in it — §5's quantity — and not how they are weighted. Re-weighting this catalogue would not
close the gap to the fine-tune.

⚠ **ARDaP's per-hit weights are a three-level code, not graded effect sizes.** Over the whole tag table they
take four values: `r` = 100 (all 51,511 rows), `i` = 50 (two entries 100), `s` = −50 or −45. Its Level is
therefore `100 × (r hits) + 50 × (i hits) − ~47 × (s hits)`, an unfitted equal-weight count of determinants in
three classes. **Measured consequence:** putting those weights into the design matrix instead of a 1 changes
nothing — |Δ holdout AUROC| ≤ 0.0007 on all eight drugs — because a constant multiplier per column is absorbed
by the head's scaler. The catalogue's own numbers can differ from a one-hot only when used unfitted.

**The individual calls.** The same run scores each call alone and each gene's calls together, so a single
mutation is testable on its own. Carriers in the holdout are in brackets.

| drug | calls | best single call (holdout carriers) | best gene (its calls) |
|---|--:|---|---|
| ciprofloxacin | 50 | `gyrA:Thr83Ile` 0.825 (609) | `gyrA` 0.849 (9) |
| imipenem | 101 | `oprD:loss` 0.773 (445) | `oprD` 0.784 (22) |
| meropenem | 109 | `oprD:loss` 0.731 (567) | `oprD` 0.736 (24) |
| tobramycin | 56 | `aac(6')-Ib-cr:present` 0.692 (148) | `aac(6')-Ib-cr` 0.692 (1) |
| amikacin | 52 | `aac(6')-Il:present` 0.600 (58) | `aac(6')-Il` 0.600 (1) |
| ceftazidime | 160 | `ampD:loss` 0.563 (110) | `ampD` 0.571 (12) |
| piperacillin-tazobactam | 126 | `PA3170:loss` 0.558 (93) | `PA3170` 0.558 (1) |
| cefepime | 140 | `blaNDM-1:present` 0.534 (37) | `ftsI` 0.543 (15) |

Second and third place, where they are worth naming: ciprofloxacin `parC:Ser87Leu` 0.723 and
`aac(6')-Ib-cr:present` 0.598; tobramycin `ant(2'')-Ia:present` 0.592; ceftazidime `blaVIM-2:present` 0.541;
meropenem and imipenem `blaOXA-2:present` 0.564 and 0.542. Every other call on every other drug is under 0.55.

The fluoroquinolone and carbapenem rows have one call carrying nearly everything the catalogue achieves —
`gyrA:Thr83Ile` alone is within 0.058 of all fifty ciprofloxacin calls, `oprD:loss` within 0.072 of all 101
imipenem ones. The β-lactam and aminoglycoside rows have no such call: their best is 0.53–0.69 and the arm's
score is assembled from many low-prevalence determinants. *Hypothesis:* the catalogue closes on the model
where one determinant dominates, and falls behind where resistance is spread thin — which is the opposite of
where a sequence model would be expected to struggle.

### 6b. The coverage tables — still to be filled in

This section should also hold the same four tables as §3–5, built by the same
[`determinant_landscape.py`](determinant_landscape.py) from an ARDaP-supplied `Sample | feature | kind |
drug_classes` frame, so the two catalogues are read identically. The questions it should answer:

1. Does ARDaP's loss channel close the unexplained fraction in §5, and on which drugs?
2. How much of what it adds is `oprD` loss specifically, against AmpC derepression and efflux?
3. Are its calls as lineage-structured as CARD's acquired genes (§4a), or do they cut across STs?
4. Where the two catalogues disagree on a genome, which one tracks the phenotype?

---

## 7. Attribution — the documents, and what each holds

The third reading, and the only one with live work behind it. The fine-tunes' integrated-gradients
attributions, with gene identity from a Nuna build on the PsA cohort, say what the *model* keys on. That work
has its own documents; this section is the index to them and not a copy of them. Status, numbers and what is in
flight are `PROJECT_STATE.md` §3.9, never here.

⚠ **`results/IG_attribution/` is git-ignored**, so the three paths below are paths and not links — they resolve
in a working checkout and in no fresh clone. The code behind them is tracked, and is linked.

- **The method of record** — `results/IG_attribution/ig_attribution_variant_group_method.md` (v0.3,
  2026-12-10; **§6 added 2026-12-11**). The two different questions attribution can be asked and why they need
  different machinery; why neither ablation nor substitution answers the second; the score (the mean of the
  upper k-means cluster of a node's carriers, in logits); the test (one-sided Fisher on that node's own
  carriers, Benjamini–Hochberg over every node analysed); and the argument behind each choice. Its open
  questions — the BH family, a lineage correction, the lower tail, a within-genome-scaled score — are David's,
  and are still open.
  - **Its §6 is the per-node linear-head check**, and is the first place to read on whether the model is shown
    the determinants at all. One head per Nuna node on one gene's vector, ciprofloxacin holdout: on ESM-C
    input vectors *gyrA* ranks **1st of 7,724** and *parC* 2nd, with *gyrA* the only node clearing 0.80; on
    frozen never-fine-tuned Bacformer vectors **seven of *gyrA*'s chromosomal neighbours outrank it**, and the
    whole top 20 falls inside four loci. §6.3 states what that does and does not imply for the method above,
    and proposes one test it deliberately does not run.
- **The hits, four drugs** — `results/IG_attribution/psa/hits_across_drugs_and_against_ardap.md`. Ceftazidime,
  ciprofloxacin, meropenem and tobramycin on the arm B censored-MIC fine-tunes: hits per drug, neighbouring
  nodes and the loci they form, nodes hit under more than one drug, **ARDaP's calls mapped onto Nuna nodes and
  the hits set against them**, and per-drug pick-up beside each model's AUROC. ⚠ Generated by
  `report_hits_across_drugs_and_against_ardap.py`, so a hand edit to it is lost at the next run.
- **The per-drug hit tables** — `results/IG_attribution/psa/p95_upper_centroid_hits.md`, each with the p95 cut
  it used, ordered by PAO1 number and then by effect size.

**The code, all tracked.** [`gene_attribution.py`](../../engine/explain/gene_attribution.py) computes the
per-protein attributions (`--method integrated_gradients` for the runs those documents report; ablation is the
flag's default), [`select_attribution_cohort.py`](../../engine/explain/select_attribution_cohort.py) draws and
pins the cohort, [`annotate_attributions.py`](../../engine/explain/annotate_attributions.py) puts gene identity
and catalogue membership on each row, [`attribution_statistics.py`](../../engine/explain/attribution_statistics.py)
carries the per-gene statistics and the lineage control, and
[`verify_store_alignment.py`](../../engine/explain/verify_store_alignment.py) checks the positional join every
gene-level claim rests on — that embedding row *i* really is protein *i*. The PsA runner is
[`run_pa_attribution.sh`](scripts/run_pa_attribution.sh).

**A second method is in flight and is in none of those documents yet**: substitution — replace one node's
protein embedding with a donor's and read the change in the model's output
([`substitute_wt_protein.py`](../../engine/explain/substitute_wt_protein.py)). The prior question it was paired
with — whether the signal is in the embedding at all — has been run and is written up as §6 of the method
document above; the per-node heads are
[`per_segment_lr.py --segment-type node`](../../engine/segment_amr_lr/per_segment_lr.py), driven by
[`run_pa_node_linear_heads.sh`](scripts/run_pa_node_linear_heads.sh). `PROJECT_STATE.md` §3.9.

The comparison this document is structured for:

1. Do attributions concentrate on the loci the catalogues call — and on which of the two?
2. On the drugs where the model beats the catalogue ceiling most (IPM, MEM), does it attribute to the loci
   §3 says CARD cannot see? That is the test that would turn §5's "consistent with" into evidence.
3. Do attributions land on lineage markers — the PDC/OXA-50 alleles of §4b — rather than on mechanism? The
   per-ST tables here are the reference for deciding that, since a locus can be both.

⚠ **The ordering trap.** Attributions are computed on a trained model, so they inherit whatever that model
learnt, lineage included. An attribution landing on a catalogue gene is not independent confirmation that the
gene is causal; it is evidence about the model. Keep the three readings separate when reporting them.

---

## 8. Caveats

- **Every table outside §6a is descriptive and whole-cohort.** Nothing in §§2–5 is fitted and nothing is
  held out, so nothing there is a performance claim; the CARD fitted numbers are in `PROJECT_STATE.md` §3.10.
  **§6a is the exception** — it is fitted on `train` and scored on `holdout`, so every number in it is tied
  to the PsA-only v2 split tables and a new holdout invalidates all of them.
- **§6a's drug set is the eight ARDaP shares with us.** Aztreonam and levofloxacin have no ARDaP tags, so
  they appear in §5 and not in §6a.
- **Prevalence is not penetrance.** A determinant carried by 95 % of one ST's genomes says nothing on its own
  about whether it causes that ST's resistance.
- **The drug → CARD-class map is a pharmacological judgment**, set in
  [`card_rgi_ceiling.py`](../../engine/ref_catalogues/card_rgi_ceiling.py) `DRUG_CARD_CLASSES` and reused here.
  It is a review point, not a fact.
- **RGI's `Antibiotic` column is empty in all 553,707 calls**, so drug membership rests on `Drug Class` alone.
- **Perfect and Strict hits only** — no Loose, no nudge. A catalogue can under-call but not over-call, so the
  unexplained fractions in §5 are upper bounds on what CARD misses, and the coverage is a lower bound.
- **Labels are the EUCAST v15 re-call** of each genome's MIC (`PROJECT_STATE.md` §6, 2026-11-18). The ST
  resistance rates move with that rule, not only with biology.
- **Resistance rates per ST are whole-cohort**, independent of any split, so they survive a change of holdout.
  The ceiling AUROCs in `PROJECT_STATE.md` §3.10 do not.

---

## 9. Reproducing the tables

```bash
python -m bacpredict.apps.pa.determinant_landscape \
  --calls-dir   $AMR/processed/paeruginosa_cabbage_v2/card_rgi \
  --cohort-csv  $AMR/processed/paeruginosa_cabbage_v2/genomes/bakta_annotation.csv \
  --qc-csv      $AMR/processed/paeruginosa_cabbage_v2/genomes/genome_qc.csv \
  --splits-dir  $AMR/processed/cross_species_psaonly_v2/splits \
  --card-json   $AMR/raw/card/v4.0.2/card.json \
  --out-dir     $AMR/processed/paeruginosa_cabbage_v2/determinant_landscape
```

Single-process and CPU-only; it runs in well under a minute on a login node. Inputs and their md5s are
recorded in the output's `manifest.json`.

§6a, from the repo root, with both its inputs local (the ARDaP tag table and the split tables); it needs no
cluster and takes about two seconds a drug:

```bash
for d in ciprofloxacin tobramycin imipenem amikacin meropenem \
         piperacillin-tazobactam ceftazidime cefepime; do
  python -m bacpredict.apps.pa.fit_catalogue_call_heads \
    --hit-tags results/IG_attribution/psa/ardap/inputs/ardap_hit_tags.parquet \
    --drug "$d" \
    --split-table "results/IG_attribution/psa/inputs/splits/${d}_split.csv" \
    --out "results/linear_heads/psa/$d/catalogue_call_head_auroc.csv"
done
```

Each run writes a manifest recording the direction filter it used, so a table built under a different filter
is identifiable rather than indistinguishable. The RGI calls behind it are label-free, so a new holdout does not
invalidate anything in this document — only §3.10's fitted numbers.
