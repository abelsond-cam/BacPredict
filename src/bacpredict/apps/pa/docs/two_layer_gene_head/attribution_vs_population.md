# Attribution against population structure: a p-value for every node

**Status: not started.** This is a brief for a dedicated agent, written 2026-12-18 at David's direction
("I agree with them in theory. But I think it is a big, big, job. Requiring dedicated agent… We will come
back to it"). Nothing here has been run, and no decision in §5 has been taken. State and numbers live in
`PROJECT_STATE.md` §3.11; the model's design and history are in
[`../../gene_subset_prediction_methods.md`](../../gene_subset_prediction_methods.md) §14–15.

---

## 1. Why the model cannot answer this itself

The two-layer gene head gives one weight per gene. At the chosen penalty it keeps 97 of 14,007 and zeroes
the rest, and those weights are **not inferential quantities**: they are shrunk towards zero, carry no
standard error, and among correlated genes the lasso keeps one and zeroes its partner — so a gene with no
weight is not a gene with no effect. The *parC* case makes this concrete. It has the second-largest score
spread of any gene (sd 1.54) and almost no coefficient (+0.044); the fit is reading it as nearly redundant
given *gyrA*, with which its determinant travels. A reader who takes the weight table gene by gene will be
wrong about *parC*, and will not know it.

The quantity the fit *does* report well is worth stating, because it is the thing a marginal test would
miss. **A gene's contribution is `weight × sd`, and the two factors trade off.** *gyrB* has the largest raw
coefficient of any gene (+1.045) and the 10th-smallest spread (0.402): the model is saying that *gyrB*'s
embedding varies little across genomes, and that where it does vary the change matters a great deal. Its
solo out-of-fold AUROC is 0.554, barely above chance. **A marginal test would rank *parC* far above *gyrB*;
the joint fit does the reverse** (3rd against 13th). Any inference we build has to be able to say which of
those two readings it is making.

## 2. Three different questions, which must not be conflated

| question | null hypothesis | what it answers |
|---|---|---|
| **marginal** | gene *g*'s sequence carries no association with resistance | is this gene involved at all? |
| **conditional** | gene *g*'s coefficient is zero with all other genes in | does it add beyond the others? |
| **selection** | gene *g* entered the lasso path no earlier than chance | is its place in the ranking real? |

David's direction (2026-12-18): **both the marginal and the conditional, reported side by side.** The
marginal is the independent check on the lasso's 97; the conditional is the lasso's own claim made
testable. The selection question is a third thing and is not required.

## 3. Three obstacles

1. **The genomes are not independent.** 2,429 k6 train genomes in **741 lineage units** (598 typed STs plus
   143 untyped genomes, each its own unit); the largest ST holds 183. An uncorrected test will be badly
   inflated. This is the ordinary bacterial-GWAS problem and it is unavoidable — it is a property of the
   cohort, not of the parked stability experiment.
2. **The layer-1 score is itself fitted.** Testing a fitted predictor naively understates its uncertainty.
   The scores in hand are **cross-fitted out of fold** (5 folds, seed 1), which largely answers this — the
   same property that makes the stacking honest — but the test is then on *the score*, not on the gene's
   960 dimensions, and a gene whose head picked a poor direction will be under-powered.
3. **14,007 correlated tests.** Bonferroni at 0.05/14,007 = 3.6 × 10⁻⁶ is valid but far too strict when
   co-inherited nodes move together. The effective number of independent tests should be estimated, or the
   threshold taken from permutation (§4.2).

## 4. The ladder, cheapest first

### 4.1 Lineage-corrected marginal test per node — the first thing to build

For each of the 14,007 nodes, a 1-df score test of its out-of-fold layer-1 logit in a model that already
holds a lineage term: either MDS components of the sketchlib distance matrix as fixed effects, or a kinship
random effect, as `bac_pyseer` does for unitigs. 14,007 univariate fits on a matrix already written.
**Minutes of CPU.** It does not depend on the lasso at all, which is what makes it a genuine check on the
97 rather than a restatement of them.

### 4.2 Calibrate by permuting labels within lineage

The test is cheap, so ~1,000 permutations are affordable. They give the genomic-inflation check (λ,
stratified by prevalence band, per the project's GWAS calibration protocol) **and** a family-wise threshold
that respects the correlation between nodes — strictly better than Bonferroni here. Within-lineage
permutation is the move that was decisive in the pyseer invasion work; see root `CLAUDE.md`.

### 4.3 The conditional question: multi-split p-values

Meinshausen, Meier & Bühlmann (2009). Repeat B times: split train; select with the lasso on one half; fit
an unpenalised logistic on the other half using only the selected genes (with the lineage term still in);
take those p-values, Bonferroni-correct within the split by |S|, assign 1 to unselected genes; aggregate
the B series by their quantile rule. Valid family-wise control, a p-value for all 14,007, and it reuses the
resample driver (`run_pa_gene_subset_heads.sh stability`) almost unchanged.

### 4.4 If the marginal test is under-powered: test the whole 960-dim block

A kernel/variance-component test (SKAT-style): does similarity in gene *g*'s embedding predict similarity
in phenotype, beyond genome-wide relatedness? One p-value per node from a known null (a mixture of χ²), no
reliance on layer 1 having found the right direction, and an absent gene contributes zero similarity
naturally. Because 960 < 2,429 the eigen-decomposition is done in the 960-dim space; **a few CPU-hours, the
same order as one layer-1 run.** This is the formally cleaner object: it tests the gene, not a summary of
it.

### 4.5 Heavier, named but not recommended as a starting point

- **Debiased (desparsified) lasso** — a p-value for every coefficient from one fit, which is literally the
  ask. Needs an approximate inverse of a 14,007² Hessian (nodewise lasso, or the Javanmard–Montanari
  program), and the logistic theory is less settled than the Gaussian.
- **Model-X knockoffs** — FDR control over the whole set and the only method here that confronts the
  *gyrA*/*parC* substitution problem directly, but it needs a model for the joint distribution of the
  scores, which the lineage structure makes hard.
- **Permuting labels and rerunning the whole pipeline** — airtight, and it tests the procedure we actually
  run, structure included. About 80 CPU-hours per 100 permutations.

## 5. Decisions still open

1. **Lineage correction:** MDS fixed effects or a kinship random effect, and how many components. `pyseer`
   supports both; this cohort has never been run through either.
2. **What the marginal test takes as the gene:** the out-of-fold logit (§4.1) or the 960-dim block (§4.4).
   Cheapest is to start with the logit and escalate only if it looks under-powered.
3. **Multiplicity:** permutation-derived family-wise threshold, Benjamini–Hochberg, or an effective-number-
   of-tests correction from the score correlation matrix.
4. **Whether to extend past ciprofloxacin** once the nine other PsA drugs' fits exist.

## 6. Inputs that already exist

All under `$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/` unless said otherwise
(`$AMR` = `/nfs/research/jlees/abelson/amr_prediction` on Codon).

| artifact | what it is |
|---|---|
| `splits/ciprofloxacin_split.csv` | the cohort and the `st_key` lineage units; read through `engine.splits.load_splits`, never directly |
| `gene_subset_heads/layered_gene_head/per_node_cross_fit_logits_ciprofloxacin_c0.001.npz` | the layer-1 scores: 4,545 genomes × 14,007 nodes, float32, out of fold on train |
| `gene_subset_heads/layered_gene_head/lasso_allgenes_layered_gene_head_weights_ciprofloxacin.csv` | the 97 genes and their weights, to compare against |
| `gene_subset_heads/gene_stability/lasso_allgenes_fine_..._entry_order_ciprofloxacin.csv` | the fine path's 48 genes and their order of entry |
| `$AMR/processed/psa_genome_neighbours/sketchlib/sketchlib_dists.npz` | sketchlib core + accessory distances, 9,017 genomes; the source for MDS or kinship |
| `$AMR/processed/esm_with_pseudogenes/` | the ESM-C store, if the 960-dim block test is built |
| `src/bac_pyseer/` | the repo's existing GWAS machinery: kinship, LMM, sharded fits |

## 7. Cautions to carry into the write-up

- **A p-value answers "is it associated", never "is it causal."** With co-resistance and clonal MDR
  plasmids in this cohort, a perfectly calibrated p-value for the IS6100 transposase (node 6262, 4th by
  effect size) would still make it a marker, not a mechanism.
- **Negative weights are the hardest to interpret** — *mnmG*, *polA*, *ndk*, PA0267 among the top 20. A
  negative coefficient can be correcting another gene's score rather than acting itself.
- ***mexZ* ranks high with no ARDaP ciprofloxacin call at all.** Whatever the inference says about it, the
  catalogue offers no prior.
- **Two genes will test the method before it tests the genes:** *gyrB* (big coefficient, small spread,
  near-chance marginal) and *parC* (big spread, no coefficient, strong marginal). A method that cannot
  separate their two stories is not yet ready.
