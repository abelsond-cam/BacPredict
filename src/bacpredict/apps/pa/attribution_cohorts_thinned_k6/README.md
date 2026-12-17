# Attribution cohorts for the k6-thinned arm

**Not a sample.** `attribution_cohorts/` holds 300-genome stratified samples drawn by
`engine/explain/select_attribution_cohort.py`. This directory holds the *whole* retained holdout of
a thinned arm, selected by a rule rather than a seed, and is pointed at with `PA_COHORT_DIR`:

```bash
PA_COHORT_DIR=$REPO/src/bacpredict/apps/pa/attribution_cohorts_thinned_k6 \
PA_MODELS=.../thinned_random_holdout/psaonly/sketchlib_prune_k6/models/censored_interval \
  bash src/bacpredict/apps/pa/scripts/run_pa_attribution.sh submit ciprofloxacin
```

**Why the holdout needs thinning at all.** The k6 arm thins *train* and *validate* to one
representative per sketchlib k6 g0.7 cluster and leaves the holdout whole — its split manifest says
so: *"holdout and holdout_st rows are all kept; thinned_keep flags the representatives in every
split"*. So the model is scored on all 1,393 genomes, and 635 of them are clonal near-duplicates of
another holdout genome. The variant-group screen's Fisher test counts carriers as independent, so
attributing the unthinned holdout would inflate every arm by whatever the cohort's clonal structure
happens to be. `thinned_keep == 1` gives each cluster one vote: **758 genomes, 468 R / 290 S,
271 distinct STs**.

⚠ The flag is **per drug** — each drug has its own thin list — so a cohort here is only valid for
the drug it is named after.
