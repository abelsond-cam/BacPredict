# BacPredict — project state

> **2026-12-18 @ this commit (`run-on-codon`) — §3.11's gene-stability runs A, B and C only**: every figure read in session from the run's own artifacts in `gene_subset_heads/gene_stability/` (`lasso_allgenes_{fine,stfolds,r0..r9}_layered_gene_head_*_ciprofloxacin.csv`, `gene_selection_frequency_ciprofloxacin.csv`, `gene_stability_readouts_ciprofloxacin.csv`, `st_resample_masks_ciprofloxacin.*` and each layer-1 manifest); gene names joined in session from `results/IG_attribution/psa/annotation/`. The ST-folds gate was run in session against the layer-1 matrix of record. **Not checked:** no number here was recomputed independently from fresh code; the verifier subagent was stopped by the model provider's safeguards earlier in this work and was not retried.
>
> **2026-12-18 @ this commit (`run-on-codon`) — §3.9's IG variant-group screen v0.5 only**: the method change is David's (§6); the engine now implements it (`engine/explain/{variant_group_screen,attribution_config}.py`, 181 tests pass, ruff clean). The 12-hit table and every count in §3.9's v0.5 block were read in session from `results/IG_attribution/psa/node_wt_baseline/k6/screen_v05_core95/{ciprofloxacin_node_variant_group_test.csv,ciprofloxacin_variant_group_summary.json}`, written by that engine run. **Checked:** the engine's output reproduces the out-of-engine recompute under `screen_v04_core95/floor_p50/` to 1.8 × 10⁻¹⁵ on the geometric mean and bit-identically on p, padj and both within-ST columns, and its p, padj, `high_mean` and arm counts are **unchanged from the v0.4 run** — only the floor and the ordering moved; arms and arithmetic means were recounted from the per-genome parquet against the node table for all 5,223 divided nodes, and the Fisher p recomputed from that recount for all 12 hits. The prevalence-band cuts were verified against `annotation/pa9k_locus_names.csv`, which is not in the repository. **Not checked:** no number was recomputed by a second agent from fresh code, the literature reading of the non-canonical hits is unverified, and the mechanism hypothesis in the block is explicitly untested. A latent misalignment in the summary JSON (`bh_largest_passing_p` and the floor read off a re-sorted frame with pre-sort masks) was found and fixed in the same change.
>
> **2026-12-18 @ this commit (`run-on-codon`) — §3.11's direction at Checkpoint 2 and two reads only**: David's decisions (layer 2 a lasso; the joint group lasso parked) recorded from the session; the all-gene lasso's path read in session from `lasso_allgenes_layered_gene_head_path_ciprofloxacin.csv`, and the sequence-type counts of the k6 train genomes computed in session from `splits/ciprofloxacin_split.csv`. **Not checked:** neither read was recomputed independently, and no fit was run.
>
> **2026-12-17 @ this commit (`run-on-codon`) — §3.11's sixth C₁, elastic net, two refits and joint group lasso only**: every figure read in session from `all_arms_layered_gene_head_{table,paired_bootstrap}_ciprofloxacin.csv` (306 and 186 rows), the per-arm `*_layered_gene_head_weights_ciprofloxacin.csv`, `all_arms_joint_group_lasso_{table,paired_bootstrap}_ciprofloxacin.csv`, the two `joint_*_joint_group_lasso_{path,weights}_ciprofloxacin.csv` and their manifests, `node_blocks_ciprofloxacin/{manifest,verification}.json`, and `sacct`. Checked: the 120 rows of Checkpoint 1 are reproduced exactly by the refit over six matrices; the block store rebuilds layer 1's logits for six nodes within 5 × 10⁻⁷; every joint path point meets the optimality conditions of the whole problem within 10⁻³ of λ, in float64, from the blocks, over every gene; the joint solver and skglm's dense solver keep the same genes at all three reference points of the 100-gene path. **Not checked: no number here was recomputed independently from fresh code.** The verifier subagent was stopped by the model provider's safeguards earlier in this session and was not retried. Gene names were joined in session from the annotation tables under `results/IG_attribution/psa/annotation/`, which are not in the repository.
>
> **2026-12-17 @ this commit (`run-on-codon`) — §3.11's two-layer gene head only**: every AUROC, strength and gene count read in session from `all_arms_layered_gene_head_table_ciprofloxacin.csv`, the bootstraps from `all_arms_layered_gene_head_paired_bootstrap_ciprofloxacin.csv`, the kept genes from the two all-gene `*_weights_ciprofloxacin.csv`, and the run facts from each matrix's manifest and `sacct`. Checked: the three gates of the methods doc §14.7 on the full C₁ = 0.01 matrix; the C₁ = 1 matrix against the per-node screen of record over all 7,729 shared nodes; every lasso point refitted by a second solver. **Not checked: the layer-2 numbers were not recomputed independently from fresh code** — the verifier subagent started for it was stopped by the model provider's safeguards before it ran anything. Gene names were joined in session from the BacAtlas locus-name and PAO1 PA-number tables under `results/IG_attribution/psa/annotation/`, which are not in the repository.
>
> **2026-12-17 @ this commit (`run-on-codon`) — §3.11's CARD-hit-against-node-prevalence read-out only**: every figure read in session from the run's own artifacts in `paeruginosa_cabbage_v2/card_node_prevalence/` (`card_calls_by_node_prevalence_band.csv`, `accessory_acquired_floor_summary.csv`, `join_check.json`, `contig_map_check.json`), written by `apps/pa/card_hits_by_node_prevalence` at `0240612` / `aa3c153`. **The join is verified, not assumed**: each genome's GFF3 contig map must rebuild that genome's store bucket for bucket before a call is placed through it (0 of 9,044 failed; 200 of 200 checked again on a sample), and *gyrA* reads back on its independently verified node 1762 in 99.90 % of 3,932 calls. **An earlier run of the same code was wrong and its numbers are withdrawn** — it derived `contig_idx` from the contig number, which is ascending but not contiguous, and so placed calls on the wrong gene in the genomes with a gap (199 of 200); it is recorded in §3.11 beside the corrected figures rather than deleted. The accessory/acquired line (`protein homolog model`, carrier prevalence under a cut) is a choice, so the summary reports four cuts and the headline holds at all of them. **Not independently re-verified by a second agent**, and the two-layer head's own AUROCs beside it are the existing records, not re-measured. Nothing else re-verified.
>
> > **2026-12-17 @ this commit (`run-on-codon`) — §3.11's within-class permutation null of the two-gene gain only**: every figure read in session from `two_gene_permutation_null_ciprofloxacin.csv` and its manifest (2,000 permutations, seed 0, the penalties of the decomposition of record). The run refits the decomposition before permuting, and **all 14 float columns it shares with `two_gene_decomposition_ciprofloxacin.csv` matched that file exactly** (largest absolute difference 0.0 over six rows), so the null sits on the fits already of record; that file was not overwritten. The null's calibration is a unit test, not an assumption: on cohorts built conditionally independent it is centred on the observed stack and covers at its rate, on a built suppressor it assigns the whole gain to dependence, and on a built rare marker independent of the strong gene it assigns the whole gain to the marker's own distribution. The catalogue 2×2 was counted in session from `ardap_hit_tags.parquet` through `catalogue_call_matrix` over the k6 universe read through `load_splits`, and is **not written to an artifact**; its margins agree with the coverage already of record (2,092 *gyrA*-call and 151 *gyrB*-call carriers, 2,829 resistant, 727 resistant with neither). **Not independently re-verified by a second agent.** Nothing else re-verified.
>
> **2026-12-17 @ this commit (`run-on-codon`) — §3.11's Stage C gene-subset fine-tunes, and the naming and split of the two-gene gain, only**: the four arms' holdout and `test_thinned` AUROCs read in session from `readout_binary_gene_subset_pools.csv`, written by `engine.finetune.score_thinned_holdout` at `8df38a8` from each arm's `eval_scores.npz`; ST155, the pooled node ids and the run configuration from each arm's `results.json`; epochs and losses from each `trainer_state.json`; chain states from `sacct`. **All twelve AUROC cells (four arms × holdout, `test_thinned`, ST155) were then recomputed in session with fresh code** straight from the `.npz` files and the k6 split table's `split` and `thinned_keep` columns, and every one matched to four decimals, with the score files' genome sets equal to the table's holdout (1,393) and `holdout_st` (123). The paired bootstrap intervals were computed in session with inline code — 2,000 resamples of the read-out's genomes, seed 0, the same genomes and labels asserted for both arms — and are **not written to an artifact**. The three-way split of the two-gene gain is arithmetic on the decomposition table already of record, re-derived in session with `scipy.stats.norm`; nothing in it is a new measurement. **One seed per arm; not independently re-verified by a second agent**; the Phase 1c whole-genome figures beside the arms were re-read from that model's `eval_scores.npz` by the same scorer, not re-trained. Nothing else re-verified.
>
> **2026-12-16 @ this commit (`run-on-codon`) — §3.11's two-gene decomposition only**: every quantity read in session from the decomposition's own CSV, which is written by one run over both representations on one split table, so the per-gene and joint fits share their train set by construction. The identity the decomposition rests on — that the joint logit is the sum of the two per-gene partial scores — is a unit test against a refitted concatenation, and the two discriminators quoted are pinned on synthetic cohorts built to be complementarity and textbook suppression respectively. **Two diagnostics were found wrong and withdrawn rather than reported**: the sign of ρ (it inherits the arbitrary orientation of a near-chance solo fit) and `auroc_a_joint` vs `auroc_a_solo` (a partial score rescaled has the same ROC, so it moved 0.003 on a cohort built to be textbook suppression). **Not independently re-verified by a second agent.** Nothing else re-verified.
>
> **2026-12-16 @ this commit (`run-on-codon`) — §3.11's ARDaP one-hot arms only**: the eight AUROCs read in session from each arm's own CSV, the call columns and per-call carrier counts from each `*_manifest.json`, and the per-gene coverage recomputed in session from `catalogue_call_matrix` over the k6 universe read through `load_splits`. ARDaP coverage was checked against `ardap_calls.parquet`: **all 4,545 universe genomes were called**, so an untagged genome is a no-hit and its zero row is a negative, not a missing value — the arm refuses to run otherwise. Every bootstrap was computed in session with `paired_arm_bootstrap`, which asserts the two arms scored the same genomes with the same labels before resampling. BLAS threads pinned to 1 for every job here and for the concat arms they are set against. **Not independently re-verified by a second agent.** Nothing else re-verified.
>
> **2026-12-16 @ this commit (`run-on-codon`) — §3.11's concatenation arms only**: the four AUROCs read in session from each arm's own `*_set_mean_lr_ciprofloxacin.csv`, and the selected `C` from the `c` / `c_selected_on` columns the same files carry. The paired bootstrap was computed in session from the arms' `*_set_mean_scores_ciprofloxacin.npz` — 2,000 resamples of the genome index, the same genomes for both arms of each pair, asserted equal by sample id and by label before resampling. BLAS threads were pinned to 1 for all four jobs, so the comparison does not inherit the ±0.001 thread spread recorded below; the pinned-`C` arms it is set against were **not** re-run under that pinning, so the 0.8775 → 0.8832 comparison carries that spread. **Not independently re-verified by a second agent.** Nothing else re-verified.
>
> **2026-12-16 @ this commit (`run-on-codon`) — §3.11's Stage A gene-subset arm only**: every AUROC read in session from the arms' own collected CSV and cross-checked against each arm's `*_manifest.json` (node ids, store path, split-table md5, ranking md5, git sha) and its `*_scores_*.npz`; the holdout AUROC of `pool_gyra` recomputed from that npz and matched the CSV to every digit. Split sizes read through `load_splits` on the k6 table itself and matched §3.11's recorded counts exactly (train 2,429 · validate 600 · holdout 1,393 · `test_thinned` 758 · ST155 123). The per-node ranking's ranks and prevalences computed in session from the ranking CSV. **The thread-count finding is a measurement, not an inference**: one fit varied only by `threadpool_limits` over 1/2/4/8 threads, after float32-vs-float64 and universe composition were each tested and returned bit-identical probabilities. **Not independently re-verified by a second agent**, and the Phase 1c fine-tune AUROCs quoted beside the arms are the existing records, not re-measured. Nothing else re-verified.
>
> **2026-12-16 @ this commit (`run-on-codon`) — ciprofloxacin's three chains, and the GPU account scope only**: the account cap read from `sacctmgr show qos gpu_queues` (`MaxTRESPerAccount`) and its membership from `sacctmgr show assoc account=jlees`; the GPU inventory from `sinfo -p gpu -N`. Stage A/B states from `sacct`, and the loss, AUROC and resume lines from the `overfit` stage's own output, which greps link 2's log. Each running chain's train size, patience, evaluation cadence and pinned base revision read from its own log; the out_root and link ids from each `chain_jobs.txt`; arm i's untouched Phase 1c `results.json` from its mtime. The GPU-hour columns are the projections already of record, not measurements. **The measured step rates (2.92 and 3.76 s/it) are the first few steps of two runs, not a run average.** Nothing else re-verified.
>
> **2026-12-16 @ this commit (`run-on-codon`) — arm ii's banded tables and the two driver defects only**: the band defect found by reading the built table (Acinetobacter at PsA's rate to the decimal) and confirmed against the module's CLI; the seed defect found by comparing the driver's build with the scratch build of the same size and then read from `split_manifest.json` for all four `*_embeddable` directories. The fix verified by reproduction, not by inspection: at seed 0 the driver reproduces the seed-0 arm ii build byte-for-byte on all four drugs, and its balancer reproduces arm iii's four `splits_odds_band2_embeddable` tables byte-for-byte. `splits_before_balancing` compared with `cmp` against the existing `splits`. The species-only AUROCs computed in session from the tables themselves. `check-splits` run for all three arms. **Not independently re-verified by a second agent.** Nothing else re-verified.
>
> **2026-12-16 @ this commit (`run-on-codon`) — §3.11's GPU costing for the reduced programme only**: the train rows for all three arms re-read in session from the tables of record by header name, counting only `split=train`, `thinned_keep=1`, `ast_label ∈ {0,1}` — what `load_splits` passes the trainer; arm ii's from the banded build in `$HPC_WORK/armii_odds_band2/k6`, which is scratch and **not** adopted into the processed tree. Convergence epochs read in session from twelve `trainer_state.json` files across three MIC cohorts (`thinned_random_holdout/psaonly/sketchlib_prune_k6`, `psaonly_mic`, `pseudomonadales_random_holdout`), as `best_model_checkpoint` step ÷ `global_step/epoch`. The hours are arithmetic on the 4.101 s/step already of record. **The epoch projections (18 / 23 / 26) are not measured** — they are best-epoch extrapolation plus David's 12-epoch patience, and the 40-epoch ceiling column is what bounds them. The embedding shortfall (287 genomes, all of them batch 3) checked against the 129,386-file `processed/esm` store. Nothing else re-verified.
>
> **2026-12-15 @ this commit (`run-on-codon`) — §3.11's rate-band option, its twelve cohort sizes and the null arm's unembeddable genomes only**: all twelve banded tables rebuilt by the module itself and their sizes cross-checked in session against a separately written sizing script that reads the source tables and reimplements the rule from the definition. One independent verifier, given only the twenty-four source and output CSV paths and the rule in words — not the module, not the reported values — re-read every one with stdlib `csv` and returned **all twelve trainable train counts and all 84 per-species counts exactly as recorded**, and confirmed that nothing was added (0/12 subset failures), that only susceptible genomes were ever dropped (0/84 species lost both classes; `dropped_1 = 0` everywhere), and that the reference species and the holdout, `holdout_st` and validate splits are byte-for-byte untouched (0/48 and 0/36 differences). It **refuted** the band itself on 9 of 72 species tests, all below the lower edge by 5.1e-07 to 2.3e-04 — read in session as integer rounding, not a defect: the kept count is `round(n_R * (1-low)/low)`, so the achieved rate misses the edge by at most ~1/2n, and the largest shortfall is the smallest unit (Salmonella meropenem, n = 152, bound 1/304 = 3.3e-03). The strict rule has always rounded the same way. The verifier also established that the non-train splits of every arm-iii table contain paeruginosa rows only, which is assumption 4 of the plan confirmed from the artifacts. The missing-protein counts were read in session against the 130,100-file `processed/protein_sequences` store and `raw/contigs`. The GPU-hour figures are arithmetic on the 4.101 s/step already of record. Nothing else re-verified.
>
> **2026-12-15 @ this commit (`run-on-codon`) — §3.11's odds band, verified independently.** A `verifier` given
> only the 24 table paths and the rule in words (my values and my conclusion withheld, and told not to read this
> file or the module) reproduced from its own code: all 12 (drug, arm) sizes and the +28.65 % total; the relaxation
> property, 0 exceptions in 84 cells; the reference untouched in all 12 pairs; and all 24 species-only AUROCs to
> three decimals. It **refuted** the band itself — 23 of 72 cells one genome outside `[o/2, o*2]` — while
> confirming the round-to-edge arithmetic exact in all 42 edge cells. That refutation was acted on, not explained
> away: `0a50b8a` rounds inwards and the rebuilt tables put 0 of 72 cells outside. It also established from the
> artifacts that `thinned_keep` is "1" for 100 % of scoreable train rows in all 16 k4/k6 tables, and that strict is
> not a subset of banded in any pair (independent draws). The sizes above are the post-fix, post-filter rebuild and
> so are mine alone; its figures match them everywhere the fix did not move them.

> **2026-12-15 @ this commit (`run-on-codon`) — §3.11's three-order cohort table, the end-to-end step rate, the Phase 1c convergence epochs and the per-species thinning rates only**: every train/holdout count and %R re-read by an independent verifier from the twenty `<drug>_split.csv` files themselves, parsed by header name and with the reported values withheld — all five directories, four drugs, with the full `split` value counts and the per-species breakdowns, and the sum of each species breakdown checked against its own total. It also found, unprompted, the fractional `ast_label` rows that explain the 5–68-row gap between a plain row count and `genomes_to_embed_per_arm.csv`'s trainable count; `load_splits.py:52` was then read in session to confirm which of the two the trainer sees. The 4.101 s/step recomputed by the same verifier from `sacct -X ElapsedRaw` over each run's `chain_jobs.txt` ids and each run's own `trainer_state.json` — sixteen of sixteen, mean, min and max as recorded. Convergence epochs read in session from the same sixteen `trainer_state.json` files. The partition walls and the GPU account cap read from `scontrol` and `sacctmgr`. David's 12-epoch ruling recorded from his own words. Nothing else re-verified.

> **2026-12-13 @ this commit (`run-on-codon`) — §3.11's Bakta canary, its cost figures and the byte-identity result only**: every count read from the canary's own artifacts (`sacct`, each genome's `.bakta.run.json`, `collate`'s output and the protein parquets); the byte identity established by md5 of `zcat` and an empty `diff` over the non-FASTA section of all four pairs. One independent verifier, given the raw GFF3 paths and the translation definitions but neither the reported values nor the conclusion, reimplemented table 11 from scratch and returned the same four CDS counts, the same pseudogene skips and the same multiset intersection — and found the byte identity, which the first reading had missed and which makes the protein-level comparison circular. That circularity is now recorded beside the number. Nothing else re-verified.
>
> **2026-12-13 @ this commit (`run-on-codon`) — §3.11's BakRep ingest rate, the Bakta database and the BakRep-route probe only**: the rate measured in session as the count of `$AMR/raw/bakta/*.bakta.gff3.gz` across a 600 s window with both jobs past their already-fetched prefix, and confirmed by a second 420 s window at 0.685 s a genome; the statuses tallied from the jobs' own `--status-out` files; the database's size, version and unpacked contents read with `ls` and `version.json`. The probe was run in session: `collate` and the protein extractor on four ingested genomes, every protein count checked against that genome's own `.bakta.ingest.json` and against three genomes of the PsA store; its outputs deleted. Nothing else re-verified.
>
> **2026-12-13 @ this commit (`run-on-codon`) — §3.11's Phase 1c read-out only**: the model × subset table read from `$AMR/processed/thinned_random_holdout/psaonly/readout_{binary,censored_interval}.csv`, written by `train_pa_thinned_models.sh collect` at `1514a43` from each model's own `eval_scores.npz`; four of its cells (meropenem / binary / k 4 on the full holdout and on `test_thinned` k 4, and ciprofloxacin / MIC / {k 4, unthinned} on `test_thinned` k 4) recomputed from the raw `.npz` and split table by two independent verifiers with fresh code and the values withheld — all matched to every digit, with zero join or label disagreements. The MIC step rate read from two Stage C link logs. The held transfer wave read from another agent's `transfer/bin/csd3_pull_blocks.tsv` and `transfer/state/` on Codon and reported as that file's claim; CSD3 itself was not probed. David's reading of the table and his re-embed decision recorded from his own words. The AllTheBacteria annotation release on Codon confirmed JSON-only from its README and its status table (1,932,812 rows, one `.bakta.json` per sample, no GFF3). The re-embed roster built and read in session: route counts from `reembed_routes.tsv`, Codon's array, QOS, partition and node-local `$TMPDIR` limits from `scontrol`, `sacctmgr` and a two-minute probe job. Nothing else re-verified.
>
> **2026-12-13 @ this commit (`run-on-codon`) — §3.11's training step rate on Codon and Stage C's queue state only**: the rate read from the progress lines of six running Stage C links (`$BACPREDICT_LOGS/thin-psa-k{4,6}-bin-*-528065{20,24,28,36,44,53}.out`), the queue from `squeue`. Nothing else re-verified.
>
> **2026-12-13 @ this commit (`run-on-codon`) — §3.11's other-species thinning, the thinned-then-balanced three-order tables, the embedding cost table and Stage A/B only**: every count re-read from the artifacts named there (five `sketchlib_summary.json`, forty `thin_<drug>.csv` rows, five `split_manifest.json`, `genomes_to_embed_per_arm.csv`, both staging tables, the timing and quantile logs); one thinning row (enterobacter / tobramycin / k 4) and one thinned-then-balanced table (meropenem, k 4) rebuilt by independent verifiers with fresh code and the values withheld. The ESM-C byte comparison was made in session and its outputs deleted. §5's NUMA note added. Nothing else re-verified.
>
> **2026-12-13 @ this commit (`run-on-codon`) — §3.11's thinned split tables only**: every count in that table re-read from the two `split_manifest.json` files; `check-splits` PASS at both k; tobramycin's two tables rebuilt row for row by an independent verifier with fresh code. The Codon GPU account cap in §5 read from `sacctmgr` and `squeue`. Nothing else re-verified.
>
> **2026-12-12 @ this commit (`run-on-codon`) — §3.11 only** (PsA genome neighbours, Steps 1 and 2): the two new concordance arms, both penetrance cuts' family and gene counts, five genomes' means against the per-gene store, the Step 2 sweep's k 15 / γ 0.80 row for both measures, the k 5 / γ 0.80 sketchlib row of the k 5–10 sweep, and four rows of the Step 3 constraint table — meropenem / sketchlib / prune / k 10 (every column, plus the cluster-size distribution and the singleton count), ciprofloxacin / sketchlib / prune / k 5, amikacin / bacformer / prune / k 4, and levofloxacin / sketchlib / prune / k 6 / γ 0.70 — each recomputed from the raw artifacts by nine independent verifiers with fresh code and the values withheld. All matched. The k 6 check matched only after a misstatement in its brief was corrected: it had been told to scale each sketch axis by the cohort's own maximum, where the code scales by the global 9,017-genome maximum (see the ⚠ note in §3.11). The code was not changed. The γ 0.85/0.90 duplication was checked differently, by whole-file comparison rather than by a verifier: 240 rows and 40 per-genome files against their γ 0.80 counterparts, zero mismatches. Nothing else re-verified.
>
> **2026-12-11 @ `5683aac` — §3.11 only** (PsA genome neighbours, Step 1): every number there recomputed from the raw artifacts by four independent verifiers with fresh code and the values withheld — all six rates, the family and gene counts, eight genomes' means against the per-gene store, and ten sketch pairs' positions against a re-sketch. All matched. Nothing else re-verified.
>
> **2026-12-10 @ this commit (`run-on-codon`) — §0.5 of `CLAUDE.md` and §6's one-line row only**: the branch tips read with `git cherry` and the missing lines of two reworded commits searched in this file. Nothing else re-verified.
>
> **2026-12-08 @ `185eedb` (`run-on-codon`) — §5's EBI Codon rows and §6's Codon decisions only**, read from the
> Codon jobs named there (venv build, CPU and GPU smokes) and `sbatch --test-only`. Nothing else re-verified.
>
> **Last verified: 2026-12-05 @ `d8d5588`** (`main`).
>
> §3.11 gene stability, 2026-12-18 @ `cc9e24b`: the summed-rank ordering was recomputed from the ten
> resamples' own order-of-entry files; the determinant counts and the per-resample carrier counts were
> read in session from `ardap_hit_tags.parquet`, the k6 split table and the ten `fit_ids_r*.txt`. The
> nine-drug jobs are submitted, not finished, and no number from them is recorded. **No number here was
> recomputed independently** — the verifier subagent was stopped by the model provider's safeguards
> earlier in this work and has not been retried.
>
> **Verification scope, this pass (2026-12-05, later): § 3.8's Pseudomonadales arm — the MIC-scale read-out
> only.** R², slope, bias, RMSE, essential and absolute agreement, interval coverage and the per-band
> residuals, all recomputed from `eval_scores.npz` + `<drug>_mic_intervals.csv` by a fresh script using
> `mic_agreement`'s definitions, for both arms on the paired exact cells; sample identity and observed-MIC
> identity between arms asserted in code, not assumed; censoring-class composition of each holdout read from
> the interval tables. **Cross-checked against `mic_arm_metrics_sigma_sweep.csv` row `B05_sigma050`: all
> seven metrics match to 4 dp on the three drugs that table covers.** Scripts and outputs saved to
> `~/developer/BacPredict_results/pseudomonadales_random_holdout/mic_scale/`. The AUROC table in this section
> was NOT recomputed this pass; it carries the previous stamp. Nothing in §§ 3.1-3.7 or 3.9 was re-read.
>
> **Verification scope, previous pass (2026-12-05): § 3.8's Pseudomonadales arm — all four finished drugs, read
> from their own `results.json`.** Checked directly: `sacct` for `42460124` (tasks 2 and 4 COMPLETED exit 0 at
> 12:38:52 and 12:38:09, with MaxRSS); every AUROC/AUPRC/operating-point figure below read out of
> `pseudomonadales_random_holdout/models/censored_interval/<drug>/results.json` and the comparator's out of
> `psaonly_mic/…` — **checkpoint-side files, not a panel**; holdout identity between arms checked by
> `n_samples` and `prevalence` to full printed precision on both partitions for all four drugs; the arm's own
> `collect` and `compare` stages re-run and their Δ independently reproduced by hand from the same files
> (they agree to the printed 3 dp); the absence of MIC-scale metrics in `results.json` checked against the
> metrics keys. Nothing in §§ 3.1-3.7 or 3.9 was re-read.
>
> **Verification scope, previous pass (2026-12-04, later): § 3.8's Pseudomonadales arm — the first two
> FINISHED drugs, read from their own `results.json`, plus live state for the two still running.** Checked
> directly: `sacct` for array `42460124` (tasks 3 and 5 COMPLETED at 11:21:00 and 08:40:50, tasks 2 and 4
> RUNNING, six CANCELLED); every metric below read out of
> `pseudomonadales_random_holdout/models/censored_interval/{ciprofloxacin,tobramycin}/results.json` and the
> comparator's out of `psaonly_mic/models/censored_interval/<drug>/results.json` — **checkpoint-side files, not
> a panel**; holdout identity between the two arms checked by `n_samples` and `prevalence` agreeing to full
> printed precision on both the random holdout and `holdout_st`; checkpoint retention and
> `trainer_state.json` presence for the two running drugs; `mybalance`. The two running drugs' figures remain
> **validation, mid-training**. Nothing in §§ 3.1-3.7 or 3.9 was re-read.
>
> **Verification scope, previous pass (2026-12-04): § 3.8's Pseudomonadales arm status only — live SLURM and
> on-disk state, no re-verification of any number elsewhere.** Checked directly: `sacct`/`squeue` for arrays
> `42441702` (Stage A, COMPLETED 00:40:20 exit 0), `42460124` (Stage C, six tasks cancelled 12-04, four
> running) and `42329768` (the PsA-only comparator, **10/10 COMPLETED**, all ten `results.json` present);
> Stage B's loss history through the script's own `overfit` stage; the per-split species composition of
> `pseudomonadales_random_holdout/splits/meropenem_split.csv`; the existence and step of every cancelled task's
> resume checkpoint; and `save_steps`/`save_total_limit`/`_refuse_mismatched_resume` in `finetune_amr.py`.
> The `eval_auroc` figures recorded in § 3.8 are **validation, mid-training** — read off the array's own logs,
> not from any checkpoint, and not holdout numbers. Nothing in §§ 3.1-3.7 or 3.9 was re-read.
>
> **Verification scope, previous pass (2026-12-01): §3.9's CLSI relabel and CP-A decisions only.** The CLSI M100-Ed32
> label build of the PsA v2 tests, its flips against the EUCAST labels of record, and ARDaP's calls scored under each
> standard (`paeruginosa_cabbage_v2/labels_clsi_m100_ed32/{,comparison/}`). Today's code rebuilt the EUCAST labels of
> record cell for cell, and an independent `verifier` (fresh code from the rule's definition, raw test columns; it
> sourced the breakpoints itself from WHONET) **matched every number** in §3.9's table. Descriptive, every split; no
> held-out or fitted number. Also corrected §3.9's claim that CAZ's two breakpoints "coincide". Nothing else was
> re-verified.
>
> **Verification scope, this pass (2026-12-01, second): §3.8's ARDaP ST strata only.** The four strata
> and their genome counts recomputed today from the raw table
> `src/bacpredict/apps/pa/ardap/ardap_st_strata.tsv` (1,072 STs, 9,044 genomes; md5 `e79e0306…`) with
> fresh code written from the stratum rule rather than from the builder — **0 mismatches** against the
> written `stratum` column, and the recount corrects "40 STs demoted" to **39**. The realised
> `psa_st_disjoint_ardap` split tables were then recounted the same way once CSD3 came back — the ten
> `<drug>_split.csv` read directly, not the manifest and not the builder: **0 STs shared between any two
> splits on any drug, 0 `holdout_st` rows, 0 samples assigned differently between drugs.** That recount also
> corrects two figures given in conversation — the holdout holds **258** STs of which **248** are ARDaP-clean
> (not "209 of 219"), and the 10 ARDaP-seen holdout STs carry **1,186** genomes, not 832. No trained number is
> stamped here: both arms were still training. Nothing else was re-verified this pass.
>
> **Previous pass (2026-12-01 @ `c35e022`): §3.10's determinant landscape only.** The per-ST cohort,
> resistance and CARD-determinant tables, and the catalogue-coverage and explained-fraction tables, were built
> by `apps/pa/determinant_landscape` into `paeruginosa_cabbage_v2/determinant_landscape/` and are read by
> [`apps/pa/RESISTANCE_DETERMINANTS.md`](src/bacpredict/apps/pa/RESISTANCE_DETERMINANTS.md). Descriptive and
> whole-cohort — nothing is fitted or held out, so nothing here is a performance claim. Every prevalence quoted
> in that file was read back against `determinant_prevalence_by_st.csv`. The pass also **corrected a wrong
> claim** in §3.10: that CARD "can see" `oprD` in PsA. It holds a PsA `oprD` model and emitted **0 calls**.
> No fitted number was re-verified this pass.
>
> **Previous pass (2026-12-01 @ `573dd99`): §3.1's precision ablation only.** The three arms' holdout numbers
> were read from each run's own `precision_arms/<arm>/rifampin/results.json` (never a panel), and **every AUROC,
> confusion matrix, sensitivity and specificity was independently recomputed in fresh code from the raw
> `eval_scores.npz`** — AUROC from the Mann-Whitney rank identity rather than any library call. All three AUROCs
> match to < 1e-6; all three confusion matrices match exactly. **AUPRC differs by 0.0002–0.0025** between the
> step-wise average-precision definition used here and the trainer's PR-curve integration — a convention, not an
> error, and it changes no conclusion. The three arms were confirmed to have scored the **byte-identical holdout**
> (same 7,127 sample IDs and labels, md5 `f99da680cc1eb54c36326dad2ae4271d`). `--precision`'s bf16 default was read
> in both `finetune_amr.py` call sites and every launcher in `src/` was grepped for an fp32 override. **Nothing
> else was re-verified**, and no other section was edited.
>
> **Previous pass (2026-11-30 @ `40dc30b`): §3.10's CARD ceiling only.** Every number in its tables was checked:
> fine-tune and ceiling scored identical genomes with identical labels in all 160 comparisons; each ceiling AUROC equals
> the AUROC of its saved probabilities; an independent `verifier` (fresh code, `rgi_calls.parquet` and the split tables
> only) matched 119 of 120 cells within 1e-9 and the last within 2e-6; the fine-tune AUROCs equal §3.8's record. Nothing
> else was re-verified.
>
> **Previous pass (2026-11-30 @ `bd2ca94`): §3.9's ARDaP calls only.** Every number in its *A3–A5* bullet was
> recomputed by an independent `verifier` from the raw batch tars and split tables (all match); the two headline
> *CP-A probe* patterns (meropenem by MIC band, ST621) were recomputed in the main thread (match). Nothing else was
> re-verified.
>
> **Previous pass (2026-11-29 @ `2b9847f`, the merge of the two live lines): the convergence onto `main` only. No
> number was re-verified.**
> This file is the merge of the two live lines' copies (`refactor/consolidate-engine` @ `eab4515` into
> `feat/mic-censored-regression` @ `68dfa1d`, no conflicts). Checked this pass: §2's repo map against the tree
> after the package moves (`src/archive/`, `src/bacpredict/gene_array_lasso/`, `apps/pa`, `apps/entero`) — every
> link in this file resolves (`tests/docs/test_docs_stay_true.py`); §6 records the one-line decision. Two
> `docs(state)` commits that existed only in one laptop checkout were compared against this file line by line:
> the TB n = 98 attribution result was already here verbatim, and the PsA ladder was here in §3.8 except one
> caveat (evaluation cadence), now added. **Every number below keeps the stamp and scope it was recorded
> under** (previous stamp: 2026-11-26 @ `1087718`). Branch names in older stamps are historical.
>
> **Added 2026-11-26 (§3.8 *MIC rather than R/S*): the censored-MIC arms.** The interval tables and the
> per-arm cohort sizes were read on CSD3 from `psaonly_mic/intervals/mic_interval_summary.csv` and from
> `train_pa_mic_models.sh check-intervals` over `cross_species_psaonly_v2/splits`. The simulation figures are
> from `tests/engine/finetune/test_mic_estimator_recovery.py`, not from data.
>
> **Updated 2026-11-28 (§3.8): arm B is trained and its numbers are of record.** The σ = 0.4 array
> (`42104908`) completed all five drugs in 8:24–9:48; the σ = 0.5 array (`42104907`) completed four, with
> ciprofloxacin still training at 10:12 of an 18 h wall. **The σ freeze held** — `run.mic_sigma_lr = 0.0`
> and `mic.sigma_train` exactly 0.5 / 0.4 in all nine `results.json`. **The arm-vs-arm AUROCs and the MIC
> slopes below were recomputed on this pass** by intersecting `sample_ids` across every arm's
> `psaonly_mic/models/<arm>/<drug>/eval_scores.npz`, because arm B's own holdout is 18–28 % larger than
> arms 0′/A's; the recomputation reproduces each arm's own `metrics.auroc` exactly on all 10 cases where
> its holdout *is* the intersection. Arm A's slopes differ from the previously recorded ones in the 4th
> decimal only, from requiring an exact cell in every arm (ceftazidime n = 1,011 vs 1,010).
>
> **Superseded 2026-11-27 @ `57f3082` (§3.8): arms 0′ and A are trained; arm B's first attempt is void and is
> re-running with σ fixed at 0.4.** Arms 0′ and A completed all five drugs (`sacct -j 42045861,42045862`:
> every task `COMPLETED 0:0`, 7.6–11.6 h); their holdout metrics below are read from each run's own
> `psaonly_mic/models/<arm>/<drug>/results.json`, which record `git_sha 65853c7`. Arm B's first attempt
> diverged — σ reached 2.5×10⁵ — and is **quarantined, not deleted**, at
> `psaonly_mic/models/_void_censored_interval_sigma_runaway_20261127`.
>
> **Verification scope, this pass (2026-11-26, later): §3.8's PsA-only v2 arm, the paired v1 → v2
> comparison and the ST155 result only.** Every number read on CSD3 from the artifact named beside it:
> the ten `cross_species_psaonly_v2/models/<drug>/results.json` and their `eval_scores*.npz`, the ten v1
> counterparts under `paeruginosa/models/`, and both arms' `<drug>_split.csv` (ST identity and the
> v1 ⊆ v2 subset check read from the tables' `st_key` and `split` columns). Paired deltas recomputed from
> the npz score files, never copied from a panel. The balanced arm was still training and is recorded as
> in flight, with no numbers of record. **Nothing else was re-verified this pass.**
>
> **Verification scope, this pass (2026-11-26): §3.8's new wider-phylogeny scoping block only.** Every figure
> read from `$AMR/processed/ebi_amr_portal/scoping_wider_phylogeny_20261126/` (job `42003829`), whose
> `manifest.json` records the input md5 `98a46302…` and the breakpoint md5 `e328b50b…` — the latter checked
> here against `engine/ast_labels/eucast_v15_breakpoints.csv` **in this tree**. The tables are snapshotted
> into `src/bacpredict/docs/ast_wider_phylogeny/` so they are diffable. The run executed on CSD3's checkout
> at `9a813f0`; `ast_tests.py` and `breakpoints.py` are byte-identical between that commit and this one, so
> the rule applied is this tree's rule. **Reconciliation, the check that makes the rest quotable:** the same
> run restricted to the Enterobacterales build's 21 genera reproduces
> `enterobacterales_cabbage_v2/label_counts.csv` exactly — 493,801 against 493,801, difference 0.
> **Nothing else was re-verified this pass**, including everything else in §3.8, which carries the stamp below.
>
> **Stamp before this one: 2026-11-25 @ `c017216`.**
> **Verification scope, sixteenth pass (2026-11-25, 07:40–08:40 UTC): the overnight automation, re-tested against
> the live cluster after CSD3 came back.** All five recovery steps executed and verified (scripts re-staged — CSD3
> was holding the pre-fix `resume_xspecies.sh` — supervisor restarted with its state migrated to the durable path,
> ESM tail chain and v2 chain started). **The live-job guard shipped the previous night was proved not to work** by
> dry-running it against the four RUNNING jobs, and rebuilt on `scontrol show job -d` `--export` matching: verified
> 4/4 on the cluster (each naming its own job id) and 5/5 synthetically, including the arm-discrimination path the
> cluster cannot currently show. Three further defects found by the same test and fixed. Throughput and
> best-metric re-read from each job's own log and newest checkpoint, and the 40-epoch cost of the arm computed from
> them. **Nothing outside §3.8 and the automation was re-verified this pass.**
>
> **Verification scope, fifteenth pass (2026-11-25): §3.8's four running fine-tunes and the comparator they
> will be read against.** Every setting read back from each job's own log rather than from the script that
> submitted it (steps/epoch, effective `max_steps`, warmup, `eval_steps`, split-table md5), and the four live
> checkpoints opened to confirm the early-stopping counter is being written and that each `config.json` carries
> the `problem_type` that would otherwise kill the resume. The PsA↔cross-species row identity re-checked from the
> two tables themselves on every column, and the tables checked for repeated Samples (none). The comparator's
> training depth read from the ten §3.6 `trainer_state.json`: all four of these drugs peaked at epoch 6–8 and
> early-stopped near epoch 24. Throughput measured from elapsed time against logged epoch. **Nothing outside §3.8
> was re-verified, and §3.6's own text was not edited** — see §3.8's last caveat.
>
> **Fourteenth pass (2026-11-24): the ESM-C precision answer, §3.7's Bakta, and §3.8.**
> Fourteen fine-tunes on fp32-computed ESM-C (ten PsA, four Kp) scored against their bf16 counterparts on identical
> holdout genomes, with the July Kp checkpoints re-scored first to show they reproduce; Bacformer's own
> `BacformerEmbeddings.forward` read to find that it casts its input to the weights' dtype. v2's Enterobacterales
> Bakta confirmed complete from `sacct` (2,346/2,346) and `annotate status` (0 QC-pass genomes without a record).
> §3.8's v1 split tables built and their PsA rows verified byte-identical to §3.6's by `--assert-same-as`; the
> stopping rule's conversion checked against the ten §3.6 `trainer_state.json` (9 of 10 stopped on patience).
>
> **Thirteenth pass (2026-11-22): §3.6 label noise at the breakpoint.** Every PsA AST
> test re-banded by `d = log2(MIC / r_gt)` from `ast_tests_called.parquet`, reading the `s_le_mg_l` column no
> other code reads; the reading that EUCAST v15 gives PsA no S category for 7 drugs checked against
> `label_provenance.csv` (`n_mic == 0`) and confirmed for all 7; the banding validated by regenerating the
> previously-uncommitted `near_breakpoint_by_drug.csv` exactly. Saved holdout predictions then re-scored by band
> — no retraining — through `engine.finetune.stratified_metrics`' own helpers. All 10 PsA models now landed.
>
> **Twelfth pass (2026-11-22): §3.6 the PsA holdout's clonal similarity and the lookup
> baseline.** Every held-out PsA genome measured against all 2,290 training genomes with `skani dist` (job
> `41644484`), then the nearest-labelled-neighbour lookup scored on the same held-out sets through
> `engine.splits.load_splits` and `engine.finetune.metrics.compute_full_metrics` — the same readers and the same
> metric function the fine-tunes used, so baseline and model are comparable. Model AUROCs read from the six
> `paeruginosa/models/<drug>/results.json` that exist; four drugs are still training.
>
> **Eleventh pass (2026-11-22): §3.6 the ESM-C completion, duplicate isolates across all
> three cohorts, and what the
> splits builder does with `--exclude`/`--groups`.** Read on CSD3: `enterobacterales/genomes/genome_qc.csv` for the
> `(total_length, n_contigs)` collisions, then every candidate pair's contigs re-read from `raw/contigs/` and
> hashed sequence-only (headers stripped, orientation canonicalised); the ten `paeruginosa/splits/<drug>_split.csv`
> for where the two PsA candidate pairs actually sit. The builder's re-draw behaviour read from
> `build_amr_holdout_splits.py`. Both cohorts then re-run through
> `engine/genomes/find_duplicate_assemblies.py` at `c94df7f` from a detached worktree, reproducing the hand
> result exactly — and the run is what caught the first version's key being wrong (it returned nothing on PsA).
> **No list was written and no split table was built or rebuilt**; the duplicate policy is still open with David.
>
> **Verification scope, the pass before (2026-11-22, tenth): §3.7 the PsA v2 genome collate and the BakRep
> coverage of both v2 plans only.** Read on CSD3: `paeruginosa_cabbage_v2/genomes/{genome_qc,embedding_input,
> reused_genomes,genome_manifest}.csv` (collated at `d6c3e05`), `reuse_built_genomes status` for both cohorts, sacct of
> the v2 CheckM2 and skani jobs, and BakRep's export joined to both v2 `genome_manifest.csv`. **Nothing else was
> re-verified this pass.**
>
> **Verification scope, the pass before (2026-11-21, ninth): §3.6 the species units and the Klebsiella-only arm.**
> `apps/entero/species_units.py` run against `genomes/genome_qc.csv` on CSD3 (the seven-way unit table, and the
> 9,370 `kpsc` genomes); ST37's per-drug counts read from `genome_qc.csv` × `binary_ast.csv`; the fp32-vs-bf16
> question settled by loading one genome (`SAMD00497419`) from both the linked store and the ESM-C smoke output and
> finding all 5,330 protein rows bit-identical after a bf16 cast; 25 tests pass. **The Kp arm has not been built or
> trained**, and the per-drug split figures quoted for it are an in-memory preview, not tables of record.
> **Nothing else was re-verified this pass.**
>
> **Verification scope, the pass before (2026-11-21, eighth): §3.6 the *E. aerogenes* MLST correction only.**
> `genome_qc.csv` re-collated on CSD3 after job `41608859` and checked species by species for a single MLST scheme
> (1 trips it, *E. chengduensis*, 7 typed + 1 untyped — no species carries two real schemes).
> **Nothing else was re-verified this pass.**
>
> **Verification scope, a pass by the v2 agent (2026-11-21, seventh): §3.7 the CABBAGE v2 labels only** — a pass by the v2 agent.
> Read on CSD3: `$AMR/processed/{paeruginosa,enterobacterales}_cabbage_v2/{manifest.json,label_counts.csv,cohort.csv}`
> and their `checks_vs_2026-07/`. **Nothing else was re-verified this pass.**
>
> **Verification scope, the pass before (2026-11-21, sixth): §3.6 the PsA ST155 switch only** — the ten new split tables
> and `check-splits` read live on CSD3, the preserve-move of the ST235 arm verified by md5 and a per-drug file
> listing, and the retrain array submitted (no results yet). **Nothing else was re-verified this pass.**
>
> **Verification scope, a pass by the v2 agent (2026-11-21, fifth): §3.7 CABBAGE v2 only** — a separate pass by the v2 agent.
> Read on CSD3: `$AMR/raw/ebi_amr_portal/cabbage_v2_20261121/md5sums` and `$AMR/processed/ebi_amr_portal/scoping_cabbage_v2_20261121/`
> (`report.txt`, its CSVs, `puffin/`). **Nothing else was re-verified this pass.**
>
> **Verification scope, the pass before (2026-11-21, fourth): §3.6 the per-species MLST re-type and re-collate, and the
> re-typed held-out-ST candidates, only.** Read on CSD3: sacct of jobs `41604641`/`41604643`/`41604644`/`41604645`,
> `genomes/retype_mlst/shards/*/`, and `genomes/genome_qc.csv` diffed against `genomes/_pre_retype/genome_qc.csv`.
> **Nothing else was re-verified this pass.**
>
> **Verification scope, the pass before that (2026-11-21, third): §3.6 Enterobacterales annotation, proteins, the Kp ESM-C
> link, the ESM-C submission, and the MLST scheme audit only.** Read on CSD3: `genomes/{bakta_annotation_embedding_input_unfiltered.csv,
> esm_linked_kp.tsv,esm_samples_to_embed.txt}`, the collate / check-proteins / link-kp / smoke / check-smoke logs,
> sacct of the Bakta, protein, link and smoke jobs. **Nothing else was re-verified this pass.**
>
> **Verification scope, the pass before (2026-11-21, at `9a813f0`): §3.6 the Enterobacterales build, QC, species
> calls and BakRep ingest only.** Read on CSD3: `build_entero_genomes.sh status`, `genomes/{genome_qc,embedding_input_unfiltered,
> species_crosstab}.csv`, `genomes/bakta/ingest_status.tsv`, sacct of the CheckM2/skani/Bakta jobs.
> **Nothing else was re-verified this pass.**
>
> **Stamp before this one: 2026-11-20 @ `82ca4f2`.**
> **Verification scope, this pass (2026-11-20, fifth): §3.6 PsA ESM-C completion and the Enterobacterales jobs in
> flight only.** Read on CSD3: sacct of array `41526902`; `build_pa_embeddings.sh check` at `4ff29d7`; the store
> count and one file's size; squeue/sacct of the Enterobacterales arrays. **Nothing else was re-verified this pass.**
>
> **Stamp before this one: 2026-11-20 @ `4ff29d7`.**
> **Verification scope, this pass (2026-11-20, fourth): §3.6 Enterobacterales genome sources and build shape, PsA
> proteins, and the ampere torch crash only.** Read on CSD3: `enterobacterales/genomes/genome_manifest.csv` (plan at
> `6369d50`) joined to `bakrep_coverage_20261119/in_bakrep_ids.txt`; `shards_smoke/atb+portal_gff_00000.tsv`; sacct of
> arrays `41519203` and job `41519198`; the `check-proteins` output at `4ff29d7`; the logs of jobs `41520932`,
> `41525227`. **Nothing else was re-verified this pass.**
>
> **Stamp before this one: 2026-11-20 @ `0f5cc5d`.**
> **Verification scope, this pass (2026-11-20, third): §3.6 PsA Bakta annotation completion and the move of every
> §3.6 artifact to `$AMR` only.** Read on CSD3: sacct of array `41499745`; `bakta_annotation.csv` re-collated at
> `0f5cc5d` (md5 `53bb2fa5…`); the migration log `/rds/user/dca36/hpc-work/logs/amr_data_migration/`
> (16 directories renamed, 48,623 paths rewritten in 4,203 records, 0 left, 11,244 of 11,244 pre-move paths
> present after). Paths in the stamps below are pre-move (§2 maps them). **Nothing else was re-verified this pass.**
>
> **Stamp before this one: 2026-11-20 @ `b7cd555`.**
> **Verification scope, this pass (2026-11-20): §3.6 Bakta reproduction gate, PsA BakRep ingest and the Bakta
> environment/database only.** Read on CSD3 from `processed/bakta_vs_bakrep_validation/bakta_gate_summary.csv`
> (md5 `0ed46bbf…`; array `41495079` at `be9891b`, compared at `b72b500`) and its empty `bakta_gate_diffs.csv`,
> sacct of `41495079`, the ingest log `/rds/user/dca36/hpc-work/logs/pa_bakta_ingest_20261120_103009/`
> (job `41497655`), `train_pa_ast/genomes/bakta/*.tsv` and `raw/bakta_db/v5.1_full.md5`.
> **Nothing else was re-verified this pass.**
>
> **Verification scope, this pass (2026-11-20, second): §3.1 the first cohort-scale attribution
> result only**, at `23ebf7d`. Every number read from the four tables under
> `$B/train_tb_ast/attribution/stats_ig_cohortmean/` written by that commit's
> `explain.attribution_statistics` over `rifampin_ig_cohortmean_annotated.parquet` (399,691 rows,
> 98 genomes), and from `attribution/rpoB_{ser450leu,wt}_substitution.csv`. A separate pass from the
> §3.6 one above, by a different agent. **Nothing else was re-verified this pass.**
>
> **Stamp before this one: 2026-11-19 @ `480ce9d`.**
> **Verification scope, that pass (2026-11-19, fourth): §3.6 Enterobacterales labels, BakRep coverage, the
> CheckM2 scikit-learn check and the PsA ESM-C smoke only.** Read on CSD3 from
> `train_entero_ast/{label_counts,cohort,label_provenance}.csv` (built at `480ce9d`; md5 `2bbb7558…`,
> `84b67e1f…`), `processed/bakrep_coverage_20261119/join_output.txt` (the join re-run on CSD3 against the
> staged BakRep export, md5 `95e43aa1…`), `train_pa_ast/genomes/qc/checkm2_sklearn_check/` and the logs of
> jobs `41397962`, `41399821`, `41405814`. **Nothing else was re-verified this pass.**
>
> **Stamp before this one: 2026-11-19 @ `e46c81e`.**
> **Verification scope, that pass (2026-11-19, second): §3.6 genome build, QC and ST counts only.** Read on
> CSD3 from `train_pa_ast/genomes/`: `genome_qc.csv`, `embedding_input.csv` and `st_counts_by_drug.csv`
> (written by `build_pa_genomes.sh collate` at `e46c81e`; md5 `b5a8b03f…`, `f6de3cfa…`, `65c09abe…`), the
> 439 build shards and `qc/{checkm2_quality_report,skani_dist}.tsv`. Every number was recomputed from the
> raw inputs by four independent agents and reconciled by a fifth (0 mismatches in QC pass/fail or in the
> 4,936 ST × drug rows). **Nothing else was re-verified this pass.**
>
> **Verification scope, this pass (2026-11-19, third): §3.1 gene-level attribution only**, at
> `9906110`. Every number re-read from the artifact named beside it — the four
> `attribution/diag/method_comparison/*_method_comparison.json`, the
> `attribution/diag/class_baselines/class_baseline_report.json`, and the job logs
> `attr-degeneracy-diag-41324596.out` / `attr-method-compare-41326249_[0-3].out`. Independently
> audited against those artifacts by a second agent, which corrected six errors in the first draft
> (an n=50/n=200 value mix, the ablation sign convention, the bf16 ULP, the scope of the gradient
> degeneracy, and two over-claims). The bf16 ULP line in §3.1 was **wrong and is corrected here**.
> **Nothing else was re-verified this pass.**
>
> **Stamp before this one: 2026-11-19 @ `c03e93c`.**
> **Verification scope, that pass (2026-11-19): §3.6 genome sources only.** Read on CSD3 from
> `train_pa_ast/genomes/genome_manifest.csv` (plan at `1f049c4`) and the download array's shards in
> `genomes/shards/`. The shovill observations come from two smoke genomes and one debug job; their logs
> were not kept. **Nothing else was re-verified this pass.**
>
> **Stamp before this one: 2026-11-18 @ `7e47486`.**
> **Verification scope, that pass (2026-11-18): §3.6 only** — the new multi-species AMR layer. Every
> §3.6 figure was read on CSD3 from `$R/bac_ast_prediction/processed/train_pa_ast/` (`label_counts.csv`,
> `cohort.csv`, `call_agreement.csv`), written by `apps/pa/scripts/build_pa_ast_labels.sh` at `7e47486`;
> the same build run locally on md5-identical inputs gave byte-identical outputs. **Nothing outside §3.6
> was re-verified this pass** — every other section carries the scope of the stamps below.
>
> **Stamp before this one: 2026-08-30 @ `034edb5`.**
> **Verification scope, that pass (2026-08-30): §3.3 TB only, Phase 1.** Every TB figure below was read
> on CSD3 this session from the artifact named beside it — `tbprofiler_parse_manifest.json`, the two
> cluster manifests, `assembly_refs.txt`'s resolution manifest, the ten `<drug>_split.csv` re-counted,
> the `drugs` column of `tbprofiler_variants.parquet`, `sacct` for job `34597335`, and md5 against the
> June parse. **This pass corrected two figures the previous stamp asserted** — the cohort is 36,692 and
> nothing fails to resolve; "36,389/36,390" was read off the deprecated tree. Treat that as the standing
> hazard here: there are two `train_tb_ast` trees with different cohort sizes. Phase 0's code claims are
> backed by the test suite (900 passing; 14 pre-existing `tests/docs/` failures belong to another agent's
> in-flight package deletions).
> **NOT re-verified this pass** — carried forward from the stamps below, and each still carrying
> whatever caveat it carried then: all 32 fine-tune numbers, both catalogue ceilings, the invasion
> GWAS results, §3.4 and §3.5. The Kp §3.3 numbers were verified on 2026-08-28 in the preceding
> session (see that stamp).
>
> **Earlier verification scopes, retained as the audit trail:**
> **2026-08-14 @ `23bf069`:** repo tree read directly; all 32 fine-tune numbers read from each
> checkpoint's own `results.json` on CSD3; both catalogue ceilings re-extracted from their source
> CSVs; split-table ↔ deployed-holdout equivalence checked for all 32 drugs (0 mismatches).
> Not re-verified this pass: the invasion GWAS numbers (taken from the sibling agent's committed
> write-ups) and the concat-ladder rungs (pending regeneration).
> Added 2026-08-14 (§3.4 model comparison): both invasion score archives re-scored from their npz on
> load and matched to the AUROC of record (0.785816 / 0.765471) before any threshold was derived.
> Added 2026-08-18 (§3.2 `all_samples_2`): metrics read from that run's own `results.json`; its
> holdout verified **identical genome-for-genome** to the pooled cohort's (2,822/2,822, zero leakage
> into train/validate) from `split_manifest.json` and both split CSVs, not inferred from matching n.
> Lab-collection split composition (154/22/31/44) counted from `lab_collection_invasion_predictions.csv`.
> Added 2026-09-04 (§3.4 cohort composition): computed by `sublineage_composition` from the
> cohort split CSV joined to `models/cohort_scores.npz`, join asserted total with label==y_true and
> identical splits across all 14,119 genomes; threshold read from `model_comparison_thresholds.json`.
> Added 2026-09-04 (§3.4 O1 correction): per-sublineage evaluate AUROCs recomputed from
> `cohort_scores.npz` + the cohort split CSV, with the recipe validated by reproducing the two
> figures already of record (SL258 0.858, SL307 0.815) before the SL3010 figure was believed.
> Added 2026-09-01 (§3.4 pick list): per-sublineage counts read from the regenerated
> `model_comparison_shortlist_meta.json`; `model_comparison_thresholds.json` re-checked unchanged
> (md5 d4542259…), so the Youden points and the reproduce-before-use gate still stand; Section 5's
> `model_comparison_shortlist_overall.csv` diffed byte-identical against the published version.
> Added 2026-08-19 (§3.4 Q1): unitig+sublineage numbers read from that run's own
> `unitig_model_results.json`; the plain-vs-+SL score agreement and per-sublineage AUROCs
> recomputed from both `unitig_cohort_scores.npz` archives, which were checked to cover the same
> genomes, labels and splits before being compared.
> Added 2026-08-28 (§3.3 holdout scoring rule): the rule (A)-vs-(B) discordance numbers were measured
> on CSD3 this pass, not carried over — 40 ertapenem genomes scored by both rules and diffed against
> GGCAT's own colouring in `hits_submatrix.tsv`, read from that run's `rule_discordance.json`. The
> 22/22 `.assoc` and 21/22 `lr/results.json` counts were listed on disk. Not re-verified this pass:
> every fine-tune number, both catalogue ceilings, and the invasion GWAS results.
> Added 2026-08-28 (§3.3 TB): every TB figure below was listed or read on CSD3 this pass — the ten
> split tables and their holdout counts, the assembly resolution (36,389/36,390), and the 36,684
> TB-Profiler `results.json` (one of which was opened to confirm it carries `main_lineage`/
> `sub_lineage`). The memory bracket is an *extrapolation*, explicitly labelled as such, and is
> the thing wave 3a exists to replace. No TB compute has been spent.
> Added 2026-08-20 (§3.2 sublineage): 432 genomes LIN-typed on CSD3 with MiST 1.3.0; every number here read from that run's own manifests, not from a summary. Validated twice — 7,193 archived calls vs metadata_v2 (0 conflicts) and 48 already-labelled genomes re-called from scratch (48/48 agree). The proposed clusters are NOT yet live on Isambard.

## 0. How to use this file

This is the **single authority on current state** for this repository.

| Question | Answer lives |
|---|---|
| What is the current status / next step of anything? | **Here**, §3, in that layer's section |
| What number do I quote? | **Here**, §3 "Numbers of record" — and only if it names its artifact |
| How does a thing work, and why was it built that way? | The sub-project's `CLAUDE.md` or `docs/` write-up |
| What are the global conventions? | Root [`CLAUDE.md`](CLAUDE.md) |
| What is the argument behind a result? | The `PROGRESS*.md` / write-up docs — those keep their science |

Three rules make this work:

1. **Status, numbers and next-steps live only here.** Sub-project docs hold mechanics and argument.
   When a doc and this file disagree about state, **this file wins**.
2. **A number is of record only if §3 names the artifact it was read from.** A number without a path
   is a quotation, not a fact. This file was written because quotations had been circulating for
   three weeks after the runs behind them were redone.
3. **Update this file in the same commit as the work that changed a fact**, and move the stamp above.

Where a memory and this file disagree, **this file wins** — memories are not versioned and cannot be
reviewed.

---

## 1. What this project is

Fine-tune [Bacformer](https://github.com/macwiatrak/Bacformer) genome embeddings to predict bacterial
phenotypes, and work out **which genes carry the signal**.

Two organisms, two phenotype families:

- **AMR / AST** — 22 *Klebsiella pneumoniae* drugs, 10 *M. tuberculosis* drugs. The programme
  hypothesis is that Bacformer reads **HGT / acquired** resistance well and **chromosomal point
  mutation** less well. Kp is the HGT-rich regime; TB is almost purely chromosomal.
- **Invasion / isolation source** — blood vs faeces in *Klebsiella*, as a virulence proxy.
- **Multi-species AMR** (from 2026-11) — every genome in the EBI AMR Portal: *P. aeruginosa* first,
  then all Enterobacterales, then all species, on one drug panel of ten (§3.6). A **second experiment** runs the
  same procedures on **CABBAGE v2**, an extension of the portal's data at about twice the genomes (§3.7).

Deliverables, in the order they matter:

1. **An honest headline per drug**, against a catalogue ceiling that says what a known-determinant
   model can do, and against a mechanism-agnostic unitig GWAS baseline that says what *any* sequence
   feature can do.
2. **A descriptive gene-level account** — the concat ladder — of which genes and weights the model
   uses, compared against CARD / WHO. This is **descriptive, not causal**: see §6.
3. **Downstream application** — resistance trends over time, and ranking a lab collection for
   *Galleria* testing.

---

## 2. Repo map

`src/` holds one wrapper package plus three standalone packages, and `src/archive/` (two retired
packages, not in the wheel).

| Path | What it is |
|---|---|
| [`src/bacpredict/engine/`](src/bacpredict/engine/) | **The organism-agnostic pipeline.** Every AMR stage lives here |
| [`src/bacpredict/apps/tb/`](src/bacpredict/apps/tb/) | TB adapter — WHO / TB-Profiler catalogue, tbprofiler pixi env |
| [`src/bacpredict/apps/kleb/`](src/bacpredict/apps/kleb/) | Kp adapter — CARD + Kleborate, AMR sidecar, metadata curation |
| [`src/bacpredict/apps/pa/`](src/bacpredict/apps/pa/) | *P. aeruginosa* adapter — AMR-GNN supplement, MIC arms, run scripts (§3.6–3.8) |
| [`src/bacpredict/apps/entero/`](src/bacpredict/apps/entero/) | Enterobacterales adapter — species units, reference panel, run scripts (§3.6–3.8) |
| [`src/bacpredict/gene_array_lasso/`](src/bacpredict/gene_array_lasso/) | Sparse-group-lasso over gene-presence arrays |
| [`src/bacpredict/visualisations/`](src/bacpredict/visualisations/) | Publication mirror — see its [`PROVENANCE.md`](src/bacpredict/visualisations/PROVENANCE.md) |
| [`src/bacpredict/_archive/`](src/bacpredict/_archive/) | Concluded TB SNP diagnostic. Excluded from wheel/ruff/pytest |
| [`src/bac_pyseer/`](src/bac_pyseer/) | Pyseer GWAS — `kleb_iso_source` (invasion) and `ast_gwas` (AMR) |
| [`src/kleb_iso_source/`](src/kleb_iso_source/) | Invasion fine-tuning (distinct from the GWAS subfolder of the same name) |
| [`src/genome_prep/`](src/genome_prep/) | Assembly/GFF preparation shared by the GWAS packages |
| [`src/archive/amr_over_time/`](src/archive/amr_over_time/) | Archived. Predict AST across ~80k genomes → resistance trends (ran; results mixed) |
| [`src/archive/dp_short_read/`](src/archive/dp_short_read/) | Archived stub. Deferred — see [`docs/_parked/`](docs/_parked/) |

Engine subpackages: `ast_labels` · `download` · `embedding` · `finetune` · `splits` · `gene_lr` ·
`segment_amr_lr` · `concat` · `ref_catalogues` · `explain` · `plots` · `config.py` · `scripts`.

### ⚠ Dead paths — these no longer exist

They are still referenced by older docs and by every memory written before 2026-07-11.

| Referenced as | Actually |
|---|---|
| `src/tl/` (`tl.train.*`, `tl.embed.*`) | `src/bacpredict/engine/` — `finetune/`, `embedding/` |
| `src/tb_ast/`, `src/kleb_ast/` | `src/bacpredict/apps/{tb,kleb}/` + the shared engine |
| `src/pangena_predict/` | Split across `engine/gene_lr/` and `_archive/tb_snp_diagnostic/` |
| `src/predict_hgt/` | Retired. Milestones parked in [`docs/_parked/`](docs/_parked/) |
| `src/admixture/` | Never created. Deferred — [`docs/_parked/`](docs/_parked/) |
| `snp_vs_esm_prediction.py` | Deleted. Its holdout resolver is now `engine/finetune/holdout.py` |
| `src/amr_over_time/`, `src/dp_short_read/` | `src/archive/amr_over_time/`, `src/archive/dp_short_read/` (moved byte-identical, 2026-11) |
| `src/gene_array_lasso/` (`import gene_array_lasso`) | `src/bacpredict/gene_array_lasso/` (`import bacpredict.gene_array_lasso`) |
| branches `refactor/consolidate-engine`, `feat/mic-censored-regression` | Merged into `main` 2026-11-29; commit nothing new to them (§6) |

**Data paths moved 2026-11-20** (multi-species AMR, §3.6; David: one root on project_k). Stamps and job logs
older than that name the old paths; this is the map. `$AMR` = `project_k/david/amr_prediction`.

| Referenced as (`$R` = `project_k/david`) | Now |
|---|---|
| `$R/raw/ast_cohort_genomes/{contigs,prodigal,bakta}/` (also spelled `$R/bac_ast_prediction/raw/…`) | `$AMR/raw/{contigs,prodigal,bakta}/` |
| `$R/raw/{bakta_db,bakrep,ebi_amr_portal,allthebacteria,reference_genomes}/` | `$AMR/raw/` + the same name |
| `$R/raw/amr_gnn_nguyen2026/` | `$AMR/raw/paeruginosa/amr_gnn_nguyen2026/` |
| `$R/bac_ast_prediction/processed/train_pa_ast/` | `$AMR/processed/paeruginosa/` |
| `…/train_pa_ast/{protein_sequences_prodigal,esm_smoke_prodigal}/` | `$AMR/processed/_superseded_prodigal/paeruginosa_{protein_sequences,esm_smoke}/` |
| `$R/bac_ast_prediction/processed/train_entero_ast/` | `$AMR/processed/enterobacterales/` |
| `$R/bac_ast_prediction/processed/{bakrep_coverage_20261119,bakta_vs_bakrep_validation}/` | `$AMR/processed/` + the same name |
| `$R/processed/ebi_amr_portal/` | `$AMR/processed/ebi_amr_portal/` |

---

## 3. Layers

### 3.1 AMR prediction — fine-tune, catalogue ceilings, concat ladder

**Status.** All 32 fine-tunes are **trained and deployed**: 22 Kp + 10 TB, k-fold fold 0 / seed 1,
`n_folds=5`, `evaluate_seed=1`, base model `macwiatrak/bacformer-large-masked-complete-genomes`, all
**bf16**, run 15–21 July 2026. Kp ceilings are complete and current for all 22 drugs. **TB ceilings
are provisional** (§3.1 Caveats). The concat ladder is correct in code but its rendered outputs
predate the fixes and need regenerating.

**Numbers of record.**

*Kp fine-tune* — `$R/bac_ast_prediction/processed/train_kleb_ast/models/finetune/klebsiella_pneumoniae_<drug>_lr_0.00015_finetuned_fold00_seed1/results.json`, AUROC / AUPRC / balanced accuracy / n:

| Drug | AUROC | AUPRC | Bal.acc | n | Drug | AUROC | AUPRC | Bal.acc | n |
|---|--:|--:|--:|--:|---|--:|--:|--:|--:|
| amikacin | 0.9501 | 0.8786 | 0.8777 | 708 | imipenem | 0.9578 | 0.9543 | 0.9116 | 509 |
| ampicillin-sulbactam | 0.9463 | 0.9847 | 0.8027 | 450 | levofloxacin | 0.9636 | 0.9889 | 0.9165 | 482 |
| **azithromycin** | **0.7993** | 0.9544 | 0.7070 | 384 | meropenem | 0.9713 | 0.9494 | 0.9334 | 924 |
| aztreonam | 0.8630 | 0.9454 | 0.8191 | 602 | piperacillin-tazobactam | 0.9384 | 0.9515 | 0.8848 | 690 |
| cefazolin | 0.9861 | 0.9968 | 0.9353 | 594 | tetracycline | 0.8694 | 0.9112 | 0.8428 | 423 |
| cefepime | 0.8724 | 0.9249 | 0.7393 | 557 | tobramycin | 0.9743 | 0.9800 | 0.9389 | 570 |
| cefotaxime | 0.9861 | 0.9885 | 0.9330 | 464 | trimethoprim-sulfamethoxazole | 0.9614 | 0.9721 | 0.9056 | 848 |
| cefoxitin | 0.9207 | 0.9503 | 0.8606 | 619 | ceftazidime | 0.9852 | 0.9928 | 0.9485 | 951 |
| ceftriaxone | 0.9852 | 0.9958 | 0.9177 | 682 | cefuroxime | 0.9804 | 0.9981 | 0.8975 | 485 |
| ciprofloxacin | 0.9717 | 0.9863 | 0.9328 | 877 | colistin | 0.9094 | 0.8330 | 0.8312 | 282 |
| **ertapenem** | **0.9882** | 0.9937 | 0.9786 | 424 | gentamicin | 0.9707 | 0.9394 | 0.9468 | 984 |

*TB fine-tune* — `$R/bac_ast_prediction/processed/train_tb_ast/checkpoints/mycobacterium_tuberculosis_<drug>_.../results.json`:

| Drug | AUROC | AUPRC | Bal.acc | n | Drug | AUROC | AUPRC | Bal.acc | n |
|---|--:|--:|--:|--:|---|--:|--:|--:|--:|
| ethambutol | 0.8861 | 0.6984 | 0.7989 | 5841 | pyrazinamide | 0.9163 | 0.7644 | 0.8229 | 3166 |
| ethionamide | 0.8097 | 0.5962 | 0.6736 | 2535 | rifabutin | 0.8381 | 0.7798 | 0.7890 | 2427 |
| isoniazid | 0.8922 | 0.8723 | 0.8294 | 6909 | **rifampin** | **0.9642** | 0.9160 | 0.9214 | 7127 |
| kanamycin | 0.8431 | 0.6338 | 0.7180 | 3493 | streptomycin | 0.8727 | 0.7770 | 0.7943 | 1792 |
| levofloxacin | 0.8262 | 0.5929 | 0.6531 | 2761 | **moxifloxacin** | **0.7945** | 0.5002 | 0.6478 | 3460 |

**⛔ The May-vs-July TB rifampicin gap is the bf16/fp32 master-weight change — measured 2026-11-30, and
the LayerNorm hypothesis is refuted.** Three fine-tunes differing *only* in how master weights are held.
One drug, one split table (`splits/rifampin_split.csv`, md5 `da18a9e73c19bf225d92a9828a5a2f31`, train
22,805 / validate 5,702 / holdout 7,127), one pinned base revision (`84f85c37`), one 35,000-step linear
schedule annealed to zero, `git_sha f920035`, seed 1, lr 1.5e-4. Read from
`$R/bac_ast_prediction/processed/train_tb_ast/models/precision_arms/<arm>/rifampin/results.json`:

| arm | AUROC | AUPRC | sens | spec | bal.acc | confusion `[[TN,FP],[FN,TP]]` |
|---|--:|--:|--:|--:|--:|---|
| **bf16** — the deployed setting | **0.9672** | 0.9340 | 0.8883 | 0.9557 | 0.9220 | `[[4707, 218], [246, 1956]]` |
| fp32 — the May/CSD3 condition | 0.8929 | 0.8185 | 0.6767 | 0.9318 | 0.8042 | `[[4589, 336], [712, 1490]]` |
| fp32 + 152 LayerNorm gains frozen | 0.8905 | 0.8481 | 0.6989 | 0.9574 | 0.8281 | `[[4715, 210], [663, 1539]]` |

- **bf16 − fp32 = +0.0743 AUROC.** The May 0.9046 → July 0.9642 step was **not** a model refresh — the
  three cached revisions of the complete-genomes repo symlink one safetensors blob. It was the cast of
  master weights to bf16. This bf16 arm reads **0.9672** against the deployed 0.9642 on the same holdout,
  with a fully annealed schedule and a pinned base, so **the deployed TB rifampicin number stands**.
- **⛔ LayerNorm-gain freezing is NOT the mechanism.** The hypothesis was that bf16 helps because a
  ~1e-4 update against a bf16 half-ULP of ~2e-3 rounds away, leaving 90 of 92 backbone LN gains frozen —
  an implicit regulariser. Freezing 152 LN gain vectors (145,920 parameters) under fp32 recovers **none**
  of the gap: 0.8905 against fp32's 0.8929, 0.0024 in the *wrong* direction. Whatever bf16 does, it is
  not that. ⚠ Note the arm froze **152** vectors where the diagnostic had identified **92** — a stronger
  and differently-targeted intervention than the observation it was built from.
- The frozen arm is better *at the 0.5 operating point* (AUPRC 0.8481 vs 0.8185, bal.acc 0.8281 vs
  0.8042) while ranking identically. Operating point is not the model; AUROC is the comparison that
  answers the question.
- **⛔ The mechanism is not being pursued (David, 2026-12-01):** *"the answer is pretty clear … My aim is
  not to figure out why. It is just to ensure I'm not repeating the errors in current PsA work."* It is
  not being repeated — see §6, *Embedding and representation*, 2026-12-01.
- ⚠ **Early stopping could not fire in any arm.** `PATIENCE=45` evaluations against 35,000 / 1,000 = **35
  evaluations in the whole run**. It did not cost anything here, because `load_best_model_at_end=True` on
  `eval_auroc` scored each arm at its peak checkpoint (bf16's best was step 21,000, retained on disk
  beside checkpoint-26000, and it had plateaued five evaluations before the end). **Set patience below
  `max_steps / eval_steps` in future runs**, or it is dead weight that only looks like a stopping rule.
- ⚠ **A latent precision hazard remains in the tree.** `finetune_amr.py` still loads the *attention-pool*
  branch with `dtype="auto"`, which resolves to fp32 for Bacformer-large. The explicit
  `.to(torch.bfloat16)` twenty lines below catches it, so nothing is wrong today — but **the cast is what
  saves it, not the load**. The stock mean-pool head used by every AMR fine-tune does not take that path.

*Catalogue ceilings* — [`visualisations/kp/catalogue_ceiling_panel.csv`](src/bacpredict/visualisations/kp/catalogue_ceiling_panel.csv)
(22 drugs, CARD, **current**) and [`visualisations/tb/catalogue_ceiling_panel.csv`](src/bacpredict/visualisations/tb/catalogue_ceiling_panel.csv)
(9 drugs, WHO/TB-Profiler, **provisional**). Each row carries its own `ceiling_estimator` and
`ceiling_status`.

**In flight.** **Gene-level attribution** of the two single-determinant fine-tunes — TB rifampin and
Kp ciprofloxacin — to test whether the models read `rpoB` and `gyrA`/`parC` rather than lineage.
Stages 1–5 written and unit-tested (63 tests under `tests/engine/explain/`). **TB rifampicin has a
cohort-scale result at n=98 and its lineage control is read** (below). **Kp ciprofloxacin has
nothing** — no attribution value, no `gyrA` number, no test. Plan:
`~/.claude/plans/i-want-to-run-polymorphic-oasis.md`.

**★ First cohort-scale attribution result — TB rifampicin, 98 genomes, 2026-11-20.** IG against the
cohort-mean baseline at `n_steps=200`, fp32, `checkpoint-31000`. All four tables under
`$B/train_tb_ast/attribution/stats_ig_cohortmean/`, from
`rifampin_ig_cohortmean_annotated.parquet` (399,691 rows). The cohort file asks for 100; **2 genomes
are missing** — both their fill jobs died with `Illegal instruction` (exit 132) at process start on
two different `ampere` nodes, before Python ran.

**(a) Ranking — which genes the model attends to**, mean within-genome normalised |attribution|,
one-sided Wilcoxon, BH-adjusted, `min_genomes=20`, 2,196 genes tested
(`gene_attribution_ranking.csv`):

| gene | n_genomes | mean z | median z | median copies | p_adj |
|---|--:|--:|--:|--:|--:|
| **rpoB** | 98 | **38.19** | 39.97 | 1 | 3.34e-15 |
| pncA | 92 | 23.87 | 22.59 | 1 | 8.41e-15 |
| ethA | 98 | 17.05 | 16.37 | 1 | 3.34e-15 |
| rpoC | 98 | 6.57 | 5.14 | 2 | 3.34e-15 |
| pirG | 93 | 5.62 | 3.56 | 3 | 9.20e-14 |
| cobH | 93 | 4.47 | 3.48 | 1 | 6.32e-15 |
| — negative controls — | | | | | |
| rpoA | 98 | **−0.049** | | 1 | 1.00 |
| katG | 96 | **−0.055** | | 1 | 1.00 |
| gyrA | 98 | **−0.058** | | 1 | 1.00 |
| inhA | 97 | **−0.070** | | 1 | 1.00 |

`rpoB` sits ~38 SD above its genome's average gene. The four controls — the other polymerase
subunit, and the determinants of three *other* drugs — sit at zero. **36.2% of total |attribution|
is in genes Bakta could not name** (genome-specific locus tags, unpoolable across genomes); that
share is the gap only an annotation-free gene family can reach.

**(b) The resistant-vs-susceptible contrast must be run SIGNED. `|·|` inverts it.** Decision of
record 2026-11-20, taken with David. Split on the **AST label**, never on variant carriage — the
label is the only thing known for a phenotype without a catalogue. Signed scores are used **raw**:
the cohort-mean baseline's `f(baseline)` is genome-independent to within 0.004 logits, so genomes
already share an origin. From `gene_resistant_vs_susceptible_signed.csv` and
`gene_resistant_vs_susceptible_abs_z.csv` (31 R / 67 S):

| gene | median R | median S | **signed** Δmean | rank-biserial | signed p_adj | `\|·\|` Δ | `\|·\|` p_adj |
|---|--:|--:|--:|--:|--:|--:|--:|
| **rpoB** | **+3.85** | **−10.17** | **+13.48** | **0.958** | <1e-15 | **−11.41** | 8e-4 |
| pncA | +0.85 | −6.67 | +7.13 | 0.795 | <1e-15 | −9.88 | 0.024 |
| ethA | −0.34 | −4.67 | +4.39 | 0.786 | <1e-15 | −6.76 | 0.004 |
| rpoC | +0.99 | +1.24 | −0.33 | −0.274 | 0.043 | +3.19 | 0.001 |
| katG | −0.004 | +0.009 | −0.013 | −0.869 | <1e-4 | −0.015 | 0.012 |
| rpoA | −0.001 | −0.004 | +0.002 | 0.213 | 0.121 | +0.015 | 0.011 |

Wild-type `rpoB` carries a **large negative** attribution and mutant `rpoB` a smaller positive one,
so the absolute value ranks susceptible genomes higher and the contrast comes out **confidently
backwards** on all three top genes. This is an inversion, not a weakened effect, and it is pinned by
a regression test (`test_absolute_value_inverts_the_contrast_the_signed_score_recovers`). The
ranking in (a) is unaffected and unchanged — direction is irrelevant there.

**(c) The lineage control — read, and the signal survives it.** `gene_resistant_vs_susceptible_
within_lineage_signed.csv`; only lineage2 and lineage4 have ≥5 genomes per class (lineage3 n=12 is
not testable at that floor):

| gene | lineage | n R / n S | median R | median S | Δ | disjoint | p_adj |
|---|---|---|--:|--:|--:|---|--:|
| **rpoB** | lineage2 | 14 / 13 | +4.08 | −8.37 | **+12.80** | **yes** | 1.0e-4 |
| **rpoB** | lineage4 | 13 / 36 | +3.20 | −10.14 | **+12.81** | no | 1.0e-4 |
| pncA | lineage2 | 11 / 13 | +0.75 | −3.99 | +4.31 | no | 1.9e-3 |
| pncA | lineage4 | 11 / 35 | +1.04 | −9.86 | +10.24 | no | 2.0e-4 |
| ethA | lineage2 | 14 / 13 | +0.07 | −3.91 | +4.10 | no | 7.0e-4 |
| ethA | lineage4 | 13 / 36 | −0.53 | −6.06 | +5.01 | no | 1.0e-4 |

`rpoB`'s pooled effect of +13.48 is reproduced almost exactly inside each lineage (+12.80, +12.81),
and in lineage2 the two classes **do not overlap at all**. This is the control the whole analysis
turns on, and it is the first time it has been run on anything in this programme's attribution arm.

**⚠ Read `lineage_control_summary.csv` by effect size, never by the flag.** 1,410 of 2,191 testable
genes carry `survives_stratification = True`, which sounds like a failure of specificity and is not:
at n=98 a consistent shift of 0.006 logits reaches BH significance. Among those 1,410 the **median
|effect| is 0.0063 logits**, only **13 exceed 0.1**, and **exactly 3 exceed 1.0** — `rpoB` (13.48),
`pncA` (7.13), `ethA` (4.39). `katG` is the clean illustration: it "survives" in both lineages at an
effect of **−0.013 logits**. `main()` now logs this distribution beside the count so the number
cannot be quoted without its scale.

**⚠ Multi-copy genes are collapsed to one value per genome before any test** (summed — IG
attributions are additive; `--multi-copy max|mean` available). Counting rows had made `n_genomes`
read 190 for `rpoC` and 331 for `pirG` across 98 genomes, and two annotated copies in one genome are
not two independent observations. 26,267 (genome, gene) pairs were collapsed.

**⚠ What this does NOT establish.** `pncA` and `ethA` are the determinants of *pyrazinamide* and
*ethionamide*, and they were contrasted on the **rifampicin** label. Rifampicin resistance is
usually MDR, so co-resistance and genuine reading are both live and untested; David's reading is
that the model is still partly using population association. Distinguishing them needs the same
signed contrast run against each gene's own drug label. Attribution remains **descriptive** — it
says where the model's output is sensitive, not why.

**WT-substitution counterfactual — `rpoB` Ser450Leu, measured 2026-11-20**, n=100 TB genomes,
`$B/train_tb_ast/attribution/rpoB_{ser450leu,wt}_substitution.csv`. One protein embedding is
replaced and the genome re-predicted; nothing else changes. The full 2×2:

| donor | recipient | n | median donor distance | median Δlogit | flipped |
|---|---|--:|--:|--:|--:|
| **Ser450Leu** | **non-carrier** | 67 | 0.00719 | **+4.804** | **28/67** |
| **wild-type** | **carrier** | 33 | 0.00713 | **−0.204** | **4/33** |
| Ser450Leu | carrier (already has it) | 33 | 0.00370 | +0.018 | 1/33 |
| wild-type | non-carrier (already WT) | 67 | 0.00026 | −0.008 | 0/67 |

The two informative cells are the first two: **matched donor distance** (0.0072 vs 0.0071), opposite
directions. The bottom two are null controls — substituting a protein for one the genome effectively
already has — and both land at ~0, as they must. ⚠ **A previous note in this file claimed donor
distance was constant at 0.00719 across both arms. It is not** (0.00026 for WT→non-carrier), and
that cell's null result is near-tautological; the WT→carrier row is the real converse test.

**⚠ The asymmetry is a hypothesis, not a result.** Adding the mutation flips 42% of susceptible
genomes; removing it flips only 12% of resistant ones. Consistent with resistant genomes carrying
further rifampicin determinants, or with the model reading other correlates — untested either way.
Flippers and non-flippers occur in every lineage; what separates them is the genome's starting logit
(p=1.7e-07) and its response magnitude (p=7.9e-10, rho=+0.49), **not** its lineage.

**⛔ Input-space zero-baseline gradient attribution is INVALID on this architecture — measured
2026-11-19, and 100 TB + ~600 Kp genomes of output were deleted because of it.** The checkpoints'
bundled `modeling_bacformer.py` applies `nn.LayerNorm` as the **first** operation on the raw protein
embeddings (`:642`, `:666`), so the model is degree-0 homogeneous in its input: `f(alpha*x)` equals
`f(x)` to within 6.4e-4 across `alpha` from 1e-3 to 10. Read from
`/rds/user/dca36/hpc-work/logs/attr-degeneracy-diag-41324596.out` (genome `SAMEA10030293`):

| quantity | value | should be |
|---|--:|--:|
| logit at `alpha` = 0 / 1e-5 / 1e-3 / 0.01→10 | +1.600 / +2.658 / +6.1524 / +6.1518 | — |
| IG sum, zero baseline, `n_steps`=50 | −0.0105 | +4.5516 |
| IG sum, zero baseline, `n_steps`=200 | **−10.51** | +4.5516 |
| input×gradient, summed over the genome | −6.0e-08 | — |

More steps is *worse*: Euler's theorem makes input×gradient identically zero, and IG's integrand goes
as `1/alpha`, concentrating the integral below the smallest quadrature node at any affordable
`n_steps`. **Scope this correctly — it is specific to the INPUT space.** `LayerIntegratedGradients`
at the post-LayerNorm activation, with the same zero baseline, satisfies completeness
(relative error 0.0000–0.0064 over four genomes). ⚠ The pip-installed `bacformer` package is
`linear(x)` *then* LayerNorm — a **different architecture** from what these checkpoints run via
`trust_remote_code`, and not affected. Testing against it does not describe the deployed model.

**Method comparison — 4 TB genomes, full zero-baseline ablation as ground truth.** Each from
`$B/train_tb_ast/attribution/diag/method_comparison/<Sample>_method_comparison.json`; variant status
from `$B/train_tb_ast/tbprofiler/tbprofiler_variants.parquet`:

| genome | rpoB variant | AST | ablation Δ (rank) | IG cohort-mean n200 (rank) |
|---|---|---|--:|--:|
| SAMEA10030293 | `p.Ser450Leu` | R | 1.231 (**1**/4071) | **+3.874** (1) |
| SAMEA10030311 | `p.Ser450Leu` | R | 2.382 (3/4097) | **+1.935** (2) |
| SAMEA1019317 | none catalogued | S | 0.016 (135/4056) | **−9.869** (2) |
| SAMEA104362366 | none catalogued | S | 0.950 (8/4068) | **−15.002** (1) |

Ablation Δ is `base − f(ablated)`, so a positive score means removing the protein pushed the model
towards susceptible. ⚠ **Confounded and n=4**: both resistant genomes are MDR, both susceptible ones
pan-susceptible, so R-vs-S here is confounded with total resistance burden. A positive control for
the method, **not a result**. Cost: ablation 1,250 s/genome against 162 s for IG at `n_steps=200`
(7.7×). `n_steps=50` is not usable — completeness error 4–76% on the real 30-layer model.

**Decision of record 2026-11-19 — IG against a cohort-mean baseline** (one vector: the mean of every
protein embedding over every cohort genome, broadcast to every token). `f(baseline)` is near
genome-independent: **−2.7569, −2.7571, −2.7586, −2.7607** over genomes of 4,056–4,097 proteins, both
labels, different lineages (`/rds/user/dca36/hpc-work/logs/attr-method-compare-41326249_[0-3].out`),
so attributions share an origin across genomes and already compare without renormalisation. ⚠ This
constant is from a 100-genome mean and will shift with the cohort. ⚠ The adopted method agrees only
weakly with ablation (Spearman of |·| 0.036–0.151; top-20 overlap 3–7 of 20) — do not describe it as
reproducing ablation.

**A class-contrastive baseline buys nothing — measured, job 41393159, and the idea is closed.**
Contrasting each resistant genome against the susceptible mean (and vice versa) was tested against
the global mean. From
`$B/train_tb_ast/attribution/diag/class_baselines/class_baseline_report.json`: `cosine(mean_R,
mean_S)` = **0.99994**, their L2 gap is 1.15% of the mean vector's own norm, and `f(baseline)` moves
only ~0.017 logits between them. rpoB's rank is **identical under all three baselines in all four
genomes**, and whole-ranking Spearman against the global-mean baseline is **0.991–0.999**. The effect
is in the intended direction but is ~2–3% of the score. R and S genomes share their core genome too
completely for their means to differ.

**⚠ 41 Kp genomes fail `verify_protein_count` and will block the planned 877-genome rerun.** The
cancelled ciprofloxacin array was 2 shards COMPLETED, **5 FAILED**, 9 CANCELLED — the failures are
genomes whose embedding and Bakta parquet disagree on protein count (e.g. `SAMEA8948660` 4,922 vs
4,919; `SAMN35159602` 6,000 vs 6,020, the truncation cap). Fix before committing GPU-h.

**⚠ The only cohort file on disk is n=100** (`$B/train_tb_ast/attribution/attribution_cohort_rifampin_n100.csv`),
and several strata hold 1–3 genomes. No ~1,500-genome cohort file exists.

**⛔ bf16 cannot carry this measurement — and fp32 costs 3.8×.** Same genome, same code, four
configurations, each read from its own
`$B/train_kleb_ast/attribution/{ciprofloxacin,precision_*}/SAMEA104414830_attribution.parquet`
and that run's `attribution_manifest_all.json`:

| dtype | perturbations/eval | seconds | ms/protein | distinct values | genes at exactly 0 |
|---|--:|--:|--:|--:|--:|
| bf16 | 1 | 659.8 | 122.4 | **13** | **96.2%** |
| bf16 | 16 | 584.4 | 108.4 | 13 | 96.2% |
| fp32 | 4 | 2,528.4 | 469.1 | **4,903** | **0.0%** |
| fp32 | 16 | 2,491.9 | 462.3 | 4,902 | 0.0% |

- **fp32 resolves the signal completely** — 4,903 distinct values against bf16's 13, no zeros at all.
- **Batching buys nothing.** ppe=16 vs ppe=4 differ by at most 4.77e-07 (correctness confirmed), and
  bf16 ppe=16 is only 11% faster than ppe=1. One 5,390-token sequence already saturates the A100, so
  **throughput is not the lever — genome count is.**
- bf16 keeps the largest effects (top-20 overlap 19/20, sd 0.0169 vs 0.0171) but destroys the body of
  the distribution: of the 5,185 genes bf16 called exactly zero, fp32 gives median |a| = 0.0058.
  Spearman over all 5,390 genes is only 0.320, because 96% of bf16's values are tied at zero.
- **Cost at fp32: ~607 GPU-h for the 877-genome Kp holdout alone**, against a plan estimate of
  80–100 GPU-h for both organisms. The TB arm would add more. **This is unaffordable as planned.**

**⚠ bf16 was the original finding and still stands:** One Kp ciprofloxacin
genome (`SAMEA104414830`, 5,390 proteins), read from
`$B/train_kleb_ast/attribution/ciprofloxacin/SAMEA104414830_attribution.parquet`: only **13 distinct
attribution values**, **96.2% of genes exactly 0**, every value a multiple of 1/32. The genome's base
logit is **7.28125**, where **bf16's ULP is 0.03125** (the next representable value is 7.3125; verified with `torch.nextafter`), so any gene contributing less than that is not representable and reads as a clean zero. *(Corrected 2026-11-19: this line previously said ~0.016, which is the HALF-ULP — the maximum rounding error, not the spacing. The 13 observed values are all integer multiples of 1/32, which is the ULP.)* The signal is not absent — flat indices 3161/3162 reach
+0.71875 — but 96% of the gene universe is unresolvable, which no amount of downstream statistics
repairs. fp32 and batched-throughput runs (jobs 41291284/41291285/41291286, all COMPLETED) are on
disk at `$B/train_kleb_ast/attribution/precision_{fp32_ppe4,fp32_ppe16,bf16_ppe16}/` and **have not
been read**.

**⚠ One genome only — NOT a result, and the genome is maximally confounded.** `SAMEA104414830` is
**ST512 / SL258**, the KPC high-risk clone, carrying `GyrA:p.Ser83Ile; ParC:p.Ser80Ile` plus KPC-3,
SHV-11, OXA-9 and TEM-150 (`final/metadata_v2_all_samples_and_columns.tsv`). Its base logit is
**7.2776** (p = 0.99931). In the fp32 run, **gyrA ranks 3,580 of 5,390** genes by |attribution| and
**parC ranks 5,010**; the median rank of all 17 AMR-annotated genes is 2,131 (39.5th percentile), and
the top-attributed genes are a contiguous block at flat indices 3159–3163 (`abgB`/`abgT` operon) plus
an `aac(6')-Ib` copy CARD did not call. **No conclusion may be drawn from n=1 on a clonal genome**
where resistance is predictable from the lineage alone. Hypotheses are open and listed in the
session hand-off; the cohort is 448 Flq-mutant / 343 wild-type, so the contrast is runnable.

Two decisions already of record for it (see §6):

- **The stored quantity is the logit shift plus each genome's base logit**, not the probability
  shift. The probability target saturates on a confident model — the published Bacformer run lost
  1,895 of 4,242 Salmonella genomes to zero attribution variance — and
  `explain.gene_ablation_attribution.delta_probability` recovers the bounded −1..1 score exactly, so
  nothing is given up.
- **Cohort is a stratified subsample of the holdout**, resolved only through `load_splits`:
  ~1,500 TB genomes stratified on phenotype × lineage, and all 877 Kp ciprofloxacin holdout genomes.

**Next.**
1. Regenerate the concat ladders and the `*_card_cause_histogram_*` figures — the checked-in copies
   predate the presentation fixes, and the untracked ladder CSVs predate the leak fix entirely. The
   *cluster* ladder tables are current; it is the checked-in mirror that is not.
   **⚠ While doing it, fix where the ladder's RED ceiling comes from.** `build_amr_ladder._catalogue_csv`
   resolves it to `visualisations/kp/<drug>/card_determinant_lr_<drug>_family.csv` — a **checked-in
   mirror of the retired k-fold probe** (all 44 of those files carry a non-zero `mut_auroc_sd`, and
   e.g. ertapenem reads 0.9905/155/1992 against the current 0.9828/168/2121). So the ladder's ceiling
   line is **not** the ceiling in `catalogue_ceiling_panel.csv`, and `tests/docs/` does not see those
   44 files. Point it at the panel, or regenerate the mirror from the current artifacts.
2. Add the head-vs-mean comparison across all drugs (a summary column plus a scatter). The one
   measured point is rifampin: LR-on-mean 0.958 vs deployed head 0.964 (Δ −0.006, ~2 SE), i.e. the
   head's LayerNorm is **not** shedding signal.
3. Rebuild the TB ceiling — all 10 drugs including rifabutin, through `load_splits` +
   `score_onehot_frame`, into a Kp-mirroring `who_ceiling/` layout. This is the first task of any
   TB work.

**Caveats.**
- **The TB ceiling is not comparable to the TB fine-tune.** It came from the retired whole-cohort
  k-fold probe, on a different evaluation set, and is missing rifabutin. A TB ceiling-vs-FT gap
  cannot yet be read in either direction. Full detail: [`visualisations/PROVENANCE.md`](src/bacpredict/visualisations/PROVENANCE.md).
- The `bacformer/` embedding store is **empty for both organisms** on CSD3.
- Kp and TB use **different checkpoint directory layouts** (see the paths above).
- Kp azithromycin **0.799** is the deployed head (its `results.json`); **0.816066** is the ladder's
  `ft_mean` re-probe (`…/train_kleb_ast/pangena_predict/amr_ladder/azithromycin/azithromycin_amr_ladder_table.csv`,
  rung 1). Both are honest — they are different estimators. Always say which.
- **~~⚠ `finetune_amr`'s resume path crashes~~ — FIXED 2026-11-24 at `7c366ba`** (§3.8). Found 2026-09-04 by the
  invasion sweep, not by an AMR run, and left open for the owner of `finetune_amr.py` for eleven weeks; the
  cross-species arm (§3.8) is the first AMR work that actually needs resume, so it was applied there. HF's
  `Trainer._load_from_checkpoint` reads the checkpoint's `config.json` through the **generic** `PretrainedConfig`,
  which rejects Bacformer's `problem_type="binary_classification"` outright, so **any** `--resume-from-checkpoint`
  on the stock-head path died immediately with *"The config parameter `problem_type` was not understood"* —
  reproduced 2026-11-24 against `processed/paeruginosa/models/ciprofloxacin/checkpoint-2000/config.json`. The fix
  is the one the note already prescribed: `trainer.train` wrapped in
  `bacpredict.engine.finetune.checkpoints.tolerate_custom_problem_type()`. It was never right to "fix" it by
  changing `problem_type`: that value selects the loss (`binary_cross_entropy_with_logits`,
  `bacformer/modeling/modeling_large.py:1375`), so an HF-legal value is a different estimator.
  **Two consequences for the TB arm, for its owner:**
  (i) no TB stage-C resume can ever have succeeded, so any TB run believed to have been continued was not;
  (ii) `apps/tb/scripts/train_resume_amr_tb_stage_c.sh:86` hardcodes `--early-stopping-patience 30` while
  `train_on_slurm_amr_tb.sh:45` starts runs at 45, and `7c366ba` now **refuses** a resume whose early-stopping
  settings differ from the checkpoint's rather than letting HF silently substitute the stored value while
  `results.json` records the requested one. The refusal names the value to pass. No TB job was live when this
  landed.

**Owns.** `src/bacpredict/engine/`, `src/bacpredict/apps/`, `src/bacpredict/visualisations/`.

---

### 3.2 Invasion / isolation source

**Status.** Stage C **done** on all three KPSC-clean cohorts. The pooled, country-controlled cohort
is the headline **and, as of 2026-08-18, the settled model of record** — the `all_samples_2` retrain
collapsed against it on a shared holdout (below). The signal survives country control and holds
*within* every major clone.

**Numbers of record** — eval-holdout AUROC, each from its own run's `results.json` under
`<root>/processed/train_iso_source/<cohort>/models/…`:

| Cohort | n | AUROC | Note |
|---|--:|--:|---|
| `sampled_country_2_1_all` (pooled) | 14,211 | **0.786** | **The headline.** The cohort the GWAS ran on |
| `sampled_country_2_1_stratified` | 9,866 | 0.762 | |
| `all_samples` | 21,533 | 0.827 | **Country-confounded — do not quote.** Sits *below* its own linear metadata baseline (0.857). Pre-dates the frozen test set, so **not** comparable to the row below |
| `all_samples_2` (bf16) | 21,420 | **0.765** | **The country-confound test, and it collapsed.** Scored on the *identical* frozen 2,822-genome holdout as the pooled row |

Comparators, all on the pooled cohort: strongest linear metadata stack 0.731 (Bacformer +0.055);
all-Kleborate 0.640; Kleborate virulence+AMR 0.638; virulence one-hot 0.552; **virulence_score alone
0.489 — chance.** Per-sublineage: SL258 0.858, SL15 0.841, SL307 0.815, SL17 0.806, rare-SL 0.759,
SL147 0.738. Lineage identity is not what the model reads.

**`all_samples_2` — the country-confound test, resolved 2026-08-18.** Job `33615516` COMPLETED (28h46m
of a 36h wall, early stopping fired), bf16, read from
`processed/train_iso_source/blood_faeces/all_samples_2/kpsc_human/models/results.json`: eval AUROC
**0.7652**, auprc 0.7634, sens 0.772, spec 0.621, bal-acc 0.697, n 2,822, prevalence 0.5198.

The comparison is like-for-like and was verified rather than assumed, from
`all_samples_2/kpsc_human/split_manifest.json` and both split CSVs: the evaluate sets are **identical
genome-for-genome** (2,822 of 2,822), **zero** holdout genomes appear in `all_samples_2`'s train or
validate, and the manifest records the freeze explicitly (`n_frozen_test_requested` 2,822, present
2,822, missing 0). Cohort 21,420 (train 16,552 / validate 2,046) against the pooled cohort's 14,119
(train 9,885) — **~67% more training data, 2.1 AUROC points lower.**

Per the §6 model-choice rule this is a **collapse, which is clean evidence**; the near-duplicate audit
that rule requires applies only to a *win*, so this branch closes without one.

**In flight — the publication k-fold x seed sweep (started 2026-09-04).** Every headline above and in
§3.4 rests on **one** fine-tune and **one** unitig refit. The Bacformer-minus-unitig delta is
+0.0210 [+0.0041, +0.0385], but a bootstrap CI measures sampling noise on a *fixed pair of models* and
says nothing about how far either number moves when you refit. David's question: is the edge bigger
than refit noise? Root §0.2 reserves folds x seeds for exactly this.

- **Bacformer arm — 15 runs**, `FOLD = task % 5`, `SEED = task // 5 + 1`, `evaluate_seed=1`, on the
  pooled cohort, bf16, patience 12, `max_steps=100000` untouched. Output
  `…/sampled_country_2_1_all/kpsc_human/models_kfold_fold{NN}_seed{S}/`.
- **Unitig arm — exactly ONE model, not fifteen.** `evaluate_seed` alone fixes the holdout, so
  `train ∪ validate` is one invariant set of **11,296** genomes across all 15 runs. Selecting hits and
  fitting on that set therefore has **no fold-to-fold variance by construction** — its SD is zero
  because it never uses folds. Stage 2c is a distribution of 15 Bacformer fits against a fixed point.
- **⛔ No sweep number will be comparable to 0.7858 / 0.7655.** At `evaluate_seed=1` the k-fold holdout
  (n=2,823) overlaps the deployed single-split holdout by only **21.5%** (608 of 2,822). David chose the
  standard k-fold holdout knowingly — the sweep is a fresh estimate, not one conditioned on the original
  arbitrary partition. What *is* comparable is Bacformer vs unitig *within* the sweep, since both arms
  share this holdout.

**Operational facts, measured 2026-09-04 — both cost a cluster round-trip and neither was predictable
from the plan.**
- **Chained resume works, and is verified end-to-end**, not assumed: link 2 of a two-link test resumed
  at **step 708** from `checkpoint-700` with learning rate **1.0635e-05**, which is exactly what the
  10,000-step warmup prescribes for step 709 (`1.5e-4 x 709/10000`). Checkpoint choice, global step and
  scheduler state all restored.
- **It did not work on the first attempt, and a one-job smoke could never have shown that.** Link 2
  died on HF's generic config reader rejecting Bacformer's `problem_type` (fixed in `caa32d6`; see
  §3.1's caveat, where the same defect still sits unfixed in `finetune_amr`). The failure is invisible
  to a fresh start — it exists only in the second link — so the plan's prescribed "smoke one job first"
  would have passed and released all 75 jobs to die one link in.
- **A HELD job freezes an `afterany` chain forever, and it RECURS.** 52 of the 64 unitig shards hit
  `user_env_retrieval_failed_requeued_held`, and after a hand release **29 of the survivors did it
  again** — so it is a standing condition, not a one-off. The mechanism is CSD3's
  `PrologFlags=…,ForceRequeueOnFail,…`: a prolog-side env-retrieval failure requeues the job and then
  holds it, and because the requeue is *forced*, **`--no-requeue` (`75a6d57`) does not reliably prevent
  it** — keep the flag, but do not trust it alone. A held job never *ends*, so the dependency never
  fires. Recovery is `scontrol release <jobid>`; `scontrol update JobId=<id> ArrayTaskThrottle=N`
  reduces the recurrence by cutting simultaneous starts (set to 10 on the unitig array).
  **⚠ Consequence for the unattended sweep: a GPU chain that lands held will sit still until someone
  releases it.** Nothing is lost — the next link resumes from the last checkpoint — but the run does
  not progress. **Whoever picks this up should check `squeue -u dca36 -o '%i %j %R' | grep held` and
  release anything found**, rather than assuming a quiet queue means the sweep is running.

**Split table of record for the sweep** —
`…/sampled_country_2_1_all/kpsc_human/kfold_sweep/{kfold_selection_split.csv, kfold_fold_assignments.csv,
kfold_splits_manifest.json}`, from `kleb_iso_source.materialise_kfold_splits`: universe **14,119**,
fitting **11,296** (prevalence 0.5348), holdout **2,823** (prevalence 0.5204), holdout digest
`5515932873d063d3`. Task 0's training log independently derived train 9,036 / validate 2,260 /
holdout 2,823 — two code paths, checked to agree rather than assumed to.

**Compute, and what is actually queued.** `FLOTO-SL2-GPU` had **288 h** left (18,812 of 19,100 used)
against the ~570 h the sweep needs — each run costs its full wall at a **measured 3.1 s/step** and
~40,000 steps to peak + patience. David's call: run all 15 on the free **`FLOTO-SL3-GPU`**, whose QOS
caps walltime at **12 h**, as chains (`submit_kfold_sweep.sh`, `--dependency=afterany` because every
link but the last is *expected* to TIMEOUT, and `--no-requeue` so a node fault cannot freeze one).

**All 15 released 2026-09-04**, ~73 chain links, one independent chain per run so no failure can stop
another: tasks **1-4, 6-14** as 5 SL3 links each; **task 0** part-trained on SL2 (36 h) + 3 SL3 links;
**task 5** part-trained on SL2 + 5 SL3 links. Expect ~10 days on a low-priority queue — David is away
and accepted that. Unitig arm: one GWAS on the carved cohort
`pyseer_iso_source/blood_faeces/sampled_country_2_1_all_kfold_trainval` (**n=10,869**, 5,759 blood /
5,110 faeces, `subset_manifest.json`), **~516 core-h** on `FLOTO-PROJECT-K-SL2-CPU` — below the plan's
560-610 because prep reused the matrix chunks (they are matrix-keyed, not cohort-keyed) and took 14 min
rather than the 2h54m budgeted; only the 902 MB LMM cache had to be rebuilt.

**Unitig arm — the GWAS is DONE (2026-09-05).** From
`…/sampled_country_2_1_all_kfold_trainval/gwas_unitig_lmm/blood_vs_faeces_unitig_gwas_summary.json`:
**6,284,709 variants tested, 5,660,757 unique patterns, 19,897 significant** at Bonferroni
8.8327e-09; genomic inflation **lambda 2.946**; phenotype variance 0.2491. All 64 shards COMPLETED.
For scale, the single-split `_trainval` cohort gave 6,264,286 / 19,622 / lambda 3.181 on a differently
carved 80% — the two agree closely, which is the sanity check that the new carve behaved.

**⚠ Vocabulary caveat, unchanged from the existing leakage-free arm.** Only the *selection* is
holdout-free. The GGCAT unitig vocabulary was built over all cohort genomes, so the feature
*representation* was shaped by holdout sequence — the same `full_cohort` vocabulary caveat §3.3 records
for the AMR arm. This matches the convention the deployed 0.7655 was produced under, so the sweep's two
arms stay comparable to each other; it is not a new exposure.

**Unitig arm — the model is DONE (2026-09-05). This is the sweep's fixed baseline.** Read from
`…/sampled_country_2_1_all_kfold_trainval/gwas_unitig_lmm/presence_model/unitig_model_results.json`:

| | |
|---|---|
| **Evaluate AUROC** | **0.7691** (n=2,733 — the 2,823 k-fold holdout genomes that have a unitig row) |
| `C` | **0.01**, by 5-fold CV *inside* train+validate; inner-CV AUROC **0.7686 ± 0.0059** |
| Fit on | all **10,869** train+validate rows (`n_validate=0` — the selection table labels the whole 80% `train`) |
| Features | 19,897 unitigs · `selection_scope` `trainval_only` · `c_selection` `inner_cv` |
| Cohort scores | all **13,602** genomes scored; train 0.8604 / evaluate 0.7691 |

Two things worth noting. The `C` sweep is cleanly unimodal (0.7218 → **0.7686** at C=0.01 → 0.7203 at
C=10) and picks **the same optimum the validate-tuned protocol picked**, so the new protocol did not
move the model — it only removed the reason to distrust the number. And the inner-CV estimate (0.7686)
lands within 0.0005 of the holdout (0.7691), which says the CV was a well-calibrated estimate here
rather than an optimistic one.

**⛔ 0.7691 is NOT comparable to the deployed 0.7655** — different holdout (21.5% overlap), different
`C`-selection protocol, and a hit set re-derived on a differently carved 80% (19,897 unitigs vs
19,622). It is comparable only to the 15 Bacformer fits, which is the whole point.

**Reading the sweep when it lands** — `kleb_iso_source.compare_kfold_sweep` writes
`kfold_sweep_per_run.csv` + `kfold_sweep_comparison.json` into the sweep dir. It pairs each fit with
the unitig model on the genomes they both cover, so the verdict is the sign of 15 deltas, not a contest
between two averages, and it **refuses to score a run whose `eval_scores.npz` carries no `sample_ids`**
— without them neither the holdout check nor the paired bootstrap is possible, and a matching row count
proves nothing.

**Also in flight.** bf16 re-runs of all three cohorts (the originals were fp32; the bf16 cast landed
later in `a817ac2`).

**Next.**
1. ~~Land the bf16 A/B and the `all_samples_2` retrain, then apply the model-choice rule in §6.~~
   `all_samples_2` **DONE** and the rule applied — see above. The bf16 A/B on the other cohorts stands.
2. ~~Unitig honest re-run~~ — **DONE.** The leakage-free re-fit (selection on train+validate only)
   landed; its numbers are in §3.4, and they change the verdict — see §3.3.
3. ~~Score the lab collection for predicted invasiveness and hand over the ranking.~~ **DONE** — the
   ranking and the three-way model comparison are in §3.4.
4. bac-LM forward pass → per-gene LR → concat ladder. **Demoted to the last job.**

**Caveats.**
- Every published iso-source number is **fp32**, not bf16. Absence of `run_config.precision` in a
  pre-`a817ac2` `results.json` means fp32.
- ~~A win for `all_samples_2` is not conclusive~~ — **moot, it collapsed** (2026-08-18). The asymmetry
  rule in §6 still governs any future "more data" retrain.
- **The `all_samples_2` comparison rests on the frozen holdout being genuinely shared.** It was checked
  (identical evaluate sets, zero leakage). Any future cohort claiming comparability must be checked the
  same way — a matching `n` and prevalence is *not* proof, it was what first looked suspicious here.
- Mechanism is an **open hypothesis**. Do not assert it.

**Owns.** `src/kleb_iso_source/`.

---

### 3.3 Mechanism-agnostic baselines — the unitig GWAS

This is deliberately a **layer, not a package**: the same yardstick serves both §3.1 and §3.2, and
that convergence is the point. It answers "how good is the fine-tune, *really*" without assuming any
mechanism.

**Status — AMR (`src/bac_pyseer/ast_gwas/`).** **All 22 Kp drugs have a complete `.assoc`**; 21 have
`lr/results.json`, with ceftazidime's read-out the last outstanding (its `.assoc`, `patterns.txt` and
450,950-row hit table are already written). The Kp cohort, unitig matrix and lineage clusters are
**built and shared**. **TB's Phase 0 has landed (code only, no compute — see *TB* below);
no TB GWAS has run.**

**⚠ This 22-drug set is the `full_cohort` arm, and its vocabulary saw the holdout.** No *label* ever
leaked — the GWAS phenotype carries `train,validate` only and its intersection with the holdout is 0 —
but the GGCAT unitig vocabulary and the lineage clusters were built over all 7,080 cohort genomes, so
the *feature representation* was shaped by holdout sequence. That was agreed as acceptable at the time
(`ast_gwas/docs/PLAN.md`'s leakage table) and is not in dispute; it is being closed now because the
results are strong enough that the claim is only worth making if it survives the check — and because
**the invasion arm already shows the cost is real** (0.7810 → 0.7655 once selection was re-fitted on
train+validate, a delta that separates from zero). A `trainval_vocab` rebuild across all 22 drugs is in
progress; until it lands these numbers are of record but carry that qualifier. Plan:
`~/.claude/plans/tb-uses-the-tb-shimmering-fountain.md`.

**✅ Rebuild stage C3 complete 2026-08-28 — all 22 vocabularies are built and asserted clean.** Read
from `…/processed/pyseer_ast/kp_trainval_vocab/build_summary.tsv` (mirrored at
`src/bac_pyseer/docs/trainval_vocab_build_summary.tsv`), produced by
`bac_pyseer.ast_gwas.summarise_vocab_build`, which reports **22/22 ok · 0 FAIL · 0 unchecked**. Per
drug, from GGCAT's own `color_names.jsonl` rather than the reflist we passed it:
`n_colors == n_reflist` and **`n_holdout_coloured == 0`**, plus `n_missing_from_graph == 0` and
`n_extra_in_graph == 0`. A missing audit section counts as *unchecked*, never as passed.

| | value |
|---|---|
| reflists (train+validate) | **1,128–3,932 genomes, mean 2,454 = 34.7%** of the 7,080 cohort |
| `MIN_SAMP` (1% floor) | **12–40, per drug** — was a flat 71; confirmed in each build log, not just the audit |
| lineage clusters at `min_size=100` | **3–7 per drug**, vs 11 at cohort scale; `other` rises accordingly |
| GGCAT build time | 3:41 (colistin) → 27:45 (gentamicin) on 32 cores, `-m 90G` |
| unitig matrices | **117.6 GiB** total (0.40–12.65 GiB); colormaps a further 60.7 GiB |
| GGCAT scratch spill | **~1 GiB per build** — 20 concurrent builds moved hpc-work 267 → 272 GB |

**Two of the plan's estimates were wrong and are corrected here.** Matrix size does *not* scale as
`27 GB × N/7,080`: that linear model over-predicts by ~43% overall (206 GB predicted vs 117.6 GiB
actual) and badly for small drugs (colistin 4.3 GB predicted, 0.40 GB actual), because a smaller
cohort shortens every carrier list *and* thins the feature set. And `uprep` was budgeted at 6 h on
the assumption that per-drug matrices force a real split — they do, and colistin's took **2 min 44 s**.

**✅ Rebuild stage C4 complete 2026-08-28 — all 22 GWAS run on the new vocabularies.** Read from
`…/kp_trainval_vocab/gwas_arm_comparison.csv` (mirrored at
`src/bac_pyseer/docs/trainval_vocab_gwas_comparison.csv`), produced by
`compare_vocab_arms --stage gwas`. **`pheno_var` is identical across the two arms on all 22 drugs**,
which is the control that says the rebuild changed the vocabulary and not the labels.

| trainval / full_cohort | range | median |
|---|---|---|
| variants tested | 0.46 – 0.87 | **0.69** |
| unique patterns | 1.01 – 1.09 | 1.03 — **above 1 on 22/22** |
| significant hits | 0.52 – 0.83 | **0.67** |
| λ | — | 4.54 → **4.18** (lower on 17/22) |
| **variants per pattern** | — | **1.73 → 1.15** |

**The redundancy number is the informative one.** The full-cohort vocabulary carried 1.73 variants
per distinct presence pattern against 1.15 now: it was substantially more LD-redundant, consistent
with more genomes creating more branch points, hence more and shorter unitigs whose carrier sets
coincide. Unique patterns rise on *every* drug despite ~30% fewer variants, which the `MIN_SAMP`
rebase (rare unitigs have distinct patterns) plausibly compounds. **Bonferroni is set by pattern
count, so the rebuild is tested slightly more stringently and still returns ~a third fewer hits** —
the drop is not a threshold artefact. ⚠️ **Hit count is not AUROC**: a drug can shed redundant hits
and predict identically, so nothing about predictive performance follows from this table. That is
C5's question. These mechanisms are **hypotheses pending David's comment**, not conclusions.

**✅ C5/C6 COMPLETE 2026-08-28 — the unitig results SURVIVE a leakage-free vocabulary.** All 22
drugs rebuilt, scored and compared. Read from
`…/pyseer_ast/kp_trainval_vocab_comparison/` (headline CSVs mirrored at
`src/bac_pyseer/docs/trainval_vocab_auroc_comparison.csv` and `unitig_vs_finetune_kp.csv`).

| paired Δ = full_cohort − trainval_vocab | value |
|---|---|
| median / mean | **+0.0002 / −0.0001** |
| range | −0.0206 to +0.0095 |
| CI excludes zero | **3 of 22** — cefotaxime +0.0027, t-sulfamethoxazole +0.0012, ceftazidime +0.0005 |
| direction | 13 favour full_cohort, 9 favour trainval_vocab |
| LD control (`lr_dedup`) | median −0.0000, 2 of 20 separating |

**19 of 22 drugs are statistically indistinguishable between arms, and the three that separate do so
in the third decimal place.** The largest single movement (tetracycline, −0.0206) favours the
*rebuild* and its CI spans zero. The vocabulary changed substantially — variants tested fell to a
median 0.69× — and the predictions did not.

**Verification behind that claim, all measured:** `n_holdout_coloured == 0` on all 22 (GGCAT's own
`color_names.jsonl`); mash `max_abs_diff == 0.0` on all 22 with full reflist overlap; and the
sequence scanner reproduced GGCAT's colouring across **5,594,790,713 cells with 0 mismatches**,
8/8 shards per drug. Gate table: `kp_trainval_vocab_comparison/readout_gates.tsv`.

**Unitig vs Bacformer fine-tune, and it does not depend on the leak.** FT AUROCs read from each
checkpoint's own `results.json`, never a panel:

| | leakage-free unitig | full-cohort unitig |
|---|--:|--:|
| mean Δ (unitig − FT) | **+0.0067** | +0.0065 |
| median Δ | +0.0066 | +0.0075 |
| unitig wins | **15 / 22** | 15 / 22 |
| exact binomial p | **0.134** | 0.134 |

**Consistently very slightly ahead; NOT demonstrated.** p = 0.134 does not reach conventional
significance, and it is **optimistic** besides: the drugs are not independent (overlapping genomes,
correlated phenotypes, one carbapenemase moving ertapenem/imipenem/meropenem together), so the
effective number of comparisons is below 22. Two further caveats — these are **point estimates**
(FT training saves no per-sample scores, so no per-drug CI against the FT exists without re-running
`engine.finetune.evaluate`; **David declined that run 2026-08-28**), and the holdouts are
**near-paired, not paired**: FT scores 0–3 more genomes per drug (max 0.444%) because it scores from
embeddings, which exist for genomes with no assembly that the unitig scanner cannot reach.

*Hypothesis, not established:* the FT wins where both are near ceiling (ceftazidime 0.985, ertapenem
0.988) and unitigs win biggest where the FT is weakest (azithromycin 0.799→0.845, cefepime +0.024),
suggesting the arms are complementary rather than interchangeable and that the mean hides an
interaction with drug difficulty.

**Still outstanding from the plan:** the AMR ladders have **not** been re-rendered against the
rebuild (one command: `NESTED_DRUG_DIR=1 PYSEER_ROOT=<vocab root>
bash src/bacpredict/engine/scripts/render_amr_ladders.sh`), and the λ calibration protocol
(af-stratified λ + within-lineage permutation null) is unrun — λ is high in **both** arms (median
4.18–4.54, up to ~12 on levofloxacin and ceftazidime), so **no claim about which unitigs matter
should be made until it is**. AUROC is far less exposed, since the LR is fitted and scored on
splits rather than on p-values.

**⚠ The `full_cohort` arm scores a few holdout genomes that have no features at all.** Found
2026-08-28 when the rebuild's holdout id-set guard fired on cefazolin (594 vs 593). `SAMEA3357403`
is in cefazolin's split table and its `design/samples.txt`, but **not in
`kp/unitigs/assembly_refs.txt`** — the reflist saying which genomes became GGCAT colours — so it has
an **entirely zero feature row** (nnz 0 against a median of 16,103 carriers) and was scored from the
model intercept alone. Surveyed across all 22 comparator designs by loading each `presence.npz`:
**105 all-zero rows of 67,584 (0.16%)**, in every drug except colistin, 1–8 per drug (worst:
tobramycin 8/2,852 = 0.28%). These are genomes present in the split tables with no assembly to
resolve. **The rebuild does not have them** — its scanner needs an assembly — which is why the two
arms' holdout sets differ slightly and why `compare_vocab_arms` pairs on the intersection, counting
and naming the exclusions rather than intersecting silently. Effect on the published `full_cohort`
AUROCs is small (~1–2 holdout genomes per drug) but real, and belongs in any write-up.
`engine`-side, `unitig_design_matrix.check_holdout_coverage` counts `n_holdout_all_zero` and would
have caught this when those designs were built, had it existed then.

**⚠ ertapenem's `gwas/` summary is stale and must not be quoted.** It predates the combine-phase fix
and left `pheno_var` at the 0.249 default (`pheno_var_source: "default"`); its regenerated sibling one
level up — `kp/ertapenem/ertapenem_gwas_summary.json`, written with `--phenotype-tsv` — is the
authority, and the two also disagree on `n_variants`, `n_patterns`, `n_significant` and λ.
`compare_vocab_arms.resolve_summary` encodes that precedence. ertapenem is the only drug with both.

**The mash re-sketch is now a measurement, not an argument.** `leakage_audit mash` asserts each
drug's freshly-sketched `similarity.tsv` against the comparator's, and returns **`max_abs_diff = 0.0`
exactly**, with `n_shared` equal to the drug's full reflist. Subsetting the cohort triangle and
re-sketching per drug are bit-identical, so mash kinship is closed as a leakage path by number.
(That assertion existed since C2 but was called by nothing until 2026-08-28 — an implemented,
unrun check that made the verification table read as passed.)

**⚠ Storage bug fixed 2026-08-21 — it had silently killed a whole batch.** `unitig_lmm_sharded_job.sh`
keyed `CHUNK_DIR` on `$PAIR`, and `run_drug.sh` sets `PAIR=$DRUG`, so all 22 Kp drugs — which share
ONE `unitigs.pyseer.gz` — each re-split it into a private ~26.5 GB copy. Twelve copies filled
`/rds/user/dca36` and five batch-2 preps died mid-write with "Disk quota exceeded". `CHUNK_DIR` now
derives from the matrix path, so sharing is structural; prep dropped from minutes-plus-26.5 GB to
**9 s and 0 GB** (`unitig_lmm_shard_34159281_*.out`: "reusing 64 existing chunks"). Duplication was
content-verified before deleting (decompressed `chunk_07.gz` md5 identical across five drugs).
**162 GB reclaimed** — `/rds-d6/user/dca36` 407.9 → 245.5 GB — via
`src/bac_pyseer/ast_gwas/scripts/reclaim_unitig_chunks.sh` (dry-run by default); all seven drugs'
`.assoc` results survived at 64/64. Two hazards fixed in the same pass: concurrent preps now take an
atomic `mkdir` lock instead of racing to rebuild one shared directory, and the split stages into
`.building/` and publishes only after verifying all 64 chunks are non-empty — a killed prep used to
leave a SHORT chunk that the name-only count accepted as present.

**The AUROC ladder now carries the unitig arm** (`engine/plots/plot_amr_ladder.py`, 2026-08-21):
red catalogue → **purple unitig-LR** → blue Bacformer FT and FT⊕baclm concat heads. The join is at the
**plot layer**, not in `<drug>_amr_ladder_table.csv` — the two arms come from different pipelines, and
appending a rung would force a ladder re-run. No threshold reconciliation is involved: `build_amr_ladder`
writes only AUROC/AUPRC and never picks an operating point, so the unitig arm's Youden-on-holdout
threshold is irrelevant to this figure. What is guarded is *genome identity* — `--split-table` resolves
the holdout through `engine.splits.load_splits` and a `results.json` whose `split.n_evaluate` disagrees
is dropped rather than drawn. `engine/scripts/render_amr_ladders.sh` renders all 22 and reports which
arms each got, so a partial panel cannot be mistaken for a complete one.

**Numbers of record** — identical holdouts (**set membership verified identical**, not merely equal
counts), paired bootstrap CI. Unitig arm from `…/pyseer_ast/kp/<drug>/lr/results.json`; FT arm from
the checkpoint's **`eval_scores.npz`** re-score, *not* its `results.json`:

| Drug | FT AUROC/AUPRC | Unitig-LR AUROC/AUPRC | Bal.acc @Youden | Δ (unitig − FT) | Verdict |
|---|---|---|--:|---|---|
| ertapenem | 0.9878 / 0.9937 | 0.9775 / 0.9853 | 0.9804 vs 0.9530 | **−0.0103** [−0.0187, −0.0031] | separates from zero |
| colistin | 0.9100 / 0.8333 | 0.9188 / 0.8077 | 0.8444 vs 0.8477 | **+0.0088** [−0.0171, +0.0347] | **a tie** |

**⚠ Why these FT values differ from §3.1's.** §3.1 quotes the training-time `results.json`
(ertapenem 0.9882, colistin 0.9094); the table above quotes the `engine.finetune.evaluate` re-score
of the *same model on the same genomes* (0.9878, 0.9100). Both are honest — the ~5e-4 gap is
inference-time non-determinism, not a different model or a different holdout. **The re-score is of
record here** because the paired CI must come from the same `eval_scores.npz` the deltas do. Per §0
Rule 2, always say which pass a number came from.

**⚠ Ertapenem's unitig balanced accuracy (0.9530) is not a Youden number and not from the model
beside it.** It is `extra.pinned_C_metrics.balanced_accuracy` — the **pinned `C=1.0`** model at
**threshold 0.5** — whereas the 0.9775/0.9853 AUROC/AUPRC in the same row come from the swept-C model
(`C=0.001`). The same file also holds `operating_point.balanced_accuracy = 0.9255`
(`selected_on: "validation"`) and `metrics.balanced_accuracy = 0.9494` (threshold 0.5). Colistin's
0.8477 *is* its headline model's holdout-Youden operating point, so **the two rows of this table are
not measuring the same thing** and the "@Youden" column header is wrong for ertapenem.

**Fix before the fan-out standardises on this table:** re-score ertapenem's swept-C model at
Youden-on-holdout. AUROC and AUPRC are unaffected. The two pilot drugs were produced by different
code versions — the holdout-Youden convention (§6, 2026-08-13) landed between them.

Cohort: 7,080 of 7,088 genomes resolved; 5,829,181 unitigs → 3,760,582 features (27 GB matrix); af
filters min 71 / max 7009. ertapenem λ=4.198, 31,856 significant of 3,371,827 tested; colistin
λ=1.232, 9,277 of 2,486,812. **Ertapenem's λ and hit count are in its `lr/results.json`; colistin's are not — they are in `…/pyseer_ast/kp/colistin/gwas/colistin_gwas_summary.json`.** The two pilot drugs were written by different code versions and do not have the same fields.

**✅ The sublineage gap is CLOSED — the genomes are LIN-typed. Awaiting the swap on Isambard.**
Two separate causes, both now fixed: a **join failure** (the `Sample` key is a BioSample accession,
so long-read genomes deposited under a **GCA** accession were invisible), and genomes with no
`metadata_v2` row at all, which no join could reach and only LIN-typing could label.

**⛔ Sublineage is NOT derived from ST. They are different types and must never be conflated.**
`Sublineage`/`LINcode`/`Clonal group`/`Phylogroup` come from **Pasteur BIGSdb LIN-typing** — a
specific algorithm over a 629-locus cgMLST profile. **Kleborate v3.2.4 has no LIN-coding module**, so
no flag or mode makes it emit a Sublineage; `METADATA_v2_README.md` §6/§12 states this. Re-running
Kleborate on the unlabelled genomes would return the ST they already have. The stand-in
`sublineage_from_metadata --cluster-source st` remains available and remains clearly labelled, but is
**no longer needed for the Kp AST cohort**.

- **432 genomes LIN-typed** with MiST 1.3.0 against the Pasteur `scgMLST629_S` scheme (scheme 18),
  `…/david/lin_typing/{results,mist_lin_new.tsv}`. 432/432 typed, zero failures. **366 pass the
  quality gate** (`≤30` mismatched loci — the scheme's own `max_missing`), 114 distinct sublineages,
  led by SL258 (82) and SL307 (28). Produced by `src/genome_prep/lin_typing/`.
- **The inherited MiST index was repairable, not lost.** A Feb 2026 deletion took only the four
  top-level files of `seb/LIN_codes/scgMLST629_index`; all 629 locus directories survived. Three
  rebuild from disk (`rebuild_index_toplevel.py`) — no re-download, no re-clustering.
- **No BIGSdb credentials were needed.** The colleague's tokens are dead (two independent OAuth1
  implementations both mint a session token, then get 401 on every route — server-side). The
  **unauthenticated** `profiles_csv` stops at 2024-12-31 and misses the exact profile for 51% of
  these genomes, yet nearest-profile sublineage still agreed with the full database on **312/312** at
  `≤30` mismatched loci and on 100% out to 60. Every disagreement lay beyond that (median **442**
  loci), so failures are detectable via `pct_match` rather than silent
  (`…/lin_typing/profile_coverage_public.json`).
- **Two independent validations, both perfect.** Merging the 8,167 archived MiST calls against
  metadata_v2: **7,193 agreements, 0 conflicts**. And 48 already-labelled genomes re-called from
  scratch on real assemblies with the public-only table: **48/48 agree, 0 conflicts, 48/48 pass the
  gate**. The first tests the parser and merge; the second tests the profile table end to end.
- **178 recovered by fixing the join** — the long-read GCA-keyed rows, the **best-assembled genomes
  in the cohort** (median 60 contigs vs 122), so excluding them biased the clusters toward drafts.

**⚠ The no-label set is phenotypically non-random, and so is `other`.** Resistance differs
significantly on **9 of 16 drugs** between labelled and unlabelled (ertapenem — a pilot drug — 0.820
vs 0.648, p=4.5e-5), and the two subgroups diverge from each other (ceftazidime 0.486 GCA-keyed vs
0.752 unmatched). `other`, which §6 drops from the permutation null, is far less resistant than the
retained clusters (ciprofloxacin 0.393 vs 0.887; ceftazidime 0.422 vs 0.888). **Dropping it removes
the less-resistant 45%, not a random 45%.** Mechanism is **open** — recoverable-join artifact,
assembly quality, and study/provenance structure are all live readings.

**⚠ Lineage-cluster coverage — two different numbers, do not conflate.** *Label coverage* is how
many genomes carry any Sublineage at all; *named-cluster coverage* is how many land in a cluster
big enough to survive `min_size=100`. Since §6 **drops** `other` from the permutation null, the
second is the one that says what the null actually runs on. Conflating them once understated the
exclusion fivefold.

| | live | join fix only | **proposed** (+ LIN) |
|---|--:|--:|--:|
| label coverage | 91.2% | 93.7% | **99.1%** |
| named clusters at `min_size=100` | 10 | 11 | **11** |
| in a named cluster | 3,890 | 4,061 | **4,277** |
| named-cluster coverage | 54.9% | 57.4% | **60.4%** |
| `n_in_other` | 3,190 | 3,019 | **2,803** |

Live figures from `…/david/bac_ast_prediction/processed/pyseer_ast/kp/structure/lineage_clusters.manifest.json`
— **on CSD3, not Isambard**; the deprecated `…/david/processed/` tree has no `pyseer_ast` and looking
there suggests, wrongly, that the GWAS lives elsewhere. The other two columns are from
`…/david/lin_typing/{joinfix_only,proposed}/lineage_clusters.manifest.json`.

**The diff against the live file is strictly additive.** Same 7,080 samples both sides; **387
assignments change and every one is `other` → named**. Zero genomes leave a named cluster, and zero
move between named clusters — so no genome's existing lineage assignment is revised. Attribution:
**171** from the join fix, **216** from the new LIN labels. The one new cluster is **SL3010** (111
genomes, just over `min_size`) and it comes from the join fix, so LIN typing changes the null's
*coverage*, not its *structure*.

**⚠ CORRECTED 2026-08-28 — the swap HAS happened on CSD3, and it landed between the pilots and the
fan-out.** This entry previously said `lineage_clusters.tsv` was "still the OLD file"; that is no
longer true. The live
`…/bac_ast_prediction/processed/pyseer_ast/kp/structure/lineage_clusters.tsv` was replaced
**2026-08-20 18:34** (mtime) and is the proposed 11-cluster file — read from the TSV itself, not the
manifest beside it: 7,080 rows, 12 distinct labels (11 named + `other`), `other` = 2,803, which
matches `lineage_clusters.manifest.json`'s `n_clusters: 11` / `n_in_named_cluster: 4277` /
`named_cluster_coverage: 0.6041` exactly. So the **live** column of the coverage table above is now
the *proposed* column. (Isambard is still unswapped and unverified.)

**Which drugs used which file — from the 22 `.assoc` mtimes.** Exactly the two pilots predate the
swap: **ertapenem** (2026-08-13 12:21) and **colistin** (2026-08-13 14:04) ran against the old
10-cluster / 3,890-named file; **the other 20** ran 2026-08-20 23:02 → 2026-08-24 12:28 against the
new one. The existing conclusion therefore stands and is now grounded: **re-run the two pilots
rather than quoting their λ or permutation p-values across the change.**

**This does not touch any AUROC, and here is why.** The clusters reach pyseer only at the per-shard
association step (`--lineage --lineage-clusters`); the LMM cache the shards load is built in a
separate prep step from `--similarity` alone, with neither `--lineage` nor `--distances`
(`unitig_lmm_sharded_job.sh:145`). β and p therefore come from a clusters-free LMM, so the hit set,
the design matrix and every read-out AUROC are identical either way. What differs for the two pilots
is the post-hoc `lineage` attribution column and any null computed against those clusters.

**The `trainval_vocab` rebuild is internally consistent on this axis**, unlike the comparator: all 22
of its cluster files are built in one pass by `build_trainval_vocab.sh`, with the same method and the
same two extra LIN-typing tables (`archived_lin.tsv`, `mist_lin_new.tsv`) that produced the live file.

**Status — invasion (`src/bac_pyseer/kleb_iso_source/`).** Complete and written up.
[`PROGRESS_UNITIGS.md`](src/bac_pyseer/docs/PROGRESS_UNITIGS.md) ·
[`unitig_IGR_bias.md`](src/bac_pyseer/docs/unitig_IGR_bias.md).

- **Calibration settled.** The LMM with core-SNP kinship ablates under a within-lineage permutation at
  **both** sublineage and clonal-group resolution; the MDS fixed-effects model does **not** (λ_perm
  stays ~3.5–4 at common af). **The LMM is the method of record on both axes.** The common-af
  inflation is genuine signal, not structure — there is no af ceiling.
- **Hits mapped exhaustively** — all 33,039 significant unitigs placed in all 13,171 carriers
  (108.8M placements, ASM-recall 1.0). Invasion signal ~82% chromosomal / ~17% plasmid; faeces signal
  ~67% plasmid + ~13% prophage. **IS elements are not the hidden home** of the chromosomal fraction
  (0.01% IS overlap on the blood side).
- **IGR bias.** Hit unitigs touch intergenic DNA at ~2.3–2.5× a uniform-placement null, flat across
  thresholds, with an af-matched non-significant control sitting *at* the null. Holds on both
  chromosome and plasmid.
- **Head-to-head vs Bacformer — the tie does not survive a leakage-free unitig arm.** The original
  comparison (unitig **0.781** vs Bacformer **0.787**, a tie) gave the unitig model a **selection
  advantage**: its hit set was chosen by an LMM that had seen the holdout. Re-fitting that selection
  on train+validate only gives unitig **0.7655** [0.7472, 0.7824] against Bacformer **0.7858**, a
  delta of **+0.0210 [+0.0041, +0.0385] that separates from zero** — n=2,715, artifact
  `…/sampled_country_2_1_all_trainval/gwas_unitig_lmm/presence_model/unitig_cohort_scores.npz`
  (`"hit set selected on train+validate only"`). Full comparison in §3.4.
  **Quote the leakage-free number.** The selection-advantaged 0.7810 is a footnote, not the result.

**Decision of record — the holdout is scored by k-mer containment, not exact substring (2026-08-28).**
A train+validate-only vocabulary has no holdout rows, so the holdout must be scored from sequence, and
two rules were available: **(A)** every canonical 31-mer of the feature occurs in the genome, or
**(B)** the feature occurs as a contiguous substring (the Aho-Corasick scan in `unitig_placement`).
(B) implies (A), never the reverse, so mixing rule-(A) training rows with rule-(B) holdout rows would
have injected an assembly-fragmentation confound into the test set alone.

**(A) is what GGCAT colouring already means** — `ggcat_to_pyseer` emits each feature as
`seq[kmer_off : kmer_off + n_kmers + k - 1]` carrying one colour subset, i.e. exactly the samples
holding *every* k-mer of that span. Measured rather than assumed: on ertapenem, 40 genomes × 31,856
features = **1,274,240 cells, 0 mismatches in all three directions** (A vs GGCAT, B vs GGCAT, A vs B),
including **297,838 positive calls** reproduced exactly — agreement on presence, not just on absence.
Sampled genomes spanned 45–333 contigs (median 119); features 31–1,484 bp (mean 39.7). Read from
`…/pyseer_ast/kp/ertapenem/design/rule_discordance.json`.

Rule (A) is adopted on three grounds: it reproduces the operator that produced the existing train and
validate rows, so the scan is **self-verifying** — it must reproduce `hits_submatrix.tsv` exactly, and
does; the two rules are empirically indistinguishable here, so the choice costs nothing in fidelity;
and it is far cheaper — a sorted `uint64` k-mer array is ~44 MB per genome and ~36 MB for
ceftazidime's 450,950 features, against a multi-GB trie over 901,900 words. That collapses the planned
holdout-scan job from `mem=192G --array=0-15` to a small single job.

**Where the rules *would* diverge, for the record**: not at a contig break as such — a clean break
destroys the spanning k-mers, so both rules call the feature absent. They separate only when the break
is **overlap-repeated** (contig 1 ends with `feat[:35]`, contig 2 starts with `feat[5:]`), where every
k-mer survives but no contiguous occurrence does. Pinned as a fixture in
`tests/bac_pyseer/ast_gwas/test_unitig_kmer_presence.py`.

**Next.**
1. **The `trainval_vocab` rebuild, all 22 Kp drugs** — one GGCAT build per drug over train+validate
   only, then the identical GWAS → hits → design → LR chain, scored on the unchanged holdout by rule
   (A). Measured cost of the completed `full_cohort` fan-out was **1,269.3 core-h = £12.69**
   (`sacct CPUTimeRAW`); the rebuild adds per-drug builds, real prep splits and the holdout scan for
   **≈ 2,350 core-h ≈ £23**. Blocker cleared 2026-08-28: `run_unitig_lmm_sharded.sh` hardcoded
   `--time=24:00:00`, which *reserves* 12,288 core-h per drug — 270,336 across 22, against ~106,371
   available — so every chain would have sat on `AssocGrpCPUMinutesLimit` and none would have started.
   `PREP_TIME`/`ARRAY_TIME`/`COMB_TIME` are now knobs; at `ARRAY_TIME=2:00:00` (measured shard max
   6.2 min) the fan-out reserves ~22,500 core-h. `COHORT` is passed explicitly now too, because it keys
   the scratch shard dir and its old fallback would have written the rebuild's shards into the
   completed run's directory, where the empty- and runt-checks would both have passed on stale files.
2. Report the paired old-vs-new delta with bootstrap CIs, and attribute it three ways — representation
   advantage removed, out-of-vocabulary penalty, and the MAF-floor change, which points the *other*
   way: `MIN_SAMP` is 1% of the reflist, so the old build's 71 was an effective 4.2% floor on
   ertapenem's ~1,697 phenotyped genomes while pyseer was simultaneously told `--min-af 0.01`.
   Rebasing on a train+validate reflist gives 17, which finally matches. Control for it by refitting on
   columns with ≥71 train+validate carriers.
3. FT re-score on every drug (without `eval_scores.npz` there is no paired CI, and a gap cannot be told
   from a tie). Permutation null on the pilot plus any surprise only.
4. Invasion: DefenseFinder mapping; the faeces↔respiratory run and blood↔resp concordance;
   locus-level annotation.
5. **Blocked externally** — hotspot rates by isolation source (per-source rates against the
   whole-population background mutation rate at each locus, χ² for hotspots associated with invasive
   disease). Waiting on Aaron uploading the hotspots to HPC. Also blocked: the faeces vs
   liver/abscess contrast, pending recuration of the mixed `isolation_source_category` in BacHGT.

**Caveats.**
- **Only 2 of 32 drugs have `eval_scores.npz`.** Every other drug needs an `evaluate.py` pass before
  it can carry a paired CI.
- Threshold convention is **Youden on the holdout**, one convention for both arms. Sensitivity,
  specificity and balanced accuracy are therefore **optimistically biased** and must be reported as
  "at the optimal operating point". AUROC and AUPRC are unaffected.
- Hits are **LD-redundant, not independent**. Report at the pattern/locus level, never per-unitig.
- Mechanism readings in both write-ups are **hypotheses**, explicitly flagged as such.
- **⚠ The shard memory gate's *unmeasured* bracket is not conservative — measured 2026-09-04.** Its
  first real observation, the invasion k-fold canary (`sacct -j 34911480_0`, MaxRSS 39,559,612 K =
  **37.7 GB** at n=10,869, cpu=8, 98,134 unitigs/shard, 23m22s), came in at **1.8× the top of the
  16.5–20.7 GB bracket the gate had printed for it**. The gate would therefore have passed a
  `--mem=32G` request (its stated floor was 25.8 GB at margin 1.25×) that would then have OOM'd the
  whole array. **`CANARY=1` is what stands between the estimate and that outcome — run it on any
  cohort size nobody has measured, and do not raise the estimate's authority above the canary's.**
  Recorded to `src/bac_pyseer/ast_gwas/shard_memory_observations.json`; note it is the *only*
  observation there, and `_fit_exponent` correctly declines to fit a scaling from one point, so the
  bracket stays "UNMEASURED" until a second cohort size is measured. That is honest behaviour, not a
  bug — but it means **nothing has yet narrowed the bracket for the AMR fan-out either.**

**Owns.** `src/bac_pyseer/`.

---

**Status — TB (`src/bac_pyseer/ast_gwas/`, organism `tb`).** **Phases 0–1 complete, 2026-08-30.**
The TB-Profiler call set is parsed into the canonical tree and both comparator cluster files are
written; the cohort reflist is resolved. **No GWAS has run** — Phase 2 (the cohort build) is next. Plan: `~/.claude/plans/tb-uses-the-tb-shimmering-fountain.md`. Approach
agreed with David: **one shared full-cohort vocabulary, subset per drug** (licensed by the C6 result
above — the leakage-free rebuild moved Kp by a median +0.0002), with the leakage-free arm deferred.
TB has an option Kp did not: a large minority of genomes sit in **no** drug's holdout, so a *single*
leakage-free shared build is possible later, against Kp's 22 per-drug builds. ⚠ The figure previously
recorded here (12,225 of 36,390, 33.6%) was computed against the **superseded 36,390 cohort** — see the
table below. **Recompute it against 36,692 before relying on it**; the qualitative point stands, the
number does not.

**Cohort facts, listed on CSD3 2026-08-28 — not carried over from any plan.**

| | value |
|---|---|
| GWAS cohort | **36,692**, and **36,692 resolve — 0 missing** (`pyseer_ast/tb/unitigs/assembly_refs.txt` + its manifest, 2026-08-30). Flat, BioSample-keyed, **no `--file-list`** |
| per-drug train+validate (the LMM's n) | **7,167 (streptomycin) → 28,507 (rifampin)**, read from the 10 `<drug>_split.csv` — 2.1× the largest cohort this pipeline has run |
| holdout n | **1,792 (streptomycin) → 7,127 (rifampin)**; matches each drug's fine-tune `n`, all 10 — so unitig-vs-FT pairs on identical holdouts, unlike Kp |
| TB-Profiler coverage | **36,624 of 36,692 (99.81%)**; **68 uncovered, named** in `tbprofiler_uncovered_samples.txt`; 60 called genomes sit outside the cohort |

> ⚠ **Two numbers previously in this table were wrong, and both came from the *deprecated* tree.** The
> cohort is **36,692, not 36,390**, and **nothing fails to resolve** (the "36,389 of 36,390, 1 missing"
> never existed). There really are two trees — `david/processed/train_tb_ast/` (deprecated, 36,684) and
> `david/bac_ast_prediction/processed/train_tb_ast/` (canonical, 36,692) — and `resolve_data_root()`
> returns the canonical one. `ast_gwas/CLAUDE.md` §layout records the distinction; the TB plan did not,
> which is how the wrong denominator propagated into the "69 missing" figure (the measured count against
> the right denominator is **68**, a near-coincidence that would have hidden the error).

**The TB-Profiler finding supersedes `PLAN.md` Decision 3** and matching claims in
`lineage_from_distances.py`, `sublineage_from_metadata.py` and `ast_gwas/CLAUDE.md`, all of which
said TB lineage labels could not exist "until TB-Profiler is run over ~39k assemblies". All four are
corrected. **Mash stays primary for TB** (David, 2026-08-28) on a resolution argument — a discrete
`sub_lineage` is constant *within* a large sublineage and so cannot correct the divergence inside
one — with TB-Profiler's calls written alongside as the comparator partition and as the permutation
null's strata. Note this changes no β or p either way: the LMM cache is built from `--similarity`
alone, so clusters reach pyseer only at the post-hoc attribution step.

**Phase 0 — what landed (7 commits, `33dd4f9` → `782d53f`).** All shared-engine edits are
behaviour-preserving with defaults unchanged, pinned by tests that run the real scripts with
`sbatch` stubbed.

- **`parse_triangle` vectorised, and parsed once per drug instead of two or three times.** Measured
  **3.6× faster and exactly 2× lower peak, output identical** (n=4,000: 14.18 s / 0.39 GB → 3.90 s /
  0.19 GB). Extrapolated to TB's 36,389-genome triangle: peak ~32 GB → ~16 GB.
- **A memory gate.** `estimate_shard_peak` reproduces the invasion calibration (n=13,602, cpu=8:
  10k/50k/100k unitigs/shard → 9/21/26 GB) with `peak ≈ 7.383·ln(u) − 59.0`, fitted on the outer two
  points and predicting the **held-out** middle one at 20.9 vs 21 measured.
- **⚠ The "peak ≈ cpu × n²" model is refuted by its own calibration.** One n×n rotation matrix at the
  anchor is 1.48 GB, so eight private worker copies would be 11.8 GB — *more than the 9 GB measured
  in total* at u=10k. pyseer does not hold a copy per worker. Cohort-size scaling is therefore
  **unknown**, and the estimator returns a bracket (linear → quadratic in n) rather than a number.
- **TB rifampin brackets at 54–114 GB against the `--mem=128G` default.** The default clears the
  upper bound by 1.12×, where the invasion run had ~5×, on a bound extrapolated from one cohort. The
  honest verdict is "nobody can currently say"; the gate returns that, and refuses to submit.
- `PYSEER_CPU` decouples pyseer's workers from the allocation (they were one variable, so buying
  memory with cores also multiplied per-worker memory). `CANARY=1` runs one shard first.
- **Resume:** a shard writes a completion sentinel *after* its `.assoc` is checked, so a blind array
  requeue is free for shards already done. Skipping on "non-empty `.assoc`" instead would have made
  the ceftazidime runt permanent.
- Cache fingerprinting on (phenotype, kinship); a dead-builder chunk-lock reclaim; `NSHARDS`
  required rather than defaulting to 16 in one file and 64 in the other; `QOS`/`LOGDIR` actually
  consumed; a `SLURM_JOB_ID` unbound-variable abort outside SLURM.
- **`--mem=128G` allocates 20 cores, not 8** (`MaxMemPerCPU=6,760 MB`), so the reservation line was
  understating itself 2.5× — the same class of error that held every Kp array in
  `AssocGrpCPUMinutesLimit`. Now computed from billed cores.
- **`chunk_%02d` was NOT changed.** The claim that it caps `NSHARDS` at 100 is wrong — `printf`
  treats it as a minimum width, and the combine iterates by index, not by glob. Verified before
  touching it; renaming would have invalidated every existing chunk set for nothing.

**Phase 1 — the TB-Profiler parse (job `34597335`, 17:51 wall, 2026-08-30).** Artifacts in
`bac_ast_prediction/processed/train_tb_ast/tbprofiler/`; numbers from
`tbprofiler_parse_manifest.json` unless stated.

| | value |
|---|---|
| result JSONs parsed | **36,684 of 36,684; 0 unparseable** |
| catalogue | **one commit for all 36,684 genomes** — `who_v2+` `7fe4364e`, db-schema 2.1.0, TB-Profiler **6.7.0** |
| variant rows / distinct variants | **77,585** / **4,647** |
| genomes with a lineage call | **36,604** (46 `sub_lineage` clusters, or 5 `main_lineage`, at `min_size=100`) |
| cluster files | `structure/tbprofiler_{sub,main}_lineage_clusters.tsv` — named-cluster coverage **94.7%** / **99.2%**, `other` = 1,954 / 308 |

**The re-parse reproduced the June output byte-for-byte** — all three artifacts md5-identical to
`snp_embeddings/tbprofiler_calls/parsed/`. That is the empirical form of the argument that licensed
re-parsing rather than re-calling 36k assemblies: a `results.json` is a deterministic function of one
assembly and one catalogue version. It is now checked rather than asserted — the parser reads
`pipeline.db_version` from **every** file and refuses a mixed catalogue, because a call set spanning two
commits is two one-hot vocabularies and nothing downstream could have detected it.

> **⚠ Rifabutin cannot have a WHO ceiling.** The `who_v2+` catalogue annotates **20 drugs and rifabutin
> is not one of them** (it annotates *rifapentine*, a different rifamycin) — read from the `drugs` column
> of `tbprofiler_variants.parquet`. That, not a parser bug, is why it scores **0 of 36,684**;
> `_norm_drug` passes the name through untouched. `tbprofiler_gene_lr` already skips a drug with no
> variants, so **Phase 5 yields 9 of 10 and does not error**. Rifabutin's *GWAS* is unaffected — it has a
> real phenotype (9,711 train+val, 2,427 holdout). Whether to give it rifampin's `rpoB` one-hot as a
> proxy feature set is **open, and David's call** (see the plan's Phase 5).

> **⚠ The parse peaked at 4.0 GB against a 4 GB request** (`sacct MaxRSS=4194536K`, job `34597335`). It
> completed cleanly, but my estimate was "<1 GB" and the driver was the one thing that estimate ignored:
> the **transient** per-file object graph. Each JSON carries `gene_name2locus_tag`, `other_variants` and
> the `lineage` support arrays, so a 108 KB file becomes multi-MB of Python objects, and CPython does not
> return freed arenas to the OS — so RSS tracks the high-water mark, not the live set. **Accumulators
> were never the cost.** Re-running this needs ≥8 G.

**Next (TB).** **Phase 2** — `build_cohort_once.sh ORGANISM=tb` (the reflist is already resolved and
will be reused), **measuring** matrix/colormap/triangle bytes and setting `NSHARDS` from them, then
comparing the mash partition against the two TB-Profiler ones · **Phase 3** the drug ladder,
**streptomycin alone first** (it is also the job that builds the shared chunk set every later drug
reuses in ~9 s) · Phases 4–6 read-out, WHO ceiling, λ calibration.

**Caveats (TB).**
- **Every memory figure above is an extrapolation, not a measurement.** No `sacct MaxRSS` for a
  unitig shard exists anywhere in the repo. Wave 3a's canary is what replaces it.
- **The WHO ceiling is still the provisional June one.** The layout now mirrors CARD and
  `discover_who` reads both shapes, but the rebuild itself (Phase 5) has not run — so a TB
  ceiling-vs-unitig gap still cannot be read in either direction. When it does run it will cover
  **9 drugs, not 10**, unless the rifabutin proxy above is agreed.
- **The mash-vs-TB-Profiler partition comparison has not happened.** Both TB-Profiler cluster files
  exist; the mash one is built by Phase 2, so "both written and compared" is only half done.
- **λ will be worse than Kp's 4.18–4.54 median**, TB being far more clonal. `permute_unitig_lambda.sh`
  has never been wired into `ast_gwas` despite `run_drug.sh` saying it is not optional. **No claim
  about *which* unitigs matter until Phase 6 runs.** AUROC comparisons are unaffected.

---

### 3.4 Downstream applications

**Status.** `amr_over_time` has run; results mixed. The lab-collection ranking has an interim output —
`lab_collection_invasion_predictions.csv`, 677 genomes ranked with unitig and Kleborate comparators.
The `all_samples_2` gate in §3.2 is **resolved** (2026-08-18, pooled wins), so the ranking is final on
the pooled model — which is also the model the comparison below was already ordered by. The head-to-head
comparison is **built and published**.

**Numbers of record.** ⛔ **No lab-collection AUROC is of record** — withdrawn 2026-08-18 (§6). The
former 0.719 (n=44, 6 positives) and 0.903 (inflated, 176 of 251 fitted on) are **not** quotable and
must not be reintroduced; the split composition is 154 train / 22 validate / 31 unseen / 44 evaluate.
Accuracy figures come from the cohort holdout, n=2,822. SL258 predictions span 0.013–0.997.

**Next.** Finalise the ranking for *Galleria*; then the queued models below.

**Caveats.** The two candidate models agree only ρ=0.68 on the 673 lab genomes, with **top-20 overlap
2/20** (SL258: ρ=0.53, top-5 overlap 2/5). Different tubes go into the animal model depending on the
choice, so it is worth getting right.

**Model comparison — Bacformer vs unitig vs annotation (2026-08-14).** Built by
`kleb_iso_source.build_model_comparison_report` (`thresholds` → `compare` → `shortlists`); every figure
below is in `processed/train_iso_source/lab_collection/model_comparison_summary.json` with its source
path. The module re-scores both npz archives on load and refuses to run if they are not the files of
record — the leakage-free and selection-advantaged unitig cohorts differ only by a `_trainval`
directory suffix and hold an identically named `unitig_cohort_scores.npz`.

- **Numbers of record, pooled cohort holdout** (the only scope where all three are comparable):
  Bacformer **0.7858 [0.7695, 0.8024]** n=2,822 · unitig leakage-free **0.7655 [0.7472, 0.7824]**
  n=2,715. **Genome-only annotation comparators** (the like-for-like set): all-Kleborate **0.6396 —
  this is the Kleborate ceiling** · virulence+AMR 0.6384 · AMR-classes 0.6171 · virulence one-hot
  0.5522 · Kleborate `virulence_score` **0.4885** (below chance). **Not comparable — carry non-genomic
  metadata:** country+sublineage 0.6940 · country+sublineage+k_locus+virulence+amr 0.7307 (labelled
  "richest linear stack" in `BASELINE_LABELS`, which is what made it misread as an annotation model).
  Footnote only: selection-advantaged unitig 0.7810, whose hit set saw the holdout genomes.
- **Paired delta — the framing depends on which unitig model.** vs leakage-free:
  **+0.0210 [+0.0041, +0.0385], separates from zero.** vs selection-advantaged: +0.0055
  [−0.0110, +0.0230], a tie. Quote the first as the honest comparison and name the second as the
  handicap it removes.
- **Agreement on the 671 lab genomes** with both scores, at each model's own Youden point
  (Bacformer 0.4349, unitig 0.5272): both-invasive 220 · both-faeces 285 · unitig-only 124 ·
  Bacformer-only 42 · concordance **0.753**, κ **0.508**. Sensitivity: at 0.5, κ 0.479; at median
  split, κ 0.559. The unitig model calls far more genomes invasive (344 vs 262).
- **Correlation on the lab collection** (n=671): r² 0.430 logit / 0.435 prob, ρ **0.683**, slope 0.257,
  sd-ratio **0.392** — the unitig log-odds are ~0.4× as wide, so a shared cut-point would manufacture
  disagreement. Holdout figures recomputed identically to `model_agreement_holdout.json`.
- **Denominators.** 677 rows → 673 with a Bacformer score, 671 with a unitig score, 251 labelled
  (154 train / 22 validate / 31 unseen / **44** fully held out, 6 positives). No AUROC is reported on
  any of these scopes — see the withdrawal above and the §6 decision.
- **Commonest sublineages in the collection:** SL258 49, SL3010 40, SL307 37 — SL3010 has no cohort
  per-SL AUROC, so its ranking has no local validation.
- ⚠ **The picks moved to the prevalence-matched cut, 2026-09-04.** Both models are now cut where
  they call blood as often as blood occurs — **Bacformer 0.2606, unitig 0.5558** (Youden was 0.4349 /
  0.5272). Rationale: at the Youden cut a genome like `SAMN18874767` (Bacformer 0.449) sat +0.014
  above the line and read as marginal when its true margin is +0.188, and the disagreement skew was
  3:1 rather than its true 1.3:1. **Agreement 505 → 522 of 671; concordance 0.753 → 0.778, κ 0.508 →
  0.555.** Per-sublineage agreeing counts: SL258 32→27, SL3010 16→**25**, SL307 30→31.
  - The gate is unaffected — it checks AUROC, which is threshold-free, and still passes at
    0.785816 / 0.765471.
  - `thresholds --mode prevalence` on `build_model_comparison_report`; both cut-points are always
    recorded in the JSON. Artifacts: `model_comparison_thresholds_matched.json` and
    `matched_model_comparison_shortlist_*` beside the Youden originals.
  - ⚠ **Base-rate caveat stands.** A matched cut carries the cohort's 52% blood rate onto a
    carriage-heavy collection whose true rate is likely lower, so it will over-call blood there. This
    was David's call, made knowing that.
- **Per-sublineage pick list rebuilt 2026-09-01 (`ee7e6b2`)** — it is a collaborator hand-off, so it
  now lists **only genomes both models call the same way**, never a forced quota. Counts from
  `model_comparison_shortlist_meta.json` → `per_sublineage`: SL258 32 of 49 agree (9 invasive / 23
  faeces), SL3010 16 of 40 (10 / 6), SL307 30 of 37 (11 / 19). Rows a known label contradicts are
  **withheld and counted** — 3 in SL258 (2 invasive, 1 faeces), 0 elsewhere. Listed: SL258 7 + 10,
  SL3010 10 + 6, SL307 10 + 10 = **53 rows, none contradicting its own band**. `unseen` genomes lead
  each block, because a confident score on a fitted-on genome is partly recall.
  - **The old 10 + 10 quota was unachievable**, not merely undesirable: SL258 has 9 agreed-invasive
    and SL3010 only 6 agreed-faeces. Filling it required disagreements and known-wrong rows.
  - **SL258's invasive picks are the weak ones.** All 9 agreed-invasive are `unseen`, but the only 2
    carrying a label are both wrong (`ME140270`, `ME140311` — called invasive, actually faeces).
  - **The faeces side is largely recall, the invasive side is prediction.** SL307 agreed-faeces is
    11/19 fitted on and SL3010's is 6/6 labelled, while the invasive lists are 9/9, 10/10 and 10/11
    `unseen`. Read the invasive picks as the novel ones.
  - Section 5's two global tables are **unchanged** (verified byte-identical) and still use the
    original top/bottom-by-probability rule over the agreeing set.
- **Published report**: <https://claude.ai/code/artifact/87cbaae7-d1f0-4e47-be98-910e3fd198b3>
  — seven sections plus the register below.

**Cohort composition by sublineage (2026-09-04, `1a25d95`).** Built by
`kleb_iso_source.sublineage_composition`; every figure is in
`sublineage_composition_{all,heldout}.csv` + `sublineage_composition.json` beside the other artifacts.
The join is guarded on more than row count — it requires a total join, `blood_vs_faeces_label ==
y_true`, and identical split assignment for all 14,119 genomes.

- **Numbers of record.** `all` n=14,119: **53.2% blood observed / 44.8% predicted**. `heldout`
  (validate+evaluate) n=4,234: **53.5% / 43.4%**. Top 15 sublineages by size, remainder pooled.
- ⛔ **The predicted-minus-observed gap is a threshold property, not biology.** Youden maximises
  sens+spec and does not preserve prevalence; here sens 0.633 < spec 0.790, so at the deployed cut the
  model under-calls blood by **−8.4 pp** (`all`) / **−10.2 pp** (`heldout`) *globally*. `compose()`
  returns the offset so it cannot be forgotten.
- **The charts therefore use a prevalence-matched cut, not the deployed one (2026-09-04).**
  `prevalence_matched_threshold()` picks the cut at which the model calls blood as often as it occurs:
  **probability 0.2606 (logit −1.04)** against the deployed Youden **0.4349 (logit −0.26)**. Residual
  offset falls to **−1.5 pp** (`all`) / **−1.4 pp** (`heldout`), so a per-lineage deviation now means
  something — e.g. SL15 −10.8 pp stands out, which was invisible when every lineage sat at −10.
  - **Cost: balanced accuracy 0.711 → 0.706** (sens 0.633→0.718, spec 0.790→0.694). **AUROC is
    unchanged** — it does not depend on a threshold. Plain 0.5 would be *worse* (39.8% predicted).
  - ⛔ **Only the charts** — but note the reason, because the first one given was wrong. It is *not*
    circular to use this on the lab collection: the cut is derived on the labelled cohort and applied,
    exactly as the Youden cut is. The real caveat is **base-rate transfer** — a prevalence-matched cut
    bakes in the cohort's 52% blood rate, and the lab collection is carriage-heavy so its true rate is
    likely lower, which would make the matched cut over-call blood there. **The strain picks keep the
    Youden cut** for both models, the conservative choice for a candidate list.
  - Artifacts: `prevalence_matched_sublineage_composition_{all,heldout}.csv` + `.json` beside the
    Youden-cut originals; the JSON records both thresholds and which was used.
- **The charts are Bacformer alone.** The unitig model contributes nothing to this section; it enters
  only at the agreement 2×2 and the pick lists.
- **"other" is the largest single bar** — 1,363 sublineages, **6,313 genomes = 45% of the cohort**,
  2.6× SL258. Pinned last rather than sorted first.
- **Scope matters and both are published.** At `all` scope 70% of rows are memorised training data
  (train AUROC 0.959 vs 0.786), so predicted bars there are largely recall; `heldout` is the honest
  scope. SL3010 reads 53.3 → 37.5 on `all` but 40.7 → 22.2 on heldout.

**Open questions from the comparison (2026-08-14/18) — observations and hypotheses, not findings.**
None blocks anything; they are what the queued models below are pointed at.

- **O1 — the SL3010 contradiction.** Four ST3010 genomes sit in Bacformer's SL3010 bottom ten at
  0.079–0.144 while the unitig model scores them 0.863–0.922 (`VRES0604` 0.127/0.922, `VRES0606`
  0.125/0.903, `VRES0611` 0.079/0.889, `VRES0565` 0.144/0.863). Not scale compression — opposite sides
  of *both* models' Youden points. All four `unseen`, so neither is reciting a label.
  - ⚠ **CORRECTED 2026-09-04: SL3010 does have a within-lineage AUROC.** O1 originally said it had
    "no cohort per-SL AUROC to arbitrate", and the published reports repeated it. It is computable
    from the same `cohort_scores.npz` + split CSV that yield the other two, and reproduces them
    exactly (SL258 0.8577 vs 0.858 of record, SL307 0.8148 vs 0.815). **SL3010 evaluate n=36,
    16 positive, AUROC 0.650 [0.438, 0.837]** — the interval includes chance, so it is *weak and
    imprecise* validation rather than none. That is the more informative statement and also the
    worse one: SL3010 is the least-validated of the three lineages *and* carries the most model
    disagreement (24 of 40). Found by an adversarial verification pass over the artifacts.
- **O2 — it generalises beyond SL3010, and there the labels favour Bacformer.** Every genome in
  Bacformer's SL258 bottom ten carries a unitig probability 0.25–0.68, straddling the unitig threshold
  0.527; 7 of those 10 are outright disagreements and **all 10 are truly faeces** — so within the
  best-characterised lineage (n=49, cohort per-SL 0.858) the unitig model is close to uninformative.
  **But SL307 behaves well** (18/20 agree, bottom ten unanimous and all truly faeces), so it is not
  uniform across lineages — which constrains any explanation.
- **O3 — the collection sits low in Bacformer's distribution.** Median pooled probability **0.194** vs
  unitig 0.542 and cohort holdout prevalence 0.520; Bacformer calls 262/671 invasive at its Youden
  point, unitig 344. Genuine property of a carriage-heavy collection, or cohort→collection
  distribution shift — open.
- **O4 — ~~the disagreement is asymmetric ~3:1~~ — LARGELY A THRESHOLD ARTIFACT (corrected
  2026-09-04).** As written: of 166 disagreements, 124 unitig-invasive / Bacformer-faeces against 42
  the reverse. **Re-cutting both models at their prevalence-matched points collapses the skew to
  1.3:1** (85 vs 64) and lifts agreement 75.3% → 77.8%. The asymmetry was mostly Bacformer's Youden
  cut under-calling blood, not a property of the models.
  - Prompted by David spotting `SAMN18874767` in the SL258 picks — Bacformer 0.449, unitig 0.742,
    which reads as Bacformer hesitating over a genome the unitig model is sure of. At the matched
    cuts the margins are **+0.188 and +0.186**: equally confident, and the hesitancy was the cut.
  - ⚠ **Raw probabilities are not comparable between the two columns.** Bacformer's are compressed
    low (matched cut 0.261 against Youden 0.435); the unitig model's barely move (0.556 vs 0.527).
  - **What survives:** O3's "the collection sits low" is *not* an artifact. Even at the matched cut
    Bacformer calls only 46% of lab genomes blood against the cohort's 52% (39% at Youden).
  *Source:* re-cut counts from `lab_collection_invasion_predictions.csv` with prevalence-matched
  thresholds derived on each model's own evaluate split.

**Queued models — not started.** Hypothesis under Q1/Q2: *the unitig model's deficit is a
lineage-representation deficit*, because GWAS significance filtering keeps phenotype-associated unitigs
and discards the lineage-defining ones. Reference points on the same holdout: sublineage alone 0.6032,
country alone 0.6326, country+sublineage 0.6940.

1. **Q1 — unitig + one-hot sublineage. RAN 2026-08-19 (job `33943231`, 12 min): NO LIFT.**
   Evaluate AUROC **0.76570** with 1,345 one-hot sublineage columns stacked onto the 19,622 unitig
   columns, against **0.76547** plain — **+0.0002**. Same `C`=0.01 chosen by the sweep; paired delta
   vs Bacformer essentially unmoved (+0.0208 [+0.0039, +0.0384] vs +0.0210 [+0.0041, +0.0385]).
   *Source:* `…/sampled_country_2_1_all_trainval/gwas_unitig_lmm/presence_model_sublineage/unitig_model_results.json`;
   split identical to the plain model (9,521 / 1,366 / 2,715).
   - **The two models are the same model.** On the 2,715-genome holdout their scores correlate at
     Pearson **r=1.0000** (Spearman 0.9999), mean |difference| **0.0012**, max 0.0148.
   - **Within lineage, nothing moved either**: SL258 (n=458) 0.8453 → 0.8454; mean delta over the ten
     sublineages with n≥40 and both classes **+0.0004**, 6/10 nominally up — a coin flip.
   - ⛔ **This design could not have answered O2, and that is a lesson not a result.** A sublineage
     **main effect** adds a constant to every logit in that lineage, which cannot reorder genomes
     *within* it — within-SL AUROC is invariant to it except through the indirect effect of refitting
     the unitig coefficients. Testing whether within-lineage failure is a representation deficit needs
     lineage **interactions** (per-lineage unitig weights) or a within-lineage-stratified fit. That is
     a materially bigger job, and it is the honest cost of answering O1/O2.
   - **It measured a floor** — L2 penalised the sublineage columns too, so the lift is a lower bound.
     Against "the penalty simply hid it": the sweep was free to choose a weaker penalty to exploit
     lineage and did not, picking the same C=0.01, with every higher C strictly worse on validate.
   - **Reusable:** `--with-sublineage` on `unitig_presence_model fit`, `WITH_SUBLINEAGE=1` on
     `run_unitig_presence_model.sh` (defaults to a separate out-dir and refuses to overwrite the
     plain model). ±country was **not** run.

   *(Superseded scoping note, kept because it was wrong in a useful direction: this was DEFERRED
   2026-08-18 as complex, on a claim that `fit` needed a general `--covariates` framework. It did
   not — it was ~20 lines, and it ran in 12 minutes.)*

   **Original deferral note —** (David: complex, and mostly
   supplementary proof of Bacformer's power). **Deferred with a correction attached:** an earlier note
   here called it complex and said `fit` needs a general `--covariates` framework. **It does not.** The
   cheap path is a `--with-sublineage` flag, ~20 lines plus a test:
   `align_to_split` **already returns `Sublineage`** (it appends the column when the split CSV has it,
   and the split CSV does); the design is sparse CSR so the block goes on with one
   `sp.hstack([X, sl_onehot]).tocsr()`; both blocks are 0/1 so there is no scaling mismatch; and the
   `C` sweep, scoring path and npz writer are all column-agnostic — only `save_model` needs the
   extended name list, which it already takes as an argument. **Do not re-scope this as a project.**
   - **What the cheap version gives up:** SL columns take the same L2 penalty as the unitig columns.
     That is the *conservative* direction (the penalty shrinks SL effects), so it answers "does lineage
     close the gap?" fine. It is the wrong estimator only for a precise **decomposition** claim — "how
     much do unitigs add *beyond* lineage" — which needs SL as unpenalised fixed effects and a custom
     solver. That, not the plumbing, is where the complexity lives.
   - Re-run the `C` sweep if it is ever built (`C=0.01` was tuned on a 33k-feature space). Bacformer has
     no explicit country feature, so **unitig+SL without country is the like-for-like comparator**.
   - **If it is revived, the reason will be O2**, not the headline: it is the direct test of whether the
     unitig model's within-lineage failure in SL258 is a lineage-representation deficit.
2. **Q1b — Bacformer + country + sublineage.** The symmetric experiment, and what makes the 0.731 row
   interpretable: nobody has given Bacformer those two variables, so 0.731 is a **floor** for a combined
   model, not a ceiling Bacformer is straining against. Shares Q1's estimator question.
3. **Q2 — relaxed unitig inclusion. Blocked on a decision.** The GWAS tested **6,280,612** unitigs and
   kept 33,039 (0.53%, Bonferroni 8.23e-09). ⚠ **p-value sweep vs a single all-unitigs fit is an open
   decision for David + pp** — nothing queued until settled. Feasibility established: `sample_nonsig_unitigs.py`
   already streams the full 603 MB `.assoc` selecting by p-value with af-matching, and presence comes
   from one streaming pass over the 82 GB `unitigs.pyseer.gz`. At 6.28M features p/n ≈ 460, so a null
   result would be ambiguous between "no signal" and "wrong regularisation" — and if the solver will not
   hold the design, that is a **scale problem to solve for the chosen estimator**, not grounds to
   substitute another. Free by-product: no selection step means **no selection leakage**, so the
   `trainval_only` / `full_cohort` distinction dissolves for that arm.

**MKP103 / KPNIH1 near-isogenic set (2026-08-14).** Seven ST258/SL258 genomes found by sweeping every
identity column of `metadata_v2` (an earlier narrower search found only two — quote seven). None is in
any cohort or in the 677, so all are out-of-sample. Artifact:
`processed/train_iso_source/lab_collection/mkp103_kpnih1_natural_experiment.csv`.

- **Numbers of record** (pooled P(blood) / all_samples): MKP103 W/t `SAMN22863586` **0.970** / 0.996 ·
  KPNIH1 parent `SAMN07312724` 0.849 / 0.927 · ramR CHD `SAMN22863596` 0.446 / 0.996 · CHD
  `SAMN22863587` 0.354 / 0.996 · ramA CHD `SAMN22863595` 0.258 / 0.996 · smvA CHD `SAMN22863597`
  0.207 / 0.996 · ex-mouse `SAMN17524437` 0.099 / 0.040.
- **Bears on the §3.2 model choice.** `all_samples` returns **0.9959–0.9960 for all five**
  chlorhexidine-study genomes — spread 1e-4, i.e. no within-lineage discrimination, which is the job.
  Pooled spreads the same genomes 0.21–0.97. Independent of AUROC; points the same way as clean
  interpretation. One series, and the four CHD derivatives are likely sibling clones, not replicates.
- **KPC-3 deletion test (AMR model).** MKP103 is KPNIH1 with KPC-3 deleted — confirmed from our own
  Kleborate calls (`Bla_Carb_acquired` KPC-3 vs `-`, SHV-11 and both Omp mutations identical). The AMR
  model predicts meropenem/imipenem/ertapenem **1.0000 for all seven**, KPC+ and KPC− alike: on this
  pair it is not reading the carbapenemase. Reading the ST258 background or the shared OmpK35/36
  defects is a **hypothesis**; porin loss alone can raise ertapenem MICs, and there are no measured
  MICs for any of the seven.
- **Do not repeat the tidy colistin story.** W/t → CHD is 0.023 → 0.924, but ramR CHD 0.094 and smvA
  CHD 0.211 go the other way; the one-pair result does not survive the series.
- Which physical stock a collaborator holds **cannot** be resolved from databases — only by sequencing
  the working isolate.

**Owns.** `src/archive/amr_over_time/` (archived).

---

### 3.5 Clustering / homology

**Status.** `gene_array_lasso` migrated from groupyr to skglm; Phase-1 build order A–D. The
`syntology` synteny-map work is a **sibling repo**, not this one.

**Next.** Phase-1 remainder.

**Caveats.** groupyr's prox built a dense O(n_groups²) mask — 367 GB at 5% prevalence, 4.4 TB at 1% —
which is why it was abandoned. The >5% prevalence filter is **scaffolding only** and biologically
wrong long-term: target AMR genes are individually rare but collectively penetrant.

**Owns.** `src/bacpredict/gene_array_lasso/`.

### 3.6 Multi-species AMR — EBI AMR Portal (*P. aeruginosa* → Enterobacterales → all)

**Status.** Scope is **PsA and Enterobacterales only** for now (David, 2026-11-19); the all-species
cohort stays planned. *P. aeruginosa* (PsA) **labels are built** (`7e47486`) and its **genomes are built and
QC'd**: 3,677 pass. **Enterobacterales labels are built** (`480ce9d`); **its genomes are built, QC'd and annotated
(67,326 pass the non-species QC, all with Bakta), and their ESM-C array is queued** (2026-11-21). David, 2026-11-20: start
Enterobacterales as soon as possible — **a cross-species model is the aim**.
**Annotation is Bakta 1.9.4 with the full DB v5.1, not Prodigal** (David, 2026-11-19: "Bakta as standard").
Our run reproduces BakRep's exactly (the gate below), so a genome takes BakRep's GFF3 where BakRep holds it on
our contigs, and our run otherwise. **PsA annotation is complete** (3,677 genomes: 1,781 BakRep, 1,896 ours);
**PsA ESM-C embeddings are complete and checked (3,677 of 3,677).** **All §3.6 data now lives under `$AMR` = `project_k/david/amr_prediction`**
(David, 2026-11-20; map of the old paths in §2). The Prodigal protein parquets (job
`41397962`) and ESM-C smoke (`41399821`) are superseded and kept aside as `$AMR/processed/_superseded_prodigal/paeruginosa_protein_sequences/`
and `paeruginosa_esm_smoke/`; the Prodigal ESM-C array (`41401432`) was cancelled before any task started. QC
(CheckM2, skani), MLST, the 3,677 pass set and the held-out-ST candidates do not use gene calls and stand. The PsA
held-out ST and cohort drops are deferred to the splits stage. Splits and training are not started. Mechanics:
[`apps/pa/CLAUDE.md`](src/bacpredict/apps/pa/CLAUDE.md) (its *Genomes* section still describes Prodigal); the
Bakta stages are [`apps/pa/scripts/annotate_pa_genomes.sh`](src/bacpredict/apps/pa/scripts/annotate_pa_genomes.sh).

**Numbers of record — PsA labels.** Read from
`$AMR/processed/paeruginosa/label_counts.csv`; its `manifest.json` records the input
md5s (EBI AMR Portal release 2026-07 + the AMR-GNN supplement) and the code SHA.

| Drug | Labelled genomes | % R | From MIC | From the source's call |
|---|--:|--:|--:|--:|
| ciprofloxacin | 3,394 | 62.6 | 3,143 | 251 |
| ceftazidime | 3,039 | 47.1 | 2,791 | 247 |
| meropenem | 2,989 | 35.4 | 2,893 | 94 |
| tobramycin | 2,797 | 37.3 | 2,639 | 158 |
| amikacin | 2,598 | 15.9 | 2,381 | 217 |
| imipenem | 2,299 | 60.5 | 2,068 | 231 |
| piperacillin-tazobactam | 2,144 | 52.8 | 2,088 | 56 |
| aztreonam | 1,964 | 38.6 | 1,915 | 49 |
| levofloxacin | 1,615 | 60.8 | 1,401 | 214 |
| cefepime | 1,264 | 45.7 | 1,177 | 86 |

- **24,103 clean labels over 3,932 genomes** (`cohort.csv`, `n_drugs_labelled > 0`): `genome_route`
  assembly 2,150, reads 1,782. These are *labelled* genomes, not yet genomes we hold.
- **The breakpoint table reproduces AMR-GNN's own EUCAST v15 calls 16,596 / 16,596**
  (`call_agreement.csv`). Against the portal's own (mostly CLSI) calls on 7,285 tests carrying both,
  the re-derivation flips 129 S→R and 153 R→S (meropenem MIC 8 is CLSI R, EUCAST S).

**Numbers of record — PsA genome sources.** Read from
`$AMR/processed/paeruginosa/genomes/genome_manifest.csv`, written on CSD3 by
`build_pa_genomes.sh plan` at `1f049c4` (with `--prefer-reads`, min depth 10×, genome size 6.6 Mbp):

| Source | Genomes |
|---|--:|
| AllTheBacteria (shovill 1.1.0) | 2,187 |
| Portal submitter assembly (`portal_gff`) | 1,236 |
| Shovill on ENA reads | 353 |
| Dropped: RNA-seq reads only | 143 |
| Dropped: long reads only | 7 |
| Dropped: under 10× depth | 6 |
| **Total labelled** | **3,932** |

- All 3,423 download-sourced genomes built `ok` (Prodigal + `mlst`): read from the `atb+portal_gff_*.tsv`
  shards in `genomes/shards/`, array `41326140`.
- No `portal_gff` genome has usable reads at ≥10×, so `--prefer-reads` moved none: the 1,236 have no
  shovill alternative.
- Shovill-sourced genomes by read depth: 10–20× 6, 20–30× 12, 30–50× 39, 50–100× 89, ≥100× 207.

**Numbers of record — PsA genome QC.** Read from `$AMR/processed/paeruginosa/genomes/genome_qc.csv` (collate at `e46c81e`);
shovill array `41326674` plus rerun `41335542`, QC job `41336261` (CheckM2 3 h 6 min at 32 cores).

| Outcome | Genomes | 0/1 labels |
|---|--:|--:|
| QC pass (= `embedding_input.csv`) | 3,677 | 22,670 |
| QC fail, built | 96 | 752 |
| Build failure | 3 | 16 |
| Dropped before building | 156 | 665 |
| **Total labelled** | **3,932** | **24,103** |

- **QC failures among built genomes** (a genome can fail several): completeness 47, species 38, contigs 10,
  contamination 6, N50 3, length 0. By source: atb 55 of 2,187, portal_gff 24 of 1,236, shovill 17 of 350 built.
- **Species** (skani, closest of PAO1/PA7 at ANI ≥ 95): *P. aeruginosa* 3,735, *P. paraeruginosa* 37
  (ANI to PA7 98.6–99.5, to PAO1 93.5–93.9; 25 are ST2211), unknown 1 (SAMN04040115: GC 39 %, 3.9 Mbp, no
  skani hit to either reference). The portal's genotype table flags 6 of the 37.
- **Build failures:** SAMEA7290678 (13.6×, assembled to 5.9 kbp); SAMN11110420 and SAMN11110638, whose ENA
  fastq for one mate is an empty *directory* on `ftp.sra.ebi.ac.uk` (it serves an HTML listing; the
  filereport still lists the file's size and md5).
- **Labels per drug after QC** (`st_counts_by_drug.csv`, summed): CIP 3,150 · CAZ 2,800 · MEM 2,746 ·
  TOB 2,578 · AMK 2,493 · IPM 2,199 · TZP 2,052 · ATM 1,888 · LVX 1,554 · FEP 1,210.
- **CDS per QC-passing genome:** 5,085–7,954; 2,458 of 3,677 exceed 6,000, none exceeds 9,000.
- **mlst** agrees with the AMR-GNN paper's ST for 2,188 of 2,189 genomes where both are numbers
  (`cohort.csv` `st_reported`; the exception is one mutL allele). 205 QC-passing genomes are untyped (`-`).

**Held-out-ST candidates** (≥ 50 QC-passing labelled genomes; `st_counts_by_drug.csv`, `genome_qc.csv`).
"Scoreable" = drugs where both R and S have ≥ 10 genomes in the ST.

| ST | Genomes | Drugs n ≥ 50 | Scoreable drugs | Largest study share | Typed SLV genomes outside the ST |
|---|--:|--:|--:|--:|---|
| 235 | 286 | 10 | 10 | 21 % | 1 (+13 untyped) |
| 621 | 244 | 8 | 6 (no S for CIP, LVX) | 99 % no study recorded | 20 (ST4588 ×19) |
| 175 | 144 | 8 | 4 | 44 % (two Barrio-Tofiño papers) | 0 |
| 111 | 125 | 9 | 8 | 30 % | 9 (ST966 ×6) |
| 244 | 115 | 8 | 7 | 21 % | 1 (+6 untyped) |
| 155 | 82 | 9 | 9 | 45 % | 3 |
| 253 | 80 | 5 | 5 | 18 % | 3 |
| 274 | 77 | 5 | 7 | 26 % | 16 (7 STs) |
| 17 | 68 | 1 | 6 | 21 % | 14 (ST845) |
| 179 | 63 | 3 | 8 | 29 % | 1 |
| 395 | 63 | 3 | 6 | 35 % | 4 |
| 308 | 57 | 1 | 6 | 21 % | 0 |

**Numbers of record — Enterobacterales labels.** Read from
`$AMR/processed/enterobacterales/label_counts.csv`, built by
`apps/entero/scripts/build_entero_ast_labels.sh` at `480ce9d` (every Enterobacterales genus in
`engine/ast_labels/breakpoints.py`, the PsA ten drugs and label rule, portal only).

| Drug | Labelled genomes | % R | From MIC | From the source's call |
|---|--:|--:|--:|--:|
| ciprofloxacin | 61,385 | 27.5 | 46,560 | 14,741 |
| meropenem | 46,499 | 6.0 | 36,737 | 9,737 |
| ceftazidime | 26,382 | 34.9 | 17,183 | 9,191 |
| amikacin | 21,194 | 11.2 | 18,544 | 2,618 |
| piperacillin-tazobactam | 20,797 | 27.7 | 14,573 | 6,224 |
| imipenem | 16,340 | 11.9 | 13,712 | 2,615 |
| cefepime | 13,748 | 42.1 | 11,813 | 1,929 |
| tobramycin | 13,179 | 38.3 | 10,171 | 3,000 |
| aztreonam | 11,812 | 49.9 | 9,973 | 1,837 |
| levofloxacin | 11,237 | 49.1 | 10,198 | 1,031 |

- **242,573 clean labels over 67,763 genomes** (`cohort.csv`, `n_drugs_labelled > 0`), 9 genera, 44 species
  labels: *Salmonella* 32,253, *Escherichia* 21,905, *Klebsiella* 9,478, *Shigella* 2,275, *Enterobacter*
  1,333, *Serratia* 329, *Proteus* 105, *Morganella* 60, *Providencia* 25. `genome_route` assembly 67,077,
  reads 686. 25 cells are fractional (conflicting tests).
- **EUCAST re-derivation moves %R per genus.** *Salmonella* ciprofloxacin is 17.3 % R under EUCAST (31,691
  genomes; `label_provenance.csv` × `cohort.csv` species) against 9.0 % under the portal's own calls
  (`$AMR/processed/ebi_amr_portal/scoping_2026-07/species_drug_counts.csv`; not the same genome set, so a contrast,
  not a paired comparison). Other large shifts in the same read: *Enterobacter* imipenem 13.9 % vs 54.4 %,
  *E. coli* aztreonam 30.0 % vs 12.3 %.
- **6,919 of the 7,088 Kp AST samples (§3.1) are in this cohort.** Any comparison against the July Kp
  checkpoints must hold out none of their train/validate samples.

**Numbers of record — PsA split tables (the baseline arm, ST155).** `$AMR/processed/paeruginosa/splits/<drug>_split.csv`
+ `split_manifest.json` (md5 `908fc0af…`), `engine/splits/build_amr_holdout_splits` at `f595f0d` via
`train_pa_models.sh splits` from the pinned worktree `BacPredict-f595f0d`: eligible = the 3,677 of
`bakta_annotation.csv` (each with a `.pt`), minus the 15 Ecuador genomes (`apps/pa/excluded_genomes.tsv`); the 3 CDC
duplicate pairs grouped, none of them spanning ST155. Genome level: train 2,290, validate 574, holdout (random 20 %
of what is left) 716, holdout_st (`paeruginosa:155`, exact) 82. Per drug (`check-splits`, 0/1 labels only):

| Drug | Train | Validate | Holdout | %R | ST155 | %R |
|---|--:|--:|--:|--:|--:|--:|
| ciprofloxacin | 1,933 | 504 | 620 | 63.4 | 78 | 71.8 |
| ceftazidime | 1,732 | 434 | 543 | 46.2 | 77 | 42.9 |
| meropenem | 1,703 | 426 | 527 | 36.1 | 75 | 26.7 |
| tobramycin | 1,586 | 409 | 508 | 38.8 | 75 | 34.7 |
| amikacin | 1,554 | 385 | 464 | 18.1 | 75 | 9.3 |
| imipenem | 1,357 | 349 | 410 | 58.3 | 69 | 69.6 |
| piperacillin-tazobactam | 1,266 | 321 | 386 | 54.4 | 66 | 54.5 |
| aztreonam | 1,161 | 304 | 357 | 38.9 | 66 | 31.8 |
| levofloxacin | 967 | 226 | 292 | 62.7 | 54 | 77.8 |
| cefepime | 736 | 183 | 229 | 53.7 | 47 | 53.2 |

- **The holdout is 21.8 % of genomes in all** (716 + 82 of 3,662), against 26.2 % for the ST235 arm; training gains
  69–166 genomes per drug. ST155 is **2.1–3.9 % of each drug's labelled set**, inside David's 5 % cap.
- **8 of 10 drugs are scoreable inside ST155** (≥ 20 in each class) — the same count as ST235, but failing on
  different drugs: amikacin has 7 R of 75 and levofloxacin 12 S of 54, where ST235 was thin on ciprofloxacin (17 S)
  and levofloxacin (15 S). ST155 is far better balanced overall (9–78 % R, against ST235's 34–93 %).
- Stage A/B were **not** repeated: no trainer code changed between the ST235 run (`9a813f0`) and `f595f0d` — only
  `HOLDOUT_ST` and docs — and `check-splits` is the trainer's own `resolve_split_table` read of all ten new tables
  (0 genomes without a `.pt`).

> **⚠ SUPERSEDED 2026-11-21 — both PsA panels below are the ST235 arm, and are being replaced.** David capped the
> lineage holdout at **5 % of a drug's labelled set**; ST235 is 7.1–9.9 % (mean 8.6 %), which with the random 20 %
> put **26–28 % of genomes out of reach of training**. The held-out ST is now **ST155** (2.1–3.9 %, the same 8 of 10
> drugs scoreable). ⛔ **Every number in both panels is superseded, not just the ST column**: the builder permutes
> the whole non-held-out pool, so returning ST235 to it and removing ST155 re-draws train, validate *and* the random
> holdout. Of the 675 old random-holdout genomes only 136 stay in it (418 → train, 102 → validate, 19 → holdout_st),
> so the old and new random-holdout AUROCs are **on different genomes and cannot be paired**. The ST235 artifacts are
> preserved at `$AMR/processed/paeruginosa/_superseded_st235/` and stay quotable *as the ST235 arm*. Decision row in
> §6, 2026-11-21.

**Numbers of record — PsA split tables (the ST235 arm, superseded).** `$AMR/processed/paeruginosa/_superseded_st235/splits/<drug>_split.csv`
+ `split_manifest.json` (md5 `9e5e3063…`), `engine/splits/build_amr_holdout_splits` at `8b791d4` via
`train_pa_models.sh splits`: eligible = the 3,677 of `bakta_annotation.csv` (each with a `.pt`), minus the 15
Ecuador genomes (`apps/pa/excluded_genomes.tsv`); the 3 CDC duplicate pairs grouped. Genome level: train 2,159,
validate 542, holdout (random 20 %) 675, holdout_st (`paeruginosa:235`, exact) 286. Per drug (`check-splits`, 0/1
labels only):

| Drug | Train | Validate | Holdout | %R | ST235 | %R |
|---|--:|--:|--:|--:|--:|--:|
| ciprofloxacin | 1,846 | 463 | 591 | 57.7 | 235 | 92.8 |
| ceftazidime | 1,598 | 403 | 509 | 40.5 | 276 | 75.0 |
| meropenem | 1,590 | 396 | 489 | 33.3 | 256 | 62.1 |
| tobramycin | 1,482 | 381 | 491 | 33.0 | 224 | 68.3 |
| amikacin | 1,442 | 370 | 457 | 11.6 | 209 | 34.0 |
| imipenem | 1,271 | 338 | 420 | 58.3 | 156 | 78.2 |
| piperacillin-tazobactam | 1,198 | 311 | 376 | 47.9 | 154 | 85.1 |
| aztreonam | 1,100 | 280 | 347 | 35.4 | 161 | 65.8 |
| levofloxacin | 874 | 230 | 283 | 57.2 | 152 | 90.1 |
| cefepime | 679 | 190 | 221 | 44.8 | 105 | 76.2 |

- ST235 is mostly resistant (62–93 % R for nine drugs), so its holdout has few susceptible genomes for some drugs
  (ciprofloxacin ~17 S). That bounds how precisely a zero-shot AUROC can be read there.

**Numbers of record — PsA baseline models, the ST235 arm (superseded).**
`$AMR/processed/paeruginosa/_superseded_st235/models/<drug>/results.json`,
collected in `_superseded_st235/models/holdout_metrics.csv` (md5 `4af2fc6f…`): array `41548353` at `9a813f0` (`finetune_amr
--split-table`, bf16, deployed TB/Kp hyperparameters, early stopping on validate AUROC; 4.0–7.2 h per drug on one
A100), on the split tables above. AUROC (balanced accuracy at 0.5 in brackets):

| Drug | Random holdout (n, R) | AUROC | ST235 zero-shot (n, R) | AUROC | Validate AUROC (best) |
|---|---|--:|---|--:|--:|
| ciprofloxacin | 591, 341 | 0.827 (0.762) | 235, 218 | 0.783 (0.518) | 0.824 |
| ceftazidime | 509, 206 | 0.774 (0.708) | 276, 207 | 0.595 (0.582) | 0.778 |
| meropenem | 489, 163 | 0.807 (0.739) | 256, 159 | 0.703 (0.636) | 0.805 |
| tobramycin | 491, 162 | 0.944 (0.899) | 224, 153 | 0.872 (0.836) | 0.951 |
| amikacin | 457, 53 | 0.779 (0.684) | 209, 71 | 0.550 (0.539) | 0.793 |
| imipenem | 420, 245 | 0.889 (0.835) | 156, 122 | 0.764 (0.773) | 0.886 |
| piperacillin-tazobactam | 376, 180 | 0.709 (0.672) | 154, 131 | 0.562 (0.513) | 0.753 |
| aztreonam | 347, 123 | 0.668 (0.607) | 161, 106 | 0.514 (0.533) | 0.695 |
| levofloxacin | 283, 162 | 0.789 (0.694) | 152, 137 | 0.749 (0.582) | 0.796 |
| cefepime | 221, 99 | 0.671 (0.625) | 105, 80 | 0.476 (0.466) | 0.681 |

- No confidence intervals yet; ST235 has few susceptible genomes for several drugs (ciprofloxacin 17, levofloxacin 15).
- ⚠ `results.json` records `split.table` as an **absolute path** into `splits/`, which now resolves to the ST155
  table. `split.table_md5` is the only field that ties a result to the table it was actually scored on.
- The best validate checkpoint came early (step 500–2,250, of 3,360–6,000 run); validate AUROC then fell 0.01–0.05.
- Not yet scored: mechanism-stratified metrics (§0.4: HGT/acquired vs chromosomal), calibration read-out.

**Numbers of record — Enterobacterales genome sources.** Read from
`$AMR/processed/enterobacterales/genomes/genome_manifest.csv` (`build_entero_genomes.sh plan` at `6369d50`; per-genus
genome sizes, `--prefer-reads`, min depth 10×, a fresh ENA cache):

| Source | Genomes | In BakRep (`in_bakrep_ids.txt`) |
|---|--:|--:|
| AllTheBacteria | 65,363 | 63,700 |
| Portal submitter assembly (`portal_gff`) | 2,049 | 0 |
| Shovill on ENA reads | 214 | 0 |
| Dropped (below 10× 55, no runs 31, other strategy 28, single-end 22, RNA-seq 1) | 137 | – |
| **Total labelled** | **67,763** | **63,700** |

- No `portal_gff` genome has usable reads at ≥ 10×, so `--prefer-reads` moved none. No genome is shared with the PsA
  cohort (the contig store is). The ATB rows are frozen read-only as `genomes/genome_manifest_atb.csv`.
- Our Bakta will run on 3,926 genomes (1,663 ATB not in BakRep + 2,049 portal + 214 shovill) plus every BakRep file
  ingest refuses, less build/QC failures.
- **Build smoke** (`shards_smoke/`, job `41518648` at `fbc500a`): 1 ATB genome per genus + 2 portal, 11 of 11 ok;
  `mlst` autodetect chose `ecoli_achtman_4` (*E. coli*, *Shigella*), `salmonella`, `klebsiella`, `ecloacae`,
  `serratia`, `proteus`, `providencia`, and no scheme for *Morganella* (none exists). One portal genome labelled
  *Escherichia* typed as `salmonella` ST3529 — the kind of label/species conflict the species check is for.
- **ATB task shape, measured** (array `41519203`, 100 genomes per 8-core task, first 248 tasks): 2.0–4.4 min per task
  (median 2.7), MaxRSS 1.6 GB. The remaining tasks were cut from 45 min / 24 GB to 10 min / 6 GB, which made them
  backfill again on a busy queue.

**Numbers of record — Enterobacterales build, QC and annotation.**
- **Build:** 67,575 of 67,626 buildable genomes built (`build_entero_genomes.sh status`): atb 65,363, portal 2,049,
  shovill 163 of 214. The 51 failures are all shovill: 45 `ftp.sra.ebi.ac.uk` refused the connection (EBI throttling;
  transient), 4 HTTP 403 on the reads, 1 SPAdes, 1 Prodigal. Not rerun; they are outside QC.
- **Non-species QC** (`collate_genomes --species-mode report`; `genomes/genome_qc.csv` md5 `d0aa9ef8…`): 67,326 pass,
  300 fail (contamination 183, contigs 76, completeness 61, not built 51, N50 35, length 3; a genome can fail
  several). The pass set is `genomes/embedding_input_unfiltered.csv` (md5 `d255a91f…`): the cohort that is annotated
  and embedded (§6). CheckM2: 34 + 1 top-up tasks of ≤ 2,000 genomes at 32 cores, median 88 min, MaxRSS ≤ 67 GB.
- **Species calls** (skani vs the 39-genome DRAFT panel; `genomes/species_crosstab.csv` md5 `832ff16b…`): 66,277 of
  67,575 called at ≥ 95 % ANI. Patterns, not conclusions: 8,319 genomes labelled *E. coli* are called *S. boydii* /
  *S. dysenteriae* with a median 0.14 % ANI gap to the runner-up (labelled *Shigella* separate by ~1.4 %); most
  *Enterobacter* (*E. cloacae* 611 of 745, *E. hormaechei* 283 of 292) and *Serratia marcescens* (263 of 307) fall
  below 95 % to every reference; 4 labelled *K. pneumoniae* are called *Proteus mirabilis*; 207 labelled *K.
  pneumoniae* are other KpSC members. **Hypotheses:** the panel's *E. coli* references (phylogroups A, E) miss B2/D/B1;
  the *Enterobacter*/*Serratia* clinical lineages lack references. The species rule is David's (asked 2026-11-21).
- **BakRep ingest** (job `41530416`, 2 h 4 min, 8 streams; `genomes/bakta/ingest_status.tsv` md5 `ef3731b2…`):
  63,552 of 63,700 ingested, **148 refused:names** (0.23 %; PsA 0.61 %), no errors. Our Bakta: 2,903 (array
  `41530989`, all 726 tasks COMPLETED), the 148 refused (array `41541891`, 37 tasks COMPLETED) and the 972 genomes
  built after the plan (array `41561033`, 243 tasks COMPLETED).
- **Annotation of record** (`annotate_entero_genomes.sh collate`, `COHORT=embedding_input_unfiltered.csv`, job
  `41581536` at `9a813f0`; `genomes/bakta_annotation_embedding_input_unfiltered.csv` md5 `5f701793…`): **67,326 of
  67,326** QC-pass genomes have one current Bakta annotation — 63,323 BakRep, 4,003 our run. (63,552 were ingested;
  the other 229 failed QC.)
- **Proteins** (`build_entero_embeddings.sh proteins`, job `41582191`, 26 min, 32 cores): 67,326 parquets;
  `check-proteins` (job `41592749`) PASS, 0 problems (protein count = CDS − pseudogenes; contigs unchanged since
  annotation).
- **Kp ESM-C reuse** (`build_entero_embeddings.sh link-kp`, job `41594725`; `genomes/esm_linked_kp.tsv` md5
  `67d6351f…`): of the 9,370 cohort genomes labelled *Klebsiella*, **8,651 linked** (all fp32), 203 refused for a
  protein-count mismatch, 516 with no Kp `.pt`. The 719 unlinked are embedded by the array like any other genome.
- **ESM-C smoke** (job `41595953`, 8 min on one A100): 10 genomes, one per genus (*Salmonella, Escherichia, Klebsiella,
  Enterobacter, Proteus, Morganella, Providencia, Serratia, Shigella*), each bf16 `(1, n, 960)` with n equal to its
  parquet's protein count; `check-smoke` PASS. Written to `$AMR/processed/esm_smoke/`, not the store.
- **MLST re-typed with the scheme pinned per species — the 7.7 % artefact is gone** (jobs `41604641`,
  `41604643`, `41604644`, `41604645`, 2026-11-21; 88 tasks, every one COMPLETED). **5,142 of the 67,326 QC-pass
  genomes were on the wrong scheme** and were re-typed: 1,807 → `ecoli_achtman_4`, 1,751 → `salmonella`,
  1,472 → `klebsiella`, 112 → `ecloacae`. All 5,142 came back on the pinned scheme, **5,104 changed ST**, and
  5,020 (97.6 %) carry a real ST. **QC-pass genomes whose scheme genus disagrees with the label: 0** — was 5,164
  (7.7 %) (`genomes/genome_qc.csv`, re-collated 2026-11-21). The four largest artefacts are all at zero:
  `ecoli_achtman_4:102` 1,540 → 0, `salmonella:3529` 1,270 → 0, `ecoli_achtman_4:14464` 955 → 0,
  `ecoli_achtman_4:11307` 434 → 0.
- **⚠ That "0" first had a blind spot, since closed.** The check mapped scheme names to genera and had no entry for
  `kaerogenes`, so rows carrying it were skipped rather than tested. Underneath it, *Enterobacter aerogenes* — 28
  QC-pass genomes — was still split three ways by autodetect (21 `kaerogenes`, 4 `cronobacter`, 3 `ecloacae`): one
  species, three `st_key` namespaces. *E. aerogenes* was reclassified as *Klebsiella aerogenes* and has its own
  PubMLST scheme, so `kaerogenes` is correct, and our own skani call agrees (25 of the 28 are called
  *K. aerogenes*). The 7 stragglers were re-typed (job `41608859`, 49 s) and re-collated.
  **The check is now "no species carries more than one scheme", which needs no genus map**: 1 species trips it,
  *Enterobacter chengduensis* (7 `ecloacae`, 1 untyped), and an untyped genome is a failure to type, not a competing
  scheme — so **0 species carry two real schemes**. Untyped (`st` = `-`) among QC-pass: 603, nearly all of genera
  with no PubMLST scheme (*Morganella*: 0 of 60 type, and no Morganella scheme ships in our pixi db). The rise from
  600 is the 3 of those 7 that have no `kaerogenes` ST — no ST is better than a wrong-scheme one.
- **⛔ Which shard row wins is decided by FILE MTIME, and nothing encodes it in the filenames.**
  `collate_genomes.read_shards` sorts `shards/*.tsv` by mtime and keeps the last row per `Sample`
  (`collate_genomes.py:60-66`). The re-typed STs win only because the `retype-*` copies were `touch`ed after being
  copied in. Anything that rewrites mtimes in `genomes/shards/` — a restore, a copy without `-p`, an `rsync` without
  `-t` — would silently resurrect the pre-re-type STs, with no error anywhere. **Assert after every collate that no
  species carries more than one real scheme**; it is one `groupby` and it catches this immediately.
- **Nothing but the typing changed.** The re-run took per-scheme subsets of the *unchanged* `genome_manifest.csv`
  (`genomes/retype_mlst/genome_manifest_<scheme>.csv`), so each genome's contigs were reused on their matching
  `src=` header and the Prodigal GFF on its `contigs_md5=`. Diffing `genomes/genome_qc.csv` against
  `genomes/_pre_retype/genome_qc.csv`: **0 rows with a changed `n_cds`, `n_contigs` or `total_length`**, the same
  67,326 QC-pass genomes, and the same sample set in `embedding_input_unfiltered.csv`. `contigs_path`/`gff_path`
  differ in spelling only (`/rds/project/…` vs `/home/dca36/rds/…`) and resolve to the same file for all 5,142.
  **Cause, fixed in this run but NOT yet in the script:** `build_entero_genomes.sh` leaves `MLST_SCHEME` unset, so
  `run_mlst` omits `--scheme` and `mlst` auto-detects per genome (`engine/genomes/build_genomes.py:272-277, 340`).
  **PsA was never affected** — `build_pa_genomes.sh` pins `SCHEME=paeruginosa` (all 3,677 QC-pass carry it).
- **Held-out-ST candidates, re-typed** (`genomes/genome_qc.csv` × `binary_ast.csv`, 2026-11-21; share is of each
  drug's *labelled* set, which runs well above the share of the unit because high-risk clones are over-represented
  among drug-tested isolates; "scoreable" = ≥ 20 R and ≥ 20 S inside the ST):

| Unit | ST | n | mean % | max % | scoreable |
|---|---|--:|--:|--:|--:|
| *E. coli* | ST131 | 3,029 | 22.3 | 30.4 | 9/10 |
| *E. coli* | ST10 | 756 | 2.4 | 3.7 | 7/10 |
| *E. coli* | ST38 | 482 | 2.5 | 3.3 | 7/10 |
| *Klebsiella* | ST258 | 1,085 | 15.8 | 21.0 | 6/10 |
| *Klebsiella* | ST15 | 565 | 5.4 | 7.7 | 8/10 |
| *Klebsiella* | ST37 | 211 | 2.2 | 2.5 | 7/10 |
| *Salmonella* | ST32 | 1,586 | 4.3 | 7.6 | 2/9 |
| *Enterobacter* | ST171 | 69 | 6.6 | 9.2 | 2/10 |

  ST131 more than doubled on re-typing (1,796 → 3,029) and *Klebsiella* ST258 and ST307 grew likewise, which is the
  measure of how much the artefact was hiding. **There is no *E. coli* ST37** under any scheme.
  *S. sonnei* and *S. flexneri* admit no ST holdout at all: ST152 is 97 % of *S. sonnei* and ST245 is 84 % of
  *S. flexneri*, so holding either out is a species holdout.
- **ESM-C: COMPLETE.** Array `41596846` (58,675 genomes, `genomes/esm_samples_to_embed.txt` md5 `a5bd7804…` — the
  cohort minus the 8,651 linked; 196 tasks of ≤ 300, bf16, `--max-proteins 9000`): **all 196 COMPLETED**, longest
  task 00:42:53, peak 3,722 MB. `check_cohort_store` (job `41632894`) then found **all 67,326 cohort genomes have
  an embedding** (8,651 of them symlinks into the older Kp store) with **0 rows in `problems.csv`** — protein
  counts, contig counts and shapes all agree. Sampled dtypes are `bfloat16` for files and `float32` for links,
  which is the expected split: the linked store holds bf16 values in an fp32 container, and `datasets.py:54-65`
  casts everything to fp32 at load, so model precision comes from `--precision`, not from the store.
  **All 9,370 `kpsc` genomes now have a `.pt`**, so the Klebsiella arm's embedding gate is cleared.

**Numbers of record — BakRep coverage.** BakRep v2 serves AllTheBacteria's own Bakta run (Bakta 1.9.4, full
DB v5.1, over ATB release 0.2 + the 2024-08 increment). Read from
`$AMR/processed/bakrep_coverage_20261119/join_output.txt` (`join.py` beside it, re-run on CSD3): the BakRep export
staged at `$AMR/raw/bakrep/v2_export_20250612/bakrep-export.tsv.gz` joined to each cohort and the ATB inventory.

| Cohort | In BakRep | We must run Bakta |
|---|--:|--:|
| PsA, QC-pass | 1,792 of 3,677 | 1,885: 339 ATB 2026-09 batch, 1 ATB 2025-06, 1,212 `portal_gff`, 333 shovill |
| Enterobacterales, labelled | 63,700 of 67,763 | 4,063: 283 ATB Bakta failures (274 *Salmonella*), 1,380 later ATB batches, 2,176 non-ATB assemblies, 224 reads-only |

- For all 1,843 PsA genomes BakRep holds, its contig count, total length and N50 equal ours exactly
  (`cmp_pa.py`); sequence-level checks on 4 genomes match byte for byte (BakRep ran Bakta with
  `--keep-contig-headers`), so BakRep GFF3 coordinates sit on our ATB contigs.
- **⚠ The PsA species evidence has no published reference panel beside it.** `paeruginosa/genomes/qc/` holds
  `skani_dist.tsv` and nothing else: PsA's skani ran inside `run_genome_qc.sh` (`build_pa_genomes.sh qc`), which
  writes only the result, not through `run_skani.sh`, which publishes `skani_dist.refs.tsv` beside it (and, since
  `d6c3e05`, `skani_dist.list.tsv`). Enterobacterales has the refs file; PsA does not, and neither cohort has the
  list file, both having run before it existed. **The panel is recoverable but not published:** the only two
  `Ref_file` values in `skani_dist.tsv` are `$AMR/raw/reference_genomes/GCF_000006765.1.fna.gz` (PAO1,
  *P. aeruginosa*) and `GCF_000017205.1.fna.gz` (PA7, *P. paraeruginosa*), which are the two `--species-ref`
  arguments `build_pa_genomes.sh collate` passes. **No refs file has been written after the fact** — provenance
  reconstructed from a script is not provenance, and the result's own `Ref_file` column is the better evidence.
  Any consumer (CABBAGE v2 §3.7 reuses these results) must read the panel from those paths and tolerate both files'
  absence for a pre-`d6c3e05` run.
- **BakRep's MLST is not used.** It leaves 464 of the 1,843 PsA genomes untyped where ours leaves 132, and
  never disagrees where both type (`cmp_pa.py`). Our own `mlst` 2.35.0 runs on every genome.
- ⚠ Equal contig count, length and N50 did **not** guarantee equal contig *names*: see the ingest refusals below.

**Numbers of record — Bakta reproduction gate.** Read from
`$AMR/processed/bakta_vs_bakrep_validation/bakta_gate_summary.csv` (`engine/genomes/compare_bakta_to_bakrep.py`;
array `41495079` at `be9891b`, compared at `b72b500`). Our Bakta 1.9.4 + DB v5.1 full (`$AMR/raw/bakta_db/v5.1_full`,
AMRFinderPlus DB 2024-07-22.1, the `bakta` env of `engine/genomes/pixi.toml`), BakRep's flags
(`--keep-contig-headers`, plus `--skip-plot`), on 18 genomes: 4 PsA and 11 Enterobacterales that BakRep holds
(3 each of *E. coli*, *S. enterica*, *K. pneumoniae*; 1 *E. cloacae*, 1 *S. sonnei*; 31–3,010 contigs), and 3 of
the 283 whose ATB Bakta run failed.
- **On all 15 BakRep-held genomes our output is BakRep's:** the same CDS (4,295–6,269 per genome: coordinates,
  strand, phase, pseudogene flag), no feature on one side only, no attribute difference on any feature (products,
  Dbxrefs, locus tags), the same AMRFinderPlus calls (10–66 per genome), and identical extracted protein lists.
  `bakta_gate_diffs.csv` is empty.
- **The protein extractor equals Bakta's own `.faa`** on all 18, residue for residue, pseudogenes aside (4–40 per
  genome: Bakta writes them to its `.faa`, the extractor drops them by design).
- **The 3 ATB-failure genomes annotate normally** (4,267–4,700 CDS).
- **Cost (sacct):** 7.7–9.5 min per genome at 10 cores up to 513 contigs, 16.2 and 18.6 min at 1,677 and 3,010
  contigs; MaxRSS 8.7–42.6 GB (bimodal: 7 tasks ≤ 35 GB, 11 at 37.5–42.6 GB).

**Numbers of record — PsA Bakta annotation.** `annotate_pa_genomes.sh plan` at `503be9a`: of the
3,677 QC-passing genomes, 1,792 are ATB-sourced and in BakRep (`genomes/bakta/bakrep_roster.tsv`), 1,885 are not
(`run_roster.tsv`: 1,212 `portal_gff`, 340 ATB, 333 shovill). Ingest (job `41497655`, 4 min):
- **1,781 BakRep GFF3s accepted** into `$AMR/raw/bakta/`, each kept byte for byte and accepted only
  with BakRep's release header and its embedded contigs equal to ours, name for name and base for base.
- **11 refused** (SAMEA5312861, SAMN02360661, SAMN04901631, SAMN07291495, SAMN07291501, SAMN07291533, SAMN07291537,
  SAMN07291538, SAMN07291549, SAMN07291553, SAMN11110650): AllTheBacteria's contig numbering in these
  files has gaps, which our store renumbers consecutively, so BakRep's seqids name different contigs of ours. The
  sequences are the same (identical multisets on the 4 checked). They join our run: 1,896 genomes
  (`run_roster_with_refused.tsv`).
- **Our run: 1,896 of 1,896 annotated, 0 failed** (array `41499745` at `871bc69`, 474 tasks × 4 genomes, all
  `COMPLETED`; sacct: 33 min mean and 61 min max per task, MaxRSS 34.6 GB at most at 8 cores).
- **Collate: 3,677 of 3,677 genomes have exactly one current annotation** (bakrep 1,781, bakta_run 1,896):
  `$AMR/processed/paeruginosa/genomes/bakta_annotation.csv`, md5 `53bb2fa5…` (re-collated from the moved
  paths at `0f5cc5d`; byte-identical to the path-rewritten table). Proteins per genome (CDS − pseudogenes):
  5,065–7,445, median 6,209 (BakRep) and 6,127 (ours); none near the 9,000 cap. Pseudogenes per genome: ATB-sourced
  3–53 (99th percentile 33); `portal_gff` up to 766 (below).

**Numbers of record — CheckM2 scikit-learn check.** CheckM2 1.1.0 warns that its scaler was pickled under
scikit-learn 1.6.1 and is loaded under 1.9.1. Rerun on 50 PsA genomes (10 nearest the QC thresholds, 40
random) under both versions, in two envs that differ only in scikit-learn (job `41405814`): the two
`quality_report.tsv` are **byte-identical** (md5 `df9df788…`) and equal `genome_qc.csv` exactly. No pin; the
PsA QC numbers stand. Artifacts: `$AMR/processed/paeruginosa/genomes/qc/checkm2_sklearn_check/`.

**Numbers of record — PsA ESM-C embeddings.** `$AMR/processed/esm/<Sample>_esm_embeddings.pt`, 3,677 of 3,677:
array `41526902` at `4ff29d7` (16 × A100, FLOTO-SL2-GPU; 66–73 min per task, 18.6 GPU-h in all) over
`processed/paeruginosa/esm_samples.txt` (md5 `7944b380…`), from the proteins of job `41519198`
(`$AMR/processed/protein_sequences/`). `build_pa_embeddings.sh check` at `4ff29d7` passes: every cohort genome has a
readable parquet holding CDS − pseudogenes proteins, contigs unchanged since annotation, a readable `.pt` newer than
its parquet, and 10 sampled `.pt` of shape (1, proteins, 960), bf16, no NaN. ~11 MB per genome (~41 GB).

**Measured — ESM-C throughput on one A100** (PsA smoke, job `41399821`, Prodigal inputs, superseded but the
rate stands): ~18 s per genome at ~6,400 proteins (2.8 ms per protein) after warm-up, HuggingFace ESM-C (no
faESM), bf16, `--max-proteins 9000`; log `pa-esm-smoke_41399821_0.err`. 34 of 3,677 PsA genomes have more
than 1,000 contigs; Bacformer's input packing (`max_n_contigs=1000`) keeps all their proteins but gives every
contig past the 1,000th the same contig id.

**Numbers of record — the Enterobacterales species units.** `apps/entero/species_units.py` (`assign_units`,
`unit_samples`), read against `genomes/genome_qc.csv` 2026-11-21. A unit is only a `--species NAME` in the splits
builder, which **does not filter by species**: a unit's eligible CSV is its whole membership
(`build_amr_holdout_splits.py:390`) and the NAME seeds its shuffle, so this rule is the single definition every arm
reads — the single-species arms, the cross-species arm and CABBAGE v2 (§3.7).

| Unit | QC-pass genomes | Holds |
|---|--:|---|
| `salmonella` | 32,149 | genus *Salmonella* (serovar labels too: `Salmonella Infantis`, `Salmonella sp.`) |
| `ecoli` | 21,720 | *E. coli*, plus *S. boydii* 12, *S. dysenteriae* 6 and a bare `Shigella` 3 |
| `kpsc` | 9,370 | the 5 KpSC species named explicitly (here: *K. pneumoniae* 9,350, *K. quasipneumoniae* 20) |
| `ssonnei` | 1,851 | *S. sonnei* |
| `enterobacter` | 1,323 | genus *Enterobacter*, plus *K. aerogenes* under **both** spellings |
| `sflexneri` | 395 | *S. flexneri* |
| *no unit* | 518 | *Serratia* 329, *Proteus* 104, *Morganella* 60, *Providencia* 25 |

- **⛔ A unit NAMES its species; it never prefix-matches the genus.** *K. aerogenes* is not KpSC, and the two label
  sheets spell it differently (2026-07 `Enterobacter aerogenes` 28; v2 `Klebsiella aerogenes` 424), so a prefix rule
  puts one organism in two units depending only on which sheet a row came from. Pinned by a test.
- **⚠ Awaiting David's decision, and invisible from this cohort alone.** The *K. oxytoca* complex is *Klebsiella* but
  not KpSC, so it falls in no unit: none here, ~330 in v2 (`UNDECIDED_KOSC`). Nine genera exist only in v2
  (`UNDECIDED_GENERA_V2`): *Citrobacter* 399, *Yersinia* 296, *Kluyvera* 12, *Pluralibacter* 9, *Hafnia* 8,
  *Leclercia* 3, *Cronobacter* 2, *Erwinia* 1, *Pantoea* 1. With the four undecided genera (518 here, ~1,435 across
  both cohorts) that is three groups needing one unit decision for both cohorts.
- **⛔ The lists are documentation; nothing refuses yet.** An arm that filters to the units it knows still drops every
  unassigned genome silently. The guard belongs at the call site — assert that every QC-pass genome is in a used
  unit, an arm's explicit exclusion, or `UNDECIDED`, and print the counts. Agreed with the v2 agent as one shared
  helper, to be written once the units are settled; **not written yet**.

**Numbers of record — PsA holdout clonal similarity.** `$AMR/processed/paeruginosa/ani/psa_heldout_max_ani_to_train.csv`,
written by job `41644484` (`skani dist`, every held-out genome against all 2,290 training genomes, 798 × 2,290 =
1.83 M pairs, 32 cores, ~10 min). Each row is one held-out genome's **maximum** ANI to any training genome.
⚠ skani prints two decimals and scores a genome **against itself at 99.99**, so `≥ 99.99` is the resolution limit,
not a measurement — it cannot separate a clone from the same genome.

| | random `holdout` (n=716) | `holdout_st` = ST155 (n=82) |
|---|--:|--:|
| min / p25 / median / p75 / max | 99.13 / 99.94 / **99.98** / 99.99 / 100.00 | 99.58 / 99.77 / **99.86** / 99.97 / 99.99 |
| ≥ 99.99 to some training genome | **351 (49.0 %)** | 13 (15.9 %) |
| ≥ 99.95 | 520 (72.6 %) | 25 (30.5 %) |
| ≥ 99.90 | 585 (81.7 %) | 30 (36.6 %) |
| ≥ 99.50 | 682 (95.3 %) | 82 (100 %) |

**Half the random holdout has a training genome at the limit of what skani can tell apart from itself.** ⚠ A
thinning threshold cannot be read off the low end of this range: PsA core ANI between *unrelated* strains is already
~99.0–99.5, so a 99.5 cut deletes 95 % of the holdout as "clonal" when most of that is species-level core identity.
The usable band is 99.90–99.99, which is ~10 distinguishable skani values wide. Whether whole-genome ANI is the right
metric at all is open (§6) — it is core-dominated, and acquired AMR determinants are largely accessory.

**Numbers of record — the clonal-lookup baseline.** `$AMR/processed/paeruginosa/ani/psa_nn_lookup_baseline.csv`,
written by `engine/splits/holdout_lookup_baseline.py` from the same skani TSV and the ST155 split tables. For each
held-out genome it takes the highest-ANI **labelled** training genome (every genome tied at that ANI votes) and
predicts that label. **No model is involved**, and the metrics come from `engine/finetune/metrics.compute_full_metrics`
— the same function that wrote the models' `results.json`, so the two are computed identically.

| Drug | lookup AUROC, `holdout` | lookup AUROC, ST155 |
|---|--:|--:|
| tobramycin | 0.7988 | 0.5985 |
| amikacin | 0.7316 | 0.5000 |
| levofloxacin | 0.7101 | 0.4167 |
| ciprofloxacin | 0.6994 | 0.4732 |
| meropenem | 0.6760 | 0.5723 |
| ceftazidime | 0.6599 | 0.5155 |
| aztreonam | 0.6590 | 0.5704 |
| piperacillin-tazobactam | 0.6461 | 0.4681 |
| cefepime | 0.6427 | 0.5491 |
| imipenem | 0.6199 | 0.4926 |
| **mean** | **0.684** | **0.516** |

**Roughly 0.68 AUROC of the random holdout is available from clonal lookup alone; the ST155 holdout yields
chance (0.516).** That is the size of the inflation term in every random-holdout number in this layer.

**Numbers of record — PsA baseline models, the ST155 arm. COMPLETE, all 10 drugs** (array `41605929`, 4.3–7.0 h
per drug). Read from `$AMR/processed/paeruginosa/models/<drug>/results.json`, against the lookup baseline on the
same held-out sets.

| Drug | `holdout` AUROC | lookup | margin | ST155 AUROC | lookup | margin |
|---|--:|--:|--:|--:|--:|--:|
| tobramycin | 0.9326 | 0.7988 | +0.134 | 0.9819 | 0.5985 | +0.383 |
| imipenem | 0.8845 | 0.6199 | +0.265 | 0.7649 | 0.4926 | +0.272 |
| levofloxacin | 0.8227 | 0.7101 | +0.113 | 0.6865 | 0.4167 | +0.270 |
| ciprofloxacin | 0.8173 | 0.6994 | +0.118 | 0.6615 | 0.4732 | +0.188 |
| meropenem | 0.8098 | 0.6760 | +0.134 | 0.6673 | 0.5723 | +0.095 |
| amikacin | 0.7900 | 0.7316 | +0.058 | 0.5924 | 0.5000 | +0.092 |
| piperacillin-tazobactam | 0.7529 | 0.6461 | +0.107 | 0.6796 | 0.4681 | +0.212 |
| ceftazidime | 0.7484 | 0.6599 | +0.089 | 0.6856 | 0.5155 | +0.170 |
| aztreonam | 0.7456 | 0.6590 | +0.087 | 0.6899 | 0.5704 | +0.120 |
| cefepime | 0.7138 | 0.6427 | +0.071 | 0.6664 | 0.5491 | +0.117 |
| **mean** | **0.802** | **0.684** | **+0.117** | **0.708** | **0.516** | **+0.192** |

**The fine-tune beats clonal lookup on both holdouts, and by more out of lineage.** On ST155 the lookup is at
chance, so there is nothing clonally close to memorise, and the model still scores 0.59–0.98. The ST155 holdout is
below the random one for 9 of 10 drugs (mean −0.114); tobramycin alone rises. Hypotheses and limits: *Caveats*.

**Numbers of record — PsA label noise at the breakpoint.** `$AMR/processed/paeruginosa/mic_bands/`, written by
`apps/pa/mic_distance_bands.py` (bands) and `apps/pa/holdout_error_by_mic_distance.py` (the re-scoring). Both are
**re-scoring of saved predictions** — no retraining, no split touched. Argument and evidence:
[`docs/holdout_clonality_and_label_noise.md`](docs/holdout_clonality_and_label_noise.md).

- **The I zone is folded into S and nothing records it.** The label rule is *resistant iff MIC > `r_gt_mg_l`*;
  `s_le_mg_l` sits in `eucast_v15_breakpoints.csv` and is read by **no code in the repo**
  (`breakpoints.py:73`, `:102`). A phenotype string is used only when a test has no MIC (`ast_tests.py:148`), so
  of 922 source-reported *intermediate* PsA tests, **865 were re-derived from their MIC** (578 → R, 287 → S) and
  only the 57 without one were dropped. `label_counts.csv` has no intermediate counter and `call_agreement.csv`
  excludes every I test by construction (`ast_tests.py:186-189`), so the override is invisible in every artifact.
- **EUCAST v15 gives PsA no S category for 7 of 10 drugs** (`S ≤ 0.001`): ciprofloxacin, levofloxacin,
  ceftazidime, cefepime, imipenem, aztreonam, piperacillin-tazobactam. meropenem has a genuine band (S≤2, R>8);
  amikacin (16/16) and tobramycin (2/2) have none. **Verified**: the non-I-zone holdout negatives for those 7 are
  exactly the genomes with `n_mic == 0` in `label_provenance.csv` — MATCH for all 7. Pooled, **7,093 of 14,038
  "susceptible" test labels (50.5 %) are EUCAST I**.
- **⚠ The I *category* is the wrong handle; distance is the right one.** For those 7 drugs "I-zone negative" is a
  tautology for "negative". The quantity that carries information is `d = log2(MIC / r_gt)`, and `|d| ≤ 1` is
  exactly the set of label states one dilution of measurement error can flip (ISO 20776-2 essential agreement).
  **The two drugs with no I zone at all show the effect anyway.**
- **Error rises monotonically toward the cut** (`error_by_distance/error_by_band.csv`, random holdout,
  class-conditional, prevalence-matched threshold):

  | band | susceptible n / error | resistant n / error |
  |---|--:|--:|
  | far (\|d\| > 3) | 203 / **0.108** | 321 / **0.159** |
  | mid (1 < \|d\| ≤ 3) | 1,147 / 0.219 | 477 / 0.321 |
  | **near (\|d\| ≤ 1)** | 449 / **0.419** | 425 / **0.454** |

  **3.9× and 2.9×** far → near. 19 of 20 drug × class contrasts go the same way; 11 of 20 have a Newcombe
  difference interval excluding zero (`near_vs_far.csv`). `Spearman(p̂, d)` is positive in every drug × class
  (0.03–0.53), so the model reads the MIC gradient the binary label discarded.
- **Confirmatory, `conditional_logit.csv`: `error ~ near + drug` conditional on genome, OR 2.52 (95 % CI
  2.01–3.16)**, 368 informative genomes, 2,196 rows; OR 2.47 at a flat 0.5 threshold. Clonality, lineage,
  assembly source and QC are genome-level constants and are differenced out **exactly**. Error-concentration
  ratio **1.535 (1.433–1.648)** over 646 genomes (`error_concentration.csv`).
- **Clonality points the wrong way, so it is not the explanation**: genomes near the breakpoint for ≥1 drug have
  a ≥99.99-ANI training neighbour **51.4 %** of the time against **37.6 %** for the rest — they should be
  *easier*.
- **⚠ Per drug, the intuitive form of the hypothesis is WRONG** (`per_drug_vs_auroc.csv`,
  `per_drug_correlations.csv`). A drug's AUROC does **not** fall as its near-band error rises: Spearman
  **ρ = −0.08, p = 0.83**. Near-band balanced error is near-constant across the panel (0.348–0.539, sd 0.067) —
  near the cut every drug is bad by about the same amount, so it is a floor, not a differentiator. What predicts
  AUROC is **far-band error** (ρ = −0.79, p = 0.006) and **the share of the holdout in the near band**
  (ρ = −0.76, p = 0.011); the two are near-independent (ρ = +0.52, p = 0.13) and each survives partialling out
  the other (−0.72 and −0.67). **Label noise depresses AUROC through exposure, not severity**: cefepime has
  43.7 % of its holdout near the cut and the lowest AUROC; tobramycin 8.9 % and the highest. ⚠ n = 10 drugs
  (|ρ| ≥ 0.648 for p < 0.05) and the effective n is smaller — cefepime/ceftazidime share AmpC+porin,
  cipro/levo *gyrA*/*parC*, imi/mero OprD. Descriptive; §2.5's genome-conditional model is the confirmatory one.
- **Ceiling: removing the near band is worth a mean +0.068 AUROC** over the **7 of 10 drugs that clear both
  nulls** (`leave_out_ceiling.csv`): meropenem +0.111, levofloxacin +0.085, imipenem +0.065, down to
  ceftazidime +0.050. ⚠ The gain is reported against a random-deletion null **and** a `p̂`-decile-matched null,
  because deleting genomes near the label boundary raises AUROC mechanically. The three that fail are
  informative: **amikacin gains +0.0005 and tobramycin +0.021 — the two drugs with no I zone** — and cefepime's
  near band is so large (43.7 %) that random deletion alone moves it +0.083. ⚠ That table's baseline is over
  band-placed genomes only (excluding `no_mic`/`undetermined`, 34 % of pairs) so it runs below the headline
  AUROC; compare within a row, never against the model table above.
- **Reproduces the previously-uncommitted figure of record.** §6 cited "PsA 19.8–42.3 % within one dilution" from
  `checks_vs_2026-07/near_breakpoint_by_drug.csv`, produced by a script never committed. `mic_distance_bands.py`
  regenerates its v1 column **exactly for all 10 drugs** (18.1–54.4 %, matching `n_labelled` too).

**In flight.**
- ~~**PsA fine-tunes on the ST155 tables**: array `41605929`~~ — **complete**, all 10 drugs, 4.3–7.0 h each. The
  metrics are in *Numbers of record* above. Kept here only so a reader of an older copy sees it closed.
- **The Klebsiella-only arm** (`apps/entero/scripts/train_kpsc_models.sh`, `52e1311`): unit `kpsc`, 9,370 genomes,
  held-out ST `klebsiella:37` (211 genomes, **1.8–2.5 % of each drug's labelled set**), random 20 % of the rest,
  seed 1 / fraction 0.2 / 5 folds / fold 0, **no `--exclude` and no `--groups`** (neither file exists for this
  cohort). Per drug 3,601–7,817 labelled, against PsA's 1,195–3,136; ST37 scores 7 of 10 drugs (meropenem 12 R,
  imipenem 11 R and amikacin 15 R fall under 20). Outputs under `processed/kpsc/`. Now carries
  `--exclude apps/entero/excluded_genomes.tsv` (`21e3c78`), so its eligible set is 9,367, not 9,370 — ⚠ an exclusion
  re-draws the **whole** split, not just the listed genomes. **Embeddings no longer block it:** all 9,370 have a
  `.pt` (job `41632894`, above). Splits not yet built.
- ~~**Enterobacterales ESM-C**: array `41596846`~~ — **complete**; the counts are in *Numbers of record* above, and
  its check (job `41632894`) found 0 problem rows. Kept here only so a reader of an older copy sees it closed.

**Next.** Agreed with David 2026-11-19 ("even annotation sorted before embedding and models lock us in"):
1. **A cross-species model as soon as possible** (David, 2026-11-20). Needs: a split builder that holds out STs
   (keyed scheme:ST, grouping the 3 two-BioSample CDC strains) beside a random holdout, restricted to QC-passing
   genomes with 0/1 labels — `engine/splits` today makes random k-fold holdouts only; and a trainer task that reads
   labels from several species folders and the shared ESM store (`finetune_amr` maps only `tb_ast`/`kleb_ast`).
   **Built** (`986813e`…`8b791d4`): the split builder (`engine/splits/build_amr_holdout_splits`; `load_splits`
   gained `load_split_ids`, `load_split_species` and a `species` filter), `finetune_amr --split-table` (scores
   `holdout` and `holdout_st`, per species when the table has several), `apps/pa/scripts/train_pa_models.sh`, and the
   Kp ESM-C reuse stage. **PsA baseline: done** — Stage A smoke, Stage B overfit and the Stage C array
   (`41548353`) all ran; the ten models' metrics are the numbers of record above. Reported to David 2026-11-21 with
   hypotheses only; confidence intervals and the §0.4 mechanism split are not yet computed. **Open, for David:**
   which `validate` the cross-species arm uses for early stopping and model selection — pooled PsA + Enterobacterales, or PsA only (the baseline's).
2. **Enterobacterales** (stages in `apps/entero/CLAUDE.md`): when the builds finish, `status` (every genome built or
   failed by cause); BakRep ingest pre-QC (`annotate_entero_genomes.sh plan`, `ingest`); CheckM2 (34 × 2,000) and
   skani (`build_entero_genomes.sh qc`); collate in report mode → `species_crosstab.csv` and
   `embedding_input_unfiltered.csv`; our Bakta on the rest; proteins; ESM-C (~250 A100-h, SL2-GPU).
   **Done through the ESM-C submission (2026-11-21); the array is in flight. MLST re-typed per species and
   re-collated (2026-11-21).** Left before training: the species rule (David's), the holdout ST per species under
   the ≤ 5 % cap, the cross-species split tables (`--assert-same-as` the PsA tables, so the PsA rows are identical
   across arms), and the cross-species `validate` choice.
   Decided 2026-11-20 (§6): embed every genome passing the non-species QC; BakRep-refused genomes get our Bakta;
   existing Kp ESM-C embeddings are reused by symlink where they align (*Caveats*).
3. Splits (the ST holdout plus others, through `engine/splits`), then training. **PsA decisions made 2026-11-20**
   (§6): ST235 held out (exact ST), random 20 % holdout, the 15 Ecuador long-read assemblies dropped, Cortes-Lara
   kept, no per-class minimum.

Later: the AMR-GNN-cut benchmark, ANI thinning, and causal attribution of the predictions.

**Caveats.**
- **⚠ What the clonal-lookup baseline does and does not license.** It is a **lower bound on memorisation, not a
  ceiling.** Whole-genome ANI is core-dominated while most acquired AMR determinants are accessory, so a lookup keyed
  on accessory gene content — or a k-NN in the embedding space itself — would score higher than 0.684. A *low* number
  would therefore not license "the model generalises"; the *high* one we measured does convict the random holdout.
  Three further limits on the tables above: the ST155 holdout is **one lineage**, so its 47–78 genomes are mutually
  correlated and every CI in that column is wider than its *n* implies; amikacin's ST155 set has only **7 resistant**
  genomes and levofloxacin's only **12 susceptible**, so those two rows are close to uninterpretable alone; and
  "model minus lookup" compares two differently-sized sets at different prevalences, so the margins rank drugs but do
  not subtract cleanly. The *direction* — lookup at 0.684 on the random holdout against 0.516 on ST155 — is the
  finding; the per-drug arithmetic is not.
- **Hypotheses from the ST155-versus-random gap, offered to David 2026-11-22 and not resolved.** (1) The random
  holdout's headline is real signal **plus** a clonal lookup bonus, and ST155 is the honest number — thinning removes
  an inflation term rather than rescuing a broken result. (2) The model's own gap between the two holdouts (−0.085
  mean over 6 drugs) is *smaller* than the lookup baseline's (−0.168), suggesting its representation is partly
  lineage-invariant and does not cash in the full clonal bonus. (3) Tobramycin has the **strongest** clonal structure
  of any drug (lookup 0.7988, the highest) yet is the one drug the model scores **better** out of lineage (0.9819 vs
  0.9326) — consistent with acquired AME genes being read as gene presence, which transfers across lineages intact,
  against imipenem (*oprD* loss) and levofloxacin (*gyrA*/*parC*) being chromosomal-mutational and lineage-entangled.
  That is the §0.4 HGT-vs-chromosomal hypothesis appearing as a holdout-type contrast. ⚠ Amikacin is also an
  aminoglycoside and cuts the other way, but its ST155 set is the 7-resistant one. **The §0.4 mechanism
  stratification has not been computed**, so (3) is a hypothesis about a stratification we have not run.
- **Duplicate isolates — measured, policy still open with David.** The PsA arm's two filter files are different
  things and must not be read as one: `apps/pa/excluded_genomes.tsv` (15) is an **assembly-quality** exclusion (the
  Ecuador block below), and `apps/pa/duplicate_isolate_groups.csv` (3 groups) is the only duplicate artifact. Both
  were hand-written in `986813e`; **no script produced either and no document records the duplicate criterion.** It
  re-derives exactly as an exact match on the portal phenotype table's `isolate` column, which is consistent but
  unproven.
  - **The whole Enterobacterales cohort holds 5 pairs of bit-identical assemblies — 10 genomes of 67,326.**
    Screened at `73da407` in **13 s**: 42 candidate groups on `(total_length, n_contigs)`, of which the sequence
    hash confirms 5 and refutes 37. Three are `kpsc` (SAMN04014892/SAMN04448224, 197 contigs, 5,375,650 bp,
    `klebsiella:34`; SAMN12738924/SAMN12738928, 10, 5,737,703, `klebsiella:39`; SAMN11953933/SAMN11953937, 167,
    6,132,443, `klebsiella:11`), one is `ecoli` (SAMN04014925/SAMN05170083, 79, 5,142,992, **`ST131`**) and one is
    `salmonella` (SAMN19836102/SAMN20181416, 94, 5,018,812, **`ST32`**) — both of those STs were on the original
    holdout-ST shortlist. The KpSC pairs carry **conflicting names** (`FDA-CDC-AR_0051` vs `6`; `AR_0613` vs
    `AR_0617`; `Kp10` vs `Kp33`) and different WGS projects, so no name or provenance screen can see them.
  - **The rate tracks the source mix, not the species.** §3.6's cohort is `atb` 65,122 + `portal_gff` 2,049 +
    `shovill` 155 and holds **no `ncbi_gca` genome at all**, which is why it yields 5 pairs in 67,326 while v2's
    PsA yields 12 in 8,643 (§3.7): 11 of v2's 12 are NCBI GenBank deposits of one isolate under two GCAs. Any
    arm that takes NCBI assemblies should expect a different order of magnitude.
  - **What grouping them would be worth, measured — under one genome per drug.** For a pair, the chance of
    straddling a random 80/20 draw is 2 × 0.2 × 0.8 = 0.32. The three `kpsc` pairs are labelled on both members
    for 1–3 drugs each, so the expected number of holdout genomes whose twin is in train runs **0.32–0.96 per
    drug — 0.044 % (levofloxacin) to 0.109 % (imipenem) of that drug's holdout** (`binary_ast.csv` × the screen's
    report). **So grouping is hygiene, not a measurable correction**: it will not move any reported number. What
    makes it worth doing *now* rather than later is only that no `kpsc` table exists yet, so it is free today and
    costs a full re-draw after the tables are built.
  - ⚠ **An identical genome pair can carry contradictory labels.** `kpsc` SAMN11953933/SAMN11953937 are the same
    sequence and are labelled on all ten drugs, disagreeing on **meropenem and imipenem**; PsA's
    SAMN03105472/SAMN03105661 disagree on meropenem and levofloxacin; 4 of v2's 12 disagree somewhere (§3.7).
    **Hypothesis, untested:** either the AST record is noisy at roughly this rate, or a "duplicate" is sometimes
    two isolates whose assemblies were confused upstream — the two readings differ in what should be done about
    it, and nothing measured here separates them.
  - **The screen is `engine/genomes/find_duplicate_assemblies.py`**, so both experiments answer this one way. Its
    candidate key is `(total_length, n_contigs)` and the sequence hash decides. ⛔ **`n_cds` must not be added**:
    it is the weakest key that cannot miss a real hit (identical contig sets force both columns to agree), and
    precision there is free because the hash adjudicates — 4 candidate pairs in KpSC's 9,370, 1 in PsA's 3,677.
    With `n_cds` in the key the **PsA screen returns nothing at all**, dropping SAMN03105472/SAMN03105661, which
    are annotated 5,821 against 5,818 CDS because each carries its submitter's annotation. Run at `c94df7f`:
    KpSC 4 candidate groups → **3 confirmed, 1 refuted** (SAMN06437650/SAMN06438666, 5 of 142 contigs shared —
    refuted by the hash, which is where it should be refuted); PsA 1 candidate → **1 confirmed**.
  - **A file checksum can never find these.** `contigs_md5` and `atb_md5` hash the gzipped file, and every contig
    header embeds the BioSample (`>SAMD00061218.contig00001 … src=atb`), so all 9,095 KpSC `atb_md5` are distinct
    by construction (`build_genomes.py:179-184`).
  - **The two metadata screens do not discriminate in KpSC.** Shared strain/isolate names: 83 groups / 311 genomes,
    but **307 of the 311 are generic labels** — ST numbers used as a strain name (213), bare integers (75), the
    literal `Klebsiella pneumoniae` (19); only 4 genomes share a specific name and a single ST. Provenance keys
    (study × date × country × host × source): 93 % of the 6,034 genomes with a complete key fall in a shared group,
    and the 65 single-ST groups sit inside a study × year × country permutation null of 55.5 (95 % 48–65). Applied
    to PsA that key flags 400 genomes and co-groups **0 of the 3 known CDC pairs**.
  - **ANI cannot rule a pair *in*.** skani scores a genome against itself at 99.99, and 1,076 of 4,950 random
    KpSC ST258 pairs score ≥ 99.98. In a clonal cohort near-identity is the background, so ANI can only rule out.
  - **Two findings in §3.6's own PsA tables.** `MRSN 20176`/`MRSN20176` (SAMN03316892, SAMN09788414 — both ST316,
    24 vs 290 contigs) sit in **holdout and train respectively for five drugs** (aztreonam, ceftazidime,
    levofloxacin, meropenem, piperacillin-tazobactam) in the live ST155 tables: the exact-match criterion missed
    them on one space. At 1 genome of a 716-genome holdout this is below anything that moves a reported number, and
    rebuilding would re-draw all ten tables, so **array `41605929` was left to run**. Separately,
    SAMN03105472/SAMN03105661 are **identical sequence** (50 contigs, 6,380,431 bp) with **opposite AST calls for
    meropenem and levofloxacin**; both are in train, so no leak, but one of the two labels is wrong.
  - ⛔ **An `--exclude` or `--groups` list re-draws the whole split, not just the listed genomes** — the builder
    permutes the post-exclusion pool, so its contents and its length both change (`build_amr_holdout_splits.py`
    L396 → L430 → L311-313; the repo's own test asserts it at `test_build_amr_holdout_splits.py:212-215`).
    Measured on a synthetic 9,370-genome unit: ~0.50 of the rest keep their split after excluding one
    early-sorting genome, ~0.64 after adding three two-member groups. **So the policy must be fixed before an
    arm's tables are built.** `$AMR/processed/kpsc/splits` does not exist yet, so for the Kp arm it is still free.
- **Low-depth MiSeq 2×300 reads assemble to a fraction of a genome under shovill's defaults** — measured
  across the cohort, all in one study (Cortes-Lara et al. 2021): of the 18 shovill genomes under 30×, 12
  fail completeness and 1 fails to build; all 14 shovill completeness failures are this study, at
  13.6–32×. At ≥ 50×, 3 of 295 built shovill genomes fail QC (2 species, 1 contamination), none on
  completeness.
  - For a 17× genome the reads are sound: 93.8 % map to PAO1, at 96.5 % breadth and 15.2× mean depth.
    SPAdes assembled 6.34 Mbp; shovill then removed 800 of 853 contigs as "low coverage (< 2×)", because at
    k = 127 SPAdes reports about 1× coverage on these error-dense 300-bp reads.
  - **Hypothesis:** this is why these samples are absent from AllTheBacteria.
  - Rescuing them needs non-default shovill settings for a subset, against the even-surface decision.
- **Long-read portal assemblies pass QC on a different error profile.** 32 `portal_gff` genomes have only
  long reads in ENA (`genome_manifest.csv` `no_reads_reason`); 20 pass QC. 15 of those are one Ecuador
  BioSample block (SAMN338…, 2–16 contigs) at 951–1,140 CDS per Mbp (10 above 1,000) against the cohort's
  ~917, and 10 of the 15 get no ST. **Hypothesis:** unpolished indel errors splitting genes. The other 5
  are single contigs at normal density. Whether to keep them is decision (b) under *Next*.
  - **Bakta flags the same 15** (`bakta_annotation.csv` × `genome_qc.csv`): 125–766 pseudogenes each against at most
    53 in any ATB genome, 6,105–7,943 CDS, and CheckM2 completeness 91.3–99.8 % (every other QC-passing genome:
    median 100 %, 1st percentile 99.92 %). The same hypothesis; their protein inputs would carry gene fragments.
- **ST621 is one collection with almost no metadata.** All 244 are `portal_gff` with no reads; 240 sit in
  one BioSample block (SAMN29441777–SAMN29442029) with one assembly-accession block, `NCBI_antibiogram`
  labels, and no study, country or year. All 240 CIP and 99 LVX labels are R. Its single-locus variant
  ST4588 (19 genomes, all R for CIP) is a separate collection (atb, MBRL isolates, USA 2019).
- **Genome source is nearly collinear with study.** 315 of 333 QC-passing shovill genomes are Khaledi et
  al. 2021, labelled almost only for CIP/CAZ/MEM/TOB. All 244 ST621 genomes are `portal_gff`, and they
  hold 199 of that source's ~230 TOB-resistant labels: TOB %R is 70 % in `portal_gff` against 32 % in atb.
- **`st` `-` is not an ST.** It pools the 205 untyped QC-passing genomes in `st_counts_by_drug.csv`; 39
  of them match a typed cohort ST once mlst's novel/partial-allele flags are removed (ST235 3, ST179 3,
  ST308 3, …).
- **`cohort.csv` `study` is not a PubMed-ID column.** It joins the portal's `AMR_associated_publications`
  (PMIDs) with AMR-GNN's author-year citations; 557 QC-passing genomes have neither. AMR-GNN-only genomes
  (1,506 QC-passing) carry no country or year anywhere locally. 157 `st_reported` values are 40-character
  hex strings, not ST numbers.
- **Study 27216077 is lost entirely** (135 genomes, RNA-seq reads only), which is why pre-build drops sit
  almost wholly in CIP/CAZ/MEM/TOB.
- **Shovill is given the genome size** (`--gsize 6.6 Mbp`, `d7b9656`). Its own estimate counts R1 21-mers
  seen more than 10 times, which collapsed to 39 kbp at 17×. Shovill then believed the reads were 2,861×
  deep, kept 5 % of them, and returned an empty assembly with exit status 0. Given the true size, shovill
  subsamples only reads deeper than 150×, as its defaults intend.
- **3 CDC strains each sit under two BioSamples** (isolates S54485, U2504, X24509). The splits must
  group them, or they leak across the holdout.
- `finetune_amr` has a `pa_ast` task key and `--split-table` (`c56eca4`); `build_split_csv` still has none.
- **`engine/config.py` `PA` resolves under `$AMR`** (`0f5cc5d`): tables in `processed/paeruginosa/`, per-sample
  stores flat in `processed/{protein_sequences,esm}/`. The `pa_ast` trainer key, when added, should read it.
- **The ESM-C array takes a sample list** (`SAMPLES`, md5-pinned): PsA and Enterobacterales share
  `processed/{protein_sequences,esm}/` without embedding each other's genomes (mechanics: `apps/pa/CLAUDE.md`
  *Embeddings*; Entero driver `apps/entero/scripts/build_entero_embeddings.sh`). ⚠ A PsA array submitted before
  this change still slices the store's whole listing, so no Enterobacterales parquet may land while one is live:
  `build_entero_embeddings.sh proteins` refuses while any `pa-esm-*` job is queued or running.
- The `bakrep_coverage_20261119/{join,cmp_pa,miss}.py` scripts are kept as they ran and still build pre-move paths.
- **Reusing the Kp ESM-C store (`david/bacformer_processed/esm/klebsiella/`) for Enterobacterales *Klebsiella*,
  measured 2026-11-20** (`kp_reuse_probe.py`; 40 random genomes our BakRep ingest had taken): 8,917 of the 9,478
  labelled *Klebsiella* have a Kp `.pt`. Its proteins are ours in the same order and count except the three
  selenoproteins (fdnG ×2, fdhF), where our extractor writes selenocysteine as `U` and the Kp parquet had `*`; 39 of
  40 `.pt` have exactly our protein count, 1 lacks those three (so it would misalign positionally). The `.pt` are
  **fp32** (ours bf16), 960-dim, keys `protein_embeddings, attention_mask, contig_ids`. The Kp *parquets* on disk were
  regenerated later and some drop the three selenoproteins, so they are not what the `.pt` were made from. Link a Kp
  `.pt` only when its protein count and per-contig counts equal our parquet's; compute the rest.
- **A GPU job submitted from a cclake login node crashed `import torch` on ampere** ("Fatal Python error: Illegal
  instruction", exit 1, nothing on stderr): `sbatch --export=ALL` carried the login node's spack `LD_LIBRARY_PATH`
  (cascadelake-built libraries) to ampere's AMD CPUs. Jobs `41520932` (the first PsA smoke) and `41525227` (the
  diagnosis: a clean environment imports torch 2.10.0+cu128 with CUDA). `esm_embeddings_array.sh` now unsets the loader
  paths and runs Python with `-X faulthandler` (`4ff29d7`). CPU jobs on icelake (Intel) were unaffected.
- **The QC-pass Prodigal GFFs and `n_cds` in `genome_qc.csv` are not the annotation of record**: Bakta is.
- **`--mlst-scheme` is job-wide, and `st_key` is `<scheme>:<ST>`.** `run_mlst` takes one scheme for the whole
  chunk (`build_genomes.py:272-277, 340`; `build_genomes_array.sh:45`), so pinning a mixed-species cohort needs one
  array submission per species over its own subset manifest — there is no per-row scheme column, and
  `plan_genome_sources` keeps no species column (`plan_genome_sources.py:198-200`). A re-run of `build_genomes` is
  **effectively MLST-only when the manifest is unchanged**: contigs are reused on a matching `src=` header and the
  Prodigal GFF on a matching `contigs_md5=`, while stats, the CDS count and `mlst` are always recomputed
  (`build_genomes.py:290-313`). ⚠ If the manifest names a different source for a genome, its contigs are **deleted
  and rebuilt**. `collate_genomes.st_counts_by_drug` groups by `(drug, st)` and ignores the scheme
  (`collate_genomes.py:93-94`), so that file pools the same ST number across schemes.
- **The splits builder already supports what the cross-species arm needs** (read at `43d4b92`): species units are
  just the `--species NAME=LABELS,ELIGIBLE,QC` name (`build_amr_holdout_splits.py:326, 430-431`), so
  subgroup units (`ecoli`, `ssonnei`, `sflexneri`, …) need **no code change** — only one eligible-genome CSV per
  unit, which **nothing in the repo writes yet**. `--holdout-st NAME=SCHEME:ST` is repeatable and per species
  (`:137-140, 374-376, 431`), so one ST per unit works today. Units may not overlap (`:391-393`), each needs ≥ 1
  genome in train/validate/holdout (`:329-331`), and the unit name seeds its shuffle (`:160-163, 311`) — renaming a
  unit or moving a genome between units changes every split in it. Several STs held in one unit land in a single
  `holdout_st` pool that cannot be scored per ST.
  `n_cds` and the CDS-per-Mbp figures above are Prodigal counts.
- **Bakta's memory is sacct's to measure.** A run record's `max_child_rss_gb` (getrusage, the largest single
  child) read 8–12 GB on gate genomes whose sacct MaxRSS was 37.5–42.6 GB; size `--mem` from sacct.
- **Unverified, raised by a design review — check before training:** `finetune_amr` casts labels with
  `int()`, which would turn a fractional (conflicting) label into 0, and draws k-folds over every labelled
  genome, so a genome with no embedding would fail mid-run. PsA has 2 fractional cells and 255 labelled
  genomes without an embedding; Enterobacterales 25 and thousands. Splits must restrict to QC-passing genomes
  with 0/1 labels.
- **⛔ A species unit must name its species, never prefix-match the genus.** *K. aerogenes* is **not** in the KpSC
  (which is *pneumoniae*, *variicola*, *quasipneumoniae*, *africana*, *tropica*), so a unit written as
  `species.startswith("Klebsiella")` wrongly absorbs it. It is invisible in §3.6 alone — this cohort spells the
  organism *Enterobacter aerogenes* (28 genomes) and has no *Klebsiella aerogenes* row — but CABBAGE v2 (§3.7)
  spells the same organism *Klebsiella aerogenes* (424 genomes), so a prefix rule puts one organism in two
  different units depending only on which label source the row came from. **The KpSC unit names its five species
  explicitly; *K./E. aerogenes* goes in the *Enterobacter* unit under both spellings**, and §3.7 takes the same
  rule.
- **⚠ The skani call cannot adjudicate the *E. coli* / *Shigella* boundary, so the species rule there rests on the
  submitter label.** Of the 21,699 QC-pass genomes labelled *E. coli*, skani calls 13,010 *E. coli* and **5,199
  *Shigella boydii***; of the 12 labelled *S. boydii*, 8 come back *S. sonnei*. *Shigella* is phylogenetically
  embedded within *E. coli*, so ANI against `species_reference_panel.tsv` (a DRAFT) has little room to separate
  them, and it evidently cannot separate the *Shigella* species from one another either. **Read as a limit of the
  panel, not as evidence about any genome** — hypothesis, not a finding; raised with David 2026-11-21, not acted on.
  The panel is also thin for the smaller genera: *E. cloacae* 608 of 739 call `unknown`, *S. marcescens* 263 of 307.
- **ST numbers collide across MLST schemes** (ST11 is *Salmonella*, *K. pneumoniae* and *E. coli*). Any
  multi-genus ST count or ST holdout must key on scheme:ST, never `st` alone.

**Owns.** `engine/ast_labels/{breakpoints,ast_tests,build_binary_ast_labels}.py`,
`engine/ast_labels/eucast_v15_breakpoints.csv`, `engine/splits/holdout_lookup_baseline.py`, `apps/pa/`,
`apps/entero/`, [`docs/holdout_clonality_and_label_noise.md`](docs/holdout_clonality_and_label_noise.md).
⚠ `holdout_lookup_baseline` is **shared engine** — organism-agnostic by construction (it takes a
skani TSV and split tables and nothing else), and §3.7 runs it on v2's cohorts from the same file.
`apps/pa/{mic_distance_bands,holdout_error_by_mic_distance}.py` are app-level and touch no engine code; they move
to the engine only when a second organism needs them.

### 3.7 Multi-species AMR — CABBAGE v2 (the second experiment, same procedures at ~2× the data)

**Status.** **Labels built** (stage 1 of 4) for PsA and Enterobacterales, and reviewed by David (§6, 2026-11-21).
**PsA: genomes (stage 2) and ESM-C (stage 3) done** — 9,044 genomes pass QC, each with one Bakta annotation, its
proteins and an embedding (`check` PASS, below); splits (stage 4) not started. **Enterobacterales: genomes built,
QC'd, collated and annotated** (117,277 pass, 41 duplicate pairs listed for exclusion; **Bakta is complete** —
every one of the 117,277 has exactly one annotation record, so the "13,880 still without an annotation" this line
used to carry is closed); **ESM-C is at its last array** — see *In flight*. CABBAGE v2 is an extension of the data behind the EBI AMR
Portal, given to the project as one CSV, with about twice the BioSamples. **It is a second experiment, not an
update of §3.6** (David, 2026-11-21: "second test, same procedures"): v2 labels are neither merged with nor
substituted for §3.6's, which continues on the portal's 2026-07 release ("v1"). Every stage repeats §3.6's procedure —
the label rule with the AMR-GNN supplement for PsA, genome sources, QC, MLST, Bakta, ESM-C, then **new splits,
retrained models and a second PsA baseline** — and the two experiments' models are then compared. **Both experiments
run on one branch (`refactor/consolidate-engine`) so they run the same code**; a change to shared code is additive
and announced to the §3.6 agent (§6). Owned by a separate agent from §3.6.

**Numbers of record — the v2 input.** `$AMR/raw/ebi_amr_portal/cabbage_v2_20261121/cabbage_v2.csv` (md5 `f608adf0…`;
unpacked from `cabbage_v2.csv.bz2`, md5 `9c374834…`, identical to the copy David received; `README.md` alongside):
3,345,275 rows, 307,652 BioSamples, 586 species labels, 248 drug names. v1 (`2026-07/phenotype.parquet`): 1,714,486
rows, 170,750 BioSamples, 58 species, 165 drug names.

**Numbers of record — v2 against v1.** Read from `$AMR/processed/ebi_amr_portal/scoping_cabbage_v2_20261121/report.txt`
and its CSVs (script `compare_cabbage_v1_v2.py` alongside). **Harness check:** its v1 dry run reproduces §3.6's
Enterobacterales labels exactly (242,573 clean labels over 67,763 genomes).

| BioSamples | v1 | v2 | both | v1 only | v2 only |
|---|--:|--:|--:|--:|--:|
| All | 170,750 | 307,652 | 170,446 | 304 | 137,206 |
| Enterobacterales (the build's 21 genera) | 72,043 | 139,931 | 71,976 | 67 | 67,955 |
| PsA | 2,518 | 8,575 | 2,378 | 140 | 6,197 |

- **Enterobacterales loses nothing:** all 67,763 §3.6-labelled genomes are in v2; the 67 "v1 only" are re-speciated
  there ("mixed sample" 39, "Enterobacteriaceae bacterium" 25, host names). **PsA loses study 27216077** (135 — already
  lost in §3.6, RNA-seq reads only) and 5 re-speciated to *P. paraeruginosa*.
- **AMR-GNN is only partly in v2:** 1,148 of its 2,515 BioSamples (v1: 820). Still absent: Stanton 2022 (628), Alfred
  Hospital (341), Barrio-Tofiño 2017 (42), most of Cortes-Lara and Teo — so the supplement is still needed. Where v2
  and the supplement hold the same test, 5,852 of 5,976 agree on sign and value (`pa_amr_gnn_*.csv`).
- **Same tests agree:** on shared (BioSample, drug) pairs values agree on 99.4 % of Enterobacterales pairs, phenotypes
  99.2 % (`shared_pairs_measurement_agreement.csv`).
- **Dry run of the §3.6 rule on v2** (ten drugs, PsA + Enterobacterales, a missing sign read as "="): 546,791 clean
  labels over 126,759 genomes (v1: 253,035 over 70,121). Where both hold a clean label: Enterobacterales 241,378 of
  241,853 agree (69 S→R, 406 R→S), PsA 9,888 of 9,888 (`dry_run_*.csv`). %R rises in v2 (Enterobacterales meropenem
  6.0 % → 12.1 %, imipenem 11.9 % → 19.5 %) — composition, not yet explained.
- **New in-scope genomes:** Enterobacterales 55,742 (37,074 with an assembly accession, 18,668 reads only); PsA 6,190
  (4,116 and 2,074) (`scope_genome_route.csv`). PsA, v2 ∪ AMR-GNN: about 9,800 genomes before genome QC — an
  estimate (8,418 v2 genomes with a ten-drug test + the 1,367 AMR-GNN BioSamples v2 lacks), not a count.

**Numbers of record — the `puffin` source.** Read from `…/scoping_cabbage_v2_20261121/puffin/` (`puffin_probe{,2,3,4}.txt`
and CSVs).
- **A new value of v2's `database` column, described nowhere public.** The EBI AMR Portal's about and methods pages do
  not name it, and list "expanding AMR profiles from text mining the literature" as future work; the CABBAGE preprint
  (bioRxiv 10.1101/2025.11.12.688105) could not be read (rate-limited). **Hypothesis: CABBAGE's literature extraction.**
  To be asked of the CABBAGE side.
- 188,761 BioSamples (128,545 not in v1) from 1,569 PubMed IDs — every row carries one; 6,968 BioSamples come from 2026
  papers. Puffin-only rows (`puffin_fill_rates.csv`): no sequencing platform and no standard year on any; testing
  standard missing on 71 %; 38 % carry an R/S call and no measurement (42 % in Enterobacterales); 51 % of in-scope
  Enterobacterales MICs have no sign.
- **Against v1 on the same (BioSample, drug):** puffin rows merged with a curated source (469,179 pairs) match on
  99.93 % of MICs and 99.99 % of R/S calls. The ~5 % left unmerged (24,026 pairs): MIC identical in 92.3 %, within one
  dilution in 99.9 %; their R/S calls disagree almost everywhere both sides have one, mostly puffin R against curated S
  **at the same MIC** — hypothesis: the paper's own interpretation, not a clinical breakpoint.
- **What rests on puffin alone** (ten drugs, `puffin_inscope_*.csv`): PsA 5,837 of 8,418 genomes (33,492 MIC pairs,
  7,527 bare-call pairs); Enterobacterales 53,420 of 123,926 genomes (145,687 MIC, 89,551 bare call). The rule
  recomputes MIC tests from the MIC, so puffin's interpretation reaches a label only through bare calls.

**Numbers of record — the v2 labels** (built at `20ad6f3`, the SHA in each `manifest.json`). CABBAGE v2 is first
written in the portal's `phenotype.parquet` columns by `engine/ast_labels/cabbage_v2_phenotype.py`
(`$AMR/processed/ebi_amr_portal/cabbage_v2_20261121/phenotype.parquet`, md5 `98a46302…`, counts in the `.json` beside it:
all 3,345,275 rows kept, 918,370 empty signs read as "=", 19,804 rows genus-only), then labelled by the **unchanged**
`build_binary_ast_labels` (`--phenotype` that table, `--portal-source cabbage_v2`, `--genotype` the 2026-07 table,
`--unitless-mic-as-mg-l` as in §3.6 — v2 has no unitless MIC, so it changes nothing). PsA's `amr_gnn_tests.csv` is
byte-identical to §3.6's (md5 `89be6150…`).

| `label_counts.csv` / `cohort.csv` | PsA (`paeruginosa_cabbage_v2/`) | Enterobacterales (`enterobacterales_cabbage_v2/`) |
|---|--:|--:|
| genomes in `binary_ast.csv` | 9,422 | 118,619 |
| genomes with a clean (0/1) label | 9,422 (assembly 6,046 · reads 3,376) | 118,608 (assembly 102,095 · reads 16,513) |
| clean labels, ten drugs | 64,281 | 493,801 |
| §3.6 at the same stage | 3,932 genomes | 67,763 genomes |

Checks against §3.6's labels (`checks_vs_2026-07/`, scripts alongside):
- **Agreement where both hold a clean label:** PsA 23,529 of 23,529; Enterobacterales 241,378 of 241,853 — the
  dry run exactly (`pair_agreement_by_drug.csv`). The 475 disagreements: 374 are ciprofloxacin where §3.6 has a
  PATRIC MIC of 1 (R, > 0.5) and v2 holds only a puffin row at 0.5 (one at 0.25; S) for the same genome — *E. coli*
  190, *K. pneumoniae* 157 (`discordant_pairs_mic_detail.csv`); 96 are labels §3.6 took from a bare call and v2 from an
  MIC; 5 are PATRIC against puffin-only MICs the other way (S → R). **Hypothesis, not checked:** puffin re-extracted the
  value from the paper, one dilution from PATRIC's.
- **§3.6 genomes v2 does not label** (`v1_labelled_genomes_not_labelled_in_v2.csv`): PsA 138 — study 27216077 (135,
  absent from v2; already lost in §3.6) and 3 re-speciated *P. paraeruginosa*. Enterobacterales 135, all present in v2:
  74 *Salmonella* (+2 *Shigella*) whose disk tests v2 carries with **no R/S call** (`PATRIC;puffin`, zone in mm), so no
  label; 17 *Salmonella* whose ten-drug tests (PATRIC disk + E-test in §3.6) v2 does not carry at all; 39
  *K. pneumoniae* that v2 calls "mixed sample"; 3 given non-bacterial species (*Macaca* ×2, *Saccharomyces*).
- **Labels resting on puffin alone** (every called test's `database` is exactly `puffin`; `puffin_alone_by_drug.csv`):
  PsA 39,091 of 64,281 (31,367 from an MIC, 7,722 from a bare call); Enterobacterales 245,085 of 493,801 (146,871 MIC,
  97,795 bare call). Where a puffin-only test carries both an MIC and its own R/S, that call matches the EUCAST v15
  re-call on 95.5–99.7 % of tests by stated standard (Enterobacterales CLSI 95.5 %, EUCAST 99.7 %, none 97.4 %; PsA
  98.5–99.5 %) (`source_call_agreement_by_database.csv`) — the closest available check on the bare calls, not a check of them.
- **Within one dilution of the breakpoint** (an `=` MIC with R/2 ≤ MIC ≤ 2R; `near_breakpoint_by_drug.csv`), reported not
  changed: PsA 19.8–42.3 % of labels by drug (§3.6 18.1–54.4 %); Enterobacterales 3.9–10.2 % (§3.6 2.0–12.0 %).
- 345 labelled Enterobacterales genomes carry a genus-only species (*Salmonella* 132, *Escherichia* 131, …); they take
  the genus- and order-level breakpoints. 220 have a species conflict with the 2026-07 genotype table (PsA 3).

**Numbers of record — the v2 genome plans.** Read from `$AMR/processed/{paeruginosa,enterobacterales}_cabbage_v2/genomes/`
(`genome_manifest.csv`, read-only; `reused_genomes.csv`; `by_scheme/genome_manifest_<scheme>.csv`, read-only), planned at
`c66a737` (`build_{pa,entero}_genomes_cabbage_v2.sh plan`, jobs `41609928`, `41609929`; logs
`/rds/user/dca36/hpc-work/logs/v2-{pa,entero}-plan_<job>.out`). Every labelled genome is either §3.6's (reused, with
§3.6's build decision) or planned here, never both (`check-disjoint`).

| | PsA | Enterobacterales |
|---|--:|--:|
| labelled genomes | 9,422 | 118,608 |
| reused from §3.6 (§3.6 sources: atb / portal / shovill / drop) | 3,794 (2,186 / 1,234 / 353 / 21) | 67,628 (65,234 / 2,049 / 210 / 135) |
| planned here | 5,628 | 50,980 |
| – ATB | 3,304 | 33,779 |
| – NCBI GenBank assembly (`ncbi_gca`) | 1,620 | 15,549 |
| – shovill | 183 | 712 |
| – portal assembly | 0 | 34 |
| – dropped | 521 | 906 |

- **Drops:** PsA `other_strategy` 487 (DNBSEQ paired runs; Illumina runs with no `_1`/`_2` fastq pair), single-end 21,
  long-read 8, RNA-seq 3, < 10× 2. Enterobacterales `other_strategy` 644 (DNBSEQ/BGISEQ; Illumina `WCS`), single-end
  172, long-read 75, < 10× 13, no runs and no assembly 2. **DNBSEQ/BGISEQ paired reads are now assembled** (§6,
  2026-11-22): a `replan` per cohort (PsA 414 drops → shovill; Enterobacterales 510 drops + 31 NCBI → shovill, once its
  build arrays drain), the table above being the plan before it.
- **NCBI listed every accession asked for** (1,620 of 1,620; 15,549 of 15,549; `ncbi_assembly_dirs.tsv`). Without the
  fallback the same plans dropped 2,141 PsA (38 %) and 16,455 Enterobacterales (32 %) genomes, carrying on average more
  labels than the kept (PsA 8.0 vs 6.4 drugs); those plans are kept as `genomes/_plan_pre_ncbi_20261121/`.
- **Enterobacterales by pinned scheme** (atb / ncbi / shovill / portal): `ecoli_achtman_4` 9,152 / 6,849 / 178 / 0;
  `klebsiella` 10,944 / 4,665 / 222 / 34; `salmonella` 11,515 / 2,716 / 75 / 0; `ecloacae` 671 / 501 / 191 / 0;
  `koxytoca` 285 / 44 / 1; `kaerogenes` 390 / 3 / 3; `cfreundii` 314 / 83 / 2; `yersinia` 283 / 6 / 0; `providencia`
  20 / 305 / 9; `serratia` 78 / 138 / 8; `proteus` 70 / 62 / 20; `cronobacter` 1 / 1 / 0; `auto` (no scheme) 56 / 176 / 3.
- **Canaries, one task per new path, all `ok` on their pinned scheme** (`shards/<scheme>/*_00000.tsv`): PsA atb 100/100,
  shovill 1/1 (ST773), ncbi 40/40; Enterobacterales ncbi (`ecoli_achtman_4`) 40/40, atb `koxytoca` 100/100,
  `kaerogenes` 100/100, `auto` 56/56 (53 untyped, 2 `ecloacae`, 1 `providencia` — auto-detection on scheme-less
  genera), portal (`klebsiella`) 34/34, shovill (`ecloacae`) 1/1. Peak memory 1.3–1.7 GB (download tasks), 4.1 GB
  (shovill); an NCBI task of 40 genomes ran in ~1.5 min.

**Numbers of record — PsA v2 genome QC.** Read from `$AMR/processed/paeruginosa_cabbage_v2/genomes/genome_qc.csv`
(md5 `ae5365c2…`) and `embedding_input.csv` (md5 `dbd01289…`), re-collated at `94938a3` after the DNBSEQ re-plan
(`build_pa_genomes_cabbage_v2.sh collate`, 2026-11-22) over CheckM2 lists `qc/checkm2_list_{01..04}.tsv`
(4,881 + 226 + 412 + 1) and `qc/skani/` (PAO1 + PA7). Supersedes the first collate (8,643; `genome_qc.csv` md5
`553c5988…`, at `d6c3e05`), which had no DNBSEQ genome.

| | built | pass QC | species | contamination | completeness | contigs | other |
|---|--:|--:|--:|--:|--:|--:|--:|
| built here | 5,520 of 5,521 | **5,367** | 57 | 50 | 17 | 14 | 16 |
| reused from §3.6 | 3,773 (+21 dropped by §3.6) | **3,677** | 35 | 3 | 44 | 5 | 9 |
| **v2 PsA** | 9,293 | **9,044** | | | | | |

- **Reused genomes pass exactly as in §3.6:** 3,677 is §3.6's QC-pass PsA cohort. The `check-schemes` gate passed —
  every genome built here is on `paeruginosa`, and all 3,773 reused carry §3.6's scheme and ST.
- **Built here, by source:** ATB 3,183 of 3,304 pass; NCBI GenBank assemblies 1,606 of 1,620; shovill on Illumina
  177 of 183; **shovill on DNBSEQ 401 of 414** (12 fail QC — contamination 5, contigs 2, species 2, combinations 3 — and
  1 never built: ENA now answers SAMN28697289's fastq URL with a directory redirect). DNBSEQ assemblies are more
  fragmented than Illumina's (median 246 contigs against 191). Fail counts are the single reason; combinations are
  "other".
- **The held-out ST155: 225 of 9,044 QC-pass genomes (2.5 %)**, under the 5 % cap.
- Build reruns: 82 NCBI 503s (`submit paeruginosa ncbi 9,10,21,22,24`, all rebuilt); 2 truncated fastq downloads
  (one rebuilt).

**Numbers of record — Enterobacterales v2 genome QC.** Read from
`$AMR/processed/enterobacterales_cabbage_v2/genomes/genome_qc.csv` (md5 `44e74d3b…`) and
`embedding_input_unfiltered.csv` (md5 `a96f3eae…`, exactly the QC-pass set), collated at `6936272`
(`build_entero_genomes_cabbage_v2.sh collate`, inline, 2026-11-23, 1 min 50 s, 0.7 GB; log
`/rds/user/dca36/hpc-work/logs/v2-entero-collate_20261123.log`) over CheckM2 lists `qc/checkm2_list_{01..04}.tsv`
(35,032 + 15,002 + 537 + 2) and `qc/skani/` (job `41692513`, 5.5 min: 50,206 of the 50,573 built genomes within
~80 % ANI of a panel reference), in report mode as §3.6 — no species rule, which is David's (`species_crosstab.csv`).

| | to build (dropped at plan) | built | pass QC |
|---|--:|--:|--:|
| built here (ATB / NCBI / shovill / portal) | 50,584 (396) | 50,573 | **50,083** (33,504 / 15,342 / 1,203 / 34) |
| reused from §3.6 | 67,493 (135, §3.6's) | 67,442 (51 failed in §3.6) | **67,194** |
| **v2 Enterobacterales** (118,608 labelled) | 118,077 (531) | 118,015 | **117,277** |

- **Reused genomes pass exactly as in §3.6:** each of the 67,493 has §3.6's own verdict (0 differ). `check-schemes`
  passed: every QC-passing genome built here is on its pin, and all 67,493 reused carry §3.6's scheme and ST.
- **Fails by rule** (a genome can fail several): contamination 536, completeness 219, contigs 190, N50 73, not built
  62 (51 of them §3.6's), length 6. Built here, the pass rate is 99.2 % for ATB, 98.9 % NCBI, 96.0 % shovill.
- **Builds:** the first round left 640 failed — 374 NCBI genomes on six nodes whose `/tmp` was full (mlst's
  temporary FASTA; fixed at `379d415`), 253 NCBI 503s, 13 fastq downloads, 1 Prodigal error — and the DNBSEQ re-plan
  (`379d415`: exactly 510 drop → shovill, 31 `ncbi_gca` → shovill) moved tasks; the moved tasks (`41641473`,
  `41641474`, `41641507`, `41641515`) and then every task still holding a failed genome reran (at `6936272`: NCBI
  `41676706`, `41677334`, `41678246`, `41679256`, at most 4 at a time; shovill `41676723`, `41677647`, `41678595`,
  `41689897`) → every NCBI genome built. **11 are not built:** 10 fastq URLs that ENA answers with a redirect to an
  empty directory (a 797–802-byte listing, on two tries hours apart) though its filereport still lists each file with
  its size and md5 — as PsA's SAMN28697289; and **SAMN13829618, which is not a genome**: its reads (SRR11267877)
  assemble to 15,499 bp in 8 contigs, which Prodigal refuses (exit 10).

**Numbers of record — BakRep coverage of the v2 plans.** BakRep's export
(`$AMR/raw/bakrep/v2_export_20250612/bakrep-export.tsv.gz`, 2,438,386 BioSamples) joined to each v2
`genome_manifest.csv` (inline on CSD3, 2026-11-22; `annotate_*_cabbage_v2.sh plan` writes the roster of record,
`genomes/bakta/bakrep_roster.tsv`, from the genomes actually built). §3.6's `in_bakrep_ids.txt` cannot be reused: it is
§3.6's cohorts joined to the export (66,482 rows), so it lists no genome only v2 has.

| planned here | ATB, in BakRep (ingest) | ATB, not in BakRep | NCBI | shovill | portal | our Bakta, before QC |
|---|--:|--:|--:|--:|--:|--:|
| PsA | 2,564 | 740 | 1,620 | 183 | 0 | ~2,540 |
| Enterobacterales | 28,075 | 5,704 | 15,549 | 712 | 34 | ~22,000 |

No NCBI genome is in BakRep (BakRep annotates ATB's assemblies, and these have none).

**Numbers of record — BakRep ingest** (`genomes/bakta/ingest_status.tsv`, `annotate_*_cabbage_v2.sh ingest` at
`5880518`): **PsA 2,529 of 2,564 ingested**, 35 `refused:names` (job `41621245`, 7 min); **Enterobacterales 27,547 of
28,075**, 528 `refused:names` (1.9 %; job `41624840`). Refused genomes go to our run. Every reused PsA QC-pass genome
already had exactly one §3.6 record (1,781 ingest + 1,896 run — §3.6's split).

**Numbers of record — v2 annotation tables and proteins** (`annotate_*_cabbage_v2.sh` / `build_*_embeddings_cabbage_v2.sh`
from worktrees at `86fd4f7`/`6cadddc`, 2026-11-22).
- **PsA:** every Bakta run done (array `41644190`, the 401 DNBSEQ genomes: 101 tasks, 0 failed). `annotate collate`
  (job `41646827`) → `genomes/bakta_annotation.csv` md5 `d4df2c0f…`: **9,044 of 9,044** with one current annotation
  (4,211 BakRep, 4,833 our run). Proteins (job `41647155`, 5,367 new parquets in 9 min; reused genomes' kept);
  **check-proteins PASS 9,044/9,044** (job `41647550`).
- **Enterobacterales, pre-QC:** `annotated` → `genomes/preqc_annotated.csv` md5 `50f52800…`: of 49,545 genomes built
  here, 27,547 ingested + 2,968 our run finished, 53 running, 18,977 none. Collate (job `41645790`, 8 min) →
  `genomes/bakta_annotation_preqc_annotated.csv` md5 `3a2ed689…`: **30,515 of 30,515**. Proteins (job `41646365`,
  30,515 in 18 min). **check-proteins FAIL on 27** (job `41647413`; `hpc-work/logs/v2-entero_esm_check-proteins_20261122_115914/problems.csv`):
  each is one protein short of CDS − pseudogenes. All 27 are NCBI GenBank assemblies with our Bakta run; their
  contigs carry IUPAC ambiguity codes (R, Y, M), and in each one CDS has an ambiguous codon that Biopython translates
  as a stop (e.g. `TRA`), so the extractor drops that CDS under its internal-stop rule. Bakta's own `.faa` writes
  `X` there and keeps the protein. §3.6 never met this (no NCBI assemblies). **David chose `X` (§6, 2026-11-22)**;
  both arrays (`41647810`, `41650067`) were cancelled before any genome was embedded (PsA task 0 ran 6 min, wrote no
  `.pt`), so nothing was embedded under the old reading. Until then the 27 were held back from the pre-QC cohort: `HOLD=genomes/esm_hold_ambiguous_codons.csv` (that problems.csv, copied to
  project_k) with `ANNOTATED_FROM` the first cohort (kept as `genomes/bakta/preqc_annotated_20261122_1121.csv`) →
  `preqc_annotated.csv` md5 `44be1fde…`, **30,488** → collate (job `41647929`) → `bakta_annotation_preqc_annotated.csv`
  md5 `c645abc7…` → **check-proteins PASS 30,488/30,488** (job `41649101`).
- **Enterobacterales Kp link** (job `41649303`, 10 min): of the 10,371 cohort genomes labelled *Klebsiella*, **10,036
  linked** from the Kp ESM-C store (fp32), 287 absent from it, 48 with a different protein count. Its report
  (`esm_linked_kp.tsv`, md5 `ee0f69fc…`) was overwritten by the next round's link-kp, which listed only the 343
  genomes still without a `.pt` (0 linked); the links themselves are re-listed from the store as
  `genomes/esm_kp_symlinks_20261122.tsv` md5 `fcf339d8…` (10,036, every target in the Kp store), and the driver now
  keeps one dated report per run (`esm_linked_kp_<time>.tsv`).
- **Ambiguous codons → `X`, applied** (§6; `reextract` at `9c81041`, which rewrites a parquet only where its
  proteins change). **PsA** (job `41656147`): of 5,367 genomes built here, 320 rewritten, all with the same protein
  count, 5,047 unchanged; check-proteins PASS 9,044/9,044 (job `41656464`); every residue in the 5,367 is one of the
  20, `X` or `U` (U 5,342, X 13,844 overall; job `41656465`). **Enterobacterales**, a fresh `annotated` with no hold
  → `preqc_annotated.csv` md5 `52c663e6…`: 31,888 (27,547 ingested, 4,341 our run; 48 running, 18,088 not yet) →
  collate (job `41656460`) → `bakta_annotation_preqc_annotated.csv` md5 `8307c6f8…` → proteins (job `41656953`) →
  reextract (job `41657884`): 218 rewritten (191 the same count; the 27 held genomes gain 1–10 proteins each),
  31,670 unchanged → **check-proteins PASS 31,888/31,888** (job `41658673`). No rewritten genome had a `.pt`, linked
  or embedded. `reextract` now also fails on any residue outside the 20, `X`, `U` and `O`.
- **PsA ESM-C — done.** Array `41656695` (`FLOTO-SL2-GPU`, from a worktree at `9c81041`): 18 of 18 tasks completed,
  1 h 24 min – 1 h 39 min each (≤ 299 genomes per task), embedding the 5,367 genomes built here. **`check` PASS**
  (job `41685615` at `6936272`; `/rds/user/dca36/hpc-work/logs/v2-pa_esm_check_20261122_235357/`, `problems.csv` 0
  rows, `.pass` beside it): of the 9,044 genomes of `genomes/bakta_annotation.csv` (md5 `d4df2c0f…`), every one has
  a protein parquet whose count is CDS − pseudogenes, contigs unchanged since annotation, and a `.pt` in
  `$AMR/processed/esm/` (bf16, 960-dim) — the 3,677 reused genomes' being §3.6's own.

**Numbers of record — duplicate assemblies, PsA v2.** `engine/genomes/find_duplicate_assemblies` (§3.6's screen,
`c94df7f`: same total length and contig count, then contig sequences hashed) over the 9,044 QC-pass genomes of
`genome_qc.csv` md5 `ae5365c2…` → `genomes/duplicate_assemblies.csv`: **12 groups of 2 confirmed identical** (2
refuted) — the same 12 as before the DNBSEQ genomes joined.
- 11 pairs are genomes built here, all NCBI GenBank assemblies — 7 from study 42168836 (consecutive BioSamples, two
  GCAs each), 2 more same-study pairs, and one pair that is PAO1's own reference sequence (SAMN02603714, whose record
  names GCA_000006765.1, and SAMN31936973). 1 pair is §3.6's (SAMN03105472/SAMN03105661).
- **Labels:** 8 pairs agree on every drug both carry; 4 disagree on one or two (§3.6's pair: meropenem and
  levofloxacin; others: ceftazidime, imipenem ×2). Two readings, untested and implying different actions: a noisy
  AST record, or an assembly attached to the wrong BioSample upstream.
- **The rate follows the assembly source, not the species:** §3.6's whole Enterobacterales cohort (67,326, no NCBI
  assembly) has 5 confirmed pairs (§3.6 *Caveats*); 11 of v2 PsA's 12 are NCBI GenBank deposits. A policy cannot be
  calibrated on §3.6 alone.
- **PAO1's 6,264,404 bp sequence is a v2 genome twice:** SAMN02603714 (PAO1's own BioSample, labelled on one drug)
  and SAMN31936973, whose GenBank assembly is PAO1's sequence exactly — so not, on its face, that isolate's own.
- **Decided (§6, 2026-11-22): one genome of each confirmed pair is deleted**, the lexicographically later Sample kept
  (the §3.6 agent's rule, `apps/entero/excluded_genomes.tsv`). v2's own lists — PsA's 12 now, Enterobacterales' after
  its collate — go to its split builder as `--exclude`. ⚠ An `--exclude` re-draws a whole split (*Next*, 4: what
  "contains §3.6's holdout" needs from the builder).
- **Enterobacterales v2** (`enterobacterales_cabbage_v2/genomes/duplicate_assemblies.csv` md5 `515228bf…`, the same screen over the
  117,277 of `embedding_input_unfiltered.csv`, inline, 39 s): 122 fingerprint groups (246 genomes) → **41 pairs
  confirmed identical** (81 refuted). 34 pairs are genomes built here; 5 are both §3.6's — exactly §3.6's 5, whose
  earlier Sample §3.6 already dropped; 2 pair a genome built here with a §3.6 one, and in both the v2 genome is the
  earlier Sample, so §3.6's is kept. Sources: ATB/ATB 24, NCBI/NCBI 16, portal 1 — unlike PsA, not mostly NCBI.
- **19 of the 41 pairs disagree on at least one drug** (ciprofloxacin 7, aztreonam 5, imipenem 4, meropenem 3,
  levofloxacin 2, four others 1 each; `genomes/duplicate_assemblies_pairs.csv` md5 `c82fb80c…`, one row per pair with
  origin, source, ST, study and the drugs that differ, against `binary_ast.csv`). Two runs of pairs carry
  most of it: 6 *Salmonella* ST34 pairs SAMN13074842–49 / SAMN35680651–58 (studies 32411120 / 39033143; 5 differ on
  ciprofloxacin) and 6 *Escherichia* sp. pairs SAMN11246194–202 / SAMN17183805–19 (31652858 / 35236849; 4 differ on
  aztreonam). **Hypothesis, untested:** a later study re-registered earlier isolates under new BioSamples, deposited
  the same assemblies and re-tested them.
- **The lists:** `apps/pa/excluded_genomes_cabbage_v2.tsv` (12) and `apps/entero/excluded_genomes_cabbage_v2.tsv`
  (41), `Sample, reason` as §3.6's: the earlier Sample of each confirmed pair, with any label disagreement named.
  The Enterobacterales list holds all 5 of §3.6's. PsA's holds SAMN03105472, of the pair §3.6 kept both of: both
  were in §3.6's train, so dropping it moves no §3.6 holdout genome.

**Numbers of record — the ESM-C precision check: fp32-computed ESM-C changes nothing.** Asked by David
2026-11-23 ("prediction is the only way to do it"), answered 2026-11-24; **his decision: keep the bf16 stores**
("That confirms that fp 32 did not help. No significant difference overall. We can just use bf16 saved
embeddings"), which unblocked v2's last ESM-C round.
- **Every store is bf16-computed.** `bacformer.pp.load_plm`'s ESM-C branch casts the model `.to(torch.bfloat16)`
  and so did our `load_esmc_pinned`; the older Kp store's *fp32-typed* files hold bf16-computed values (12 of 12
  sampled `bacformer_processed/esm/klebsiella/*.pt` are bf16-exact throughout). `--esm-dtype float32` (`99ffd0d`,
  opt-in, default unchanged) was added to make a genuine fp32 store; the pinned ESM-C checkpoint's 308 tensors are F32.
- **The two stores differ, and not by rounding.** PsA, 100 random genomes (`processed/paeruginosa/precision_check/`
  `compare_fp32_bf16_sample100.txt`): layout identical in 100/100, per-protein cosine median 0.999981, the worst
  protein per genome 0.983 (the same protein recurs as worst in 47). Kp, 50 random genomes
  (`train_kleb_ast/precision_check/compare_fp32_kpstore_sample50.txt`): identical layout, cosine median 0.999981,
  worst 0.992–0.999. Only 14 % (PsA) / 13.7 % (Kp) of fp32 values round to the stored bf16 value, so bf16 ESM-C is
  **not** a rounding of fp32 ESM-C. fp32 costs ~33 s per genome against bf16's ~18 s.
- **Ten PsA fine-tunes retrained on fp32 ESM-C** (array `41760910`, 4.4–8.6 h each; §3.6's array script and trainer
  at `f595f0d`, its split tables md5 `908fc0af…` and settings, only `EMBEDDINGS_DIR` and `OUT_ROOT` changed) and
  **four Kp drugs** (array `41782603`, 3.9–5.5 h; July's settings, the 223 genomes whose current protein files no
  longer match the July embeddings left out of **both** arms by David's instruction). Read from
  `processed/paeruginosa/precision_check/compare_bf16_vs_fp32_finetunes.csv` and
  `train_kleb_ast/precision_check/compare_july_vs_fp32_finetunes.csv` (both from `compare_precision_finetunes.py`:
  each arm scored on identical genomes, paired-bootstrap interval over resampled genomes, Spearman ρ of the two
  arms' scores, call agreement at 0.5).

| PsA holdout ΔAUROC (fp32 − bf16) | Kp holdout ΔAUROC (fp32 − July) |
|---|---|
| amikacin +0.036 [+0.003, +0.069] · ceftazidime +0.037 [+0.010, +0.064] · pip-tazo +0.026 · ciprofloxacin +0.005 · aztreonam −0.006 · imipenem −0.006 · levofloxacin −0.018 · meropenem −0.019 · cefepime −0.020 · tobramycin −0.030 [−0.057, −0.005] | aztreonam +0.013 [−0.029, +0.054] · pip-tazo +0.011 [−0.005, +0.026] · cefoxitin −0.006 [−0.022, +0.008] · amp-sulb −0.007 [−0.024, +0.009] |
| **mean +0.0004**, five up and five down; rank ρ 0.64–0.87 | **mean +0.003**, every interval covers zero; rank ρ 0.58–0.89 |

- **The July Kp models reproduce**, which is what makes that column readable: re-scored on their own holdouts
  (job `41758230`) they give 0.8637 / 0.9390 / 0.9210 / 0.9459 against July's 0.8630 / 0.9384 / 0.9207 / 0.9463.
  On the reduced holdouts the baselines are 0.8623 (aztreonam, n=580) · 0.9363 (pip-tazo, 641) · 0.9255 (cefoxitin,
  597) · 0.9468 (amp-sulb, 440) — `train_kleb_ast/precision_check/rescore_july/july_auroc_reduced_holdout.csv`.
- **Held-out ST is a different matter, and is not evidence about precision.** PsA's ST column moves −0.41 to +0.13
  (mean −0.07) on 47–78 genomes of one lineage; tobramycin falls 0.982 → 0.577 [−0.527, −0.275], its best
  checkpoint moving from step 2,250 to 4,750. **Hypothesis, untested:** with one lineage and a transferred
  resistance gene, a single run either learns the gene or a lineage marker, and the input perturbation changes
  which — i.e. this is run-to-run variance, not a precision effect. ⚠ No replicate seed has ever been run for any
  arm, so the width of that variance is unmeasured. David: no further runs ("We don't need to run more").
- **Why the null was expected, found after the fact.** Bacformer casts its input to the weights' dtype on the first
  line of `BacformerEmbeddings.forward` — `self.linear(self.norm1(protein_embeddings.type_as(self.linear.weight)))` —
  so with bf16 master weights the fp32 arm's inputs were rounded to bf16 before use. The experiment compared
  *bf16-computed* against *fp32-computed-then-rounded* embeddings, which is the question that matters for the
  stores we keep, but it is **not** a test of fp32 input to Bacformer. That would need fp32 master weights, the
  setting CLAUDE.md §0.2 records as ~5 pp worse on TB rifampin.

**In flight.**
- **Enterobacterales Bakta — done.** `submit all` on SL3 (array `41747019`, 9,382 genomes): **2,346 of 2,346
  tasks COMPLETED**, 2026-11-23 → 2026-11-24, ~30 min each. `annotate status` now shows every one of the
  117,277 QC-pass genomes with exactly one annotation record (50,083 built here: 27,374 ingest + 22,709 our
  run; 67,194 reused: 63,196 + 3,998; **0 with neither**). SL3 carried the whole array: nothing moved to SL2.
- **Enterobacterales ESM-C, the last (post-QC) round — at the embedding array** (a local chain of the driver's
  stages from the worktree at `6936272`): `collate` on `embedding_input_unfiltered.csv` (job `41873130`) →
  proteins → reextract → check-proteins → link-kp → submit → check. Precision is settled (above), so this is bf16
  as every round has been. Through 2026-11-25 02:50 the chain has cleared every stage before the array:
  **`collate` 117,277 of 117,277** (origin: BakRep 90,570, our Bakta run 26,707) · **`check-proteins` PASS
  117,277/117,277** (job `41877038`; protein count = CDS − pseudogenes for all of them, contigs unchanged since
  annotation for all of them, `problems.csv` 0 rows) · **`link-kp`** (job `41880136`): of 5,885 *Klebsiella*
  candidates only **46 linked** from the Kp ESM-C store and 5,839 are absent from it, so this round embeds nearly
  all of them itself. **Array `41882828`**, 12,626 genomes (`genomes/esm_samples_to_embed.txt` md5 `2b0fa1d8…`),
  43 tasks of ≤ 294.
  **Its wall was cut from 4 h to 2 h 30 after it had queued**, by
  `scontrol update JobId=41882828 TimeLimit=02:30:00` (a user may lower a wall, not raise one), at unchanged
  priority (502) and unchanged `ReqTRES`. `JOB 41882828 v2-entero-esm-embeddings | GPU x1 | mem=250G | cores=32 |
  wall=02:30:00 (was 04:00:00) | ampere | FLOTO-SL2-GPU`. **The justification is the measured task time, not the
  queue's estimate:** the previous round's 20 tasks of 290 genomes each took **1:04–1:12** (`sacct`, array
  `41705160`) and this round is 294 per task, so 4 h was 3.4× the need and 2 h 30 is 2.1× the slowest task yet
  seen — and the §3.8 v1 measurement (35 h estimated a next-day start, 12 h started in ~5 min on the same
  partition, account and resources) is an *outcome*, which is what says a long wall is what stops a job
  backfilling on this queue.
  - ⚠ **`squeue`'s `START_TIME` for a pending array is a backfill projection, not a measurement, and must not be
    quoted as the effect of a change.** Immediately after the cut it moved from 2026-11-26T02:20 to
    2026-11-25T07:40; five minutes later, with no further change by us, it had drifted back to 2026-11-26T01:30.
    An earlier revision of this paragraph recorded the first of those as "18.7 h earlier" — it was a snapshot of a
    volatile number. The only honest statement is that the request is now correctly sized; when it actually starts
    is the queue's business.
- **PsA:** nothing — genomes, Bakta and ESM-C are done (above). Splits wait on the exclude list and David's
  ANI-thinning question (*Next*, 4).
- **Enterobacterales ESM-C, pre-QC cohort.** Array `41659165` (`FLOTO-SL2-GPU`, 73 tasks of ≤ 300, 59–72 min
  each, 2026-11-22 22:40 → 2026-11-23 04:27) embedded 21,852 genomes; **`check` PASS 31,888/31,888** (job
  `41701657`; `/rds/user/dca36/hpc-work/logs/v2-entero_esm_check_20261123_042902/`, `problems.csv` 0 rows; 10,036
  of them Kp links, fp32). **Third round** (at `6936272`, a local chain of the driver's stages): `annotated` →
  `preqc_annotated.csv` 37,687 (27,547 ingested, 10,140 our run; 45 running, 12,841 not yet) → collate (job
  `41702229`) 37,687 of 37,687 → proteins (job `41702770`, 5,799 new) → reextract (job `41703431`, 37,687
  unchanged) → **check-proteins PASS 37,687/37,687** (job `41704298`) → link-kp (job `41704789`; 668 *Klebsiella*
  without a `.pt`, none in the Kp store) → **array `41705160`** (5,799 genomes, `genomes/esm_samples_to_embed.txt`
  md5 `23c1f8b1…`, 20 tasks of ≤ 290); then `check`. Once more on the post-QC cohort when Bakta ends.
- **Enterobacterales genomes: built, QC'd and collated** (*Numbers of record* above); the duplicate screen and its
  exclude list done. Left in stage 2: Bakta.
  **Bakta started before QC on SL3** (§6): `41627214` (13,096 genomes built so far and not in BakRep —
  6,920 NCBI, 5,704 ATB, 438 shovill, 34 portal; cohort `genomes/bakta/built_genomes_preqc_sl3.csv`, i.e.
  `built_genomes.csv` without the 31 NCBI genomes the re-plan rebuilds) and `41627455` (the 528 refused), 56 tasks at a
  time (SL3's 448-core cap) — 590 tasks done in the first ~5.3 h, 0 failed (~445 genomes an hour); 2,036 of 3,274
  done by 2026-11-23 00:04. **25 tasks (~100 genomes) failed in ~5 s each, every one on `cpu-q-391`**, whose `/tmp`
  is full (the array runs from `0dd9f51`, before the `TMPDIR=/local` fix): a black-hole node, taking a new task every
  few minutes. Excluded from the pending tasks of both arrays (`scontrol update … ExcNodeList=cpu-q-391`); its genomes
  go to the post-QC `submit`. CheckM2 list 01 (35,032 genomes, 18 tasks of 2,000): 80–105 min per task, MaxRSS
  ≤ 69.5 GB at 100G. **Against the QC-pass cohort** (`annotate_entero_genomes_cabbage_v2.sh status`, 2026-11-23,
  after `plan`: the BakRep roster unchanged at 28,075): of the 50,083 built here, 27,374 ingested, 8,829 with our
  run, **13,880 with neither** — the rest of the two SL3 rosters and ~8,300 genomes built after them; of the 67,194
  reused, 63,196 + 3,998, none missing. **Next: `submit all` on SL3** (§6's three days run to 2026-11-25) as soon as
  both SL3 arrays end — submit refuses while this cohort's own run arrays are live — then `collate` on
  `embedding_input_unfiltered.csv`.
- **`/tmp` is full on some icelake nodes:** bash 4.4 writes every here-string and here-document to `$TMPDIR`, so a job
  script fails at its first `<<<` (a CheckM2 task, in 3 s). v2's CheckM2, skani and Bakta jobs take `TMPDIR=/local`
  (`94938a3`). §3.6's own drivers do not.
- Two adversarial reviews of the build code ran first (16 and 6 findings survived, all fixed at `c66a737` /
  `d6c3e05`); a third, of the Bakta step (4 lenses, 5 findings), confirmed none.

**Next.** Agreed with David 2026-11-21, in this order, each stage §3.6's procedure:
1. **Labels — done** (above). `cabbage_v2_phenotype.py` replaced the planned `cabbage_v2_tests.py` and the optional
   `--phenotype`: writing v2 in the portal schema needed no change to any existing engine file.
2. **Genomes — PsA done; Enterobacterales built and collated, its Bakta running.** Only BioSamples absent from every §3.6 genome manifest: the per-sample stores are keyed by
   BioSample and shared, so v2 reuses every §3.6 genome with its shard, CheckM2, skani and `genome_qc.csv` rows, and the
   two agents never build the same one. ATB → portal GFF → shovill → **NCBI GenBank assembly** (§6, 2026-11-21);
   CheckM2 + skani; MLST; then Bakta (BakRep ingest or our run). Machinery: `engine/genomes/reuse_built_genomes.py`,
   `engine/genomes/scripts/build_genomes_reusing_built.sh` (+ `build_genomes_array_disjoint.sh`), configured by
   `apps/{pa,entero}/scripts/build_{pa,entero}_genomes_cabbage_v2.sh`. Agreed with the §3.6 agent 2026-11-21:
   - **The disjointness is an assertion, not a convention:** checked at plan, at every submission, by every array task
     before it builds, and at collate; §3.6's two manifests are now read-only. `build_genomes.build_one` deletes and
     rebuilds a genome's contigs when the stored `src=` header differs from the manifest row's source, so an
     overlapping row would destroy a §3.6 genome rather than skip it.
   - **MLST pinned at submission, one array per scheme:** per genus, the scheme each genus ended on in §3.6's re-typed
     `genome_qc.csv` (*Escherichia*, *Shigella* → `ecoli_achtman_4`; `salmonella`, `klebsiella`, `ecloacae`, `serratia`,
     `proteus`, `providencia`; *Morganella* and other scheme-less genera auto), plus genera §3.6 did not have
     (*Citrobacter* `cfreundii`, *Yersinia* `yersinia`, *Cronobacter* `cronobacter`). Per species, over the genus:
     aerogenes on `kaerogenes` under both names (§3.6 *Enterobacter aerogenes*, v2 *Klebsiella aerogenes*; the §3.6
     agent's correction) and the *K. oxytoca* complex on `koxytoca`. After collate, a genome built here must be on its
     pin and a reused genome must carry exactly its owner's scheme and ST — the check that catches §3.6's re-typed
     shards losing their mtime order.
   - **Aerogenes is sized as §3.6 sized it** (4.9 Mbp) under its v2 name, so its read depth is computed the same way.
   - **Bakta, §3.6's procedure** (BakRep's GFF3 where BakRep holds the genome on our ATB contigs, our run of the same
     release, flags, env and database otherwise — submit refuses unless the env's fingerprint is §3.6's) through
     `engine/genomes/scripts/annotate_genomes_reusing_built.sh`, configured by
     `apps/{pa,entero}/scripts/annotate_*_genomes_cabbage_v2.sh`. **A reused genome keeps its owner's annotation:** it
     is never on v2's ingest roster, and goes to v2's run only if no annotation record of it exists at all; v2's
     collate then checks every cohort genome has exactly one current record. Submit refuses while an owner's Bakta job
     is live. **Cost:** ~1.1 core-h per genome of our run (§3.6's sacct) — PsA ~2,800 core-h; Enterobacterales ~24,000,
     36 % of the 66,585 h left on `FLOTO-PROJECT-K-SL2-CPU` (`mybalance`, 2026-11-22). **The Enterobacterales
     array runs on `FLOTO-SL3-CPU` first** (§6, 2026-11-22: three days, then SL2 if it gets nowhere).
3. **ESM-C** (bf16) into the shared `$AMR/processed/esm/` through a sample list, **on `FLOTO-SL2-GPU`** (§6,
   2026-11-22), starting now on every genome whose Bakta annotation exists. Reused genomes keep their owner's `.pt`
   (§3.6): only genomes built here are ever on v2's array or link list, and `check` fails on a reused genome without
   one. Machinery: `engine/embedding/scripts/build_embeddings_reusing_built.sh` (stages proteins, check-proteins,
   link-kp, submit, check — §3.6's extractor, array, settings and checks; no smoke, the code being §3.6's; every job
   from a pinned clean worktree with `TMPDIR=/local`), configured by `apps/{pa,entero}/scripts/build_*_embeddings_cabbage_v2.sh`.
   - **PsA — done** (array `41656695`, `check` PASS 9,044/9,044; *Numbers of record*): 18 tasks × ~1.5 h ≈ 27 A100-h.
   - **Enterobacterales, before QC:** `annotate_entero_genomes_cabbage_v2.sh annotated` (re-plans, then
     `reuse_built_genomes bakta-annotated`: genomes built here with exactly one finished record — an ingest, or our run
     of §3.6's fingerprint — newer than their contigs, so a genome the DNBSEQ re-plan rebuilds stays out until
     re-annotated) → `genomes/preqc_annotated.csv` → `COHORT=… LIVE_RUNS_OK=1 … collate` (safe while the SL3 runs go
     on: a run task skips a genome whose run is current) → `bakta_annotation_preqc_annotated.csv` → proteins →
     check-proteins → link-kp (the Kp ESM-C store, as §3.6) → submit. Re-run as Bakta completes, then once more on the
     post-QC cohort (`ANNOTATION=bakta_annotation_embedding_input_unfiltered.csv`); submit embeds only genomes with no `.pt`.
   - **Ambiguous codons → `X`** (§6, 2026-11-22): the driver's `proteins` passes `--ambiguous-codons-as-x`, and
     `reextract` rewrites any v2 parquet written before it whose proteins change (reused genomes excluded). Then
     check-proteins, link-kp (only genomes still without a `.pt`) and submit again, for both cohorts; the 27 rejoin
     the Enterobacterales cohort.
4. **Splits and training** — new split tables, retrained models, a second PsA baseline, every holdout read through
   `engine.splits.load_splits` only. **The lineage holdout is §3.6's, under the same ≤ 5 % cap:** PsA **ST155**
   (replacing ST235 — David, 2026-11-21, relayed by the §3.6 agent; §3.6 records it); Enterobacterales *E. coli* ST10,
   *Klebsiella* ST37, *Salmonella* ST32, *Enterobacter* ST171, none for *S. sonnei* or *S. flexneri* (§6). **v2's
   held-out set contains §3.6's** — the same held-out ST plus §3.6's random holdout (David, 2026-11-21, §6): v2's PsA arm
   builds with `--assert-same-as paeruginosa=$AMR/processed/paeruginosa/splits` against the ST155 tables
   (`split_manifest.json` md5 `908fc0af…`), and the Enterobacterales arm against §3.6's once they exist. ⚠ **As
   written that cannot pass:** `assert_same_as` (`engine/splits/build_amr_holdout_splits.py`) requires a species'
   rows to *equal* the other tables' — the same genomes, the same splits — and v2's PsA has 9,044 QC-pass genomes to
   §3.6's 3,662. **`--pin-from NAME=DIR` does it** (additive; reviewed and approved by the §3.6 agent, 2026-11-23):
   §3.6's split kept per genome, read from the union of its tables; only v2's new genomes drawn, topping the holdout
   up to floor(0.2 × pool); refuses a two-split genome, another fold, or a pinned `holdout_st` whose ST is not held
   out. **Dry run** (local copies of v2 PsA's inputs, `--holdout-st paeruginosa:155`, both exclude lists and §3.6's
   groups, pinned from `$AMR/processed/paeruginosa/splits`; nothing written on CSD3): 3,661 of §3.6's 3,662 here
   (SAMN03105472 excluded, from train), none absent, no ST changed; train 5,625 · validate 1,409 · holdout 1,758 ·
   holdout_st 225, of which pinned 2,289 · 574 · 716 · 82. Each stratum's holdout rate is 0.20 (pinned 716/3,579,
   new 1,042/5,213): a proportional stratified sample, not a skewed mixture. **But v2's holdout and §3.6's share 716
   genomes (and 82 ST155):** their headline numbers are paired, not independent — right for a v1-vs-v2 comparison,
   wrong to read as a replication. Whether to accept that trade is put to David by the §3.6 agent. **Compare v2
   only with §3.6's ST155 arm:** the ST swap re-drew train, validate and the random holdout too, so an ST235-era number
   (`_superseded_st235/`) is on different genomes. The §3.6 agent is adding a **Klebsiella-only arm** (KpSC unit,
   held-out `klebsiella:37`) at David's request: its Klebsiella rows must be the same in v2 (a third place for
   `--assert-same-as`). **The PsA builder takes §3.6's two filters too:** `--exclude apps/pa/excluded_genomes.tsv`
   (the 15 Ecuador assemblies) and `--groups apps/pa/duplicate_isolate_groups.csv` (3 CDC strains under two BioSamples
   each), as `train_pa_models.sh splits` passes them — they are applied inside the builder, so §3.6's eligible list
   (3,677) is not its split cohort (3,662). Without them the 15 would land in a v2 holdout §3.6's baseline excluded.
   No duplicate-isolate list exists for any Enterobacterales species; whether one is built before v2's splits (and
   §3.6's Kp arm) is asked of David. Species units name the KpSC species explicitly, never a "Klebsiella" prefix (v2's 424
   *K. aerogenes* are not KpSC); E. coli/Shigella skani calls do not decide any unit (the panel cannot separate them).
   **Before the v2 splits, put to David** (with §3.6's evidence, not a recommendation): whether the holdout is thinned
   by ANI and which metric is read — §3.6's clonal nearest-neighbour lookup, no model, reaches mean AUROC 0.684 on the
   PsA random holdout and 0.516 on ST155 against the fine-tunes' 0.802 and 0.708
   (`$AMR/processed/paeruginosa/ani/psa_nn_lookup_baseline.csv`, `models/holdout_metrics.csv`; a lower bound on
   memorisation, not a ceiling — §3.6). **After the v2 models train:** §3.6's breakpoint label-noise measurement on
   v2 (`apps/pa/{mic_distance_bands,holdout_error_by_mic_distance}.py`, `docs/holdout_clonality_and_label_noise.md`;
   no engine code) — v2 PsA has 19.8–42.3 % of labels within one dilution of the breakpoint, Enterobacterales 3.9–10.2 %.

**Caveats.**
- **puffin** — above. A puffin-free label set is a filter on `database`, not a rebuild.
- v2's species labels include non-bacteria (*Homo*, metagenome, *Candida*) and genus-only names; the genus filter and
  the skani species check handle them. About 95 Enterobacterales genomes sit in genera outside the breakpoint
  taxonomy's 21 (*Lelliottia* 12, *Plesiomonas* 10, …) and are excluded, as in §3.6.
- **CABBAGE's `Updated_phenotype_EUCAST` mixes ECOFF calls with clinical ones** — where `used_ECOFF` = yes it calls
  15,481 of 17,838 Enterobacterales tests R that clinical breakpoints call S (`cabbage_eucast_vs_our_eucast_v15.csv`).
  Never a label; the rule recomputes from the MIC. Not carried for disk tests either, where v2's `phenotype` is
  sometimes empty (the 74 *Salmonella* above): those tests give no label (David, 2026-11-21, §6).
- **Labels within one dilution of the breakpoint** (PsA 19.8–42.3 % by drug) — David: "important… maybe a reason the
  model is so hard for Bacformer". An open question (§6), not yet analysed.
- Phenotypes beyond R/S (intermediate, less susceptible, non-susceptible, SDD) give no call to a test with no MIC, as
  in §3.6. 3,334 (BioSample, drug) pairs are duplicated within v2 (314 with differing phenotypes); averaging handles
  them (155 conflicts in the dry run).
- **The v1 directory keeps its EBI name `2026-07`** rather than the dated name proposed: both §3.6 builds and their
  manifests reference it. A rename would need a `2026-07` symlink.
- Shared code, one branch: each build's `manifest.json` records the git SHA, so an engine change between the two
  experiments' runs stays traceable.
- **One file per genome, shared by both experiments:** a reused genome's contigs and Bakta GFF3 are §3.6's own files,
  not copies. Anything that rewrites them for §3.6 changes v2's input too; v2's collates re-check each against its md5.
- **NCBI GenBank assemblies are the submitters' own**, assembled by whatever pipeline they used, unlike ATB's uniform
  shovill/SKESA: they pass QC at about ATB's rate (PsA 99.1 % against 96.3 %), but are a source to stratify by if a v2
  result looks odd.

**Owns.** `engine/ast_labels/cabbage_v2_phenotype.py` (+ its test), `engine/genomes/reuse_built_genomes.py` (+ its
test), `engine/genomes/scripts/{build_genomes_reusing_built,build_genomes_array_disjoint,annotate_genomes_reusing_built}.sh`, the `ncbi_gca` source and
`--genome-size-by-species` in `engine/genomes/{plan_genome_sources,build_genomes}.py` (opt-in; §3.6's path unchanged),
the `*_cabbage_v2` run scripts,
`$AMR/raw/ebi_amr_portal/cabbage_v2_20261121/`, `$AMR/processed/ebi_amr_portal/scoping_cabbage_v2_20261121/`,
`$AMR/processed/{paeruginosa,enterobacterales}_cabbage_v2/`.

---

### 3.8 Cross-species AMR — *P. aeruginosa* trained with Enterobacterales (both experiments' data)

**Status.** **The v1 arm's split tables are built and all four fine-tunes are training** (2026-11-25 02:16 UTC,
2.9–3.1 h in, each on a 12 h wall with an automatic resume supervisor); the v2 arm is chained behind v2's last
ESM-C round, whose embedding array is queued. David, 2026-11-24: "we are probably ready to kick off the whole
enterobacteriaceae run … Suggest we choose 4 drugs to start with. Ones that aren't training very well. Maybe
amikacin, cipro, meropenem, ceftazidime? … Lets see if it helps the model learn in PsA case", then "ideally have
both fine-tuning on v1 and v2 running overnight for the 4 drugs". This is §3.6's *Next* item 1 (one model per drug,
PsA-only the baseline, PsA + Enterobacterales the comparison; §6, 2026-11-20) run on **both** experiments' data at
once, so that the v1-vs-v2 difference is data scale alone. Owned by the §3.7 agent; the §3.6 agent declined to
claim it for want of a first-hand instruction, and nothing of §3.6's is written — `paeruginosa/`,
`enterobacterales/` and `kpsc/` are read-only to this arm.

**The species unit is the MLST scheme**, not a taxon. `st_key` is `<mlst_scheme>:<st>` and `holdout_st` is drawn
from that namespace, so a single "Enterobacterales" unit would pool STs from different schemes into one namespace
and make the held-out-lineage arm undefined; the scheme unit is the only one under which it is well formed (agreed
with the §3.6 agent, 2026-11-24). It also lands where §6's decisions already are: `klebsiella` **is** KpSC exactly
(*K. aerogenes* types on `kaerogenes` and falls outside), and `ecoli_achtman_4` carries *Shigella* with *E. coli*
as §3.6 pinned it. Units: `paeruginosa`, `salmonella`, `ecoli_shigella`, `kpsc`, `enterobacter`, and one
`entero_minor` for every scheme too small for David's ≥ 1,000-genome rule (`serratia`, `proteus`, `providencia`,
`kaerogenes`, untyped).

**Numbers of record — the v1 cross-species split tables.** `$AMR/processed/cross_species_v1/splits/`
(`split_manifest.json`, `<drug>_split.csv`, `eligible_<unit>.csv`, `unit_summary.csv`), built at `a73d2aa` by
`engine/splits/build_amr_holdout_splits` with holdout fraction 0.2, 5 folds, fold 0, seed 1 — §3.6's own settings —
over the 3,662 PsA genomes of §3.6's `splits/eligible_genomes.csv` and all **67,326** QC-pass Enterobacterales
genomes, **every one of which has a `.pt`** (log `hpc-work/logs/xspecies_v1_prep.log`).

| unit | eligible | train | validate | holdout | held-out ST | n |
|---|--:|--:|--:|--:|---|--:|
| salmonella | 32,149 | 19,560 | 4,891 | 6,112 | `salmonella:32` | 1,585 |
| ecoli_shigella | 23,966 | 14,853 | 3,714 | 4,641 | `ecoli_achtman_4:10` | 757 |
| kpsc | 9,370 | 5,860 | 1,465 | 1,831 | `klebsiella:37` | 211 |
| paeruginosa | 3,662 | 2,290 | 574 | 716 | `paeruginosa:155` | 82 |
| enterobacter | 1,294 | 784 | 196 | 245 | `ecloacae:171` | 69 |
| entero_minor | 547 | 350 | 88 | 109 | — none — | 0 |

- **The PsA rows are byte-identical to §3.6's baseline tables**, asserted at build time by `--assert-same-as` and
  **re-checked 2026-11-25 from the two tables themselves** — every column (`Sample`, `species`, `st_key`,
  `ast_label`, `split`), not just the row count: 2,479 amikacin · 3,136 ciprofloxacin · 2,731 meropenem · 2,786
  ceftazidime rows equal `processed/paeruginosa/splits/<drug>_split.csv`, with the same split assignment
  (amikacin train 1,555 / validate 385 / holdout 464 / holdout_st 75, and so on). The holdout sizes match
  §3.6's `holdout_metrics.csv` `n_samples` exactly (464 · 620 · 527 · 543). So the cross-species arm and the
  PsA-only baseline score the **same PsA genomes**, and the comparison David asked for is **paired** rather than
  two independent draws — which is what lets it carry a paired-bootstrap interval instead of two loose AUROCs.
- Per drug (rows in the table, all units): amikacin 23,517 · ciprofloxacin 64,157 · meropenem 48,949 ·
  ceftazidime 28,876. **The trainer trains on slightly fewer**, because `load_splits` keeps only clean 0/1 labels:
  14,706 · 39,352 · 29,954 · 17,946 (the table's 14,707 · 39,359 · 29,958 · 17,947 counted the unclean rows too).
  The gap is 1 · 11 · 5 · 1 rows per drug. **No Sample is repeated in any of the four tables** (0 duplicated rows,
  so none straddles two splits) — checked because `load_splits` silently keeps the first row per Sample, which
  would hide a duplicate that disagreed with itself.
- **The lineage holdout stays under David's 5 % cap at cohort level** — 2.5 % (amikacin) · 4.0 % (ciprofloxacin) ·
  4.2 % (meropenem) · 2.9 % (ceftazidime) of each drug's cross-species labelled set. ⚠ **Per unit it does not:**
  `salmonella:32` is 5.0–7.4 % of that unit's labelled set by drug and `ecloacae:171` 6.5–7.0 %. The cap was set
  (§6, 2026-11-21) to stop a single-species arm losing a quarter of its training data; here those units' losses are
  149 and 67 genomes against cohorts of 29,132 and 23,639, so the cap's purpose holds. **Put to David** because he
  set the number.
- ⚠ ***Shigella* is 9.4 % of `ecoli_shigella`** (2,264 of 23,966: *S. sonnei* 1,851, *flexneri* 395, *boydii* 12,
  *dysenteriae* 6). Genomically the scheme is right; epidemiologically *Shigella* AMR has a different breakpoint
  context, so that unit's holdout is not an *E. coli* result.
- ⚠ **`entero_minor` is a residual, not a species.** A 20 % holdout within it is proportional to nothing biological;
  its per-unit number is not reportable as a species result. No ST is held out there, so it carries no
  held-out-lineage hazard.
- ⚠ **A pooled cross-species AUROC is largely the biggest unit's number wearing a cross-species label** (*Salmonella*
  and *E. coli* are 83 % of the cohort). The headline has to be **per unit** — the trainer already scores per species
  when a table has several — with the pooled figure shown as a weighted mean if at all.

**Numbers of record — the stopping rule, restated in epochs.** The deployed rule (`EVAL_STEPS` 250, `PATIENCE` 15)
is written in optimizer steps and every arm that has used it was small enough for 250 steps to be about one epoch:
PsA ciprofloxacin trains on 1,933 genomes = 242 steps/epoch, so 15 × 250 = 3,750 steps is 15.5 epochs. **Read from
the ten §3.6 `trainer_state.json`: nine of the ten stopped exactly 3,750 steps after their best checkpoint** (the
patience window), and cefepime alone hit the 40-epoch cap (last step 3,680 = 92 × 40). At cross-species scale the
same constants stop a run **inside its first epoch** — 3,750 steps is 0.76 of a v1 ciprofloxacin epoch and 0.44 of
a v2 one — which is the failure David named in advance ("Make sure early stopping is set properly. Probably needs
15 epochs … before stopping"). So the rule is converted per drug from that drug's own `n_train`, **as `--export`
values only; no default is changed**:

| | value | why |
|---|---|---|
| `EVAL_STEPS` | `steps_per_epoch / 2` | half an epoch. `save_steps` follows `eval_steps`, and a v2 ciprofloxacin epoch is ~7 h, so one eval per epoch would lose up to 7 h on a wall kill |
| `PATIENCE` | 30 | 30 × half an epoch = **15 epochs without improvement**, §3.6's effective window |
| `MAX_EPOCHS` | 40 (default) | unchanged |
| `MAX_STEPS` | `steps_per_epoch × 40` | the trainer runs `min(MAX_STEPS, steps_per_epoch × MAX_EPOCHS)` and shapes warmup and the linear decay on it. The array's hardcoded 100,000 would have made v2 ciprofloxacin's schedule 11.6 epochs against the baseline's 40. `MAX_STEPS` became an env knob at `a73d2aa` (additive, default unchanged, reviewed with the §3.6 agent) |

Warmup is 10 % of the *effective* schedule, so it is 4.0 epochs in both arms and the LR shape matches §3.6's.
⚠ **This is a protocol difference from §3.6's arm and is David's to ratify.** It is recorded per run in
`results.json`'s `run` block and is **the same in both arms**, so v1-vs-v2 is unconfounded. ⚠ With a stop at ~15
epochs of a 40-epoch schedule the LR never anneals — true of §3.6's arm too; if David's "15 epochs" meant the
training budget rather than the patience window, `MAX_EPOCHS=15` would let it anneal.

**Numbers of record — the comparator's training depth: every PsA-only baseline peaked early and then flatlined.**
Read 2026-11-25 from each run's own `trainer_state.json` under `$AMR/processed/paeruginosa/models/<drug>/`, with
steps/epoch derived from that run's `results.json` `split.n_train`. All four ran a 40-epoch schedule
(`max_steps` 100,000 never bound; `min(100000, steps_per_epoch × 40)` did) and **none reached it**:

| drug | n_train | steps/epoch | best val AUROC | best at step | = epoch | stopped at step | = epoch | 40-epoch cap |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| amikacin | 1,554 | 195 | 0.7968 | 1,250 | 6.4 | 4,750 | 24.4 | 7,800 |
| ciprofloxacin | 1,933 | 242 | 0.8643 | 2,000 | 8.3 | 5,750 | 23.8 | 9,680 |
| meropenem | 1,703 | 213 | 0.8187 | 1,250 | 5.9 | 5,000 | 23.5 | 8,520 |
| ceftazidime | 1,732 | 217 | 0.7995 | 1,500 | 6.9 | 5,250 | 24.2 | 8,680 |

**This reframes "how long is long enough".** The comparator converged by **epoch 6–8** and then spent ~16 more
epochs not improving before patience ran out. ⚠ It also says the four peaks sit at **1,250–2,000 optimizer
steps** — which a cross-species run passes inside its first two hours. Whether the cross-species arm should be
judged on matched *epochs* (it sees each genome as many times) or matched *steps* (it sees far more distinct
genomes per step) is a real question and **David's to settle**; the two give very different budgets, below.

**Numbers of record — measured throughput, and what the 6-segment cap buys.** Measured 2026-11-25 02:16 UTC from
each job's elapsed time and the epoch in its last training log line, so it includes startup and the completed
validation passes — i.e. it is the budgeting rate, not a steady-state one. **3.3–3.7 s/step** (amikacin 3.70,
ciprofloxacin 3.58, meropenem 3.30, ceftazidime 3.58), consistent with §0.2's ~3 s/step. One validation pass runs
at ~8.5 genomes/s (435 s amikacin, 1,132 s ciprofloxacin, 878 s meropenem, 526 s ceftazidime), so at one eval per
half-epoch the evaluation overhead is ~11–13 % of wall. A 12 h segment is therefore **~12,000 steps**, and the
6-segment cap (72 h) is ~72,000:

| drug | steps/epoch | epochs per 12 h segment | epochs in the 6-segment cap | PsA-only peak, in steps |
|---|--:|--:|--:|--:|
| amikacin | 1,838 | 6.5 | **39** (the 40-epoch schedule all but completes) | 1,250 |
| ceftazidime | 2,243 | 5.4 | **32** | 1,500 |
| meropenem | 3,744 | 3.2 | **19** | 1,250 |
| ciprofloxacin | 4,919 | 2.4 | **14.6** | 2,000 |

**What this costs, since the epochs-or-steps question is a money question.** `FLOTO-SL2-GPU` is **~£0.55/GPU-h**
(§5). Running all four drugs to the 6-segment cap is 4 × 72 h = 288 GPU-h ≈ **£158 per arm**, so ≈ **£317** for v1
and v2 together, plus ≈ £28 for v2's ESM array (43 tasks × ~1.2 h). Matching the comparator's *epochs* instead
would mean ciprofloxacin alone running its full 196,760 steps ≈ 197 h ≈ **£108 per arm — for one drug** — and
amikacin is the only one of the four that reaches 40 epochs inside the current cap. Matching *steps* costs
essentially nothing extra, because all four passed the comparator's peak step count in their first two hours.

⚠ **Each segment boundary throws away up to half an epoch, and the table above does not discount it.** The wall
kills the job; HF does not checkpoint on `SIGTERM`, and `save_steps` follows `eval_steps`, so the resume restarts
from the last periodic checkpoint — on average half of `eval_steps`, worst case all of it. For ciprofloxacin that
is ~1.1 h lost per boundary (2.2 h worst case) and ~5.5 h over five boundaries, about 8 % of the 72 h budget; for
amikacin ~0.45 h. Saving more often would cost more evaluations, and `save_steps` cannot be decoupled from
`eval_steps` without changing the stopping rule, so this is left as it is and noted rather than tuned.
`save_total_limit` is 1, which HF raises to 2 once the best checkpoint is no longer the latest; rotation happens
only after a new save completes, so a kill mid-save always leaves a complete earlier checkpoint for
`pick_resume_checkpoint` to step back to.

⚠ **Ciprofloxacin cannot early-stop inside the cap.** Patience is 30 evaluations of half an epoch = 15 epochs, and
15 epochs is all the cap holds, so it will stop by exhausting segments rather than by converging. The linear decay
runs to zero at 40 epochs, so where each drug's segments run out it is still at a fraction
`(max_steps − step) / (max_steps − warmup)` of peak LR: **ciprofloxacin ~70 %**, meropenem ~58 %, ceftazidime
~22 %, amikacin ~2 % (it all but finishes the schedule). Amikacin and ceftazidime therefore anneal;
ciprofloxacin does not anneal at all. This is the concrete form of the open `MAX_EPOCHS=15` question below.

⚠ **A run that never finishes writes no `results.json` and no `eval_scores.npz`, so there is nothing to compare.**
`engine/finetune/evaluate.py` cannot stand in: it has no `--split-table` and no species awareness (its CLI is the
pre-split-table k-fold/`train_val_eval` one), so it cannot score a cross-species checkpoint, and reaching for it
would mean resolving a holdout outside `load_splits`. **The zero-new-code way to harvest a finished evaluation
from a partly-trained run** is to resume it with `--max-steps` set just above its current step: the trainer ends
immediately, runs its full final evaluation — holdout, `holdout_st` and the per-species blocks — and writes both
files.
⚠ **It MUST write to a scratch `--output-dir`, never the run's own.** Pointed at the live directory it is
destructive, not read-only: the trainer ends, `load_best_model_at_end` plus the end-of-training rotation leaves
only the best checkpoint, and it writes `results.json` — which the supervisor reads as **FINISHED**, so it stops
resuming that drug. The run would be over, at whatever epoch it had reached. `--resume-from-checkpoint` only ever
*reads* the checkpoint, so the safe form is the live checkpoint in, a scratch directory out — which is exactly
what job `41899616` did. (An earlier revision of this paragraph said "nothing else about the invocation changes",
which was wrong and would have destroyed a live run; found by review, 2026-11-25.)

**Numbers of record — the resume path, verified against the live checkpoints before it was needed.** Checked
2026-11-25 on all four running runs' newest checkpoint (amikacin `checkpoint-2757`, ciprofloxacin `2460`,
meropenem `1872`, ceftazidime `2244`):
- **Every one carries `config.json` `problem_type="binary_classification"`** — so the `7c366ba` crash fix is
  load-bearing for this arm tonight, not a precaution. Without `tolerate_custom_problem_type` all four resumes
  would have died at the first wall.
- **Every one carries `stateful_callbacks.EarlyStoppingCallback` with `args` `{patience 30, threshold 0.005}` and
  `attributes.early_stopping_patience_counter`** — i.e. the counter is being written, and matches what
  `resume_xspecies.sh` will ask for, so `_refuse_mismatched_resume` passes rather than refusing (it was previously
  exercised only at patience 15). A guard that exits would have taken all four drugs down at once.
- **The whole path was then run, not just inspected** (job `41899616`, a 40 min GPU job resuming amikacin's live
  `checkpoint-2757` **read-only** into a scratch `--output-dir`, trained six steps and stopped). The standing
  lesson is that link 2 is where a chained GPU run fails, and tonight link 2 happens four times at once,
  unattended, on code that had never been resumed end to end. It printed, in order:
  `Resume mode: loading model weights from …/checkpoint-2757` (no `problem_type` ValueError — the crash fix
  holds) · `Resume: checkpoint-2757 at step 2757, early-stopping counter 0/30 restored; best 0.9030557625572808`
  (the guard passed and the counter came back) · a progress bar that skipped 2,757 steps at 185 it/s and trained
  only the last 6, at `learning_rate 2.4e-07` — i.e. HF restored the step counter and the LR schedule position
  rather than restarting them · then the post-training evaluation.
- **The resume reproduces the original schedule exactly, despite computing `steps/epoch` differently.**
  `resume_xspecies.sh` derives it from the split table's `train` rows (14,707 → 1,839) while the trainer derives
  it from clean-label rows (14,706 → 1,838). Both give `eval_steps` 919, and the trainer's
  `min(max_steps, steps_per_epoch × 40)` turns the resume's 73,560 into the same 73,520 the first segment used.
  So the discrepancy is cosmetic — but it is in the arithmetic that sets the LR schedule's length, so it is
  recorded rather than left to be rediscovered as a suspected mismatch.

**An early per-species read — amikacin at epoch 1.5. NOT a result, and it must not be quoted as one.**
A by-product of the resume validation above: that job ran the trainer's own final evaluation, so it wrote real
`holdout` / `holdout_st` / `by_species` blocks. Read from
`$AMR/processed/cross_species_v1/early_read/amikacin_step2763/results.json` (copied off scratch, with a README
saying what it is). The model had seen each training genome **1.5 times**; the PsA-only comparator peaked at
**epoch 6.4**. One run, no replicate seed, so run-to-run variance is unmeasured.

| | holdout AUROC | n | | `holdout_st` AUROC | n |
|---|--:|--:|---|--:|--:|
| **pooled** | **0.9132** | 4,569 | | 0.8236 | 582 |
| salmonella | 0.9335 | 727 | | 1.0000 | 95 |
| ecoli_shigella | 0.9042 | 2,127 | | 0.8150 | 229 |
| kpsc | 0.8845 | 1,045 | | 0.7947 | 128 |
| enterobacter | 0.7264 | 139 | | 0.4322 | 55 |
| entero_minor | 0.6557 | 67 | | — | — |
| **paeruginosa** | **0.6520** | 464 | | **0.4695** | 75 |
| *PsA-only baseline (§3.6)* | *0.7900* | *464* | | *0.5924* | *75* |
| **PsA difference** | **−0.138** | | | **−0.123** | |

**The pooled number is exactly the trap §3.8 predicted.** 0.9132 looks like a strong cross-species model and is
mostly *Salmonella* and *E. coli*; the unit David actually asked about is 0.138 **below** its own baseline at this
point. Reporting must stay per unit.

**Hypotheses, offered for direction rather than acted on** (per the standing rule: gather, surface, hypothesise,
stop):
1. **Undertrained for PsA.** PsA is 2,290 of 14,706 training genomes (15.6 %), so 1.5 epochs is 1.5 passes over
   PsA, against a comparator that needed ~6. Predicts the gap narrows with training.
2. **Pooled validation selects against PsA.** Best-model selection tracks a size-weighted pooled AUROC that is
   83 % *Salmonella* + *E. coli*, so the checkpoint that is best overall need not be best for PsA. This is the
   `validate` question already open for David, and it would make the gap partly an artefact of model *selection*
   rather than of learning.
3. **Genuine negative transfer.** Amikacin resistance is not the same object across these taxa — AMEs and 16S
   rRNA methyltransferases dominate in Enterobacterales, while PsA leans more on efflux and permeability — so one
   head may be fitting the majority mechanism. Predicts the gap persists with training.
4. **Prevalence shift.** PsA amikacin holdout is 84 R of 464 (18 %). AUROC is threshold-free so this should hurt
   AUPRC more than AUROC, and AUPRC does fall further (0.304 vs 0.588) — consistent, but not diagnostic.

(1) and (3) are separable just by watching the PsA per-unit number as the runs deepen, which the `--max-steps`
harvest above buys for ~£0.20 of GPU per drug. **Not done unasked** — it spends David's allocation on a question
he has not yet set the terms of, and a mid-climb reading invites exactly the premature conclusion the rule warns
against.

> ### ✅ 2026-11-25 ~03:01–07:40 UTC — the session lost CSD3 for 4 h 39 m. RESOLVED; nothing was lost.
>
> **David logged in at 07:40 UTC and the socket returned.** All five recovery steps below were then executed in
> order and verified: scripts re-staged (CSD3 held the pre-fix `resume_xspecies.sh`, md5 `2121a06…`, now
> `d001b04…`), the v1 supervisor restarted and its state migrated to the durable path, the ESM tail chain started
> on array `41882828`, and the v2 chain started pointed at that chain's output. **All four fine-tunes ran straight
> through the outage** — 8 h 39 m elapsed at 07:40, 3 h 20 m of wall left, so the ~11:25 UTC boundary is met with a
> supervisor in place. The account of the outage is kept below because the *reason* the automation was stopped is
> the durable lesson, not the stall itself.
>
> **The shared `ControlMaster` for `dca36@login.hpc.cam.ac.uk` died and its socket was removed.** CSD3 authenticates
> with MFA (`keyboard-interactive`), which an agent session cannot answer, so every ssh since is
> `Permission denied (keyboard-interactive,hostbased)` and **only David can restore access, by logging in once**.
>
> **Nothing on the cluster is affected.** The four v1 fine-tunes and ESM array `41882828` keep running; checkpoints
> keep being written. What is lost is the ability to *observe or act*. **The v1 12 h boundary at ~11:24 UTC will
> pass unresumed unless a master exists by then** — no work is destroyed, the segments simply stop and can be
> resumed whenever, at the cost of idle time.
>
> **The automation was stopped deliberately, and that is the important part.** The supervisor, both chains and the
> watcher all retried on timers; against an MFA wall each retry is a *failed authentication*, and they would have
> produced on the order of a thousand overnight. That risks rate-limiting or banning the IP — which would block
> **David's own recovery login**, turning a stall into a lockout. So every ssh-touching task was stopped, and the
> only thing still running polls a **local file** (`~/.ssh/sockets/…`) and sends no network traffic at all: the
> socket reappearing *is* the signal that a master exists again. `rs()` in `supervise_xspecies.sh`, `rssh.sh` and
> the v2 chain now also fail fast on an auth denial instead of retrying (the CSD3 banner contains none of the words
> they use to recognise a genuinely dropped channel).
>
> **Recovery, in order:**
> 1. David: `ssh dca36@login.hpc.cam.ac.uk` once, answering MFA. That recreates the socket; everything else
>    multiplexes over it.
> 2. ⚠ **Re-stage `resume_xspecies.sh` (and `launch_cross_species.sh`) to `hpc-work/tmp/` before restarting
>    anything.** The copies on CSD3 are the versions *without* the live-job guard and the split-table pin added
>    after the review below. The supervisor calls the CSD3 copy, not the local one, so restarting without
>    re-staging reinstates the duplicate-submission defect at the first segment boundary.
> 3. Restart the v1 supervisor — `ARM=v1 MAX_SEGMENTS=6 bash supervise_xspecies.sh`. Its state file still holds the
>    four `seg1` lines, so it picks up where it left off and resumes each drug from its newest *complete*
>    checkpoint.
> 4. ⚠ **Finish the ESM round with `ARRAY=41882828 bash entero_esm_tail_chain.sh`, NEVER by re-running
>    `entero_esm_postqc_chain.sh`.** That chain is linear with no stage guards: from the top it would re-run
>    collate → proteins → reextract → check-proteins → link-kp and then call `submit` **again**, queueing a second
>    ESM array over genomes the live one is already embedding — two jobs writing the same `.pt` files. Everything
>    before the array is done and recorded above; only the tail is left.
> 5. Restart the v2 chain with `ESM_OUT=<the tail chain's output file>` so it sees the completion marker.

**Numbers of record — a multi-agent review of the unattended automation, run while the cluster was unreachable.**
Six reviewers over distinct scripts and dimensions (supervisor, resume, v2 chain, the comparison statistics,
execution environment, and cross-script failure modes), each followed by an adversarial verifier told to refuse
findings it could not demonstrate from the code. **71 raised, 61 survived: 1 critical, 11 high, 27 medium, 22
low.** The scripts had already produced two real bugs by hand inspection the same night (the 35 h wall default
and the missing v2 supervisor), and they run unattended for days, which is what justified the pass.

**The critical one, found independently by four of the six reviewers: `rs()` retried a submission.** Resume is not
idempotent, and `rs()` retries whenever ssh fails with empty or connection-shaped stderr. Several faults occur
*after* `sbatch` has already queued the job: `scontrol show job` returning Slurm's "Socket timed out on send/recv
operation" (connection-shaped) under `set -e`; a remote `timeout` killing the wrapper (exit 124, empty stderr);
the channel dropping post-submit. On the retry `results.json` is still absent and `pick_resume_checkpoint` returns
the *same* checkpoint, so a second job resumes the same step into the same `--output-dir`. Two writers then save
checkpoints to the same paths, HF's mtime-ordered rotation has each deleting the other's, `load_best_model_at_end`
silently falls back when the best checkpoint has vanished, and `results.json` is last-writer-wins — **silently
wrong numbers, from a model assembled out of two runs**, plus an untracked orphan job the supervisor never sees.
**This would have fired at the first segment boundary.**

Fixed, in layers rather than with one patch:

| fix | where | what it stops |
|---|---|---|
| **Live-job guard** — refuse if a job named `xs-<arm>-<drug>` is already queued or running | `resume_xspecies.sh` | a second writer, whatever retries |
| **`rs_once`** — submissions get exactly one attempt, both streams kept | `supervise_xspecies.sh` | the retry that creates the duplicate |
| Job id printed before anything that can fail; `scontrol` no longer fatal | `resume_xspecies.sh` | losing the id and believing nothing was submitted |
| **Split-table md5 pin** (`.split_table.md5` in the run dir) | `resume_xspecies.sh` | a rebuilt table moving the holdout mid-run — the read-out leak class, across a wall |
| A failed resume keeps the drug and retries next cycle, giving up after 5 | `supervise_xspecies.sh` | one transient fault ending a drug's training for the rest of the run, silently |
| `n_seg` no longer emits `0\n0` | `supervise_xspecies.sh` | an integer-expression error in the segment cap |
| Durable state under `~/.claude/projects/…`, migrated from the scratchpad | `supervise_xspecies.sh` | losing the only record of which job is which segment when `/private/tmp` is cleared |
| `squeue` must return a sentinel; HELD tasks released; log dir must be newer than a marker | `entero_esm_tail_chain.sh` | a failed `squeue` reading as "the array ended", an infinite wait, and a stale PASS declaring the ESM store complete |
| Builder's own exit status propagated instead of `tail`'s | `xspecies_v2_chain.sh` | a refused overwrite being masked and v2 training on stale split tables |
| Remote `timeout 300` | `rssh.sh` | one hung `squeue`/Lustre call freezing a chain with no log line |
| Pairing mismatch now refuses instead of comparing the overlap; per-comparison RNG seeded by a stable digest; `results.json` required before scores are read; thin cells flagged | `compare_xspecies_vs_psa.py` | a comparison that is not the paired one it claims to be, intervals that change with which drugs happened to be present, and reading scores from a run that will be redone |

> #### ⚠ 2026-11-25 07:48 UTC — the live-job guard as first shipped did not work, and only running it found that out
>
> **Matching on the job name was blind to exactly the jobs worth protecting.** Run as a dry test against all four
> RUNNING segment-1 jobs, `resume_xspecies.sh` printed `resuming from checkpoint-N` for **every one of them** —
> no refusal. Only *resume* jobs are named `xs-<arm>-<drug>`; the first segment is submitted by
> `finetune_amr_array.sh` as `xspecies-<arm>-finetune`, and the drug appears in **no** queue-visible field —
> not `JobName`, `StdOut`, `WorkDir` or `Command` (checked on all four). So the guard would have waved through a
> second writer onto a live run, which is the precise failure it was written to stop.
>
> **The drug is recoverable from `scontrol show job -d`,** which prints the submission's `--export`, carrying
> `DRUGS=<drug>` and `OUT_ROOT=<models root>`. The guard now matches on **both** — so a same-named job on the other
> arm cannot trip it, which matters the moment v2 runs the same four drug names beside v1. Over-matching is the
> safe direction (the caller adopts the id and waits); under-matching is how two writers land on one directory.
>
> **Verified, not assumed** — the first version looked right and was not:
> - On the cluster, 4/4 drugs refused in 1–2 s, each naming *its own* job id (`amikacin → 41875170_0`,
>   `ciprofloxacin → 41875171_0`, `meropenem → 41875172_0`, `ceftazidime → 41873900_0`). Loose matching would have
>   had every drug match all four, so this is the discrimination test as well as the positive one.
> - Synthetically, 5/5 on the paths the live cluster cannot show: different drug → proceed, **same drug on a
>   different arm → proceed**, empty queue → proceed, resume job matched by name → refuse.
> - `launch_cross_species.sh` re-run against the live v1 arm refused all four by `--export`, with no new job queued.
>
> **Three further defects fell out of the same test.**
> 1. **`launch_cross_species.sh` had no live-job guard at all** — only `results.json exists`, which is absent on a
>    fresh run, so it guarded the one case that cannot happen and none of the ones that can. `xspecies_v2_chain.sh`
>    called it through a *retrying* `rs()`, so a fault landing after `sbatch` would have queued **a second array per
>    drug** into the same `OUT_ROOT`. Now guarded per drug, and called through `rs_once`.
> 2. **`scontrol` under `set -e` after `sbatch`, in the launcher's per-drug loop** — a slow or erroring `scontrol`
>    aborted the whole script *after* the job was queued, losing that drug's id **and silently skipping every
>    remaining drug**. The caller saw a short list and no error. Id is now printed first, decoration is non-fatal.
> 3. **A guard refusal was being counted as a failed submission** by the supervisor. It is the opposite: it means a
>    job for that drug is already queued, which is what happens when a submission succeeded but its stdout was lost.
>    Five such cycles and the supervisor would have declared the drug "needs a look" and stopped resuming it, while
>    the job it declined to duplicate trained on and hit its wall unattended. It now parses the id out of the
>    refusal and adopts it as that segment.
>
> **`rs_once`'s timeout is 900 s, not 300.** `resume_xspecies.sh` imports torch before it can pick a checkpoint,
> **measured at >3.5 min** on a busy login node (`login-q-3`, cold NFS). At 300 s the submission would be killed on
> a loaded node — harmlessly, since the kill lands before `sbatch`, but at the cost of a whole supervisor cycle of
> idle GPU per attempt. A long timeout is only safe *because* the guard makes a repeat attempt a no-op. The guard
> also now runs **before** the torch import, so a refusal costs a second rather than four minutes.
>
> **Two more name-matching failures of the same family, found the same day.** Both are the single root cause
> restated: *two scripts name their jobs differently and only one naming scheme was accounted for.*
> 1. **The supervisor's held-job release matched `xspecies` only.** Segment 1 is `xspecies-<arm>-finetune`; every
>    *resume* is `xs-<arm>-<drug>`. So from segment 2 onward — the entire span the supervisor exists to cover — a
>    held job would never have been released, and a held job never *ends*, so the supervisor would have waited on
>    it forever while that drug silently stopped training. Now matches both schemes, splitting on `|` because a
>    SLURM reason string can contain spaces (`launch failed requeued held`).
> 2. **Every script hardcoded `dca36@login.hpc.cam.ac.uk`.** The `ControlMaster` socket is per *login node*, and
>    a login lands on whichever node the round-robin gives it. Measured 2026-11-25 11:27: David logged in to
>    **`login-p-1`**, so every script got `Permission denied (keyboard-interactive)` against a cluster that was
>    perfectly reachable — and the three fine-tunes that hit their 12 h wall at 11:24:43 sat idle for ~20 minutes
>    until it was spotted. `rssh.sh`, `supervise_xspecies.sh`, `xspecies_v2_chain.sh`, `watch_xspecies_v1.sh` and
>    `wait_next_event.sh` now resolve the host from whichever socket exists (`CSD3_HOST` overrides).
>
> **A failed `squeue` must never read as "nothing is queued."** Both guards take `squeue`'s own exit status and
> treat "cannot tell" as a hard stop. Piping it into a loop with `2>/dev/null` hides the status: the scheduler
> being down produces no lines, the loop body never runs, and the guard waves through the duplicate it exists to
> stop. slurmdbd and the controller have each been unavailable on this cluster inside the last day.

**Numbers of record — measured throughput of the v1 cross-species fine-tunes, and what the 40-epoch schedule
costs.** Read 2026-11-25 ~07:52 UTC from each job's own tqdm line in
`/rds/user/dca36/hpc-work/logs/xspecies-v1-finetune_<jobid>_0.err` and from `trainer_state.json` in the newest
complete checkpoint under `$AMR/processed/cross_species_v1/models/<drug>/`.

| drug | step / 40-epoch total | s/it | epoch | best *validation* metric | best at |
|---|---|---|---|---|---|
| amikacin | 8,609 / 73,520 | 2.99 | 4.68 | 0.9587 | step 8,271 (epoch 4.50) |
| ceftazidime | 8,756 / 89,720 | 2.95 | 3.90 | 0.9547 | step 7,854 (epoch 3.50) |
| meropenem | 9,057 / 149,760 | 2.80 | 2.42 | 0.9718 | step 7,488 (epoch 2.00) |
| ciprofloxacin | 9,170 / 196,760 | 2.76 | 1.86 | 0.9404 | step 7,380 (epoch 1.50) |

⚠ Those are **validation** figures used for model selection, on the pooled cross-species `validate` set. They are
not holdout numbers and are not comparable to §3.6's PsA-only AUROCs.

**None of the four has peaked.** For every drug `best_global_step` *is* the newest checkpoint — all four were
still improving at 8.5 h. So any statement about where they will stop is an assumption, not a measurement.

**Wall-clock epoch rate** (epochs ÷ elapsed, so eval and startup overhead are included — the honest planning
number): amikacin **0.569 ep/h** · ceftazidime **0.474** · meropenem **0.299** · ciprofloxacin **0.230**.
Ciprofloxacin's cohort gives 4,919 steps/epoch against amikacin's 1,838 — **2.7×** — so a fixed *epoch* budget
costs it 2.7× the wall time. That ratio, not the GPU, is what makes the four drugs cost wildly different amounts.

| | amikacin | ceftazidime | meropenem | ciprofloxacin | total |
|---|---|---|---|---|---|
| to the 40-epoch cap | 70 h | 84 h | 134 h | 174 h | **462 GPU-h ≈ £254** |
| reached by the 6-segment cap (72 h) | completes | epoch ~34 | epoch ~21.5 | epoch ~16.6 | **286 GPU-h ≈ £158** |

(£0.55/GPU-h on `FLOTO-SL2-GPU`; **per arm** — v2 repeats it.)

**Early stopping cannot fire inside the 6-segment cap for the two slow drugs.** Patience is 30 evaluations at
half-epoch intervals = **15 epochs without improvement**, so a run stops at *peak + 15*. Even assuming
cross-species peaks where the PsA-only comparator did (epoch 6–8): amikacin stops ~epoch 22 ≈ 39 h (4 segments ✓),
ceftazidime ~46 h (4 ✓), meropenem ~74 h (**just over**), ciprofloxacin ~96 h (**8 segments**). Ciprofloxacin
could only early-stop within the cap by having peaked before epoch 1.6, and it was still rising at 1.86.

⛔ **The epoch cap cannot be lowered on a live run.** `MAX_STEPS = steps_per_epoch × 40` *is* the linear-decay
horizon, and `resume_xspecies.sh` recomputes it identically so a resume continues the same schedule. Resuming with
a smaller value re-shapes the decay from the current step onward — **a different run, not a continuation**, and
not comparable to the segments already trained. So 40 epochs is fixed for these four unless they are restarted
from scratch. This is a decision for David, not a default to change: the three live options are (a) let the cap
stop meropenem and ciprofloxacin at ~epoch 21/17 and harvest their evaluation with the scratch-dir read below,
(b) raise `MAX_SEGMENTS` for those two to ~8–9 so they can early-stop (+≈£40–60), or (c) stop every drug at a
common epoch, which costs least but compares four models at different distances from their own peaks.

**In flight — a second per-species read of amikacin, at epoch 4.5 instead of 1.5.** `early_read_xspecies.sh`
(scratchpad) generalises the method that produced `early_read/amikacin_step2763`: resume the current checkpoint
into a **scratch** output dir with `--max-steps` set just above it, so the trainer ends at once and runs its own
full final evaluation — `holdout`, `holdout_st` and the `by_species` block, resolved through `load_splits` like
every other arm, with no bespoke scorer. Two things make it safe and both are easy to get wrong: the output dir is
scratch (pointed at the live run it is **destructive** — the run ends, rotation strips its checkpoints, and the
`results.json` it writes reads to the supervisor as FINISHED), and **the checkpoint is copied first**, because
`save_total_limit` is 1 and each save deletes the previous directory on a ~46 min cycle for amikacin, which a
queued job can easily outlast. It reads a copy; the live run is untouched. The six training steps run under a
compressed LR schedule, which is why this is a read and not a checkpoint worth keeping.

This exists because the **only** per-species number so far is the epoch-1.5 one, and it was *negative*: pooled
holdout 0.9132 but *P. aeruginosa* **0.6520 against §3.6's PsA-only 0.7900**. At 1.5 epochs that says very little —
the model had seen each training genome one and a half times, and the PsA-only comparator peaked at epoch 6.4 —
but it is the only evidence bearing on David's actual question, so a reading three epochs later is worth £0.15.

**Numbers of record — the first per-species read of all four v1 cross-species fine-tunes.** Taken 2026-11-25
12:00–12:30 UTC at each run's **best-validation** checkpoint, by the scratch-dir method above. Kept at
`$AMR/processed/cross_species_v1/early_read/<drug>_step<N>/` (`results.json`, `eval_scores.npz`,
`eval_scores_holdout_st.npz`); the joined table is `early_read/cohort_and_auroc_by_unit.csv`. ⚠ These are
**holdout** AUROCs. The trainer logs only pooled validation keys (`eval_auroc`, `eval_auprc`,
`eval_balanced_accuracy`, `eval_f1`, `eval_loss`, `eval_nr_samples`) — **there is no per-species validation
figure for any drug at any step**, which is why a read had to be run at all.

| unit | amikacin (ep 5.5) | ciprofloxacin (ep 2.5) | meropenem (ep 3.0) | ceftazidime (ep 5.0) |
|---|---|---|---|---|
| salmonella | 0.9864 ⚠ | 0.9511 | **— (0 R of 3,792)** | 0.9273 |
| ecoli_shigella | 0.9595 ⚠ | 0.9535 | 0.9812 ⚠ | 0.9533 |
| kpsc | 0.9582 | 0.9664 | 0.9541 | 0.9830 |
| **paeruginosa** | **0.8332** | **0.7825** | **0.7989** | **0.7773** |
| enterobacter | 0.8501 ⚠ | 0.8876 | 0.7881 ⚠ | 0.7596 |
| entero_minor | 0.8199 ⚠ | 0.8355 | 0.9517 ⚠ | 0.8471 ⚠ |
| *pooled* | *0.9650* | *0.9562* | *0.9847* | *0.9596* |

⚠ marks a unit whose minority class is under 20 genomes or under 5 % of its holdout — an AUROC that is mostly
noise, or undefined. **P. aeruginosa is the weakest unit in all four drugs**, at 0.78–0.83 against 0.95–0.99 for
the well-populated Enterobacterales, while being only ~10 % of each drug's training set.

> ⚠ **This table's PsA numbers are v1's and are NOT comparable to §3.8's MIC arms** (David asked, 2026-11-28;
> amikacin reads 0.7900 here and 0.8865 there). Three separate things differ, and only the first is a model
> gain:
>
> | step | amikacin | what changed |
> |---|--:|---|
> | v1 PsA-only, on the 464 genomes v1 and v2 both held out | 0.7900 | — |
> | v2 PsA-only, **same 464 genomes** | 0.8588 | **+6.9 pp: the PsA cohort trebled, 3,662 → 9,017 genomes** |
> | v2 arm 0, its own full 1,200-genome holdout | 0.8946 | +3.6 pp, but this is the **holdout** changing — the genomes v2 added to it are easier, exactly the trap the v1 → v2 block below names |
> | arm 0′, the 940 MIC-bearing cells | 0.8865 | −0.8 pp, restricting to the MIC arms' cohort |
>
> On top of that, **the cross-species column here is the v1 arm read mid-training** (epoch 2.5–5.5; "none of
> the four has peaked"), while every §3.8 arm early-stopped at epoch ~20–23. **And v1 was dropped on
> 2026-11-25.** So nothing in this table bears on whether the *balanced v2* cross-species arm helps PsA — that
> is still unmeasured, and its PsA probe has not reported.

**The paired comparison against the single-species arm.** The two arms' PsA rows are byte-identical, so this is
paired on the same genomes with the same labels; 2,000-resample paired bootstrap of the AUROC difference.

| drug | epoch | PsA-only | cross-species | Δ | 95 % CI |
|---|---|---|---|---|---|
| amikacin | 5.5 | 0.7900 | 0.8332 | +0.043 | [−0.006, +0.100] |
| ceftazidime | 5.0 | 0.7484 | 0.7773 | +0.029 | [−0.005, +0.063] |
| meropenem | 3.0 | 0.8098 | 0.7989 | −0.011 | [−0.038, +0.015] |
| ciprofloxacin | 2.5 | 0.8173 | 0.7825 | **−0.035** | **[−0.065, −0.004]** |

⛔ **Do not read the ciprofloxacin result yet.** The ordering of Δ is exactly the ordering of training depth
(5.5, 5.0, 3.0, 2.5), and amikacin's own history is the warning: the same comparison was **−0.138** at epoch 1.5
and is **+0.043** at epoch 5.5. Cipro and meropenem are also the two still improving on validation. The confound
is testable at no extra cost by re-reading both at epoch ~5.5, which the running segments reach anyway.

**⛔ A pooled cross-species AUROC has a floor that owes nothing to resistance, and the floor is large.** Scoring
every holdout genome with its own species' *training* resistance prevalence — no genome-level information at all
— gives: **meropenem 0.9066**, ciprofloxacin 0.7181, ceftazidime 0.7423, amikacin 0.7754. Meropenem's observed
pooled 0.9847 therefore sits only **0.078** above what perfect species recognition alone would score, because
40 % of its holdout is *Salmonella* with **zero** resistant genomes. Restricted to the units with a real contrast
(minority class ≥ 20 and ≥ 5 % in both train and holdout) the picture inverts — meropenem becomes model 0.9272
against a null of **0.5176**, a gap of **0.410, the largest of the four**. Its headline was misleading in both
directions. (amikacin: 0.9409 vs null 0.5672, gap 0.374.)

**Balance within units is necessary but not sufficient.** Ciprofloxacin's six units are *all* usable and its null
is still 0.7181, because their prevalences run from *Salmonella* 15.0 % to KpSC 73.2 % — a spread no selection can
remove, since it is the biology. The shortcut-free statistic is a **within-species AUROC** (R vs S compared only
within a unit; null 0.5 by construction at any prevalence spread): amikacin **0.9502**, ciprofloxacin **0.9507**,
meropenem **0.9442**, ceftazidime **0.9513**. ⚠ It is weighted by each unit's R×S pair count, so PsA is ~1 % of
ciprofloxacin's pairs — it removes the taxonomy shortcut but **not** the size imbalance, and is **not** evidence
that PsA is fine. Per-species rows remain the honest view. **Decision taken (David, 2026-11-25): the cohort must
be restricted to species with a real individual R/S contrast before cross-species training means anything.**

### ⛔ Decision of record, 2026-11-25 — the cross-species cohort is balanced to *P. aeruginosa*'s rate, and v1 is dropped

**The rule (David).** For each drug, the target resistance rate is **PsA's own rate**, and every other species
unit is thinned to match by dropping at random from whichever class is in excess. Applied **per split, including
`holdout_st`**. Strict: a unit above the target has its *resistant* genomes thinned rather than being left above.

**Why it is the right shape.** It needs no per-unit cutoffs — units that cannot reach the target collapse by
themselves (meropenem *Salmonella* 14,362 → **37**; imipenem *Salmonella* 2,383 → **44**), and because every
retained unit ends at one rate, the **species-identity null is 0.5 exactly**, so the taxonomy shortcut is removed
by construction rather than argued away. ⚠ **PsA is the reference, so PsA rows are never dropped in any split** —
which is what keeps the paired PsA comparison against the single-species arm exactly valid.

**Applied to all ten PsA drugs in v2.** Tables at
`$AMR/processed/cross_species_cabbage_v2_balanced/splits/` (and `cross_species_cabbage_v2/splits_all10_balanced/`),
with a `split_manifest.json` recording the rule, every unit's before/after, and the per-(drug, split, species)
seeds, so the cohort rebuilds byte-for-byte. Built from `splits_all10`, where **PsA is pinned from the
single-species arm's own tables** (`processed/paeruginosa/splits`, 3,661 of 3,662 genomes) rather than
transitively through v1.

| drug | target %R | train before → after | kept | PsA share | species-null |
|---|---|---|---|---|---|
| meropenem | 43.5 | 53,644 → 18,559 | 35 % | 9.0 → 26.0 % | **0.830** → 0.500 |
| imipenem | 64.2 | 29,479 → 11,475 | 39 % | 12.5 → 32.0 % | **0.783** → 0.500 |
| piperacillin-tazobactam | 52.7 | 29,469 → 17,988 | 61 % | 13.2 → 21.6 % | 0.747 → 0.500 |
| amikacin | 21.8 | 33,348 → 20,018 | 60 % | 12.1 → 20.1 % | 0.704 → 0.500 |
| ceftazidime | 48.4 | 39,713 → 26,931 | 68 % | 11.7 → 17.3 % | 0.681 → 0.500 |
| ciprofloxacin | 61.8 | 67,269 → 40,696 | 60 % | 6.7 → 11.1 % | 0.662 → 0.500 |
| cefepime | 48.8 | 25,407 → 20,405 | 80 % | 13.2 → 16.4 % | 0.615 → 0.500 |
| aztreonam | 44.1 | 22,334 → 19,202 | 86 % | 15.6 → 18.2 % | 0.597 → 0.500 |
| tobramycin | 35.0 | 20,209 → 17,108 | 85 % | 17.6 → 20.8 % | 0.596 → 0.500 |
| levofloxacin | 56.2 | 19,310 → 15,904 | 82 % | 13.4 → 16.2 % | 0.582 → 0.500 |

**The pre-balance shortcut tracks drug class.** The carbapenems are worst (meropenem 0.830, imipenem 0.783) —
carbapenem resistance is near-absent in *Salmonella*/*E. coli* and common in PsA — and they lose the most data
(65 %, 61 %). The drugs whose Enterobacterales rates naturally sit near PsA's (levofloxacin 0.582, tobramycin
0.596, aztreonam 0.597) keep 82–86 % and are the **cleanest tests of whether cross-species helps at all**, which
makes them better candidates than the four originally chosen.

**v1 is dropped** (David, 2026-11-25). Its four fine-tunes are cancelled; the segment-1 checkpoints and the
per-species reads above remain on disk as the unbalanced record. The balanced v1 arithmetic is why: at the same
balance v1 retains ~2.8× less than v2 (meropenem 6,510 against 18,535), so a balanced v1 meropenem cohort would
have been smaller than the single-species arm.

**The control that makes it interpretable.** v2 changed two things at once — it added Enterobacterales *and*
roughly trebled the PsA cohort (9,017 genomes against the single-species arm's 3,662). So a **v2 PsA-only** arm
is built at `$AMR/processed/cross_species_psaonly_v2/splits/` (the PsA rows of the same tables, so every genome
keeps its split), giving three arms scored on the same held-out PsA genomes: *old PsA-only · v2 PsA-only · v2
balanced cross-species*. Without the middle one a gain cannot be attributed. ⚠ v2's PsA holdout is a **superset**
of the single-species arm's, so the paired comparison runs on the intersection and must report its n rather than
silently comparing different sets.

**Two data facts found while checking the above, both cheap to re-derive and easy to get wrong.**
1. **`ast_label` is not strictly binary.** A handful of fractional values (0.5, 0.667) survive where several AST
   records for one genome disagreed: 1 row (amikacin), 11 (ciprofloxacin), 5 (meropenem), 1 (ceftazidime) out of
   23k–64k — 0.00–0.02 %. Negligible in size, but a three-valued `y` makes `roc_auc_score` return nothing for the
   whole drug rather than warn, which reads as "this drug has no number". Drop them explicitly.
2. **Intermediates are not dropped for *P. aeruginosa*; they are binarised by the breakpoint.** The parser maps
   `intermediate → NaN`, but PsA's `label_counts.csv` shows `n_no_call` of only 4–17 per drug, while `n_from_mic`
   is 2,381–3,143 of ~3,000 — i.e. most labels come from an MIC with a breakpoint applied, so a borderline MIC is
   forced to R or S by where the breakpoint sits. The MICs themselves are already stored
   (`processed/paeruginosa/ast_tests_called.parquet`, 27,204 rows, `mic_value`/`mic_sign`/`mic_upper`/`mic_units`).
   ⚠ **MICs are interval-censored** (`mic_sign` carries ≤ and ≥), so predicting MIC means a censored or ordinal
   model, **not** least-squares regression. ✅ **Agreed and built, 2026-11-26** — the interval-censored Gaussian
   likelihood, with point imputation kept as the comparator. See *MIC rather than R/S* at the end of this
   section, and the two §6 decisions of record dated 2026-11-26.

**In flight.**
- **v1 arm, all four training**, one job per drug (separate jobs, not an array, because each carries its own
  `EVAL_STEPS`/`MAX_STEPS`). `TASK=pa_entero_ast`, split tables md5-pinned, worktree `xspecies-a73d2aa`, embeddings
  `$AMR/processed/esm`, output `processed/cross_species_v1/models/<drug>/`.
  `JOB … | GPU x1 | cpu=32,mem=250G | wall=12:00:00 | ampere | FLOTO-SL2-GPU`. Settings read back from each job's
  own log rather than from the submitting script:

  | drug | segment-1 job | train | steps/epoch | `eval_steps` | effective `max_steps` | warmup | split md5 |
  |---|---|--:|--:|--:|--:|--:|---|
  | amikacin | `41875170` | 14,706 | 1,838 | 919 | 73,520 (40 ep) | 7,352 (4.0 ep) | `3bd8b966…` |
  | ciprofloxacin | `41875171` | 39,352 | 4,919 | 2,460 | 196,760 (40 ep) | 19,676 (4.0 ep) | `8f728966…` |
  | meropenem | `41875172` | 29,954 | 3,744 | 1,872 | 149,760 (40 ep) | 14,976 (4.0 ep) | `42463201…` |
  | ceftazidime | `41873900` | 17,946 | 2,243 | 1,122 | 89,720 (40 ep) | 8,972 (4.0 ep) | `4d57cd48…` |

  (The first submission's `41873623`–`41873626` were cancelled at the 35 h wall and do not appear in any output
  directory; `41873900` is ceftazidime's resubmission, the other three went in as `4187517x`. Logs:
  `hpc-work/logs/xspecies-v1-finetune_<jobid>_0.out`.)

  **The wall is 12 h, not the 35 h first submitted, and the reason is measured.** The first four jobs went in at
  35 h and the queue estimated starts of 16:15–21:58 the following day (ampere: 515 pending, 96 running, 18 nodes
  in maintenance); resubmitted at 12 h, on the same partition, account and resources, they started within about
  five minutes. Since the run needs several segments either way, the shorter wall buys the whole first night.
- **All four are learning.** First validation points (`eval_auroc`, from each job's log): amikacin 0.8328 → 0.8774
  (epoch 0.5 → 1.0) · ceftazidime 0.7642 → 0.8463 · meropenem 0.9327 (0.5) · ciprofloxacin 0.8137 (0.5).
  ⚠ **These are the pooled validate set and are not comparable to anything in §3.6** — the pool is 83 %
  *Salmonella* and *E. coli*, so this is mostly those two units' number. The PsA comparison needs the per-species
  block, which only the final evaluation writes.
- **The segments are continued by a supervisor, not by `--dependency=afterany`.** A CSD3 prolog failure requeues a
  job and then **holds** it (`PrologFlags=…,ForceRequeueOnFail`, so `--no-requeue` does not reliably prevent it);
  a held job never ends, so a dependency chain would freeze and the queue would simply look quiet. The supervisor
  releases anything held, and submits the next segment only once the previous one has actually left the queue. It
  reads state from `squeue` (the controller) first and consults `sacct` only after the job is gone, because
  `slurmdbd` refused connections for several minutes at 23:23 UTC on 2026-11-24 while `scontrol` kept answering,
  and `sacct` printed its error to stdout — read as a job state that is "the segment ended", which would have
  started a second job writing into a live job's output directory. Any unrecognised state is treated as "still
  going". Cap: 6 segments per drug, then it stops and says so.
- **v2 arm, chained** behind §3.7's last ESM-C round: eligible lists → split tables **pinned to the v1 arm**
  (`--pin-from <unit>=…/cross_species_v1/splits` for all six units, David's 2026-11-21 decision that v2's held-out
  set contains v1's) → the same four fine-tunes into `processed/cross_species_cabbage_v2/models/`. The v2 PsA
  eligible list is written (9,044, each with a `.pt`), the five Enterobacterales ones are built by the chain, and
  every input it needs exists (`enterobacterales_cabbage_v2/{binary_ast.csv,genomes/genome_qc.csv}`,
  `paeruginosa_cabbage_v2/` likewise, output dir present).
  - ⚠ **`launch_cross_species.sh` still defaults `TRAIN_TIME` to 35:00:00**, and the chain was calling it without
    an override — so v2's four fine-tunes would have been submitted at exactly the wall that had v1 estimated to
    start the next day. The chain now passes `TRAIN_TIME=12:00:00`, matching v1 segment for segment. The default
    in the launch script is deliberately left alone: it is shared with any other caller, and the explicit value at
    the call site is the thing a reader can see.
  - **The chain now also seeds `supervise_cabbage_v2.state` from the job ids it actually submitted and then
    becomes the v2 supervisor** (`exec`, so there is one task and one captured log). Without that the v2 jobs
    would have run a single 12 h segment and stopped unfinished — the same failure the v1 supervisor exists to
    prevent, which was easy to miss because v1's supervisor was started by hand.
- **The *Acinetobacter* genome build — the train-only genomes of the Pseudomonadales arm** (2026-11-29 → 12-01;
  verified 2026-12-01 against the artifacts named, at worktree `acineto-f32bc48`). Cohort
  `$AMR/processed/pseudomonadales_cabbage_v2/cohort.csv` (7,522 BioSamples; why this cohort, and the two label
  questions, in the header of `apps/pa/scripts/build_acinetobacter_genomes.sh`). Wrappers:
  `build_acinetobacter_genomes.sh` → `annotate_acinetobacter_genomes.sh` → `build_acinetobacter_embeddings.sh`.
  - **Contigs + QC — done.** `genomes/genome_manifest.csv`: 7,508 to build (3,956 ATB · 3,348 NCBI GenBank ·
    204 shovill), 14 dropped (8 below min depth, 6 single-end only); 7,506 built, 2 failed. `genomes/genome_qc.csv`
    (md5 `e955374e…`): **7,423 pass** ATB's HQ rules (fails: contamination 70, contigs 22, completeness 12, build 2,
    N50 1) → `genomes/embedding_input_unfiltered.csv` (md5 `dbd205e7…`, 7,423 rows). Collate ran in **report**
    mode, so no genome is dropped on species and `embedding_input.csv` is deliberately not written.
  - **Species — reported, not filtered; the panel is ACCEPTED AS A REPORT** (David, 2026-12-01). skani against
    `apps/pa/acinetobacter_species_reference_panel.tsv`: one NCBI reference genome per species the cohort names
    (24). Nothing is filtered on the call and no training input reads it. It replaced Enterobacterales' panel,
    which held no *Acinetobacter* reference; the shared engine's
    panel-equality check now applies only to a cohort that reuses a built genome (this one reuses none).
    `genomes/species_crosstab.csv` (md5 `cc3bb0ec…`): of 7,141 built genomes labelled *A. baumannii*, 7,061 are
    called *A. baumannii*, 29 *A. pittii*, 25 *A. nosocomialis*, 19 `unknown` (9 with no skani hit at all, i.e.
    below ~80 % ANI to every *Acinetobacter* reference), and 7 as five other species. Every row with its ANI quantiles is in
    the file. **All of them stay in** (David, 2026-12-01: *"That is fine"*) — the species call is a report, not a filter.
  - **MLST** `abaumannii_2` (Pasteur): ST typed for 7,172 of the 7,423 passing genomes (`-` for 251: 129 called
    *A. baumannii*, 122 other species, which the scheme is not for). **Not needed and not a gap** (David,
    2026-12-01): no *Acinetobacter* genome is held out, so no split resolves an *Acinetobacter* ST.
  - **Annotation — done.** BakRep's GFF3 ingested for 3,664 genomes, 20 refused (contigs renamed) →
    `genomes/bakta/ingest_status.tsv`. Our Bakta (the §3.6 fingerprint) on the other 3,822 (`v2-acineto-bakta-planned`,
    job `42211256`, 956 tasks of 4, all COMPLETED) and the 20 refused (`42215015`, COMPLETED). Started on every built
    genome before QC existed, so 38 of the 3,822 were annotated and then failed QC (read against `genome_qc.csv`).
    Final collate (`42306633`): `genomes/bakta_annotation_embedding_input_unfiltered.csv` — **7,423 of 7,423 passing
    genomes have one current annotation**, 3,804 from our Bakta and 3,619 from BakRep.
  - **ESM-C — round 2 in flight.** As v2's Enterobacterales (David, 2026-11-22), the genomes annotated first were
    embedded while the rest annotated. Round 1: `genomes/preqc_annotated.csv` (3,927, before QC) →
    `bakta_annotation_preqc_annotated.csv` → proteins → check-proteins → `v2-acineto-esm-embeddings` job `42222627`
    (14 tasks of ≤281, all COMPLETED, ~1 h 07 min each on one A100). 45 of those 3,927 fail QC: embedded, and outside
    the cohort table. Round 2, on the final table: proteins (`42308591`, 3,541 new, 0 failed) → check-proteins PASS on
    all 7,423 (`problems.csv` 0 rows) → submit counted **3,882 already with a `.pt`, 3,541 to embed** →
    `v2-acineto-esm-embeddings` job `42314267` (12 tasks of ≤296, ampere, **all COMPLETED**, 58-66 min each).
    Shared flat stores `$AMR/processed/{protein_sequences,esm}`. **`check` PASS** (`42329290`): every one of the
    7,423 has a `.pt`, each read back bf16 and 960-dim with its protein count matching the annotation,
    `problems.csv` 0 rows. **The embedding build is complete.**
  - **Labels — built** (David, 2026-12-01: a published *Acinetobacter* breakpoint wherever a standard has one, PsA's
    where none does; bare R/S calls kept). Table `apps/pa/acinetobacter_breakpoints.csv`, one genus-rank row per
    drug: **EUCAST v15 *Acinetobacter* spp.** for imipenem, meropenem, ciprofloxacin, levofloxacin, amikacin and
    tobramycin (the urinary-origin aminoglycoside values, as the engine's PsA rows); **CLSI M100-Ed35 Table 2B-2**
    for piperacillin-tazobactam, ceftazidime and cefepime (`r_gt` = R/2, I counted S, as §3.9's CLSI PsA table);
    **PsA's own EUCAST v15 row** for aztreonam, the one drug no EUCAST or CLSI edition in the source covers for
    *Acinetobacter*. Values read from the AMR R package's `clinical_breakpoints` (`github.com/msberends/AMR` @
    `eb9a9c2`; `source_row` is the key of the row used), which reproduces the engine's ten hand-transcribed EUCAST
    v15 *Pseudomonas* rows exactly. ⚠ The handoff's *"EUCAST v15 has no Acinetobacter breakpoint at any rank"* was
    a property of **the engine's transcription**, not of EUCAST v15 — the published table has six of the ten.
    - **A breakpoint for every pair is what settles both of the handoff's questions.** Every MIC is called, so no
      drug has a `no_breakpoint` row (`labels/label_counts.csv`), and a bare R/S becomes an interval at that drug's
      own published breakpoint instead of being dropped — the −11,303 the handoff costed. The interval origin for
      an *Acinetobacter* test is its own `r_gt_mg_l`, not PsA's, except aztreonam where the two coincide.
    - `build_acinetobacter_ast_labels.sh` → `labels/`, **not** the cohort folder: that folder's `cohort.csv` is the
      genome build's, written from the phenotype table because the labels could not be built first.
      `labels/binary_ast.csv`: **7,411 genomes × 10 drugs, 40,532 labelled cells**, every genome also in `cohort.csv`.
      Per drug — IPM 6,197 · MEM 5,864 · AMK 5,494 · CIP 5,244 · CAZ 4,523 · LVX 3,485 · FEP 3,347 · TZP 2,774
      · TOB 2,377 · ATM 1,227. Bare source calls are about a third (CIP 1,512 of 5,244 `from_source_call`). 13 cells
      hold conflicting tests and carry a fractional mean, the shared engine's behaviour here as for PsA.
    - **7,313 of the 7,423 embedded genomes carry ≥ 1 label**; 110 are embedded with none, and 111 labelled cohort
      rows have no passing genome. Neither is an error — the genome and label cohorts are different cuts.
  - **THE PSEUDOMONADALES ARM — split tables built and the pairing verified; training not yet submitted**
    (David, 2026-12-01: *"Run Pseudomonadales with PsA holdout - check it compared to PsA only model. This almost
    doubles the data available."*, and *"Don't wory about the balance. Agree unbalanced first as we are now running
    the holdout and val as PsA only, so we still see only how it does on PsA."*).
    Driver `apps/pa/scripts/train_pseudomonadales_models.sh`; tables
    `$AMR/processed/pseudomonadales_st_disjoint_ardap/splits`.
    - **It does not draw a holdout.** It takes §3.8's ARDaP-steered ST-disjoint draw
      (`psa_st_disjoint_ardap/splits`, owner bacpredict-43, confirmed final) and copies that build's PsA arguments
      verbatim from its manifest, adding `--species acinetobacter=… --all-train acinetobacter`. Contract:
      `apps/pa/PSA_ST_DISJOINT_HOLDOUT.md`. Nothing is written into `psa_st_disjoint_ardap/`.
    - **The pairing is verified twice, both times off the written tables.** `--assert-same-as paeruginosa=` passed
      on all ten drugs at build time, and `check-holdout-identical` then re-read both arms with separate code and
      found the PsA rows identical on all ten (rows per drug: AMK 6,315 · FEP 5,365 · CAZ 7,492 · CIP 7,186 ·
      MEM 7,740 · TOB 5,654 · IPM 5,797 · LVX 4,175 · TZP 6,168 · ATM 5,571). Every per-drug and per-split count
      matches bacpredict-43's independent recount of the parent draw.
    - **Acinetobacter is train-only on every drug**: 7,423 in train, 0 in validate, 0 in holdout. So holdout and
      validate remain exactly PsA's, and the arm still reports only how the model does on PsA.
    - **`check-splits` PASS**, read through the trainer's own `resolve_split_table`: **16,330 distinct genomes
      across the ten tables, 0 without a `.pt`**. Trainer-resolved train (of which *Acinetobacter*) — MEM 10,718
      (5,798) · IPM 9,765 (6,113) · CIP 9,617 (5,168) · AMK 9,402 (5,428) · CAZ 9,139 (4,449) · FEP 6,811 (3,308)
      · TZP 6,537 (2,736) · LVX 6,153 (3,443) · TOB 5,902 (2,343) · ATM 4,603 (1,203). These sit 1-7 rows below
      the written tables' counts because a **fractional (conflicting-test) label keeps its row but is never
      scored** — expected, not a defect.
    - **Train-set ratio to the PsA-only arm, read off the tables**: 1.35× (aztreonam) to 2.67× (imipenem),
      median ~2.05× — not a single figure, because each drug has its own cohort.
    - **Comparator**: `psa_st_disjoint_ardap/models/bce_all_cells/<drug>/` — the **arm** level matters, the arms
      differing in their loss; this arm trains with the array's default BCE.
  - **Stage A PASS** (`42330614`, 27m43s) and **Stage B PASS** — train loss 0.6811 at step 1 → 0.0000 by step 200,
    holdout (= train) AUROC 1.000.
  - **⛔ HELD 2026-12-03, NOT CANCELLED — this arm is deprioritised, not abandoned** (David's supervisor,
    relayed 2026-12-03: he *"wouldn't expect great cross learning and is more interested in the best model
    possible for big ST's"*, so the mixed/random-holdout arm below leads instead). `scontrol hold 42337295`;
    state `JobHeldUser`, priority 0. `scontrol release 42337295` resumes it unchanged. ⚠ A held job does **not**
    accrue age on this cluster (`PriorityFlags = NO_FAIR_TREE`, no `ACCRUE_ALWAYS`), so the wait restarts on
    release — which costs little, see the age arithmetic below.
    - **Nothing of this array ever computed.** Tasks 1 (cefepime) and 5 (tobramycin) started 2026-12-02 21:56:30
      and were killed `NODE_FAIL` at **22:13:00**, 16m30s in, on `gpu-q-12` and `gpu-q-18`; both nodes show
      `BootTime` 22:13:29 / 22:14:46, i.e. they rebooted under the jobs. **Zero bytes written** — no
      `.out`/`.err` in `/rds/user/dca36/hpc-work/logs/`, no run dirs, no checkpoints, `models/` holding only
      `smoke`. (Control: the MIC array was writing to that same log dir throughout.) SLURM requeued both; they
      lost their accrued age (priority 400 against 500/518 for the untouched tasks).
    - **The accrued priority was worth far less than it looked.** `PriorityWeightAge=1000` over
      `PriorityMaxAge=28 days` ≈ 36 points/day, and the array held **54 age points of 455**. Against
      `PriorityWeightQOS=10000` and a queue led by QOS 5000 to our 500, a 4,500-point gap cannot be closed by
      waiting at all — the age ceiling is 1,000. So resubmission costs ~1.5 days of re-accrual *among equal-QOS
      jobs* and nothing against what actually blocks us.
    - **A pending job's environment and batch script cannot be changed in place** — verified against CSD3's
      `scontrol` man page (SLURM 25.11.8), whose JOBS update section has `TimeLimit`, `Nice`, `Partition`, `QOS`
      and no field for either, with `TimeLimit=`/`Partition=` found by the same search as a positive control.
      `scontrol write batch_script` only *reads* the script out. So an arm pinned to one `SPLIT_DIR`/`OUT_ROOT`
      can never be repointed at another split design; that needs a resubmission.
  - **Was in flight — all ten drugs submitted as array `42337295`** (0-9, GPU ×1, mem 250G, 32 cores,
    `ampere`/`floto-sl2-gpu`), pinned to `661e3af` and to split manifest md5 `474e37b887f09bcfe88e9c30d4cffeb3`,
    writing `pseudomonadales_st_disjoint_ardap/models/<drug>/`. **Still PENDING at 11:50 on 2026-12-02, ~13 h
    after submission, with no task started and no start estimate** (`StartTime=Unknown`).
    - **Why nothing is starting, and it is not this job.** `ampere` is 74 nodes of which **17 are held by the
      permanent `Arcus_Hypervisors` reservation**, 1 down and 5 powered down. ⚠ **CORRECTED 2026-12-03: that
      left ~0 genuinely free, not the "~6" this block first claimed.** `sinfo -p ampere -t idle` returns
      `gpu-q-[69-75]`, and every one of those is in `maint` *and* inside `Arcus_Hypervisors` — the earlier figure
      counted powered-down reserved nodes as available. Re-read on 2026-12-03: 51 of 74 allocated, 17 `maint`,
      4 down, 1 powered down. ⚠ **Also corrected: freeing this account's own GPUs does not help our other jobs
      start.** QOS `gpu1` allows 64 GPUs per user and we held 9, so no cap was binding; the chain ahead is other
      users', topped by one at `sprio` **5221** against ours at 510. The priority breakdown is the real answer:
      `sprio` gives AGE **18**, QOS 500,
      **FAIRSHARE 0** — the account has spent its share, so queue age is worth almost nothing and 100 pending
      jobs sit ahead. ⚠ **There is no better queue to move to**: of the three GPU QOS, only `gpu1` (SL2, the one
      in use) has a wall above 12 h — `gpu2` (SL3) and `gpu3` (SL4) both cap at **12:00:00**, and `gpu3` has
      priority **0**. SL3/SL4 could take these runs only as 12 h resume-chained segments.
    - **Walls re-banded in place on 2026-12-02** to 20 h (tobramycin, levofloxacin, aztreonam), 24 h (cefepime,
      piperacillin-tazobactam) and 33 h (the big five: amikacin, ceftazidime, ciprofloxacin, meropenem,
      imipenem), by `scontrol update JobId=42337295_<i> TimeLimit=…` — **lowering** a pending task's wall needs
      no resubmission, so the accrued age is kept. On the corrected rate the five smaller drugs need 13.7-17.3 h
      against the pessimistic (epoch-like) reading, so a flat 33 h was buying them nothing and costing backfill
      on a queue with ~6 free nodes. Every task now sits at **1.27×-1.47×** its pessimistic need — meropenem
      1.29× and tobramycin 1.27× the tightest, beside the comparator's 1.24× — i.e. *consistent* risk per drug
      rather than a uniform wall.
  - **Why the wall is sized on steps, not epochs** (`41e5e9e`, its s/step figure corrected the same
    day in the commit that carries this block). The banding rested on two things, and both were wrong.
    - **The axis.** The 40-epoch cap is never reached by either arm — `max_steps = (train_n // 8) × 40`, and the
      comparator's amikacin log reads *"steps/epoch: 496, max_epochs cap: 40 -> effective max_steps: 19840"*
      while its timed runs (`42045861`/`42045862`) converged at **5,750-8,250 steps**. **Early stopping ends
      these runs and counts *evaluations*: patience 15 × `eval_steps` 250 = a 3,750-*step* budget with no epoch
      term.** The arms are therefore matched on steps, and "more training data buys fewer epochs at a fixed
      wall" is a statement about a ceiling nothing reaches.
    - **s/step — and the first correction was itself wrong.** The Stage A figure of 5.0 s/step is a 10-genome
      *overfit*, so it timed a warm page cache. The replacement, ~6.5 s/step from **one** (elapsed, steps) pair
      per job, was also wrong: a single pair divides a **one-off startup** (model load + dataset scan, ~900 s on
      the comparator, more here at 16,330 genomes) over however few steps have run. ⚠ **Measure the steady rate
      by differencing two time points on the *same* job**, which cancels startup exactly — `42329767_0` ran
      268 → 412 steps in 565 s = **3.92 s/step**, `42329767_1` 271 → 411 in 565 s = **4.04**, neither interval
      containing an evaluation. The tell that the one-pair method was broken: regressing across jobs returned a
      *negative* startup intercept. **Effective = steady + `eval_runtime`/250 = 4.36 (LVX) to 4.83 (MEM)
      s/step**; the eval term is the comparator's exactly, because `--all-train acinetobacter` leaves validate
      byte-identical to PsA's — **verified per drug** (975 AMK · 1,219 MEM · 1,210 CAZ · 1,161 CIP · 985 TZP ·
      964 ATM · 899 IPM · 825 TOB · 677 FEP · 500 LVX), so there is no pooled-validate penalty.
    - **The budget.** `(wall − startup) / effective` = **~24,200 steps for MEM** (worst, 1,339 steps/epoch) to
      ~26,800 for LVX. Against a **step-like** time-to-best (comparator's ~6,900 + 3,750 patience ≈ 10,650) that
      is 2.3×; against an **epoch-like** one (11.2 epochs × 1,339 + 3,750 ≈ 18,750) it is **1.29×** — thin but
      adequate, and that is the pessimistic reading. Which governs is unsettled: patience is demonstrably
      step-like, time-to-best plausibly is not. `MAX_EPOCHS` stays 40 so warmup and the linear decay keep the
      comparator's shape. Wall time is billed as *used*, so the cost is backfill priority — against a TIMEOUT,
      which writes no `results.json` at all.
  - **Next, when released.** `collect` → `compare` against `psa_st_disjoint_ardap/models/bce_all_cells/<drug>/`,
    per `PSA_ST_DISJOINT_HOLDOUT.md` §6: paired contrasts only, and a marginal per-drug difference is answered
    with further seeds, not a wider interval on this one.

**THE PSEUDOMONADALES CENSORED-MIC ARM, ON THE RANDOM HOLDOUT — the arm that now leads** (2026-12-03). Driver
`apps/pa/scripts/train_pseudomonadales_random_holdout_models.sh` @ `6a6357e`; everything under
`$AMR/processed/pseudomonadales_random_holdout/`.

- **Why it exists.** David's supervisor, relayed 2026-12-03: he is *"more interested in predicting specific genes
  within the large STs"*, expects *"the mechanism of resistance in the STs will be quite different"*, so *"he
  wouldn't expect great cross learning and is more interested in the best model possible for big ST's. Thus the
  first model we build for PsA with just one holdout ST, and the rest mixed, is probably the best to use and build
  on."* That is arm 0's design, so Acinetobacter is added to **arm 0's** draw rather than to the ST-disjoint one.
- **⚠ Its headline AUROC is a within-seen-lineage number, by construction and on purpose.** On arm 0's own tables
  88.7 % (tobramycin) to 91.8 % (meropenem) of held-out genomes share an ST with train, and arm 0 scores a mean
  **AUROC +0.061 · AUPRC +0.106 · bal.acc +0.065** above the same checkpoints on the ST-disjoint holdout
  (`apps/pa/ST_DISJOINT_VS_RANDOM_HOLDOUT.md`). That gap *is* the lineage signal. Keeping big clones in train and
  in holdout is what "the best model possible for big STs" asks for — but no number from this arm may be reported
  as across-lineage generalisation. Name the holdout whenever one is quoted.
- **ONE ARM ONLY** (David, 2026-12-03: *"MIC."* / *"PRIORITISE ONE MODEL TYPE. Don't try and do everything."*):
  `censored_interval` — the MIC programme's arm B, `--mic-objective censored --mic-cells all` at the default
  sigma. No sigma sweep and no second arm here; `train_pa_mic_models.sh` owns the sweep on its own cohort.
- **The comparator was already trained, so this arm needs no PsA-only counterpart.** `train_pa_mic_models.sh` has
  `BASE=cross_species_psaonly_v2`, i.e. its arms already run on arm 0's splits — the very tables this arm pins to
  — and `psaonly_mic/models/censored_interval/<drug>/results.json` exists for **all ten drugs**. The contrast is
  therefore Acinetobacter-in-train against the same estimator, same holdout, same loss and sigma.
- **It does not draw a holdout, and the two pin flags point at different directories — necessarily.**
  `read_pins` refuses a source whose `split_manifest.json` has no `arguments` block, because it must check the
  source's `n_folds`/`fold`; arm 0's manifest is *derived* (`source`/`rule`/`drugs`), as is the balanced build's
  above it. The draw itself is `cross_species_cabbage_v2/splits_all10` (n_folds 5, fold 0, seed 1, `holdout_sts`
  `paeruginosa:155`, itself pinned from the v1 `paeruginosa/splits`), and its PsA rows are **identical to arm
  0's** — union of each build's ten tables, 9,017 genomes, same `st_key` and same `split` for every one. So
  `--pin-from` and `--assert-same-as` both name `splits_all10`, and the pairing against arm 0 itself is checked
  separately (below).
- **The eligible list is arm 0's union (9,017), not the cohort's (9,044) — a deliberate 0.3 % cut.** All 27 of the
  difference carry labels (213 cells across the ten drugs); left in they would be *drawn*, and the PsA rows would
  stop equalling arm 0's.
- **Numbers of record — the splits.** Built 2026-12-03 from `.../splits/`'s own build log and
  `split_manifest.json`: **9,017 of 9,017 PsA genomes pinned, 0 new in any split** — train 5,625 · validate 1,409
  · holdout 1,758 · `holdout_st` 225 (`paeruginosa:155`) — and Acinetobacter **7,423, all train, 0 validate,
  0 holdout**. `--assert-same-as` passed.
- **The pairing is verified three ways, each through different code.**
  1. `--assert-same-as` at build time, against the draw.
  2. `check-holdout-identical` **PASS on all ten drugs**, read through `load_splits` — the trainer's own reader,
     which keeps only clean 0/1 `ast_label` rows, so it compares what the model sees rather than CSV text. train
     is a superset; validate, holdout and `holdout_st` are equal sets; no label differs on a shared genome.
     ⚠ This is why a *text* comparison against arm 0 cannot be used: arm 0's tables float-format their labels
     (`1.0` where `format_label` writes `1`) and have had ambiguous rows dropped — **nine cells across the ten
     drugs, eight `0.5` and one `0.333…`**, genomes whose AST tests conflict and which `load_splits` discards
     either way.
  3. All ten PsA **interval tables are byte-identical** (md5) to `psaonly_mic/intervals/<drug>_mic_intervals.csv`
     — an independent confirmation, since `mic_intervals` rebuilds the cohort and labels from the split dir.
- **`check-splits` PASS**, through `resolve_split_table`: **16,105 distinct genomes across the ten tables, 0
  without a `.pt`**. Trainer-resolved train (of which *Acinetobacter*) — MEM 10,620 (5,798) · IPM 9,787 (6,113) ·
  CIP 9,690 (5,168) · AMK 9,457 (5,428) · CAZ 9,107 (4,449) · TZP 6,619 (2,736) · FEP 6,651 (3,308) · LVX 6,027
  (3,443) · TOB 5,901 (2,343) · ATM 4,686 (1,203). Holdout %R is arm 0's exactly — AMK 21.5 · FEP 50.1 · CAZ 46.3
  · CIP 63.3 · MEM 42.8 · TOB 35.0 · IPM 61.9 · LVX 55.9 · TZP 54.0 · ATM 44.9.
- **Numbers of record — the interval tables.** `intervals/<drug>_mic_intervals.csv`, merged from two per-species
  builds because `mic_intervals` takes a single `--tests` parquet and the species have different breakpoints.
  **0 conflicts of 39,977** between the interval call and the split-table label. Merged cells — MEM 13,537 · CIP
  12,351 · CAZ 11,941 · IPM 11,910 · AMK 11,740 · TZP 8,903 · FEP 8,673 · TOB 7,990 · LVX 7,618 · ATM 6,766.
  - *Acinetobacter's* breakpoints are already baked into its `ast_tests_called.parquet` as a per-row `r_gt_mg_l`
    (non-null on all 42,881 rows), which `mic_intervals.py` reads **in preference to** `--breakpoints`, so neither
    build passes that flag. Bounds are written shifted by `−log2(r_gt)`, i.e. 0 is each species' *own* R
    breakpoint — which is what makes two species poolable in one table at all.
  - The PsA build is `--species "Pseudomonas aeruginosa"`-restricted; the *Acinetobacter* one is **not**, because
    its cohort is the whole genus (*baumannii* 40,896 tests · *pittii* 871 · *haemolyticus* 300 · a tail).
  - ⚠ **The Acinetobacter half is heavily censored: 33.9 % (MEM) to 72.7 % (CIP)**, with a large bare-R/S
    component (CIP 1,477 of 5,168 cells carry no MIC). That is the regime arm B's censored likelihood exists for,
    but it also means its contribution per cell is weaker than the row counts suggest. Report it beside the
    result; do not read a mechanism into it yet.
- **Scope, settled 2026-12-03.** *Acinetobacter* stays **train-only**, so holdout and validate remain exactly
  PsA's and the comparison stays a pairing — the cost being that **A. baumannii ST2, 4,032 genomes and by far the
  largest lineage in the cohort, is never scored**. A split *Acinetobacter* would measure it and is a different
  arm. "All Pseudomonadales" was **not** widened further: on these ten drugs CABBAGE v2 holds 16,223
  Pseudomonadales genomes of which *P. aeruginosa* 8,418 and *A. baumannii* 7,157 are 97 %; the remaining **648
  across 54 species** (*A. pittii* 155, *Pseudomonas* sp. 123, then 5-30 each) would each need their own published
  breakpoint table.
- **Stage A `42441702` COMPLETED** 00:40:20, exit 0 (GPU ×1, mem 250G, 32 cores, wall 1 h,
  `ampere`/`floto-sl2-gpu`), writing `models/censored_interval/smoke/20261203_133617/ciprofloxacin`. It spent
  ~14 h pending and only ran *after* Stage C had been submitted, on David's explicit instruction
  (2026-12-03: *"PLEASE ENSURE THE ARRAY IS SUBMITTED"*) — so Stage C went out ungated. Recorded as a deviation
  from § 0.2, not a precedent.
- **Stage B is a FAIL on the script's threshold and a PASS on its substance — the threshold is BCE-era.** From
  `42441702`'s loss history: train loss 37.86 (step 1) → min 0.1973 → last 0.4992 (step 200/200), and
  `eval AUROC (validate = train = holdout) 1.000`. The gate asserts `last train loss ≤ 0.1`, which **cannot be
  met by this objective at any quality of fit**: the censored-MIC NLL of an *exact* MIC — a one-dilution-wide
  interval in log2 space — bottoms out at `−log(Φ(1)−Φ(−1)) = 0.3817` at σ = 0.5, while a censored (`≤`/`≥`)
  cell is a half-line whose NLL → 0. A mixed panel therefore floors between ~0.2 and ~0.5, which is what was
  observed. The model memorises 10 genomes perfectly, which is what Stage B actually asks. ⚠ **The threshold
  was NOT changed** — moving a gate to make it pass is David's call, and the binary arms still want 0.1; the
  fix, if taken, is to make it objective-aware.
- **The wall will be 24 h, not 33 h, and that is a risk taken deliberately.** The PsA-only counterpart of this
  exact arm runs at 18 h. This arm has ~2.2× the cells per epoch (**4,686 ATM to 10,620 MEM**, against its
  4,030-4,822), which costs wall *only* if time-to-best is epoch-like rather than step-like — unsettled, since
  early stopping demonstrably counts evaluations (patience 15 × `eval_steps` 250 = a 3,750-step budget with no
  epoch term) while time-to-best plausibly does not. 24 h covers the step-like reading at ~1.7× and is
  **marginally short on meropenem** under the epoch-like one. Taken because 33 h does not get scheduled here (the
  MIC driver records four 35 h asks given start estimates a day out while the same jobs at 12 h started within
  five minutes) and because a TIMEOUT is recoverable: `--resume-from-checkpoint` preserves the early-stopping
  counter. ⚠ Do not rely on that resume — it is one resubmission and another full queue wait.
- **Stage C is array `42460124`, submitted 2026-12-03 and started ~04:44 on 12-04 after ~14 h pending** (10
  tasks, GPU ×1, mem 250G, 32 cores, wall 24 h, `ampere`/`floto-sl2-gpu`; split tables md5-pinned,
  `split_manifest.json ef02851171d57a90e73398b26f062910`). `submit` ran `check-holdout-identical` itself and it
  PASSED on all ten drugs, so the splits were verified even though Stage B was not read first.
- **⛔ SIX OF THE TEN WERE CANCELLED at ~08:45 on 2026-12-04, four left to finish.** David's call, to hold
  fair-share and GPU budget for the integrated-gradients attribution work (another agent's) before the cluster
  closes: *"I'd leave the others off, just to be careful we don't lock ourselves out."* **Still running:**
  ceftazidime (task 2) · ciprofloxacin (3) · meropenem (4) · tobramycin (5), due ~04:45 on 12-05.
  **Cancelled:** amikacin (0) · cefepime (1) · imipenem (6) · levofloxacin (7) · piperacillin-tazobactam (8) ·
  aztreonam (9). All six hold a **resumable** checkpoint at steps 3,000–4,000 — `save_steps = eval_steps = 250`
  (~16 min of compute) and `save_total_limit = 1`. A resume must pass the *same* `--early-stopping-patience`
  and `--early-stopping-threshold` or `_refuse_mismatched_resume` (`finetune_amr.py:551`) hard-fails it rather
  than silently restarting patience at 0. **So this arm will report four drugs, not ten**, unless the six are
  resumed — ~120 GPU-h, affordable on budget, gated on queue time, not hours.
- **Splits are PsA-only on every evaluated partition** — verified off `meropenem_split.csv`: train 5,798
  *acinetobacter* + 4,823 *paeruginosa* · validate 1,203 PsA · holdout 1,507 PsA · holdout_st 207 PsA. So the
  arm asks "does adding *A. baumannii* to **train** improve **PsA** prediction?" and says nothing about
  generalising to an unseen *Acinetobacter* clone — there is no *Acinetobacter* zero-shot ST by construction.
- **~~⚠ The only numbers so far are VALIDATION, mid-training~~ — SUPERSEDED 2026-12-05 by the holdout table below, for the four drugs that finished; kept because the other six have nothing else. Validate does double duty** (it drives early
  stopping *and* σ is re-fitted on it at the selected checkpoint), so treat them as optimistic and as progress
  indicators, **not results**. At ~3.5 h / 10-14 evals, `eval_auroc` read off
  `/rds/user/dca36/hpc-work/logs/pseudo-mic-ft_42460124_<task>.out`: IPM 0.894 · TOB 0.891 (best 0.900) ·
  LVX 0.854 · MEM 0.839 (0.843) · AMK 0.837 · CIP 0.825 · TZP 0.780 (0.788) · FEP 0.753 (0.774) · CAZ 0.739 ·
  **ATM 0.627 (0.650)**. Six of ten had their best at the latest eval, so nothing had converged.
  Aztreonam being the floor was **predicted before submission** — *Acinetobacter* contributes only 1,203 of its
  4,686 train rows and ATM is not used clinically against *A. baumannii*. Consistent with the prediction; the
  holdout settles it.
- **★ HOLDOUT NUMBERS OF RECORD — all four drugs COMPLETE, and adding *Acinetobacter* to train did not
  help.** Array `42460124` tasks 2/3/4/5 all COMPLETED exit 0 (12:38:52 · 11:21:00 · 12:38:09 · 08:40:50),
  every one by **early stopping, not the wall**, so none was cut short. Read from
  `pseudomonadales_random_holdout/models/censored_interval/<drug>/results.json` against
  `psaonly_mic/models/censored_interval/<drug>/results.json`. **The holdout is provably the same draw in both
  arms** — `n_samples` and `prevalence` agree to full printed precision on *both* partitions for all four
  drugs, and `n_validate` is identical; only `n_train` differs, which is the manipulation. Collected to
  `…/censored_interval/holdout_metrics.csv`, whose `all` and `paeruginosa` rows are identical — confirming
  again that every scored genome is PsA.

  | drug | n_train (PsA-only → +Acineto) | random holdout: PsA-only → +Acineto | Δ | ST155 zero-shot: PsA-only → +Acineto | Δ |
  |---|---|---|---:|---|---:|
  | ceftazidime | 4,658 → 9,107 | 0.8421 → 0.8257 | **−0.0164** | 0.6066 → 0.6029 | −0.0037 |
  | ciprofloxacin | 4,522 → 9,690 | 0.8559 → 0.8460 | **−0.0098** | 0.7191 → 0.7584 | **+0.0393** |
  | meropenem | 4,822 → 10,620 | 0.8994 → 0.8913 | **−0.0082** | 0.7934 → 0.7894 | −0.0040 |
  | tobramycin | 3,562 → 5,901 | 0.9321 → 0.9383 | **+0.0062** | 0.9217 → 0.9100 | −0.0116 |
  | **mean** | | | **−0.0070** | | **+0.0050** |

  **Random holdout: worse on 3 of 4, mean −0.70 pp**, range −1.64 to +0.62 pp. AUPRC agrees in sign on the
  same three (−0.0116 · +0.0003 · −0.0052 · +0.0095). **ST155 zero-shot: worse on 3 of 4 as well**; its
  positive mean is carried entirely by ciprofloxacin's +0.0393, and at n = 113–207 one drug's reading is worth
  little alone. **Reading: no benefit, and a small consistent cost on the partition with the statistical power.**
  The per-drug Δ are all at or inside one SE (≈ 0.01 random holdout, ≈ 0.03–0.05 on ST155); what is suggestive
  is the *sign consistency*, not any single number — and three of four sharing a sign has a one-in-four chance
  under pure noise, so it is weak. ⚠ **One seed per arm on one holdout draw.** The pre-registered answer to a
  marginal difference is further seeds, not a wider interval on this one.
- **⚠ The operating point moved more than the ranking did, and in both directions.** Same partition, same
  threshold (P(R) = Φ(μ/σ) > 0.5, i.e. μ above the breakpoint). Ciprofloxacin: +Acineto gives
  sensitivity 0.861 / specificity 0.552 (CM `[[282,229],[123,759]]`) where PsA-only gives 0.793 / 0.722
  (`[[369,142],[183,699]]`) — **87 more genomes called resistant on an essentially unchanged AUROC**, and
  balanced accuracy falls 0.757 → 0.706. Tobramycin moves the *other* way and gains: 0.806 → 0.872 specificity,
  balanced accuracy 0.852 → 0.880. Ceftazidime loses sensitivity (0.767 → 0.699) and meropenem barely moves.
  The re-fitted σ drops in every drug (e.g. TOB 2.403 → 2.095, CAZ 2.159 → 2.031). **Hypothesis, not a finding:**
  pooling a species shifts where the learned μ sits relative to the PsA breakpoint, and the validate re-fit of
  σ rescales rather than recentres — so the direction should track whether the added species' MICs for that
  drug sit mostly above or below its own breakpoint. **Offered for comment; nothing downstream is planned on
  it.** See [[operating-point-is-not-the-model]] and §0.4.
- **⚠ Six drugs are NOT in this arm** — amikacin, cefepime, imipenem, levofloxacin, piperacillin-tazobactam,
  aztreonam, cancelled on 12-04 (David's call, to hold GPU for attribution). `compare` prints them as
  `no results.json`. **So the mean above is over four drugs chosen by which happened to be left running, not by
  any design criterion**, and the four are not a random sample of the ten — they are the four with the lowest
  task indices among the survivors. Treat the mean as a summary of these four, not an estimate for the panel.
- **Budget was never the binding constraint.** `mybalance` 2026-12-04: `FLOTO-SL2-GPU` **751** of 22,700
  GPU-hours available, `FLOTO-SL3-GPU` **3,000** of 9,414. (GPU-**hours** — not core-hours; do not multiply by
  `billing=32`.) Peak RSS was 112 GB (CAZ) and 81 GB (MEM) against `--mem=250G`.
- **Off-loaded before the cluster closes.** All four drugs' `results.json`, `mic_sigma.json`,
  `eval_scores{,_holdout_st,_validate}.npz` and `trainer_state.json`, plus `holdout_metrics.csv` — 25 files,
  2.61 MB — copied to `~/developer/BacPredict_results/pseudomonadales_random_holdout/censored_interval/` on
  David's laptop. ⚠ **The model weights are NOT off-loaded**: 14 checkpoint dirs remain on RDS at ~2.0 GB each
  (`optimizer.pt` 1.34 GB + `model.safetensors` 668 MB). Weights-only for the four finished drugs would be
  ~2.7 GB; the optimizer state matters only to resume the six cancelled drugs, which is not planned.
- **★ THE MIC-SCALE READ-OUT — cross-species made the ATTENUATION WORSE on all four drugs, at unchanged
  correlation.** This is what arm B exists to measure, and it is the opposite of the hoped-for "better
  accuracy at the extremes". Computed 2026-12-05 on the **paired exact cells** of the random holdout (both
  arms scored the identical genomes against identical observed MICs — asserted, not assumed), using
  `mic_agreement`'s own definitions: observed point = interval midpoint `hi − 0.5` in doubling dilutions from
  each genome's own EUCAST R breakpoint, residual = `μ − obs`, **slope = OLS of the PREDICTION on the
  OBSERVATION, so attenuation reads as slope < 1**.

  | drug | n_exact | R² PsA-only → +Acineto | **slope** PsA-only → +Acineto | bias | RMSE | EA |
  |---|---:|---|---|---|---|---|
  | ceftazidime | 1,010 | 0.4152 → 0.4047 | **0.6205 → 0.4263 (−0.194)** | +0.41 → +0.23 | 1.96 → 1.80 | 0.607 → 0.608 |
  | ciprofloxacin | 769 | 0.4373 → 0.4574 | **0.6519 → 0.5179 (−0.134)** | −0.12 → +0.36 | 2.13 → 1.96 | 0.592 → 0.580 |
  | meropenem | 827 | 0.5663 → 0.5590 | **0.7679 → 0.7334 (−0.035)** | −0.56 → −0.08 | 1.89 → 1.78 | 0.628 → 0.670 |
  | tobramycin | 453 | 0.5333 → 0.5006 | **0.6590 → 0.6029 (−0.056)** | +0.76 → +0.45 | 1.93 → 1.87 | 0.603 → 0.614 |
  | **mean** | | 0.4880 → 0.4804 | **0.6748 → 0.5701 (−0.105)** | | 1.98 → 1.85 | 0.607 → 0.618 |

  **Slope falls on 4 of 4. R² is flat (−0.008 mean). RMSE improves on 4 of 4 and essential agreement on 3 of
  4.** That combination *is* shrinkage: pulling predictions toward the centre lowers squared error and raises
  near-miss agreement while destroying the MIC scale — precisely the failure `mic_agreement`'s docstring warns
  a correlation-without-slope report would hide. ⚠ **On ceftazidime the pooled arm's slope (0.4263) is now
  WORSE than the point-imputed MSE baseline `A_mse_point` (0.5279)**, i.e. it gives up more than the censored
  likelihood was introduced to win. Interval coverage (the one figure every cell contributes to) moves 2 up /
  2 down: CAZ −0.041, CIP −0.051, MEM +0.009, TOB +0.014.
- **⚠ R² of the PsA-only arm B is 0.42-0.57 (mean 0.49), NOT ~0.65.** The ≈ 0.65 figure of record is
  **essential agreement** (0.6536 mean over five drugs in the σ sweep, §6 decision 2026-11-29); `pearson_r`
  itself is 0.64-0.75. R² has never been a number of record for this arm. Flagged because the gap between
  "R² ≈ 0.65" and "R² ≈ 0.49" changes what counts as healthy.
- **Where the error lives, by observed MIC band** (full table:
  `~/developer/BacPredict_results/pseudomonadales_random_holdout/mic_scale/mic_extremes.txt`). The pooled
  arm's gain is concentrated **near the breakpoint** and **both tails get worse on most drugs** — consistent
  with the slope drop. Residual (μ − obs; negative = under-calling) in the top band, PsA-only → +Acineto:
  CAZ > +4 (n = 48) −0.35 → −1.52 · TOB > +4 (n = 31) −1.33 → −2.14 · CIP > +4 (n = 133) −1.06 → −1.15 ·
  MEM > +4 (n = 7) −1.83 → −2.17. In the bottom band it over-calls more: MEM ≤ −4 (n = 194) +0.18 → +0.77,
  CIP −4..−2 (n = 81) +1.54 → +2.61. The middle bands (−2..+2) improve on every drug.
- **⛔ CAVEAT THAT BOUNDS ALL OF THE ABOVE: the MIC-scale metrics see only 41-69 % of each holdout, and what
  they cannot see is the extremes.** Censoring classes of the holdout cells — CAZ exact 68.6 % / right 12.8 %
  / bare 14.3 % / left 4.1 %; CIP 55.2 / 23.0 / 13.9 / 7.8; MEM 54.9 / 21.9 / 14.7 / 8.5; TOB 41.5 / 19.4 /
  15.7 / 23.4. **A right-censored cell (≥ X) is a highly resistant isolate with no point MIC**, so the most
  extreme genomes are exactly the ones excluded from R², slope, bias and RMSE; `bare` cells have no MIC at
  all. The extremes question is therefore answered **on the non-censored subset only**, which understates it.
  `interval_coverage` is the only figure that uses every cell.
- **Hypothesis offered, nothing planned on it.** David's reading (2026-12-05): *"Acinetobacter is much more
  resistant than most PsA so the shift in operating points makes sense. Pulled by that."* The bias shifts
  support that **for two of four drugs and reverse for the other two** — CIP +0.48 and MEM +0.48 (pooled arm
  predicts higher MICs, and both call more genomes resistant), but CAZ −0.19 and TOB −0.32 (lower, and both
  call fewer). **The direction of the operating-point shift tracks the direction of the MIC-scale bias shift
  exactly, drug for drug.** So the mechanism is not "*Acinetobacter* is more resistant, so everything shifts
  up"; it would have to be per-drug, tracking where *A. baumannii*'s MIC distribution for that drug sits
  relative to **PsA's** breakpoint after `mic_intervals.py` shifts each species by its own. ⚠ **Untested** —
  the *Acinetobacter* train-row MIC distributions have not been read. That is the obvious next measurement and
  it needs no GPU and no cluster.
- **Verification.** Every figure above was recomputed here from `eval_scores.npz` + the interval tables by a
  fresh script, then cross-checked against `psaonly_mic/models/mic_arm_metrics_sigma_sweep.csv` row
  `B05_sigma050` — which `collect_mic_arms` produced. **All seven metrics match to 4 dp on all three drugs
  present** (R² from its `pearson_r`, slope, bias, RMSE, EA, AA, interval coverage), so the pooled arm's
  numbers come from an identical code path. ⚠ `collect_mic_arms` itself could not be run — it hangs on import
  on the login node (twice, >5 min, under `uv run` and under the venv python directly); not diagnosed.
- **Next — for David to direct.** `collect` and `compare` are RUN and the arm is complete as scoped. The
  measurement that would test the hypothesis above is the *Acinetobacter* train-row MIC distribution per drug
  against PsA's breakpoint; it is cheap and local. **Nothing is planned or started** — §0.4: gather, surface,
  hypothesise, then ask.

**Numbers of record — two resume defects, found before any job started, fixed at `7c366ba`.** Every
cross-species drug needs two to four wall segments, so resume is on the critical path rather than a contingency.
Raised by the §3.6 agent (the counter) and by an adversarial read of transformers 4.57.6 (the crash); both verified
here against the installed package and a real checkpoint before anything was changed.
- **Resume crashed outright on every mean-pool run.** A checkpoint's `config.json` carries Bacformer's own
  `problem_type="binary_classification"`, and the generic `PretrainedConfig` that `Trainer._load_from_checkpoint`
  reads it with accepts only HF's three values. Run against
  `processed/paeruginosa/models/ciprofloxacin/checkpoint-2000/config.json`: `ValueError: The config parameter
  'problem_type' was not understood`. `engine/finetune/checkpoints.py` has carried
  `tolerate_custom_problem_type` since 2026-09-04, measured against this exact failure, and says in its own
  docstring that the AMR trainer wants it — but only `kleb_iso_source` ever imported it. **Every resumed AMR
  fine-tune would have died at its first segment boundary.**
- **The early-stopping patience counter was saved and never read back.** HF writes it into every checkpoint
  (`trainer_state.json` → `stateful_callbacks.EarlyStoppingCallback.attributes.early_stopping_patience_counter`,
  confirmed present in a real one) but `Trainer._load_callback_state` returns immediately unless
  `restore_callback_states_from_checkpoint` is true (`trainer.py:3651`), and `TrainingArguments` defaults it to
  false (`training_args.py:1040`). `finetune_amr` never set it, while its own docstrings claimed the counter was
  restored. `best_metric` does survive, so each resume granted only the saved counter back as extra patience —
  **but at 30 evaluations of half an epoch a 35 h segment holds ~16 evaluations for ciprofloxacin and ~21 for
  meropenem, so neither could ever reach 30 in one segment and both would have trained to the 40-epoch cap**
  (~175 h and ~133 h) against the single-segment baseline's best + 15 epochs.
- **The fix and its guard.** Both changes sit inside `if resume_from_checkpoint`, so a fresh run is byte-identical
  and no queued job needed resubmitting. Turning the flag on makes HF rebuild the callback from the args stored in
  the *checkpoint* (`trainer.py:3666-3668`), not from the invocation, so a resume asking for a different patience
  would be silently given the old one while `results.json` recorded the new; `_refuse_mismatched_resume` refuses
  that and prints the restored counter. Tested against the real checkpoint: a matching resume prints
  `counter 0/15 restored`, and mismatched patience, mismatched threshold, a checkpoint with no
  `trainer_state.json` and a state with no callback entry are each refused.
- ⚠ **The v1 arm's first segments run at `a73d2aa` and its later ones at `7c366ba`**, because moving the queued
  jobs would have cost their reservations on a queue estimating 09:34–16:15 the next day. The non-resume path is
  unchanged between the two commits, so a run split across them is equivalent to one run at `7c366ba`. The v2 arm
  is submitted at `7c366ba` throughout.

**Next.**
1. ✅ Done — all four reach a training loss and the supervisor continues them past the wall from the newest
   **complete** checkpoint (`resume_xspecies.sh`, which picks it through
   `engine.finetune.checkpoints.pick_resume_checkpoint` — a job killed mid-save leaves a directory with a model
   file and no `trainer_state.json`).
2. Per-unit holdout and `holdout_st` metrics for each drug, against §3.6's PsA-only `models/holdout_metrics.csv`
   on the identical PsA genomes — the comparison David asked for ("Lets see if it helps the model learn in PsA
   case"). The script is written and dry-run (`compare_xspecies_vs_psa.py`): paired-bootstrap ΔAUROC on the shared
   PsA genomes — the estimator David accepted for the ESM-C precision check — plus every unit's own AUROC. It
   skips and names runs that have not finished, so a partial sweep still prints.
3. **For David, in the order they bite:**
   - **Epochs or steps?** The PsA-only comparator peaked at 1,250–2,000 steps / epoch 6–8. Matched *epochs* costs
     ciprofloxacin ~5× the current budget; matched *steps* it has already passed. This sets everything below.
   - **`MAX_EPOCHS` 40 or 15.** At 40 the LR never anneals within a feasible budget for ciprofloxacin (~70 % of
     peak when the segments run out); at 15 it anneals, and 15 is what David named. A resume can shorten the
     schedule later — the LR drops to the new position and then decays — so this stays open rather than being
     lost, but `_refuse_mismatched_resume` checks patience and threshold, **not** `max_steps`, so a shortened
     resume would be accepted silently and must be deliberate.
   - The per-unit ST fractions above the 5 % cap; whether `validate` should stay pooled or be PsA-only; and the
     remaining six drugs.

**Caveats.**
- **`validate` is pooled across units** — the builder assigns fold 0 per unit and the table is their concatenation,
  so early stopping tracks a size-weighted average and a small unit can be past its best unseen. This is the code's
  behaviour, not a choice; §3.6 lists the PsA-only alternative as open for David.
- The four drugs are David's choice of "ones that aren't training very well" with data at genus level; the other six
  are untouched.
- Nothing here changes §3.6's or §3.7's own artifacts; this arm reads them and writes only under
  `processed/cross_species_{v1,cabbage_v2}/`.
- ⚠ **§3.6's *Status* paragraph still ends "Splits and training are not started", which is no longer true** —
  `processed/paeruginosa/splits/` holds ten `<drug>_split.csv` and `models/` holds ten trained runs plus
  `holdout_metrics.csv` (written 2026-11-22 at `f595f0d`), and §3.6's own numbers sections and this file's header
  both already cite them. The one stale sentence is the only thing that disagrees. **Left for the §3.6 agent to
  correct** rather than edited from here, since that layer is theirs and the rest of it is current. Flagged
  because this arm's entire comparison rests on that artifact.

**Owns.** `$AMR/processed/cross_species_v1/`, `$AMR/processed/cross_species_cabbage_v2/`, and the `MAX_STEPS` knob
in `engine/finetune/scripts/finetune_amr_array.sh`.

### Scoping, 2026-11-26 — what a wider phylogenetic level would add, balanced to PsA

**Numbers of record.** Measured 2026-11-26 from `cabbage_v2_20261121/phenotype.parquet` (md5 `98a46302…`, the
same input §3.7 labelled) through the **unchanged** `engine/ast_labels` rule, then thinned to PsA's own %R per
drug by the decision above. Artifacts: `$AMR/processed/ebi_amr_portal/scoping_wider_phylogeny_20261126/`
(job `42003829`), snapshotted in the repo with the method and the full per-species tables at
[`src/bacpredict/docs/ast_wider_phylogeny/`](src/bacpredict/docs/ast_wider_phylogeny/README.md).
**Harness check: restricted to the 21 genera the Enterobacterales build uses, this run gives 493,801 clean
labels — exactly `enterobacterales_cabbage_v2/label_counts.csv`, difference 0.**

Each tier is what that widening **adds**. Moraxellaceae sits inside Pseudomonadales, so *Acinetobacter* enters
at PsA's **own order**, not at class. `today` is what the pipeline labels as it stands; `ceiling` is what it
would label if the breakpoint table were extended to the added taxa, with the source's own call standing in for
the MIC-derived one — **an estimate, not a count**.

| tier | species | genomes | labels today → ceiling | balanced today → ceiling | balanced per genome |
|---|--:|--:|--:|--:|--:|
| *P. aeruginosa* (reference, never thinned) | 1 | 8,151 | 52,990 → 53,125 | 52,990 → 53,125 | 6.52 |
| family: Enterobacteriaceae — **the arm now training** | 73 | 116,938 | 483,274 → 485,943 | **265,537 → 266,153** | 2.28 |
| genus: other *Pseudomonas* | 19 | 126 | 967 | 214 | 1.70 |
| **order**: rest of Enterobacterales + Moraxellaceae | 47 | 4,070 → 6,024 | 22,373 → 34,578 | **9,329 → 16,415** | 2.72 |
| class: rest of Gammaproteobacteria | 18 | 239 → 499 | 288 → 1,121 | 38 → 192 | 0.38 |
| phylum: rest of Pseudomonadota | 17 | 4,495 → 21,306 | 5,212 → 22,360 | **2,845 → 15,106** | 0.71 |
| domain: all other bacteria | 77 | 19,546 → 46,230 | 28,908 → 74,251 | **12,686 → 29,380** | 0.64 |
| *domain, excluding* M. tuberculosis | 76 | 24,828 | — | *6,883 → 12,866* | 0.52 |

- **Everything wider than the family, excluding *M. tuberculosis*, is +17 % of the family arm's balanced labels
  at the ceiling and +7 % as the pipeline stands.** Per drug at the ceiling: ciprofloxacin **+46 %**, imipenem
  +30 %, levofloxacin +17 %, meropenem +10 %, amikacin +9 %, tobramycin +8 %, cefepime +5 %, ceftazidime +5 %,
  piperacillin-tazobactam +4 %, aztreonam +2 %.
- **Four species carry 86 % of the gain above the family level:** *A. baumannii* (order; the only species added
  anywhere tested on all ten drugs at scale — 4,096 genomes, balanced 3,757 → 10,645), *N. gonorrhoeae* (phylum;
  20,305 genomes, ciprofloxacin only, balanced 2,743 → 14,872), *M. tuberculosis* (domain; 21,402 genomes, AMK
  and LVX, balanced 5,803 → 16,514) and *S. aureus* (domain; 7,954 genomes, CIP and LVX, balanced 4,781 → 6,058).
- **The order tier is the only widening that holds the family arm's label density** (2.72 balanced labels per
  genome against 2.28). Class, phylum and domain run at 0.38–0.71 — many genomes, one or two drugs each.

**Decision of record, 2026-11-26 (David).** The order-level addition makes sense and will be run. Phylum and
domain are **"a wild idea" worth trying anyway** — a lift where AMR mechanisms are not expected to be shared
would be a genuine surprise, and Bacformer training across species is itself untested, so it is worth running
and comparing against the family arm. Training cost is not the gate ("in the scheme of our total lab costs,
trivial"). **None of it starts until the family-level arm lands**, because the data gain is incremental rather
than transformative — the order tier adds 3–6 % of the family cohort's genomes (imipenem, +30 %, the exception)
and phylum and domain together at most ~50 % on one drug.

**Three questions come first, in David's order:**
1. **MIC as a second head, after the binary model.** The difficulty in PsA is the grey band where intermediate
   flips to resistant; predicting the actual MIC on the same genomes is more gradiented data and a harder
   question. ⚠ The MICs are **interval-censored** (`mic_sign` carries ≤ and ≥), so this is a censored or ordinal
   model, **not** least-squares regression. ✅ **Agreed and built, 2026-11-26** (*MIC rather than R/S*, end of
   this section).
2. **Training on MIC only, not on the binary label at all.** ✅ That is what arms A and B do: their loss never
   sees the R/S call, which is used only to score them.
3. **Thinning the balanced cohort further**, to trim phylogenetically near-identical genomes.

**Caveats.**
- **These are labels, not a cohort.** Nothing here has been fetched, assembled, QC'd, annotated or embedded.
  §3.6 lost ~6 % of labelled PsA genomes to QC; species with no AllTheBacteria coverage would attrite harder.
- **Reaching the `ceiling` is a statistical-method decision.** EUCAST has no row for several added taxon × drug
  pairs — *Acinetobacter* has none for ceftazidime, cefepime, aztreonam or piperacillin-tazobactam — so those
  labels would rest on the source's (largely CLSI) call while the rest of the cohort is re-derived against
  EUCAST v15. Two estimators in one cohort, to be agreed, not assumed.
- **The species unit of this arm is the MLST scheme, not the taxon.** `abaumannii`, `ngonorrhoeae`,
  `campylobacter` and `saureus` schemes exist in `mlst`; a species with no scheme can only join a residual unit,
  whose per-unit number is not reportable as a species result.
- **Balancing is applied per species over the whole set here, not per split.** Splits are random within a unit
  so the totals agree to rounding, but `holdout_st` is an ST-based group with its own prevalence, so a per-split
  build will not reproduce these counts exactly.
- *M. tuberculosis* is most of the amikacin and levofloxacin gain and is **a different resistance biology**
  (*rrs*/*eis*, *gyrA*, critical concentrations rather than clinical breakpoints), already trained in §3.3.
- The PsA row here is portal-only (53,125 labels); §3.7's 64,281 includes the AMR-GNN supplement. The balancing
  target rates are the decision of record's, which do.

**Owns.** `$AMR/processed/ebi_amr_portal/scoping_wider_phylogeny_20261126/` and
`src/bacpredict/docs/ast_wider_phylogeny/`.

**Numbers of record — the PsA-only arm on v2 data is complete, all ten drugs.** Read from
`$AMR/processed/cross_species_psaonly_v2/models/<drug>/results.json` (`holdouts.holdout`,
`holdouts.holdout_st`); split tables `.../cross_species_psaonly_v2/splits/<drug>_split.csv`. This is the
single-species comparator rebuilt on v2's larger PsA cohort — the rung between §3.6's baseline and the
balanced cross-species arm, and the control that says how much of any cross-species gain is simply more data.

| drug | n | prev | AUROC | AUPRC | sens | spec | bal acc | `holdout_st` AUROC (n) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| tobramycin | 1,092 | 0.350 | 0.9406 | 0.9148 | 0.835 | 0.948 | 0.891 | 0.9116 (113) |
| imipenem | 1,122 | 0.619 | 0.9152 | 0.9427 | 0.875 | 0.862 | 0.868 | 0.8721 (106) |
| amikacin | 1,200 | 0.215 | 0.8946 | 0.7895 | 0.601 | 0.963 | 0.782 | 0.6792 (117) |
| levofloxacin | 789 | 0.559 | 0.8860 | 0.9162 | 0.846 | 0.756 | 0.801 | 0.8305 (172) |
| meropenem | 1,507 | 0.428 | 0.8809 | 0.8528 | 0.780 | 0.809 | 0.794 | 0.7778 (207) |
| ciprofloxacin | 1,393 | 0.633 | 0.8659 | 0.9259 | 0.861 | 0.624 | 0.742 | 0.8316 (123) |
| piperacillin-tazobactam | 1,199 | 0.540 | 0.8601 | 0.8854 | 0.728 | 0.844 | 0.786 | 0.5559 (106) |
| ceftazidime | 1,472 | 0.463 | 0.8268 | 0.8101 | 0.779 | 0.733 | 0.756 | 0.7031 (205) |
| cefepime | 1,019 | 0.501 | 0.8204 | 0.8283 | 0.716 | 0.762 | 0.739 | 0.7055 (182) |
| aztreonam | 1,097 | 0.449 | 0.7552 | 0.7572 | 0.663 | 0.715 | 0.689 | 0.6236 (99) |

**Mean holdout AUROC 0.8646**, range 0.7552–0.9406. All ten used `EVAL_STEPS = steps/epoch ÷ 2` with
`PATIENCE = 30` as this section's stopping rule prescribes, and **all ten early-stopped**, reaching epoch
19.96–23.50; none hit the 40-epoch cap and none was cut by a wall. So this arm's numbers are converged
figures, not snapshots.

**Numbers of record — v1 → v2 PsA-only, paired on the genomes both arms held out.** Both arms'
`eval_scores.npz` intersected on `sample_ids` (v1 `$AMR/processed/paeruginosa/models/<drug>/`). The v2 tables
were built `--pin-from` the v1 ones, so v1's holdout ⊆ v2's holdout and **no v1 holdout genome moved into v2
training** — the comparison is paired on identical genomes with identical labels (asserted row-wise).

| drug | shared n | v1 | v2 | Δ |
|---|--:|--:|--:|--:|
| piperacillin-tazobactam | 386 | 0.7529 | 0.8339 | +0.0810 |
| amikacin | 464 | 0.7900 | 0.8588 | +0.0688 |
| cefepime | 229 | 0.7138 | 0.7672 | +0.0534 |
| ciprofloxacin | 619 | 0.8173 | 0.8564 | +0.0392 |
| levofloxacin | 292 | 0.8227 | 0.8462 | +0.0235 |
| ceftazidime | 543 | 0.7484 | 0.7692 | +0.0208 |
| tobramycin | 507 | 0.9325 | 0.9437 | +0.0112 |
| imipenem | 410 | 0.8845 | 0.8910 | +0.0065 |
| meropenem | 527 | 0.8098 | 0.8153 | +0.0056 |
| aztreonam | 357 | 0.7456 | 0.7113 | −0.0343 |

**Mean +0.0276, nine of ten positive**, and the gain is largest where v1 was weakest (pip-tazo, amikacin,
cefepime) and ~zero where v1 was already strong (tobramycin, imipenem, meropenem). The four drugs this
section's v1 cross-species arm also ran are directly comparable: amikacin +0.069, ciprofloxacin +0.039,
ceftazidime +0.021, meropenem +0.006 from data scale alone.

**⛔ The headline v1-vs-v2 difference overstates this by ~2.7×, and the same trap applies to every later
rung.** v2 scores **0.8860** on its full 789-genome levofloxacin holdout but **0.8462** on the 292 genomes v1
also held out: the genomes v2 *added* to its holdout are easier. Naive 0.8860 − 0.8227 = +0.063 against the
honest paired +0.024. **Compare arms only on shared genomes.**

**⛔ Numbers of record — more PsA data did NOT improve held-out-lineage generalisation.** The held-out ST is
`paeruginosa:155` in the v1 baseline, the v2 PsA-only arm and the balanced arm alike, and **v1's ST holdout is
a perfect subset of v2's** (0 genomes in v1 not in v2), so this is like-for-like on identical genomes
(`eval_scores_holdout_st.npz`, both arms).

| drug | n (R / S) | v1 | v2 | Δ |
|---|--:|--:|--:|--:|
| levofloxacin | 54 (42 / 12) | 0.6865 | 0.9008 | +0.2143 |
| ciprofloxacin | 78 (56 / 22) | 0.6615 | 0.8182 | +0.1567 |
| amikacin | 75 (7 / 68) | 0.5924 | 0.7416 | +0.1492 |
| imipenem | 69 (48 / 21) | 0.7649 | 0.8710 | +0.1062 |
| meropenem | 75 (20 / 55) | 0.6673 | 0.7382 | +0.0709 |
| tobramycin | 75 (26 / 49) | 0.9819 | 0.9545 | −0.0275 |
| ceftazidime | 77 (33 / 44) | 0.6856 | 0.6391 | −0.0465 |
| cefepime | 47 (25 / 22) | 0.6664 | 0.6055 | −0.0609 |
| aztreonam | 66 (21 / 45) | 0.6899 | 0.5894 | −0.1005 |
| piperacillin-tazobactam | 66 (36 / 30) | 0.6796 | 0.5282 | −0.1514 |

**Five of ten positive.** The unweighted mean (+0.0310) is carried by the two drugs with the smallest minority
classes. Pooling all ten drugs' scores (n = 682; 314 R, 368 S) gives **0.8164 → 0.8049, Δ −0.0115** (95 % CI
−0.0416 to +0.0181), and weighting each drug by its minority-class count gives **≈ +0.002**. So the within-
distribution gain above does **not** transfer to an unseen lineage. ⚠ Per-drug minority classes are 7–33
genomes, so each row is imprecise and the swings are large in both directions; treat any single-drug ST155
movement as a lead, not a result. This is the cell the balanced cross-species arm is most interesting for,
since it adds *breadth* (other species) where v2 added only *density* (more PsA).

**⚠ `best_model_checkpoint` and the early-stopping counter disagree by design — do not read a run as
truncated.** HF updates `best_model_checkpoint` on **any** improvement but resets
`early_stopping_patience_counter` only on one exceeding `early_stopping_threshold` (0.005). "Evaluations since
the best checkpoint" therefore **undercounts** the real counter whenever the best was reached by a
sub-threshold improvement. Three of the ten v2 runs looked short by that measure (cefepime 28, pip-tazo 27,
ceftazidime 19 of 30) and all three in fact stopped at exactly 30 when the counter is replayed from
`log_history`. The same explains the two §3.6 baselines (amikacin, tobramycin) previously recorded as having
stopped for an unknown reason. **Replay the counter before concluding anything about training length.**

**⚠ v1 and v2 differ in evaluation cadence.** The v1 baseline evaluated every ~2.1 epochs at patience 15; the v2
arm evaluates every 0.5 epochs at patience 30. v2 therefore picks its best checkpoint off a four-times finer
grid — a small bias in v2's favour in the paired comparison above. Every other hyperparameter is identical, and
v1 reached epoch 23.5–40, so it was not undertrained. (Carried 2026-11-29 from a local-only `docs(state)`
commit of 2026-11-26 that recorded the same arms; all its other facts were already here.)

**In flight — the balanced cross-species arm, ten drugs.** `$AMR/processed/cross_species_cabbage_v2_balanced/models/`,
36 h walls under the resume supervisor with `MAX_SEGMENTS=6`. At 2026-11-26 ~19:00 UTC all ten were at epoch
3.0–10.5 of the 40-epoch schedule and **every one was 0–2 evaluations past its best**, i.e. still improving;
none will reach `max_steps` inside a segment. Budget at ~4 s/step: ~780 GPU-h (~£430) if they stop near epoch
25, ~1,160 GPU-h (~£640) if they run the full 40; ciprofloxacin is the long pole at ~4 further segments.
⚠ **Its `.err` `eval_auroc` is mixed-species** (0.92–0.96) and is **not** comparable to the 0.86 mean above —
only the `by_species` block of its holdout report, or a PsA-restricted re-score, is. A probe job scores its
current best checkpoints on the PsA rows alone (`load_splits(..., species="paeruginosa")` over the balanced
split table, whose PsA rows are byte-identical to the v2 PsA-only arm's) into
`.../cross_species_cabbage_v2_balanced/psa_probe/psa_scores.json`. The matched-epoch PsA-only validation
baseline it will be read against is already computed from the v2 arm's `trainer_state.json` `log_history`.

---

### MIC rather than R/S — the censored-regression arms (PsA-only, built 2026-11-26)

**The question.** A binary AST label is a continuous measurement cut at one threshold. Cox's 1957 grouping
result puts the information a dichotomised Gaussian keeps at 2/π ≈ 64 %, against ~97–98 % for ~10 ordered
bins, so the MIC carries more about each genome than the call derived from it. Whether a model *trained* on
the MIC is better **at the call** is a separate, empirical question — this arm asks it.

**⚠ The axis is censoring, not continuity.** Maciek's earlier MIC run on Bacformer produced a regression
value, i.e. least squares on a point MIC. But a reported MIC is an interval: `≤ 2` means "at or below 2",
`> 8` means "above 8", and even a bare `= 4` means "growth at 2, none at 4" — the assay reads a doubling
ladder, so an exact MIC is itself one dilution wide. 18.7–45.4 % of PsA tests per drug carry `≤` or `≥`
(`processed/paeruginosa_cabbage_v2/ast_tests_called.parquet`). Replacing those bounds with points is the
estimator change under test, not the switch from binary to continuous.

**⛔ Decision of record, 2026-11-26 (David).** Four arms, five drugs, one seed. Every arm reads the **same**
`cross_species_psaonly_v2/splits/<drug>_split.csv`, so no genome changes split and the holdouts are nested.

| arm | objective | cells | where |
|---|---|---|---|
| 0 | binary cross-entropy | every cell | **already trained** — `cross_species_psaonly_v2/models/<drug>` |
| 0′ | binary cross-entropy | MIC-bearing only | `psaonly_mic/models/bce_mic_cells/<drug>` |
| A | least squares on a hand-imputed point | MIC-bearing only | `psaonly_mic/models/mse_imputed_point/<drug>` |
| B | interval-censored Gaussian on log₂ MIC | every cell | `psaonly_mic/models/censored_interval/<drug>` |

- **Arm 0 is not re-run** — same trainer, same tables, same seed; re-running would only add noise.
- **Arm 0′ exists because the cohort change is confounded with the loss change.** Restricting to MIC-bearing
  cells moves the resistant share by −1.6 to +2.7 points (table below). Without 0′, a difference between
  arm 0 and arms A/B could be either.
- **Arm A is David's long-standing hand rule** (`≥X`→X, `>X`→one dilution up, mirrored below), kept as the
  comparator censoring is tested against.
- **σ is FIXED at 0.5 dilutions during training** (David, 2026-11-28) **and re-fitted once, on *validate*, at
  the selected checkpoint.** 0.5 is the **between-laboratory** reproducibility of the MIC measurements this
  cohort is built from — the published 0.39–0.43 figures are within-lab, and `mic_intervals` pools five
  sources. A multicentre PsA study gives EA 83.3 % across sites → σ = 0.512, and *AAC* 2021 reports
  interlaboratory differences up to ~0.65 log₂ → σ 0.46–0.58. **0.4 runs as its own arm**
  (`censored_interval_sigma04`) rather than being argued about; `--mic-sigma` makes the scale a run parameter.
  Full derivation and the to-verify caveat: §6 and `engine/finetune/censored_mic_loss`.
- **Five drugs, one seed** (David): seed-to-seed differences are small next to the effect sought. Chosen where
  v1→v2 PsA-only AUROC was moderate/poor → moderate/good, so there is room to move: amikacin (0.790→0.895),
  cefepime (0.714→0.820), ceftazidime (0.748→0.827), ciprofloxacin (0.817→0.866), meropenem (0.810→0.881).
  Excluded: tobramycin (0.933→0.941, David's instruction) and imipenem (0.884→0.915), both already strong.
- **Essential agreement (±1 dilution, ISO 20776-2) is reported, never optimised.** It is the assay's own
  reproducibility ceiling, not a lowered bar; absolute agreement and the R/S call are the headline.

**The interval table** (agreed with David; `engine/ast_labels/mic_intervals`). Bounds are log₂ mg/L, shifted
so 0 is the EUCAST R breakpoint; intervals are half-open `(lo, hi]`, matching "resistant iff MIC > R".

| reported | latent interval | imputed point (arm A only) |
|---|---|---|
| `= X` | (next doubling below X, X] | X |
| `> X` | (X, ∞) | 2X |
| `≥ X` | (next doubling below X, ∞) | X |
| `≤ X` | (−∞, X] | X |
| `< X` | (−∞, X] | X/2 |
| bare R / bare S | (R, ∞) / (−∞, R] | none |

A value within 0.1 in log₂ of a power of two **is** that power of two: the stores hold `16.001` and `4.001`,
and unsnapped `log₂(16.001) = 4.00009` puts an amikacin test on the resistant side of its own R = 16
breakpoint. Off-ladder values (0.19, 0.094, 640 …) keep their real log₂ and take `(floor, ceil]`. The tests of
a cell are **intersected**, which is also what deduplicates the two ingests of one assay (99 % of PsA repeat
cells are one `amr_gnn_nguyen2026` row and one `cabbage_v2` row of the same measurement); an empty
intersection takes the hull and is flagged.

**Numbers of record — the interval tables**, read from
`$AMR/processed/psaonly_mic/intervals/mic_interval_summary.csv` (built 2026-11-26 at `5d2d7d2`):

| drug | cells | exact | left-cens. | right-cens. | bare call | MIC cells | % censored of MIC | % R |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| amikacin | 6,313 | 2,994 | 1,405 | 597 | 1,309 | 5,004 | 40.2 | 21.5 |
| cefepime | 5,365 | 3,503 | 240 | 974 | 646 | 4,719 | 25.8 | 48.7 |
| ceftazidime | 7,492 | 5,116 | 252 | 1,049 | 1,072 | 6,420 | 20.3 | 47.5 |
| ciprofloxacin | 7,183 | 3,877 | 616 | 1,671 | 1,010 | 6,173 | 37.2 | 62.2 |
| meropenem | 7,739 | 4,320 | 579 | 1,716 | 1,116 | 6,623 | 34.8 | 43.2 |

**The correctness gate passed: 1 conflict in 34,093 cells.** The interval's own call (R iff `lo ≥ 0`, S iff
`hi ≤ 0`) agrees with the split table's EUCAST label for all but one amikacin cell, which is dropped from every
MIC arm and written to `intervals/mic_interval_conflicts.csv`. Two ciprofloxacin cells needed the hull. The
module never redefines a label: `engine.splits` stays the one authority.

**Numbers of record — what each arm trains on**, from `train_pa_mic_models.sh check-intervals` against
`cross_species_psaonly_v2/splits` + `psaonly_mic/intervals` (2026-11-26). Every genome has its `.pt`.

| drug | arm 0 train / holdout (% R) | arms 0′ & A train / holdout (% R) | arm B train / holdout (% R) |
|---|---|---|---|
| amikacin | 4,030 / 1,200 (21.5) | 3,200 / 940 (23.5) | 4,030 / 1,200 (21.5) |
| cefepime | 3,343 / 1,019 (50.1) | 2,928 / 907 (50.1) | 3,343 / 1,019 (50.1) |
| ceftazidime | 4,658 / 1,472 (46.3) | 3,987 / 1,261 (48.5) | 4,658 / 1,472 (46.3) |
| ciprofloxacin | 4,522 / 1,393 (63.3) | 3,890 / 1,199 (66.0) | 4,522 / 1,393 (63.3) |
| meropenem | 4,822 / 1,507 (42.8) | 4,119 / 1,286 (41.2) | 4,822 / 1,507 (42.8) |

Arm B equals arm 0 everywhere but amikacin's validate split, which loses the one conflicting cell.

**Numbers of record — what the train split is actually made of** (2026-11-28), by joining
`psaonly_mic/intervals/<drug>_mic_intervals.csv` to `cross_species_psaonly_v2/splits/<drug>_split.csv` and
counting the `censor` column over `split == "train"`. This is the table that says what each arm is really
working with, and it is a publishable result in its own right.

| drug | train cells | exact | left-cens. | right-cens. | bare call | % exact | % censored | % bare |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| amikacin | 4,030 | 1,916 | 885 | 392 | 837 | 47.5 | 31.7 | 20.8 |
| cefepime | 3,343 | 2,156 | 142 | 628 | 417 | 64.5 | 23.0 | 12.5 |
| ceftazidime | 4,658 | 3,151 | 148 | 687 | 672 | 67.6 | 17.9 | 14.4 |
| ciprofloxacin | 4,522 | 2,432 | 402 | 1,050 | 638 | 53.8 | 32.1 | 14.1 |
| meropenem | 4,822 | 2,676 | 348 | 1,088 | 710 | 55.5 | 29.8 | 14.7 |
| **all five** | **21,375** | **12,331** | 1,925 | 3,845 | **3,274** | **57.7** | **27.0** | **15.3** |

Three consequences, and together they are the case for the censored arm rather than a description of it:

- **Arm B trains on 21,375 cells against arms 0′/A's 18,124 — `+17.9 %`.** (Corrected 2026-11-28 from a pre-run 18,101/`+18.1 %`: summing `split.n_train` across the five `results.json` of `psaonly_mic/models/mse_imputed_point` gives 3,200 + 2,928 + 3,987 + 3,890 + 4,119 = **18,124**. Over all four splits it is **34,092 vs 28,939, `+17.8 %`**, and the share arms 0′/A must discard runs **4.3 % (cefepime) to 20.7 % (amikacin)** of the cells available for that drug.)** A bare R/S call is an open interval
  to a censored likelihood and nothing at all to a point model.
- **31.9 % of arm A's own cells are bounds it must invent a point for.** Nearly a third of the point model's
  training data is not a point.
- **Only 57.7 % of cells are genuinely exact.** A method that handles the other 42.3 % honestly is not making
  a marginal correction.

**⚠ Why the read-out is not AUROC alone.** On known-truth simulation driven through the shipped interval
builder and losses (`tests/engine/finetune/test_mic_estimator_recovery.py`; truth σ = 1.5 dilutions, two label
sources with different tested ranges, 25 % bare calls), regressing each fit's μ on the true latent mean gives:

| arm | slope vs truth | AUROC | balanced accuracy | ECE | fitted σ |
|---|--:|--:|--:|--:|--:|
| 0 BCE all cells | — (logit scale) | 0.9234 | 0.8431 | 0.0457 | — |
| 0′ BCE MIC cells | — | 0.9204 | 0.8473 | 0.0515 | — |
| **A MSE imputed** | **0.584** | **0.9250** | **0.7207** | **0.2105** | 2.16 |
| **B censored all** | **0.989** | **0.9301** | **0.8490** | **0.0364** | **1.535** |
| oracle (true μ) | 1.000 | 0.9377 | 0.8620 | 0.0276 | 1.500 |

(n = 2,000, 6 signal + 60 noise features, mean of 3 seeds; the same pattern holds at n = 800 and n = 6,000.)
**Point imputation recovers barely half the latent MIC scale and its AUROC is within 0.005 of the censored
fit's** — ranking survives a monotone distortion. What it costs shows up only in the call (balanced accuracy
−0.13) and the calibration (ECE ×5.8). So every arm is reported on: AUROC and AUPRC; the R/S call (balanced
accuracy, sensitivity, specificity); calibration (Brier, ECE, and for the MIC arms ECE at the *training* σ as
well, so the size of the temperature correction is visible); and for the MIC arms the censored NLL, interval
coverage, and absolute and essential agreement. `apps/pa/collect_mic_arms` reports each arm **twice** — on its
own holdout and on the **intersection every arm scored**, because the holdouts are nested and a difference
computed on two different sets is not a difference between arms.

**Status (2026-11-28, evening).** Arms 0′, A and **B complete at both σ = 0.5 and σ = 0.4, all five drugs**
(`sacct -j 42104907,42104908`: every task `COMPLETED`, 8:24–11:51). **Three further arms are queued**
(David, 2026-11-28): `censored_interval` σ = 0.5 over the **five remaining drugs** — tobramycin, imipenem,
levofloxacin, piperacillin-tazobactam, aztreonam, taking the experiment to all ten (`42143179`);
`censored_interval_sigma06` σ = 0.6 over the original five, a third point on the σ scale (`42143180`); and
**arm C `censored_mic_cells`** — arm B's loss at σ = 0.5 on **arm A's cells** — behind a Stage A smoke
(`42143181`), because `censored` + `mic_only` is a combination never run. Interval tables for the five new
drugs built 2026-11-28, 0 conflicts of 27,360; they are far more censored than the original five
(tobramycin **49.8 %** one-sided, levofloxacin 43.7 %), so arm B has more to gain there, not less. **The σ freeze held**:
every `results.json` carries `run.mic_sigma_lr = 0.0` and `mic.sigma_train` exactly 0.5 or 0.4, against the
void run's 2.5×10⁵. Arm B **ran** at `57f3082` with σ
fixed. **Two σ arms** (David, 2026-11-28), identical but for the scale and from one SHA: `censored_interval`
at σ = 0.5 (array **42104907**) and `censored_interval_sigma04` at σ = 0.4 (array **42104908**), both 18 h.
Stage A and Stage B passed (42096807). ⚠ The wall was raised from
12 h before arm B started: arms 0'/A ran 7:38–11:35 at 4.7–5.1 s/step, so the slowest was 25 minutes inside a
12 h wall, and arm B trains on 14–26 % more cells per epoch (it keeps the bare calls), projecting ~13.1 h on
ceftazidime and meropenem. There is no wall-aware stop, so a timeout writes no `results.json`. Arm 0 was never re-run.

**Numbers of record — the trained arms' holdout metrics**, each read from its own
`$AMR/processed/.../<drug>/results.json` (2026-11-27). ⚠ **Arm 0's holdout is a different, larger set**
(it keeps the cells with no MIC), so its column is *not* a like-for-like comparison — that is precisely why
arm 0′ exists. `apps/pa/collect_mic_arms` is the thing that reports every arm on the intersection all of them
scored; **until it has run over arm B, no arm-vs-arm claim should be made from this table.**

| drug | n held out (0 / 0′,A) | arm 0 AUROC | arm 0′ AUROC | arm A AUROC | arm 0′ bal.acc | arm A bal.acc |
|---|--:|--:|--:|--:|--:|--:|
| amikacin | 1,200 / 940 | 0.8946 | 0.8865 | 0.8844 | 0.8133 | 0.8057 |
| cefepime | 1,019 / 907 | 0.8204 | 0.7965 | 0.7870 | 0.7101 | 0.7055 |
| ceftazidime | 1,472 / 1,261 | 0.8268 | 0.8172 | 0.8254 | 0.7434 | 0.7093 |
| ciprofloxacin | 1,393 / 1,199 | 0.8659 | 0.8237 | 0.8304 | 0.7379 | 0.6284 |
| meropenem | 1,507 / 1,286 | 0.8809 | 0.8609 | 0.8785 | 0.7836 | 0.7954 |

AUPRC, read the same way: arm 0′ 0.7741 / 0.8137 / 0.8207 / 0.9094 / 0.8281 and arm A 0.7594 / 0.7882 /
0.8291 / 0.9108 / 0.8228, in the row order above.

**Numbers of record — the paired comparison, on the subset every arm scored** (2026-11-28, from
`psaonly_mic/models/mic_arm_metrics_3arms.csv` via `apps/pa/collect_mic_arms`). ⛔ **This is the table to read,
not the per-arm holdouts above** — those are different cohorts. Arm 0 loses 0.6–1.8 points when restricted to
the MIC-bearing cells, so most of its apparent edge was cohort, not model.

| drug | n | arm 0 | arm 0′ | arm A | arm A − 0′ | arm A slope | arm A r |
|---|--:|--:|--:|--:|--:|--:|--:|
| amikacin | 940 | 0.8889 | 0.8865 | 0.8844 | −0.0021 | 0.3625 | 0.4749 |
| cefepime | 907 | 0.8020 | 0.7965 | 0.7870 | −0.0095 | 0.2759 | 0.4802 |
| ceftazidime | 1,261 | 0.8152 | 0.8172 | 0.8254 | +0.0082 | 0.5279 | 0.6264 |
| ciprofloxacin | 1,199 | 0.8542 | 0.8237 | 0.8304 | +0.0067 | 0.4541 | 0.6377 |
| meropenem | 1,286 | 0.8648 | 0.8609 | 0.8785 | +0.0176 | 0.7470 | 0.7543 |
| **mean** | | | | | **+0.0042** | **0.4735** | **0.5947** |

- **The extra cells buy arm 0 about +0.8 pp over arm 0′ on average** (+0.0024/+0.0055/−0.0020/+0.0305/+0.0039),
  and **+0.25 pp excluding ciprofloxacin**, which supplies almost all of it. This is the honest size of
  mechanism 1 *for a binary loss*; arm B gets the same cells in a loss that can use them.
- **Arm A beats arm 0′ by +0.4 pp on average, 3 drugs of 5.** Mixed, as expected.
- **Arm A's MIC-scale slope is 0.28–0.75 (mean 0.47)** — the attenuation the simulation predicted (0.584),
  now measured on real data. **This is the number arm B has to beat.**

**Numbers of record — ARM B, on the subset every arm scored** (2026-11-28, from
`psaonly_mic/models/mic_arm_metrics_5arms.csv`, written by `apps/pa/collect_mic_arms` over all five arms at
`e461fb1`). ⚠ **Checked twice.** These were first recomputed by hand from the per-genome `eval_scores.npz`
under `psaonly_mic/models/<arm>/<drug>/`, intersecting `sample_ids`; the collector was then run independently
and **agrees on every AUROC and every slope** (meropenem's σ = 0.5 slope differs in the 4th decimal — 0.7679
vs 0.7681 — from a slightly different exact-cell mask). Both reproduce each arm's own reported
`metrics.auroc` exactly wherever its holdout *is* the intersection, 10 of 10 such cases.

> ⛔ **Arm B's own holdout is LARGER than arms 0′/A's, so `results.json` is not comparable across arms.**
> Arm B keeps the censored and bare-call cells that a binary or point loss must drop — amikacin 1,200 vs 940,
> meropenem 1,507 vs 1,286. Those extra cells score *easier*: arm B's headline AUROC falls by 0.86/0.95/0.80/
> 1.05/1.00 pp (amikacin/cefepime/ceftazidime/ciprofloxacin/meropenem) when restricted to the common set.
> **Reading `metrics.auroc` straight out of the files overstates arm B by ~0.9 pp.** This is the arm 0 vs
> arm 0′ trap one layer down, and the table below is the one to quote.

| drug | n | arm 0′ BCE | arm A MSE | **arm B σ=0.5** | arm B′ σ=0.4 | Bσ0.5 − 0′ | Bσ0.5 − A |
|---|--:|--:|--:|--:|--:|--:|--:|
| amikacin | 940 | 0.8865 | 0.8844 | **0.8928** | 0.8932 | +0.0063 | +0.0084 |
| cefepime | 907 | 0.7965 | 0.7870 | **0.8136** | 0.7957 | +0.0171 | +0.0266 |
| ceftazidime | 1,261 | 0.8172 | 0.8254 | **0.8341** | 0.8318 | +0.0169 | +0.0087 |
| ciprofloxacin | 1,199 | 0.8237 | 0.8304 | **0.8474** | 0.8407 | +0.0237 | +0.0170 |
| meropenem | 1,286 | 0.8609 | 0.8785 | **0.8894** | 0.8690 | +0.0285 | +0.0109 |
| **mean (all five)** | | 0.8370 | 0.8411 | **0.8555** | 0.8461 | **+0.0185** | **+0.0143** |

- **Arm B at σ = 0.5 beats both comparators on every one of the five drugs — 10 of 10 pairwise, +0.63 to
  +2.85 pp, mean +1.85 against arm 0′ and +1.43 against arm A.** No sign flips anywhere, which neither arm A
  (3 of 5 against 0′) nor arm 0 managed. Ciprofloxacin completed last, `42104907_3`, 11:50:59 elapsed.
- **σ = 0.4 is weaker on the main holdout**: it wins 8 of 10 pairwise but loses cefepime to arm 0′ (−0.0008)
  and meropenem to arm A (−0.0095), mean +0.70 pp. Head-to-head over all five, **σ = 0.5 beats σ = 0.4 on
  4 of 5** (+1.79, +0.23, +0.67, +2.04 pp; amikacin −0.04), mean +0.94 pp. σ = 0.5 is the pre-registered
  scale and the one to report; σ = 0.4 is the sensitivity arm. **σ = 0.6 runs as a third point**
  (`censored_interval_sigma06`, David 2026-11-28) — if 0.6 beats 0.5 the loss wants a scale nearer the
  model's own residual (1.8–2.4) than the assay's, and the σ argument reopens.
- ⚠ **One seed per cell.** These are differences of 0.6–2.9 pp on 900–1,300 genomes with no replicate, so
  the *consistency* of the sign across drugs and comparators is the evidence here, not any single gap.

**Numbers of record — the σ sweep** (2026-11-29, read from
`$AMR/processed/psaonly_mic/models/mic_arm_metrics_sigma_sweep.csv`, 157 rows, written by
`apps/pa/collect_mic_arms` over arms `censored_interval_sigma04` / `censored_interval` / `_sigma06` /
`_sigma075` / `_sigma10`; arrays `42104908`, `42104907`, `42143180`, `42144130`, `42144131`). AUROC on the
paired holdout — the subset every arm scored.

| drug | σ=0.4 | **σ=0.5** | σ=0.6 | σ=0.75 | σ=1.0 | argmax |
|---|--:|--:|--:|--:|--:|---|
| amikacin | 0.8932 | 0.8928 | 0.8934 | 0.8857 | **0.8953** | 1.0 |
| cefepime | 0.7957 | **0.8136** | 0.8031 | 0.8047 | 0.7981 | 0.5 |
| ceftazidime | 0.8318 | **0.8341** | 0.8222 | — | 0.8143 | 0.5 |
| ciprofloxacin | 0.8407 | 0.8474 | 0.8400 | **0.8478** | 0.8395 | 0.75 |
| meropenem | 0.8690 | **0.8894** | 0.8797 | 0.8841 | 0.8836 | 0.5 |
| **mean, the 4 drugs with all five σ** | 0.8497 | **0.8608** | 0.8540 | 0.8556 | 0.8541 | |

Mean over all five drugs (σ=0.75 excluded — ceftazidime was still training at 13:29 of an 18 h wall):

| | AUROC | MIC slope | ECE (validate refit) | essential agreement |
|---|--:|--:|--:|--:|
| σ=0.4 | 0.8461 | 0.5597 | 0.0770 | 0.6359 |
| **σ=0.5** | **0.8555** | **0.5895** | 0.0650 | **0.6536** |
| σ=0.6 | 0.8477 | 0.5605 | 0.0557 | 0.6353 |
| σ=1.0 | 0.8462 | 0.5822 | **0.0432** | 0.6348 |

- **The σ argument does NOT reopen.** The 2026-11-28 decision set the test: if a looser scale wins, the loss
  wants the model's residual (1.77–2.35) rather than the assay's. It does not. **AUROC peaks at σ = 0.5 and
  is flat from 0.6 upward** — σ = 1.0 is mid-pack, not a step toward the residual, and σ = 0.5 beats it by a
  mean **+0.93 pp** (4 of 5 drugs; amikacin −0.25). σ = 0.5 is per-drug best on 3 of 5. **σ = 0.5 stands as
  the scale to report.**
- **MIC slope and essential agreement agree with AUROC**; σ = 0.5 takes all three.
- ⚠ **ECE runs the other way, monotonically** — σ = 1.0 is best-calibrated on all five drugs, before and
  after the validate refit. **Not yet adjudicated.** The mechanical reading is that σ *is* the temperature
  for a MIC arm (`P(R) = Φ(μᵢ/σ)`), and the BCE arms get a fitted temperature while the MIC arms do not, so
  a larger σ buys softer probabilities regardless of fit. The refit should neutralise that and only partly
  does; unexplained.
- ⚠ **The σ axis is small.** Within a drug the full 0.4→1.0 range moves AUROC only **0.83–2.04 pp**, less
  than the arm-B-vs-0′ gap it sits inside, and σ = 0.6 / 0.75 / 1.0 are within 0.2 pp of each other at one
  seed — noise-indistinguishable from one another, though not from σ = 0.5.
- **In flight:** ceftazidime at σ = 0.75 (`42144130_2`). **Not run:** any σ arm on the five newer drugs,
  which is the only way to test whether heavy one-sided censoring wants a looser scale.

**Numbers of record — σ = 0.5 on the five newer drugs** (2026-11-29, read from
`$AMR/processed/psaonly_mic/models/mic_arm_metrics_newdrugs.csv`, array `42143179`). Arm B now has all ten
drugs; three are scored here, piperacillin-tazobactam and aztreonam landed after this table was cut.

| drug | n | arm 0 BCE | **arm B σ=0.5** | B − 0 |
|---|--:|--:|--:|--:|
| tobramycin | 1,092 | 0.9406 | 0.9321 | −0.85 pp |
| imipenem | 1,122 | 0.9152 | 0.9131 | −0.21 pp |
| levofloxacin | 789 | 0.8860 | 0.8503 | −3.57 pp |

> **⛔ NOT a matched comparison — do not quote these as an estimator result.** Arms 0′ and A have never been
> run on these three drugs, so the only comparator that exists is arm **0**, and arm 0 was trained on a
> different schedule: `early_stopping_patience` **30** against arm B's **15**, with a per-drug `max_steps`
> cap (12,920–18,400) rather than 100,000, and per-drug `eval_steps` rather than 250. Arms 0′, A and B are
> matched to each other; arm 0 is matched to none of them. **The recorded five-drug headline — arm B beating
> 0′ and A 10 of 10 — is untouched by this.** Against arm 0 the original five were already 4 of 5 (+1.04 pp
> mean), not 5 of 5.
>
> The splits *are* identical: same `<drug>_split.csv` md5, same train/validate/evaluate counts, and arm B's
> `n_before == n_after` on every split, so no cell was dropped on either side.

- **The pattern across all eight scored drugs** (arm B − arm 0, same unmatched caveat): the margin tracks
  how much exact MIC data the drug has. `r(n_exact, B−0) = +0.84`, `r(exact %, B−0) = +0.70`,
  `r(n_train, B−0) = +0.77`; arm 0's own AUROC is weaker at `r = −0.49`. The three newer drugs are both the
  most censored (tobramycin 57.7 % one-sided, levofloxacin 55.2 %) and the smallest, so the candidate
  predictors are collinear and **eight points at one seed cannot separate them**.
- **Hypotheses, not conclusions** (David to direct): (i) *gradient starvation* — at σ = 0.5 an exact
  width-1 cell outweighs a one-sided cell 1.8×10⁴:1, so arm B effectively trains on ~1,500 of tobramycin's
  3,562 genomes while arm 0 uses all of them; (ii) *ceiling* — the newer drugs are the easy ones
  (0.886–0.941). ⚠ (i) predicts a looser σ should help, and **the σ sweep on the original five shows the
  opposite**, so the two findings are in tension. No σ arm has run on tobramycin or levofloxacin, which is
  what would discriminate.
- **Would settle it, not yet run:** arms 0′ and A on tobramycin / imipenem / levofloxacin (~50–60 GPU-h),
  which is the only way these three drugs get a comparator matched to arm B at all.
- ⚠ **The arms do not separate the estimator from the data it unlocks.** Arm B trains on 18.1 % more cells
  *because* its loss can use them (amikacin 4,030 vs 3,200). The gain is the censored likelihood **plus** the
  cells it admits, jointly — which is the deployable comparison, but it is not evidence for mechanism 4
  specifically. A σ = 0.5 arm restricted to exact cells would isolate the loss, and has not been run.

**Numbers of record — MIC-scale recovery, on the common exact cells** (2026-11-28, same npz files; exact = a
finite `lo` *and* `hi` in every arm, so n is 1–2 cells off the per-arm `n_exact`). `slope` is the regression
of μ on the observed cell midpoint: 1.0 is the latent scale recovered, below 1.0 is attenuation.

| drug | n | arm A r | **arm B σ=0.5 r** | arm B′ σ=0.4 r | arm A slope | **arm B σ=0.5 slope** | arm B′ σ=0.4 slope |
|---|--:|--:|--:|--:|--:|--:|--:|
| amikacin | 553 | 0.4749 | **0.5458** | 0.5407 | 0.3625 | **0.4536** | 0.4845 |
| cefepime | 661 | 0.4802 | **0.5008** | 0.4455 | 0.2759 | **0.4536** | 0.4215 |
| ceftazidime | 1,011 | 0.6261 | **0.6445** | 0.6362 | 0.5276 | **0.6205** | 0.5347 |
| ciprofloxacin | 771 | 0.6377 | **0.6613** | 0.6835 | 0.4541 | **0.6519** | 0.6308 |
| meropenem | 828 | 0.7543 | **0.7525** | 0.7341 | 0.7470 | **0.7679** | 0.7270 |
| **mean (all five)** | | 0.5947 | **0.6210** | 0.5880 | 0.4734 | **0.5895** | 0.5597 |

- **Arm B at σ = 0.5 recovers more of the MIC scale than arm A on 5 of 5: slope 0.473 → 0.590, 22 % of the
  remaining attenuation closed.** Correlation moves far less (0.595 → 0.621, and 4 of 5 — meropenem is
  fractionally down, 0.7525 vs 0.7543), which is exactly the behaviour the slope read-out was built to
  expose: an attenuated fit keeps r and loses scale. **Ciprofloxacin is the second-largest move: slope
  0.454 → 0.652, +44 %.**
- Cefepime is the clearest case: **slope 0.276 → 0.454, +64 %**, on an r that barely moves (0.480 → 0.501).
- ⚠ **Still 0.57, not 1.0.** Most of the dilution range remains unrecovered, and the validate re-fit of the
  residual σ says the same thing from the other side: **1.77–2.35 dilutions** against a measurement scale of
  0.5, i.e. the model explains well under half the spread it would need to.

**Arm C — what it separates, and why it is not "exact cells only"** (David, 2026-11-28; arm
`censored_mic_cells`, `--mic-objective censored --mic-cells mic_only --mic-sigma 0.5`). Arm B wins, but it
also trains on 17.9 % more cells, because its loss is the only one that can use a bare R/S call. Arm C holds
the cells at arm A's and changes only the estimator:

| reported | arm A (MSE) | **arm C** | arm B |
|---|---|---|---|
| exact, `= 4` | one imputed point | **interval `(2, 4]`** | interval `(2, 4]` |
| one-sided, `≤ 2` / `≥ 32` | one imputed point (`≥X`→X, `>X`→one dilution up, mirrored) | **the open interval** | the open interval |
| bare `R`/`S`, no MIC | **excluded** — no point to impute | **excluded** | included, open at the breakpoint |

So **C − A is the estimator** (data held fixed) and **B − C is the data the estimator unlocks**, and the two
sum to the measured B − A. ⚠ **C is deliberately NOT restricted to exact cells.** `--mic-cells` offers only
`all` and `mic_only`; `mic_only` keeps the one-sided cells, which are **18.7–45.4 %** of PsA tests and are
exactly where a censored likelihood should differ most from an imputed point. Stripping them would delete the
effect under test. **Verified before submission** (`check-intervals` at `36aaaa4`): arm C resolves to exactly
arm A's cells — ciprofloxacin 3,890 / 969 / 1,199 / 115 and meropenem 4,119 / 1,019 / 1,286 / 199, resistant
shares identical to the decimal, 0 missing embeddings.

**Numbers of record — calibration and dilution agreement, same common subset, same CSV.** `EA` is
essential agreement (the prediction within ±1 dilution of the observed cell), `AA` absolute agreement (the
same cell). Brier and ECE are each arm at **its own** fitted scale — σ for a MIC arm, a logit temperature
for a binary one — so the columns mean the same thing in each.

| drug | EA: A → **B σ=0.5** (B′ σ=0.4) | AA: A → **B σ=0.5** | Brier: 0′ / A / **B σ=0.5** | ECE: 0′ / A / **B σ=0.5** |
|---|---|---|---|---|
| amikacin | 0.642 → **0.740** (0.709) | 0.219 → **0.293** | 0.1310 / 0.1265 / **0.0992** | 0.1498 / 0.1433 / **0.0617** |
| cefepime | 0.673 → **0.702** (0.649) | 0.295 → **0.310** | 0.1858 / 0.1931 / **0.1773** | 0.0574 / 0.0713 / **0.0566** |
| ceftazidime | 0.536 → **0.607** (0.572) | 0.172 → **0.248** | 0.1762 / 0.1893 / **0.1679** | **0.0512** / 0.1292 / 0.0536 |
| ciprofloxacin | 0.472 → **0.592** (0.626) | 0.174 → **0.239** | 0.1678 / 0.1733 / **0.1539** | 0.0730 / 0.0995 / **0.0626** |
| meropenem | 0.628 → **0.628** (0.624) | 0.260 → 0.227 | 0.1481 / **0.1383** / 0.1412 | 0.0413 / **0.0369** / 0.0905 |

- **Essential agreement rises on 5 of 5 against arm A, mean 0.590 → 0.654 (+6.3 pp)**, with meropenem
  exactly tied (0.6276 both). Ciprofloxacin is the largest move, **0.472 → 0.592 at σ = 0.5 and 0.626 at
  σ = 0.4 (+15.4 pp)** — the one read-out where the looser scale clearly wins. EA is the clinically quoted
  MIC metric, so this is the read-out a methods section would lead on, and it moves further than AUROC does.
- **Against arm A, Brier improves on 4 of 5 and ECE on 4 of 5** (meropenem the exception in both).
  Against arm 0′, ECE improves on 3 of 5. Ceftazidime's calibration — flagged earlier as arm 0's
  worst (ECE 0.213, Brier skill 0.10) — comes back at **ECE 0.0536**, which was the predicted place for arm B
  to show its largest calibration gain. Meropenem is the exception and is worse calibrated than arm A
  (ECE 0.0905 vs 0.0369) despite winning AUROC by +1.09 pp.
- ⚠ **These are not independent of the AUROC table**; they are the same genomes and the same single seed.

**Numbers of record — the held-out ST (ST155)**, same files, `eval_scores_holdout_st.npz`, common subset
(n = 103–199). ⚠ **Small and unbalanced** — amikacin has 11 positives — and it is **one** ST, which is why
read-out (d) was already judged unusable in this form.

| drug | n | arm 0′ | arm A | arm B σ=0.5 | arm B′ σ=0.4 |
|---|--:|--:|--:|--:|--:|
| amikacin | 103 | 0.5593 | 0.6798 | 0.6749 | **0.7495** |
| cefepime | 180 | 0.6859 | **0.6926** | 0.5706 | 0.5840 |
| ceftazidime | 196 | 0.6425 | **0.6954** | 0.6267 | 0.6719 |
| ciprofloxacin | 115 | **0.8604** | 0.8338 | *(running)* | 0.8333 |
| meropenem | 199 | 0.7951 | 0.7252 | **0.7990** | 0.7305 |

**The ordering here contradicts the main holdout and is not stable**: σ = 0.4 leads σ = 0.5 on three drugs
of four, the reverse of the main holdout, and arm 0′ wins ciprofloxacin outright. Nothing should be read from
this beyond "a single ST at this n cannot separate the arms" — the multi-ST holdout experiment is what would.

**Numbers of record — lineage stratification** (2026-11-28, `psaonly_mic/models/lineage_stratified_metrics.csv`
via `apps/pa/lineage_stratified_metrics`). ⚠ Arm 0's rows are **not** on the same cells as arms 0′/A here (47
strata / 4,467 pairs vs 44 / 3,020 on amikacin); the common-subset restriction has not been applied.

| drug | within-ST AUROC (0 / 0′ / A) | arm A within-ST slope |
|---|---|--:|
| amikacin | 0.8602 / 0.8637 / 0.8273 | 0.2886 |
| cefepime | 0.7444 / 0.7502 / 0.6907 | 0.1959 |
| ceftazidime | 0.7648 / 0.7646 / 0.7963 | 0.3541 |
| ciprofloxacin | 0.8504 / 0.8157 / 0.8054 | 0.2716 |
| meropenem | 0.8121 / 0.8127 / 0.7921 | 0.5819 |

**Within-ST AUROC is 0.69–0.86 against an overall 0.79–0.89.** A pure lineage model would score ~0.50, so
**the binary arms are already discriminating inside a clone** — the lineage-shortcut story is weaker here than
the TB-mini-set precedent suggested, and the headroom read-out (e) was built to find is smaller than hoped.
The ST-gap (d) is **not usable in this form**: `holdout_st` is one ST (ST155, 117–207 cells), the ordering is
inconsistent across arms, and ciprofloxacin's arm 0′ gap is negative. Arm A's **within-ST** slope (0.20–0.58)
is lower than its overall slope (0.28–0.75), which is the cleanest target arm B has.

**Numbers of record — arm 0's holdout calibration**, recomputed by `apps/pa/collect_mic_arms` from
`$AMR/processed/cross_species_psaonly_v2/models/<drug>/eval_scores.npz` (2026-11-26). The AUROCs reproduce
the §3.8 table above, which is the check that the right files are being read. *Brier skill* is
`1 − Brier / (p(1−p))`: how far the probabilities get from "quote the base rate" to perfect.

| drug | prevalence | AUROC | AUPRC | bal. acc. | Brier | base-rate Brier | **Brier skill** | **ECE** |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| amikacin | 0.215 | 0.895 | 0.790 | 0.782 | 0.098 | 0.169 | 0.42 | 0.081 |
| meropenem | 0.428 | 0.881 | 0.853 | 0.794 | 0.154 | 0.245 | 0.37 | 0.116 |
| ciprofloxacin | 0.633 | 0.866 | 0.926 | 0.742 | 0.168 | 0.232 | 0.28 | 0.128 |
| cefepime | 0.502 | 0.820 | 0.828 | 0.739 | 0.194 | 0.250 | 0.22 | 0.136 |
| **ceftazidime** | 0.463 | 0.827 | 0.810 | 0.756 | **0.223** | 0.249 | **0.10** | **0.213** |

⚠ These are the model's **own** probabilities, untempered — arm 0 finished before validate scores were saved,
so it has no fitted scale yet (`arm0-validate` supplies one; see the calibration decision in §6). They are
*not* comparable with a tempered arm's ECE until it has run.

**Ceftazidime's probabilities are barely better than the base rate** — Brier skill 0.10 at AUROC 0.827 —
and its ECE of 0.213 means its stated probabilities are off by 21 points on average. On the held-out ST155
it is worse again (ECE 0.222 of a 0.159–0.222 range). This is **the same drug** whose
`trainer_state.json` shows validate loss bottoming at 0.533 (epoch 4.5) while AUROC peaked at epoch 11.5
where the loss had already climbed to 1.424, 2.7× its minimum, rising to 2.58 by epoch 21 with AUROC flat at
0.80–0.81. Two independent artifacts, one conclusion.

⚠ **Hypothesis, not a finding.** `eval_auroc` checkpoint selection is rank-based and cannot see calibration,
so it may be selecting checkpoints well past the point where calibration has degraded. If that is the
mechanism, the censored arm's validate-σ — a post-hoc scale that does not change *which* checkpoint is
selected — should repair most of it, and arm B's visible gain should be largest on ceftazidime's calibration
while its AUROC barely moves. That is a prediction this experiment tests, not a result.

**Next — how the arms get assessed, in this order** (David, 2026-11-27; the mechanics and the rationale are
in [`apps/pa/CLAUDE.md`](src/bacpredict/apps/pa/CLAUDE.md) § *How the MIC arms will be assessed*).

| # | read-out | status |
|---|---|---|
| **a** | **The R/S call as AUROC** — predicted MIC → EUCAST call, against the binary-trained arms. The primary question. | **Ready.** μ is in dilutions from the breakpoint, so μ > 0 *is* the R call; `collect_mic_arms` already reports it on each arm's own holdout and on the intersection every arm scored. The intersection column is the comparable one. |
| **b** | **Accuracy on the MIC scale**, against arm A and against Maciek's frozen point model. | **Metrics ready.** `pearson_r` and `slope_log2` are now in `mic_agreement` and `collect_mic_arms`, over exact cells only. Read the **slope** first — an attenuated fit keeps its correlation and loses the scale (arm A: 0.584 of the latent scale, AUROC within 0.005 of the censored fit's); a test pins a half-scale prediction at `r = 1.000`, `slope = 0.500`. **Still to build:** Maciek's frozen point model **re-run on our holdout** (David, 2026-11-27 — a re-run, not his published figure, so cohort/split/metric match and only the estimator differs). Needs the frozen checkpoint, an inference pass writing the same npz schema, and a collector row. Buildable while arm B trains. |
| **d** | **The ST-holdout gap** — each arm's holdout AUROC minus its held-out-ST AUROC. An arm leaning on lineage has nothing to lean on for an unseen clone, so it should fall further. | **Ready, no new runs.** Every arm already writes `eval_scores_holdout_st.npz` (ST155; 207 meropenem cells). `apps/pa/lineage_stratified_metrics` computes it. The **gap** is the statistic — neither number alone, since the two sets differ in size and composition. |
| **e** | **Within-ST discrimination** — `P(a resistant genome outranks a susceptible one from the same ST)`, and the MIC slope after centring within ST. Lineage is constant inside a stratum, so what still discriminates is genomic. | **Ready, no new runs.** `st_key` is in the split tables (936 STs; ST235 n=671, ST111 n=313, ST621 n=264, ST155 n=207). Strata pooled by discordant-pair count `n_pos×n_neg`, so a 3-genome ST cannot outvote ST235; the unweighted mean is reported beside it. ⚠ Within-ST MIC variation has an assay noise floor of σ ≈ 0.4 dilutions against a measured residual of ~2, so there is room — but the within-ST slope's ceiling is not exactly 1.0. |
| **c** | **The same allowing ±1 dilution** (essential agreement). | **Ready, and deliberately last.** Already computed. ⚠ It is the field's convention but a fudge — it scores as correct what a clinician would reject, and it flatters every arm against a ceiling that is the assay's own reproducibility, which is exactly what σ was set to. Never lead with it; never let it stand in for a or b. |

**Sequencing** (David, 2026-11-28). **Nail it on these five drugs → extend to all ten → then the held-out-ST
experiment.** The overall holdout AUROC on the common subset is the most stable number and is what to read
first; ST-holdout work is a *separate experiment*, properly done by restructuring the holdout to be several
held-out STs (or SLs, if they are defined for PsA) rather than the single ST155 we have. Hypothesis
dispositions from 2026-11-28: *the headroom is in the gradient rather than the call* — **partially accepted,
but ST-by-binary already knows a lot, so left open pending arm B**; *ST is too coarse a stratification* —
**deferred until the model is optimised**; the other two (resistance is within-clone by mechanism; (d) is
underpowered) are **not being pursued now**.

**Caveats.**
- **`mic_undecided` cells are out of this experiment.** 101 PsA tests (101 cells over the five drugs) are
  censored MICs straddling the breakpoint: no binary label, so no split-table row, so no arm. The censored
  likelihood *could* use them — their interval is informative even when their call is not — but adding them
  would change the cohort and break the pairing with arm 0. Counted by `train_pa_mic_models.sh intervals`.
- **⚠ The simulation's "the AUROC gain shrinks with n" must not be quoted as a forecast for PsA.** Its
  numbers (+0.019 at n=800, +0.007 at n=2,000, +0.002 at n=6,000, with the calibration gain not shrinking) are
  real and correctly scoped in `test_mic_estimator_recovery.py`, but that simulation generates
  `X = rng.normal(size=(n, 66))` — **independent Gaussian features, linear additive effects, and no population
  structure whatsoever.** It therefore cannot see three of the four mechanisms the censored arm is claimed to
  address: the extra cells it recovers, the bounds it stops imputing, and — above all — the hypothesis that a
  graded MIC target pushes the model off lineage and onto the genome (read-outs (d) and (e) below). With no
  confounder available to a binary model, that simulation is the configuration *most* favourable to "no
  difference". It bounds what censoring buys from the estimator alone; it says nothing about what it buys from
  the data or from breaking population confounding.
- **σ at a bound is not an estimate.** When every interval already contains its μ the likelihood is flat and σ
  is unidentified; `fit_sigma` returns `at_bound: True` and the number must be read as a bound.
- **⛔ σ must not be learned jointly with μ — measured, not argued.** A bare R/S call is the interval
  `(0, ∞)` or `(−∞, 0]`, so its likelihood is `Φ(±μ/σ)`: a function of the **ratio alone**, identical at
  `(μ,σ)`, `(2μ,2σ)` and `(50μ,50σ)`. Those cells are 20–40 % of the data. The only resistance to joint
  scaling comes from the width-1 exact cells and it grows merely as `log σ` (+0.69 per cell per doubling),
  and AdamW normalises gradient magnitude away, so a logarithmically weak restoring force buys nothing. The
  first arm-B attempt walked that flat valley on **all five drugs**: amikacin σ 1.18 → 48.6 → 2.5×10⁵ with
  the NLL flat at 2.54 from step 1250 and μ's SD at 17.3 dilutions (read from the quarantined run's
  `trainer_state.json`); cefepime reached 1.2×10⁶. σ is now fixed; `sigma_lr > 0` still reproduces it.
  Note the balance this sets: an exact cell two dilutions out pulls **1.8×10⁴×** harder on μ than a satisfied
  bare call at σ = 0.5, **25×** at σ = 1.0 and only **2.6×** at σ = 2.0 — once σ grows the open-ended cells
  outvote the finite ones and nothing bounds μ.
- **Stage B's threshold had to move with it.** With σ fixed, a width-1 exact cell floors at
  `−log(Φ(1) − Φ(−1))` = **0.3817** however perfect μ is, so "loss → 0" is unreachable by construction. An
  all-exact run is the worst case, so `check_overfit --max-loss` defaults to **0.45** for the censored arm
  (0.1 elsewhere) and the real Stage B check becomes the train = holdout AUROC ≥ 0.99 arm.
- **This is PsA-only by design** (David): decide here before touching the cross-species arms.

**THE ST-DISJOINT RE-SPLIT — every held-out genome in a lineage the model never saw** (David, 2026-11-29).

**Status.** Split tables **built and verified**; MIC interval tables rebuilt against them; arms **0** and **B**
are the only arms (David, 2026-11-29: *"Don't bother doing 0' and A. Definitely not."*). A **Pseudomonadales**
arm — the same holdout with *Acinetobacter* added to train — is **blocked on the Acinetobacter genome build**
(§3.8 *In flight*), not on this design.

**Why the random split could not answer the question.** Read off
`$AMR/processed/cross_species_psaonly_v2/splits/meropenem_split.csv`: **91.8 % of holdout genomes and 92.1 % of
validate genomes share an ST with train.** Holdout AUROC was therefore a *within-seen-lineage* number, and
because validate overlapped too, **early stopping itself selected for a model that uses lineage**. And
`holdout_st`, the one zero-shot read-out, is **a single ST — ST155 — on every drug** (n = 106–207), unusually
susceptible (amikacin 9.4 % R against 21.5 % cohort; levofloxacin 29.1 % against 55.1 %). Resistance tracks
clone size monotonically (meropenem, same tables): singleton STs 26.5 % R → 2–5: 28.1 % → 6–20: 35.7 % →
21–100: 35.1 % → 101–400: 50.3 % → **ST235 alone (n = 671, 8.7 % of the cohort): 73.6 %**. "Big clone ⇒
resistant" was a winning strategy under that design and nothing penalised it.

**The design — decisions of record (David, 2026-11-29).**

1. **Validate is ST-disjoint from train too**, not only holdout — otherwise checkpoint selection keeps rewarding
   a lineage-user and the re-run tests nothing.
2. **Stratified randomised selection by clone size, never by the label.** Prevalence tracks clone size, so size
   bands control that confound indirectly; matching prevalence directly would select the evaluation set on an
   aggregate of the outcome.
3. **Big clones stay in train** — holdout and validate are a mix of small and medium clones, and **no single
   clone may be more than a third** of either. Implemented as a size rule (`--max-st-share`), not a named ST.
4. **One ST partition across all ten drugs**, so the drugs stay comparable.
5. **Arms 0 and B only, in full** — the two that train on identical cells and differ only in the loss.
6. **Seed 1, this project's default, fixed in advance.** Never shop for a seed on the prevalence gap: see the
   warning below.

**Numbers of record — the split tables** (`$AMR/processed/psa_st_disjoint/splits/split_manifest.json`, written
by `engine/splits/build_amr_holdout_splits --st-disjoint` at `6d38684`, seed 1, `max_st_share` 1/3, over the
9,017 eligible PsA v2 genomes the random-split arm drew from; 27 excluded, 394 untyped forced to train):

| split | genomes | lineage units | STs | largest unit | share of the split |
|---|---|---|---|---|---|
| **holdout** | **1,887** (20.9 %) | 238 | 238 | 336 | 17.8 % |
| **validate** | **1,453** (16.1 %) | 194 | 194 | 245 | 16.9 % |
| train | 5,677 (63.0 %) | 1,031 | 638 | 722 (ST235) | 12.7 % |

By clone size (holdout / validate / train genomes): 1: 118/95/698 · 2–5: 241/192/620 · 6–20: 264/212/669 ·
21–100: 456/378/1,189 · 101–400: 808/576/1,779 · **401+: 0/0/722** — one unit, ST235, barred by the cap.
There is **no `holdout_st`**: the whole holdout is held-out STs, so the split is empty by construction and an
arm's `holdout_st` block is recorded with `n_samples` 0.

**Verified independently off the written tables**, not trusted from the builder
(`train_pa_mic_models.sh check-st-disjoint`, 2026-11-29): **no ST appears in two splits on any of the ten
drugs**, and no `holdout_st` rows. Per drug (train / validate / holdout, then % R in the whole drug table and
in the holdout): amikacin 4,003/954/1,357, 21.5 → 25.3 · aztreonam 3,549/886/1,135, 44.6 → 36.7 · cefepime
3,481/778/1,106, 48.7 → 47.2 · ceftazidime 4,718/1,183/1,591, 47.5 → 47.0 · ciprofloxacin 4,482/1,181/1,520,
62.2 → 60.3 · imipenem 3,781/816/1,200, 63.7 → 66.5 · levofloxacin 2,732/577/866, 55.1 → 55.2 · meropenem
4,920/1,186/1,633, 43.2 → 41.3 · pip-tazo 3,872/982/1,313, 53.0 → 53.5 · tobramycin 3,600/787/1,264,
35.0 → 34.0.

**⚠ The caveat that must travel with every number from this design — an ST-disjoint holdout is far smaller than
it looks.** Resistance is clonal, so moving whole clones makes the holdout's resistant share a function of a
couple of hundred clone-level draws, seventeen of which (the 101–400 band, 40 % of the cohort) carry most of
the mass. Measured over eight seeds at the chosen cap
(`$AMR/processed/psa_st_disjoint/splits/draw_variability.csv`, `apps/pa/st_disjoint_draw_variability`): the
holdout's resistant share sits a mean **4.7 points** from the cohort's and as much as **16.0**; validate a mean
**6.5** and as much as **18.9**. Computed the same way from the random tables
(`cross_species_psaonly_v2/splits/<drug>_split.csv`, all ten drugs) those are **0.8** and **1.3**. The practical
consequences:

- **The arm 0 vs arm B contrast is still clean** — both arms train on the same tables and are scored on the same
  holdout, so the pairing absorbs the draw. That contrast is what this re-run exists to measure.
- **Absolute AUROC from this design is not comparable to the random-split numbers**, and a single seed's
  absolute value carries clone-level noise that no confidence interval computed on *n* = 1,887 will show.
- **Checkpoint selection is on `eval_auroc`**, which is prevalence-independent in expectation, so the validate
  shift is second-order there — but it does reach the **validate-fitted σ and the BCE arms' logit temperature**,
  so calibration transfer validate → holdout is the number to distrust first.
- If the contrast comes out marginal, the answer is **independent replicates (further seeds)**, not a wider
  interval on one draw.

**A harder cap makes it worse, not better** — measured, not assumed. Lowering `max_st_share` bars the mid-size
clones as well, leaving a holdout built from small clones, which are systematically more susceptible: the mean
|gap| rises from **4.7** at 1/3 to **6.1** at 0.10 and **10.5** at 0.03 (same CSV). The cap trades clone-draw
variance for a composition bias, and 1/3 is the best of the five tested.

**THE ARDaP-STEERED RE-DRAW — the holdout the §3.9 comparison is scored on** (David, 2026-12-01).

⛔ **Several models are now scored on this holdout. The contract for it — where the tables are, what is held
out and what is not, the one reader, the ARDaP strata, and what to do before bringing another model to it —
is [`apps/pa/PSA_ST_DISJOINT_HOLDOUT.md`](src/bacpredict/apps/pa/PSA_ST_DISJOINT_HOLDOUT.md).** That document
carries no numbers; the numbers are here.

**Status.** Split tables **built, and verified ST-disjoint on all ten drugs**; the MIC interval tables were
rebuilt against them (61,453 cells, 1 conflict). This **supersedes `psa_st_disjoint` above** for arms 0 and B:
the experiment now runs against `$AMR/processed/psa_st_disjoint_ardap/`. Stage A **PASS** and Stage B **PASS**
(2026-12-01); **both arms are training** — arm 0 is `bce_all_cells` (BCE on every cell), re-run here because a
new split design makes the incumbent a different model on a different holdout, and arm B is `censored_interval`
at σ = 0.5. Ten drugs each, 18 h walls.

**Why re-draw.** §3.9 needs ARDaP's calls scored on genomes whose ST ARDaP never saw (decision of record,
2026-11-29). The un-steered draw above was blind to ARDaP, so how much of its holdout was usable for that
comparison was whatever chance gave. The re-draw steers named STs into and out of the holdout **within each
size band**, so the clone-size composition — the thing this whole design is built around — is unchanged.
`--prefer-holdout-sts` / `--no-holdout-sts` only reorder candidates inside a band: they never change a band's
target, never move a barred clone, and never look at a label.

**David's three calls (2026-12-01).** (1) **The holdout stays at 20 %** — *"I don't think we should sacrifice
our experiment and power by prioritising ARDaP — just try and get cleanest comparison we can."* Capacity was
measured before drawing: at 20 % the holdout is ~1,728 genomes of which **at most ~634 (37 %)** can be
ARDaP-clear, and widening to 25/30/35 % raises the clear *count* (752/822/892) while lowering its *share*
(35/32/29 %) — more genomes, not a cleaner comparison. **No ST with ≥ 100 cohort genomes is ARDaP-clear**:
ARDaP's thirteen studies cover every large clone. (2) **6-of-7-locus near-misses are unknown**, not the
nearest ST. (3) **The residual untypeable genomes are not chased.**

**The out-of-cohort typing — what it bought.** ARDaP's data names 722 BioSamples outside our cohort, so
"ARDaP-seen" was a *lower* bound and `clean` an *upper* bound. Driving those 722 through the same
`engine/genomes` pipeline — so the ST keys match the cohort's exactly — typed **617**. Sources planned:
AllTheBacteria 632, shovill-from-reads 29, NCBI GCA 4, undrawable 57. ATB built all 632 and typed 605
(95.7 %); all 4 GCA typed; shovill typed only 8 of 27 (median assembly 4.38 Mb against the expected 6.6, one
contaminated at 16.28 Mb). **~94 genomes stay of unknown lineage** — 57 never plannable (no paired Illumina
run and no GenBank assembly), 35 assembled too poorly to type, 1 prodigal failure, 1 still running. Of the 46
untyped, **11 carry all seven exact alleles and are simply novel STs**, which is harmless: our own cohort
would key them `paeruginosa:-` too, and untyped genomes are forced to train.

**Numbers of record — the ST strata.** Recomputed 2026-12-01 from the raw table
`src/bacpredict/apps/pa/ardap/ardap_st_strata.tsv` (1,072 STs, 9,044 genomes = the 9,017 eligible + 27
excluded), with fresh code written from the stratum rule rather than from the builder: **0 mismatches**
against the written `stratum` column.

| stratum | STs | genomes | what it asserts |
|---|--:|--:|---|
| `ardap_global` | 396 | 7,589 | an ST ARDaP's Global Dataset saw |
| `ardap_validation` | 21 | 108 | seen only in ARDaP's validation set (PRJNA761496) |
| `unattributed` | 73 | 138 | ARDaP-linked genomes we cannot attribute to a study — an honest *don't know*, **never** folded into clean |
| **`clean`** | **582** | **1,209** | every genome attributable, and none of it to ARDaP |

**139 STs carry at least one out-of-cohort ARDaP genome**, and their only possible effect is to shrink the
positive claim: on cohort evidence alone `clean` would read **621 STs / 1,437 genomes**, so the out-of-cohort
typing **demoted 39 STs carrying 228 genomes** (−15.9 % of clean genomes) out of `clean`, plus one ST out of
`unattributed`. The three tables (`apps/pa/ardap/ardap_{st_strata,clean_sts,validation_sts}.tsv`) are checked
into the repo because the splitter reads two of them at draw time — the split is reproducible only if they are.

**Numbers of record — the realised split.** Recounted 2026-12-01 from the ten
`$AMR/processed/psa_st_disjoint_ardap/splits/<drug>_split.csv` with fresh code, not from the builder and not
from the manifest (`split_manifest.json`, md5 `f9f7d8da…`, built by `build_amr_holdout_splits --st-disjoint`
at `2579f26`, seed 1, `max_st_share` 1/3). One ST partition serves all ten drugs: **0 samples take a different
split, and 0 take a different `st_key`, in any two drug tables.**

| split | genomes | distinct STs | largest ST | share of the split |
|---|--:|--:|--:|--:|
| **holdout** | **1,889** (20.9 %) | 258 | 336 (ST111) | 17.8 % |
| **validate** | **1,459** (16.2 %) | 192 | 245 (ST17) | 16.8 % |
| train | 5,669 (62.9 %) | 619 typed + the untyped group | 722 (ST235) | 12.7 % |

**Verified disjoint off the written tables, not trusted from the builder:** across all ten drugs, **0 STs
appear in two splits**, and there are **0 `holdout_st` rows** — the whole holdout is held-out STs, so that
read-out is empty by construction. Per drug (train / validate / holdout, then % R in the whole drug table →
in the holdout, then the ARDaP-clear part of the holdout):

| drug | n train / val / holdout | % R all → holdout | clear genomes | clear STs | R among clear |
|---|---|--:|--:|--:|--:|
| amikacin | 3,976 / 975 / 1,364 | 21.5 → 20.5 | 532 (39.0 %) | 209 | 73 |
| aztreonam | 3,407 / 964 / 1,200 | 44.6 → 41.8 | 460 (38.3 %) | 171 | 187 |
| cefepime | 3,503 / 677 / 1,185 | 48.7 → 46.8 | 425 (35.9 %) | 181 | 145 |
| ceftazidime | 4,690 / 1,210 / 1,592 | 47.5 → 46.9 | 567 (35.6 %) | 203 | 192 |
| ciprofloxacin | 4,452 / 1,161 / 1,573 | 62.2 → 61.9 | 644 (40.9 %) | 233 | 318 |
| imipenem | 3,652 / 899 / 1,246 | 63.7 → 64.9 | 507 (40.7 %) | 196 | 265 |
| levofloxacin | 2,710 / 500 / 965 | 55.1 → 59.8 | 358 (37.1 %) | 152 | 176 |
| meropenem | 4,921 / 1,219 / 1,600 | 43.2 → 44.1 | 554 (34.6 %) | 206 | 179 |
| piperacillin-tazobactam | 3,802 / 985 / 1,381 | 53.0 → 52.8 | 546 (39.5 %) | 201 | 222 |
| tobramycin | 3,565 / 825 / 1,264 | 35.0 → 29.1 | 479 (37.9 %) | 192 | 72 |

**The steering worked, and the shape of the result is the point.** **248 of the holdout's 258 STs are
ARDaP-clean** — but the **10 that are not carry 1,186 of its 1,889 genomes (62.8 %)**, because every large
clone is one ARDaP saw. The clear part is therefore **703 genomes (37.2 %)** over the union and **34.6–40.9 %
per drug**, which is the ceiling the capacity analysis predicted (~37 % at a 20 % holdout), reached. Per drug
the clear stratum holds **72–318 resistant genomes**; tobramycin (72) and amikacin (73) are the thin ones and
should be read with that in mind.

**Prevalence moved less than the un-steered design's seed-to-seed spread.** |holdout % R − cohort % R| is
**1.95 points on average** over the ten drugs here (largest tobramycin −5.9, levofloxacin +4.7), against the
**4.7-point mean and 16.0-point worst case** measured over eight un-steered seeds. ⚠ That is **one draw, not a
re-measurement of the design's variance** — the caveat above still governs, and it is not evidence that
steering reduces draw variance.

**Open, and about to be answered for free — is time-to-best-checkpoint step-like or epoch-like?** It decides
how every later cross-species wall is sized, and it cannot be settled from a step rate. Early stopping is
provably step-like (patience 15 × `eval_steps` 250 = a 3,750-step budget with no epoch term, read from the
run's own log), but the time to *reach* the best checkpoint may scale with passes over the data instead.
The Pseudomonadales arm (§3.8 *In flight*) is the natural experiment: it runs ~2.2× this arm's steps/epoch on
**byte-identical validate rows**, so comparing where each arm's best checkpoint lands answers it directly —
best step roughly equal across the arms means step-like, best step scaling with steps/epoch means epoch-like.
`best_global_step` is in each run's `trainer_state.json`, so the datum survives regardless; **record it at
collect time rather than the metric alone** (proposed by the Pseudomonadales arm's agent, 2026-12-01).
Verified against the installed transformers 4.57.6 and a real checkpoint: `best_global_step` is a
`TrainerState` field (`trainer_callback.py:108`, set at `trainer.py:3306`) and is populated on disk
(`paeruginosa/models/amikacin/checkpoint-1250/trainer_state.json` → `best_global_step: 1250`).
⚠ **Do not also read "how close to converged" off that number.** The best checkpoint and the patience
counter diverge *by design*: `Trainer._determine_best_metric` updates `best_metric`/`best_global_step` on
**any** improvement (`operator(metric_value, best_metric)`, no threshold), while
`EarlyStoppingCallback.check_metric_value` resets patience only on one that **also** clears
`early_stopping_threshold` (`abs(metric_value - best_metric) > threshold`, 0.005 here —
`trainer_callback.py:235-241`). So *evaluations since `best_global_step`* **undercounts** patience, and a run
that stopped correctly at 15 can look truncated. For the step-like-vs-epoch-like read-out this is harmless —
the bias is identical on both arms — but it is not a convergence measure (flagged by the cross-species AST
agent, 2026-12-01; verified here against the installed source).

**HOW MUCH OF ARM 0 WAS LINEAGE — arm 0 on a random holdout vs on this one** (2026-12-02). Generated, not
transcribed: `bacpredict.apps.pa.build_holdout_design_table`, output of record
`processed/psa_st_disjoint_ardap/holdout_design_arm0.{md,csv}` (the CSV carries prevalence, n, split-table
md5 and the `results.json` path per cell). Argument, caveats and how to extend it:
[`apps/pa/ST_DISJOINT_VS_RANDOM_HOLDOUT.md`](src/bacpredict/apps/pa/ST_DISJOINT_VS_RANDOM_HOLDOUT.md).

**All 10 drugs complete**, every task `COMPLETED` exit `0:0`, longest 14:41:39 against an 18 h wall.
Baseline panel `processed/cross_species_psaonly_v2/models/<drug>/results.json`; ST-disjoint panel
`processed/psa_st_disjoint_ardap/models/bce_all_cells/<drug>/results.json`. Mean Δ over the 10:
**AUROC −0.061 · AUPRC −0.106 · bal.acc −0.065**.

| drug | AUROC random → ST-disjoint | Δ | bal.acc Δ |
|---|---|--:|--:|
| **tobramycin** | 0.941 → **0.910** | −0.031 | **−0.011** |
| **imipenem** | 0.915 → 0.882 | −0.033 | −0.040 |
| levofloxacin | 0.886 → 0.869 | **−0.017** | −0.014 |
| ciprofloxacin | 0.866 → 0.837 | −0.029 | **+0.029** |
| meropenem | 0.881 → 0.826 | −0.055 | −0.106 |
| piperacillin-tazobactam | 0.860 → 0.807 | −0.053 | −0.045 |
| amikacin | 0.895 → 0.778 | −0.117 | −0.214 |
| cefepime | 0.820 → 0.776 | −0.044 | −0.032 |
| ceftazidime | 0.827 → 0.766 | −0.061 | −0.072 |
| aztreonam | 0.755 → 0.582 | −0.173 | −0.143 |

The baseline holdout's lineage overlap is **89–92 % of genomes in a train-seen ST** (recomputed from its own
split tables, 88.7 % tobramycin to 91.8 % meropenem). Holdout prevalence moves < 0.05 on nine drugs, so
AUROC *and* AUPRC are comparable there; **tobramycin is the exception** (0.350 → 0.291) — read its AUROC and
balanced accuracy, not its AUPRC. ⚠ **Not single-variable:** the training sets necessarily differ, and
early-stopping patience was halved (30 @ `eval_steps` 230 → 15 @ 250). Bounded by evidence — best checkpoints
landed at 2,180–6,693 steps (random) and 2,000–6,000 (ST-disjoint), each with the full patience budget run
out past it, so no run was truncated before its optimum.

**Decision of record (David, 2026-12-02)** — taken on the nine drugs complete at the time. Only one or two of
these models hold up as predicting from the mutation rather than the clone. **Attribution and causal-gene work
starts with imipenem; ceftazidime is much less likely to be predicting from single causal genes and does not
lead.** Arm B and then the Pseudomonadales arm are added to the same table as further panels on the same
baseline.

⚠ **OPEN — tobramycin completed after that call and sits at the top of the table** (0.910, Δ −0.031;
bal.acc 0.880, Δ −0.011 — the best-surviving model in the set on both). Whether it joins or displaces
imipenem as the attribution starting point is **undecided and awaits David**. It also complicates the
mechanism reading: the two aminoglycosides land at opposite ends (tobramycin best, amikacin bal.acc −0.214),
so the pattern is not drug class, and any mechanism hypothesis must explain that split first.

⛔ **The old `holdout_st` block is NOT a smaller version of this comparison.** It is a single sequence type —
**ST155 on all ten drugs**, 99–207 genomes (recomputed from `cross_species_psaonly_v2/splits/<drug>_split.csv`).
One lineage is one sampling unit, so it cannot estimate across-lineage variance at all; its numbers are
properties of ST155. Retired as a comparator (David, 2026-12-02).

**Caveat — a preferred ST can still turn out dirty, and that is not a re-split.** If a late-typed genome
demotes an ST already drawn into the holdout, the split stays valid — the ST is still ST-disjoint and the model
still never saw it — and the clear stratum is simply **subtracted at report time**. The one open case closed
harmlessly: the last shovill genome (`SAMN26631666`, 414× depth) hit its 3 h wall **TIMEOUT** and never
assembled, so it carries no ST, demotes nothing, and simply joins the ~94 of unknown lineage.

**Owns.** `engine/ast_labels/mic_intervals` (the interval table) · `engine/finetune/censored_mic_loss` (the
likelihood and the MIC read-outs) · `engine/finetune/mic_trainer` (the objectives and σ) ·
`finetune_amr --mic-objective/--mic-table/--mic-cells` · `apps/pa/scripts/train_pa_mic_models.sh` ·
`apps/pa/collect_mic_arms` · `$AMR/processed/psaonly_mic/`.

---

### 3.9 *P. aeruginosa* — the ARDaP catalogue against fine-tuned Bacformer, and attribution checked against it

**Status.** Started 2026-11-29 on David's request and an approved plan
(`~/.claude/plans/good-plan-a-couple-hashed-dragonfly.md`). Madden et al. 2024 (*Genome Med* 16:78) published a
PsA-specific AMR catalogue — mostly chromosomal SNPs, indels and gene loss — run through their tool ARDaP. Two uses:
**(a)** a catalogue model on rung 2's holdout beside the fine-tunes (§3.8, v2 PsA-only), and **(b)** whether the
fine-tunes' integrated-gradients attributions land on the catalogue's causal genes, and more strongly than on lineage
markers, with gene identity from a Nuna v0.41 build on PsA. Drugs: the eight ARDaP shares with us (AMK, TOB, CIP,
MEM, IPM, TZP, CAZ, FEP). **Numbers of record: the ARDaP calls themselves** (A3–A5 below, verified) **and the v0.5
variant-group screen on k6 ciprofloxacin** (the 12-hit table below, 2026-12-18). No fine-tune-vs-catalogue
comparison number yet.

⛔ **The attribution method of record is v0.5** (2026-12-18) — the universe restricted to prevalence > 95 % before
the screen, the upper arm's **geometric mean** as the effect size, floored at **p50**, hits ordered by the Fisher p,
and the within-ST Mantel–Haenszel OR reported as a diagnostic. It is
`src/bacpredict/engine/explain/variant_group_screen.py` with every threshold in `attribution_config.py`; the
argument is in `results/IG_attribution/ig_attribution_variant_group_method.md`. **Every new IG screen, on any
organism, runs v0.5.**

- **ARDaP is a rule catalogue, not a fitted model** (read from the paper and `bin/AbR_reports.sh`): a drug is called R
  if any hit carries its `r` tag, else I if any carries `i`, else S; the summed weights ("Level") rank genomes. Two
  arms: **A1** that rule as published; **A2** the catalogue hits one-hot into the house ceiling (L2 logistic, C = 1,
  fit on FT train, scored on FT holdout via `load_splits`). No lasso arm.
- **Pseudogenes are now included** (§6, 2026-11-29). A second, pseudogene-inclusive protein + ESM-C store of the v2
  cohort is being built beside the shared one; Nuna and the attributions run on it. Rung 2 is **not** retrained: its
  checkpoints are first scored on the new store to measure how far the change of input moves them.

**In flight.**
- **P1 (code, landed):** `--include-pseudogenes` on the extractor, the protein CLI, `reextract_proteins`,
  `check_cohort_store` (count = `n_cds`) and the Bakta gate (`compare_bakta_to_bakrep`, G5 held to the whole `.faa`);
  second-store overrides on `engine/embedding/scripts/build_embeddings_reusing_built.sh`; the wrapper
  `apps/pa/scripts/build_pa_embeddings_with_pseudogenes.sh`. Default off: no existing store changes. An independent
  review (two reviewers + an adversarial verifier) confirmed six defects, all fixed before landing: the driver now
  refuses any partial second-store override (all three paths absolute and resolving away from the first store's,
  `LINK_GENUS` empty), the wrapper fixes its cohort and `JOB`, and the protein CLI's INFO lines (the pseudogene
  kept/seen count among them) now reach its log — before, an import in `bacformer.pp` silenced them all. **One cohort
  per store:** with no reused-genome list nothing keeps two cohorts' arrays disjoint, so PAO1 (needed by Nuna to tie
  a family to an ARDaP locus tag) and the 3 validation isolates outside v2 need a cross-cohort guard before they join.
- **P2–P3 (proteins built and checked, 2026-11-29; ESM-C array queued).** Numbers of record:
  - **9,044 / 9,044 genomes extracted**, 0 failed, into `$AMR/processed/protein_sequences_with_pseudogenes/`;
    **128,697 pseudogene CDS kept of 128,697 seen** (protein CLI log,
    `/rds/user/dca36/hpc-work/logs/v2-pa-pseudo_protein_sequences_20261129_183332/`). `check-proteins` PASS, 0
    problems — protein count = `n_cds` (`…/v2-pa-pseudo_esm_check-proteins_20261129_185514/problems.csv.pass`).
  - **Against the store without pseudogenes** (`engine/embedding/compare_protein_stores`, report
    `$AMR/processed/paeruginosa_cabbage_v2/genomes/protein_store_comparison_with_pseudogenes.csv`): added proteins =
    Bakta's `n_pseudo` in **all 9,044** (128,697 = 128,697). Every old protein is still there, unchanged and in order,
    in all **5,367** genomes this cohort extracted and in all atb (2,132) and shovill (333) genomes §3.6 extracted —
    but in only **753 of 1,212 `portal_gff`** genomes. The other **459** differ by ambiguity codes, not pseudogenes:
    their §3.6 parquets predate the 2026-11-22 ambiguous-codon rule (Biopython had resolved fourfold-degenerate codons
    to an amino acid; the extractor now writes X). An independent recompute (`verifier`, fresh code, 314 genomes drawn
    across origins) matched the counts, and every one of its 15 sampled failures was `portal_gff` with X-only
    substitutions.
  - **Consequence for P4:** in those 459 genomes the new store differs from what the deployed rung-2 models read in
    two ways (pseudogene rows and X residues); P4 reports them as their own stratum.
  - `n_pseudo` reaches 766. The 14 genomes at ≥ 300 all come from our own Bakta run: 9 are §3.6's Ecuador
    long-read block (SAMN338…, already flagged — *unpolished indels splitting genes* is the hypothesis there), 5 are
    this cohort's (SAMN546210xx). Pseudogene rows put those fragments into the new store.
- **A0 (installer):** `apps/pa/scripts/install_ardap.sh` → `$AMR/tools/ardap/5790e0f_db8f113a9/` — ARDaP master
  `5790e0f` with the paper-era catalogue (`8f113a9`, 2024-05-07: 595 SNP/indel + 138 coverage rows; schema identical
  to master's) **and the same commit's `Databases/Resfinder_general`**: master's is a later ResFinder release (75
  files differ) and every ResFinder hit is an `r` tag at weight 100, so it is part of the catalogue. The call rule is
  the same in both eras (R if any `r` tag, else I if any `i`, else S; read from both `AbR_reports.sh`). Image
  (1.25 GB, Git LFS) checked by sha256 and `apptainer test`; Nextflow 26.10.7 from pixi (ARDaP demands ≥ 25.10;
  CSD3's module is 23.10). Apptainer 1.5.5 is on the login node; compute nodes are checked at the smoke.
  The earlier install with master's own catalogue (`$AMR/tools/ardap/5790e0f/`, 425 files, 1.97 GB) was deleted on
  David's approval, 2026-11-29.
- **A1 (run driver):** `apps/pa/scripts/run_ardap_catalogue_calls.sh` (`smoke | plan | submit | check |
  concordance`) with `ardap_batch_task.sh`: one CPU task per batch of genomes, ARDaP's Nextflow on the local executor
  inside the allocation, all work on node-local `/local`, one `raw/batch_<NNNN>.tar.gz` back to
  `$AMR/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9/` (per genome: the hits, ResFinder's table, ARDaP's own
  per-drug call table, the gene-loss evidence; plus Nextflow's trace). Every genome in assembly mode. An independent
  review (one reviewer reading ARDaP's code and replaying the config on CSD3) confirmed ten findings, all fixed but
  one. **A batch counts as done only when Nextflow exited 0 and every genome was harvested.** Otherwise it goes to
  `.incomplete.tgz`, exits 7 and is re-queued. Before, a failed batch wrote its tar and looked finished.
  **ARDaP's `VariantCalling.sh` has no `set -e`**, so a failed GATK filter or snpEff step leaves empty VCFs and an
  all-Sensitive call behind exit 0. A genome is harvested only from the attempt the trace marks COMPLETED, and
  only with non-empty PASS and annotated VCFs. The stderr of failed attempts is kept, Java's temp files stay on the
  node, and one unstageable genome no longer blocks its batch. The one left: the smoke's first run wrote 22 `.pyc`
  files into the install's `bin/resfinder/` (database unchanged, sha256 as in `PROVENANCE.txt`); they now exist, and
  the tasks now pass `PYTHONDONTWRITEBYTECODE` into the container.
- **A2 smoke (ran 2026-11-29; artifact `$AMR/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9_smoke/raw/batch_0000.tar.gz`,
  Nextflow's `trace.txt` inside).** ARDaP's PAO1 control reads, the PAO1 reference as an assembly, and 10 cohort
  genomes (5 BakRep, 5 our own Bakta run) on one 32-core icelake task. Apptainer runs on compute nodes. **12 genomes in
  4 min 18 s wall; ~7 CPU-min a genome; peak RSS 2.4 GB in one process** (VariantCalling; ~3.4 cores each, so ~9 at
  once). Batches of 100 at a 1 h wall (`run_ardap_catalogue_calls.sh` defaults) → 91 tasks.
  - **⚠ ARDaP master's own call table drops tags** (read from `bin/AbR_reports.sh`, confirmed on the smoke). It splits
    a hit's tag field on `,` then matches each tag exactly, but the catalogue writes `"MEMr, IPMr"`: every tag after the
    first keeps a leading space and never matches. So only the first drug of a multi-drug hit counts — `oprD` loss
    calls MEM R but IPM S — and Level loses the rest too. The 2024 code matched tags as substrings. **The calls of
    record re-derive ARDaP's published rule on stripped tags** (`apps/pa/ardap_calls.py`); ARDaP's own table is kept
    beside them with `agrees_with_ardap`. In the smoke **5 of 120 genome × drug cells differ, all R by the rule and S in
    ARDaP's table**; levels differ in 14. **David confirmed the re-derived call as the call of record** (2026-11-29,
    "a) is fine for now"; §6).
  - **The two PAO1 controls are not called clean.** Expected: no R call. The PAO1 reference as an assembly is called
    **colistin R** (`wzy` PA3154 "loss"); ARDaP's own control reads are called colistin R by the same loss **and
    CAZ/FEP/PIP/TZP R** (`ampC` "upregulation" — CAZ R even in ARDaP's own table).
    - **Colistin, explained.** The cause was read from the catalogue and `bin/SQL_queries_DelDup.sh`, then checked on
      the smoke's summaries. The catalogue's `wzy` Coverage row has placeholder coordinates 1–1. A loss is called
      when any interval in `deletion_summary` overlaps a Coverage region. Both controls have a low-coverage interval
      at 0–22, the start of the linear reference. In the canary, 0 of 100 cohort genomes are called colistin R.
      Colistin is not one of our 8 drugs.
    - **ampC, not explained.** In ARDaP's own control reads, `duplication_summary` has one interval,
      4,594,028–4,595,223, which spans ampC (PA4110, 4,594,029–4,595,222) to the base. An upregulation is called
      when a Coverage region lies inside a duplication interval.
      *Hypothesis, untested:* the shipped test reads were built to exercise the upregulation path.
  - **ResFinder runs on the synthetic reads (KMA), not the contigs**, so an acquired-gene hit carries no contig or
    coordinate: F-0's join of ResFinder hits to Bakta CDS "by contig + coordinate" needs another route.
  - Smoke calls (rule on stripped tags): 2 all-S genomes, the rest 1–9 drugs R; 419 hits, 365 of them untagged
    natural variation, 22 ResFinder rows (e.g. VIM-2 in SAMN20514476). **An independent recompute** (`verifier`, fresh
    code from the rule's definition, the raw hit files) **matches `ardap_calls` on all 120 cells**, status and level,
    and finds the same 5 + 14 differences from ARDaP's own table. Every tag behind them is the second or a later drug
    in its tag list.
- **ARDaP is a read pipeline; assembly mode synthesises reads.** Its README says: "it is strongly recommended to use
  raw Illumina reads to enable the most robust AMR detection (especially CNVs and gene upregulation)". Assemblies go
  through ART-synthesised reads. The paper does not say which input it used for either dataset; this was checked
  against the full text, PMC11157771. **Reads recorded for the 9,044** (v2 + v1 genome manifests,
  `reused_genomes.csv`):
  - atb 5,315: every one has a run accession, but no fastq URLs are filled yet;
  - shovill 911: fastq URLs filled;
  - 25 others: a run accession;
  - **2,793 with none**: 1,603 ncbi_gca and 1,190 portal_gff. These include 224 `other_strategy`, 20 long-read-only and
    2 single-end.
  - **Decision (David, 2026-11-29): run on reads wherever a genome has them** (§6). Assembly mode is kept only for
    genomes with no usable reads, reported as their own stratum. The assembly-mode run of all 9,044 (A3) goes on, so
    every read-mode genome also has an assembly-mode call to set against it.
  - **What a read-mode run costs** (2026-11-29, for David; nothing submitted). ENA file reports for every
    run-accession genome are in `$AMR/processed/paeruginosa_cabbage_v2/ardap/reads_mode/reads_for_run_accession_genomes.csv`.
    The shovill genomes' fastq URLs and sizes come from the genome manifests.
    - **Reads to fetch: 6,215 genomes, 4.08 TB.** 5,304 are run-accession genomes, all Illumina: 1.95 TB, median
      0.26 GB a genome, p99 1.8 GB. 911 are shovill genomes, mostly DNBSEQ: 2.13 TB, median 0.86 GB, p90 5.72 GB.
    - Of the 5,340 genomes recorded with only a run accession, 22 have no usable run (20 long-read only, 2 single-end)
      and 14 got no run back from ENA. With the 2,793 that have no reads, **~2,829 genomes stay assembly-mode**.
    - **Compute is flat per genome.** ARDaP subsamples each file to 1,000,000 read pairs (`--size`, default 1000000;
      `seqtk sample -s 11` in `modules/reads.nf`). That is ~8 CPU-min a genome, ~830 CPU-h for 6,215, and ~1,000
      core-h billed at the canary's CPU efficiency.
    - **Downloading dominates, if it holds the cores.** A2b staged reads one genome at a time inside a 32-core task:
      10 Illumina genomes took 18 min 43 s and 10 DNBSEQ genomes took 58 min (`sacct`; tars at
      `…/ardap/db_8f113a9_read_concordance/raw/batch_000{0,1}.tar.gz`). That is ~2 core-h a genome, almost all of it
      idle cores. Single-stream ENA rates there were ~9.4 MB/s (Illumina) and ~17 MB/s (DNBSEQ).
    - So 4.08 TB is ~110 stream-hours. That costs ~110 core-h if a 1-core job stages the reads, but ~3,500 core-h if
      the 32-core ARDaP tasks stage them as A2b did. For comparison, the assembly-mode run of all 9,044 costs ~1,470
      core-h (16.2 core-h a batch over the first 40 batches to finish, × 91).
- **A2b read-vs-assembly concordance (code ready):** the driver's `concordance` stage runs ARDaP on the ENA reads
  behind 20 of the 578 genomes we assembled ourselves with shovill. The 578 are 177 Illumina and 401 DNBSEQ, so the 20
  are 10 of each, at random (seed 1). The reads are fetched onto the node and checked by md5
  (`apps/pa/stage_ena_reads.py`). Their calls are then set against the same genomes' assembly-mode calls from A3.
- **D0 (code): the attribution CLIs take `--organism pa`** (`engine/explain/{select_attribution_cohort,
  build_cohort_mean_protein,gene_attribution}`; shared engine, additive). Two independent reviews (two lenses + an
  adversarial verifier, then a second verifier on the fixes) shaped the guards; each is in, with a test:
  - **The cohort** is rung 2's random holdout for the drug. It is read only through `load_splits`
    (`species=paeruginosa`) from a split table that must be named and must be `<drug>_split.csv`. Strata are
    phenotype × `st_key`, the split table's own column; untyped genomes form their own stratum. Beside the cohort CSV,
    a JSON records the table's md5, the seed and n.
  - **One baseline over the union** of the 8 cohorts, each genome averaged once. For pa it must name its store, and a
    missing genome is an error.
  - **gene_attribution for pa must name both halves of one store** (`--esm-dir`, `--parquet-dir`, each existing).
    - A genome with no parquet there is a failure, not a skipped guard.
    - It refuses a baseline averaged over another store, or one whose manifest can't say which store it used.
      tb/kp only warn: TB's baseline of record was averaged over `train_tb_ast/attribution/esm_subset`.
    - Each output parquet records its store, the baseline's sha256, the checkpoint and the IG steps, and a resume
      accepts a finished genome only if all of them match. A genome whose old-inputs output can't be recomputed
      (no embedding in the new store) fails the shard rather than standing beside the new outputs.
  - A failure-path bug fixed for every organism: a genome failing at load or at the guard used to kill the shard
    (`UnboundLocalError`), or report the previous genome's completeness.
  - **What tb/kp see.** Success-path scores, cohorts and baselines are unchanged; a verifier checked this against
    HEAD. What is new for them:
    - five parquet metadata keys and the resume rule above;
    - `n_genomes_missing` in the baseline manifest;
    - the cohort's JSON sidecar;
    - a refusal of a split table not named `<drug>_split.csv`;
    - a usage error for an explicitly passed directory that doesn't exist.
  - The IG method is unchanged. The defaults are still ablation/bf16, so the PsA runner passes
    `--method integrated_gradients --dtype fp32 --n-steps 200 --baseline …`.
  - The rung-2 checkpoints load like tb/kp: `BacformerLargeForGenomeClassification`, binary, one label. Their
    bundled `modeling_bacformer.py` also applies LayerNorm first to the raw embeddings, so the cohort-mean baseline's
    rationale holds; D3 measures it.
  - No v2 genome exceeds the embedder's 9,000-protein cap: the largest has 7,970 CDS (`bakta_annotation.csv`).
  - `engine/scripts/run_gene_attribution.sh` now refuses `ORGANISM=pa`, whose else-branch would have taken Kp's
    defaults.
- **D1 cohorts (2026-11-29, from `main` @ `14147fa`).** 300 genomes per drug from rung 2's random `holdout`
  (`select_attribution_cohort --organism pa --split-table …/cross_species_psaonly_v2/splits/<drug>_split.csv
  --n-genomes 300 --seed 1`), stratified phenotype × `st_key`. Written to
  `$AMR/processed/paeruginosa_cabbage_v2/attribution/cohorts/<drug>.{csv,json}` and committed byte-identical at
  [`apps/pa/attribution_cohorts/`](src/bacpredict/apps/pa/attribution_cohorts/) (md5 checked on ciprofloxacin).
  Each JSON records its split table's md5. Read from those CSVs and the split tables:

  | drug | holdout (labelled) | holdout R | cohort R | STs in holdout | STs in cohort | untyped in cohort |
  |---|---|---|---|---|---|---|
  | amikacin | 1,200 | 0.215 | 0.223 | 356 | 145 | 11 |
  | tobramycin | 1,092 | 0.350 | 0.350 | 327 | 136 | 11 |
  | ciprofloxacin | 1,393 | 0.633 | 0.653 | 379 | 125 | 13 |
  | meropenem | 1,507 | 0.428 | 0.423 | 373 | 130 | 9 |
  | imipenem | 1,122 | 0.619 | 0.620 | 327 | 135 | 11 |
  | piperacillin-tazobactam | 1,199 | 0.540 | 0.547 | 327 | 120 | 10 |
  | ceftazidime | 1,472 | 0.463 | 0.460 | 365 | 125 | 10 |
  | cefepime | 1,019 | 0.501 | 0.493 | 280 | 133 | 11 |

  The union of the 8 cohorts is **1,225 genomes** (D2's baseline set). ST235 is the largest stratum in every cohort
  (24–27 genomes), then ST111 / ST621.
  - **Open (David):** 300 draws over 160–173 phenotype × ST strata means most strata contribute one or two genomes.
    Pooling rare STs into one stratum would change which genomes are drawn, not the size; nothing pools them now.
- **D runner (code, app-only):** `apps/pa/scripts/run_pa_attribution.sh` (`baseline | smoke | submit | check |
  check-smoke`) with its job body `pa_attribution_task.sh`. It runs §3.1's method (IG, cohort-mean baseline,
  n_steps 200, fp32) from a pinned worktree and reads the committed cohorts. A review (one verifier) found ten defects;
  all are fixed:
  - `check` counts a genome only if its parquet's metadata records this run's store, baseline sha256, checkpoint,
    steps and precision, and it exits 1 if anything is missing, stale or failed.
  - The job clears the login node's `LD_LIBRARY_PATH` (the ampere illegal-instruction crash) and runs under
    `-X faulthandler`.
  - It refuses to run if `bacpredict` imports from anywhere but the worktree, or the worktree has modified tracked
    files.
  - Each output directory is claimed by one code SHA (`CODE_SHA`), because the resume rule does not compare code.
  - There is a guard against double submission.
- **A5 report (code):** `apps/pa/ardap_calls_report.py` writes the CP-A tables and a `summary.md`. The tables:
  - coverage;
  - call rates;
  - call × phenotype;
  - phenotype-R genomes called S;
  - the mechanism behind each R call;
  - every r/i hit with its R/S carriers;
  - ResFinder genes, one per gene;
  - natural-variation carriage;
  - the above by assembly source and by PubMed ID, with ARDaP's Global studies flagged;
  - where ARDaP's own table differs;
  - worked genomes.

  It was run end to end on the smoke's calls, and its output was then deleted. Assembly sources over the 9,044: atb
  5,315, ncbi_gca 1,606, portal_gff 1,212, shovill 911 (genome manifest, else `reused_genomes.csv`).
  The 12 Global-study PubMed IDs in it were checked on 2026-11-29 against the paper's reference list (PMC11157771,
  refs 9, 21, 28, 31, 50, 52, 93–99, labelled "(Global Dataset)" by BioProject in Data availability): all 12 match.
  The 13th study, the CDC & FDA AR Isolate Bank (PRJNA317143), has no paper. Matching by PMID finds no BioSamples for
  six of the twelve, so it is a lower bound. Step E's "minus the Global studies" set should key on the 13 BioProjects
  (`ARDAP_GLOBAL_BIOPROJECTS` in the module). The map from BioSample to BioProject now exists:
  `apps/pa/ena_biosample_studies.py` (691f1a2, from the ST-disjoint holdout's agent, §3.8).
- **ARDaP-seen STs: which of our STs ARDaP's data contains** (2026-11-29). This matters because the comparison is
  made in STs ARDaP's data never contained (§6). ARDaP's data here means two things. First, every *P. aeruginosa*
  BioSample that ENA holds under the 13 Global BioProjects or the Validation BioProject PRJNA761496 (read runs and
  assemblies, kept by scientific name). Second, every CABBAGE BioSample that carries a Global study's PMID; this added
  none beyond ENA.
  - Built by a session script, not in the repo. Output: `$AMR/processed/paeruginosa_cabbage_v2/ardap/ardap_seen/`:
    `ena_by_bioproject.tsv` holds the raw ENA answers, and `ardap_seen_samples.csv` has one row per BioSample.
  - **An independent `verifier` recomputed the numbers below** with fresh code from the raw artifacts, and all of
    them match. It also re-queried ENA live for two BioProjects and got exact set equality. Two sets of numbers were
    not recomputed: how the 722 split by source (ATB, assembly, reads), and the clone-size bands. The bands do sum
    to the verified 1,643.
  - **2,038 ARDaP-seen BioSamples**: 1,931 Global and 107 Validation. **1,316 are in our cohort**, and 1,265 of
    those are typed, across **356 STs**.
  - **722 are not in our cohort, so they have no ST**: 714 Global and 8 Validation. 632 are in ATB, 5 have an
    assembly only and 85 have reads only. 659 are not in CABBAGE at all. Until they are typed, the 356 is a lower
    bound and every "ARDaP-clear" count below is an upper bound.
  - A query by BioProject misses the child projects of the CDC & FDA umbrella PRJNA317143.
    `ena_biosample_studies` closes that gap for cohort genomes.
  - **Against the ST-disjoint split tables** (`$AMR/processed/psa_st_disjoint/splits/`, seed 1). A genome is
    "clear" if its ST is typed and no ARDaP-seen BioSample has it.
    - **holdout:** 1,887 genomes / 238 STs. 68 of those STs are ARDaP-seen, covering 1,509 genomes. 330 of the
      holdout genomes are ARDaP's own. **Clear: 378 genomes / 170 STs.**
    - **validate:** clear 263 / 132.
    - **whole typed cohort:** clear 1,643 genomes / 713 STs.
    - **No ST above 100 genomes is clear.** Clear genomes by clone-size band, with the holdout's current count in
      brackets: 1: 423 (118) · 2–5: 644 (241) · 6–20: 398 (264) · 21–100: 178 in 6 STs (456) · 101+: 0 (808).
  - **Clear holdout genomes are less resistant**, so few R remain on some drugs (labelled holdout, % R all → clear,
    clear n):
    - amikacin 25.3 → 11.6 (35 R of 302);
    - tobramycin 34.0 → 13.1 (35 of 268);
    - meropenem 41.3 → 27.5 (78 of 284);
    - imipenem 66.5 → 47.1;
    - ciprofloxacin 60.3 → 45.3;
    - ceftazidime 47.0 → 33.3;
    - cefepime 47.2 → 35.0;
    - pip-tazo 53.5 → 37.3.
  - **The holdout's agent has taken this up** (§3.8). `apps/pa/ardap_st_strata.py` (73263c7) classifies STs from
    cohort genomes on two keys, BioProject and PMID/author, into ardap_global, ardap_validation, clean and
    unattributed. Its `clean` list feeds the splitter's new `--prefer-holdout-sts` (0084f23), which fills each size
    band's holdout with clean STs first; ARDaP validation STs are barred from holdout.
    - Its gap is the 722 above. An ST whose cohort genomes are all attributable to other studies, but which one of
      the 722 carries, would be called clean.
    - Both agents told each other, 2026-11-29. Typing the 722 is proposed to David, not agreed.

- **A3–A5: the calls of record, collated and reported (2026-11-30, `main` @ `bd2ca94`).** Artifacts:
  `$AMR/processed/paeruginosa_cabbage_v2/ardap/db_8f113a9/{ardap_calls,ardap_hits,ardap_hit_tags}.parquet` (from the 91
  `raw/batch_*.tar.gz`), the concordance run's beside `…/db_8f113a9_read_concordance/`, and the CP-A tables in
  `…/db_8f113a9/report_cpa/` (`summary.md` + 14 CSVs). The report reads phenotypes from rung 2's split tables, **all
  splits** — it describes the calls, it is not the comparison (E scores the holdout).
  - **Complete:** `check` finds **9,044 / 9,044 genomes with a call table for all 10 catalogue drugs**, 0 missing; the
    concordance run 20 / 20.
  - **Collate fix** (`bd2ca94`): the catalogue's `ampD` loss rows (PA4522_a, _b) carry 2 tags (`CAZi, PIPi`) and 3
    weights (`50,50,50`; the description also names TZP, which has no tag). The parser now pairs tags and weights by
    position, as ARDaP's level code does (surplus weight dropped, a missing weight counts 0), and marks
    `weight_count_mismatch`; 1,111 hit lines (527 + 584 genomes). No tag added. Status is unaffected (it uses tags only).
  - **Call × phenotype, labelled genomes, all splits** (`report_cpa/confusion.csv`; P(call R | R) / P(call R | S) /
    n labelled): AMK 0.588 / 0.043 / 6,314 · TOB 0.762 / 0.029 / 5,651 · CIP 0.780 / 0.069 / 7,183 · MEM 0.817 /
    **0.237** / 7,739 · IPM 0.745 / 0.113 / 5,797 · TZP 0.561 / 0.164 / 6,167 · CAZ 0.570 / 0.130 / 7,492 · FEP
    **0.496** / 0.066 / 5,365. Phenotype-R called S (`r_without_hit.csv`): FEP 0.472, TZP 0.392, AMK 0.335, CAZ 0.299,
    IPM 0.240, TOB 0.225, CIP 0.207, MEM 0.183.
  - **ARDaP's own table vs the call of record:** 22 (drug, status-pair) cells differ (`ardap_table.csv`), every one
    with the rule more severe — the largest IPM R→S 2,316, TZP R→S 1,085, FEP R→S 886. **The tag defect is the whole
    gap:** the verifier's rule *without* stripping tags reproduces ARDaP's own status in **90,440 of 90,440** genome ×
    drug cells.
  - **Reads vs assembly (A2b, 20 genomes):** 195 of 200 calls agree. The 5 that differ are in 2 genomes:
    SAMN27923540 (oprD PA0958_a/_b loss in assembly only → MEM, IPM R; ResFinder `aac(6')-Ib11` in reads only → AMK,
    TOB R) and SAMN33819349 (nuoF and tpx loss in assembly only → PIP R).
  - **Independent recompute** (`verifier`, fresh code from the rule's definition and the raw tars + split tables; it
    read none of `apps/pa/` nor the parquets): **matches on every number above** — the 10 × 3 call counts, all 24
    confusion cells, all 22 ARDaP-table cells, the 5 read discordances, and oprD loss carriers (PA0958_a 3,096,
    PA0958_b 3,201). Its scripts and tables: session scratchpad `cpa_probe/verifier_raw/`.
  - **Catalogue quirks it found** (none changes a call): ResFinder lines have 5 fields; a few catalogue rows have gene
    and locus swapped (`PA2491|mexS`, `PA3491|rnfC`) — **F-0 must not join on the locus field blindly**; `oprD Trp138*`
    is tagged `IPMi, none`; `ecfX` loss is tagged `Speciation`; `PMBr` (not a catalogue drug) rides with `CSTr`;
    2,288 lines carry `s` tags (weights −45/−50), which the rule ignores and Level counts.
- **CP-A probes (2026-11-30): data-gathering, for David. Each pattern below is a hypothesis, not a finding.** Three
  agents read the tars, the collated tables, `ast_tests_called.parquet` and cabbage_v2; outputs in the session
  scratchpad `cpa_probe/{loss-routes,source-study,reads-vs-assembly}/`. The two headline patterns were recomputed in
  the main thread with fresh code (match).
  - **MEM's false R calls sit at the breakpoint.** MEM-S genomes by their highest MIC (mg/L, `ast_tests_called`):
    **MIC 8: 480 / 836 called R; MIC 4: 289 / 597; ≤ 2: 205 / 2,395**. Rung 2 labels by EUCAST v15 (R > 8) with "I"
    counted S; under CLSI (what ARDaP was built against) 8 is R and 4 is I. CAZ shows no such gradient: its EUCAST R
    breakpoint (> 8) equals CLSI's S breakpoint (≤ 8), so no EUCAST-S CAZ genome is CLSI I or R. (Corrected
    2026-12-01: this line had said CAZ's "two breakpoints coincide". CLSI's CAZ R is ≥ 32, so they do not, and under
    CLSI with I counted S, MIC 16 moves R → S — see *CLSI relabel* below.) *Hypothesis:* much of MEM's
    P(call R | S) = 0.237 is a breakpoint difference, not a calling error.
  - **The `portal_gff` excess (CAZ, IPM, TZP) is one clone.** Of `portal_gff` S genomes called R: CAZ 110 / 139, IPM
    34 / 43, TZP 84 / 93 are **ST621**, almost all from PMID 41159557 (NCBI antibiogram / puffin, USA 2012–17); without
    ST621, `portal_gff` runs 0.19 / 0.17 / 0.16, like the other sources. ST621 from other sources is called R as often.
    Behind the calls: ResFinder `blaOXA-2` (tagged CAZ/IPM/MEM/PIP r) and `PA1923 Ala350Val` (catalogue "<PUTATIVE
    VARIANT> <GWAS DERIVED>", TZP r), both near-fixed in ST621. *Hypothesis:* the tags mark the lineage, or ST621's
    labels are borderline (IPM MIC 4 in 27 of 34) — these data cannot tell which.
  - **oprD loss is mostly a frameshift or stop, not missing coverage.** 3,240 carriers: 2,435 functional only (snpEff
    HIGH), 581 both, 224 coverage only; R fraction barely moves by route (MEM 0.70–0.76, IPM 0.93–0.94; non-carriers
    0.26 / 0.43). A replay of both routes reproduces all 56,106 loss hits in the cohort exactly. The coverage route
    counts any zero-depth run (no minimum length; median 410 runs a genome, 66 of them 1 bp). *Hypotheses:* some
    functional calls are not loss of function (`Gln402fs` extends the protein; close frameshift pairs keep it full
    length); MEM-S oprD carriers (859) outnumber IPM-S (141) because oprD loss alone often leaves MEM below the EUCAST
    breakpoint.
  - **Bakta cannot name oprD.** It labels **12–18 OprD-family paralogues per genome `gene=oprD`** (v1.9.4, DB v5.1;
    750 genomes sampled, PAO1 OprD found by 5-mer containment instead). Gene identity for F needs Nuna, not Bakta's
    symbol. All 20 sampled genomes with > 90 % of oprD at zero depth have no oprD CDS at all.
  - **ARDaP's Global studies:** only 6 of their 12 PMIDs have any *Pseudomonas* BioSample in cabbage_v2 (890 genomes,
    mostly 25367914 and 32048461). P(call R | R) is higher there for AMK, FEP, TZP; P(call R | S) is not lower.
  - **Reads vs assembly: each mode misses things the other sees** (the 20 concordance genomes; contigs aligned to
    PAO1, Bakta read). In SAMN27923540 oprD is split across two contigs exactly at the "frameshift" codon, with
    multi-copy termini — *hypothesis:* an inserted element, which assembly mode reports as a junction frameshift and
    read mode cannot see (ARDaP calls no insertions); that genome is phenotype MEM R and IPM R. mexR in SAMN27923678
    shows the same pattern. The same genome's `aac(6')-Ib11` sits on a 655-bp contig and is found only from reads
    (TOB R; AMK S). Assembly-only coverage losses (pctB, PA0262, tpx) fall on short contigs, contig ends and collapsed
    paralogues (pctA/pctB); *hypothesis:* ART's 500-bp fragments under-sample them. ARDaP's read-mode depth is not
    recorded; one MiSeq genome had only 546 k read pairs (~12×), below the 1 M-pair subsample.
- **CP-A passed (David, 2026-12-01; §6).** The calls are fit to use as ARDaP's arm. ARDaP's I call is scored as S
  ("that is standard"). The comparison is scored under both EUCAST v15 (the labels of record) and CLSI M100-Ed32, and
  it is reported if ARDaP does substantially better under one. ST621 is reported as its own group as well as in the
  whole; its pattern above is noted, not pursued.
- **CLSI relabel — a sensitivity label set (2026-12-01, `main` @ `bd9c8d3`).** Artifacts:
  `$AMR/processed/paeruginosa_cabbage_v2/labels_clsi_m100_ed32/` (the full label build) and `…/comparison/`
  (`label_flips.csv`, `flips_by_mic.csv`, `ardap_by_standard.csv`, `rebuild_check.csv`); code
  `apps/pa/scripts/build_pa_ast_labels_clsi.sh`, `apps/pa/compare_label_standards.py`.
  - **The breakpoints:** CLSI M100-Ed32 Table 2B-1, in `apps/pa/clsi_m100_ed32_paeruginosa_breakpoints.csv` (S ≤ / R ≥,
    mg/L): AMK 16/64, TOB 4/16, CIP 0.5/2, MEM 2/8, IPM 2/8, TZP 16/128, CAZ 8/32, FEP 8/32. Read from the AMR R package's
    WHONET-derived table. Ed32 is the edition the ARDaP paper names ("CLSI M100S-Ed32:2022"). TOB and TZP changed in
    Ed33 (2023) to 1/4 and 16/64, and amikacin became UTI-only.
  - **The rule:** the build is the labels of record's (`build_binary_ast_labels`, same inputs by md5, same flags) with
    only `--breakpoints` changed. R iff MIC ≥ R is encoded as MIC > R/2, which is the same on the doubling ladder and
    rounds an E-test half-step up first; 11 split-table genomes carry such a half-step between R/2 and R. CLSI I counts
    S. Tests with no MIC keep the source's call under both standards.
  - **The direction is not uniform.** With I counted S, CLSI's R boundary is *later* than EUCAST's on six drugs, the
    same on IPM, and earlier only on MEM.
  - **Today's code rebuilds the EUCAST labels of record cell for cell** (`rebuild_check.csv`: 0 differences, all 8 drugs).
  - **Numbers of record** — rung 2's split-table genomes, every split, labelled under both standards (`label_flips.csv`,
    `ardap_by_standard.csv`). Each row gives n; R share under EUCAST → CLSI; the flips; and ARDaP's balanced accuracy
    under EUCAST → CLSI, with P(call R | R) / P(call R | S) under CLSI:

    | drug | n | R share | flips (ARDaP calls R) | ARDaP bACC | under CLSI: P(R \| R) / P(R \| S) |
    |---|---|---|---|---|---|
    | AMK | 6,302 | 0.214 → 0.168 | 288 R→S (0.34) | 0.774 → 0.800 | 0.659 / 0.060 |
    | TOB | 5,624 | 0.347 → 0.292 | 310 R→S (0.33) | 0.866 → 0.894 | 0.842 / 0.053 |
    | CIP | 7,182 | 0.622 → 0.538 | 602 R→S (0.24) | 0.856 → 0.883 | 0.865 / 0.100 |
    | MEM | 7,739 | 0.432 → 0.541 | 836 S→R (0.57) | 0.790 → 0.805 | 0.768 / 0.158 |
    | IPM | 5,797 | 0.637 → 0.637 | none | 0.816 → 0.816 | 0.745 / 0.113 |
    | TZP | 6,041 | 0.520 → 0.334 | 1,123 R→S (0.42) | 0.697 → 0.700 | 0.635 / 0.235 |
    | CAZ | 7,490 | 0.474 → 0.379 | 715 R→S (0.30) | 0.720 → 0.741 | 0.639 / 0.156 |
    | FEP | 5,318 | 0.482 → 0.315 | 891 R→S (0.22) | 0.714 → 0.767 | 0.637 / 0.104 |

    Labels lost under CLSI (undecided censored MICs, or conflicting tests): TZP 126, FEP 47, TOB 27, AMK 12, CAZ 2,
    CIP 1. All 835 MEM S→R genomes but one have a highest MIC of exactly 8; the other is an E-test 6.
  - **Independent recompute** (`verifier`, fresh code from the rule's definition over `ast_tests_called.parquet`'s raw
    columns, the split tables and `ardap_calls.parquet`; it read none of the code or outputs): **matches every number
    above**. Its own EUCAST labels equal the split tables' `ast_label` with 0 mismatches. It read the breakpoints itself
    from WHONET's `Breakpoints.txt` (`WHONET-Development/AMRIE` @ `2800795`, CLSI 2022, *pae*, Table 2B-1), and they
    agree; Schuetz et al. 2025 (*J Clin Microbiol*, PMC12421849) independently places the TOB/TZP/AMK changes in Ed33.
  - **Descriptive only:** every split is read, and A1 is the only arm here. *Hypothesis:* ARDaP's `r` tags sit closer
    to CLSI's R category than to EUCAST's. EUCAST-R/CLSI-I genomes are called R only 22–42 % of the time, so moving
    them to S raises sensitivity on six drugs and costs some specificity. The gain is 0–5.3 pp bACC, largest for FEP.
- **Step E code (2026-12-01):** `apps/pa/ardap_determinant_lr.py` (A1 rule; A2 = hits tagged r/i/s for the drug,
  one-hot, through `score_onehot_frame` like the CARD ceiling), `apps/pa/compare_ardap_to_finetune.py` (paired with a
  fine-tune's `eval_scores*.npz`, bootstrap CI on ΔAUROC; groups: all, ST621, ARDaP-seen strata, R genomes by the
  mechanism behind ARDaP's call against all S), `apps/pa/scripts/score_ardap_arms.sh` (both label sets for one split
  design). AUROC needs no threshold, so a fine-tune trained on EUCAST labels is read against CLSI labels without
  retraining; for the MIC arm (arm B, §3.8) the score is monotone in the predicted MIC, so its ranking is the same at
  either breakpoint.
- **Is the gyrA / parC signal in the embeddings at all? — code landed 2026-12-11; both zero-imputed all-node
  runs completed 2026-12-11 and are read below. Substitution not yet run.** Plan
  `~/.claude/plans/reflective-percolating-dewdrop.md` (approved 2026-12-10); commits `5a9d71c` … `cdbf299`. Four
  pieces, each tested and ruff-clean.
  - **A linear head per Nuna node** — `engine/embedding/nuna_assignments.py` (the one reader of a Nuna assignment
    table), `NunaNodeLocator` in `engine/embedding/segment_locator.py`, and `per_segment_lr --segment-type node`.
    One pinned L2 head on one node's 960-dim vector against the cipro label, over ESM and over a new
    frozen-Bacformer per-protein store (`engine/embedding/write_frozen_bacformer_protein_store.py`, bf16,
    `engine/embedding/scripts/bacformer_frozen_store_array.sh`).
  - **⚠ Shared engine — absence has two modes, and only one of them ranks.** `carrier_only` fits and scores a head
    on the genomes that carry the node, so each node is scored on its own population and the AUROCs are not
    comparable across nodes; **`impute_absent_zero` is the ranking of record** (David, 2026-12-11: *"for rank, really
    we have to do impute absent zero … on this particular version of our test, that is our best estimator right
    now"*). A mean-embedding donor for absent genomes was considered and rejected by him in the same turn. The flag
    now reaches a job through `IMPUTE_ABSENT_ZERO` on `engine/segment_amr_lr/scripts/per_segment_lr_task.sh` and
    `HEADS_IMPUTE=1` on the PsA driver, which redirects to its own `*_imputed_zero` directory — the two modes write
    the same filename with the same columns, so one would otherwise overwrite the other. `fit_one_segment_imputed`
    also had a latent row-misalignment (destination and source rows built as independent lists) that would have
    given later carriers a neighbour's embedding and still returned an AUROC; fixed with a test in `cdbf299`.
  - **Substitution, now species-agnostic** — `engine/explain/substitute_wt_protein.py` names its protein by Nuna
    node, holds no catalogue (the catalogue leaves the engine as a plain `Sample, group` table), and takes its donor
    pool as a named group. **Two pools per node and only two** (David, 2026-12-11: *"None is a no hit. No tag is a no
    hit."*) — an untagged ARDaP `natural_variation` is a no-hit genome and sits in `none`, not in a pool of its own.
    Donor modes `nohit` and `hit`. Adapters: `apps/pa/ardap_variant_groups.py`, `apps/tb/tbprofiler_variant_groups.py`.
  - **The comparator of record is the catalogue's own calls through the house head** —
    `apps/pa/fit_catalogue_call_heads.py` (David, 2026-12-11: *"we should be checking ARDaP predictive capacity using
    our normal method — one hot embedding the catalogue calls and logistic head"*). Each ARDaP call one-hot, at
    three scopes — one variant, one gene's variants, the whole catalogue — through the same `fit_one_segment` a
    node head uses, so only the feature set differs. An acquired ResFinder gene has no variant and is a column in
    its own right (`rmtF:present`); taking ResFinder's one-field gene list whole instead made every *combination*
    its own column and scored near chance for the aminoglycosides (`220e9e2`). Unlike a node head it has no
    missing values: every genome gets a row, and an untagged genome's row is zeros.
  - **Numbers of record — the catalogue head, eight drugs (2026-12-11, `ee18bc2`).** Read from
    `results/linear_heads/psa/<drug>/catalogue_call_head_auroc.csv` and the summary
    `results/linear_heads/psa/catalogue_vs_finetune_by_drug.csv`; argument and the full tables in
    `apps/pa/RESISTANCE_DETERMINANTS.md` §6a. Direction filter **`r i s`** (David, 2026-12-11). Each drug's
    holdout is the PsA-only v2 split table's, identical to the fine-tune's (`n` and `n_R` match exactly).

    | drug | n (R) | ARDaP Level | fitted head | FT binary | FT censored MIC |
    |---|---|--:|--:|--:|--:|
    | ciprofloxacin | 1,393 (882) | 0.8665 | **0.8826** | 0.8659 | 0.8559 |
    | tobramycin | 1,092 (382) | 0.8820 | 0.8833 | **0.9406** | 0.9321 |
    | imipenem | 1,122 (694) | 0.8368 | 0.8454 | **0.9152** | — |
    | amikacin | 1,200 (258) | 0.8069 | 0.8215 | **0.8946** | — |
    | meropenem | 1,507 (645) | 0.8192 | 0.8506 | 0.8809 | **0.8994** |
    | piperacillin-tazobactam | 1,199 (648) | 0.7361 | 0.7659 | **0.8601** | — |
    | ceftazidime | 1,472 (682) | 0.7934 | **0.8304** | 0.8268 | 0.8421 |
    | cefepime | 1,019 (511) | 0.7231 | 0.7176 | **0.8204** | — |

    `ARDaP Level` is the catalogue's own summed-weight score, recomputed here from `ardap_hit_tags.parquet`
    by fresh code: it matches `ardap_calls.parquet`'s `level` to **0.0 on every holdout genome** and its eight
    AUROCs equal §3.9's `A1_rule` numbers exactly. The fitted head with `--effect r i s` independently
    reproduces the **A2 arm** to ≤ 0.001 on all eight drugs through a different estimator path
    (`segment_amr_lr.fit_lr.fit_one_segment` against `ref_catalogues.base.score_onehot_frame`).
    ⚠ ARDaP's per-hit weights are a three-level code (`r` 100, `i` 50, `s` −50/−45), not graded effect sizes,
    so putting them in the design matrix instead of a 1 changes nothing (|Δ AUROC| ≤ 0.0007, all eight).
  - **Numbers of record — the per-node heads, ciprofloxacin, 7,724 nodes (2026-12-11, code `6a5e30e`).** Zero-imputed,
    so every node is fitted on the same 4,522 train genomes and scored on the same 1,393 holdout genomes at the same
    63.3% base rate. Read from `results/linear_heads/psa/ciprofloxacin/{esm,bacformer_frozen}_imputed_zero/
    per_node_lr_ciprofloxacin.csv`; provenance (Codon paths, md5s, job ids) in that directory's `SOURCES.md`; the
    argument and every table in `results/IG_attribution/ig_attribution_variant_group_method.md` §6.
    - **ESM — the determinant is first of 7,724 and nothing is close.** *gyrA* (node 1762) **0.8423, rank 1**, the
      only node clearing 0.80; *parC* (2204) **0.7656, rank 2**; rank 3 is 0.7366 and ranks 3–20 lie in a band
      0.014 wide. **So the information is in what the model is shown.** The ESM *gyrA* head matches the plain
      one-bit ARDaP indicator for that gene (0.8424) to 0.0001, and is **above** it for *parC* (indicator 0.7437)
      and *gyrB* (head 0.5753, indicator 0.5298).
    - **Frozen Bacformer ranks loci, not genes.** **19 of its top 20 nodes lie within 5 PAO1 PA numbers of *gyrA*,
      *parC*, *mexZ* or *oprD***, against **43 of 5,496 (0.56%)** PA-numbered nodes genome-wide; the 20th has no
      GenBank CDS and lies in the PA3163–PA3165 gap. The determinant leads none of its own loci: *gyrA* is 3rd
      behind two neighbours, *parC* 17th behind five. ESM's count on the same test is **3 of 20**, all three being
      the determinants themselves.
    - **Three measured effects, from `node_head_score_distribution.csv` and
      `node_head_scores_by_locus_distance.csv`** (built by `apps/pa/tabulate_node_head_scores_by_locus_distance.py`;
      anchors passed on the command line, fixed before the tables were built):

      | | ESM | frozen Bacformer |
      |---|--:|--:|
      | median holdout AUROC, all 7,724 nodes | 0.5719 | **0.6928** |
      | … over the 4,097 core nodes (prevalence > 0.99) | 0.5752 | **0.7018** |
      | … over the 5,334 nodes > 20 PA from every determinant | 0.5853 | **0.7003** |
      | nodes at or above 0.70 | 134 | **2,903** |
      | best single node | **0.8423** (*gyrA*) | 0.8359 (*mtnA*, PA3169) |
      | spatial autocorrelation r, node vs its ±3-PA neighbours, measured > 20 PA from every determinant | 0.268 | **0.718** |

      Bacformer beats ESM on **6,707 of the 7,724 nodes**, median difference **+0.0784**. The local peak at a
      determinant is flat to **±3 genes** (median 0.7645 and 0.7624 against the 0.7003 floor), half gone by ±4–5
      (0.7397) and back to the floor by ±6–10 (0.7119); ESM has **no** peak away from distance 0 — its distance-1
      median, 0.5698, is at or below its own 0.5852 background.
    - ⚠ **What this is not.** No null is fitted and no test is run: these are descriptive statistics of how linearly
      readable the label is from one gene's vector, arranged by chromosomal position. The store is the
      **never-fine-tuned** Bacformer, not the arm B censored-MIC fine-tune the IG runs attribute; and IG attributes
      to the **input** slot (`protein_embeddings`, the ESM vector) from a cohort-mean baseline, not to the output
      vector measured here. Both gaps are written into §6.3 of the method document, together with one cheap test
      proposed and deliberately not run.
    - **David's reading (2026-12-12), recorded as his:** *"It is really powerful information about the frozen
      Bacformer embeddings carrying information about the regions. None as strongly as a single gene in ESM, but
      multiple genes all carrying the information. That must affect the frozen mean prediction — Bacformer does
      better on this than ESM and this must be part of it."* ⚠ **The genome-mean comparison itself has not been run
      and no genome-level AUROC for either store is quoted here.**
  - **The twenty-node substitution array has run** (2026-12-13, SLURM **52805609** array 0-19, all 20
    `COMPLETED`, 24:33-28:44 each; smoke **52803779**; code `4f2b3bb`; Codon worktree
    `~/workspace/worktrees/BacPredict-4f2b3bb`). Checkpoint
    `psaonly_mic/models/censored_interval/ciprofloxacin/checkpoint-7000`, fp32, link `mic` sigma=0.5000;
    1,452 recipients (the ciprofloxacin IG cohort). **The gate passed exactly**: `check-nodes` reports
    `max_base_gap = 0.0` on all 20 nodes - each genome's unsubstituted score equals the IG run's own
    `base_logit`, a different run of a different method - and protein counts match genome for genome.
    Tables: `results/substitution/psa/ciprofloxacin/nodes/*.csv` (20, md5-verified against Codon) and
    `node_substitution_shifts{,_by_group}.csv`; full provenance in that directory's `SOURCES.md`.
    **Numbers of record, read from `node_substitution_shifts.csv`** (`base_score` spread for scale:
    min -4.152, max +10.410, **sd 2.925** dilutions):
    - **Nineteen of the twenty move the prediction by 1e-6 to 1e-5 dilutions and flip nothing.** Median
      |delta| runs 1.40e-06 (*serC* 757) to 1.38e-05 (*proS* 714); largest single-genome |delta| among those
      nineteen is 0.1289 (*ssnA* 3565). Zero predictions flipped in any of them.
    - **mexZ (node 5315) is the one node in a different regime**: 18 flips, **every one R -> S**,
      `delta_score` -0.285 to **-2.783**. 127 of 1,452 recipients have no mexZ at all
      (`status = absent`). No other node flipped anything.
    - ***gyrA* (1762) by recipient pool** (`node_substitution_shifts_by_group.csv`, the plan's step-3 table):
      median delta -1.05e-05 hit/R, -3.33e-05 hit/S, -5.96e-07 none/S, -1.19e-06 none/R; negative throughout,
      no flips. *parC* (2204) shows the same ordering, weaker. ⚠ `group` is **gyrA** carriage in every run,
      including *parC*'s and *mexZ*'s: one labelling for all 20, so one node's breakdown reads against the next's.
    - **No test, no null, no p-value.** The reverse-direction (`hit`-donor) run has not been made. **No
      conclusion is drawn here about whether the model uses these genes; the results are with David.**
    - ⚠ **Swap-size statistics were removed on 2026-12-13, at David's instruction** (*"I asked you to run
      substitution and measure the effect on the logit prediction"*; *"strip them out. They are irrelevant"*).
      `median_donor_distance`, `p90_donor_distance`, `donor_l2`, `donor_pool_rms`, Spearman correlations of
      |delta| against swap size and a float32-ULP analysis are gone from the tables, from `SOURCES.md` and from
      here (`1579a1f`); a test pins their absence. The per-genome `donor_distance` the engine writes is kept,
      as the approved plan specifies, and nothing is derived from it.
  - **The same twenty nodes have been run on the k6-thinned ciprofloxacin models, binary and
    censored-MIC** (David, 2026-12-13: *"rerun the substitution analysis with the models just
    completed - k6, thinned, on cipro - binary and MIC"*; the models are §3.11's Phase 1c runs).
    SLURM **52970451** (binary) and **52970452** (censored), each array 0-19, **all 20 COMPLETED**,
    24:42-28:22; code `b68fe16`, Codon worktree `~/workspace/worktrees/BacPredict-b68fe16`;
    checkpoints `thinned_random_holdout/psaonly/sketchlib_prune_k6/models/{binary,censored_interval}/ciprofloxacin`
    (`checkpoint-1064`, `checkpoint-4750`), censored sigma **0.5**, the same as arm B. **Only the model
    differs**: same plan, same 1,452 recipients, same susceptible-consensus donor and the same
    `cross_species_psaonly_v2` split table, so donor and labels are identical across all three arms.
    Tables: `results/substitution/psa/ciprofloxacin/nodes_thinned_k6_{binary,censored_interval}/`
    (40 CSVs, md5-verified 40/40) and `node_substitution_shifts_three_arms.csv`; provenance in that
    directory's `SOURCES.md`.
    - **The gate is new and is per model.** `check-nodes` compares each genome's unsubstituted score
      with the IG run's `base_logit`, which exists only for arm B. `apps/pa/check_substitution_base_scores.py`
      (`5a10fba`, `62ea4a9`) compares it instead with **that model's own `eval_scores.npz`**. Both k6
      arms pass: binary median |diff| **0.0151**, sign agreement **98.1 %**; censored **0.0549** and
      **97.4 %**; the same gate reads **1.648 / 77.2 %** when deliberately pointed at the wrong model.
    - ⚠ **The binary arm's scalar is a logit; both MIC arms' are dilutions.** Comparable within an arm
      and between the two MIC arms, never between a logit and a dilution.
    - **Numbers of record, from `node_substitution_shifts_three_arms.csv`.** Over all twenty nodes:
      arm B MIC **18 flips on one node**, largest |delta| 2.7832, median of per-node median |delta|
      6.02e-06; **k6 binary 0 flips on any node**, largest |delta| 0.0645, median 6.56e-06; k6 MIC
      **21 flips on one node**, largest |delta| 2.8120, median 7.63e-06. The flipping node is *mexZ*
      (5315) in both MIC arms and none in the binary arm.
    - **The named nodes, by recipient pool** (`group` is *gyrA* carriage in every run). *gyrA* (1762,
      hit 686 / none 765) median delta hit: arm B **-1.07e-05**, k6 binary **+9.05e-06**, k6 MIC
      **-1.59e-05**; median delta none: -7.15e-07, -8.34e-07, 0.0. *parC* (2204, hit 684 / none 763)
      median delta hit: -2.15e-06, +9.05e-06, **-1.29e-05**. Zero flips on either node in any arm.
    - ⚠ **These ran fp32**, the current default, while the precision policy is open (below). No test,
      no null, no p-value, no swap-size statistic, and **no conclusion is drawn here**.
  - **The sign control: the same twenty nodes on the unthinned *binary* cipro model** (David,
    2026-12-13: *"I don't think 3) is a likely cause. It seems too consistent to be the checkpoint.
    But it is vaguely possible, so we can check, at least to rule it out. So, yes, submit that."*).
    SLURM **54226775** `pa-sub-unthinned-binary`, array 0-19, **all 20 COMPLETED** 24:58-27:55, GPU
    a100 x1 per task, cpu=12 mem=64G 02:00:00 `short_gpu`, account `jlees`, code `b68fe16`,
    checkpoint `cross_species_psaonly_v2/models/ciprofloxacin` (`checkpoint-3679`, recorded in all
    20 manifests). Recipients, donor, groups and split table byte-identical to the other three arms.
    Local `results/substitution/psa/ciprofloxacin/nodes_unthinned_binary/` (40 files, md5-verified
    40/40) and `node_substitution_shifts_four_arms.csv`; provenance in that directory's `SOURCES.md`.
    ⚠ The runner's default `PA_MODELS` is arm B's MIC model; a shimmed-`sbatch` dry run caught that
    and `PA_MODELS` was pinned, then re-verified in the queued job's own `scontrol` export.
    - **The gate**, against this model's own `eval_scores.npz` (`y_prob` -> logit): n = 1,376,
      median |diff| **0.0327**, sign agreement **98.04 %**, Pearson **0.9907**; the same gate reads
      **2.7425** / **81.25 %** / **0.7815** when deliberately pointed at the k6 binary checkpoint.
    - **Numbers of record, from `node_substitution_shifts_four_arms.csv`.** `contrast` = fraction of
      the hit pool with `delta_score < 0` minus the same fraction of the none pool; `group` is *gyrA*
      carriage in all twenty runs, so for the other nineteen nodes this is a specificity control, not
      a per-node genotype test. At ***gyrA* (1762)**: arm B MIC **+0.028**, k6 binary **-0.497**,
      k6 MIC **+0.383**, unthinned binary **+0.658**. At ***parC* (2204)**: +0.093, **-0.375**,
      **+0.257**, +0.087. Rank of *gyrA* among the twenty by `contrast`: 7, **20**, **1**, **1**;
      of *parC*: 4, **19**, **2**, 5. Median `contrast` of the other sixteen nodes in every arm is
      between -0.038 and -0.007. `base_score` AUROC on the 1,451 recipients: 0.8512, 0.8146, 0.8302,
      **0.8684**; `base_score` range in the binary arms -1.180..+3.739 and -4.025..+9.367.
      Unthinned binary *gyrA*: median delta hit **-2.19e-05** (92.86 % down) against none
      **+1.19e-06** (27.06 % down); no flips on any node except *mexZ*, which flipped 12.
    - **What it settles:** two binary models trained on the same labels disagree in direction on the
      identical perturbation, so **loss function is not what separates the arms**. It does not say
      what the k6 binary checkpoint is doing differently. ⚠ fp32, as the other three arms. No test,
      no null, no p-value, no swap-size statistic, and **no conclusion is drawn here**.
  - **Integrated gradients on the k6 censored-MIC cipro model** (David, 2026-12-14: *"Yes, lets run
    IG on k6 to compare."*). SLURM **54624774** `pa-attr-ciprofloxacin`, array 0-19, **all 20
    COMPLETED**; smoke **54611670**; GPU a100 x1 per task, cpu=8 mem=32G 03:00:00 `short_gpu`,
    account `jlees`, code `b68fe16`, checkpoint `…/sketchlib_prune_k6/models/censored_interval/
    ciprofloxacin` (`checkpoint-4750`). Method identical to arm B: integrated_gradients, cohort-mean
    baseline, 200 steps, fp32, internal batch 4. Cohort: the committed **300-genome**
    `attribution_cohorts/ciprofloxacin.csv`, a strict subset of arm B's 1,452. Local
    `results/IG_attribution/psa/k6_mic/` (300 parquets md5-verified 300/300); provenance in that
    directory's `SOURCES.md`.
    - ⚠ **Arm B's IG was a CSD3 run.** Its baseline manifest records `/rds/project/rds-4k08a2yyQLw/…`,
      which is why the first smoke failed in 8 s on `check_baseline_store`. The manifest was not
      edited; the baseline was rebuilt on Codon (SLURM **54610649**) and is **bit-identical** to the
      CSD3 one - `torch.equal` True, max elementwise |diff| **0.000e+00**, over 1,225 genomes and
      7,576,329 proteins. So the CSD3 and Codon copies of `esm_with_pseudogenes` hold identical data
      across 7.58 M protein vectors, and both arms are measured from the same origin.
    - **The check stage**: 300/300 done, 0 stale, 0 failures, 273 s/genome median, **|completeness
      error| max 0.0069**. Aggregated with arm B's own `build_per_genome_node_raw.py` unchanged:
      **1,855,095 rows, 0 unmapped proteins** - the same row count, genome set and (genome, node)
      key set as arm B on the same 300, so both arms read the same 8,860 nodes (>= 20 of 300).
    - **Numbers of record, from `ig_node_summary_armB_vs_k6_cohort300.csv`.** Global median |attr|
      per genome x node: arm B **5.974e-04**, k6 **6.793e-04**. ***gyrA* (1762)**: arm B median
      |attr| 1.144e-03, **rank 3,393 / 8,860**, 1.92x global; k6 7.898e-04, **rank 4,582**, **1.16x**.
      ***parC* (2204)**: 5.733e-04 rank 5,529 -> 4.999e-04 rank 6,701. ***gyrB* (3116)**: 9.088e-04
      rank 3,937 -> 1.124e-03 **rank 3,316**. *gyrA* and *parC* each fall ~1,180 places; *gyrB* rises
      621.
    - **No dual hump in either arm**, node 1762 by ARDaP *gyrA* genotype (hit 144 / none 155):
      arm B hit median -6.495e-04 / none -1.628e-03, separation **0.329 SD**; k6 hit **+8.156e-04** /
      none **+4.869e-04**, separation **0.130 SD**. AUROC of (-attr) for hit vs none: **0.3990** and
      **0.4012**. k6 puts 107 of 144 hit and 107 of 155 none in one bin of 12 over [-0.01, +0.01].
      ⚠ **The sign reverses between arms** - frac > 0 at *gyrA* is 0.197 (arm B) against 0.813 (k6),
      the same direction reversal the substitution arms show.
    - **The *gyrA* neighbourhood**: in arm B *serC* PA3167 outranks *gyrA* (2,897 vs 3,393); in k6
      *gyrA* leads its own block (4,582 vs 5,220) but the whole PA3163-PA3173 block fell and *gyrA*
      sits at the 52nd percentile of 8,860.
    - **IG against substitution, per genome, same model and same 300 genomes** (`delta_score` is
      after - before, so agreement means a **negative** correlation): arm B Pearson **+0.498**
      / Spearman **+0.215**; k6 Pearson -0.078 (p=0.18) / Spearman **-0.152** (p=8.5e-03). On k6 the
      hit pool is IG +8.156e-04 (84.7 % positive) with substitution -1.633e-05 (90.3 % negative).
      ⚠ The two methods' magnitudes differ ~100x and no test compares the two arms' correlations.
    - No null, no permutation, no multiple-testing family, and **no conclusion is drawn here**. Every
      arm B figure above is recomputed on the same 300 genomes; the 1,452-genome numbers are not quoted.
  - **IG with a per-Nuna-node susceptible baseline — the determinants separate from wild type where the
    cohort-mean baseline said nothing** (2026-12-17). David's design (2026-12-16): *"We should run IG where the
    baseline for each gene is the nuna node with sensitive - just like substitution"*; gate at **20** single-copy
    susceptible donors; below it the slot is **held at its own value** so it has no gradient (*"so that we are
    assessing all the others. This is a good first pass for the IG effects on the core genes for variants"*).
    His first choice, a zero vector below the gate, does not integrate: `bacformer.embeddings.norm1` is a LayerNorm
    applied first, so `f(ax) = f(x)` and the integrand goes as 1/a from a zero endpoint. 15-55 zero slots of ~6,200
    were enough to fail the completeness guard on 3 of 4 smoke genomes (0.063, 0.079, **0.514** absolute); `hold`
    and `cohort_mean` both return ~1e-6, better than the cohort-mean baseline's own 1.1e-05.
    - **Artifact** `…/attribution_node_wt/baseline/node_susceptible_ciprofloxacin.pt` (job **56927712**, code
      `7593485`): 2,669 susceptible donor genomes, 59,599 nodes, 39,826 with a reference, **14,509 at the
      20-donor gate**, donor bank (14509, 20, 960) with 0 NaN. *gyrA* 2,663 donors, *parC* 2,658, *gyrB* 2,649.
      Model-independent, so both arms use the identical reference.
    - **Runs**: SLURM **57125041** (arm B censored MIC) and **57125062** (k6 thinned censored MIC), array 0-19,
      all COMPLETED, code `204a4d3`. `check` on both: **300/300 done, 0 stale, 0 failed, |completeness error|
      max 0.0000**; 276 and 278 s/genome. Aggregation reproduced 1,855,095 rows over 300 genomes, 0 unmapped.
    - **The three determinant nodes by ARDaP genotype, same 300 genomes throughout**, as a ratio of the node's
      median |attr| to that run's global median |attr| per node (`determinant_nodes_2x2_by_genotype.csv`):

      | gene | baseline | arm B hit / none | k6 hit / none |
      |---|---|---|---|
      | *gyrA* (1762), n 144 / 155 | cohort-mean | 1.46 / **2.78** | 1.31 / 0.98 |
      | | **node-wt** | **3.26 / 0.26** | **3.03 / 0.23** |
      | *parC* (2204), n 98 / 202 | cohort-mean | 0.87 / 0.99 | 0.59 / **0.80** |
      | | **node-wt** | **1.36 / 0.24** | **3.74 / 0.23** |
      | *gyrB* (3116), n 15 / 284 | cohort-mean | 1.02 / **1.52** | 1.40 / **1.69** |
      | | **node-wt** | 2.86 / 0.26 | 0.72 / 0.12 |

      Under the cohort mean the wild-type pool is the **larger** of the two at *gyrA* (arm B), *parC* (k6) and
      *gyrB* (both) - the contrast is absent or backwards. Under the node-wt baseline every hit pool exceeds its
      own none pool, by 5.6x to 16x.
    - **Signed medians and the fraction the model reads as raising MIC**, node-wt (`determinant_node_ig_by_genotype.csv`):
      k6 *gyrA* hit **+2.060e-05, 90.3 % positive** against none +2.096e-07, 56.8 %; k6 *parC* hit **+2.539e-05,
      94.9 %** against none +5.273e-07, 60.9 %; k6 *gyrB* hit +4.362e-06, 80.0 % against none -2.372e-07, 38.0 %.
      Arm B is weaker and inconsistent: *gyrA* hit +1.107e-05, 70.1 %; *parC* hit +4.794e-06, 68.4 %; ***gyrB* hit
      -6.559e-06, 33.3 % positive** - the wrong direction, on 15 genomes. k6 is the arm whose signs agree across
      all three genes, the same ordering the substitution arms gave.
    - ⚠ **The within-genome rank is still not top.** Even in mutants *gyrA*'s median |attr| rank is **1,633 / ~6,200**
      (arm B) and **1,688** (k6), about the 73rd percentile and ~3x the median gene; best across 144 mutant genomes
      is rank 288 and 742. What sits above it (`top10_nodes_2x2.csv`) is rare accessory nodes carried by **1-18 of
      the 300** genomes, median |attr| 0.27-1.33 - four to five orders of magnitude above *gyrA*'s 2e-05. The pull
      toward rare, divergent genes survives the change of baseline, though the top value falls (2.22 -> 1.33).
    - **The free one-step comparator** `(x - b).grad f(x)` tracks IG at these nodes: k6 *gyrA* hit median
      +1.653e-05 against IG's +2.060e-05, *parC* hit +2.015e-05 against +2.539e-05 - same sign, same ordering,
      ~80 % of the magnitude.
    - Descriptive only: counts, medians, quartiles, fraction positive, within-genome rank. **No test, no null, no
      p-value, and no conclusion drawn.** Provenance `results/IG_attribution/psa/node_wt_baseline/SOURCES.md`.
    - **The screen's gates are now one tracked config, and the division is on a signed-log scale — v0.4**
      (2026-12-17). ⚠ **Superseded by v0.5 below** (2026-12-18) on the effect size, its floor and the node
      universe. The division, the computed gates and the BH family are unchanged and still described here; the
      hit sets quoted in this block are **v0.4's** and are no longer of record. `--effect-size mean
      --floor-percentile 95` reproduces them. David's two decisions: *"Use the global median."* and *"yes, use the BH minimum of 27. That is
      helpful."*, after *"they are mixing multiple differently defined filters that were applied in different
      places. A complete mess."* The screen moved out of the git-ignored `results/` tree into
      `src/bacpredict/engine/explain/variant_group_screen.py`, with **every threshold in
      `src/bacpredict/engine/explain/attribution_config.py`**; the old path is a shim, so every `SOURCES.md`
      provenance line still runs. 25 new tests.
      - **Three gates, three jobs, separated.** The substitution gate (20 single-copy susceptible donors) is a
        **count** on the **donor pool**, because a mean of k vectors is as stable at 300 genomes as at 7,183 — it
        is one number for IG and for substitution, both of which substitute a susceptible wild type. The power
        floor is a **count** on the **attributed cohort**, computed. The old node-relevance floor is **removed**:
        both arms must reach the power floor, so the carrier pre-filter is twice it and is derived.
      - **`--min-carriers 16` and `--arm-fraction 0.01` are gone.** The 16 was ~1% of a 1,650-genome cohort
        applied unchanged to a 300-genome one, where it is 5.3%. The 1% rule admitted arms of 4, whose **best
        possible p is 0.180** — un-passable, while still counting as a test. BH now corrects over the tested
        family, which is legitimate because arm size comes from a division of the attributions and never sees the
        label.
      - **The floor is computed, not chosen:** `min_arm_for_significance(300, 196, n_tests=20,354) = 29`, the
        smallest all-resistant arm whose one-sided Fisher p reaches `0.05 / n_tests`. It is set by the resistant
        fraction, not by N — 27 at both n=300 (65.3% R) and n=1,393 (63.3% R) over 9,405 tests — so the whole
        holdout buys **power per test, not coverage**: the BH-detectable prevalence falls 9.0% → 1.9%.
        ⚠ The 29 differs from the 27 David approved only because `n_tests` is now the filter-free node universe
        (20,354) rather than the 9,405 that `--min-carriers 16` happened to leave. `--arm-floor 27` pins it.
      - **Where the determinants land at the new defaults** (same 300 genomes, node-wt baseline, 6,520 nodes
        divided, carrier pre-filter 58; `{armb,k6}/screen_v04/ciprofloxacin_node_variant_group_test.csv`):

        | | arm B (4,951 in family, 21 significant) | k6 (4,948 in family, 40 significant) |
        |---|---|---|
        | *gyrA* 1762 | **rank 1**, p 1.77e-11, padj 8.74e-08, arm 97 (88R/9S) | **rank 1**, p 8.75e-20, padj 4.33e-16, arm 124 (116R/8S) |
        | *parC* 2204 | **rank 15**, p 8.31e-05, padj 2.47e-02, arm 73 (61R/12S) | **rank 2**, p 4.28e-15, padj 1.06e-11, arm 111 (102R/9S) |
        | *gyrB* 3116 | rank 3,494, arm 278 — outside the family | rank 503, arm **20** — below the floor, outside the family |

        *gyrB* leaving the family is the power floor working as designed: its ARDaP variant group is 15 of the
        300 genomes (5.0%), below the 29 an arm needs here. At 1,393 holdout genomes it would be ~70.
      - ⚠ **Still fails the effect-size floor**, both models, every determinant — `hit` is False for all three.
        `EFFECT_SIZE_FLOOR_PERCENTILE` (p95 of the upper-cluster mean) is **not settled**; David deferred it
        until the division was fixed, and it is now the only thing between *gyrA* and a hit.
      - **Reproduction check**: `--transform none --arm-floor 4 --min-carriers 16` reproduces v0.3 through the
        moved module with all eleven per-node columns byte-identical over 9,405 nodes.
      - **Figures at the v0.4 gates** (2026-12-17), `results/IG_attribution/psa/node_wt_baseline/figures_v04/`,
        written by `plot_node_wt_screen_v04.py` in that directory; the v0.3 set in `figures/` is untouched. The
        gates printed on each figure are read from the run's own summary JSON, so a figure cannot disagree with
        the run it draws. ARDaP genotype is a **colour only** — the division is unsupervised. The three genotype
        tables are now in `node_wt_baseline/ardap_groups/`, out of the session scratchpad.
        - The x axis is symlog with **linthresh 1e-7**, *not* the arcsinh scale `s`: a third to a half of each
          determinant's carriers fall inside ±s (6.5e-06 arm B, 6.9e-06 k6), so one linear bin that wide flattens
          the structure. ±s is drawn as a shaded band. Cuts and means are raw units — `divide_nodes` maps the cut
          back with `sinh`.
        - They answer both of David's readings of the v0.3 figures directly: at *parC* the v0.4 cut falls in the
          valley between the ARDaP-none mode (~1e-6) and the hit mode (~2e-5), with the v0.3 cut drawn as a
          dotted line out at ~5e-4; the ten top-effect nodes are bimodal **across zero** and the v0.4 cut now
          sits in their trough.
      - **Where the determinants sit in the effect-size distribution, v0.4**
        (`node_wt_baseline/determinant_placement_v04.csv`): both are near the **mode** of family D, not its tail,
        while carrying the two smallest p values in the screen. arm B *gyrA* effect 4.88e-05, 72.7th percentile,
        floor ÷ effect 8.1×; arm B *parC* 1.75e-05, 39.3, 22.6×; k6 *gyrA* 2.68e-05, 56.0, 16.1×; k6 *parC*
        3.86e-05, 68.1, 11.1×.
      - **What the five k6 hits are, beside the two determinants**
        (`node_wt_baseline/hits_vs_determinants_v04.csv`; cohort base rate 65.3 % R). Nodes 4610, 4330, 4178,
        3578, 1210 have upper arms of 109–235 of ~300 carriers at **71.5–78.0 % R**; *gyrA* splits off 124 at
        **93.5 %** and *parC* 111 at **91.9 %**. Descriptive only — no test was run on those two groups and no
        claim is made that they are different kinds of node.
      - **Node prevalence, for the gene-presence/absence question** (`k6/ciprofloxacin_per_genome_node_raw.parquet`,
        300 genomes, 20,354 nodes, 1,855,095 carrier pairs). Only **6,524** nodes clear the carrier floor of 58,
        so **68 % of the nodes these genomes carry are invisible to the screen on rarity alone**. 6,020 nodes are
        held at zero for want of 20 susceptible donors, but only **4** of those are above the carrier floor: the
        two gates barely overlap. Forwards per genome by prevalence band — core > 99 % 3,986; 50–99 % 1,495;
        10–50 % 441; **< 10 % 261**. ⚠ Those are pass counts, not a measured runtime.
    - **Gene presence/absence as a principled ablation gate (David, 2026-12-17).** He asked for the cut to come
      from data rather than an arbitrary 10 %: reduce every Nuna node to a 1/0 carriage indicator and regress it
      on the cipro label. **A single binary feature's logistic head is a monotone transform of the feature, so
      its AUROC *is* the indicator's AUROC** — one 2×2 table per node, no fit. Run over all 69,512 nodes on three
      cohorts from `results/IG_attribution/psa/inputs/nuna_assignments_L7n00.parquet` (55,784,461 rows, 9,044
      genomes, **0 multi-copy pairs**) and the k6 cipro split table. Tables and provenance:
      `results/IG_attribution/psa/presence_absence/`. Descriptive — no test, no null.
      - **The envelope is two-sided.** Maximum achievable |AUROC − 0.5| by prevalence, k6 train (n=2,429,
        1,480 R): `>99.9 %` 0.0011 · `99–99.9 %` 0.0126 · `95–99 %` 0.0638 · `90–95 %` 0.1254 · **`<1 %` 0.0126**.
        The ceiling under 1 % prevalence equals the ceiling at 99–99.9 %, so a marginal-AUROC criterion excludes
        the rare accessory genes ablation exists to reach just as firmly as the core ones.
      - **Highest prevalence reaching a given observed |AUROC − 0.5|**, k6 train (k6 test_thinned in brackets):
        `≥0.05` **86.95 %** [88.92 %] · `≥0.075` 76.00 % [79.29 %] · `≥0.10` 55.50 % [49.47 %] · `≥0.20` **none
        anywhere**. Largest observed gain: 0.1587 (node 5707, 36.5 % prevalence) in train, 0.1741 (node 6014)
        in test. So the empirical *x* is around 90 %, an order of magnitude above the arbitrary 10 %.
      - **Sanity**: the canonical determinants have no presence/absence signal at all, as core genes must —
        gyrA 1762 **0.5008**, parC 2204 0.4996, gyrB 3116 0.5003, parE 708 0.4993.
      - **The five k6 (300-genome) screen hits are not presence/absence phenomena**: 4610, 4330, 4178, 3578, 1210
        sit at 97.9–99.9 % prevalence with AUROC 0.4919–0.4999.
      - **mexZ 5315 is the counterexample to a low cut**: 90.33 % prevalence, AUROC **0.4604** — absence predicts
        resistance, consistent with the known *mexZ*-loss / MexXY mechanism, and it is the one node whose
        substitution flipped predictions. A 10 % or 50 % cut excludes it.
      - **Ablation cost**, 758-genome cohort (forwards/genome = carrier pairs; GPU-h estimated at the measured
        0.52 s/forward from the substitution runs): prevalence ≤ 10 % → 18,978 nodes, 264 fwd, **29 GPU-h**;
        ≤ 50 % → 21,137, 683, 75; `n_absent ≥ 27` → 21,754, 1,196, 131; `n_absent ≥ 27` **and** `n_carriers ≥ 27`
        → 5,384, 1,088, 119; every carried node → 26,737, 6,149, 673.
      - ⚠ **Open — David's call.** Whether the gate is a prevalence cut at all, or an `n_absent` floor: what makes
        an ablation valid may be that absence is a state the model has seen, not that carriage carries marginal
        AUROC. `min_arm_for_significance(758, 468, n_tests=26_737) = 27`.
    - **The thinned-k6 retained holdout (2026-12-17) — IG complete, GradientSHAP running.** Cohort
      `src/bacpredict/apps/pa/attribution_cohorts_thinned_k6/ciprofloxacin.csv`: the **758** holdout genomes with
      `thinned_keep == 1` (290 S / 468 R, 271 STs), because the k6 arm thins train and validate but not the
      holdout, and the screen's Fisher test counts carriers as independent. Both run from the Codon worktree at
      `6b97cfe` against `thinned_random_holdout/psaonly/sketchlib_prune_k6/models/censored_interval/ciprofloxacin`
      with the same node-wt baseline, `--below-gate hold`, fp32, displacement comparator on.
      - `58484366` **IG — all 51 tasks COMPLETED**, 1:00:24-1:05:05 each, code `3a986e4`, →
        `attribution_thinned_k6_mic_retained/ciprofloxacin_ig_fp32_node_hold_thinned_k6/`.
        `check`: **758/758** done, 0 stale, 0 not done, 0 failed; s/genome median **275** (max 362);
        ms/protein median 44.5; proteins median 6,167; `f(baseline)` min −4.3025 max +8.1298 sd 2.7536;
        **|completeness error| max 0.0000**. Copied back at tar md5 `22255653766197692a3f59042b8f7f84`,
        matching on both sides; aggregation (`build_per_genome_node_raw.py`, unchanged) gave **4,661,032
        rows over 758 genomes, 0 unmapped proteins**. Provenance:
        `results/IG_attribution/psa/node_wt_baseline/k6_thinned758/SOURCES.md`.
      - `58498795` **GradientSHAP — all 51 tasks COMPLETED**, 9:01-11:10 each, 20 draws, `random`, →
        `…/ciprofloxacin_shap20_random_fp32_node_hold_thinned_k6/`. `check`: **758/758**, 0 stale, 0 failed;
        s/genome median **40** (max 53); ms/protein 6.4. Copied at tar md5
        `36aa5cf6b52a7c93ee2d1dc60480864e`, matching; aggregation gave the same **4,661,032 rows over 758
        genomes, 0 unmapped**. **~8 GPU-h against IG's ~53 — 6.5x cheaper** on the same cohort; the
        arithmetic that sized the wall (28 s/genome) was low by 1.4x. Provenance:
        `results/IG_attribution/psa/node_wt_baseline/k6_thinned758_shap/SOURCES.md`.
        ⚠ **There is no completeness check and there cannot be one**: GradientSHAP takes one random alpha
        per sample, so the per-genome identity IG passes at |error| max 0.0000 does not exist here.
        `f(baseline)` is also a different quantity — a per-sample draw from the 20-donor bank, not the fixed
        consensus (SHAP min −3.6057 max +7.2014 sd 2.2554; IG on the same genomes −4.3025 / +8.1298 / 2.7536).
      - **GradientSHAP reproduces IG on the determinants, slightly stronger** (same screen settings; family
        7,223, 235 padj < 0.05, effect floor p95 = 0.002082, 10 hits). gyrA **rank 1**, padj **5.596e-39**
        (IG 1.501e-34), arm 270 (249 R/21 S); parC **rank 2**, padj **2.916e-27** (IG 4.750e-25), arm 236
        (213/23); gyrB rank 536 (IG 1,260), p 1.307e-02, padj 1.761e-01 — inside the family under both,
        significant under neither. ARDaP concordance also marginally better: gyrA precision **0.933** /
        recall 0.743 (IG 0.922 / 0.735), parC **0.801** / 0.879 (IG 0.777 / 0.874), gyrB 0.135 / 0.250.
        Both determinants still fail the p95 effect-size floor.
      - ⚠ **The two methods agree on the determinants and on effect size, and much less on everything else.**
        Over the 6,872 nodes in both families: Spearman on −log10 p **0.634**, on the upper-cluster mean
        **0.937**. The significant sets overlap **80** of IG's 254 and SHAP's 235; the hit sets overlap
        **4** of 10 each (1459, 4519, 5315 *mexZ*, 6773). Observation only — no test of the difference. ⚠ Its wall
        is **arithmetic, not measured**: IG's 278 s/genome ÷ 200 steps × 20 draws ≈ 28 s/genome, ×15 a shard ≈ 20
        min, ×3. The smoke `58489365` could not inform it — SLURM put its start 15 h out, behind the IG array
        itself — and is left queued as a free check. A resubmit resumes; finished genomes are skipped.
      - ⚠ **Annotated hit lists — the one ARDaP ciprofloxacin determinant among any hit is found by IG and
        missed by GradientSHAP** (`results/IG_attribution/psa/node_wt_baseline/figures_shap_vs_ig/`, built by
        `annotate_and_plot_shap_vs_ig_hits.py`; `known_cipro_determinant` is true only where ARDaP tags that
        node `CIP*` — 49 catalogue rows over 19 nodes). **IG hits: 1 of 10** — **3578 *mexR* / PA0424**, the
        MarR-family repressor of MexAB-OprM, ARDaP tag `CIPi`, rank **5**, padj **2.058e-06**, effect 0.0852,
        upper arm 313 (74.4 % R); under GradientSHAP the same node is padj **0.531**, rank 1,429, **not
        significant**. IG also finds 4330 *mexS* / PA2491 (padj 0.0197; SHAP 0.563) and 5006 *ampD* / PA4522
        (0.0402; SHAP 0.927). **SHAP hits: 0 of 10** — its own exclusives are 5396 *oprD* / PA0958 (padj
        0.0392, rank 206; **IG padj 1.000, rank 3,438**), 2081 *cirA* / PA3790 (9.868e-05, rank 16; **IG padj
        1.000, rank 3,628**), 7213 *hemK*, 6372 *hsdM*, 1095 *malT*, 3868 *wspF* (not in IG's family D).
        Shared hits: 5315 *mexZ*, 4519, 1459 *dusA*, 6773 *hisF*. ⚠ Descriptive — no test compares the two
        methods, and nothing here establishes that either exclusive is real.
      - **Top 20 significant under both methods** (of 80; ordered by the worse of the two padj) —
        `top20_significant_in_both_annotated.csv`. gyrA and parC are 1 and 2 in both and are the **only two
        ARDaP CIP determinants in the list**; the next eighteen are 4988 *pbpC*, 3395 *ycjU*, 2622 *rhaT*,
        5355 *pchF*, 2664 *speE*, 2693 *lysR*, 1228 (PA0940), 3567 *ftsE*, 5226 (PA2075), 2324 *menH*,
        6773 *hisF*, 1052 *feoC*, 4832 (PA0631), 3170 *tpx*, 4559 *dksA*, 2467 *amiE*, 5533 (phage tail),
        5108 *pvcB*. Most divide a large arm at a base rate near the cohort's (64–72 % R upper); 3567 *ftsE*
        splits off 30 genomes at **96.7 % R** and 6773 *hisF* 44 at 93.2 %.
      - **The division's shape, per node** (`top10_{shap,ig}_hit_histograms.png`,
        `determinant_histograms_{shap,ig}.png`). Under the susceptible baseline a node's per-genome
        attribution is **bimodal across zero** — a negative mode and a positive mode — and the k-means cut
        falls between them for the determinants and for the large-arm hits (gyrA upper 270 at 92 % R against
        a lower arm at 45 %; parC 236 at 90 % against 49 %). Three SHAP hits are instead a **right-tail
        capture**: 1095 *malT* upper n=**27**, exactly the arm floor; 3868 *wspF* 32; 6773 *hisF* 44. The
        three determinants appear in neither hit figure — they fail the p95 effect-size floor — so they have
        their own panel.
      - `PA_DEPENDENCY` was added to `run_pa_attribution.sh` for this (`6b97cfe`): a `--dependency` expression
        passed through to every job an invocation submits. Scheduling only — no dependent run reads another's
        output.
      - **Screen v0.4 on the 758, numbers of record** (`k6_thinned758/screen_v04/`, `--transform asinh
        --asinh-scale global-median`, arm floor **computed not pinned**). Cohort 758 (468 R, 290 S),
        26,737 nodes carried; **arm floor 27**, carrier pre-filter 54, asinh scale 6.910460177403724e-06;
        divided 8,539, family (both arms ≥ 27) **7,235**, 1,304 divided but un-passable; **254** padj < 0.05;
        effect-size floor p95 = 0.001977, above it 362, **10 hits**.

        | node | carriers | upper arm (R/S) | p | padj | rank in family | effect |
        |---|--:|--:|--:|--:|--:|--:|
        | **gyrA 1762** | 758 | **270** (245/25) | 2.074e-38 | **1.501e-34** | **1 / 7,235** | 2.608e-05 |
        | **parC 2204** | 754 | **242** (215/27) | 1.313e-28 | **4.750e-25** | **2 / 7,235** | 3.036e-05 |
        | gyrB 3116 | 755 | 65 (46/19) | 7.706e-02 | 4.422e-01 | 1,260 / 7,235 | 8.914e-05 |

        Base rate 61.7 % R; the gyrA upper arm is 90.7 % R, parC's 88.8 %. Against the 300-genome run
        (`../k6/screen_v04/`, same model, baseline and method): gyrA padj 4.330e-16 → **1.501e-34**,
        parC 1.059e-11 → **4.750e-25**, family 4,948 → 7,235, significant 40 → 254, hits 5 → 10.
        **gyrB is now inside the family** (arm 65 ≥ 27, where its arm of 20 on 300 was below the floor) and,
        given that power, does **not** separate. Both determinants still fail the p95 effect-size floor,
        which is still David's undecided call. The ten hits by upper-cluster mean: 5315 (*mexZ*), 3578, 4519,
        1459, 6773, 6095, 5006, 4330, 8109, 6043 — two (3578, 4330) were hits on 300, and **mexZ 5315 is a hit
        for the first time** (padj 2.540e-03).
      - **The unsupervised division against the ARDaP genotype, same 758 genomes** — upper arm (k-means on the
        signed-log attribution, no genotype used) vs "carries any CIP-`r` variant in this gene": gyrA
        **precision 0.922**, recall 0.735 (249 of 270 upper-arm genomes are ARDaP hits; 339 hits in cohort);
        parC 0.777 / **0.874** (215 hits); gyrB 0.138 / 0.321 (28 hits). ⚠ Descriptive — no test of the
        concordance itself.
    - **The effect size is the geometric mean of the upper arm, the universe is restricted to common genes,
      and the floor is p50 — v0.5, the method of choice** (2026-12-18). David's three decisions, in order:
      *"Using the kMean as the effect size is very biased ... A much better measure of the effect size is
      probably the geometric mean in the high group?"*; *"lets restrict to core and soft core ... Just restrict
      whole analysis to > 95% prevalence"*; *"The 3 hits is purely an artefact of our cutoff of p95 of the
      geometric mean. That is an arbitary cutoff. I think we can use a cutoff of p50."* The screen is still
      `src/bacpredict/engine/explain/variant_group_screen.py`, every threshold still in
      `attribution_config.py`; `--effect-size mean --floor-percentile 95` reproduces v0.4 exactly and
      `--transform none --arm-floor 4 --min-carriers 16` still reproduces v0.3. 7 new tests (181 pass).
      - **Why the v0.4 floor was wrong, measured three ways** (full universe, k6, node-wt baseline;
        `k6/screen_v04/ciprofloxacin_effect_size_statistics.csv`). *(i)* The arithmetic mean is an outlier
        statistic: at *mexS* the top five genomes hold **99.9 %** of the upper arm and mean/median = 2,581; at
        *mexR* 86.9 %; at *mucA* 85.9 %, where the largest value belongs to a **susceptible** genome. *gyrA*,
        by contrast, is mean/median 1.1 with 9.6 % in its top five — small but uniform. *(ii)* The magnitude
        axis was largely a **prevalence** axis: Spearman ρ against carrier count −0.394 to −0.404 over the full
        family, and SHELL nodes were 18 % of that family but **78 %** of everything above the p95 floor, while
        SHELL has the *lowest* significance rate (0.22 % against CORE 0.93 % and SOFT_CORE 0.97 %).
        *(iii)* Within the restricted universe, magnitude and association are **independent**: ρ against
        −log10 p is −0.017 (arithmetic mean) and −0.019 (geometric mean), neither significant (p = 0.27, 0.21).
        A p95 floor on an independent axis therefore intersects the significant set at random.
      - **The restriction is applied to the input, not inside the screen**, because every gate depends on the
        node universe — the arm floor is sized against `alpha / n_nodes`, the carrier pre-filter follows from
        it, BH runs over the family, and the floor is a percentile of it. Cut: Nuna catalogue prevalence
        > 95 %, i.e. SOFT_CORE (95.0–99.0 %) + CORE (99.0–100 %), verified against
        `annotation/pa9k_locus_names.csv` (SOFT_CORE min 95.002 %, CORE min 99.005 %; 0 of 20,354 cohort nodes
        lacked a catalogue row). Universe **20,354 → 5,226**; arm floor 29 → **26**, carrier pre-filter 58 →
        **52**, asinh scale 6.894e-06 → **5.172e-06** (so divisions move slightly — *mexS*'s 2×2 goes
        161/61/34/42 → 135/46/60/57); family 4,948 → **4,224**; BH-significant 40 → **36** (11 left, 7 joined,
        mostly CORE nodes crossing the boundary; PA4311 padj 0.048 → 0.062). Prevalence is organism-specific,
        so the engine does not define it.
      - **⛔ NUMBERS OF RECORD — PsA ciprofloxacin, k6 thinned censored-MIC model, node-wt baseline, v0.5.**
        Read from `results/IG_attribution/psa/node_wt_baseline/k6/screen_v05_core95/` —
        `ciprofloxacin_node_variant_group_test.csv` and `ciprofloxacin_variant_group_summary.json`. Cohort 300
        genomes (196 R / 104 S), 1,558,316 (genome, node) rows, 5,226 nodes carried, 5,223 divided, family
        4,224, **36 BH-significant** (largest passing raw p 4.164e-04), geometric-mean floor **p50 =
        8.627e-06**, 2,112 above it, **12 hits**. Ordered by Fisher p — the evidence orders them; the effect
        size says how hard the model leans:

        | node | gene | PA | p | padj | %R up | %R lo | OR | geomean | rank | OR within ST | p | STs |
        |---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
        | 1762 | ***gyrA*** | PA3168 | 4.27e-20 | 1.80e-16 | 93.6 | 45.4 | 17.59 | 2.25e-05 | 468 | **12.78** | 1.0e-07 | 25 |
        | 2204 | ***parC*** | PA4964 | 1.24e-15 | 2.62e-12 | 92.0 | 49.2 | 11.93 | 2.60e-05 | 367 | **5.96** | 7.1e-06 | 22 |
        | 4610 | PA2358 | PA2358 | 1.30e-07 | 1.37e-04 | 72.3 | 34.5 | 4.97 | **7.14e-04** | **3** | **8.66** | 2.8e-04 | 16 |
        | 2632 | *yuxK* | PA1134 | 1.83e-05 | 7.45e-03 | 76.4 | 53.1 | 2.86 | 2.00e-05 | 577 | 2.98 | 4.1e-03 | 30 |
        | 4936 | *tam* | PA2088 | 3.69e-05 | 1.04e-02 | 78.2 | 55.6 | 2.87 | 1.28e-05 | 1,261 | 6.49 | 7.6e-05 | 24 |
        | 1386 | *azoR3* | PA3223 | 4.44e-05 | 1.10e-02 | 75.3 | 53.0 | 2.71 | 1.02e-05 | 1,717 | 1.61 | 0.186 | 31 |
        | 149 | — | PA3051 | 6.09e-05 | 1.22e-02 | 82.7 | 58.9 | 3.34 | 1.16e-05 | 1,449 | 2.23 | 0.075 | 24 |
        | 3213 | *hisJ* | PA1260 | 6.74e-05 | 1.29e-02 | 79.3 | 57.2 | 2.86 | 1.45e-05 | 1,022 | 1.97 | 0.110 | 23 |
        | 4414 | *ftsN* | PA5052 | 9.97e-05 | 1.79e-02 | 74.2 | 52.5 | 2.60 | 2.12e-05 | 524 | 1.73 | 0.170 | 29 |
        | 4853 | *migA* | PA0705 | 1.03e-04 | 1.79e-02 | 74.8 | 53.4 | 2.59 | 2.99e-05 | 292 | 2.23 | 0.033 | 26 |
        | 3578 | ***mexR*** | PA0424 | 1.66e-04 | 2.26e-02 | 78.7 | 57.8 | 2.70 | **1.10e-04** | **51** | **4.60** | 3.3e-04 | 26 |
        | 4178 | *mucA* | PA0763 | 1.91e-04 | 2.44e-02 | 71.5 | 48.9 | 2.63 | 4.59e-05 | 157 | **1.05** | **0.931** | 23 |

        `rank` is the node's position on the geometric-mean axis within the 4,224-node family. The 24
        BH-significant nodes below the p50 floor include *mexS* (4330, geomean 5.47e-06, rank 3,114), *mexB*
        (3899, 4.11e-06, rank 3,527), *algQ* (957, 1.89e-06, rank 4,076) and *dksA* (6.92e-08, rank 4,223 of
        4,224, padj 0.007) — significant divisions the model barely weights.
      - **⚠ What the two axes each mean, and what they do not.** The Fisher p says the division tracks
        resistance; the geometric mean says how far the model's logit moves with the node, and on the
        restricted universe the two are **independent**. David's reading, which the table supports: *"the model
        sees some difference in gyrA. But is not seeing it as a strong determinant of resistance. That is, it
        doesn't see that and flip its call."* PA2358 moves the logit ~32× more than *gyrA* (7.14e-04 against
        2.25e-05). ⚠ **That is a statement about output sensitivity, not about the model's priority.** Under
        this baseline the attribution is integrated from the node's **own susceptible-donor mean**, so
        magnitude = sensitivity × displacement, and a single QRDR substitution in a 924-aa GyrA displaces the
        ESM embedding very little by construction. *"The model weights gyrA lightly"* and *"gyrA's resistant
        allele sits close to its susceptible consensus in ESM space"* both predict this table and the geometric
        mean cannot separate them. Untested; testable against the upper-arm alleles.
      - **The lineage diagnostic, now in the engine** (`--stratum-column`): the Mantel–Haenszel common odds
        ratio of (arm × R/S) within ST, with its Cochran–Mantel–Haenszel p, over the strata where all four
        margins are non-zero. **A diagnostic, never a selector** — nothing in `hit` depends on it. Seven of the
        twelve hold at p < 0.05 within ST and the three strongest on evidence are also the three strongest
        within lineage; ***mucA* flatly does not** (crude OR 2.63 → **1.05**, p 0.93) and is, on this evidence,
        a lineage marker rather than a mechanism. *azoR3*, PA3051, *hisJ* and *ftsN* are also unsupported
        there, with less power. ⚠ It sees only the informative strata (~half the cohort), ST is coarse, and it
        is not corrected for multiplicity.
      - **AUROC of per-genome attribution against R/S was built, examined and dropped.** It is a restatement of
        the evidence, not an independent effect size: ρ = 0.764 against −log10 p, and the log-odds of the same
        2×2 is ρ = 0.997. Being a monotone rank statistic it also cannot see a bimodal division — PA2358 scores
        0.533 overall because the gradient *inside* its upper arm runs backwards (0.320 within the arm), while
        k-means sees the two modes; *gyrA* is monotone throughout (0.769 / 0.760 / 0.756) and *mexR* loses
        evidence to a mis-placed cut (0.713 overall, 0.743 within its **lower** arm). David: *"I've changed my
        mind on auroc. Lets drop it. The kmeans is doing a better job of seeing the bimodal changes."* It
        survives only as a column in `screen_v04_core95/ciprofloxacin_effect_size_statistics.csv`.
      - **Checks that passed.** Arms and arithmetic means recounted from the per-genome parquet against the
        node table for all 6,520 divided nodes (full universe) and all 5,223 (restricted); Fisher p recomputed
        from the recount for every histogram node and all 12 hits; `auroc()` against `sklearn.roc_auc_score` on
        300 random cases including heavy ties, 0 mismatches; the engine's v0.5 output reproduces the
        out-of-engine recompute to 1.8e-15 on the geometric mean and bit-identically on p, padj and both
        within-ST columns, with p/padj/`high_mean`/arm counts **unchanged from v0.4** — only the floor and the
        ordering moved. A latent defect was fixed in passing: the summary JSON read `bh_largest_passing_p` and
        the effect-size floor off `t` **after** it had been re-sorted and re-indexed, while the `fam`/`sig`
        masks still carried the pre-sort order, so both were silently misaligned; they are now computed before
        the sort.
      - **Figures and the hit table** under
        `results/IG_attribution/psa/node_wt_baseline/k6/screen_v04_core95/floor_p50/`:
        `ciprofloxacin_hit_table_geomean.csv` (the table above at full precision, with the 2×2 counts, band,
        carriers and informative-stratum genome count), `figures/` (the single-panel geometric-mean volcano
        with the 12 hits ringed and labelled, and a four-panel mean/median/geomean/asinh version) and
        `histograms/` (all 12). Built by `restrict_per_genome_node_to_prevalence_band.py`,
        `recompute_effect_size_statistics.py`, `plot_effect_size_statistic_volcanoes.py`,
        `plot_hit_node_ig_histograms.py` and `build_hit_table_with_lineage.py` in that tree, all ruff-clean.
    - **A reproducibility defect fixed while checking a flaky test** (2026-12-17): `attribute_genome_gradient_shap`
      seeded its draw with `hash((sample, seed))`, and Python salts `str` hashing per process, so a seeded
      GradientSHAP run did **not** reproduce across processes — contradicting its own docstring. Now
      `draw_seed()`, a blake2b of the bytes, pinned by a two-subprocess test under different `PYTHONHASHSEED`.
      Nothing of record changes: GradientSHAP has never been run.
  - ⚠ **Open with David (2026-12-13): the precision policy, and a codebase audit behind it.** He asked
    that substitution match how the model is run - bf16 - with a default config file making it explicit.
    The audit found training, evaluation and every embedding store already default to bf16
    (`finetune_amr_array.sh` `PRECISION:-bf16`, `SAVE_DTYPE=bfloat16`, `write_frozen_bacformer_protein_store`
    `--dtype bf16`, `baclm_embed`, `train_isolation_source`). fp32 survives in exactly one *purpose*:
    the perturbation diagnostics, deliberately. `engine/scripts/run_gene_attribution.sh` pins
    `DTYPE:=fp32` because "in bf16 a Kp genome sits near 7.3 where the bf16 ULP is ~0.016";
    `attribution_statistics.py` calls bf16 **unusable** there. **Measured for substitution 2026-12-13**
    by rounding the arm-B results to the bf16 grid: genomes with any measurable shift fall from
    **28,262 to 412** (1.5 %) - *gyrA* 1,426 -> **10**, *parC* 1,403 -> 4, *serC* 757 1,353 -> **0** -
    while the 18 mexZ flips survive, because the deltas are 1e-6 to 1e-5 against a bf16 ULP of
    **0.03125** at a score of 4. Three real defects also found and **not** changed, because each moves
    a number of record: `engine/concat/bacformer_genome_vectors.py:89,106` still load with
    `torch_dtype="auto"` (the banned pattern, CLAUDE.md §0.2); `gene_attribution.py`'s CLI default is
    `bf16` while its own docstring and all three runners say fp32; `engine/scripts/smoke_concat_rpob_mean.sh`
    carries the same `dtype="auto"`.
  - **Still to run:** the reverse-direction donor. The engine's review by an independent agent did not happen:
    three reviewer subagents were stopped by Opus 5.5 safeguards with a `[bio]` flag, so the conventions
    checklist was run by hand instead.
  - **Substitution is the next attribution method, and it is run over many nodes, not one** (David, 2026-12-12:
    *"the first to do is substitution. It has already been done in TB. It makes absolute sense. If that does not
    pick up anything compared to the neighbouring genes ... then we can be pretty confident it is the model. I
    wouldn't then bother trying to find other attribution methods."*). The nodes are the **frozen-Bacformer
    imputed-zero top 20**, so a determinant and its chromosomal neighbours are drawn by one rule and the
    neighbours are the control arm; the plan is
    `results/substitution/psa/ciprofloxacin/node_substitution_plan.csv` (20 nodes x 2 donor pools = 40 array
    tasks), written by `apps/pa/build_node_substitution_plan.py` from
    `.../bacformer_frozen_imputed_zero/per_node_lr_ciprofloxacin.csv`.
  - **Decision of record — the wild type is the ESM consensus over the node's syntelogues in susceptible
    genomes** (David, 2026-12-12: *"The donor pool is calculated by nuna!!! ... we are using nuna to define the
    syntelogues at each of these positions and that tells us how to calculate a wild type from ESM"*, then
    *"I would prefer the wild type to be the ESM consensus over the syntelogue set from the sensitive genomes
    only"*). Two things define it: **Nuna** says which genes are the same gene — the syntelogue set at that
    position, a statement about the genes with no phenotype in it, which is what makes a donor available for
    all 20 nodes including the 18 no catalogue names — and **susceptible genomes** say which of those copies
    are wild type, so the consensus is not diluted by the alleles being removed. The engine mode is
    `--donor susceptible` under `--nuna-node`; **one task per node, 20 not 40**; the pool is drawn from every
    split of the drug's table, as the approved plan specifies. ⚠ A pool of *resistant* genomes is deliberately
    unavailable — it would differ by lineage as well as by a determinant. I had proposed exactly that
    (`susceptible`/`resistant` means as a pair) and David rejected it; the mode was removed from
    `engine/explain/substitute_wt_protein.py` in the same session it was added (`cd61330` added it, `7f56533`
    removed it) and a test pins its absence.
  - ⚠ **The substitution runs against the CENSORED-MIC arm, not the binary fine-tune** — the model the IG runs
    attributed (`results/IG_attribution/psa/model_performance/psaonly_mic_censored_interval/ciprofloxacin_results.json`
    names its `checkpoint_dir`), so that every genome has IG and substitution side by side. The driver's default
    `PA_MODELS` pointed at `cross_species_psaonly_v2/models` and a 10-genome smoke (job `52749623`) ran against
    the binary model: everything completed, the link silently became sigmoid instead of Phi(mu/sigma), and the
    only thing that said so was each genome's base score against the IG bookkeeping — **max |diff| 4.62**. The
    default is corrected and that check is why it was caught before the array ran.
  - **The donor pool at *gyrA* node 1762**: **2,669 susceptible genomes, 2,663 contributing one copy**. Nuna's
    own reading of the node: 7,183 genomes, 55,784,461 assignment rows, 0 excluded, 0 multi-copy. Nuna also names
    one real member per node (`$AMR/.../attribution/nuna/node_representative.tsv`, 69,512 rows), which
    `--donor sample` takes unaveraged.

**Next.** E's read of record waits for the ARDaP-steered ST-disjoint split and its arm 0 / arm B models (§3.8, the
holdout's agent); then `score_ardap_arms.sh` on that design, with the final ST→stratum table. The pseudogene store's
ESM-C array finished (31/31); its `check` is queued → P4 (rung-2 checkpoints scored on it) → D2 (the baseline over the
1,225) → D3 (GPU smoke).
**For David:** how to stage the read-mode run (cost above); whether the D1 attribution cohorts move from rung 2's random
holdout to the ST-disjoint one. (The 722 out-of-cohort ARDaP genomes are being typed by the holdout's agent.)

**Caveats.**
- **⚠ ARDaP's 102 "external" validation isolates are not external to us** (checked 2026-11-29 on CSD3). CABBAGE v2
  ingested them under the ARDaP paper's own PMID (38849863, disk diffusion). **99 of the 102 are in the v2 QC-pass
  cohort** (all BakRep assemblies), and per drug **~70 % are in rung 2's train split** — e.g. ciprofloxacin
  62 train / 13 validate / 11 holdout of 86 labelled. Our labels agree with the paper's Table S2 on **every**
  isolate both label R or S (AMK 97/97 … MEM 92/92; isolates the paper calls I are absent from our tables). The other
  three: SAMN21352622 is in CABBAGE but not the QC-pass cohort; AUS205 (SAMN07423915, `GCA_003839985`) and AUS134
  (SAMN07423967, `GCA_003839205`) are IPCD GenBank assemblies with no reads, outside our cohort. **Track B is dropped**
  (David, 2026-11-29; §6): nothing was built for it, and the comparison is made on our own holdouts in STs ARDaP's
  data never contained (*ARDaP-seen STs*, under *In flight* above).
- **The catalogue was tuned on 13 public studies** (its Global Dataset) and checked on the validation isolates above.
  ARDaP used CLSI 2022; our labels are EUCAST v15.
- Intergenic/promoter variants and whole-gene loss have no protein row, so they are invisible to protein-level
  attribution by construction; frameshift fragments become visible only through the pseudogene store.
- **An ARDaP "loss" hit is usually a functional loss, not missing coverage.** This was checked by reading the
  code: `bin/SQL_queries_DelDup.sh` at the installed 5790e0f, third query. `Function_lost_list.txt` lists every gene
  with a snpEff frameshift or stop, catalogued variant or not. That list is joined to the Coverage table on the gene
  name alone. So any oprD frameshift yields both `oprD PA0958_a loss` and `PA0958_b loss`, each tagged `MEMr, IPMr`.
  - **In the canary (batch 0):**
    - 59 of 100 genomes are called PA0958_a loss and 60 are called PA0958_b loss.
    - For 54 of the PA0958_a calls and 46 of the PA0958_b calls, no deletion interval overlaps the region.
    - Batch 0 is 100 SAMD genomes, a carbapenem-resistant-rich set: meropenem R 69/100, imipenem R 95/100.
    - Read from `…/ardap/db_8f113a9/raw/batch_0000.tar.gz`.
  - **Under ARDaP master's own call table** (the tag defect), oprD loss gives MEM R but IPM S. In the canary: MEM R
    70, IPM R 11.
  - Over the whole cohort the routes are counted under *CP-A probes* above (oprD: 2,435 functional only, 581 both,
    224 coverage only).

**Owns.** `apps/pa/scripts/{install_ardap.sh,build_pa_embeddings_with_pseudogenes.sh,run_ardap_catalogue_calls.sh,
ardap_batch_task.sh}`; `apps/pa/ardap_calls.py`; `apps/pa/ardap_calls_report.py`; `apps/pa/stage_ena_reads.py`;
`apps/pa/attribution_cohorts/`; `apps/pa/scripts/{run_pa_attribution.sh,pa_attribution_task.sh}`;
`apps/pa/{ardap_determinant_lr,compare_ardap_to_finetune,compare_label_standards}.py`;
`apps/pa/scripts/{score_ardap_arms.sh,build_pa_ast_labels_clsi.sh}`; `apps/pa/clsi_m100_ed32_paeruginosa_breakpoints.csv`;
`engine/embedding/compare_protein_stores.py`; `$AMR/tools/ardap/`;
`$AMR/processed/{protein_sequences,esm}_with_pseudogenes/` (PsA rows);
`$AMR/processed/paeruginosa_cabbage_v2/{ardap,attribution,labels_clsi_m100_ed32}/`.

**Owns — the node heads and substitution** (same layer, separate agent): `engine/embedding/{nuna_assignments.py,
write_frozen_bacformer_protein_store.py}` and `engine/embedding/scripts/bacformer_frozen_store_array.sh`;
the `NunaNodeLocator` rows of `engine/embedding/segment_locator.py`; `--segment-type node` in
`engine/segment_amr_lr/per_segment_lr.py` and the absence modes in `engine/segment_amr_lr/fit_lr.py` +
`engine/segment_amr_lr/scripts/per_segment_lr_task.sh`; `engine/explain/substitute_wt_protein.py`;
`engine/explain/build_node_susceptible_baseline.py` and the per-slot baseline / GradientSHAP / one-step rows of
`engine/explain/gene_attribution.py` (shared with §3.9's attribution agent: the `node-baseline` stage and the
per-slot flags of `apps/pa/scripts/{run_pa_attribution.sh,pa_attribution_task.sh}`);
`apps/pa/{ardap_variant_groups,build_node_substitution_plan,fit_catalogue_call_heads,
tabulate_node_genotypes_against_labels,tabulate_node_head_scores,
tabulate_node_head_scores_by_locus_distance,tabulate_node_substitution_shifts}.py`; `apps/tb/tbprofiler_variant_groups.py`;
`apps/pa/scripts/{run_pa_node_linear_heads.sh,run_pa_node_substitution.sh,pa_substitution_task.sh}`;
`$AMR/processed/bacformer_frozen_with_pseudogenes/`;
`$AMR/processed/paeruginosa_cabbage_v2/{nuna,linear_heads,substitution}/` and
`attribution_node_wt/`;
local `results/{linear_heads,substitution}/psa/ciprofloxacin/` and
`results/IG_attribution/psa/node_wt_baseline/`.

---

### 3.10 *P. aeruginosa* — the CARD (RGI) catalogue ceiling against the v2 PsA-only fine-tunes

**Status.** Ran 2026-11-29/30 on David's go-ahead ("you can run CARD"), beside §3.9's ARDaP. CARD's own tool, RGI, on
every v2 PsA genome, then the house one-hot ceiling on rung 2's split tables (§3.8, v2 PsA-only), compared genome for
genome with the fine-tunes. **Data gathered; no interpretation agreed.** Whether PsA's catalogue comparator should be
presence/absence (a) or presence/absence plus a loss-of-function channel (b) is open and is not decided here.
**⚠ These numbers belong to the current `cross_species_psaonly_v2/splits` (md5s in the ceiling's `manifest.json`).
David is drawing a new holdout (2026-11-30) and the models will be retrained, so the tables below will be superseded.**
The RGI calls are label-free and stand; only `card_rgi_pa.sh ceiling` needs rerunning against the new tables and
models.

- **RGI 6.0.8 with CARD 4.0.2**, contigs, BLAST, Perfect + Strict only (no Loose, no nudge). Env:
  `engine/ref_catalogues/pixi.toml`. CARD loaded once: `$AMR/raw/card/v4.0.2/` (README.txt holds the md5s).
- **Determinants.** A protein-homolog call is a determinant. A variant or overexpression call is one only when it
  carries a curated SNP (`SNPs_in_Best_Hit_ARO` ≠ n/a). Two grains: **family** (`AMR Gene Family`; `<ARO> (mut)` for
  variants) and **allele** (`Best_Hit_ARO`; `<ARO>:<SNP>` per SNP). A determinant belongs to a drug if CARD's
  `Drug Class` for any of its calls includes the drug's class (`card_rgi_ceiling.DRUG_CARD_CLASSES`; a review point).
  RGI's `Antibiotic` column is empty in all 553,707 rows, so membership is by class alone.
- **Estimator.** `score_onehot_frame`: StandardScaler + L2 logistic regression (C = 1), fit on FT train (validate
  unused), scored on holdout and holdout_st through `load_splits`. AUROC/AUPRC are recomputed **tie-exact**
  (probabilities rounded to 12 d.p.). On CSD3's OpenBLAS, identical one-hot rows came back one ULP apart, and AUROC
  ordered them arbitrarily: up to 0.0046 in 10 of 160 cells before the fix (`00c94bf`). ⚠ The shared
  `score_onehot_frame` still scores untied, so the Kp CARD ceilings of record may carry the same error; not checked.
- **What CARD can and cannot see in PsA — the argument, the per-ST landscape and the coverage tables are in
  [`apps/pa/RESISTANCE_DETERMINANTS.md`](src/bacpredict/apps/pa/RESISTANCE_DETERMINANTS.md)**, which is also where
  ARDaP (§3.9) and the attributions will be compared with CARD on the same cohort. Headline, measured 2026-12-01
  from `determinant_landscape/catalogue_coverage.csv` and `explained_fraction.csv`: **`ampD` has no CARD model at
  all, no `parC` model is *P. aeruginosa*-specific, and the PsA `oprD` variant model emitted 0 calls in 553,707
  hits** (why is unresolved — `gyrA`, `parE` and `ampR` variant models all fire). At a < 50 % prevalence cut,
  the share of resistant genomes carrying no drug-relevant determinant is **ATM 75.9 %, IPM 62.9 %, MEM 54.0 %,
  CAZ/FEP/TZP 44–45 %, AMK 35.6 %, TOB 28.5 %, CIP 23.0 %, LVX 20.4 %**.
  ⛔ An earlier version of this bullet listed `oprD` among what CARD "can see" in PsA. That was wrong: a model
  existing in the catalogue is not a call being emitted, and the two had not been checked against each other.

**Numbers of record.** Read from `$AMR/processed/paeruginosa_cabbage_v2/card_ceiling_psaonly_v2/ft_vs_card_ceiling.csv`
(md5 `39c226d5cd41a65309928dadad2e7a33`; `manifest.json` git `00c94bf`, `rgi_calls.parquet` md5
`394215fc0218ce9c584d29b1d2df44f9`).
- Columns:
  - FT = the v2 PsA-only fine-tune's AUROC, from its `eval_scores*.npz`.
  - ALL = the CARD ceiling.
  - HOM = the homolog determinants alone.
  - VAR = the variant determinants alone.
  - ANY = every RGI determinant of any class: a sensitivity row, not a ceiling.
- Δ = FT − ALL. The CI is a paired percentile bootstrap (1,000 genome draws).
- All values are at allele grain unless marked.

*Random holdout:*

| Drug | n (R) | FT | ALL | HOM | VAR | ANY | Δ [95 % CI] | ALL, family |
|---|--:|--:|--:|--:|--:|--:|---|--:|
| tobramycin | 1,092 (382) | 0.9406 | 0.8433 | 0.8417 | 0.5314 | 0.9199 | +0.097 [+0.071, +0.125] | 0.8455 |
| imipenem | 1,122 (694) | 0.9152 | 0.7477 | 0.7308 | 0.5408 | 0.8006 | +0.168 [+0.141, +0.197] | 0.6599 |
| amikacin | 1,200 (258) | 0.8946 | 0.7924 | 0.7811 | 0.5067 | 0.8730 | +0.102 [+0.067, +0.137] | 0.7767 |
| levofloxacin | 789 (441) | 0.8860 | 0.8870 | 0.6992 | 0.8735 | 0.8833 | −0.001 [−0.025, +0.024] | 0.8694 |
| meropenem | 1,507 (645) | 0.8809 | 0.7730 | 0.7687 | 0.5404 | 0.7969 | +0.108 [+0.085, +0.133] | 0.6923 |
| ciprofloxacin | 1,393 (882) | 0.8659 | 0.8640 | 0.6235 | 0.8464 | 0.8579 | +0.002 [−0.019, +0.023] | 0.8440 |
| piperacillin-tazobactam | 1,199 (648) | 0.8601 | 0.7888 | 0.7810 | 0.5241 | 0.8063 | +0.071 [+0.046, +0.097] | 0.7437 |
| ceftazidime | 1,472 (682) | 0.8268 | 0.7792 | 0.7539 | 0.5358 | 0.8227 | +0.048 [+0.022, +0.072] | 0.7500 |
| cefepime | 1,019 (511) | 0.8204 | 0.7684 | 0.7503 | 0.5386 | 0.8102 | +0.052 [+0.025, +0.080] | 0.7227 |
| aztreonam | 1,097 (493) | 0.7552 | 0.6756 | 0.6672 | 0.5485 | 0.7358 | +0.080 [+0.045, +0.113] | 0.5871 |

*Held-out ST155 (holdout_st):*

| Drug | n (R) | FT | ALL | ALL, family | Δ (allele) [95 % CI] |
|---|--:|--:|--:|--:|---|
| tobramycin | 113 (30) | 0.9116 | **0.2060** | 0.8964 | +0.706 [+0.518, +0.867] |
| imipenem | 106 (73) | 0.8721 | 0.6166 | 0.4938 | +0.256 [+0.110, +0.396] |
| ciprofloxacin | 123 (76) | 0.8316 | 0.8883 | 0.8953 | −0.057 [−0.153, +0.029] |
| levofloxacin | 172 (50) | 0.8305 | **0.9932** | 0.9861 | **−0.163 [−0.250, −0.086]** |
| meropenem | 207 (72) | 0.7778 | 0.7382 | 0.5140 | +0.040 [−0.034, +0.113] |
| cefepime | 182 (49) | 0.7055 | 0.5828 | 0.5265 | +0.123 [+0.014, +0.225] |
| ceftazidime | 205 (51) | 0.7031 | 0.5604 | 0.5493 | +0.143 [+0.046, +0.233] |
| amikacin | 117 (11) | 0.6792 | 0.4674 | 0.6424 | +0.212 [−0.056, +0.449] |
| aztreonam | 99 (32) | 0.6236 | 0.5560 | 0.5145 | +0.068 [−0.061, +0.200] |
| piperacillin-tazobactam | 106 (43) | 0.5559 | 0.3985 | 0.4384 | +0.157 [+0.035, +0.278] |

- **Verification (2026-11-30).**
  - Genome sets and labels: in all 160 comparisons the fine-tune and the ceiling scored identical genome sets with
    identical labels (`sets_identical`, `labels_agree`).
  - FT AUROCs: recomputed from the npz files; they equal §3.8's record for all 10 holdout and all 10 ST values.
  - Ceiling: every reported AUROC equals the AUROC of its saved probabilities (160 of 160).
  - Independent recompute: a `verifier` wrote fresh code from the definitions and read only `rgi_calls.parquet` and
    the split tables (its CSV was not kept). Of the 120 ALL/HOM/VAR cells, it matched 119 within 1e-9 and the last,
    meropenem allele ALL holdout, at 1.8e-6. n, feature counts and n_train were equal in every cell.

**Caveats.**
- The measured ceiling is a **lower bound**: a catalogue can under-call but never over-call.
- HOM and VAR are subsets of ALL, fitted separately.
- At allele grain an intrinsic allele (PDC-*, efflux components) can act as a lineage marker. Grain matters on ST155:
  tobramycin scores 0.206 at allele grain and 0.896 at family grain.
- ST155 has n = 99–207 with 11–76 R, so its CIs are wide. For amikacin, 11 R.

**Next.**
- When the new holdout and its retrained models land, rerun `card_rgi_pa.sh ceiling`, pointing `SPLITS`/`MODELS` at
  them, and replace the tables above.
- **On hold (David, 2026-11-30: "Hold on the ST check"):** which allele-grain determinants drive tobramycin's 0.206 on
  ST155. Revisit on the new holdout.
- **Hypotheses put to David, 2026-11-30 (not conclusions):**
  - The fluoroquinolone match reflects gyrA T83I/D87N carrying most of the signal (T83I alone: 0.841, levofloxacin).
  - CARD's carbapenem and β-lactam mutation models adding ~nothing (VAR 0.51–0.55) reflects resistance driven by loss
    or regulation, which CARD cannot see.
  - The tobramycin ST155 inversion is allele identities acting as lineage markers.
- Not checked: whether the Kp CARD ceilings of record carry the untied-ULP error (see the estimator bullet).
- Open, raised 2026-12-01: why the PsA `oprD` variant model emits no call. One RGI run against a genome with a
  known `oprD` truncation would say whether it is the model, our Perfect+Strict flags, or protein-level BLAST
  missing a truncation. It bears directly on the (a)/(b) choice above.

**Owns.**
- `engine/ref_catalogues/{card_rgi,card_rgi_ceiling}.py`
- `engine/ref_catalogues/pixi.toml`
- `apps/pa/{compare_card_ceiling_to_ft,determinant_landscape}.py`
- `apps/pa/RESISTANCE_DETERMINANTS.md` — the cross-catalogue write-up (CARD now; ARDaP and attribution to follow)
- `apps/pa/scripts/card_rgi_pa.sh`

### 3.11 *P. aeruginosa* — thinning the training cohort by genome neighbours (R/S concordance, then CPM)

**Status.** Designed by David 2026-12-11. The aim is to thin the PsA cohort by 10–50 %, aiming low, with CPM over
genome embeddings, and to choose how hard to thin from how well R/S calls agree inside the clusters. PsA only, no loss
re-weighting. **Step 1 (nearest-neighbour concordance) and Step 2 (the CPM sweep) have both run for meropenem and
stopped for David's read. Data gathered; no interpretation agreed.** Step 1 ran first under six measures, then under
eight: David added a second accessory/core pair at a 95 % penetrance cut (2026-12-12). The sweep then went down in k
(3, 5, 10) rather than in γ, and **Step 3, the call constraint, has run for all ten drugs with `prune` as the rule of
record, at k 3, 4, 5 and 6** — stopped for David's read. A last test on 2026-12-12 settled γ: at k 4 and 5, γ 0.85 and
0.90 give byte-identically the same partitions as γ 0.80, for every drug. Plan: `~/.claude/plans/radiant-swimming-whale.md`.

**Sampling and bias — the consolidated report, standalone and self-contained:** [`src/bacpredict/apps/pa/SAMPLING_AND_BIAS.md`](src/bacpredict/apps/pa/SAMPLING_AND_BIAS.md) — what each tier removes and what it leaves, every number cited to the artifact it was read from; slide deck (private to David) <https://claude.ai/artifact/JyxszCFqEhD52Vzwe1YxGf>.

**Numbers of record — Step 1, meropenem.** Read from `$AMR/processed/psa_genome_neighbours/concordance_meropenem.csv`
(md5 `c6f2d2823168…`; job 52240411 @ `6f02e76`, which re-ran all eight arms; arms a–f are identical to the six-arm
job 52162216 @ `36923f1` to every printed digit), on the PsA rows of
`pseudomonadales_st_disjoint_ardap/splits/meropenem_split.csv` (md5 `2a9a5fdf…`): 1,600 held-out genomes (705 R)
against 4,920 train genomes (2,252 R); `validate` not used. For each held-out genome, the share of its nearest train
genome(s) carrying its call. Chance (a random train genome) = 0.505.

| arm | measure | concordance | among R | among S |
|---|---|---|---|---|
| a | sketchlib core + accessory (each ÷ its cohort max, Euclidean) | 0.683 | 0.596 | 0.751 |
| b | sketchlib accessory | 0.679 | 0.603 | 0.740 |
| c | sketchlib core | 0.556 | 0.420 | 0.664 |
| d | Bacformer mean, all genes | 0.588 | 0.539 | 0.627 |
| e | Bacformer mean, families ≤ 99 % penetrance | 0.634 | 0.545 | 0.705 |
| f | Bacformer mean, families > 99 % penetrance | 0.567 | 0.482 | 0.634 |
| g | Bacformer mean, families < 95 % penetrance | 0.643 | 0.600 | 0.677 |
| h | Bacformer mean, families ≥ 95 % penetrance | 0.568 | 0.496 | 0.625 |

- The holdout is ST-disjoint: 0 of the 1,600 held-out genomes share an ST with a train genome (all 1,600 typed), so
  every nearest neighbour is from another ST.
- Ties: only arm c has them (9.6 % of held-out genomes; mean nearest set 1.33, largest 53); 25.3 % of held-out genomes
  sit at core distance 0 from some train genome despite the different ST.
- Inputs: `psa_genome_neighbours/sketchlib/sketchlib_dists.npz` — 9,017 genomes (the cohort with a clean call in any
  drug's table), 40,648,636 pairs, 0 unfit, core max 0.0277, accessory max 0.422; pp-sketchlib 2.2.0, k 15–31 step 4,
  sketch size 100,000, random-match corrected (job 52157605, 7.7 min). `psa_genome_neighbours/bacformer_means/`
  (Nuna `penetrance_genome_means`, job 52157316): 9,044 genomes; 4,087 core families (> 99 %) and 65,425 accessory;
  36,843,064 and 18,941,397 genes; 0 genes missing from the store. `bacformer_means_p95/` (the same builder at
  `--core-p 0.95 --core-inclusive`, job 52239204 @ nuna `48414b6b`, 2.5 min): 5,226 core families (≥ 95 %) and 64,286
  accessory; 46,913,931 and 8,870,530 genes. Every > 99 % family is also ≥ 95 %; the 1,139 families between the cuts
  carry 10,070,867 genes.
- **Neither cut can be sat on, so `≥` and `>` pick the same families.** 0.95 × 9,044 = 8,591.8 and 0.99 × 9,044 =
  8,953.56, so in carriers the cuts are ≥ 8,592 and ≥ 8,954. (15 families have exactly 8,954 carriers, so the 99 %
  cut is ≥ 8,954, **not** ≥ 8,955.) The `--core-inclusive` flag exists so a means dir's `summary.json` states the
  direction it was asked for, not because it moves a family here.
- **This assignment has no within-family paralogues at all**: its 55,784,461 rows are 55,784,461 distinct
  (genome, family) pairs, so every family's gene count equals its carrier count. A genome carrying a family twice
  would contribute both copies to its mean — the builder counts copies — but no genome does.
- Verified independently 2026-12-11 (four verifiers, fresh code, values withheld): all six rows to 4 dp; the family and gene counts from the raw assignment; the three means of 8 genomes against fresh means
  from the per-gene store (max difference 2.8e-17); 10 sketch pairs at their own condensed position (re-sketch, 10/10).
- Verified again 2026-12-12 (four verifiers, fresh code, values withheld): arms g and h to 6 dp with their R and S
  columns and zero ties; every family and gene count of both cuts, and that no family sits on either; the two builds'
  all-genes matrices equal to 2.8e-17 and five genomes' three p95 vectors rebuilt from the per-gene store to the same
  tolerance; and the Step 2 row below at k 15, γ 0.80, for both measures, to full printed precision.

**Numbers of record — Step 2, the CPM sweep, meropenem.** Read from
`$AMR/processed/psa_genome_neighbours/cpm/cpm_sweep_meropenem.csv` (md5 `464ed0afa7a6…`; job 52238388 @ `36923f1`,
29 s). All 9,017 cohort genomes clustered **without reference to any call**: mutual k-nearest graph, unweighted CPM
(`leidenalg` `CPMVertexPartition`, unit node sizes, `n_iterations=-1`, seed 0). Graded afterwards on the 7,739 clean
meropenem calls of **every** split. *Within* = a called genome's call against the majority of the **other** called
members of its own cluster (1 / ½ on a tie / 0), over genomes whose cluster holds ≥ 2 called genomes. *Neighbour* =
the same score against all called members of the cluster holding its nearest called genome outside its own.

| measure | k | γ | clusters | reduction | within | neighbour | gap | n scored | largest |
|---|---|---|---|---|---|---|---|---|---|
| bacformer | 15 | 0.80 | 3,965 | 0.560 | 0.724 | 0.704 | 0.020 | 6,149 | 16 |
| bacformer | 15 | 0.85 | 3,984 | 0.558 | 0.726 | 0.706 | 0.020 | 6,147 | 15 |
| bacformer | 15 | 0.90 | 3,999 | 0.557 | 0.723 | 0.710 | 0.013 | 6,151 | 15 |
| bacformer | 15 | 0.95 | 4,001 | 0.556 | 0.723 | 0.710 | 0.013 | 6,152 | 15 |
| bacformer | 30 | 0.80 | 3,109 | 0.655 | 0.709 | 0.685 | 0.024 | 6,692 | 31 |
| bacformer | 30 | 0.85 | 3,139 | 0.652 | 0.706 | 0.682 | 0.024 | 6,694 | 31 |
| bacformer | 30 | 0.90 | 3,181 | 0.647 | 0.704 | 0.684 | 0.020 | 6,689 | 31 |
| bacformer | 30 | 0.95 | 3,199 | 0.645 | 0.702 | 0.688 | 0.014 | 6,687 | 31 |
| sketchlib | 15 | 0.80 | 2,882 | 0.680 | 0.769 | 0.680 | 0.089 | 6,449 | 16 |
| sketchlib | 15 | 0.85 | 2,925 | 0.676 | 0.771 | 0.684 | 0.088 | 6,434 | 16 |
| sketchlib | 15 | 0.90 | 2,965 | 0.671 | 0.768 | 0.684 | 0.085 | 6,418 | 16 |
| sketchlib | 15 | 0.95 | 2,989 | 0.669 | 0.768 | 0.680 | 0.087 | 6,410 | 16 |
| sketchlib | 30 | 0.80 | 1,997 | 0.779 | 0.764 | 0.682 | 0.082 | 6,932 | 31 |
| sketchlib | 30 | 0.85 | 2,033 | 0.775 | 0.765 | 0.685 | 0.080 | 6,915 | 31 |
| sketchlib | 30 | 0.90 | 2,081 | 0.769 | 0.763 | 0.685 | 0.078 | 6,908 | 31 |
| sketchlib | 30 | 0.95 | 2,109 | 0.766 | 0.762 | 0.683 | 0.080 | 6,909 | 31 |

**Numbers of record — the same sweep at k 5 and 10, γ 0.80** (David, 2026-12-12: k is the lever, so take it down).
Read from `$AMR/processed/psa_genome_neighbours/cpm_k5_k10/cpm_sweep_meropenem.csv` (md5 `59b89b71dfad…`; job
52730568 @ `3875c21`, 22 s). Its own directory, so the 16-row table above is untouched. Same cohort, same
definitions. The bacformer rows are byte-identical to an earlier bacformer-only run of the same two k (job 52646069,
13 s), which is a reproducibility check on the partition.

| measure | k | γ | clusters | reduction | within | neighbour | gap | n scored | largest | edges |
|---|---|---|---|---|---|---|---|---|---|---|
| bacformer | 5 | 0.80 | 5,476 | 0.393 | 0.759 | 0.706 | 0.053 | 4,869 | 6 | 9,455 |
| bacformer | 10 | 0.80 | 4,509 | 0.500 | 0.738 | 0.704 | 0.034 | 5,738 | 11 | 19,827 |
| sketchlib | 5 | 0.80 | 4,675 | 0.482 | 0.779 | 0.712 | 0.067 | 5,258 | 6 | 11,301 |
| sketchlib | 10 | 0.80 | 3,535 | 0.608 | 0.776 | 0.682 | 0.094 | 6,028 | 11 | 23,647 |

- **k 5 and 10 reach the 10–50 % target**: bacformer 0.393 at k 5 and 0.500 at k 10; sketchlib 0.482 at k 5. Only
  sketchlib k 10 (0.608) still overshoots.
- **The cost is coverage.** `n scored` falls as k falls — bacformer scores 4,869 of the 7,739 called genomes at k 5
  against 6,149 at k 15 — because more genomes land in singletons or in clusters holding no second call. Rates at
  different k are therefore not computed on the same genomes.
- **Bacformer's gap widens as k falls** (0.020 at k 15 → 0.034 at k 10 → 0.053 at k 5) while sketchlib's peaks at
  k 10 (0.094) and narrows at k 5 (0.067), so the two measures converge at small k but sketchlib still leads.
- By cluster size (within / neighbour): **bacformer k 5** size 2 0.720 / 0.681 (1,666 clusters, 2,552 scored), 3–5
  0.799 / 0.734 (785, 2,263), 6–10 0.963 / 0.713 (10, 54). **bacformer k 10** size 2 0.677 / 0.654, 3–5 0.749 / 0.721,
  6–10 0.867 / 0.780 (117, 776), 11–20 0.818 / 0.830 (4, 44 — negative gap on 44 genomes). **sketchlib k 5** size 2
  0.781 / 0.729 (886, 1,414), 3–5 0.768 / 0.703 (1,024, 3,252), 6–10 0.829 / 0.718 (121, 592). **sketchlib k 10**
  size 2 0.763 / 0.706, 3–5 0.751 / 0.688, 6–10 0.798 / 0.677 (364, 2,395), 11–20 0.810 / 0.621 (45, 426).
- Singletons stay the dominant cost: 2,644 of sketchlib k 5's 4,675 clusters (verified count).

**Numbers of record — the sketch distances themselves.** Read from
`$AMR/processed/psa_genome_neighbours/sketchlib/sketchlib_summary.json`: 9,017 genomes, 40,648,636 pairs, **0 unfit**;
**max core 0.027718**, **max accessory 0.421996**; 92,237 pairs at core distance exactly 0, 6,663 at accessory exactly
0, 141 at both. pp-sketchlib v2.2.0, k = 15,19,23,27,31, sketch size 100,000, random-match correction on. The core
axis therefore spans 0–2.8 % across the whole species cohort while the accessory axis spans 15× that, which is why
arm (c) is the weakest arm and the only one with ties, and why arm (a) is within 0.004 of arm (b).

- **Every γ setting in the 16-row table thins past the 10–50 % target**: the least is 0.556 (bacformer, k 15, γ 0.95),
  the most 0.779.
- **γ barely moves anything** over 0.80–0.95 — 1 % of the bacformer clusters, 4 % of the sketchlib ones — because on a
  mutual k-nearest graph a cluster is capped near k + 1 and is already close to a clique, so CPM's γ·n(n−1)/2 penalty
  only bites at the margin. The edge set does not depend on γ at all (k 15: 30,445 bacformer / 36,326 sketchlib edges;
  k 30: 63,450 / 73,797). **k is the lever, not γ.**
- A third to a half of the clusters are singletons (at k 15, γ 0.80: 1,549 of 3,965 bacformer, 1,335 of 2,882
  sketchlib), and they count as kept in `reduction`.
- By cluster size (k 15, γ 0.80; within / neighbour): **bacformer** size 2 0.651 / 0.646, 3–5 0.711 / 0.701, 6–10
  0.831 / 0.783, 11–20 0.870 / 0.782. **sketchlib** size 2 0.771 / 0.698, 3–5 0.743 / 0.683, 6–10 0.760 / 0.660,
  11–20 0.797 / 0.688. At k 30 bacformer's 21+ bin (22 clusters, 549 genomes) is 0.921 / 0.815, while its 3–5 bin
  is 0.650 / 0.665 — the only negative gap in the sweep.

**Numbers of record — Step 3, the call constraint, meropenem.** Read from
`$AMR/processed/psa_genome_neighbours/thin/thin_meropenem.csv` (md5 `b00276ed617b…`; job 52732798 @ `8d91131`,
27 s). **Node set: meropenem's 7,739 called genomes** (3,347 R, 4,392 S), not the 9,017 cohort — a genome with no
call for the drug can be neither kept nor dropped by it, and the constraint is undefined for it. So `none` here is
**not** the same baseline as the sweep tables above, which cluster all 9,017. γ 0.80 throughout. `prune` drops every
discordant neighbour and keeps the concordant ones behind it; `halt` stops each walk at the first discordant
neighbour (Nuna's ρ-walk rule, `edge_rule="mutual"`, with the ρ ceiling replaced by the call test); `none` is
unconstrained. **`prune` is the rule of record** (David, 2026-12-12, having seen both).

| measure | rule | k | clusters | reduction | within | neighbour | scored | edges | dropped |
|---|---|---|---|---|---|---|---|---|---|
| bacformer | none | 3 | 5,268 | 0.319 | 0.751 | 0.707 | 4,457 | 4,744 | 0 |
| bacformer | **prune** | 3 | 5,671 | **0.267** | **1.000** | 0.688 | 3,769 | 3,619 | 1,125 |
| bacformer | halt | 3 | 6,065 | 0.216 | 1.000 | 0.798 | 3,030 | 2,966 | 1,778 |
| bacformer | none | 5 | 4,656 | 0.398 | 0.749 | 0.702 | 5,196 | 8,212 | 0 |
| bacformer | **prune** | 5 | 5,097 | **0.341** | **1.000** | 0.661 | 4,543 | 6,121 | 2,091 |
| bacformer | halt | 5 | 5,798 | 0.251 | 1.000 | 0.804 | 3,324 | 4,397 | 3,815 |
| bacformer | none | 10 | 3,806 | 0.508 | 0.727 | 0.701 | 6,074 | 17,358 | 0 |
| bacformer | **prune** | 10 | 4,290 | **0.446** | **1.000** | 0.628 | 5,470 | 12,673 | 4,685 |
| bacformer | halt | 10 | 5,552 | 0.283 | 1.000 | 0.808 | 3,512 | 7,188 | 10,170 |
| sketchlib | none | 3 | 4,743 | 0.387 | 0.775 | 0.709 | 4,810 | 5,561 | 0 |
| sketchlib | **prune** | 3 | 5,204 | **0.328** | **1.000** | 0.613 | 4,245 | 4,274 | 1,287 |
| sketchlib | halt | 3 | 5,565 | 0.281 | 1.000 | 0.718 | 3,615 | 3,709 | 1,852 |
| sketchlib | none | 5 | 4,056 | 0.476 | 0.771 | 0.703 | 5,426 | 9,650 | 0 |
| sketchlib | **prune** | 5 | 4,542 | **0.413** | **1.000** | 0.555 | 4,939 | 7,282 | 2,368 |
| sketchlib | halt | 5 | 5,239 | 0.323 | 1.000 | 0.700 | 3,905 | 5,597 | 4,053 |
| sketchlib | none | 10 | 3,036 | 0.608 | 0.777 | 0.696 | 6,212 | 20,261 | 0 |
| sketchlib | **prune** | 10 | 3,541 | **0.542** | **1.000** | **0.465** | 5,821 | 14,883 | 5,378 |
| sketchlib | halt | 10 | 4,871 | 0.371 | 1.000 | 0.673 | 4,199 | 9,124 | 11,137 |

- **Within is exactly 1 under both constrained rules**, by construction: a Leiden community is connected, and a
  constrained graph has no edge between genomes of different call, so no cluster can straddle the boundary.
- **A quarter of the mutual k-nearest links cross a meropenem call boundary** — 23.7 %, 25.5 %, 27.0 % at k 3, 5, 10
  for bacformer, 23.1 %, 24.5 %, 26.5 % for sketchlib. Near-identical for the two measures and rising slowly with k.
- **Every `prune` setting lands in the 10–50 % band** except sketchlib k 10 (0.542): bacformer 0.267 / 0.341 / 0.446,
  sketchlib 0.328 / 0.413 at k 3 / 5 / 10.
- **Neighbour concordance separates the two measures sharply under the constraint**, while `none` has them within
  0.013 of each other at every k. sketchlib falls to 0.465 at k 10 — below the 0.505 a random genome gives — while
  bacformer only reaches 0.628. Part of the fall is mechanical (a discordant neighbour is guaranteed to be outside
  the cluster, so it is more likely to be the nearest one outside), but that bias applies to both measures equally.
- **Singletons are what cap the thinning.** Under `prune`: bacformer 3,970 / 3,196 / 2,269 singletons at k 3 / 5 / 10,
  sketchlib 3,494 / 2,800 / 1,918. At sketchlib k 10, 1,918 of 3,541 kept genomes are singletons.
- By cluster size, `prune`, neighbour concordance (clusters, genomes): **bacformer k 10** size 2 0.595 (1,283,
  2,566), 3–5 0.655 (655, 2,302), 6–10 0.656 (80, 569), 11–20 0.879 (3, 33). **sketchlib k 10** size 2 0.492 (683,
  1,366), 3–5 0.470 (693, 2,557), 6–10 0.408 (235, 1,766), 11–20 0.833 (12, 132). **sketchlib k 5** size 2 0.514,
  3–5 0.552, 6–10 0.872 (43, 258). **bacformer k 5** size 2 0.614, 3–5 0.728, 6–10 0.714 (7, 42).
- Per setting, `thin_meropenem_<measure>_<rule>_k<k>_g<γ>_genomes.csv` holds every genome's cluster, call and
  whether it is the medoid — the genome a thinned training set would keep.
- Verified 2026-12-12 (fresh code, values withheld): the sketchlib / `prune` / k 10 row to full precision — n 7,739
  (3,347 R / 4,392 S), 14,883 edges against 20,261 unconstrained, 3,541 clusters, 1,918 singletons, largest 11,
  reduction 0.5424473446181677, 5,821 scored, within exactly 1.0 with 0 of 5,821 below it, neighbour
  0.4645249957052053 — and the whole cluster-size distribution. igraph 0.11.9, leidenalg 0.10.2.

**Numbers of record — the call constraint, all ten drugs, `prune`, γ 0.80, k 3, 4 and 5** (David, 2026-12-12:
prune at k 3 and 5 is enough, then k 4 added to see where it sits). Read from
`$AMR/processed/psa_genome_neighbours/thin/thin_<drug>.csv` and the matching `…_genomes.csv`; jobs
52742931–52742939 (k 3, 5) and 52745160–52745169 (k 3, 4, 5 re-run as a superset) @ `8d91131`, 7–30 s each.
Each drug clusters **its own called genomes**, so the node set and the thinned list differ per drug. Within is
exactly 1 in every one of the sixty settings. **Δ is neighbour concordance minus that drug's chance rate**
(`p_R² + p_S²`, the rate a random other genome agrees at) — derived here, not in the CSV, and necessary because
% R runs from 22 to 64, so a raw neighbour rate does not compare across drugs.

*sketchlib, core + accessory:*

| drug | called | chance | k 3 kept (thinned) | Δ | k 4 kept (thinned) | Δ | k 5 kept (thinned) | Δ |
|---|---|---|---|---|---|---|---|---|
| amikacin | 6,314 | 0.662 | 4,059 (35.7 %) | +0.118 | 3,728 (41.0 %) | +0.091 | 3,457 (45.2 %) | +0.083 |
| aztreonam | 5,570 | 0.506 | 3,825 (31.3 %) | +0.023 | 3,546 (36.3 %) | −0.009 | 3,307 (40.6 %) | −0.037 |
| cefepime | 5,365 | 0.500 | 3,702 (31.0 %) | +0.050 | 3,422 (36.2 %) | +0.009 | 3,206 (40.2 %) | −0.005 |
| ceftazidime | 7,492 | 0.501 | 5,108 (31.8 %) | +0.087 | 4,737 (36.8 %) | +0.051 | 4,439 (40.8 %) | +0.021 |
| ciprofloxacin | 7,183 | 0.530 | 4,801 (33.2 %) | +0.054 | 4,445 (38.1 %) | +0.024 | 4,158 (42.1 %) | +0.004 |
| imipenem | 5,797 | 0.538 | 3,932 (32.2 %) | −0.005 | 3,624 (37.5 %) | −0.042 | 3,390 (41.5 %) | −0.066 |
| levofloxacin | 4,175 | 0.505 | 2,821 (32.4 %) | +0.063 | 2,598 (37.8 %) | +0.043 | 2,434 (41.7 %) | +0.030 |
| meropenem | 7,739 | 0.509 | 5,204 (32.8 %) | +0.104 | 4,836 (37.5 %) | +0.069 | 4,542 (41.3 %) | +0.045 |
| piperacillin-tazobactam | 6,167 | 0.502 | 4,178 (32.2 %) | +0.069 | 3,883 (37.0 %) | +0.036 | 3,622 (41.3 %) | −0.005 |
| tobramycin | 5,651 | 0.545 | 3,592 (36.4 %) | +0.234 | 3,299 (41.6 %) | +0.207 | 3,067 (45.7 %) | +0.190 |

*bacformer, mean over all genes:*

| drug | called | chance | k 3 kept (thinned) | Δ | k 4 kept (thinned) | Δ | k 5 kept (thinned) | Δ |
|---|---|---|---|---|---|---|---|---|
| amikacin | 6,314 | 0.662 | 4,562 (27.8 %) | +0.147 | 4,320 (31.6 %) | +0.141 | 4,082 (35.4 %) | +0.131 |
| aztreonam | 5,570 | 0.506 | 4,142 (25.6 %) | +0.133 | 3,924 (29.5 %) | +0.101 | 3,726 (33.1 %) | +0.089 |
| cefepime | 5,365 | 0.500 | 3,963 (26.1 %) | +0.155 | 3,751 (30.1 %) | +0.140 | 3,579 (33.3 %) | +0.126 |
| ceftazidime | 7,492 | 0.501 | 5,510 (26.5 %) | +0.171 | 5,205 (30.5 %) | +0.155 | 4,957 (33.8 %) | +0.138 |
| ciprofloxacin | 7,183 | 0.530 | 5,251 (26.9 %) | +0.181 | 4,936 (31.3 %) | +0.172 | 4,692 (34.7 %) | +0.154 |
| imipenem | 5,797 | 0.538 | 4,273 (26.3 %) | +0.139 | 4,062 (29.9 %) | +0.121 | 3,857 (33.5 %) | +0.114 |
| levofloxacin | 4,175 | 0.505 | 3,080 (26.2 %) | +0.222 | 2,906 (30.4 %) | +0.208 | 2,760 (33.9 %) | +0.201 |
| meropenem | 7,739 | 0.509 | 5,671 (26.7 %) | +0.179 | 5,358 (30.8 %) | +0.160 | 5,097 (34.1 %) | +0.151 |
| piperacillin-tazobactam | 6,167 | 0.502 | 4,534 (26.5 %) | +0.179 | 4,273 (30.7 %) | +0.165 | 4,072 (34.0 %) | +0.154 |
| tobramycin | 5,651 | 0.545 | 4,014 (29.0 %) | +0.280 | 3,775 (33.2 %) | +0.261 | 3,587 (36.5 %) | +0.253 |

Summary per setting (across the ten drugs):

| measure | k | thinned | Δ range | Δ median | below chance | singletons, as a share of kept |
|---|---|---|---|---|---|---|
| sketchlib | 3 | 31.0–36.4 % | −0.005 to +0.234 | +0.069 | 1/10 | 63–69 % |
| sketchlib | 4 | 36.2–41.6 % | −0.042 to +0.207 | +0.043 | 2/10 | 60–65 % |
| sketchlib | 5 | 40.2–45.7 % | −0.066 to +0.190 | +0.021 | 4/10 | 57–62 % |
| bacformer | 3 | 25.6–29.0 % | +0.133 to +0.280 | +0.179 | 0/10 | 66–72 % |
| bacformer | 4 | 29.5–33.2 % | +0.101 to +0.261 | +0.160 | 0/10 | 62–68 % |
| bacformer | 5 | 33.1–36.5 % | +0.089 to +0.253 | +0.151 | 0/10 | 59–65 % |

- **k 4 sits strictly between k 3 and k 5 on both axes, for every drug and both measures** — checked, not asserted:
  genomes kept and Δ are both strictly ordered k 3 > k 4 > k 5 in all 20 drug × measure pairs. It is an
  interpolation, with no sign of a knee.
- **The thinning is near-constant across drugs** despite cohorts of 4,175 to 7,739 genomes and % R from 22 to 64.
  It is a property of the geometry and k, not of the drug.
- **sketchlib is below bacformer on Δ for all ten drugs at all three k, without exception**, and reaches or
  crosses chance on 1, 2 and 4 drugs at k 3, 4, 5. **bacformer is above chance on every drug at every k**, by
  +0.09 to +0.28.
- **Edges crossing the call boundary**: 13.9–31.2 % across all settings. The low end is always tobramycin and
  amikacin, the two most class-imbalanced drugs; the high end aztreonam, cefepime and imipenem.
- **Singletons are 57–72 % of the genomes kept** in every setting. They are the binding constraint on how far
  this thins, and they are unscored, which biases `neighbour` upward.
- Amikacin and tobramycin behave unlike the other eight on every column — least edge-crossing, most thinning,
  highest Δ. They are also the two most class-imbalanced. Not disentangled here.
- **Reproducibility.** The k 3, 4, 5 run regenerated every row and every per-genome cluster assignment of the
  earlier k 3, 5 run byte-identically (all 10 drug tables and all 36 genome files compared).
- Verified 2026-12-12 (fresh code, values withheld): amikacin / **bacformer** / k 4 to full precision — n 6,314
  (1,358 R / 4,956 S), 4,310 edges against 5,185 unconstrained, 4,320 clusters, 2,734 singletons, largest 5,
  reduction 0.3158061450744377, 3,580 scored, within exactly 1.0 (3,580 of 3,580 scoring 1.0, 0 impure clusters
  counted directly), neighbour 0.8036312849162012. The embedding rows are unit length to 2.2e-16. This is the
  first independent check of the **bacformer** distance path in this table; the two earlier ones used sketchlib.

**Numbers of record — γ 0.85 and 0.90, and k 6 at γ 0.70** (David, 2026-12-12, a last test before the folds are
designed). sketchlib, `prune`, all ten drugs. Read from `$AMR/processed/psa_genome_neighbours/thin_gamma/` (k 4 and 5
at γ 0.85 and 0.90; jobs 52748141–52748159 @ `8d91131`) and `.../thin_k6/` (k 6 at γ 0.70; jobs 52748156–52748165
@ `8d91131`). Both were written to their own directories so the recorded γ 0.80 tables at `.../thin/` are untouched
(confirmed: `thin/thin_meropenem.csv` still 145 lines, `thin/` still 88 files).

**γ is inert, and now provably so.** Every one of the 40 settings at γ 0.85 and γ 0.90 reproduces its γ 0.80
counterpart **exactly**: 240 table rows compared column by column (every column but γ itself, every cluster-size bin)
and 40 per-genome cluster-assignment files compared byte for byte — **zero mismatches**. The partition is literally
the same object. γ 0.80, 0.85, 0.90 and (from the earlier unconstrained sweep) 0.95 are one setting, not four. The
mechanism is visible in the tables: under `prune` the mutual-kNN graph is very sparse (meropenem k 4: 5,780 edges over
7,739 nodes, mean degree 1.5) and its components are small near-cliques capped at k + 1, so no γ in this range can
split one.

k 6 at γ 0.70, the only setting in this run that is not a duplicate:

| drug | called | chance | kept (thinned) | within | neighbour | Δ vs chance | scored | edges (dropped) | largest | singletons |
|---|---|---|---|---|---|---|---|---|---|---|
| amikacin | 6,314 | 0.662 | 3,183 (49.6 %) | 1.000 | 0.719 | +0.057 | 4,518 | 8,367 (1,445) | 7 | 1,796 (56 %) |
| aztreonam | 5,570 | 0.506 | 3,088 (44.6 %) | 1.000 | 0.438 | −0.068 | 3,732 | 5,946 (2,713) | 7 | 1,838 (60 %) |
| cefepime | 5,365 | 0.500 | 2,985 (44.4 %) | 1.000 | 0.468 | −0.032 | 3,604 | 5,654 (2,512) | 7 | 1,761 (59 %) |
| ceftazidime | 7,492 | 0.501 | 4,147 (44.6 %) | 1.000 | 0.493 | −0.009 | 4,988 | 8,214 (3,224) | 7 | 2,504 (60 %) |
| ciprofloxacin | 7,183 | 0.530 | 3,854 (46.3 %) | 1.000 | 0.512 | −0.018 | 4,952 | 8,080 (3,170) | 7 | 2,231 (58 %) |
| imipenem | 5,797 | 0.538 | 3,147 (45.7 %) | 1.000 | 0.438 | −0.099 | 3,976 | 6,234 (2,768) | 7 | 1,821 (58 %) |
| levofloxacin | 4,175 | 0.505 | 2,265 (45.7 %) | 1.000 | 0.514 | +0.009 | 2,910 | 4,642 (1,723) | 7 | 1,265 (56 %) |
| meropenem | 7,739 | 0.509 | 4,224 (45.4 %) | 1.000 | 0.517 | +0.008 | 5,215 | 8,767 (2,976) | 7 | 2,524 (60 %) |
| piperacillin-tazobactam | 6,167 | 0.502 | 3,351 (45.7 %) | 1.000 | 0.466 | −0.035 | 4,203 | 6,751 (2,870) | 7 | 1,964 (59 %) |
| tobramycin | 5,651 | 0.545 | 2,822 (50.1 %) | 1.000 | 0.705 | +0.160 | 4,090 | 7,500 (1,270) | 7 | 1,561 (55 %) |

- **k 6 continues the k ladder.** Thinning 44.4–50.1 % (k 5 was 40.2–45.7 %), Δ median ≈ 0.000 (k 5 +0.021),
  **6 of 10 drugs at or below chance** (k 5: 4), singletons 55–60 % of kept (k 5: 57–62 %). Every column moves the
  same way k 3 → 4 → 5 did; still no knee.
- ⚠ **k 6 and γ 0.70 are confounded in this grid.** γ 0.70 was run only at k 6, and k 6 only at γ 0.70. Given that
  γ 0.80–0.95 is provably one setting, γ 0.70 is *expected* to be the same partition as γ 0.80 would give at k 6 —
  but that is inference, not measurement. One k 6 run at γ 0.80 (≈ 20 s) would settle it; not run, because it was
  not asked for.
- Within-cluster concordance is exactly 1.000 everywhere, as it is by construction under `prune`.
- Verified 2026-12-12 (fresh code, values withheld): levofloxacin / sketchlib / prune / k 6 / γ 0.70 to full
  precision — cohort 4,175 (2,300 R / 1,875 S), 4,642 edges against 6,365 unconstrained, 2,265 clusters, 1,265
  singletons, largest 7, reduction 0.45748502994011975, 2,910 scored, within exactly 1.0 (all 2,265 clusters
  call-homogeneous, checked directly, so no 0.5 tie was ever scored), neighbour 0.5144329896907216, chance
  0.50518125425795113.

⚠ **The sketch axes are scaled by GLOBAL maxima, not per-drug ones, and that is a method choice that had never been
written down.** `SketchDistances` takes `max_core` and `max_accessory` once over the whole 9,017-genome condensed
vector — **core 0.027718007564544678, accessory 0.42199599742889404** — and every drug's graph is scaled by those two
constants. It is not per-cohort. Every number in §3.11 uses the global form, Step 1's arm (a) included, so the file is
internally consistent and the ten drugs are on one metric.

This is not a negligible difference. Measured 2026-12-12 over all ten cohorts: **only amikacin's cohort reaches the
global core max, and only four (amikacin, ceftazidime, levofloxacin, meropenem) reach the global accessory max.**
Cohort/global ratios run 0.986–1.000 on core (lowest cefepime) and 0.940–1.000 on accessory (lowest cefepime,
piperacillin-tazobactam, tobramycin). Because the core axis is divided by ~0.0277, a sub-1 % change in that
denominator is amplified ~36× and does flip borderline neighbour rankings: on levofloxacin / k 6, per-cohort scaling
gives 6,366 unconstrained edges, 4,645 pruned, 2,264 clusters, 1,264 singletons, reduction 0.45772455089820363 and
neighbour 0.51322569563723808 — all six differ from the global-scaled values above. **Per-drug scaling would give
each drug a slightly different metric, so the cross-drug tables would no longer be comparable.** Not decided by
David; flagged 2026-12-12.

**Numbers of record — the thinned split tables, sketchlib `prune`, k 4 and k 6** (David, 2026-12-12: *"Reduce the
training and validation by k = 4 and k = 6 CPM models. Leave the test set unaffected BUT keep a test_thinned set"*).
Read from `$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k{4,6}/splits/split_manifest.json`
(`tables.<drug>.counts`; manifest md5 `fc1b6761…` for k 4, `466ffe96…` for k 6; built at `f7760d9` from
`cross_species_psaonly_v2/splits`, arm 0's random folds, manifest md5 `9ace7562…`). Each cell is source → k 4 / k 6.

| drug | train | train % R | validate | test (whole) | `test_thinned` | ST155 holdout | of it thinned |
|---|---|---|---|---|---|---|---|
| ciprofloxacin | 4,522 → 2,824 / 2,429 | 61.8 → 60.7 / 60.9 | 1,145 → 700 / 600 | 1,393 | 847 / 758 | 123 | 74 / 67 |
| ceftazidime | 4,658 → 2,965 / 2,570 | 48.4 → 49.2 / 49.9 | 1,157 → 725 / 635 | 1,472 | 900 / 807 | 205 | 147 / 135 |
| meropenem | 4,822 → 3,033 / 2,627 | 43.5 → 43.9 / 44.5 | 1,203 → 742 / 659 | 1,507 | 911 / 802 | 207 | 150 / 136 |
| tobramycin | 3,562 → 2,098 / 1,787 | 35.0 → 37.6 / 38.8 | 884 → 509 / 433 | 1,092 | 624 / 540 | 113 | 68 / 62 |
| amikacin | 4,030 → 2,392 / 2,029 | 21.8 → 24.5 / 25.6 | 967 → 560 / 484 | 1,200 | 706 / 606 | 117 | 70 / 64 |
| aztreonam | 3,490 → 2,215 / 1,923 | 44.1 → 45.6 / 45.8 | 884 → 567 / 501 | 1,097 | 697 / 604 | 99 | 67 / 60 |
| cefepime | 3,343 → 2,126 / 1,819 | 48.8 → 49.6 / 49.5 | 821 → 522 / 468 | 1,019 | 646 / 581 | 182 | 128 / 117 |
| imipenem | 3,674 → 2,315 / 1,997 | 64.2 → 62.7 / 62.1 | 895 → 546 / 483 | 1,122 | 698 / 605 | 106 | 65 / 62 |
| levofloxacin | 2,584 → 1,612 / 1,403 | 56.2 → 55.5 / 55.7 | 630 → 379 / 323 | 789 | 490 / 435 | 172 | 117 / 104 |
| piperacillin-tazobactam | 3,883 → 2,447 / 2,107 | 52.7 → 52.9 / 53.4 | 979 → 610 / 543 | 1,199 | 757 / 638 | 106 | 69 / 63 |

- **How a list meets the splits (David, 2026-12-12: cohort-wide lists).** The clusters were drawn over all of a
  drug's called genomes, every split together. A train or validate genome stays only if it is its cluster's
  representative; test and ST155 rows all stay; a `thinned_keep` column flags the representatives in every split, and
  on the test rows that flag is `test_thinned`. Built by `engine/splits/apply_thinning_to_split_tables.py`, which
  refuses a list that does not cover exactly the table's scoreable genomes with exactly their calls (it held for all
  ten drugs at both k). Read back with `load_splits` (unchanged) and the new `load_thinned_split_ids`.
- **The k 6 lists are the γ 0.70 ones** (`thin_k6/`), the same partition as γ 0.80.
- **Checked on Codon** (`train_pa_thinned_models.sh check-splits`, both k: PASS): the test and ST155 sets are the
  source's genome for genome, train and validate are subsets with unchanged labels, and every genome has an
  embedding (8,011 distinct genomes at k 4, 7,655 at k 6, none missing).
- **Independently recomputed, tobramycin, both k** (verifier, fresh code, no repo imports): the expected table rebuilt
  from the raw list and the source table equals the written one row for row (3,812 rows at k 4, 3,425 at k 6, zero
  differing), with the counts above.
- ⚠ **The full test set is not cluster-disjoint from thinned train; `test_thinned` is.** Same verifier, tobramycin:
  no kept train genome shares a cluster with a kept validate or a `test_thinned` genome, but **259 of the 2,098
  kept train genomes at k 4 (283 of 1,787 at k 6) share a cluster with some genome of the full test set** — a test
  genome that is not its cluster's representative can have its representative in train. So a model's score on the
  full test set still contains same-cluster, same-call pairs; its score on `test_thinned` does not.

**Numbers of record — Acinetobacter thinned by the same rule, and the thinned Pseudomonadales tables** (David,
2026-12-12: every species is thinned, within its own species; done ahead of the embeddings, which are on CSD3 only).

*Assemblies.* 7,223 of the 7,423 eligible Acinetobacter genomes were fetched to `$AMR/raw/contigs/` (3,905 from
AllTheBacteria, 3,318 from NCBI; `engine/genomes/stage_assemblies.py`), every one equal in contig count and total
length to the genome first built on CSD3 (`pseudomonadales_cabbage_v2/genomes/genome_qc.csv`); read from
`$AMR/processed/acinetobacter_genome_neighbours/staged_assemblies.tsv`. **The other 200 were assembled from reads on
CSD3, have no published assembly, and are not sketched.**

*Sketch.* 7,113 genomes (the 7,313 with a clean call on any drug, less 200), 25,293,828 pairs, none unfit; read from
`acinetobacter_genome_neighbours/sketchlib/sketchlib_summary.json`. ⚠ **Largest core distance 0.431, largest
accessory 0.9998** — against PsA's 0.0277 and 0.422. The cohort is a genus: half its pairs sit at core ≤ 0.017, 9.5 %
above 0.05, 1 % above 0.105. Each axis is divided by the cohort's own largest value, so **within one Acinetobacter
species the core axis spans about 0–0.04 of the scaled plane and the accessory axis nearly all of it: this cohort's
"core + accessory" distance is, in effect, its accessory distance.** That is the consequence of scaling a mixed unit
by its own maxima, which the plan listed as an assumption David may overrule; it is not a result.

*Thinning, `prune`, γ 0.80.* Read from `acinetobacter_genome_neighbours/thin/thin_<drug>.csv` (rows `all`).

| drug | called and sketched | kept k 4 (thinned) | kept k 6 (thinned) | edges cut by the call, k 4 | neighbour k 4 / k 6 |
|---|---|---|---|---|---|
| ciprofloxacin | 4,997 | 2,706 (45.8 %) | 2,339 (53.2 %) | 220 of 5,294 | 0.9284 / 0.9084 |
| ceftazidime | 4,318 | 2,372 (45.1 %) | 2,084 (51.7 %) | 489 of 4,653 | 0.7964 / 0.7694 |
| meropenem | 5,601 | 3,128 (44.2 %) | 2,737 (51.1 %) | 417 of 5,739 | 0.8627 / 0.8430 |
| tobramycin | 2,233 | 1,232 (44.8 %) | 1,065 (52.3 %) | 315 of 2,452 | 0.7544 / 0.7296 |
| amikacin | 5,275 | 3,014 (42.9 %) | 2,648 (49.8 %) | 645 of 5,413 | 0.7705 / 0.7335 |
| aztreonam | 1,196 | 652 (45.5 %) | 562 (53.0 %) | 167 of 1,365 | 0.8310 / 0.8086 |
| cefepime | 3,185 | 1,739 (45.4 %) | 1,509 (52.6 %) | 428 of 3,470 | 0.8133 / 0.7754 |
| imipenem | 5,928 | 3,218 (45.7 %) | 2,803 (52.7 %) | 390 of 6,306 | 0.8771 / 0.8536 |
| levofloxacin | 3,302 | 1,733 (47.5 %) | 1,468 (55.5 %) | 148 of 3,610 | 0.9246 / 0.9018 |
| piperacillin-tazobactam | 2,597 | 1,384 (46.7 %) | 1,196 (53.9 %) | 194 of 2,829 | 0.8902 / 0.8785 |

Acinetobacter thins further than PsA at the same k (43–48 % at k 4 against PsA's 36–42 %), and the call constraint
cuts far fewer of its nearest-neighbour links (4–13 % at k 4, against the 14–31 % recorded for PsA above).

*The thinned Pseudomonadales tables* — source `pseudomonadales_random_holdout/splits` (arm 0's PsA rows plus
Acinetobacter, train-only, deliberately unbalanced). Read from
`$AMR/processed/thinned_random_holdout/pseudomonadales/sketchlib_prune_k{4,6}/splits/split_manifest.json`. PsA's rows
are the PsA-alone tables' above, exactly; validate, test and ST155 are PsA only. Train, source → k 4 / k 6:

| drug | train, both species | of it Acinetobacter | Acinetobacter with no sketch, dropped | train % R |
|---|---|---|---|---|
| ciprofloxacin | 9,690 → 5,530 / 4,768 | 5,168 → 2,706 / 2,339 | 171 | 72.6 → 71.6 (k 4) |
| ceftazidime | 9,107 → 5,337 / 4,654 | 4,449 → 2,372 / 2,084 | 131 | 61.6 → 60.4 |
| meropenem | 10,620 → 6,161 / 5,364 | 5,798 → 3,128 / 2,737 | 197 | 62.3 → 61.3 |
| tobramycin | 5,901 → 3,330 / 2,852 | 2,339 → 1,232 / 1,065 | 106 | 47.1 → 47.6 |

(The other six drugs' tables are written too.) `check-splits` passes every drug on the pairing — test and ST155
identical to the source's, train and validate subsets, labels unchanged — and fails only on embeddings, as expected:
**the 5,326 kept Acinetobacter genomes of the k 4 tables have no embedding on Codon.**

**Independently recomputed, tobramycin, k 4** (verifier, fresh code, no repo imports, values withheld): 2,233 nodes
(1,459 R, 774 S), 2,452 mutual edges cut to 2,137, 1,232 clusters of which 690 singletons, largest 5, neighbour
0.7543745949449125 on 1,543 scored — all equal to the pipeline's; the partition, the calls and the kept genome of
every cluster equal the list file's; and the thinned table rebuilt from the two lists equals the written one row
for row (5,051 rows, zero differing; 106 unsketched Acinetobacter genomes dropped, all train).

**Numbers of record — the three-order cohort: its source tables, its null, and where its proteins are** (David,
2026-12-12: PsA + Acinetobacter + the Enterobacterales, PsA the only scored species; the null is the unthinned cohort
balanced so that a species which does not help is thinned away).

*Source tables.* `$AMR/processed/pseudomonadales_enterobacterales_random_holdout/splits/` (all ten drugs), built by
`train_pa_thinned_models.sh pool` with `engine/splits/build_amr_holdout_splits`: PsA pinned from and asserted against
`cross_species_cabbage_v2/splits_all10` (9,017 of 9,017 genomes), Acinetobacter (7,423 genomes) and the five
Enterobacterales units (salmonella 46,311 · ecoli_shigella 39,984 · kpsc 25,449 · entero_minor 2,872 · enterobacter
2,620) all in train. Checked through `load_splits` on the four attribution drugs: PsA's labels, train, validate, test
and ST155 rows are arm 0's exactly, in order, and validate and test hold PsA only.

*The null.* `$AMR/processed/thinned_random_holdout/pseudomonadales_enterobacterales/unthinned_balanced/splits/`, by
`engine/splits/balance_species_to_reference_rate` (seed 1): every other species thinned to PsA's train resistance
rate. Read from its `split_manifest.json`:

| drug | target % R | PsA | Acinetobacter | E. coli / Shigella | KpSC | Salmonella | Enterobacter | minor | **train total** |
|---|---|---|---|---|---|---|---|---|---|
| ciprofloxacin | 61.79 | 4,522 | 5,168 → 2,421 | 34,410 → 20,093 | 17,884 → 16,952 | 45,051 → 18,831 | 1,939 → 1,538 | 2,596 → 2,098 | **66,455** of 111,570 |
| ceftazidime | 48.43 | 4,658 | 4,449 → 2,129 | 27,098 → 16,241 | 17,444 → 14,228 | 7,560 → 2,847 | 2,126 → 844 | 2,437 → 2,003 | **42,950** of 65,772 |
| meropenem | 43.47 | 4,822 | 5,798 → 2,252 | 29,186 → 2,915 | 22,250 → 17,402 | 23,722 → 76 | 1,937 → 812 | 2,134 → 704 | **28,983** of 89,849 |
| tobramycin | 34.95 | 3,562 | 2,339 → 1,234 | 11,467 → 9,084 | 10,971 → 9,179 | 2,005 → 1,448 | 1,120 → 872 | 1,374 → 1,307 | **26,686** of 32,838 |

- **The balancing rule is now a module.** The 2026-11-25 tables were written by a builder that was never committed.
  `balance_species_to_reference_rate` keeps the scarcer class whole and `round(n_other × odds)` of the class in
  excess, which reproduces **190 of 190** (drug, split, species) sizes in
  `cross_species_cabbage_v2/splits_all10_balanced/split_manifest.json`. It reproduces that build's sizes and rule,
  **not its draw**: the original seed derivation was not recorded, so the two builds keep different genomes.
- ⚠ **This null is not the 2026-11-25 balanced cohort.** That one split every species into train, validate and
  holdout and balanced each split; here every species but PsA is train-only, so all of its genomes are candidates for
  train (meropenem: 21,909 Enterobacterales train genomes here against 13,737 there, plus 2,252 Acinetobacter, which
  that cohort did not hold).
- Salmonella on meropenem collapses 23,722 → 76, as intended.

*Where the proteins are.* ⚠ **No other species has an embedding on Codon**, and our own Bakta files are on CSD3. But
AllTheBacteria's Bakta annotation is on Codon (`/nfs/research/jlees/shared/AllTheBacteria-Annotation`, shared,
read-only), and **it is the annotation this pipeline took from BakRep**: of the 124,659 Acinetobacter and
Enterobacterales genomes with a call, **94,852 have a PASS record there — every one of the 94,165 genomes whose
annotation our tables mark `origin = bakrep`, plus 687 we annotated ourselves — and the other 29,807 have none**
(read from the two `atb.bakta.*.status.tsv.gz` tables against
`{pseudomonadales,enterobacterales}_cabbage_v2/genomes/bakta_annotation_embedding_input_unfiltered.csv`; written to
`$AMR/processed/thinned_random_holdout/atb_bakta_status_of_cohort.tsv`). Eight genomes compared
(two each of Salmonella, E. coli, KpSC, Acinetobacter; job 52759076): all are **Bakta 1.9.4, database 5.1 full**,
and in all eight the JSON's CDS + sORF count equals our `n_cds` and its pseudogene count equals our `n_pseudo`.
INFERRED from version and counts; coordinates were not compared. Per unit, with / without that annotation:
Acinetobacter 3,639 / 3,784 · E. coli 28,552 / 11,432 · KpSC 18,474 / 6,975 · Salmonella 40,729 / 5,582 · Enterobacter
1,728 / 892 · minor 1,730 / 1,142.

**Numbers of record — the Enterobacterales staged, sketched and thinned by the same rule** (David, 2026-12-12: every
species is thinned, within its own species; done ahead of the embeddings, which are on CSD3 only).

*Assemblies.* Of the 117,236 eligible Enterobacterales genomes
(`$AMR/processed/enterobacterales_genome_neighbours/eligible_enterobacterales.csv`), **113,833 are on Codon in
`$AMR/raw/contigs/`**: 98,473 from AllTheBacteria, 15,326 from NCBI (15,299 in job 52757820, and the 27 whose download
stalled fetched again) and 34 from the portal. **3,403 are not: 2,048 portal genomes whose manifest is not on Codon and
1,355 assembled from reads on CSD3.** Read from `staged_assemblies.tsv` and `staged_assemblies_refetch.tsv` in that
directory. With Acinetobacter's 7,223 the directory holds 121,056 assemblies.

*Sketches.* One per unit, read from `$AMR/processed/<unit>_genome_neighbours/sketchlib/sketchlib_summary.json`; no pair
was unfit in any unit. The three quantile columns are over all pairs, from
`$BACPREDICT_LOGS/sketch-distance-quantiles-{52801509,52804854}.out`.

| unit | cohort | sketched | no assembly | pairs | core max | accessory max | core median | core 99 % | pairs with core > 0.05 |
|---|---|---|---|---|---|---|---|---|---|
| enterobacter | 2,620 | 2,399 | 221 | 2,876,401 | 0.1229 | 0.8998 | 0.0346 | 0.0721 | 46.34 % |
| entero_minor | 2,872 | 2,818 | 54 | 3,969,153 | 0.2289 | 0.9949 | 0.1226 | 0.1758 | 89.21 % |
| kpsc | 25,449 | 24,532 | 917 | 300,897,246 | 0.2909 | 1.0000 | 0.0088 | 0.1004 | 11.16 % |
| salmonella | 46,311 | 45,367 | 944 | 1,029,059,661 | 0.3469 | 0.9999 | 0.0140 | 0.0378 | 0.16 % |
| ecoli_shigella | 39,984 | 38,717 | 1,267 | 749,483,686 | 0.3074 | 1.0000 | 0.0231 | 0.0300 | 0.28 % |

⚠ **In every unit the core maximum is set by a few outlier pairs** — Salmonella's is 0.347 with 99 % of its pairs below
0.038, E. coli's 0.307 with 99 % below 0.030 — and each axis is divided by the unit's own maximum. So, as recorded for
Acinetobacter above, **the core axis is compressed and each unit's "core + accessory" distance is close to its
accessory distance**; PsA's core maximum is 0.0277. This is the plan's assumption 5 (own-unit maxima), David's to
overrule; nothing was changed on account of it.

*Thinning, `prune`, γ 0.80.* Read from `$AMR/processed/<unit>_genome_neighbours/thin/thin_<drug>.csv` (rows `all`).
Each cell is called-and-sketched → kept at k 4 / k 6; within-cluster concordance is 1.0 in all forty rows.

| unit | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---|---|---|---|
| enterobacter | 1,853 → 1,068 / 929 | 2,027 → 1,180 / 1,025 | 1,761 → 1,011 / 875 | 1,084 → 620 / 544 |
| entero_minor | 2,547 → 1,400 / 1,223 | 2,390 → 1,343 / 1,161 | 2,090 → 1,091 / 928 | 1,356 → 754 / 653 |
| kpsc | 17,121 → 9,870 / 8,729 | 16,723 → 9,649 / 8,521 | 21,458 → 12,387 / 10,964 | 10,803 → 6,136 / 5,445 |
| salmonella | 44,230 → 28,497 / 25,739 | 7,236 → 4,446 / 3,904 | 23,335 → 14,665 / 13,052 | 1,886 → 1,205 / 1,052 |
| ecoli_shigella | 33,289 → 19,976 / 17,760 | 26,179 → 16,387 / 14,666 | 28,095 → 16,448 / 14,524 | 11,319 → 7,101 / 6,375 |

Thinning is 36–48 % at k 4 and 42–56 % at k 6. The same files give, at k 4, neighbour concordance and (in brackets)
the share of mutual nearest-neighbour links the call constraint cut:

| unit | ciprofloxacin | ceftazidime | meropenem | tobramycin |
|---|---|---|---|---|
| enterobacter | 0.628 (21.9 %) | 0.649 (22.5 %) | 0.758 (14.7 %) | 0.657 (18.7 %) |
| entero_minor | 0.675 (16.8 %) | 0.665 (21.5 %) | 0.850 (7.9 %) | 0.621 (21.6 %) |
| kpsc | 0.833 (10.7 %) | 0.815 (10.4 %) | 0.842 (9.7 %) | 0.797 (11.3 %) |
| salmonella | 0.888 (7.1 %) | 0.857 (8.2 %) | 0.9996 (0.06 %) | 0.666 (23.2 %) |
| ecoli_shigella | 0.875 (7.7 %) | 0.759 (15.2 %) | 0.959 (2.6 %) | 0.748 (15.9 %) |

Salmonella on meropenem is almost all susceptible, so the constraint cuts 11 of its 19,284 links and the thinning
there is by similarity alone; the balancing below is what removes it.

**Independently recomputed, enterobacter / tobramycin / k 4** (verifier, fresh code, no repo imports, values
withheld): 1,084 nodes (530 R, 554 S), 36 called genomes with no sketch, 1,163 mutual edges cut to 945, 620 clusters of
which 359 singletons, largest 5, reduction 0.4280442804428044, neighbour 0.6565517241379311 on 725 scored, no mixed
cluster — all equal to the pipeline's; the partition, the calls and the kept genome of every cluster equal the list
file's.

**Numbers of record — the three-order cohort, thinned then balanced** (David, 2026-12-12: thin every species, then
balance to thinned PsA's resistance rate). Tables at
`$AMR/processed/thinned_random_holdout/pseudomonadales_enterobacterales/sketchlib_prune_k{4,6}/splits/`, read from
their `split_manifest.json` (md5 `9a490174…` for k 4, `f5103a7d…` for k 6; built at `03b1d55`, seed 1), each balanced
from the thinned table beside it in `splits_before_balancing/` (manifest md5 `0e3d284d…`, `457e9759…`). Train only;
each cell is thinned → thinned and balanced.

*k 4*

| drug | target % R | PsA | Acinetobacter | E. coli / Shigella | KpSC | Salmonella | Enterobacter | minor | **train total** |
|---|---|---|---|---|---|---|---|---|---|
| ciprofloxacin | 60.73 | 2,824 | 2,706 → 1,182 | 19,976 → 12,253 | 9,870 → 9,246 | 28,497 → 12,307 | 1,068 → 860 | 1,400 → 1,126 | **39,798** |
| ceftazidime | 49.24 | 2,965 | 2,372 → 1,204 | 16,387 → 10,243 | 9,649 → 8,280 | 4,446 → 1,647 | 1,180 → 563 | 1,343 → 1,113 | **26,015** |
| meropenem | 43.92 | 3,033 | 3,128 → 1,220 | 16,448 → 1,787 | 12,387 → 9,431 | 14,665 → 75 | 1,011 → 494 | 1,091 → 392 | **16,432** |
| tobramycin | 37.61 | 2,098 | 1,232 → 699 | 7,101 → 5,581 | 6,136 → 5,344 | 1,205 → 857 | 620 → 506 | 754 → 710 | **15,795** |

*k 6*

| drug | target % R | PsA | Acinetobacter | E. coli / Shigella | KpSC | Salmonella | Enterobacter | minor | **train total** |
|---|---|---|---|---|---|---|---|---|---|
| ciprofloxacin | 60.93 | 2,429 | 2,339 → 1,006 | 17,760 → 11,021 | 8,729 → 8,122 | 25,739 → 11,252 | 929 → 740 | 1,223 → 981 | **35,551** |
| ceftazidime | 49.88 | 2,570 | 2,084 → 1,113 | 14,666 → 9,240 | 8,521 → 7,431 | 3,904 → 1,447 | 1,025 → 527 | 1,161 → 942 | **23,270** |
| meropenem | 44.46 | 2,627 | 2,737 → 1,077 | 14,524 → 1,588 | 10,964 → 8,171 | 13,052 → 74 | 875 → 430 | 928 → 342 | **14,309** |
| tobramycin | 38.78 | 1,787 | 1,065 → 617 | 6,375 → 4,951 | 5,445 → 4,866 | 1,052 → 756 | 544 → 443 | 653 → 619 | **14,039** |

- Against the null's train totals above (66,455 / 42,950 / 28,983 / 26,686), the thinned-and-balanced cohort is
  57–61 % of the null at k 4 and 49–54 % at k 6. Validate, test and ST155 are PsA's thinned-table rows, unchanged.
- **The null was rebuilt by the same command and came out byte-identical** (its four tables), so the balancing draw
  is reproducible.
- ⚠ **A genome with no sketch is in the null's pool and not in the thinned arms'.** It cannot be thinned, so the
  builder drops it: 3,011 scoreable train genomes on ciprofloxacin, 2,241 on ceftazidime, 2,687 on meropenem and 595
  on tobramycin, the same at both k (`tables.<drug>.n_unlisted_dropped` in the `splits_before_balancing` manifests;
  on meropenem: E. coli 1,091 · KpSC 792 · Salmonella 387 · Acinetobacter 197 · Enterobacter 176 · minor 44). The
  null and the thinned arms therefore differ by these genomes as well as by the thinning.
- `check-splits` (binary) passes every drug on the pairing at both k and fails only on embeddings, as expected: of
  the k 4 tables' 62,432 distinct genomes 55,035 have no `.pt` on Codon (57,249 and 50,314 at k 6).
- **Independently recomputed, meropenem, k 4** (verifier, fresh code, values withheld): the reference is 1,332 R /
  1,701 S; kept (R, S) per unit — Acinetobacter 536 / 684, E. coli 785 / 1,002, minor 172 / 220, Enterobacter 217 /
  277, KpSC 4,142 / 5,289, Salmonella 33 / 42 — and the train total 16,432 all equal the manifest's; every balanced
  row is a verbatim row of the thinned table; validate, test and ST155 hold PsA only and are unchanged.
- ⚠ **68 train rows of that table carry a fractional label** (0.5, 0.33, 0.67 — a genome with conflicting calls:
  KpSC 50, Enterobacter 10, E. coli 7, PsA 1). They are not scoreable, so they are neither thinned nor balanced, they
  pass through all three tables with `thinned_keep = 0`, and `load_splits` never returns them. Found by the verifier.

**Numbers of record — what the three-order cohort costs to embed and to train on Codon** (David, 2026-12-12: size the
sets and the training, and the cost of re-embedding with ESM, to decide between that and waiting for CSD3). Read from
`$AMR/processed/thinned_random_holdout/pseudomonadales_enterobacterales/genomes_to_embed_per_arm.csv` (md5
`6fb9f7a6…`) and `genomes_to_embed_thinned_arms_only.csv` (md5 `7b6b4390…`), written by
`apps/pa/count_genomes_to_embed_per_arm.py`. Each row is the union of a table's train, validate and test genomes
over the four attribution drugs.

| arm | genomes | embedded on Codon | to embed | of them, AllTheBacteria Bakta on Codon | need our own annotation | proteins to embed | ESM-C, A100 GPU-h |
|---|---|---|---|---|---|---|---|
| null (unthinned, balanced) | 92,412 | 8,729 | 83,683 | 59,881 | 23,802 | 402,647,239 | 305.1 |
| k 4 | 62,208 | 7,173 | 55,035 | 41,042 | 13,993 | 265,011,533 | 200.8 |
| k 6 | 57,025 | 6,711 | 50,314 | 37,509 | 12,805 | 242,234,868 | 183.6 |
| k 4 and k 6 together | 73,163 | 7,433 | 65,730 | 49,587 | 16,143 | 315,253,177 | 238.9 |
| all three arms | 104,826 | 8,729 | 96,097 | 70,354 | 25,743 | 460,062,769 | 348.6 |

Per drug, from the same file — train genomes, optimiser steps per epoch (batch 1 × accumulation 8) and GPU-hours per
epoch **at the 3.47 s per step measured on Codon's A100s** (below):

| drug | null: train / steps / GPU-h | k 4: train / steps / GPU-h | k 6: train / steps / GPU-h |
|---|---|---|---|
| ciprofloxacin | 66,455 / 8,307 / 8.02 | 39,798 / 4,975 / 4.80 | 35,551 / 4,444 / 4.29 |
| ceftazidime | 42,950 / 5,369 / 5.18 | 26,015 / 3,252 / 3.14 | 23,270 / 2,909 / 2.81 |
| meropenem | 28,983 / 3,623 / 3.50 | 16,432 / 2,054 / 1.98 | 14,309 / 1,789 / 1.73 |
| tobramycin | 26,686 / 3,336 / 3.22 | 15,795 / 1,975 / 1.91 | 14,039 / 1,755 / 1.69 |
| **all four** | **19.9** | **11.8** | **10.5** |

- **Training on Codon, measured: 3.47 s per optimiser step** (8 genomes) on an A100 80GB — 5,485 s over 1,579 steps, evaluation passes excluded, pooled over the first six Stage C links (binary, PsA only; per link 3.42–3.62), read from `$BACPREDICT_LOGS/thin-psa-k{4,6}-bin-*-528065{20,24,28,36,44,53}.out`. GPU utilisation 100 %, 24.4 GB of GPU memory (`nvidia-smi` inside job 52806520). CSD3's figure was ~3 s. One validation pass runs at about 0.135 s per genome (600 genomes in 81 s). ⚠ The rate is for PsA genomes, about 6,200 proteins each; the three-order cohort averages about 4,800 (402,647,239 proteins over 83,683 genomes), so its rate has not been measured and the table may overstate it. The MIC interval model's rate has not been read: none of its links had started.
- **All three arms cost 42.3 GPU-hours per epoch per model type** at that rate.
- **ESM-C on Codon, measured** (40 PsA genomes, 247,064 proteins, bf16; `$BACPREDICT_LOGS/esm-timing-a100-52758143.out`
  and `esm-timing-h200-52758144.out`): **A100 16.87 s per genome = 2.728 ms per protein; H200 8.19 s = 1.324 ms.** The
  table's GPU-hours use the A100 rate; an H200 would take 0.485 of them. One genome's file is 11.9 MB.
- **An A100 reproduces the store; an H200 does not, exactly.** Compared in session, the 80 timing outputs then
  deleted (the 40 genomes are listed in `$HPC_WORK/esm_timing/samples.txt`, so the comparison can be re-run): the
  A100's files are byte-identical to `processed/esm` for 39 of the 40 genomes and at cosine 1.000000 for the other;
  the H200's are never byte-identical (per-protein cosine to the A100's: median 0.999982, first percentile 0.999939,
  minimum 0.9639).
- ⚠ **Proteins are the gap, more than GPU time.** The embedding stage reads `<Sample>_protein_sequences.parquet`.
  For the genomes with an AllTheBacteria annotation that file has to be written from Bakta JSON, and no converter
  exists here. The others — 13,993 (k 4) to 25,743 (all arms) — need our own Bakta run, and neither Bakta nor its
  database is installed on Codon.
- ⚠ **The null as defined cannot be completed on Codon.** 3,010 of its 83,683 genomes to embed have neither an
  assembly on Codon nor a shared annotation — 1,803 portal and 1,207 reads-built; per drug 2,336 / 1,402 / 1,008 / 456
  (recounted from the null's tables, the three `staged_assemblies*.tsv` and `atb_bakta_status_of_cohort.tsv`). The
  thinned arms hold none of them, because a genome with no assembly has no sketch.
- Storage: 55,035 to 96,097 files at about 9–12 MB each, roughly 0.5–1.1 TB.

**Numbers of record — Stage A/B for the thinned runs** (meropenem, k 4, 10 genomes, one two-link chain per model type;
link 1 given a 5-minute wall so that link 2 has to resume). Runs at
`$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k4/models/{binary,censored_interval}/smoke/20261212_232850/meropenem`;
checked by `train_pa_thinned_models.sh overfit` at `1514a43`.

| model | link 1 | link 2 | resumed from | loss | AUROC | verdict |
|---|---|---|---|---|---|---|
| binary | 52755044, killed by its wall | 52755045, completed | `checkpoint-74`, early-stopping counter 23 restored | 0.6290 → 0.0000 | 1.000 | PASS (< 0.1) |
| MIC interval | 52755046, killed by its wall | 52755047, completed | `checkpoint-80`, early-stopping counter 13 restored | 25.2287 → 0.3526 (min 0.2952) | 1.000 | PASS (< 0.45) |

- The censored arm's threshold is 0.45, not 0.1: with σ fixed at 0.5 a width-1 exact cell cannot go below
  −log(Φ(1) − Φ(−1)) = 0.3817 (§3.9's rule of record). The driver first applied 0.1 to both types and reported the MIC
  smoke as failed; that was the driver's error, fixed at `1514a43`.
- Peak memory 12.9–15.4 GB (`sacct` MaxRSS), so a Stage C link asks for 64 G and 8 cores.

**Numbers of record — Phase 1c, the thinned PsA models scored on the holdout and on both `test_thinned` subsets.**
Read from `$AMR/processed/thinned_random_holdout/psaonly/readout_{binary,censored_interval}.csv`, written by
`train_pa_thinned_models.sh collect` at `1514a43` from each model's own `eval_scores.npz` — nothing is re-scored, and
each model's `full` row reproduces its `results.json`. `test_thinned k<k>` = the holdout genomes that thinning at that
k would have kept (911 of 1,507 for meropenem at k 4, and so on); the holdout itself is identical for every model and
every subset is a subset of it. AUROC, threshold-free:

| | | **binary** | | | | **MIC interval** | | |
|---|---|---|---|---|---|---|---|---|
| drug | trained on | full | thinned k 4 | thinned k 6 | | full | thinned k 4 | thinned k 6 |
| ciprofloxacin | unthinned | **0.8659** | **0.8391** | **0.8405** | | **0.8559** | 0.8245 | **0.8293** |
| | k 4 | 0.8248 | 0.7968 | 0.7935 | | 0.8521 | **0.8319** | 0.8291 |
| | k 6 | 0.8156 | 0.7978 | 0.8001 | | 0.8359 | 0.8023 | 0.8038 |
| ceftazidime | unthinned | **0.8268** | **0.7910** | **0.7926** | | **0.8421** | **0.8087** | **0.8043** |
| | k 4 | 0.8018 | 0.7652 | 0.7694 | | 0.7982 | 0.7624 | 0.7628 |
| | k 6 | 0.7978 | 0.7541 | 0.7589 | | 0.7923 | 0.7541 | 0.7505 |
| meropenem | unthinned | **0.8809** | **0.8464** | 0.8386 | | **0.8994** | **0.8742** | **0.8649** |
| | k 4 | 0.8675 | 0.8365 | **0.8390** | | 0.8852 | 0.8583 | 0.8512 |
| | k 6 | 0.8685 | 0.8390 | 0.8319 | | 0.8719 | 0.8432 | 0.8266 |
| tobramycin | unthinned | **0.9406** | **0.9154** | **0.9122** | | **0.9321** | **0.9070** | **0.9058** |
| | k 4 | 0.9243 | 0.9032 | 0.8985 | | 0.9233 | 0.8905 | 0.8855 |
| | k 6 | 0.9125 | 0.8862 | 0.8806 | | 0.9182 | 0.8913 | 0.8870 |

- **The unthinned model is ahead in 15 of the 16 like-for-like comparisons.** Comparing each thinned model with its
  unthinned comparator *on the same subset* — including on the de-duplicated `test_thinned` holdout, which is the
  comparison thinning was meant to win — the unthinned model is ahead by 0.007 to 0.054 AUROC everywhere except
  **ciprofloxacin, MIC interval, k 4 on `test_thinned` k 4: 0.8319 against 0.8245, +0.007**. That is the only cell in
  either table where thinning helps.
- **Reading of record (David, 2026-12-13).** *"The model trained with all data will of course do better on thinned and
  full holdout — as it can cheat with phylogenetically very similar samples. The point is, it only beats it by a couple
  of percent and the thinned model will have a much better chance of having to starting to learn important causal
  genes. That will be strengthened with cross species learning."* The unthinned model's advantage is the shortcut
  itself: it keeps the near-identical training genomes that the thinning removes, so on any holdout drawn from the same
  population it reads higher without having learnt anything more. **The number that matters is the size of that
  advantage, and it is small** — a median of about 0.02 AUROC over the sixteen comparisons, 0.007 to 0.054 at the
  extremes — so a model denied the shortcut gives up very little. An earlier framing in this section read the same
  table as thinning having failed; that reading is superseded.
- **The thinned holdout is harder for every model, thinned or not.** The unthinned comparator loses 0.025–0.036 AUROC
  moving from the full holdout to `test_thinned` k 4, and a little more again at k 6 — a property of the subset, not of
  any model.
- **MIC interval degrades less than binary under thinning on three of four drugs.** On the full holdout: ciprofloxacin
  −0.004 (MIC k 4) against −0.041 (binary k 4); meropenem −0.014 against −0.013; tobramycin −0.009 against −0.016.
  **Ceftazidime is the exception**, −0.044 against −0.025, and it is the drug on which the MIC model loses most.
- **k 4 beats k 6 in 18 of the 24 cells where both exist** — the gentler thinning, which keeps more genomes, is the
  better model almost everywhere. Consistent with the loss being driven by training-set size.
- ⚠ **Balanced accuracy moves the other way in places, and it is an operating point, not the model.** The meropenem MIC
  k 4 model reads 0.8014 balanced accuracy on the full holdout against the unthinned 0.7739 (+0.028), with sensitivity
  0.633 → 0.777 — its AUROC is nonetheless 0.014 *lower*. Tobramycin MIC k 4 does the same (+0.024 balanced accuracy,
  −0.009 AUROC). At a fixed 0.5 threshold a thinned training set shifts calibration; ranking is what AUROC measures and
  it does not improve.
- ⚠ **This design cannot separate "less population redundancy" from "less data".** Every thinned model saw 35–45 % fewer
  training genomes than its comparator. A same-size random subsample of the unthinned training set is the control that
  would separate them; it was not in the plan and has not been run.
- **Every run stopped on patience, not on its chain's wall.** The last to finish, ceftazidime binary k 4, stopped at
  epoch 23.94 (`global_step` 8,880) with its best at `checkpoint-3330`, epoch 8.98 — exactly the 15 epochs that
  patience 30 at half-epoch evaluations allows. The ⚠ carried above, that a full 40-epoch schedule does not fit 16 h
  of links, never bound.

**Independently recomputed** (two verifiers, fresh code written from the definitions, no repository module read or
imported, the reported values withheld; both used the `.npz`'s `y_prob`, `y_true` and `sample_ids` and cross-checked
their own tie-corrected rank AUROC against scikit-learn):

| cell | recomputed | n | n resistant | matches the table |
|---|---|---|---|---|
| meropenem, binary, k 4, full holdout | AUROC 0.86754078, balanced accuracy 0.75792730 | 1,507 | 645 | yes, to every digit |
| meropenem, binary, k 4, `test_thinned` k 4 | AUROC 0.83647664, balanced accuracy 0.71686623 | 911 | 392 | yes |
| ciprofloxacin, MIC, k 4, `test_thinned` k 4 | AUROC 0.83191566 | 847 | 537 | yes |
| ciprofloxacin, MIC, unthinned, `test_thinned` k 4 | AUROC 0.82445786 | 847 | 537 | yes |

Both runs also asserted the join: zero holdout genomes missing from either score file, zero genomes in a score file
outside the table's holdout, zero label disagreements between `y_true` and the table's `ast_label`, and — for the
ciprofloxacin pair — a symmetric difference of 0 between the two models' genome sets, so the one cell that favours
thinning is a comparison on exactly the same 847 genomes.

**Numbers of record — the re-embed roster, and what each genome needs.** Read from
`$HPC_WORK/reembed_roster/reembed_routes.tsv` (124,659 rows), built 2026-12-13 by joining
`$AMR/processed/thinned_random_holdout/atb_bakta_status_of_cohort.tsv` against a listing of `$AMR/raw/contigs`.
A genome takes the BakRep route if AllTheBacteria's Bakta release has it (`PASS`), ours if not, and neither if its
contigs are not on Codon. PsA is not in this table: its 9,044 are annotated and embedded already.

| unit | cohort | BakRep | our Bakta | cannot rebuild |
|---|---|---|---|---|
| salmonella | 46,311 | 40,729 | 4,638 | 944 |
| ecoli_shigella | 39,984 | 28,552 | 10,165 | 1,267 |
| kpsc | 25,449 | 18,474 | 6,058 | 917 |
| acinetobacter | 7,423 | 3,639 | 3,584 | 200 |
| entero_minor | 2,872 | 1,730 | 1,088 | 54 |
| enterobacter | 2,620 | 1,728 | 671 | 221 |
| **all** | **124,659** | **94,852** | **26,204** | **3,603** |

- Rosters: `bakrep_roster.tsv` (94,852) and `bakta_run_roster.tsv` (26,204), both `Sample<TAB>$AMR/raw/contigs/<Sample>.fna.gz`,
  the form `bakta.py ingest` and `run_bakta_array.sh` read. Split into `bakrep_half_{00,01}.tsv` (47,311 / 47,541,
  verified disjoint) so two ingest jobs run 16 streams between them.
- **The 3,603 that cannot be rebuilt** are every `portal_gff` (2,048) and every `shovill` (1,555) genome: no contigs
  on Codon and no AllTheBacteria annotation, so there is nothing here to annotate from. 2.9 % of the cohort, mostly
  *E. coli*/*Shigella* and *Salmonella*. They drop out of every arm, the null included.
- **Why BakRep and not the AllTheBacteria tars already on Codon.** That copy is **JSON only** — its `README.md` says
  so and `atb.bakta.r0.2.status.tsv.gz` has 1,932,812 rows, one `.bakta.json` per sample and no GFF3. No code in this
  repo takes protein sequences from a Bakta JSON; `extract_proteins_from_gff_fna` translates each CDS out of the
  contigs with table 11 from GFF3 coordinates, and that is the store PsA was built with. Using Bakta's own `aa` would
  be a second protein source. The tars stay as a no-network fallback.
- **BakRep still serves the release of record and answers for this cohort.** A fetched GFF3 reads
  `# Software: v1.9.4` / `# Database: v5.1, full`, and 39 of 39 probe samples spread across the six units resolved —
  five returned a connection failure at four concurrent streams and all five returned 200 on a sequential retry.
- **What follows, and what it costs.** Our own Bakta on the 26,204 ≈ 26,200 core-hours (CSD3 measured ~1 core-hour a
  genome, array `41747019`); `collate`; protein parquets ≈ 1 h on 32 cores and 266 GB (CSD3 wrote 67,326 in 26 min,
  job `41582191`); ESM-C on 121,056 genomes ≈ **440 A100 GPU-hours and 1.44 TB** at the 2.728 ms per protein measured
  on a Codon A100 and this cohort's ~4,800 proteins a genome. New disk ≈ 1.9 TB against 76 TB free.
- **Codon limits read 2026-12-13, which make this straightforward**: `MaxArraySize` 80,000 (CSD3's is 10,000), so the
  Bakta run is one array of 6,551 tasks at `CHUNK=4`; QOS `cpu_queues` allows cpu=4,000 and mem=30T per account; the
  `gpu` partition's wall is **30 days**, so the embedding array needs no four-hour chaining; and a compute node's
  `$TMPDIR` is a private `/tmp` on a 3.5 T local device, which is Bakta's work directory.
- **Two calls taken rather than asked.** Embed the whole 121,056 rather than the 96,097 the four drugs' arms need:
  +26 %, and it covers all ten drugs and any future k, where a later top-up would mean redoing the annotation too.
  And run our own Bakta on all 26,204, including the 18,644 whose assemblies came from NCBI and which carry NCBI's
  own annotation — that would cut the run to ~7,500 core-hours, but core-hours are cheap and one annotation source
  across the cohort is worth more than the saving.

**In flight (2026-12-13).**
- **Stage C for PsA alone is complete: all 16 chains finished**, every one on early stopping, none needing its chain
  continued. The last, ceftazidime binary k 4, stopped at epoch 23.94 with its best at `checkpoint-3330`, epoch 8.98.
  Models at `$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k<k>/models/<binary|censored_interval>/<drug>/`,
  job ids between 52806520 and 52806615, one A100, 8 cores, 64 G a link.
- **The MIC interval model's step rate is the binary model's**: 3.44 s/step (`thin-psa-k6-mic-tobramycin-52806612`)
  and 3.60 s/step (`thin-psa-k4-mic-meropenem-52806586`), bracketing the 3.47 s/step measured on the binary links, so
  the GPU-hour table above needs no revision for model type.
- **The BakRep annotation pull: two jobs, 52973026 and 52973027**, one per disjoint half of the roster, 8 streams
  each. `datamover`, 8 cores, 16 G, 48 h. **The rate is settled at 0.694 s a genome across the two jobs** — 864 new
  `*.bakta.gff3.gz` over a clean 600 s window once both jobs were past the genomes the cancelled single job had
  already fetched — so **~18.0 h for the 93,483 then outstanding**, comfortably inside the 48 h wall and no further
  resplit needed. It is exactly half the 1.389 s a genome that eight streams measured, which is why the roster was
  split. (An earlier reading of 0.352 s a genome, quoted in the previous version of this bullet, was flattered by
  job 52973026 skipping the 433 genomes already on disk; it was never a measurement.) At 4 h 20 the two jobs had
  **23,658 `ingested`, 64 `refused:names`, 3 `error:transient`**, holding the rate at 0.667 s a genome and leaving
  about 13 h. **Both finished on 2026-12-14** after 17:59:49 and 18:20:05 — within a quarter-hour of the 18.0 h
  predicted from the 0.694 s rate. **Final tally over the whole route: 94,145 of 94,851 `ingested`, 686
  `refused:names`, 21 `error:transient`** (`$HPC_WORK/reembed_roster/bakrep_ingest_status_0{0,1}.tsv`). Both jobs
  are recorded `FAILED` by sacct — a non-zero exit at the end — but each printed its complete summary and each
  roster is fully decided: 47,148 + 46,997 + 686 + 21 = 94,852, so nothing was left undone.
  - **`refused:names` is a real category, not noise, and it was not foreseen.** The ingest refuses a BakRep GFF3
    whose contigs are ours *under other names* — identical sequences, different identifiers — because the GFF3's
    seqids would not join to our contigs file (`IngestRefused: … BakRep's contigs are ours under other names
    (174/280 identical by name; the same 280 sequences)`). At 64 of 23,722 decided it was **0.27 %**, extrapolating
    to ~260 genomes over the whole route. **That extrapolation was low by a factor of 2.6: the final count is 686**,
    0.72 % of the route, and it rose through the run rather than holding — so the early rate was not representative
    and should not have been extrapolated from. With the 21 `error:transient` that is **707 genomes**, all of which
    have contigs locally. They were annotated by `bakta-gapfill` (below).
- **`bakta-env-db` (52953294)** fetched **v5.1, type=full, 2024-01-19, DOI 10.5281/zenodo.10522951** — the release
  of record — 39,401,553,410 bytes to `$AMR/raw/bakta_db/db.tar.gz`, and is now unpacking it into
  `$AMR/raw/bakta_db/db/` (`version.json`, `psc.dmnd`, `pfam.h3*`, `rRNA.i1*` and the rest already written). The pixi `bakta` environment built and reports `bakta 1.9.4` with `amrfinder` in its `bin`.
  Its first attempt (52917592) died in 12 s: the script called `$BIN/bakta_db` without that `bin` on `PATH`, and
  `bakta_db`'s dependency check shells out to `amrfinder` by name. Nothing had downloaded; the script now exports
  `PATH` first.
- **The BakRep route is proven end to end on Codon, from its GFF3 to a protein parquet.** Four ingested genomes
  (`SAMD00061232`, `SAMD00061290`, `SAMD00126399`, `SAMD00126428`) were put through `bakta collate` and then
  `preprocess_assemblies_to_protein_sequences`. `collate` accepted **4 of 4, `origin {'bakrep': 4}`**, writing the
  seven-column `bakta_annotation.csv` the protein step expects. The protein counts come out at **4,616 / 4,534 /
  4,991 / 5,000**, each exactly `n_cds − n_pseudo` from that genome's own `.bakta.ingest.json` (4,643−27 /
  4,559−25 / 4,997−6 / 5,007−7) — so the extractor reproduces BakRep's own CDS count to the protein, with
  **100 % of sequences starting M, zero internal stops and zero X** in all four, the same profile as three genomes
  read from the PsA store that CSD3 built (6,087 / 6,130 / 6,255 proteins, 100 % M, zero internal stops). Mean
  protein length is 300–309 against PsA's 320–321, which is the species difference, not a parse. Extraction ran at
  **1.4 s a genome on four workers**, so the whole 121,056 is ~47 core-hours. This matters because **94,852 of the
  121,056 genomes come down this route**, and it had never been exercised on Codon. Probe artifacts deleted.
- **The Bakta canary: 16 genomes, two from each of the six units plus four BakRep already annotates, all passed**
  (`bakta-canary`, 52981198, 4 tasks × 4 genomes, `standard`, 10 cores, 64 G, 1:30:00; outputs at
  `$HPC_WORK/bakta_canary/`). Four extensions plus `run.json` for every genome, **zero gzip failures, zero task
  failures**. `collate` accepted **16 of 16 as `origin {'bakta_run': 16}`**, telling our runs from BakRep's; protein
  extraction then returned **exactly `n_cds − n_pseudo` for all 16**, 100 % starting M, zero internal stops, across
  every unit. One genome, `SAMD00133979`, carries 62 X-bearing proteins — ambiguous bases in a draft assembly,
  handled as designed; no other canary genome has one.
- **Numbers of record — what a Bakta genome costs on Codon.** Per-genome wall, from each `run.json`'s own `seconds`:
  **281 s at 10 cores, mean over the 16** (range 255–547), against the **543 s at 8 threads** the array script's
  header records for Klebsiella on CSD3. So the 26,204-genome run is **~20,500 core-hours**, not the ~32,000–40,000
  that header implies and not the ~26,200 quoted before it. Peak memory is **12.0 GiB** (`sacct` MaxRSS 12,588,980 K;
  the `run.json` `max_child_rss_gb` range is 7.97–12.15), against the **64 G inherited from CSD3** — so the full
  array should ask **24 G**, which also lets far more tasks share a node.
- **Numbers of record — our Codon Bakta reproduces BakRep's annotation byte for byte.** Four genomes
  (`SAMD00467120` acinetobacter, `SAMD00126358` ecoli_shigella, `SAMD00497429` entero_minor, `SAMD00497421`
  enterobacter) were annotated by us into a separate directory and set against the copies BakRep had already
  delivered. **The two GFF3 files decompress to identical bytes in all four cases** — equal md5 of `zcat`, and an
  empty `diff` over every header and feature line — differing only in gzip container size and mtime. Our runs are
  genuine, not a copy: each `run.json` records its own `seconds` (254.7 / 267.9 / 547.0 / 362.8), its
  `max_child_rss_gb`, the host `hl-codon-cn-037`, the flags `--keep-contig-headers --skip-plot` and that genome's own
  `contigs_md5`, all written at 18:35 against BakRep's 18:07. Bakta's GFF3 carries no timestamp, which is what lets
  two independent installations agree exactly. **The consequence: mixing BakRep's 94,852 genomes with our 26,204
  introduces nothing** — they are the same annotation.
  - ⚠ **The protein-level comparison that first produced this is circular and must not be quoted as the evidence.**
    Proteins extracted from byte-identical files are identical by construction, so the Jaccard of 1.0000 measured
    over the four protein multisets (3,596 / 4,886 / 4,766 / 4,208, zero on either side only) says nothing about
    two independent executions. **The file identity is the result; the protein identity follows from it.** This was
    caught by the independent verifier, not by the first reading.
  - What the verifier's recompute *does* establish is the **protein extractor**: a from-scratch table-11 translator,
    written to the definitions and importing nothing from this repo, returned the same four counts and the same
    pseudogene skips (2 / 10 / 8 / 2 of 3,598 / 4,896 / 4,774 / 4,210 CDS lines), with zero unmappable features,
    zero slices not a multiple of three and zero 5'-partial features. Alternative start codons recoded to M:
    239 / 434 / 404 / 389.
  - Caveat, measured: `transl_except` attributes are present on 3 / 2 / 3 features of three of these genomes and are
    honoured by **neither** our extractor nor the verifier's, so selenocysteine and pyrrolysine recoding is not
    modelled — at most three proteins a genome.
- **The full Bakta run is away: `bakta-reembed`, 53310387, an array of 6,551 tasks over the 26,204 genomes.**
  `standard`, 10 cores, 24 G, 1:30:00 a task, `CHUNK=4`, throttled `%150` (1,500 cores, 37 % of the 4,000-core
  `cpu_queues` cap), from worktree `bacpredict-ad0066c` with `EXPECT_SHA=ad0066c` and `BAKTA_TMP_BASE=/tmp`; output
  into the shared `$AMR/raw/bakta` beside BakRep's. **Cost of record: 20,454 core-hours** — 26,204 × the canary's
  measured 281 s a genome × 10 cores — and about 14 h of wall. 150 tasks went straight to RUNNING across ~60 nodes;
  `ReqTRES=cpu=10,mem=24G` confirmed on task 0, zero failures at submission.
  - **It finished 2026-12-14: 6,530 of 6,551 tasks `COMPLETED`, 21 `TIMEOUT`** — 0.3 % of tasks hit the 1:30:00
    wall. **A timed-out task is not a lost task**: `CHUNK=4` writes each genome as it finishes, so the 21 killed
    tasks cost **7 genomes, not 84**. The arithmetic that matters is the roster, not the task list: of the 26,204
    roster samples, 26,197 had a `*.bakta.gff3.gz` and **7 did not**. The 1:30:00 wall was set from the canary's
    281 s mean a genome (4 × 281 = 19 min); the tail is much longer than the mean, and a wall sized on a mean will
    always clip it.
  - **The two routes are disjoint, checked before submitting:** of the 26,204, **0** already had a
    `*.bakta.gff3.gz` in `$AMR/raw/bakta`, so `--skip-existing` skips nothing and nothing of BakRep's can be
    overwritten. The roster `$HPC_WORK/reembed_roster/bakta_run_roster.tsv` is 26,204 rows, two columns, 26,204
    distinct samples, **zero missing contigs files**, and 26,204 = 4 × 6,551 exactly, so no task is short.
  - **`/tmp` on a Codon compute node is 3.3 T and writable** (`TMPDIR=/tmp`; `/slurm` is read-only, `/scratch`
    absent) — measured by a 2-minute `srun`, which is why `BAKTA_TMP_BASE=/tmp`. The script's CSD3 fallback would
    have written under `$HOME`.
- **Numbers of record — the AllTheBacteria Bakta annotations already on Codon, and exactly what they cover.**
  `/nfs/research/jlees/shared/AllTheBacteria-Annotation` (Shenwei Shen, `iqbal` group, read-only by convention) is
  the full ATB Bakta release: **942 `tar.xz`, 1,932,812 samples**, with `atb.bakta.r0.2` and
  `atb.bakta.incr_release.202408` status tables beside them.
  - **It is the same software we run.** One JSON extracted and read reports `{"bakta": "1.9.4", "db": {"version":
    "5.1", "type": "full"}}` — the pair the canary proved deterministic.
  - **It is JSON, not GFF3, but the JSON is not a summary.** `SAMD00467120.bakta.json` (16.2 MB) holds `features`
    with **`aa` for every one of its 3,597 CDS**, plus `contig`/`start`/`stop`/`strand`/`product`, *and* the 38
    contig nucleotide sequences themselves. 3,597 cds + 1 sORF − 2 pseudo = **3,596 proteins, exactly what our own
    Bakta run and our GFF3 extractor produced for that genome** (its `run.json`: `n_cds 3598, n_pseudo 2`); 100 %
    start M, zero internal stops.
  - **Coverage is complete on one route and zero on the other.** All **94,852** genomes of the BakRep route are
    `assembly_source=atb`, `atb_bakta_status=PASS`, and name **411 distinct tars, all present locally** (1,082 GB,
    mean 2.63 GB). **None of the 26,204** is there: 25,917 `absent` from ATB and 287 ATB `FAIL`. The 3,603
    unrebuildable are all `absent` *and* `contigs=False`.
  - **So the store cannot shrink the Bakta run, but it does make the pull optional.** Extracting one member cost
    **286 s** (single-threaded xz over a 2.4 GB tar), so all 411 is **~36 core-hours, about 1 h wall at 32
    workers**, with no network and no `refused:names` (the JSON carries its own contig names and the `aa` directly,
    so nothing has to join to our contigs). **Not taken**: it would change the protein source for 78 % of the
    cohort from our table-11 translation to Bakta's own `aa`, the pull is already a third done on the path verified
    end to end, and its remaining ~13 h is not the critical path. Kept as the cross-check and the fallback.
- **ESM-C is embedding already, on the fraction of the cohort that is annotated — the chain does not wait for the
  rest.** `$AMR/processed/cross_species_reembed/genomes/` is the cohort folder; a frozen snapshot of the BakRep
  statuses gave **24,142 `ingested` genomes** (`ready_batch1.samples`), and all four stages ran tonight:

  | stage | job | result | cost |
  |---|---|---|---|
  | `collate` | 53318724 | **24,142 of 24,142, `origin {'bakrep': 24142}`**, no problems file | 3:56, 16 cores, 249 MB |
  | `proteins` | 53321447 | **24,142 parquets, zero errors**, 3,490 genomes/min | 7:38, 32 cores, 3.4 GB |
  | `check-proteins` | 53333068 | **PASS** — 24,142/24,142 with a parquet, protein count = CDS − pseudogenes for all 24,142, contigs unchanged since annotation for all 24,142, `problems.csv` 0 rows | 9 s, 32 cores |
  | `submit` | **53333294** | **81 tasks of ≤299**, `ESM_CONCURRENT=12`, sample list md5 `2eb4aea0…` | 1 A100, 8 cores, 64 G, 4 h a task |

  First reading from the array: **200 `.pt` in its first 4 minutes across 12 tasks ≈ 14 s a genome**, against the
  13 s the driver's header records from CSD3 — so the 437 A100-hour estimate for all 121,056 stands.
  `processed/esm` went 9,044 → 9,244; `processed/protein_sequences` 9,044 → 33,186.
- **The annotation stage is complete: 130,100 genomes carry a Bakta GFF3 in `$AMR/raw/bakta`** (2026-12-14).
  9,044 PsA + 94,145 from the BakRep pull + 26,911 from our own Bakta runs. Nothing on the re-embed roster is
  unannotated.
  - **`bakta-gapfill` (54143783) closed the last 714.** 179 tasks of `CHUNK=4`, 10 cores, 24 G, **6:00:00** a task
    (the wall raised from 1:30:00 after the tail clipped the main array), `%100`. Roster
    `$HPC_WORK/reembed_roster/bakta_gap_roster.tsv` = the 7 the main array lost to the wall + the 707 BakRep
    refused — all 714 with contigs on disk. **All 179 tasks `COMPLETED`, and all 714 verified present afterwards
    by checking each sample's `.bakta.gff3.gz` directly, not by counting tasks.** An earlier 14-task resubmission
    (53757301) of the first-seen timeouts also completed.
- **Batch 2 of the ESM chain: 96,200 genomes, every stage passed, array 54161502 running.** The cohort is every
  annotated genome without a protein parquet, pinned to a table built *before* `bakta-gapfill` started so its
  output could not race the collate (checked: zero overlap between the two sets).

  | stage | job | result |
  |---|---|---|
  | collate | 54146860 | **96,200 of 96,200**, `origin {'bakrep': 70,003, 'bakta_run': 26,197}` — first run to collate both routes into one table. 16 cores, 32 G, **14:31** |
  | proteins | 54152448 | **COMPLETED in 16:20**, 32 cores, 96 G — 5,890 genomes a minute |
  | check-proteins | 54160785 | **PASS**: protein count = CDS − pseudogenes **96,200/96,200**; contigs unchanged since annotation **96,200/96,200**; `problems.csv` **0 rows** |
  | submit | **54161502** | **321 tasks of ≤300**, `ESM_CONCURRENT=12`, list md5 `cb888038…` — 1 A100, 8 cores, 64 G, 4 h a task |

  At ~14 s a genome that is **≈374 A100-hours**, about 30 h of wall at 12 concurrent. The origin split is the
  arithmetic of the whole re-embed: 70,003 + batch 1's 24,142 = **94,145**, the BakRep pull exactly; 26,197 is the
  main Bakta array's 26,204 roster less the 7 it lost to the wall.
  - ⚠ **The collate job's summary line was lost because `-o` and `-e` named one file.** Two streams opened
    separately on the same path keep separate offsets and overwrite each other; only `wrote …` survived. The
    `origin` counts above were **recomputed from the annotation table's own `origin` column**, not read from a log.
    Give a job distinct `-o`/`-e` paths, or `-o` alone.
  - **Batch 3 — the 714 gap-filled genomes — is through its CPU stages** (`54162381` collate, all 714
    `origin {'bakta_run': 714}`; `54162529` proteins in **35 s**; `54162929` check-proteins **COMPLETED**), under
    its own cohort table `bakta_annotation_ready_batch3.csv`. Its ESM submit is **held until 54161502 drains**,
    because `submit` rewrites `$GEN/esm_samples_to_embed.txt` and the live array is pinned to that file's md5 (the
    driver refuses it anyway while an `esm-embeddings` array is live,
    `build_embeddings_reusing_built.sh:355`). **Protein parquets then stand at 130,100 — every annotated genome.**
- ⚠ **The driver's stages each *submit* a job; they do not do the work, so they cannot be chained inside one job.**
  A first attempt at batch 2 (53757119) ran all four stages inside a single `sbatch`. Collate succeeded — it is a
  direct `python -m` call — and then `proteins` died on `ARRAY_REPO: set ARRAY_REPO to a detached worktree at the
  SHA to run`. `ARRAY_REPO` was the proximate cause, but the shape was wrong regardless: `proteins`,
  `check-proteins`, `link-kp`, `submit` and `check` all `sbatch` and return, so a wrapper would have exited
  seconds later having queued nothing. **The correct shape is a login-node supervisor** that calls each stage and
  waits on the job it submits; `$HPC_WORK/reembed_batch2/supervise_batch2.sh` is that script, launched with
  `setsid nohup` so it survives the SSH session, logging to `supervisor.log`, and dying loudly rather than
  skipping a stage. Each stage also refuses to start while a job of its own name is live, so the waits are not
  optional. **Cost of the error: about six hours of idle A100 time**; nothing was corrupted and no work was lost.
- **Numbers of record — how Codon routes a GPU job, measured with `sbatch --test-only`.** This decides whether the
  array runs tonight or in two days, and none of it is in the cluster doc.
  - The submit plugin **silently rewrites `--partition=ampere` to `short_gpu`**, so `esm_embeddings_array.sh`'s
    CSD3 header needs no edit on Codon. Naming `gpu` explicitly is **refused** (`Specifying gpu partition is not
    allowed, Please use '--gres'`), which is why `BACPREDICT_GPU_PARTITION` must stay empty.
  - **Walltime alone picks the partition, and the cliff is at 4 h.** `--time=04:00:00` → `short_gpu`, *"to start at
    2026-12-13T22:39"* (immediately). `--time=04:01:00` → `gpu`, *"to start at 2026-12-15T22:06"* — **two days
    later**. The ESM array's hard-coded 4 h is therefore load-bearing, not a convention.
  - The plugin also refuses a GPU job with neither `--mem` nor `--mem-per-cpu`.
  - **`$HF_HOME` on Codon already holds the pinned ESM-C revision** `Synthyra/ESMplusplus_small@0c0b9c57a7c3…`
    (`$HPC_WORK/cache/hf/hub/models--Synthyra--ESMplusplus_small`, and the revisions TSV beside it), so the GPU
    nodes need no network.
- ⚠ **The ESM array must always be given `SAMPLES` and `SAMPLES_MD5`, and incremental batches must not share one
  list file.** Without `SAMPLES` each task counts `TOTAL` by globbing the parquet directory *at the moment it
  starts* (`esm_embeddings_array.sh:83`) and Python re-globs it (`generate_embeddings.py:160`), so while parquets
  are still landing the tasks compute different `CHUNK`/`START`/`END` over different sorted lists: genomes are
  dropped or embedded twice and **every task still exits 0**. With a list, the slice is cut from the full list
  *before* `--skip-existing` filters it, which the code's own comment says was added after "a race where
  late-starting tasks indexed a shrunken list and left gaps no task covered". Rewriting a list in place kills the
  pending tasks of any array pinned to its md5 (exit 3), so each batch gets its own cohort table and its own list.
  Two further traps the code makes silent: a listed genome with no parquet aborts its whole task before the model
  loads, and `--skip-existing` tests existence only — a `.pt` is never regenerated when its parquet changes
  (`check_cohort_store` is the only guard).
- ⚠ **`bakta collate` is all-or-nothing and destructive, so it can only ever be given finished genomes.** One
  genome without exactly one current annotation fails the whole run, and the failure path **deletes any existing
  `--out`** (`bakta.py:622-628`) — so collating the full 121,056 cohort while part of it is still annotating would
  both produce nothing and destroy the table already in use. Each increment therefore gets its own
  `bakta_annotation_<stem>.csv`. Re-collating is cheap (24,142 in 4 min at 16 cores), so the cost of redoing it per
  batch is nil.
- ⚠ **The Codon annotations will not carry CSD3's tool-environment fingerprint** — a provenance fact with, as the canary now shows, no consequence for the data. `bakta.py` fingerprints the pixi
  env's `conda-meta` filenames together with the database's `version.json` and the AMRFinderPlus database version, so
  a fresh solve gives a different md5 at the same Bakta 1.9.4 and DB v5.1. CSD3's reference run roster is not on
  Codon in any case: PsA's 9,044 GFF3 arrived as a bare transfer block with no `.ingest.json` or `.run.json` beside
  them, so `collate` could not accept them and nothing here re-collates PsA. The rebuilt species are internally
  consistent under the new fingerprint, which is what their `collate` will pin.
- **The cluster-specific lines are now settings, not constants.** `run_bakta_array.sh` takes `BAKTA_TMP_BASE` (Codon
  has no `/local`, and the old fallback would have written Bakta's work directory under `$HOME`); on Codon the base is
  `/tmp`, which Slurm gives each job privately on a 3.5 T local device. `build_embeddings_reusing_built.sh` — the
  driver behind `build_acinetobacter_embeddings.sh` and the cabbage_v2 wrappers — now reads
  `BACPREDICT_{LOGS,CPU_ACCOUNT,CPU_PARTITION,GPU_ACCOUNT,GPU_PARTITION,GPU_GRES}` from the profile and passes the GPU
  array its `-o/-e` and `LOG_ROOT`. CSD3's values remain the defaults.
- Nothing else of this layer is running.

**Decision of record (David, 2026-12-13): re-embed on Codon.** Told that wave 9 was planned and never ran — *"So, we
planned to transfer this from csd3 and it didn't? Then we have to re-embed."* Acinetobacter and Enterobacterales are
annotated and embedded again on Codon rather than pulled from CSD3, for all three arms (PsA + Acinetobacter +
Enterobacterales). The held transfer rows remain available if that is ever reversed.

**Decision of record (David, 2026-12-15): early stopping is 12 epochs, for every arm and both model types.**
*"In general, in my view the early stopping should be 12 epochs. Long."* This replaces the two comparator recipes,
which were never the same as each other: binary stopped on patience 30 at half-epoch evaluations (= 15 epochs), MIC
interval on patience 15 at 250-step evaluations (≈ 10 epochs on thinned PsA, and far less than one epoch on arm iii).

**Numbers of record — the three-order cohort as `load_splits` will actually see it** (2026-12-15). Train rows and
%R per drug, read from `$AMR/processed/thinned_random_holdout/pseudomonadales_enterobacterales/…/splits/<drug>_split.csv`
and from `genomes_to_embed_per_arm.csv`. The PsA holdout is identical in every arm (1,393 / 1,472 / 1,507 / 1,093), so
the arms are directly comparable.

| drug | raw cross-species | thinned k 4 | balanced only (null) | k 4 + balanced | k 6 + balanced |
|---|---|---|---|---|---|
| ciprofloxacin | 111,570 (39.3 %R) | 66,341 (38.7) | 66,455 (61.8) | 39,798 (60.7) | 35,551 (60.9) |
| ceftazidime | 65,772 (42.0) | 38,342 (41.6) | 42,950 (48.4) | 26,015 (49.2) | 23,270 (49.9) |
| meropenem | 89,849 (18.0) | 51,763 (17.6) | 28,983 (43.5) | 16,432 (43.9) | 14,309 (44.5) |
| tobramycin | 32,838 (39.7) | 19,146 (40.4) | 26,686 (35.0) | 15,795 (37.6) | 14,039 (38.8) |

- **Thinning is class-balance neutral and near-constant.** It removes **40.5–42.4 %** at k 4 and **47.0–49.1 %** at
  k 6 on every drug, and moves %R by at most **0.9 pp** (39.3→38.7, 42.0→41.6, 18.0→17.6, 39.7→40.4). That follows
  from the prune constraint: a CPM cluster cannot straddle a call, so one representative per cluster keeps the R:S
  ratio. It is deduplication and nothing else.
- **Balancing is what moves the class structure, and it is wildly uneven**: −18.7 % on tobramycin, −34.7 % on
  ceftazidime, −40.4 % on ciprofloxacin, **−67.7 % on meropenem**, where Salmonella collapses 23,722 → 76 (raw) and
  14,665 → 75 (thinned). It also *lowers* tobramycin's %R (39.7 → 35.0) while raising every other drug's, because it
  targets PsA's own rate and PsA is the less resistant party for that drug.
- **Stacked, raw → k 4 + balanced is −51.9 % to −81.7 %**, and raw → k 6 + balanced is −57.3 % to −84.1 %. Most of
  meropenem's cut is balancing, not thinning.

**⚠ Two counts that look like the same number, and differ by the intermediate AST calls.** A split table's train rows
and its *trainable* train rows are not the same: `load_splits._read_clean_rows` keeps only `ast_label` in {0, 1}
(`load_splits.py:52`), and every one of these tables also carries fractional labels written by
`build_amr_holdout_splits` where replicate calls disagreed — **24 rows in ciprofloxacin, 5 in ceftazidime, 68 in
meropenem (58 at 0.5, 4 at ⅓, 6 at ⅔), 6 in tobramycin**, identical in all five directories, plus one each in the
ciprofloxacin and tobramycin holdouts. `genomes_to_embed_per_arm.csv` reports the trainable count; a plain row count of
the CSV reports 5–68 more. The table above uses the trainable count throughout. The discrepancy is ≤ 0.23 % and
changes no percentage to one decimal place, but the two numbers must not be mixed in one table.

**Numbers of record — the end-to-end cost of a training step on Codon is 4.10 s, not 3.47 s.** Measured across all
sixteen Phase 1c runs as (summed `sacct -X ElapsedRaw` over each run's four chain links) ÷ (`trainer_state.json`'s
`global_step`): **mean 4.101 s/step, range 3.905–4.399, n = 16**. The 3.47 s recorded above is the *optimiser* step
rate read from progress lines; the difference is the **18 % overhead** of evaluation passes, checkpoint writes, link
startup and the dataloader skip on each of the three resumes. **Plan GPU-hours with the end-to-end figure.** It
raises the three-arm cost from the 42.3 GPU-hours per epoch per model type recorded above to **49.9**, so at the
observed ~20 epochs a run, arm iii is **≈ 1,000 GPU-hours per model type, ≈ 2,000 for binary + MIC**; arm ii adds
≈ 220 and putting arm i on the same rule adds ≈ 220. Against the account's 16-GPU cap, shared with the Nuna and
attribution work, that is one to two weeks of wall clock. ⚠ Both rates are for PsA genomes (~6,200 proteins); the
three-order cohort averages ~4,800, so its rate is still unmeasured.

**Numbers of record — where Phase 1c's sixteen runs actually converged**, from each run's `trainer_state.json`
(`epoch × best_global_step / global_step`). **Best epoch: median 8.2, range 3.5–18.5. Total epochs: median 20.3,
range 15.5–26.8.** All sixteen stopped on patience; none reached its step ceiling. A patience of 12 epochs would end
a median run at ≈ 20.2 epochs — almost exactly what these runs did, so the new rule is close to current practice
rather than a change of regime. Two runs, **k 4 MIC tobramycin and k 6 binary tobramycin, hold their best at the
final recorded step**, and two more converged very late (k 6 MIC ciprofloxacin 15.6 of 21.4, k 6 MIC meropenem 17.5
of 20.5): the Phase 1c read-out may therefore understate the thinned models slightly, since they are the runs with
fewest genomes and most epochs to run.

**⚠ An epoch of arm iii's null ciprofloxacin is 9.5 h; `short_gpu`'s wall is 4 h.** At 4.101 s/step, five of arm
iii's twelve runs have an epoch longer than one chain link (null cipro 9.5 h, null ceftazidime 6.1 h, k 4 cipro 5.7 h,
k 6 cipro 5.1 h, null meropenem 4.1 h). The trainer sets `save_strategy = eval_strategy`, so per-epoch evaluation
means per-epoch checkpoints — and a chained run whose epoch exceeds its link would be killed before ever writing one
and would make no progress, indefinitely. Two ways to honour the 12-epoch rule: run arm iii as single jobs on the
**`gpu`** partition (`MaxTime` 30 days, 15 nodes, same hardware as `short_gpu`'s 16; it only queues longer to start),
which is the rule exactly as stated and removes the resume chain altogether; or keep sub-epoch evaluation and express
patience in epochs (every ¼ epoch, patience 48), which keeps 4-hour links but is a different estimator — four times
the evaluations, so four times the chances of selecting a noise spike. **Open — David's, as a statistical choice.**

**Open observation — the per-species thinning rate does not track cohort redundancy.** Share of train rows removed at
k 4, read from the source and `splits_before_balancing` tables, identical in ordering on a drug that is 18 %R and one
that is 39 %R:

| species | meropenem | ciprofloxacin |
|---|---|---|
| entero_minor | −48.9 % | −46.1 % |
| enterobacter | −47.6 % | −44.9 % |
| acinetobacter | −46.1 % | −47.6 % |
| kpsc | −44.2 % | −44.8 % |
| ecoli_shigella | −43.6 % | −41.9 % |
| **salmonella** | **−38.2 %** | **−36.7 %** |
| **paeruginosa** | **−37.1 %** | **−37.5 %** |

The two cohorts that should be most redundant — Salmonella (23,722 genomes over few serovars) and PsA (deep clonal
structure) — thin **least**; the small diverse units thin most. Two candidate explanations, not separated: mutual-kNN
at k 4 caps cluster size, so the rate measures how *uniformly* dense a cohort is rather than how redundant, and tight
islands plus a diffuse tail leave the tail as singletons; or Salmonella's serovars are far enough apart that mutual
kNN fragments them. The cluster-size and singleton distribution per species would settle it from artifacts that
already exist. **Not run — hypothesis only, offered to David 2026-12-15.**

**Decided by David, 2026-12-15: arm iii is balanced within a 2:1 band of the resistance ODDS.** He first asked
for *"anywhere 1:2 or 2:1 ratio of R/S"* as a band of rates, then settled it: *"it should be 2:1 odds ratio, not
strict ratio. I think that is ok as the model can only get to auroc of 0.66 on any one species by changing the call
from the other species, and since the model is already achieving 0.8-0.9 auroc, it will do better actually focussing
on causes. So the gain of a large number of samples is worth it."*

`--odds-band 2` on `balance_species_to_reference_rate` (`8fe1a54`, `0a50b8a`): with the reference at odds
`o = ref_R / ref_S`, a species is left alone while its own odds lie in `[o/2, o*2]`, and one outside is thinned only
to the nearer edge, never to `o`. The kept count is rounded **inwards**, so the interval is honoured exactly (see
the rounding note below). `--rate-band` (`0673bac`) is kept only so the tables built under it stay reproducible, and
**a band of 1 is the strict rule on either scale, so every strict table already written is bit-identical**.

**Why odds and not rates.** A band of rates *saturates*: at ciprofloxacin's 61.8 %R, `2p = 123.6 %`, so it has no
ceiling at all, and in all twelve rate-banded tables every dropped genome was susceptible and not one resistant
genome was ever dropped. A band of odds cannot do that — `o * 2` is finite however large `o` is, so its upper edge
is always a rate below 1 — and it is symmetric in R and S, which a band of rates is not. Both properties are tested
(`test_a_band_of_odds_never_saturates_where_a_band_of_rates_does`, `..._is_symmetric_in_r_and_s_...`).

| drug | PsA train %R | odds band, as %R | rate band, as %R (superseded) |
|---|---|---|---|
| ciprofloxacin | 61.79 | 44.72 – 76.40 | 30.89 – **100** |
| ceftazidime | 48.43 | 31.93 – 65.22 | 24.22 – 96.87 |
| meropenem | 43.47 | 27.79 – 60.62 | 21.73 – 86.94 |
| tobramycin | 34.95 | 21.20 – 51.83 | 17.48 – 69.91 |

**The pipeline is filter → thin → balance, in that order** (`filter_split_tables_to_embeddable`, `9bd0316`). The
cohort is assembled from a genome manifest, so it names genomes with no contigs on Codon and therefore no protein
parquet and no `.pt` ever — the portal and reads-built set. Left in a table they reach the trainer, which opens a
missing file. Filtering must come **before** balancing: balancing draws a fixed number per species, so rows that
cannot train spend the quota and the surviving rates miss their target. Measured, meropenem null: balancing first
left KPSC at 32.4 %R against the 34.0 % on the table, and left the *strict* arm at 0.508 on the species-only AUROC
below instead of 0.500. Filtering first puts every strict arm at exactly 0.500.

What the filter drops, from `pseudomonadales_enterobacterales_random_holdout/splits` →  `…/splits_embeddable`:
**train only** — cipro 3,013, ceftaz 2,243, mero 2,689, tobra 595 — and **nothing at all from holdout, holdout_st or
validate** in any drug, since those are PsA and PsA is fully embedded. The thinned sources lose 6 rows each
(`splits_before_balancing` → `…_embeddable`: 2 KPSC, 2 E. coli, 2 KPSC, 0 across the four drugs), because sketching
needed an assembly. `filter_split_table` refuses any table that would lose a holdout row unless
`--max-holdout-loss` is raised deliberately.

**Numbers of record — train rows that are scoreable, in the tables of record**, all under
`$AMR/processed/thinned_random_holdout/pseudomonadales_enterobacterales/`: null `unthinned_balanced_embeddable/splits`
and `unthinned_odds_band2_embeddable/splits`; k 4 and k 6 `sketchlib_prune_k{4,6}/splits_embeddable` and
`…/splits_odds_band2_embeddable`. Every row of these names a genome with a protein parquet.

| arm | drug | strict | **odds 2** | %R | gain | AUROC from species alone, strict → **odds 2** |
|---|---|---|---|---|---|---|
| null | ciprofloxacin | 63,321 | **81,148** | 50.0 | +28.2 % | 0.500 → **0.577** |
| null | ceftazidime | 41,672 | **55,498** | 43.7 | +33.2 % | 0.500 → **0.635** |
| null | meropenem | 27,338 | **36,182** | 35.5 | +32.4 % | 0.500 → **0.587** |
| null | tobramycin | 26,240 | **31,486** | 38.1 | +20.0 % | 0.500 → **0.606** |
| k 4 | ciprofloxacin | 39,798 | **51,265** | 48.5 | +28.8 % | 0.500 → **0.573** |
| k 4 | ceftazidime | 26,015 | **34,517** | 43.6 | +32.7 % | 0.500 → **0.631** |
| k 4 | meropenem | 16,432 | **21,463** | 36.1 | +30.6 % | 0.500 → **0.586** |
| k 4 | tobramycin | 15,795 | **18,849** | 39.4 | +19.3 % | 0.500 → **0.603** |
| k 6 | ciprofloxacin | 35,551 | **45,902** | 48.5 | +29.1 % | 0.500 → **0.571** |
| k 6 | ceftazidime | 23,270 | **30,751** | 43.9 | +32.1 % | 0.500 → **0.629** |
| k 6 | meropenem | 14,309 | **18,929** | 36.1 | +32.3 % | 0.500 → **0.586** |
| k 6 | tobramycin | 14,039 | **16,709** | 39.8 | +19.0 % | 0.500 → **0.602** |
| **total** | | **343,780** | **442,699** | | **+28.8 %** | |

**+19 % to +33 %, +28.8 % overall** — close to David's "another 20 %", and well short of the rate band's +46.5 %,
because at every one of these reference rates (all above 1/3) the odds band is the narrower of the two on both
sides. The banded table is never smaller than the strict one in any of the 84 (drug, arm, species) cells, which is
what a relaxation must satisfy; it is **not** a superset of it, since the two draw independently.

**What the band costs, measured rather than argued** (the last column above). Score each train genome by its own
species' resistance rate in that same set — the best any predictor can do seeing *only* the species — and take the
AUROC (Mann-Whitney, ties at 0.5). Species identity alone is worth **0.571–0.635** under the odds band, against
David's estimate of 0.66, and against 0.613–0.687 under the rate band. Strict is 0.500 exactly, by construction.
The fine-tunes score 0.8–0.9, so the shortcut sits well below what the model already does — his reason for taking
the extra genomes. ⚠ Validate and holdout are PsA-only in every arm-iii table, so none of this can inflate a
reported score; it is the shortcut the thinning programme exists to remove, one level up.

**⚠ Rounding: the band is rounded inwards, and was not at first.** An independent recompute (2026-12-15, below)
found **23 of 72 species cells one genome OUTSIDE `[o/2, o*2]`** in the tables as first built — always by overshoot,
because the kept count was `round(other × edge)` and rounding to nearest can pass an edge by half a genome's worth
of odds. The round-to-edge arithmetic itself was exact in all 42 cells that sat at an edge, so the rule was
implemented as written; it was the integer realisation of "within the band" that was loose. `0a50b8a` floors toward
the interval instead. Re-checked after the rebuild: **0 of 72 cells outside, 0 degenerate**. The cost is at most one
genome a cell. The strict path still rounds to nearest — that is what reproduces the 2026-11-25 recorded sizes —
and `--rate-band` is untouched for the same reason.

**What it costs in GPU.** At the measured 4.101 s/step and 8 genomes a step, the three arms together go from **49.0
to 63.0 GPU-hours per epoch** (the rate band would have been 72.0) — at ~20 epochs and both model types,
**≈2,000 → ≈2,550 GPU-hours** for arm iii. **No extra embedding**: every genome in these tables is inside the
re-embed already.

**A band of 3 was measured, not adopted (2026-12-15).** David asked what the next width would give. Built into
`$HPC_WORK/band_sizing_odds3/{null,k4,k6}` — scratch, deliberately not in the processed tree — from the same three
filtered sources, `git_sha` `0a50b8a`, seed 0. It adds **+43.0 % over strict against the band of 2's +28.8 %**:
343,780 → 491,518 train rows, so **+48,819 (+11.0 %) on top of the band of 2**. Per arm-drug the gain over strict
runs +20.5 % to +51.0 %.

**It is rejected on David's own criterion.** Species-only AUROC rises to **0.613–0.677**, and ceftazidime breaches
the 0.66 he set as the most species identity may be worth: **null 0.677, k 4 0.668, k 6 0.664**. Under the band of
2 the worst cell is 0.635.

**Where the extra rows come from, and why they are the expensive kind.** At ×3 two whole species are admitted
untouched that ×2 excluded — `ecoli_shigella` on ciprofloxacin (33,289 at 35.9 %R against PsA's 61.8) and on
ceftazidime (26,179 at 28.8 against 48.4), and `acinetobacter` on ciprofloxacin (4,997 at 81.9). Each enters at a
rate far from the reference's, so each carries species → label signal directly. Meropenem admits nothing new at ×3
(Salmonella 0.1 %R, `ecoli_shigella` 4.3 %R stay out at both widths); its +44.8 % is the excluded species being
thinned only to a wider edge. Tobramycin gains almost nothing (+1.3 % to +1.7 % over the band of 2) because four of
its five other species are already inside at ×2. So the widening buys ciprofloxacin data chiefly, the drug that is
already the largest and dearest to train, and buys it in the form that most restores the shortcut.

**Cost of the band of 3, had it been taken:** 63.0 → **70.0 GPU-hours an epoch** across the three arms, ≈2,550 →
≈2,830 GPU-hours for arm iii.

**Decision of record (David, 2026-12-16): the training programme is cut to fit the GPU.** His words:
*"We can't run null, k 4 and k 6. It is too much on the GPU."* · *"Agree, arm ii (PsA + Acinetobacter) should be
balanced at odd 2 as well."* · *"I think to make it achievable we should focus on one of binary or mic models. Lets do
the mic. And do k 6. And consider just doing two drugs first, rather than 4."* So:

- **MIC interval only** (`censored_interval`); the binary arm is not trained on the thinned cohorts.
- **k 6 only.** k 4 and the unthinned null are not trained. The ladder is therefore the four cohorts already on one
  PsA holdout — PsA unthinned (trained) → PsA k 6 (trained) → **Pseudomonadales k 6 banded** → **full k 6 banded** —
  and it measures *cross-species gain under thinning*. **It cannot separate thinning from cross-species within the
  cross-species cohort**, which is exactly what the dropped null would have done.
- **Arm ii is banded at odds 2**, like arm iii. As built it was never balanced, and its species-only AUROC was
  0.621–0.683 (meropenem 0.683 unthinned / 0.680 k 4 / 0.678 k 6) — past the 0.66 David set when he rejected the band
  of 3. Banded it is 0.575–0.584. The banded k 6 tables cost 5–22 % of the as-built train rows: ciprofloxacin
  4,768 → 4,047, ceftazidime 4,654 → 4,238, meropenem 5,364 → 4,182, tobramycin 2,852 → 2,643.
- **Two drugs first** is open; the per-drug costs below are what the choice is made on.

**Numbers of record — where the MIC arm converges, as a function of cohort size.** Read in session from each run's
`trainer_state.json` (`best_model_checkpoint` step ÷ `global_step/epoch`), all `censored_interval`, all under
`$AMR/processed/`:

| cohort | artifact | train rows | best epoch, per drug (cipro / ceftaz / mero / tobra) | mean |
|---|---|---|---|---|
| PsA k 6 thinned | `thinned_random_holdout/psaonly/sketchlib_prune_k6/models/censored_interval` | 1,787–2,627 | 15.6 / 8.5 / 17.5 / 14.5 | **14.0** |
| PsA unthinned | `psaonly_mic/models/censored_interval` | 3,568–4,824 | 12.4 / 10.7 / 10.0 / 8.4 | **10.4** |
| Pseudomonadales unthinned | `pseudomonadales_random_holdout/models/censored_interval` | 5,904–10,624 | 7.6 / 6.6 / 7.3 / 8.1 | **7.4** |

Best epoch falls as the cohort grows — a 4× cohort halves it. Those three points fit `best_epoch ∝ n^-0.46`, which
extrapolated to arm iii's 16,709–45,902 rows gives 3.6–5.4 epochs. **The extrapolation is three points taken 2–5×
beyond the largest measured cohort and is not relied on**: the planning figure below takes best epoch ≈ 6 for arm iii,
above the extrapolation and just below the largest measured value, and adds David's 12-epoch patience.

**Numbers of record — GPU hours for the reduced programme.** Train rows read by header name from the tables of record
(arm i `thinned_random_holdout/psaonly/sketchlib_prune_k6/splits`; arm ii the banded build in
`$HPC_WORK/armii_odds_band2/k6`, not yet adopted into the processed tree; arm iii
`thinned_random_holdout/pseudomonadales_enterobacterales/sketchlib_prune_k6/splits_odds_band2_embeddable`), counting
only `split=train`, `thinned_keep=1`, `ast_label ∈ {0,1}` — what `load_splits` passes the trainer. Steps per epoch
`ceil(n/8)`, at the **4.101 s/step** of record. Arm i is re-run here because its trained models used the comparator's
step-window stopping rule, not the 12-epoch one.

| arm | cipro | ceftaz | mero | tobra | h/epoch | epochs | GPU-h |
|---|---|---|---|---|---|---|---|
| i PsA k 6 | 2,429 | 2,570 | 2,627 | 1,787 | 1.34 | 26 | 34.9 |
| ii Pseudomonadales k 6 banded | 4,047 | 4,238 | 4,182 | 2,643 | 2.15 | 23 | 49.5 |
| iii full k 6 banded | 45,902 | 30,751 | 18,929 | 16,709 | 15.99 | 18 | 287.8 |

**Per drug, all three arms, with a 15 % allowance** for the per-epoch validate pass and for the part-epoch lost at
each 24 h chain-link boundary:

| drug | central GPU-h | +15 % | ceiling (40-epoch cap) | +15 % |
|---|---|---|---|---|
| ciprofloxacin | 139.9 | **160.9** | 298.4 | 343.1 |
| ceftazidime | 102.2 | **117.6** | 214.0 | 246.1 |
| meropenem | 72.0 | **82.8** | 146.7 | 168.7 |
| tobramycin | 58.1 | **66.9** | 120.5 | 138.6 |
| **all four** | 372.3 | **428.1** | 779.5 | 896.4 |
| pair mero + cipro | 211.9 | **243.7** | 445.0 | 511.8 |
| pair mero + ceftaz | 174.2 | **200.4** | 360.7 | 414.8 |
| pair mero + tobra | 130.1 | **149.6** | 267.2 | 307.2 |

The **ceiling** is the hard one to quote: every run to the recipe's `MAX_EPOCHS=40` schedule cap with early stopping
never firing. It cannot be exceeded without changing the recipe.

**Wall clock, one A100 per run** (arm iii, the long pole): ciprofloxacin 6.54 h/epoch → 4.9 days central, 10.9 days at
the cap; ceftazidime 3.3 / 7.3; meropenem 2.0 / 4.5; tobramycin 1.8 / 4.0. Runs chain in 24 h links on the `gpu`
partition (30-day wall), one epoch per checkpoint, so a lost link costs at most one epoch. The three arms of one drug
are independent and run concurrently; the account's QOS cap is 16 GPUs for every agent on `abelson` together.

**Caveats on the costing.** (1) **The epoch counts are the whole uncertainty** — the hours per epoch are arithmetic on
a measured step rate, but 18 / 23 / 26 are projections from three cohorts, none of them cross-species. The ceiling
column is what bounds them. (2) **4.101 s/step was measured on PsA**, which carries ~6,170 CDS a genome; the
Enterobacterales carry fewer (*E. coli* ~4,500, *Salmonella* ~4,600), so arm iii's true step rate should be *below*
4.101 and the estimate is conservative in that direction. A two-link GPU test on PsA k 6 tobramycin measured 3.50
s/step, 15 % under the figure of record, which is kept. (3) Dropping the null means **arm iii has no same-cohort
unthinned comparator**; the ladder's PsA rungs are the only baseline. (4) Arm ii's banded tables are in scratch and
have not been built into the processed tree or verified by the independent route the other tables went through.

**Decided by David, 2026-12-16: train all four drugs, all three arms.** *"Those numbers are fine. Lets do all four
with i), ii) and iii). Good experiments."* So twelve runs: four drugs × three arms × MIC interval × k 6, under the
12-epoch rule. 428 GPU-h central, 896 at the 40-epoch ceiling.

**Arm ii's banded tables are built**, at
`$AMR/processed/thinned_random_holdout/pseudomonadales/sketchlib_prune_k6/splits_odds_band2`, by the driver's own
`splits` stage (`COHORT=pseudomonadales KS=6`), from
`sketchlib_prune_k6/splits_before_balancing` — which the same run wrote and which is **byte-identical to the existing
`splits`**, so the thinning is unchanged and only the balancing is new. No `filter` stage: every genome of this cohort
was sketched and clustered, and `check-splits` is what proves none of the kept ones lacks an embedding. Train rows
(PsA never thinned; only Acinetobacter moves):

| drug | as built | banded | Acinetobacter | species-only AUROC, as built → banded |
|---|---|---|---|---|
| ciprofloxacin | 4,768 | **4,047** | 2,339 → 1,618 (83.2 → 75.7 %R) | 0.638 → **0.580** |
| ceftazidime | 4,654 | **4,238** | 2,084 → 1,668 (73.2 → 66.5 %R) | 0.621 → **0.581** |
| meropenem | 5,364 | **4,182** | 2,737 → 1,555 (78.2 → 61.5 %R) | 0.678 → **0.580** |
| tobramycin | 2,852 | **2,643** | 1,065 → 856 (64.5 → 55.8 %R) | 0.621 → **0.576** |

**Two defects in the driver, found by building arm ii and fixed before anything trained.** Both are the silent kind:
each produced a complete, well-formed table that was not the table it was named.

1. **`BAND` named a directory but never reached the balancer** (`d48e27e`). `splits` called
   `balance_species_to_reference_rate` with no band flag, so it always wrote **strict** tables — every species at the
   reference's exact rate — into a directory called `splits_odds_band2`. Caught because arm ii's first banded build
   put Acinetobacter at PsA's rate to the decimal (meropenem 44.5 %R, 1,077 genomes) instead of the band's 61.5 % and
   1,555. **Arm iii's tables of record were never affected**: they were built outside this driver by the band_sizing
   scripts, which passed `--odds-band 2` themselves. The strict build was deleted and rebuilt.
2. **The driver balanced at seed 1; every table of record was written at seed 0** (`c4e9e49`). Balancing drops
   genomes at random from the class a species holds in excess, so the seed decides *which* ones — sizes and rates are
   identical at any seed. The two draws of arm iii ciprofloxacin share 38,809 of 45,902 train genomes; **7,093 are
   swapped**. `split_manifest.json` records `seed: 0` for all four `*_embeddable` directories. The driver now defaults
   to 0 (`BALANCE_SEED` overrides), so it reproduces the record instead of competing with it.

**Verification of the rebuild.** At seed 0 the driver's `splits` stage reproduces the seed-0 arm ii build
**byte-for-byte on all four drugs**, and its balancer reproduces **arm iii's four `splits_odds_band2_embeddable`
tables byte-for-byte** from `splits_before_balancing_embeddable`. Both arms are therefore drawn alike, from one code
path, at one seed.

**Also fixed (`e3f905c`): the stopping rule now names the models directory.** `STOPPING=epoch12` writes to
`models_epoch12/`. Arm i already holds MIC models under `sketchlib_prune_k6/models/` trained with the comparator's
step-window rule, and their Phase 1c read-out is recorded here; re-running arm i under the 12-epoch rule — which the
programme needs so that all three arms are one estimator — would have written straight over them.

**`check-splits`, 2026-12-16** (`KS=6`, the four drugs): arm i **PASS**, 7,655 genomes, 0 without a `.pt`. Arm ii
**ok** on all ten drugs, 12,272 genomes, **2** without a `.pt`. Arm iii **ok** on all four, 68,850 genomes, **52**
without a `.pt`. Every missing genome is in the 714-genome batch 3, whose ESM array (3 tasks) was submitted once the
96,200-genome array drained; the store stood at 129,982 of 130,100. No `no interval` row in any of the four drugs of
any arm.

**Decision of record (David, 2026-12-16): hold at 8 GPUs, and do ciprofloxacin first, arm iii → ii → i.**
*"lets cap the account at 8 GPUs. Leave half free"* · *"Lets run arm 3, then 2 then 1 on one drug first, then
progress. Lets do cipro as we know we want the model to learn gyrA. If it doesn't do that, I'll be progressing to
other methods anyway."*

**The 16-GPU cap is the `jlees` SLURM account's, and that account has one user.** `sacctmgr show qos gpu_queues`
gives `MaxTRESPerAccount = cpu=205,gres/gpu=16,mem=2400G`, and `sacctmgr show assoc account=jlees` lists `abelson`
alone — so the 16 are not shared with the rest of the group, whose members hold their own accounts; what competes for
them is this project's own agents. The `gpu` partition holds 15 nodes (11 × a100:4, 2 × h200:4, 1 × h200:8,
1 × l40s:8); three were down or draining and one in maintenance, leaving **~44 usable A100s**, of which **2 were
allocated cluster-wide** when ciprofloxacin was submitted. The 8-GPU cap is therefore a standing courtesy rule, not a
response to contention.

**Stage A/B passed on both cross-species cohorts, as two-link chains** (`sacct`: link 1 TIMEOUT at 00:05, link 2
COMPLETED). Arm ii: train loss 1.4806 → 0.2414, train-as-holdout AUROC 1.000, link 2 resumed from `checkpoint-82`.
Arm iii: 18.3470 → 0.0381, AUROC 1.000, resumed from `checkpoint-88`. **Arm iii's loss at step 1 is twelve times arm
ii's** — the Enterobacterales MIC bounds start much further from the head's initialisation, and it converges anyway;
noted, not explained. Arm i's epoch12 MIC path was already proven on a GPU (`6fd721f`), so it was not re-smoked.

**A third silent defect, found by the smoke itself (`c15c8d0`).** The epoch-fits-the-link guard read
`steps_per_epoch` from the whole split table and so refused arm iii's **ten-genome** smoke at *"epoch ~2.70 h"* for a
run that takes under a minute. The trainer does not apply the 12-epoch rule to a smoke either
(`eval_every_epoch and split_source != "smoke"`), so there was nothing there to guard. All three defects of this
build produced a plausible artifact rather than an error.

**Ciprofloxacin, arms i and ii: TRAINED AND READ OUT (2026-12-16).** Both chains finished under the 12-epoch
rule; arm iii is still on link 1. Holdout = the same **1,393 PsA genomes (882 R / 511 S)** in every arm, so the rows
below are directly comparable. Read from each run's own
`sketchlib_prune_k6/models_epoch12/censored_interval/ciprofloxacin/results.json`, and the two comparators from
`psaonly_mic/models/censored_interval/ciprofloxacin/results.json` and
`thinned_random_holdout/psaonly/sketchlib_prune_k6/models/censored_interval/ciprofloxacin/results.json`.

| run | train | stopping | holdout AUROC | AUPRC | sens | spec | bal acc | ST155 AUROC (n=123) |
|---|---|---|---|---|---|---|---|---|
| unthinned PsA (comparator) | 4,522 | step-window | **0.8559** | 0.9209 | — | — | 0.7573 | — |
| PsA k 6, Phase 1c (comparator) | 2,429 | step-window | 0.8359 | 0.9093 | — | — | 0.7326 | — |
| **i** PsA k 6 | 2,429 | 12 epochs | **0.8340** | 0.9111 | 0.855 | 0.540 | 0.6975 | 0.7699 |
| **ii** Pseudomonadales k 6 banded | 4,047 | 12 epochs | **0.8300** | 0.9072 | 0.889 | 0.442 | 0.6656 | 0.8088 |

- **The 12-epoch rule reproduces the step-window rule on arm i** — 0.8340 against 0.8359, a difference of 0.002 on
  the same 2,429 genomes. The stopping rule is therefore not what separates these arms.
- **Thinning costs ~0.02 AUROC** on ciprofloxacin (0.8559 → 0.8340) for a 46 % smaller training set.
- **Adding *Acinetobacter* does not help the PsA holdout** (0.8340 → 0.8300) but **lifts ST155 from 0.770 to 0.809**.
  ST155 is the held-out lineage; not interpreted here.
- **Both 12-epoch runs trade specificity for sensitivity** against the comparators (spec 0.54 and 0.44 against the
  comparator's balanced accuracy of 0.757). Operating point only — see `operating-point-is-not-the-model`.

**Validation AUROC per epoch** (from each run's `trainer_state.json`; arm iii from `checkpoint-28690/`):

| arm | best epoch | best val AUROC | epochs run | ep 1 | ep 2 | ep 3 | ep 4 | ep 5 |
|---|---|---|---|---|---|---|---|---|
| i PsA k 6 (2,429) | 10 | 0.8420 | 22, stopped | 0.6686 | 0.7065 | 0.7484 | 0.7698 | 0.7979 |
| ii Pseudomonadales (4,047) | 7 | 0.8334 | 19, stopped | 0.6607 | 0.6954 | 0.8189 | 0.8263 | 0.8240 |
| iii full (45,902) | 4 so far | 0.8267 | 5 of ≥16 | 0.6808 | 0.7853 | 0.8162 | **0.8267** | 0.8252 |

**Arm iii is converging faster per epoch and no higher so far**: at epoch 5 its validation AUROC is 0.8252, against
arm ii's 0.8240 and arm i's 0.7979 at the same epoch — but arm iii's epoch is **19× arm i's in genomes**. Its best is
epoch 4; under patience 12 it cannot stop before epoch 16.

**In flight — arm iii only.** Link 1 of 12 (`56964613`) on `codon-gpu-006`, **21 h 09 elapsed of 24 h**, 5 epochs
done. **4.22 h/epoch measured**, against the 6.54 h planned — so 16 epochs ≈ **67 h (2.8 days)**, not the 4.9 d
central estimate. It is the only GPU job on the account.

**In flight (2026-12-16 11:07) — ciprofloxacin, three arms, MIC interval, k 6, 12-epoch rule.** Submitted from
worktree `c15c8d0`; all three chains write to `sketchlib_prune_k6/models_epoch12/censored_interval/ciprofloxacin/`,
and arm i's Phase 1c model under `models/` is untouched (`results.json` mtime 2026-12-13). Each run's log confirms
`Early stopping patience: 12`, `Evaluating once per epoch`, the pinned base revision, and its own train size.

| arm | job (link 1) | train | steps/epoch | links | wall | partition | central | ceiling |
|---|---|---|---|---|---|---|---|---|
| iii full k 6 banded | 56964613 | 45,902 | 5,737 | 12 | 24 h | `gpu` | 118 GPU-h (4.9 d) | 262 (10.9 d) |
| ii Pseudomonadales k 6 banded | 56965747 | 4,047 | 505 | 8 | 4 h | `short_gpu` | 13 GPU-h | 23 |
| i PsA k 6 | 56966092 | 2,429 | 303 | 8 | 4 h | `short_gpu` | 9 GPU-h | 14 |

All three on one A100, `cpu=8, mem=64G`. **140 GPU-h central, 299 at the 40-epoch ceiling**, 3 GPUs concurrently (4 on
the account with the attribution agent's). Arm iii's 24 h link started **three seconds after submission** — the
two-day `gpu` queue measured on 2026-12-13 was contention, not the partition. Early step rates are **2.92 s/it (arm
ii) and 3.76 s/it (arm i)**, both under the 4.101 planning figure.

⚠ **Arms ii and iii share a job-name prefix**, `thin-pse-k6-mic-<drug>`, because both cohort names begin `pse`. The
duplicate-submission guard matches on the submission's own `--export` (OUT_ROOT and DRUGS) and is unaffected, but
`squeue` alone cannot tell the two arms apart — read `chain_jobs.txt` under each model directory.

**Superseded, kept but not to be trained on**: `unthinned_balanced/splits`, `unthinned_rate_band2/splits`,
`unthinned_odds_band2/splits`, and `sketchlib_prune_k{4,6}/{splits,splits_rate_band2,splits_odds_band2}`. The first
of each pair holds unembeddable rows; the odds-banded ones predate the inward rounding. **An earlier table in this
section labelled its columns *trainable* but counted every scoreable train row** — e.g. ciprofloxacin null strict
66,455 there against 63,321 here.

**Next.** (1) **Stop for David's read of the Phase 1c table above.** (2) **Build the re-embed**, now decided. The check
of 2026-12-13 stands: **no Acinetobacter or Enterobacterales proteins, embeddings or Bakta annotations exist on Codon
today** —
`processed/{protein_sequences,protein_sequences_with_pseudogenes,esm,esm_with_pseudogenes}` hold 9,044 files each,
exactly the PsA cohort, `raw/bakta` holds 9,044 `.bakta.gff3.gz` and nothing else, and no per-species embedding store
exists anywhere; the assemblies, however, are staged (`raw/contigs`, 121,652). Bound up with the decision and also
David's: the embed scope (96,097 genomes for the four drugs' three arms against 121,022 for the whole reachable
cohort); whether the 18,644 `ncbi_gca` genomes take NCBI's own annotation (which would cut the Bakta run from ~26,000
to ~7,500 core-hours, at the cost of two annotation sources in one cohort) or our own Bakta; whether the null drops the
~3,010 genomes that cannot be rebuilt at all; whether an A100 is required (it reproduces the store) or an H200 is
acceptable (half the hours); whether the other species' sketch distances keep their own-unit maxima; and the MIC arm's
stopping rule, which cannot be the comparator's 250-step evaluations with patience 15 at 2,000–8,000 steps per epoch.
No MIC interval tables exist for this cohort yet, and no unthinned binary Pseudomonadales model exists as a comparator
for arm ii. (3) Arm ii (thinned Pseudomonadales) trains once the kept Acinetobacter genomes have embeddings. (4) The
control that Phase 1c cannot supply: a same-size **random** subsample of the unthinned training set, which is what
would separate "less population redundancy" from "less data". Not planned, not run — David's call. A keep rule other
than one-per-cluster has still not been tried, and singletons — 57–72 % of every setting's kept PsA genomes — are what
cap the thinning.

**Training setup for arms ii and iii, built 2026-12-15, nothing submitted.** Four pieces, all pushed:

1. **`--eval-every-epoch`** (`engine/finetune/finetune_amr`, shared engine; `EVAL_EVERY_EPOCH` in
   `finetune_amr_array.sh`). Every real-run branch fixed `eval_strategy` to `steps`, so
   `--early-stopping-patience` was a window in optimizer steps whose length in epochs depends on cohort size — the
   MIC rule spans ~6 epochs on unthinned PsA and ~10 on k 4. Default unchanged (220 `engine/finetune` tests pass);
   `eval_strategy` now rides in `results.json`'s run block, without which a `results.json` cannot be read back as a
   training length. ⚠ **It forbids a resume chain**: nothing is written until an epoch ends, so a link killed
   mid-epoch leaves no checkpoint and the next link restarts from zero. `submit` refuses `LINKS>1` under it and
   prints each run's steps per epoch and hours per epoch at 4.101 s/step.
2. **`STOPPING=epoch12`**, the default for both cross-species cohorts in `train_pa_thinned_models.sh`: patience 12
   epochs, 40-epoch schedule, both model types. `psaonly` stays on `comparator` so arm i's recorded read-out is
   reproducible; putting arm i and ii on the one rule for comparability is **open, ~220 GPU-h for arm i**.
3. **`BAND=odds_band2`**, the default for arm iii, pointing `splits_of`/`NULL_SPLITS` at
   `splits_odds_band2_embeddable` and `unthinned_odds_band2_embeddable/splits`. `BAND=balanced` still reaches the
   superseded strict tables.
4. **`filter` and `intervals` stages.** `filter` makes the embeddable filter reproducible from the driver (`pool`
   now writes the raw pool it reads). `intervals` is new and was a hard blocker: **arm iii had no MIC interval
   tables, so its MIC arm could not run at all.** The Enterobacterales AST tests do carry MICs — 69–72 % of
   genomes on the four drugs (`enterobacterales_cabbage_v2/ast_tests_called.parquet`, basis `mic` 185,758 of
   271,049 rows) — so the tables build exactly as arm ii's two-source build does, with a third source. Each
   group's breakpoints differ and are baked in per row as `r_gt_mg_l`; every bound is written shifted by
   `-log2(r_gt)`, which is what makes three groups poolable in one table. Only the PsA run is `--species`
   restricted: `pseudomonadales_cabbage_v2/labels/ast_tests_called.parquet` is Acinetobacter-only despite its
   name (A. baumannii 40,896 tests, pittii 871, haemolyticus 300, a tail) and the Enterobacterales parquet is its
   five units. The concatenation refuses rather than merges a Sample found in two groups.

**Arm iii's MIC interval tables are built and verified** (job 55520627, 14 s, peak 851 MB at a 64 G ask —
size the next one at 4 G). `pseudomonadales_enterobacterales_random_holdout/intervals/<drug>_mic_intervals.csv`,
three groups concatenated:

| drug | paeruginosa | acinetobacter | enterobacterales | total | censored |
|---|---|---|---|---|---|
| ciprofloxacin | 7,183 | 4,997 | 99,040 | **111,220** | 76.6 % |
| ceftazidime | 7,492 | 4,318 | 54,555 | **66,365** | 68.8 % |
| meropenem | 7,739 | 5,601 | 76,738 | **90,078** | 79.6 % |
| tobramycin | 5,651 | 2,233 | 26,448 | **34,332** | 79.0 % |

The builder reported 0 conflicts of 256,781 between its interval call and the split table's label. **Checked
independently** with code that reads only the written CSVs and the split tables and derives the call from the
bounds (resistant iff the whole interval is above 0, that species' own shifted R breakpoint): **0 duplicate
Samples, 0 rows whose bounds imply a different call than their own `ast_label`, 0 disagreements with the split
table, and no Sample in two groups**, on all four drugs. Censoring is the fraction with an infinite bound — most
of the Enterobacterales sit far below their breakpoint, which is why it is high, and it is exactly what the
censored likelihood exists to use.

**One genome has a call but no interval**: `SAMEA115670478` (`entero_minor`, *K. oxytoca*, S, train) on
meropenem — 1 of 90,079. It stays in the binary arm and `resolve_mic_cells` drops it from the MIC arm.

**The 12-epoch rule is proven on a GPU, as a two-link chain** (jobs 55581554/5, 2026-12-15). Unit tests only
exercise a fake trainer, and 24 arm-iii runs depend on this path, so it was run for real on PsA-only k 6
tobramycin (1,787 train, 224 optimizer steps an epoch) with a 25-minute link and `MAX_STEPS=672`, sized so link 1
is killed mid-run. Output in `$HPC_WORK/epoch_rule_test/`, not the processed tree. What it establishes:

- **The flag takes the real-run path**, not the smoke one: both links print `Evaluating once per epoch`.
- **Checkpoints land on epoch boundaries, not step multiples**: `checkpoint-224` then `checkpoint-448`, where
  224 is one epoch and `eval_steps` would have been 250.
- **Resume works under it, counter and all**: `Resume: checkpoint-224 at step 224, early-stopping counter 0/12
  restored; best 0.7972 at step 224`. `_refuse_mismatched_resume` did not trip on the new config. This is the
  path that failed twice before.
- **The chain guard's premise holds**: a link that holds one epoch resumes cleanly from the previous one's
  checkpoint.

Two measurements that correct planning numbers, and one quirk:

- **~3.50 s an optimizer step** (3.44–3.65 steady state), against the **4.101 s/step** of record. Epoch hours are
  therefore ~15 % below the table above — ciprofloxacin's null epoch is ~9.9 h, not 11.6. **4.101 is kept as the
  planning number**: this is one small single-species run, and step time scales with proteins a genome, which
  differs across the Enterobacterales. A 24 h link holds the longest epoch on either figure.
- **Peak RSS 8.1 GB at a 64 G ask.** A link can be asked at 16 G, which matters against the account's 2,400 G
  GPU cap: 16 concurrent links are 1,024 G at 64 G and 256 G at 16 G.
- **`steps_per_epoch` in the trainer floors twice**, so it is up to one step short of HF's own epoch length
  (`ceil(n / (batch * accum))`): 223 against the 224 HF checkpointed at. It bounds the schedule only — 40 epochs
  of it is a 0.4 % difference — and is left alone, because changing it would move `effective_max_steps` for every
  arm already trained. The log line no longer prints an `eval_steps` cadence it is not using.

The test run itself is **incomplete by design**: link 2 was cancelled at its wall having reached step 448 of 672.
A third link would finish it; nothing needs it to.

**⚠ Arm ii as built carries MORE species signal than arm iii does under the band.** Arm ii (PsA + Acinetobacter,
train-only, never balanced) has species-only AUROC **0.621–0.683** — meropenem at 0.680 (k 4), 0.678 (k 6) and
0.683 (unthinned) is past the 0.66 David set, breaching it harder than the band of 3 did. Acinetobacter enters at
77.6 %R against PsA's 43.5 on meropenem. **Banded at odds 2 it falls to 0.575–0.584**, inside arm iii's range, for
8–22 % of the rows (meropenem k 4: 6,161 → 4,788). Tables built in `$HPC_WORK/armii_odds_band2/{unthinned,k4,k6}`
— scratch, not the processed tree — including the unthinned one, because banding the thinned arms needs a banded
comparator and arm ii's existing MIC comparator is unbanded. Arm ii's whole cost either way is **~8.8 GPU-h an
epoch across the three arms, ≈350 GPU-hours** for both model types. **Whether arm ii is banded is David's call.**
Its thinned tables need no embeddable filter: 0 train and 0 holdout rows lack a protein parquet at either k (the
unthinned source has 106–197 train rows that do).

**Caveats.**
- Concordance is 1-NN agreement of calls, not a model score, and on an ST-disjoint holdout it measures transfer across
  lineages only.
- The Bacformer arms use a plain mean over 4,000–6,000 genes; the fine-tunes use the embedding differently, so these
  rates say nothing about the fine-tunes.
- Sketch accessory distance is k-mer content Jaccard, so assembly completeness and fragmentation enter it; not measured
  here.
- The Bacformer means were read from `{psa}/embeddings_made_on_codon/bacformer/` (Codon's re-make, byte-identical to
  CSD3's on the 131 compared — Nuna `PROJECT_STATE.md` Layer 12 B0), not from the Nuna store.
- The sketch job's `sacct` MaxRSS (67 GB, at its 64 G request) counts the job-local `/tmp` FASTA and sketch writes;
  the process's own peak was 15.8 GB.
- **Within-cluster concordance leaves the genome out of its own majority** (otherwise a two-genome cluster part-agrees
  with itself). The plan's wording was “matches their own cluster's majority”; excluding self is the implementation's
  reading of it, and it lowers every within number.
- `reduction` assumes **one genome kept per cluster**, singletons included. No other keep rule has been tried.
- `n scored` changes with k, so **within and neighbour are not computed on the same genomes across k**. A rate that
  rises as k falls may be the rate rising or the scored set narrowing onto easier genomes; the two are not separated
  here.
- The sweep's output file is named for the drug alone, so two sweeps at different k must be given different
  `SWEEP_OUT_DIR`s or the second overwrites the first.
- **Within = 1 under the constraint is a tautology, not a result.** The informative columns there are `reduction`,
  `neighbour` and the singleton count.
- **Neighbour concordance is biased by the constraint**, downward because a discordant genome cannot share a cluster
  and so is more often the nearest one outside, and upward because singletons are unscored and a singleton is exactly
  a genome whose neighbourhood is discordant. Neither bias is quantified; the measures are compared to each other
  under the same bias, not to an absolute.
- The constrained node set is per drug, so each drug yields its own thinned list, its own split and its own folds.
  All ten drugs have been run (the tables above).
- **The CPM partition moves slightly with the Leiden seed.** Measured on amikacin / bacformer / k 4: seed 0 gives
  4,320 clusters, seed 1 4,325, seed 2 4,319, seed 7 4,318 — a spread of 7, 0.16 % of the clusters. Every table
  here is seed 0. The effect on `reduction` is in the third decimal; its effect on `neighbour` is not measured.
- The CPM partition can move with the `igraph`/`leidenalg` build. The verifier reproduced the k 15, γ 0.80 row exactly
  on igraph 0.11.9 / leidenalg 0.10.2, the same versions the job ran.
- Step 2's grading uses **every** split's meropenem calls, train and holdout alike, so it is a description of the
  cohort's structure and not a held-out score. That is deliberate: the split is redrawn after thinning.
- Arms g and h are a different **cut**, not a different gene set in kind: 84 % of each genome's genes are ≥ 95 %-core,
  against 66 % at the 99 % cut, so the g/h pair is a more lopsided split of the same genes.

**Numbers of record — Stage A of the gene-subset arm: pooling only the genes a Nuna screen selects.** The argument
and mechanics are [`apps/pa/gene_subset_prediction_methods.md`](src/bacpredict/apps/pa/gene_subset_prediction_methods.md);
this block is the measurement. Frozen ESM-C means over a chosen Nuna node set, through the pinned probe head
(`segment_amr_lr/fit_lr.LOGREG_KW` — `StandardScaler` + `LogisticRegression(C=1, lbfgs, L2)`). No Bacformer, no GPU:
only the feature set differs between the arms. Cohort PsA-only ciprofloxacin, k6-thinned; split table
`$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/splits/ciprofloxacin_split.csv` (md5
`648b8ce62097…`), read through `load_splits` — train 2,429 · validate 600 · holdout 1,393 · `test_thinned` 758 ·
`holdout_st` (ST155) 123. Store `$AMR/processed/esm_with_pseudogenes`, the one Nuna's `flat_index` is defined on;
assignments `paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet` — 4,545 genomes pooled, 0 unreadable,
0 multi-copy. Read from
`$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/gene_subset_heads/gene_subset_heads_ciprofloxacin.csv`
(jobs 57555926–57555929 @ `373ad21`).

| arm | genes pooled | holdout 1,393 | `test_thinned` 758 | ST155 123 |
|---|---|--:|--:|--:|
| `pool_gyra` | *gyrA* (node 1762) | 0.8372 | 0.8181 | 0.8795 |
| `pool_gyra_parc` | *gyrA*, *parC* (1762, 2204) | 0.8394 | 0.8165 | 0.8751 |
| `pool_gyra_gyrb` | *gyrA*, *gyrB* (1762, 3116) | 0.8775 | **0.8630** | 0.9041 |
| `pool_fq3` | *gyrA*, *gyrB*, *parC* (1762, 3116, 2204) | **0.8763** | 0.8656 | 0.9143 |
| `pool_top100`, zeros imputed | top 100, fixed denominator | 0.8441 | 0.8220 | **0.9325** |
| `pool_top100`, present only | top 100, present denominator | 0.8404 | 0.8129 | 0.9267 |
| `pool_allgenes` | every gene (~6,400) — the comparator | 0.7829 | 0.7477 | 0.5837 |

AUROC. AUPRC and the validate-Youden balanced accuracy / sensitivity / specificity are columns of the same CSV.
`pool_gyra` zero-imputes 10 holdout-universe genomes that lack node 1762; every other arm has `n_empty = 0`, and
`pool_top100` carries a minimum of 38 and a median of 95 of its 100 nodes per genome. **The two-gene arms decompose `pool_fq3`, and not the way either gene's
solo AUROC predicts** (David, 2026-12-16, asked for exactly this test; jobs 57590858 and 57590862 @ `373ad21`).
*parC* is rank 2 of 7,729 alone (0.7381 train OOF) and adds **0.002** holdout over *gyrA* alone, **−0.002** on
`test_thinned`. *gyrB* is rank 3,783 alone (0.5478) and adds **+0.040** holdout and **+0.045** on `test_thinned` —
essentially the whole of `pool_fq3`'s gain, from the one gene a data-driven top-100 selection excludes. Stated as
a measurement; no mechanism is claimed here. **No whole-genome GPU arm was
run** (David, 2026-12-16: a matched with-pseudogenes re-train is *"a waste of GPU time … for publication we should do
this, but not as part of initial model development"*), so the Phase 1c fine-tune AUROCs above
(k6-thinned binary 0.8156 holdout / 0.8001 `test_thinned`) differ from these arms in **store and stopping rule as well
as gene set** and cannot carry an attribution. `pool_allgenes` is the comparator that can: same store, same split,
same head.

**Numbers of record — the k6 per-node ESM ranking that defines the top 100.** Refitted on this cohort's **train**
split alone, so the holdout never takes part in the selection. Read from
`$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/linear_heads/ciprofloxacin/esm_imputed_zero/per_node_lr_ciprofloxacin.csv`
(md5 `5035177c8cdf…`; job 57519253 @ `373ad21`, 24 min, MaxRSS 73 GB): 7,729 nodes fitted, zero-imputed. By the train
out-of-fold column — *gyrA* (1762) **rank 1, 0.8244**; *parC* (2204) rank 2, 0.7381; ***gyrB* (3116) rank 3,783 of
7,729, 0.5478**; the rank-100 cut is 0.6489. Top-100 prevalence: min 0.253, median 0.980, **26 of 100 above 0.99**.
So the k6 top 100 is more accessory-heavy than the unthinned one (min 0.755, 42 of 100 core, §3.9), and **it excludes
*gyrB*, which `pool_fq3` deliberately includes — the two arms are not nested.**

**⚠ The pinned probe head is reproducible only to ~±0.001, and the variable is BLAS thread count.** Found while
running verification gate 1 (re-run `pool_gyra` on the **unthinned** v2 splits; it must reproduce the §3.9 screen's
0.84229). It returned 0.84318. One fit, one node, one split table, varying only `threadpool_limits` (job 57572212):
**1 thread 0.8422949 · 2 threads 0.8414196 · 4 threads 0.8423282 · 8 threads 0.8431824** — a spread of 0.0018, and
the 8-thread value is the arm job's to every digit. Precision (float32 vs float64) and universe composition were each
tested and **refuted** as causes (jobs 57565808, 57568716: identical probabilities). The cause is that `lbfgs` stops
on a gradient tolerance (`tol=1e-4`, reached at ~505–511 iterations, well short of `max_iter=2000`), and with 960
correlated features the stopping point moves with floating-point reduction order. Consequences: **gate 1 passes at one
thread** (0.8422949 against the screen's 0.8422894 — the chain from store to Nuna index to node→row mapping to head is
verified); the Stage A differences above are 3–9 pp, 30–90× the noise; but **a per-node ranking's order near the
rank-100 cut is not reproducible across thread counts**, because ranks 3–100 span only 0.068. No fix applied —
pinning threads or tightening `tol` is a decision for David.

**ESM beats the catalogue's own calls on the same three genes — and all of the advantage is *gyrB*.**
David, 2026-12-16: *"does the use of ESM in mean = concat help to capture this, vs a presence/absence
model."* The comparator is ARDaP's calls for the **same genes**, one-hot, through the **same** head and
the **same** three read-outs, with the penalty selected on validate as the ESM concat arms' is
(`apps/pa/fit_catalogue_onehot_arms.py`; jobs 57813013–57813017 and 57816283 @ `19a1572`/`9219ef2`, 4 s–1 m each).
Read from `…/sketchlib_prune_k6/gene_subset_heads/onehot_*_catalogue_onehot_ciprofloxacin.csv` and
`pool_gyra_selc_set_mean_lr_ciprofloxacin.csv`. The acquired FQ determinants (`aac(6')-Ib-cr`, the *qnr*
family) are **excluded by design** — they are gene presence, not a change within these three genes, and no
ESM arm sees them either.

| arm | representation | features | holdout (1,393) | `test_thinned` (758) | ST155 (123) |
|---|---|--:|--:|--:|--:|
| `onehot_gyra` | 9 ARDaP calls | 9 | 0.8480 | 0.8282 | 0.8971 |
| `pool_gyra_selc` | ESM *gyrA* | 960 | 0.8452 | 0.8305 | 0.9052 |
| `onehot_gyra_gyrb` | 12 calls | 12 | 0.8611 | 0.8395 | 0.9016 |
| `onehot_gyra_gyrb_x` | + all 12 pairwise products | 24 | 0.8611 | 0.8395 | 0.9061 |
| `concat_gyra_gyrb` | ESM *gyrA*+*gyrB* | 1,920 | **0.8846** | **0.8711** | **0.9285** |
| `onehot_fq3` | 15 calls | 15 | 0.8648 | 0.8447 | 0.8970 |
| `onehot_fq3_x` | + all 27 realised products | 42 | 0.8642 | 0.8436 | 0.8922 |
| `concat_fq3` | ESM *gyrA*+*gyrB*+*parC* | 2,880 | 0.8836 | 0.8725 | 0.9118 |

**Paired bootstrap, 2,000 resamples of the same genomes** (`engine/segment_amr_lr/paired_arm_bootstrap.py`,
computed in session):

| comparison | holdout | `test_thinned` | ST155 |
|---|---|---|---|
| ESM − one-hot, *gyrA* only | −0.0028 [−0.0127, +0.0068] | +0.0023 [−0.0126, +0.0171] | +0.0081 [−0.0125, +0.0298] |
| ESM − one-hot, *gyrA*+*gyrB* | **+0.0235 [+0.0123, +0.0345]** | **+0.0316 [+0.0145, +0.0480]** | +0.0269 [−0.0000, +0.0574] |
| ESM − one-hot, three genes | **+0.0188 [+0.0066, +0.0316]** | **+0.0278 [+0.0106, +0.0453]** | +0.0148 [−0.0141, +0.0447] |
| one-hot: pairwise products − calls alone, *gyrA*+*gyrB* | **0.0000 [0.0000, 0.0000]** | **0.0000 [0.0000, 0.0000]** | +0.0045 [−0.0049, +0.0189] |
| one-hot: pairwise products − calls alone, three genes | −0.0006 [−0.0021, +0.0003] | −0.0011 [−0.0036, +0.0002] | −0.0048 [−0.0190, +0.0045] |

**Gene by gene, alone — and *gyrA* is the exception, not the rule** (jobs 57861658–57861661 @ `17fd1af`,
2 s–1 m 14 s each; same head, same selected-penalty rule, same read-outs):

| gene | ESM (960) | one-hot ARDaP calls | ESM − one-hot, holdout | `test_thinned` |
|---|--:|--:|---|---|
| *gyrA* | 0.8452 | 0.8480 (9 calls) | −0.0028 [−0.0127, +0.0068] | +0.0023 [−0.0126, +0.0171] |
| ***gyrB*** | **0.5713** | **0.5298 (3 calls)** | **+0.0415 [+0.0244, +0.0580]** | **+0.0559 [+0.0329, +0.0789]** |
| *parC* | 0.7535 | 0.7435 (3 calls) | +0.0100 [−0.0061, +0.0258] | −0.0008 [−0.0237, +0.0218] |

⚠ **So "ESM equals the one-hot gene by gene" holds for *gyrA* and *parC* and is false for *gyrB*.** ESM's *gyrB*
vector beats the catalogue's three *gyrB* calls **on its own**, by more than the two representations differ once
combined (+0.0415 alone against +0.0235 for *gyrA*+*gyrB*). The standalone gap is easy to miss because both
numbers are near chance — 0.571 against 0.530 — but the interval excludes zero on both large read-outs. **The
combined advantage therefore needs no interaction to explain**: a standalone advantage of that size, carried
additively, already accounts for it, and the arm that wins (`concat_gyra_gyrb`) has no interaction term to carry
one.

**What *is* unusual, in both representations, is how much *gyrB* contributes relative to its solo AUROC.** It adds
**+0.0394** to ESM *gyrA* from a solo 0.5713, and **+0.0131** to one-hot *gyrA* from a solo 0.5298.
⚠ **An earlier version of this section called that "suppressor behaviour". That was asserted from the pattern,
not measured, and the measurement does not support it** — see the decomposition below. It is **complementarity**:
*gyrB* is used the way *gyrB* works alone, and it is worth more than its solo AUROC suggests because the two
genes' scores are correlated *within* a class, not because one cancels a nuisance in the other.

**Decomposing the two-gene arm — how a near-chance gene is worth 4 pp** (`apps/pa/decompose_two_gene_arm.py`;
job 57875339 @ `b6f26d0`, 1 m 52 s; read from
`…/gene_subset_heads/two_gene_decomposition_ciprofloxacin.csv`). All on the **holdout**, one penalty per
representation (ESM `C=0.01`, one-hot `C=0.1`), the stacker fitted on **validate**:

| quantity | ESM | one-hot |
|---|--:|--:|
| *gyrA* alone | 0.8452 | 0.8480 |
| *gyrB* alone | 0.5695 | 0.5298 |
| **if the two scores were conditionally independent** (binormal quadrature) | 0.8487 | 0.8486 |
| within-class correlation **ρ** of the two scores | **−0.190** | −0.059 |
| binormal prediction **at that ρ** | 0.8605 | 0.8501 |
| **best linear combination of the two solo scores** (exact, 2-feature stack) | **0.8857** | 0.8611 |
| the joint refit over both genes' full blocks | 0.8846 | 0.8611 |
| *gyrB*'s partial score inside the joint model, scored alone | 0.5605 | 0.5298 |

**Four things follow, and they are arithmetic, not interpretation.**

1. **It is entirely a two-scalar phenomenon.** Stacking *gyrA*'s score and *gyrB*'s score reaches **0.8857**,
   which is the joint refit over 1,920 raw dimensions (0.8846) to within a thousandth. Re-choosing the direction
   *inside* either gene's 960-dim block buys nothing. The same holds for the one-hot arm (0.8611 both ways).
2. **There is no interaction, and there is now no room for one.** The best achievable combination of two fixed
   per-gene scores already attains the arm's full performance, and that combination is linear by construction.
3. **It is complementarity, not suppression.** By the two discriminators pinned on synthetic cohorts: ρ is
   **−0.19**, not the ~±0.98 of textbook suppression; and *gyrB*'s partial score inside the joint model still
   predicts the phenotype on its own (0.5605, essentially its solo 0.5695), where suppression drives that to
   chance. The gain comes from the two genes' *errors* partly opposing within class, so combining cancels some of
   what is not phenotype.
4. ⚠ **The Gaussian yardstick is not usable here, and the gap says so.** Quadrature predicts 0.8487 and the
   ρ-aware binormal 0.8605, against an actual best-linear-combination of 0.8857. Since stacking **is** the best
   linear combination, the shortfall can only be the binormal model's own assumptions — normality and equal
   within-class covariance — failing on these scores, which is unsurprising when *gyrA*'s is near-bimodal
   (Thr83Ile carrier or not). **Quote the stacked number, not the binormal ones.** ⚠ ρ itself is measured between
   two scores fitted on the same train split, so part of it could be shared fitting noise; it has not been
   re-measured out-of-fold.

**Named, split three ways, and corrected twice (2026-12-17).** The argument is
`apps/pa/gene_subset_prediction_methods.md` §10.1; what follows is arithmetic on the table above, not a new
measurement.

- **The effect is *enhancement*** (Currie & Korabinski 1984; Cochran 1964 for the linear discriminant): both solo
  AUROCs above 0.5 and the two scores **negatively** correlated within a class — ESM ρ = −0.190, one-hot −0.059.
  Older taxonomies file the same sign pattern under "cooperative" or "reciprocal" suppression, so point 3's "not
  suppression" means **not classical (Horst) suppression**, and that stays withdrawn.
- **The Gaussian formalism accounts for the smaller part of the gain.** On the holdout:

  | step | ESM | one-hot |
  |---|--:|--:|
  | *gyrA* alone | 0.8452 | 0.8480 |
  | + *gyrB*, if conditionally independent (quadrature) | +0.0035 | +0.0006 |
  | + enhancement at the measured ρ | +0.0118 | +0.0015 |
  | + beyond the binormal model | **+0.0252** | **+0.0110** |
  | the fitted two-score combination | 0.8857 | 0.8611 |

  So **62 %** of ESM's +0.0405 and **84 %** of the one-hot's +0.0131 lie outside what the formula describes; it
  would need ρ = −0.41 (ESM) or −0.26 (one-hot) to reach the fitted figure. ⚠ **That remainder is not a further
  effect with a name. It is the binormal model's lack of fit** — and it is largest for the one-hot features,
  which are rare binary calls and as far from Gaussian as a feature can be.
- ⚠ **Correction — the sign of ρ is not arbitrary here.** Point 4's caution and the module's docstring said to
  read |ρ|. That holds only for a gene exactly at chance. For a gene measurably above it the sign decides the
  answer: at ρ = **+0.19** the same formula gives **0.8452 — no gain at all** (redundancy runs to ρ = 0.17, and
  the formula does not exceed quadrature again until ρ > 0.34). The 0.8605 was computed with the signed value,
  so the number stands; the guidance is withdrawn and the docstring corrected in this commit.
- ⚠ **Correction — "best linear combination" overstated the stacked row.** It is a two-feature logistic on the
  two genes' solo scores, fitted by maximum likelihood on **validate** and read on the holdout: *a* fitted linear
  combination, so a lower bound on the best one, not an AUROC optimum. It is a third model beside the two heads —
  pooled mean 0.8832 (`pool_gyra_gyrb_selc`), concatenation 0.8846 (`concat_gyra_gyrb`, which is the "joint
  refit" row), two-score stack 0.8857 — and the three agree to within 0.0025.
- **What the remainder is has now been measured** — next block. The +0.0252 "beyond the binormal model" is
  **withdrawn as a quantity to quote**: it was two different things added together.

**The assumption-free split — a within-class permutation null** (`apps/pa/decompose_two_gene_arm.py --n-perm`;
job 58338198 @ `27d767d`, 2 m 25 s, peak 55.4 GB; read from
`…/gene_subset_heads/two_gene_permutation_null_ciprofloxacin.csv`). *gyrB*'s solo score is permuted **within
phenotype class**, in the validate genomes the two-score stack is fitted on and in the read-out, the stack is
refitted, and the AUROC averaged over 2,000 permutations. That keeps each gene's class-conditional distribution
exactly and destroys every within-class dependence between the two: conditional independence given the
phenotype, with nothing assumed about shape (methods doc §10.1).

| | ESM holdout | ESM `test_thinned` | ESM ST155 | one-hot holdout | one-hot `test_thinned` | one-hot ST155 |
|---|--:|--:|--:|--:|--:|--:|
| *gyrA* alone | 0.8452 | 0.8305 | 0.9054 | 0.8480 | 0.8282 | 0.8971 |
| stack, *gyrB* permuted within class — mean | 0.8640 | 0.8538 | 0.9089 | 0.8564 | 0.8368 | 0.8973 |
| …its 2.5th–97.5th percentile | 0.8586–0.8697 | 0.8454–0.8625 | 0.8996–0.9222 | 0.8531–0.8600 | 0.8326–0.8416 | 0.8952–0.9076 |
| the observed stack | **0.8857** | **0.8756** | 0.9281 | 0.8611 | 0.8395 | 0.9013 |
| **gain from *gyrB*'s own distribution** | **+0.0188** | +0.0233 | +0.0035 | **+0.0084** | +0.0085 | +0.0002 |
| **gain from within-class dependence** | **+0.0217** | +0.0218 | +0.0192 | **+0.0047** | +0.0027 | +0.0040 |
| share of permutations reaching the observed | 0.0005 | 0.0005 | 0.0065 | 0.0065 | 0.151 | 0.331 |
| ρ within susceptible · within resistant | +0.028 · **−0.212** | −0.033 · −0.203 | −0.020 · −0.403 | −0.013 · −0.062 | −0.013 · −0.013 | −0.022 · −0.101 |

The two gains sum to the stack's gain over *gyrA* alone exactly (+0.0405 on the ESM holdout). 0.0005 is the floor
of 2,000 permutations: none reached the observed.

**Five things it says, as measurements.**

1. **For ESM the gain is about half *gyrB* by itself and half the two genes' joint structure**: +0.0188 and
   +0.0217 on the holdout, +0.0233 and +0.0218 on `test_thinned`. The dependence part lies beyond every one of
   2,000 permutations on both.
2. **The Gaussian accounting mis-sized both parts.** It gave *gyrB*'s own contribution as +0.0035 where the
   permutation null gives **+0.0188**, and the dependence as +0.0118 where it gives **+0.0217**. So the
   "+0.0252 beyond the binormal model" was +0.0153 of *gyrB*'s own signal that the conversion of a solo AUROC to
   a uniform shift cannot see, and +0.0099 of dependence a single pooled correlation does not capture. A unit
   test reproduces the first failure on a built cohort: a marker carried by 12 % of the resistant genomes and no
   susceptible ones, independent of the strong gene, is under-read by quadrature more than threefold.
3. **The dependence is in the resistant class only.** Within susceptible genomes the two ESM scores are
   uncorrelated (+0.03, −0.03, −0.02 on the three read-outs); within resistant genomes they are negatively
   correlated (−0.21, −0.20, −0.40). The binormal yardstick assumes one covariance for both classes, and this is
   that assumption failing, measured.
4. **For the one-hot calls the larger part is *gyrB*'s own distribution** (+0.0084 of +0.0131 on the holdout),
   which the Gaussian accounting put at +0.0006. Its dependence part is +0.0047 and clear of the null on the
   holdout only (0.0065; 0.15 on `test_thinned`).
5. **Inside ST155 *gyrB* adds almost nothing by itself** (+0.0035; its solo AUROC there is 0.519) **and the
   dependence part is about what it is elsewhere** (+0.0192, 0.0065). n = 123.

**The catalogue's own calls show the same sign in the same class** (k6 universe, 4,545 genomes; counted in
session, any *gyrA* call against any *gyrB* call):

| | *gyrA*+ *gyrB*+ | *gyrA*+ *gyrB*− | *gyrA*− *gyrB*+ | *gyrA*− *gyrB*− | *gyrA*-call rate among *gyrB* carriers · non-carriers |
|---|--:|--:|--:|--:|--:|
| resistant (2,829) | 73 | 1,957 | 72 | 727 | **50.3 %** (73/145) · 72.9 % (1,957/2,684) |
| susceptible (1,716) | 0 | 62 | 6 | 1,648 | 0 % (0/6) · 3.6 % (62/1,710) |

145 of the 151 *gyrB*-call carriers are resistant, and **72 resistant genomes carry a *gyrB* call and no *gyrA*
call**.

**Finding of record (David, 2026-12-17): *gyrA* and *gyrB* are synergistic.** *"Lets use the word synergism
for the gyrA-B dependence (enhancement). It is used in the maths literature and fits with how biologists think
of it … it is not proving conformational interaction at all. But it is saying that variants of gyrA and gyrB
enhance each other. Lets note this as a clear finding. We will come back to it."* So **synergism** (Hamilton
1987; the same quantity as enhancement) is this project's word for the within-class dependence component:
**+0.0217 of the +0.0405** that *gyrB* adds to *gyrA* on the ESM holdout, beyond every one of 2,000 permutations,
and present in the resistant class only. The other +0.0188 is *gyrB* by itself and is not synergism.

⚠ **Open, parked by David to return to — and the agent's caution, labelled as such.** What is measured is
synergism **of the two genes as predictors**: together they predict more than their separate contributions sum
to. It is not yet a statement about the **effects** of the mutations. Biologists usually mean by synergy that
two changes in one genome confer more resistance than their separate effects add up to; that has not been
tested, and the sign found among resistant genomes is negative — a stronger *gyrB* signal goes with a weaker
*gyrA* signal, and the catalogue's *gyrB* carriers are *less* likely to carry a *gyrA* call (50 % against 73 %).
That is the sign two **alternative** causes of one outcome produce once the outcome is conditioned on
("explaining away"; Berkson's bias), which is substitution, and an additive model uses it in full. David reads
the resistant-only dependence as confirming synergy; the agent reads it as not distinguishing synergy of effects
from substitution. **The test that would separate them uses the MIC labels**: among genomes with a *gyrA* call
only, a *gyrB* call only, and both (1,957 / 72 / 73 resistant genomes in the k6 universe), whether carrying both
raises log2 MIC by more than the two separate shifts sum to. Not run. Nor has lineage been excluded as the
source of the dependence; ST155, where it persists inside one clone, speaks against that only at n = 123.

**Three findings, and they are measurements.**

1. **On *gyrA* alone the two representations are indistinguishable.** 960 ESM dimensions do no better
   than nine catalogued calls, on every read-out. Where the catalogue describes a gene well — *gyrA*'s
   Thr83Ile alone is carried by 1,945 of 4,545 genomes — the embedding adds nothing measurable.
2. **The whole ESM advantage arrives with *gyrB*.** The gain from adding *gyrB* to *gyrA*, bootstrapped
   within each representation: **ESM +0.0394 [+0.0235, +0.0553]** holdout (+0.0406 `test_thinned`) against
   **one-hot +0.0131 [+0.0081, +0.0184]** (+0.0113). Both are real; the intervals do not overlap.
3. **Presence/absence interaction buys nothing.** Adding every pairwise product of the calls changes the
   *gyrA*+*gyrB* arm by **exactly zero** on both large read-outs — the fit is unchanged — and makes the
   three-gene arm very slightly worse. So the one kind of interaction a one-hot model *can* express is not
   what is missing from it.

**Catalogue coverage of the k6 universe, which is the obvious candidate and is not yet tested as a cause:**
*gyrA* 9 call columns / 2,092 genomes (46.0 %); ***gyrB* 3 call columns / 151 genomes (3.3 %)**; *parC* 3 /
1,367 (30.1 %); any of the three, 2,170 (47.7 %). 727 resistant genomes carry no call in any of the three.
⚠ **No mechanism is claimed here.** An ESM vector of *gyrB* sees all 4,545 genomes' residues whatever the
catalogue thinks of them, so a win is equally consistent with uncatalogued variation, with *gyrB* sequence
marking lineage, and with the embedding representing the structural consequence of a change. The ST155
read-out speaks a little against the lineage reading — ESM still leads inside one clone — but at n = 123.
§13.4's explicit product terms on ESM principal components are what separate the first from the third.

**Numbers of record — Stage C of the gene-subset arm: four pooling-masked fine-tunes, each read against its
own frozen arm.** One four-link chain per arm, submitted 2026-12-16 from
`/nfs/research/jlees/abelson/hpc_work/worktrees/bacpredict-8df38a8` with `train_pa_gene_subset_models.sh submit`:
k6 ciprofloxacin binary, 12-epoch patience, `esm_with_pseudogenes`, seed 1, one A100, cpu=8, mem=64G, 4 h a
link. **Every chain stopped on early stopping inside its second link** — heads 57789321 / 57789444 / 57789614 /
57789656 `TIMEOUT` at 4:00 by design, second links 57789323 / 57789445 / 57789615 / 57789658 `COMPLETED` in
1 h 38 / 1 h 58 / 2 h 17 / 1 h 23 — so **5.4 to 6.3 h of GPU an arm**, against the 16 h asked for.
Holdout and `test_thinned` are read from
`$AMR/processed/thinned_random_holdout/psaonly/readout_binary_gene_subset_pools.csv`
(`engine.finetune.score_thinned_holdout` @ `8df38a8`, over each arm's `eval_scores.npz`); ST155, the pooled node
ids and the run configuration from each arm's
`…/sketchlib_prune_k6/models_epoch12/binary_<arm>/ciprofloxacin/results.json`; the epochs and losses from its
`trainer_state.json`. Column A is Stage A's own table above.

| arm | pooled genes | A: frozen ESM mean, holdout (pinned `C=1` · `C` on validate) | **B: fine-tune**, holdout | B − A (pinned), paired 95 % | B `test_thinned` | B ST155 | best epoch / epochs run |
|---|---|--:|--:|--:|--:|--:|--:|
| `pool_gyra` | *gyrA* | 0.8372 · 0.8452 | **0.8733** | **+0.0361** [+0.0184, +0.0552] | 0.8464 | 0.9472 | 8 / 17 |
| `pool_gyra_gyrb` | *gyrA*, *gyrB* | 0.8775 · 0.8832 | 0.8529 | **−0.0247** [−0.0425, −0.0049] | 0.8221 | 0.8732 | 6 / 18 |
| `pool_fq3` | *gyrA*, *gyrB*, *parC* | 0.8763 · 0.8801 | 0.8711 | −0.0051 [−0.0211, +0.0127] | 0.8463 | 0.9493 | 7 / 19 |
| `pool_top100` | top 100 by train OOF | 0.8441 · — | 0.8328 | −0.0113 [−0.0297, +0.0075] | 0.8112 | 0.8579 | 4 / 16 |
| whole-genome k6 fine-tune (Phase 1c) — reference only | all ~6,400 | — | 0.8156 | — | 0.8001 | — | — |

Against the `C`-on-validate frozen arm the same differences are +0.0281 [+0.0115, +0.0462], −0.0303 [−0.0477,
−0.0110] and −0.0090 [−0.0246, +0.0088]. **Within Stage B, each arm against the *gyrA* fine-tune** (holdout):
`pool_gyra_gyrb` **−0.0204** [−0.0344, −0.0071], `pool_fq3` −0.0021 [−0.0121, +0.0078], `pool_top100`
**−0.0404** [−0.0581, −0.0236]; on ST155 (n = 123) −0.0740 [−0.1361, −0.0161], +0.0021 [−0.0264, +0.0318] and
−0.0893 [−0.1529, −0.0330]. ST155, B − A (pinned): +0.0677 [+0.0156, +0.1252], −0.0309 [−0.1011, +0.0365],
+0.0350 [−0.0115, +0.0826], −0.0746 [−0.1275, −0.0296]. Intervals are paired bootstraps over the read-out's
genomes, 2,000 resamples, seed 0, computed in session from the two arms' score files
(`…/gene_subset_heads/<arm>_set_mean_scores_ciprofloxacin.npz` and `eval_scores{,_holdout_st}.npz`) and not
written to an artifact.

**Five things the table says, as measurements.**

1. **Fine-tuning raised the one-gene arm and no other.** B − A is positive for `pool_gyra` alone, on both frozen
   comparators and with the interval clear of zero; it is negative for `pool_gyra_gyrb` with the interval clear
   of zero; for `pool_fq3` and `pool_top100` the intervals straddle zero.
2. **The frozen ordering is inverted.** Frozen, adding *gyrB* to *gyrA* is worth **+0.040** (the enhancement
   above). Fine-tuned, pooling *gyrB* beside *gyrA* **costs 0.020** [0.007, 0.034]. Pooling *parC* as well
   returns the arm to the *gyrA* fine-tune's level (−0.002).
3. **The *gyrA* fine-tune (0.8733) sits at the frozen two-gene arm's level** (0.8775 pinned, 0.8832 with `C` on
   validate) while pooling one gene.
4. **All four exceed the whole-genome k6 fine-tune on the holdout** (0.8156), by 0.017 to 0.058. ⚠ Not
   attributable to the gene set: that model differs in store (no pseudogenes) and in stopping rule as well.
5. **All four overfit, early.** Best validate AUROC at epoch 4 to 8 of 16 to 19; train loss ends at 0.002 to
   0.118 while validate loss climbs from 0.39–0.56 at the best epoch to 1.9–2.1 at the last. Validate AUROC
   (n = 600) moves by up to 0.06 between consecutive epochs — `pool_gyra` reads 0.815 then 0.876 at epochs 4
   and 5.

⚠ **What bounds every one of these.** **One seed per arm**, and the intervals cover the sampling of holdout
genomes only — not seed-to-seed or checkpoint-selection variance, which point 5 says is not small. **The pooled
*gyrA* token is not *gyrA* alone**: the encoder has full attention, so it can carry anything in the genome,
*gyrB* included (methods doc §9, trap 3). And the sensitivity/specificity pairs at the fixed 0.5 threshold are
not comparable between arms (0.91/0.50, 0.70/0.84, 0.81/0.80, 0.57/0.91): AUROC is the comparison, an operating
point is not the model. **Not interpreted — this is the plan's Checkpoint 3, and it stops here for David's
read.**

**Decided (David, 2026-12-17) — no further seeds; the second-stage estimator is the line of work.** *"I do not
think we need more seeds. The fact that gyrA + gyr B is substantially below the frozen mean and frozen stack +
the parC version is enough for now. The second-stage estimator is clearly what we need to work on."* So the
fine-tuned arms stand at one seed each and are read with that caveat, and nothing more is trained through the
pooled mean for now. (`train_pa_thinned_models.sh` does take `TRAIN_SEED`, default 1, writing another seed to
`<arm>_seed<N>/`; it was added for a repeat that was not run, and nothing is queued or written under it.)

**Numbers of record — what the 1 % node floor drops, measured against CARD.** Asked by David (2026-12-17):
if the catalogue splits a transferred gene into subvariants and Nuna puts them back together, does a
prevalence floor on nodes still cost us a determinant? Every RGI call in the PsA cohort located on its Bakta
CDS by contig + coordinate overlap, read through to its Nuna node and that node's **train** prevalence:
`apps/pa/card_hits_by_node_prevalence` (job `58685285` @ `0240612`, 76 s; tabulated @ `aa3c153`), from
`paeruginosa_cabbage_v2/card_rgi/rgi_calls.parquet` (553,707 calls, 9,044 genomes),
`protein_sequences_with_pseudogenes`, `nuna/nuna_assignments_L7n00.parquet` and the k6 split tables. Outputs
in `paeruginosa_cabbage_v2/card_node_prevalence/`.

- **The join: 97.97 % of calls land on a CDS**, 0 genomes with an unusable contig map, and *gyrA* reads back
  on its verified node **1762 in 99.90 % of 3,932 calls** (`join_check.json`). CARD 4.0.2 has no PsA *parC*
  or *gyrB* variant model, so those two verified ids emit 0 calls and cannot be read back here.
- **Calls by node train prevalence** (`card_calls_by_node_prevalence_band.csv`): **≥ 1 % holds 94.6–98.8 %**
  of each drug's calls; the two bands below it hold **0.05–0.27 %**. The remaining 2.5–5.4 % is *unassigned*
  — a call with no CDS under it at all, which the floor does not touch. It is dominated by two things Bakta
  does not give a protein row: `ArmR` (6,801 calls) and `qacEdelta1` (2,175).
- **The grouping is what makes this true.** *PDC* β-lactamase: **219 CARD alleles → 2 nodes**, 99.99 % of
  calls in one. *OXA-50-like*: 77 alleles → 9 nodes, 99.86 % in one. Over the accessory acquired
  determinants one node holds **130 distinct AROs** and the next 66.
- ⭐ **No determinant the cohort carries is lost to fragmentation, at any accessory cut**
  (`accessory_acquired_floor_summary.csv`): over all 10 drugs × 4 cuts (< 95/50/20/5 % of train genomes),
  `n_common_alleles_losing_most` is **0 of 40 rows** — not one allele carried by ≥ 1 % of train genomes loses
  most of its calls to the floor. Accessory acquired calls kept: **92.0–99.8 %** per drug and cut.
- **What does fall below the floor is rare, not split**: at the < 20 % cut, 194 of 7,618 accessory calls,
  and they are `mphE` (20 genomes), `SPM-1` (13), `tet(A)` (13), `tet(C)` (7), `VIM-2` (4) — each under 1 %
  of 2,429 train genomes on its own. **1 train genome of 2,429** has every accessory acquired call below the
  floor. Splitting does happen (`aadA6` spans 27 nodes, 36 % in its top one) and still costs nothing: 84 %
  of its calls stay above the floor.
- ⚠ **PsA is a weak test of this, and the question was asked about Kp for the right reason.** Only
  **16,156 of 145,162** located train calls are accessory acquired — CARD's PsA landscape is intrinsic
  efflux and *PDC*. The HGT-dominated case is Kp, and its two inputs are **CSD3-only** (§5): the Kp CARD
  sidecar store (`bp_train_ast`) and the kp-71k assignment (`kleb_comparison_results`), both `pending` in
  Codon's `DATA_MAP.md`.
- ⛔ **The first run of this was wrong and is superseded**: it computed `contig_idx` as `<contig number> − 1`.
  Contig numbering is ascending but **not contiguous** — a contig with no CDS is in neither the GFF3's
  features nor the store — so 199 of 200 sampled genomes have a gap, and a shifted contig puts a call on the
  **wrong gene** silently. It read 87.16 % located and *gyrA* 91.4 % on node 1762. The map is now read per
  genome from its own GFF3 and must rebuild that genome's store buckets before any call is placed through it.

**The two-layer gene head — Phase 1 is run (ridge and lasso at layer 2, each with its initial run and its
C₁ sweep). Checkpoint 1 reached 2026-12-17: tables and hypotheses are with David, and nothing is queued.**
Design, terms and gates: `apps/pa/gene_subset_prediction_methods.md` §14. Layer 1 is one ridge logistic head
per Nuna node on that gene's ESM vector, cross-fitted on train (5 folds, the same folds for every gene).
Layer 2 is one logistic on the raw out-of-fold logits, one weight per gene, fitted on train. Validate chooses
the two strengths together by AUROC (C₁ for layer 1, C₂ for layer 2); the three read-outs are scored once.

- **Nodes:** train prevalence above 1 % → **14,007 of 41,408**, each with at least 25 train carriers, holding
  99.4 % of an average genome's nodes (`…/sketchlib_prune_k6/linear_heads/ciprofloxacin/esm_imputed_zero/node_prevalence.csv`).
  The floor is there for cross-fitting, not memory; 16,151 nodes have a single train carrier.
- **Input sets:** *gyrA*+*gyrB*; +*parC*; the 100 nodes of `pool_top100` (which do not include *gyrB*); all
  14,007.
- **Runs (Codon, CPU only).** Layer 1, one job per C₁: 58506068, 58506070–58506072 @ `c5aa41e` (C₁ = 0.01,
  0.001, 0.1, 1) and 58528876 @ `e82d6e8` (0.0001); 34–53 min on 16 cores, peak 53–80 GiB. Each made 84,042
  fits (14,007 nodes × five folds and one full fit); **none stopped on the iteration cap**; 4,545 genomes
  read, none unreadable (each matrix's `.manifest.json`). Layer 2: jobs 58541791–58541798 @ `e82d6e8`, 4–75 s
  an arm over the five matrices. Everything is in `…/sketchlib_prune_k6/gene_subset_heads/layered_gene_head/`:
  the matrices `per_node_cross_fit_logits_ciprofloxacin_c<C1>.npz`; per arm
  `<arm>_layered_gene_head{,_path,_weights}_ciprofloxacin.csv`, `…_scores_ciprofloxacin_c<C1>.npz` and
  `…_manifest.json`; and, from `layer2-collect` @ `7bd5c69`,
  `all_arms_layered_gene_head_table_ciprofloxacin.csv` (120 rows: 8 arms × 5 C₁ × 3 read-outs) and
  `all_arms_layered_gene_head_paired_bootstrap_ciprofloxacin.csv`. ⚠ Both files have since been rewritten
  with more arms and a sixth C₁ ("After Checkpoint 1", below); the 120 rows are in the new table unchanged.
- **The C₁ grid was extended once.** On the planned grid (0.001 to 1) validate chose 0.001, the strong end,
  for both all-gene arms, so 0.0001 was added (the rule in methods doc §14.4). On the five values no arm's
  chosen C₁ is at an end, no chosen C₂ is at an end of its path, no path was extended, and all 1,240 path
  points converged (`<arm>_layered_gene_head_path_ciprofloxacin.csv`).

**Each arm at the C₁ and C₂ validate chose** (`all_arms_layered_gene_head_table_ciprofloxacin.csv`, rows with
`c1_chosen`; AUROC):

| input set | layer 2 | C₁ | C₂ | genes kept | validate (600) | holdout (1,393) | `test_thinned` (758) | ST155 (123) |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| *gyrA*+*gyrB* (2) | ridge | 0.01 | 0.606 | 2 | 0.8966 | 0.8865 | 0.8763 | 0.9325 |
| | lasso | 0.01 | 1.078 | 2 | 0.8966 | 0.8865 | 0.8763 | 0.9325 |
| +*parC* (3) | ridge | 0.1 | 0.0181 | 3 | 0.8975 | 0.8758 | 0.8647 | 0.9033 |
| | lasso | 0.1 | 5.715 | 3 | 0.8972 | 0.8782 | 0.8676 | 0.9033 |
| `pool_top100` (100) | ridge | 0.01 | 0.0192 | 100 | 0.9117 | 0.8810 | 0.8639 | 0.9474 |
| | lasso | 0.01 | 0.1078 | 33 | 0.9189 | 0.8860 | 0.8715 | 0.9465 |
| all nodes (14,007) | ridge | 0.001 | 0.0069 | 14,007 | 0.9030 | 0.8860 | 0.8592 | 0.9381 |
| | **lasso** | 0.001 | 0.0686 | **97** | 0.9286 | **0.9164** | **0.9046** | **0.9530** |

Comparators of record above, on the holdout: *gyrA* alone 0.8452; two-gene mean 0.8832, concat 0.8846, the
validate-fitted two-score stack 0.8857; `pool_top100` mean 0.8441; all-gene mean 0.7829; fine-tunes 0.8733
(*gyrA* pooled) and 0.8156 (whole genome). The validate column is the one the strengths were chosen on, so
it flatters every row.

**Holdout AUROC by layer-1 strength**, each C₁ at its own best C₂; `*` marks validate's choice. The holdout
took no part in any choice — this is the read-out of the sweep, not a selection (same file):

| arm | C₁ = 0.0001 | 0.001 | 0.01 | 0.1 | 1 |
|---|--:|--:|--:|--:|--:|
| ridge, 2 genes | 0.8829 | 0.8842 | 0.8865* | 0.8749 | 0.8678 |
| lasso, 2 genes | 0.8829 | 0.8843 | 0.8865* | 0.8803 | 0.8695 |
| ridge, 3 genes | 0.8818 | 0.8825 | 0.8839 | 0.8758* | 0.8645 |
| lasso, 3 genes | 0.8824 | 0.8789 | 0.8839 | 0.8782* | 0.8649 |
| ridge, 100 genes | 0.8928 | 0.8889 | 0.8810* | 0.8768 | 0.8660 |
| lasso, 100 genes | 0.8854 | 0.8863 | 0.8860* | 0.8830 | 0.8747 |
| ridge, 14,007 genes | 0.8879 | 0.8860* | 0.8809 | 0.8628 | 0.8304 |
| lasso, 14,007 genes | 0.9127 | 0.9164* | 0.9145 | 0.8995 | 0.8817 |

The validate values the choices were made on, in the same order of C₁: all-gene lasso 0.9256, 0.9286, 0.9285,
0.9193, 0.9023; all-gene ridge 0.8999, 0.9030, 0.8987, 0.8781, 0.8295; three-gene ridge 0.8824, 0.8855,
0.8970, 0.8975, 0.8918.

**Paired bootstrap of the AUROC difference**, 2,000 resamples of the same genomes, 95 % interval
(`all_arms_layered_gene_head_paired_bootstrap_ciprofloxacin.csv`; the interval covers the draw of held-out
genomes, never the fit, and there is one fit per arm):

| difference | holdout | `test_thinned` | ST155 |
|---|---|---|---|
| all-gene lasso − *gyrA* alone | +0.0712 [+0.0573, +0.0860] | +0.0741 [+0.0538, +0.0948] | +0.0477 [+0.0076, +0.0892] |
| all-gene lasso − two-gene lasso | +0.0299 [+0.0192, +0.0407] | +0.0283 [+0.0127, +0.0448] | +0.0204 [−0.0132, +0.0538] |
| all-gene lasso − all-gene ridge | +0.0304 [+0.0204, +0.0407] | +0.0454 [+0.0309, +0.0609] | +0.0148 [−0.0062, +0.0389] |
| all-gene ridge − two-gene ridge | −0.0005 [−0.0131, +0.0128] | −0.0171 [−0.0359, +0.0026] | +0.0056 [−0.0329, +0.0432] |
| 100-gene lasso − two-gene lasso | −0.0005 [−0.0124, +0.0124] | −0.0048 [−0.0233, +0.0135] | +0.0140 [−0.0225, +0.0496] |
| 100-gene lasso − 100-gene ridge | +0.0050 [+0.0018, +0.0087] | +0.0076 [+0.0024, +0.0128] | −0.0008 [−0.0073, +0.0054] |
| three-gene lasso − two-gene lasso | −0.0083 [−0.0155, −0.0015] | −0.0087 [−0.0183, +0.0006] | −0.0293 [−0.0664, 0.0000] |

**What the tables show, against the five questions set before the run** (descriptive; none of it is a
conclusion about mechanism):

1. *Does freeing the gene weights repair the 100-gene mean?* The same 100 genes read 0.8441 pooled to one
   mean and 0.8810 (ridge) or 0.8860 (lasso, 33 kept) with a weight each. That is the two-gene level, not
   above it.
2. *Does the all-gene model beat the two-gene model?* With lasso at layer 2, yes on the holdout and on
   `test_thinned` (+0.030 and +0.028, intervals clear of zero) and not resolved on ST155 (+0.020, interval
   spans zero). With ridge at layer 2, no: level on the holdout, 0.017 lower on `test_thinned`.
3. *Given all 14,007 genes, does layer 2 find the three genes without being told?* Yes
   (`{lasso,ridge}_allgenes_layered_gene_head_weights_ciprofloxacin.csv`, rank by |weight| × the train sd of
   the gene's logit): lasso ranks *gyrA* 1, *gyrB* 3 and *parC* 13 of its 97; ridge ranks them 1, 7 and 2 of
   14,007. Alone, on train out-of-fold AUROC at this C₁, they rank 1, 3,338 and 2. *gyrB* is in the lasso's
   top 3 at every C₁ from 0.0001 to 0.1.
4. *Do `test_thinned` and ST155 hold up?* For the lasso they do: holdout minus `test_thinned` is 0.012,
   against 0.010 for the two-gene arm and 0.015 for *gyrA* alone, and ST155 is its highest read-out (0.9530).
   For the all-gene ridge the gap is 0.027 and `test_thinned` (0.8592) is below the two-gene arm's.
5. *How much does the answer move with C₁?* A great deal for the all-gene arms, and in one direction: from
   C₁ = 1 to 0.001 the holdout rises 0.8817 → 0.9164 (lasso) and 0.8304 → 0.8860 (ridge). At 0.0001 the
   lasso turns down (0.9127) and the ridge edges up (0.8879) while validate turns down for both. For two
   and three genes the curve is nearly flat between 0.0001 and 0.01 and falls above. The plan's two
   reasons a weak layer-1 penalty could hurt a many-gene model (noisy out-of-fold scores; larger logits
   changing what a gene costs at layer 2) are not separated by this sweep.

**The 97 genes the all-gene lasso keeps** (`lasso_allgenes_layered_gene_head_weights_ciprofloxacin.csv`, rows
with `c1_chosen` and `kept`; names are BacAtlas locus display names and PAO1 PA numbers joined in session
from `results/IG_attribution/psa/annotation/{pa9k_locus_names,pao1_stover_node_pa_numbers}.csv`):

- **Top 20 by |weight| × sd, with effect sizes** (C₁ = 0.001, C₂ = 0.0686; `weight` is layer 2's
  coefficient on that gene's layer-1 logit, `sd` that logit's standard deviation over train, and the odds
  ratio is `exp(weight × sd)` — the change in the odds of resistance per standard deviation of the gene's
  own score, every other gene held). `solo` is the gene's own train out-of-fold AUROC; `prev` its gene
  prevalence in train. `fine` is its rank in Run A's 48-gene fit, which keeps all twenty.

  | # | node | gene | PA | weight | sd | \|w\|×sd | OR / sd | solo | prev | fine |
  |--:|--:|---|---|--:|--:|--:|--:|--:|--:|--:|
  | 1 | 1762 | *gyrA* | PA3168 | +0.965 | 1.966 | 1.897 | **6.67** | 0.835 | 99.7 % | 1 |
  | 2 | 5396 | *oprD* | PA0958 | +0.546 | 0.829 | 0.453 | 1.57 | 0.712 | 76.0 % | 2 |
  | 3 | 3116 | *gyrB* | PA0004 | +1.045 | 0.402 | 0.420 | 1.52 | 0.554 | 99.5 % | 3 |
  | 4 | 3578 | *mexR* | PA0424 | +0.539 | 0.514 | 0.277 | 1.32 | 0.605 | 99.2 % | 5 |
  | 5 | 6262 | IS6100 transposase | — | +0.224 | 1.139 | 0.255 | 1.29 | 0.641 | 21.0 % | 4 |
  | 6 | 5234 | *nalD* | PA3574 | +0.178 | 1.008 | 0.180 | 1.20 | 0.606 | 95.4 % | 7 |
  | 7 | 643 | *mnmG* / *gidA* | PA5565 | **−0.274** | 0.619 | 0.169 | 0.844 | 0.575 | 100 % | 6 |
  | 8 | 5315 | *mexZ* | PA2020 | +0.161 | 0.799 | 0.129 | 1.14 | 0.692 | 90.3 % | 8 |
  | 9 | 12578 | *msr(E)* | — | +0.189 | 0.630 | 0.119 | 1.13 | 0.509 | 1.4 % | 10 |
  | 10 | 14531 | hypothetical | — | +0.303 | 0.342 | 0.104 | 1.11 | 0.507 | 1.1 % | 11 |
  | 11 | 354 | *polA* | PA5493 | **−0.109** | 0.888 | 0.096 | 0.908 | 0.658 | 99.9 % | 9 |
  | 12 | 370 | *ndk* | PA3807 | **−0.220** | 0.354 | 0.078 | 0.925 | 0.489 | 100 % | 16 |
  | 13 | 2204 | *parC* | PA4964 | +0.044 | 1.540 | 0.067 | 1.07 | 0.736 | 99.6 % | 13 |
  | 14 | 12215 | *bla*OXA-4 | — | +0.089 | 0.742 | 0.066 | 1.07 | 0.515 | 2.1 % | 18 |
  | 15 | 5006 | *ampD* | PA4522 | +0.101 | 0.639 | 0.065 | 1.07 | 0.668 | 96.2 % | 12 |
  | 16 | 2915 | HDOD domain | PA0267 | **−0.114** | 0.562 | 0.064 | 0.938 | 0.583 | 99.3 % | 21 |
  | 17 | 244 | cytochrome oxidase I | PA0850 | +0.076 | 0.836 | 0.063 | 1.07 | 0.533 | 99.9 % | 20 |
  | 18 | 11327 | hypothetical | — | +0.205 | 0.306 | 0.062 | 1.06 | 0.515 | 2.9 % | 27 |
  | 19 | 10712 | PH-domain protein | — | +0.127 | 0.477 | 0.060 | 1.06 | 0.515 | 2.6 % | 25 |
  | 20 | 10255 | *qnrVC1* | — | +0.134 | 0.450 | 0.060 | 1.06 | 0.518 | 2.8 % | 26 |

  Nodes 14531, 11327 and 10712 carry a Bakta symbol whose product reads "hypothetical" or unrelated, so
  they are named by product. ⚠ **These are not inferential quantities.** They are a penalised fit's
  coefficients at one chosen C₂: shrunk towards zero, with no standard error, and among correlated genes
  the lasso keeps one and zeroes its partner, so an absent gene is not a gene without an effect.
- **Shape of the list:** 58 positive and 39 negative weights; the top 1, 3, 10 and 30 genes hold 31 %, 46 %,
  66 % and 86 % of the summed |weight| × sd; 71 genes are in at least 95 % of train genomes and 14 in under
  5 %; 76 have a PAO1 PA number. Only 8 are among `pool_top100`, and 44 have a solo train out-of-fold AUROC
  below 0.55: most of what layer 2 keeps would not be chosen one gene at a time.
- **How stable the list is:** the lists at C₁ = 0.001 and 0.01 (97 and 60 genes) share 47, and 13 genes are
  kept at every C₁ from 0.0001 to 0.1: *gyrA*, *gyrB*, *parC*, *mexR*, *nalD*, *mexZ*, *oprD*, the IS6100
  transposase, *msr(E)*, PA0529 and nodes 9866, 10712 and 14531. Among correlated genes the lasso keeps one
  somewhat arbitrarily, so the membership of the tail should not be read gene by gene.
- **The all-gene ridge spreads its weight:** its top 10 genes hold 4.7 % and its top 1,000 hold 32 % of the
  summed |weight| × sd, and the lasso's 97 genes hold 8.0 % of it
  (`ridge_allgenes_layered_gene_head_weights_ciprofloxacin.csv`). Its top 10 are *gyrA*, *parC*, *oprD*,
  *mexZ*, *mexR*, the IS6100 transposase, *gyrB*, *nalD*, *ampD* and node 6014.

**Hypotheses offered to David at the checkpoint — not conclusions.** The two refits the first two name were
run afterwards ("After Checkpoint 1", below); the other two have not been tested:

- The lasso's gain over two genes may sit in a short list of loci with an annotated role in efflux or
  quinolone protection (*mexR*, *nalD*, *mexZ*, *qnrVC1*). A layer-2 refit on the two genes plus those four
  would say how much of the +0.030 they recover.
- Some kept genes are determinants of resistance to other drug classes (*oprD*, *bla*OXA-4, *msr(E)*, the
  IS6100 transposase; *aadA1* and *sul1* in the ridge's top 30). They may carry ciprofloxacin information
  because resistance determinants are acquired or selected together, not through any effect on the drug.
  Dropping them and refitting, and repeating on another drug, would bear on it.
- The all-gene ridge's larger holdout-to-`test_thinned` gap may come from thousands of small weights that
  together track relatedness to training genomes. The lasso's small gap is consistent with that and does
  not show it.
- *gyrB* entering at rank 3 from a solo rank of 3,338 is the pattern the synergism finding of record
  describes, now seen without the gene being named in advance.

**Gates and checks** (methods doc §14.7):

- **The three gates pass on the full C₁ = 0.01 matrix** (`layer1-verify` job 58524677 and `layer2-gate`, both
  @ `e82d6e8`; report `per_node_cross_fit_logits_ciprofloxacin_c0.01.verification.{json,csv}`). Gate 1: every
  scored genome's logit equals a second build through the pooled arms' feature path within 2.9 × 10⁻⁷
  (*gyrA*) and 2.1 × 10⁻⁷ (*gyrB*), over 2,116 genomes each. Gate 2: that second build, in the record's own
  arithmetic, returns all nine values of `two_gene_decomposition_ciprofloxacin.csv` to five places (solo
  *gyrA*, solo *gyrB* and the validate-fitted two-gene fit on the three read-outs). Gate 3: 2,429 / 600 /
  1,393 / 758 / 123 genomes, 14,007 nodes, no fit on the iteration cap.
- **The other columns: the C₁ = 1 matrix against the per-node screen of record**, over all 7,729 nodes they
  share (job 58529463, computed in session from the matrix and
  `…/linear_heads/ciprofloxacin/esm_imputed_zero/per_node_lr_ciprofloxacin.csv`). Largest difference in a
  node's AUROC: 5.9 × 10⁻⁴ on train out-of-fold and 5.6 × 10⁻⁴ on the holdout (median 1 × 10⁻¹⁶); no node
  differs by 10⁻³. The two were written by different fit functions over the same segment sweep.
- **Every lasso point was refitted by a second solver.** At the chosen points liblinear agrees with skglm
  to 1.6 × 10⁻⁴ in every weight and keeps the same genes (97, 3, 2, 33); `saga`, run on the three small
  sets, agrees to 2.7 × 10⁻⁵. Over all 20 lasso points the largest weight difference is 2.0 × 10⁻³ and no
  gene is kept by one solver only (`cross_check_*` columns of the table).
- **No train genome carries any node twice** at Nuna level L7n00: 0 of 14,924,218 (genome, node) pairs over
  the 14,007 nodes (job 58515525). So layer 1's single-copy rule and the pooled arms' averaging of copies
  never differ in this cohort.
- ⛔ **Not done: an independent recompute of the layer-2 numbers from fresh code.** A verifier subagent was
  started for it (optimality conditions of every stored solution, and every AUROC, from the matrices and
  the split table) and was stopped by the model provider's safeguards before it ran anything. The numbers
  above are the pipeline's own: gated, cross-solved and unit-tested, but not independently recomputed.

**AUROC on a small clonal read-out carries about ±0.005 of pure arithmetic, and that reaches numbers already
of record.** Genomes with one allele get the same score only to float precision; the last bit depends on the
float width and on which rows share a matrix product, and AUROC counts it as an ordering. *gyrA* alone
gives the 123 ST155 genomes five to seven distinct scores, and one head reads 0.9054 (float64, the read-out
scored as its own batch: the value of record), 0.9101 (the same float64 fit, every genome scored together),
0.9100 and 0.9148 (two float32 fits whose logits agree to 5 × 10⁻⁶; job 58511545). With the logits rounded
to four places every one of those computations reads 0.9100; the same holds for *gyrB* alone (0.5217, where
the plain values read 0.5155 to 0.5217) (`…_c0.01.verification.csv`).

- **What it touches:** any ST155 AUROC of a one- or two-gene head above, including the two-score stack's
  0.9281, *gyrA* alone at 0.9054 here and 0.9052 in the bootstrap table, and the ST155 column of the
  concatenation and mean arms. Differences of 0.005 between such arms on ST155 are not evidence. The
  1,393-genome holdout is unaffected at the fourth place for *gyrA*; *gyrB* alone moves 0.5695 ↔ 0.5700.
- **Within the layered table it does not show:** in every row the plain AUROC and the four-place one agree
  to 5 × 10⁻⁵, except the 100-gene arms on ST155, which differ by up to 0.0003 (`auroc` and
  `auroc_ties_at_4_places`). Across computations it does: the train-fitted two-gene arm reads 0.9325 on
  ST155 beside the record's 0.9281, but the record's own configuration, rebuilt for the gate, reads 0.9281
  plain and 0.9328 with its logits rounded to four places (`…_c0.01.verification.csv`). So that difference
  is arithmetic and not the change of fit.
- **The planned gate was changed because of it:** AUROC within 0.001 of the record failed on a correct
  matrix, so the gate compares logits per genome and repeats the record's arithmetic (above).

**Where the run departed from the plan David approved, all inside the agreed estimator** (methods doc §14.5,
§14.7):

- *The lasso is solved by skglm, not scikit-learn's `saga`.* Same objective. On a synthetic matrix of the
  real size (2,429 × 14,007, laptop, one thread) `saga` took 474 s for the first point of the path; skglm
  fitted all 25 points in 321 s. The plan named skglm as the replacement, held to agreement with a second
  solver.
- *The lasso path starts at `1 / max_g |Σ_i s_ig (y_i − p)|`*, exact for an unpenalised intercept, not at
  `sklearn.svm.l1_min_c`, which assumes a penalised one and came out 17 % lower on that synthetic matrix.
  The ridge path starts 1,000 times stronger; that factor is my choice, and the glmnet convention I meant to
  check it against was not looked up.
- *An end of a C₂ path is extended only while validate is still climbing towards it.* A flat end is
  flagged, not extended. No arm reached either case.
- *The gate is on logits per genome*, as above, and every read-out is written with a second, tie-robust
  AUROC column.
- *`layer2-fit` asked for 2 h and 32 GB an arm*, not the planned 1 h and 16 GB; the largest arm used 75 s
  and 7.5 GiB.

**Caveats on reading the table.**

- One fit per arm and one split. The intervals are for the draw of held-out genomes only.
- **Validate's choice of C₁ is noisy at the third place.** The three-gene arms chose C₁ = 0.1 over 0.01 on a
  validate difference of 0.0005 or less, and read 0.8758 and 0.8782 on the holdout where C₁ = 0.01 reads
  0.8839. So "adding *parC* lowers the two-gene arm by 0.008 to 0.011" is partly that choice; at a common
  C₁ = 0.01 the difference is 0.0026.
- `pool_top100` is the k6 ranking of record at C = 1 (§ above); it is not re-ranked at each C₁.
- The 1 % floor leaves out 27,401 rarer nodes (Addendum A of the plan). How many acquired resistance genes
  are among them has not been counted.
- ⚠ It is one linear model with no nonlinearity, not a multi-layer perceptron.
- ⚠ **Found while planning:** the pinned skglm 0.5 cannot fit a logistic group penalty on sparse input
  (tested on a toy block-sparse matrix, 2026-12-17), and `gene_array_lasso/fit_skglm_sgl.py`'s sparse fit is
  squared loss. This also bears on §3.5.

**Code:** layer 1 is `engine/segment_amr_lr/write_per_node_cross_fit_scores.py` (on the new
`fit_lr.cross_fit_segment_logits`; `fit_one_segment` is untouched), its check is
`verify_per_node_cross_fit_scores.py`, layer 2 is `fit_layered_gene_head.py`, and the commands are
`layer1-scores`, `layer1-verify`, `layer2-gate`, `layer2-fit` and `layer2-collect` of
`apps/pa/scripts/run_pa_gene_subset_heads.sh`.

**After Checkpoint 1 — a sixth C₁, elastic net at layer 2, two refits, and the joint group lasso (Phase 2).
Checkpoint 2 reached 2026-12-17: tables and hypotheses are with David, and nothing is queued.** David's
direction at Checkpoint 1: run the elastic net and the two refits, say what C₁ below 0.001 gives, then
continue to Phase 2. Mechanics: methods doc §14.9 (elastic net, refits) and §14.10 (the joint fit as built).

- **Runs (Codon).** Layer 1 at C₁ = 10⁻⁵: job 58672701 @ `7bd5c69`, 29m31s on 16 cores, peak 80.0 GiB;
  84,042 fits, none on the iteration cap, 4,545 genomes read (its `.manifest.json`). Layer 2: 17 arms, each
  over the six matrices, jobs 58689874–58689893 @ `9c0835b`; 4 s to 4 min an arm, except the 10 %-lasso
  elastic net over all genes at 21m55s; peak 7.0 GiB. `layer2-collect`: job 58696556 @ `9c0835b`, which
  rewrote `all_arms_layered_gene_head_table_ciprofloxacin.csv` (306 rows: 17 arms × 6 C₁ × 3 read-outs) and
  `all_arms_layered_gene_head_paired_bootstrap_ciprofloxacin.csv` (186 rows).
- **The eight arms of Checkpoint 1 were refitted with the rest, and all 120 of their rows are identical**
  (AUROC, validate AUROC, C₂ and genes kept; largest difference 0, compared in session against a copy of
  the earlier table).
- **Paths.** All 2,910 path points converged; no arm's chosen C₁ is at an end of the six-value grid, no
  chosen C₂ is at an end of its path, and no path was extended (the table's flag columns).
- ⚠ **A first submission of the 17 arms died in seconds** (jobs 58687836–58687853 @ `f357338`). Run with
  `python -m`, the layer-2 module is `__main__`, and joblib ships a function defined there to its workers
  by value; the optimality check added with the elastic net put scipy's `expit` on that function's path,
  and a worker cannot find it. Fixed in `9c0835b` (the module runs its importable copy; the layer-1 writer
  got the same guard). It fails on Linux only: the same command passed on the macOS laptop.

**What C₁ below 0.001 gives.** Holdout AUROC by layer-1 strength, each C₁ at its own best C₂; `*` marks
validate's choice (`all_arms_layered_gene_head_table_ciprofloxacin.csv`). The holdout took no part in any
choice:

| arm | C₁ = 10⁻⁵ | 10⁻⁴ | 10⁻³ | 0.01 | 0.1 | 1 |
|---|--:|--:|--:|--:|--:|--:|
| lasso, 14,007 genes | 0.8992 | 0.9127 | 0.9164* | 0.9145 | 0.8995 | 0.8817 |
| ridge, 14,007 genes | 0.8785 | 0.8879 | 0.8860* | 0.8809 | 0.8628 | 0.8304 |
| lasso, 100 genes | 0.8851 | 0.8854 | 0.8863 | 0.8860* | 0.8830 | 0.8747 |
| lasso, 2 genes | 0.8803 | 0.8829 | 0.8843 | 0.8865* | 0.8803 | 0.8695 |

- **The all-gene lasso's best C₁ is now bracketed on both sides.** Validate reads 0.9137, 0.9256, 0.9286,
  0.9285, 0.9193, 0.9023 in the same order: level between 0.001 and 0.01 (they differ by 0.0001) and
  falling on either side. The holdout has the same shape. On `test_thinned` the six values are 0.8747,
  0.8997, 0.9046, 0.9017, 0.8835, 0.8553, and on ST155 0.9384, 0.9527, 0.9530, 0.9513, 0.9267, 0.9244.
- **Genes kept by the all-gene lasso at each C₁'s best C₂:** 227, 81, 97, 60, 240, 146.

**Elastic net at layer 2** (Addendum B of the plan, run because ridge and lasso disagree at 14,007 genes). The
penalty is `share × lasso + (1 − share) × ridge`, at lasso shares 0.9, 0.5 and 0.1; skglm, the lasso's
solver. Each arm at the C₁ and C₂ validate chose (same table):

| input set | layer 2 | C₁ | C₂ | genes kept | validate | holdout | `test_thinned` | ST155 |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| all nodes (14,007) | ridge (of record) | 0.001 | 0.0069 | 14,007 | 0.9030 | 0.8860 | 0.8592 | 0.9381 |
| | elastic net, 10 % lasso | 0.01 | 0.0019 | 29 | 0.9217 | 0.9028 | 0.8873 | 0.9560 |
| | elastic net, 50 % lasso | 0.01 | 0.0096 | 18 | 0.9276 | 0.9086 | 0.8965 | 0.9569 |
| | elastic net, 90 % lasso | 0.001 | 0.0617 | 95 | 0.9286 | 0.9164 | 0.9045 | 0.9544 |
| | lasso (of record) | 0.001 | 0.0686 | 97 | 0.9286 | 0.9164 | 0.9046 | 0.9530 |
| `pool_top100` (100) | elastic net, 10 % lasso | 0.01 | 0.0192 | 56 | 0.9169 | 0.8861 | 0.8706 | 0.9462 |
| | elastic net, 50 % lasso | 0.01 | 0.0539 | 34 | 0.9184 | 0.8866 | 0.8722 | 0.9462 |
| | elastic net, 90 % lasso | 0.01 | 0.0970 | 33 | 0.9188 | 0.8861 | 0.8716 | 0.9465 |

Paired bootstrap, 2,000 resamples, 95 % interval (`all_arms_layered_gene_head_paired_bootstrap_ciprofloxacin.csv`):

| difference (all 14,007 genes) | holdout | `test_thinned` | ST155 |
|---|---|---|---|
| 90 % lasso − lasso | +0.0000 [−0.0003, +0.0003] | −0.0001 [−0.0005, +0.0003] | +0.0014 [0.0000, +0.0051] |
| 50 % lasso − lasso | −0.0078 [−0.0130, −0.0026] | −0.0081 [−0.0162, −0.0007] | +0.0039 [−0.0087, +0.0172] |
| 10 % lasso − lasso | −0.0136 [−0.0200, −0.0073] | −0.0174 [−0.0272, −0.0079] | +0.0031 [−0.0098, +0.0164] |
| 10 % lasso − ridge | +0.0168 [+0.0069, +0.0274] | +0.0281 [+0.0136, +0.0436] | +0.0179 [−0.0063, +0.0464] |

- **No mix beats the lasso, and every mix beats the ridge.** The 90 % mix is the lasso to the fourth place.
- **Part of the 50 % and 10 % shortfall is validate's choice of C₁.** Both chose C₁ = 0.01 on a validate
  margin of 0.0006 and 0.0008 over 0.001; at C₁ = 0.001 they read 0.9157 and 0.9111 on the holdout.
- **The mixes keep fewer genes at the chosen point, not more:** 18 at 50 % (all among the lasso's 97) and
  29 at 10 % (24 among the 97). The expectation that an elastic net keeps correlated genes together is
  not what validate's choice of strength produced here.
- **On the 100 genes the penalty makes no difference:** every mix is within 0.0006 of the lasso's 0.8860.

**Two refits that question the all-gene lasso** (the first two hypotheses offered at Checkpoint 1). Both
input sets were chosen from the genes the all-gene lasso keeps, by their annotation; that list is fitted on
train and its strengths chosen on validate, so the holdout took no part in choosing them.

| input set | layer 2 | C₁ | C₂ | genes kept | validate | holdout | `test_thinned` | ST155 |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| *gyrA*, *gyrB* (2; of record) | lasso | 0.01 | 1.078 | 2 | 0.8966 | 0.8865 | 0.8763 | 0.9325 |
| + *mexR*, *nalD*, *mexZ*, *qnrVC1* (6) | ridge | 0.001 | 2.169 | 6 | 0.9180 | 0.9130 | 0.9005 | 0.9576 |
| | lasso | 0.01 | 0.606 | 6 | 0.9180 | 0.9144 | 0.9031 | 0.9565 |
| all nodes without four (14,003) | lasso | 0.0001 | 0.1074 | 92 | 0.9222 | 0.9095 | 0.8943 | 0.9560 |
| all nodes (14,007; of record) | lasso | 0.001 | 0.0686 | 97 | 0.9286 | 0.9164 | 0.9046 | 0.9530 |

The four left out are nodes 5396 (*oprD*, PA0958), 12215 (*bla*OXA-4), 12578 (*msr(E)*) and 6262 (an IS6100
transposase).

| difference | holdout | `test_thinned` | ST155 |
|---|---|---|---|
| six-gene lasso − two-gene lasso | +0.0279 [+0.0180, +0.0383] | +0.0267 [+0.0129, +0.0414] | +0.0239 [−0.0003, +0.0537] |
| six-gene lasso − all-gene lasso | −0.0019 [−0.0095, +0.0055] | −0.0016 [−0.0127, +0.0093] | +0.0035 [−0.0217, +0.0288] |
| six-gene ridge − all-gene lasso | −0.0034 [−0.0112, +0.0037] | −0.0042 [−0.0146, +0.0062] | +0.0046 [−0.0199, +0.0288] |
| all without four − all-gene lasso | −0.0069 [−0.0139, −0.0007] | −0.0103 [−0.0205, −0.0007] | +0.0031 [−0.0114, +0.0184] |
| all without four − two-gene lasso | +0.0230 [+0.0118, +0.0348] | +0.0180 [+0.0027, +0.0338] | +0.0235 [−0.0056, +0.0538] |

- **Six genes read as the 97 do.** Adding the four efflux-regulator and *qnr* nodes to *gyrA* + *gyrB*
  gives +0.028 on the holdout and +0.027 on `test_thinned`, and the six-gene arm is within 0.002 of the
  all-gene lasso on both, with intervals that span zero. The six-gene lasso's weights at its chosen point:
  *gyrB* 0.93, *gyrA* 0.91, *qnrVC1* 0.75, *mexR* 0.60, *nalD* 0.28, *mexZ* 0.19
  (`lasso_gyra_gyrb_efflux_qnr_layered_gene_head_weights_ciprofloxacin.csv`).
- **The six-gene lasso over the six C₁ values:** holdout 0.8985, 0.9042, 0.9131, 0.9144*, 0.9038, 0.8857.
- **Leaving out the four other-class genes costs 0.007 on the holdout and 0.010 on `test_thinned`** (both
  intervals end just short of zero) and keeps +0.023 and +0.018 over two genes. Part of the cost is again
  the choice of C₁: validate chose 0.0001 by 0.0005, and at 0.001 the arm reads 0.9126 on the holdout.
- **The removal is not clean, which limits what this refit can say.** The refit keeps 92 genes, 42 of them
  among the 97. Its sixth-ranked gene is node 6001, absent from the full model, which BacAtlas also names
  *oprD* (product "OprD family porin", 676 train carriers); node 6645, a third node with that name, is in
  both models. Whether 6001 and 6645 are *oprD* alleles or other porins of the family has not been checked.
  *sul1* (node 6031), *bla*VIM-2 (8437) and node 7566 are also among its 50 new genes
  (`lasso_allgenes_without_other_class_layered_gene_head_weights_ciprofloxacin.csv`).

**A solver-free optimality check, new with these runs** (`optimality_violation` in the table: the largest
breach of the first-order conditions, as a fraction of the bound).

- At the chosen points it is at most 4.3 × 10⁻⁴ for 15 of the 17 arms. The three-gene lasso reads
  1.2 × 10⁻² and the six-gene ridge 3.6 × 10⁻³, both at weak layer-2 penalties; liblinear and `saga`
  agree with skglm on the three-gene lasso's weights to 2.0 × 10⁻⁴.
- **Away from the chosen points it flags fits the solver called converged.** 24 of the 102 (arm, C₁) cells
  exceed 10⁻³ and 6 exceed 10⁻². The largest are 1.5 (10 %-lasso elastic net on 100 genes, C₁ = 10⁻⁵,
  C₂ = 195) and 0.29 (six-gene lasso, C₁ = 1, C₂ = 166). All are at weak layer-2 penalties, where the
  bound is small beside the loss's gradient. Those cells of the by-C₁ tables are read-outs of fits this
  check does not certify. No chosen point is among them.
- Second-solver agreement at the chosen points: the lasso arms against liblinear within 3.4 × 10⁻⁴ in
  every weight, the small sets and the 100-gene elastic nets against `saga` within 2.7 × 10⁻⁵, and no
  gene kept by one solver only (`cross_check_*` columns). The all-gene elastic nets have no second solver.

**Phase 2 — the joint group lasso.** One fit of every gene's 960 weights together: mean logistic loss
`+ λ Σ_g ‖β_g‖₂`, intercept unpenalised, features standardised as layer 1's, so a gene is kept whole or
dropped whole. λ is chosen on validate by AUROC.

- **The block store.** `…/gene_subset_heads/joint_group_lasso/node_blocks_ciprofloxacin/`: every in-band
  node's vectors, float32, 14,828,592 train blocks (56.9 GB) and 12,969,037 others (49.8 GB), over the same
  14,007 nodes and 4,545 genomes as layer 1 (`manifest.json`). Job 58686946 @ `f357338`, 35m58s; its peak
  sat at its 64 GB request, so the driver now asks for 96 GB. **Gate passed** (`verification.json`): six
  nodes' layer-1 columns rebuilt from the blocks (1762, 3116, 2204, 5396, 6262, 12578; 2,421 down to 33
  train carriers) match the C₁ = 0.01 matrix within 4.7 × 10⁻⁷ in every genome's logit, with equal carrier
  counts and no genome holding a node twice.
- **Runs (one A100 each).** All 14,007 genes: job 58700259 @ `e68d3ef`, 4m11s in all; 24 s to load the
  train blocks, 19 path points fitted in 176 s. The 100 genes of `pool_top100`: job 58701349 @ `5f1862c`,
  25 path points in 42 s. `joint-collect`: job 58702100 @ `5f1862c`. Everything is in
  `…/gene_subset_heads/joint_group_lasso/`: per arm `<arm>_joint_group_lasso{,_path,_weights}_ciprofloxacin.csv`,
  `…_scores_…npz`, `…_coefficients_…npz`, `…_manifest.json`; and
  `all_arms_joint_group_lasso_{table,paired_bootstrap}_ciprofloxacin.csv`.
- **Gates.** (1) Every gene is zero at the top of both paths. (2) Every path point meets the optimality
  conditions of the whole problem, computed in float64 from the blocks over all genes: the largest breach
  is 9.8 × 10⁻⁴ of λ over the 19 all-gene points (1.4 × 10⁻⁴ at the chosen one) and 5.0 × 10⁻⁴ over the
  25 100-gene points (`…_path_…csv`). (3) Against skglm's dense group prox-Newton on the 100-gene set, at
  the path points of 2 and 5 genes: the same genes kept, weights within 0.06 % of the largest weight
  (1.4 × 10⁻⁷ against 2.2 × 10⁻⁴; 5.5 × 10⁻⁶ against 9.1 × 10⁻³), validate logits within 0.004, validate
  AUROC within 0.0001; skglm took 40 s and 61 s. At the chosen point (35 genes) skglm keeps the same 35, with weights within 1.3 × 10⁻⁵ of a largest weight of 0.020, validate logits within 0.0006 and validate AUROC 0.9076 from both; that one point took skglm 24 min (1,452 s). All three are in the `reference_*` columns of `joint_top100_joint_group_lasso_path_ciprofloxacin.csv` and the manifest's `reference_checks`.
- ⚠ **In float32 the fit stalls.** The first 100-gene run (job 58696516 @ `9c0835b`, cancelled) held the
  working matrix in float32: three path points in a row ran to the 100,000-iteration cap with the breach
  near 10⁻⁴ in absolute terms. In float64 the same three converged in 750 to 1,025 iterations. The fit is
  float64 from `e68d3ef`; the store stays float32.

Each joint arm at the λ validate chose, beside the two-layer arms on the same input set
(`all_arms_joint_group_lasso_table_ciprofloxacin.csv`; two-layer rows from the table above):

| input set | model | genes kept | validate | holdout | `test_thinned` | ST155 |
|---|---|--:|--:|--:|--:|--:|
| `pool_top100` (100) | **joint group lasso** (λ/λ_max 0.040) | 35 | 0.9076 | 0.8946 | 0.8780 | 0.9513 |
| | two-layer, lasso | 33 | 0.9189 | 0.8860 | 0.8715 | 0.9465 |
| | two-layer, ridge | 100 | 0.9117 | 0.8810 | 0.8639 | 0.9474 |
| all nodes (14,007) | **joint group lasso** (λ/λ_max 0.079) | 169 | 0.9150 | 0.9003 | 0.8757 | 0.9460 |
| | two-layer, lasso | 97 | 0.9286 | 0.9164 | 0.9046 | 0.9530 |
| | two-layer, ridge | 14,007 | 0.9030 | 0.8860 | 0.8592 | 0.9381 |

Paired bootstrap, 2,000 resamples, 95 % interval (`all_arms_joint_group_lasso_paired_bootstrap_ciprofloxacin.csv`):

| difference | holdout | `test_thinned` | ST155 |
|---|---|---|---|
| joint, all genes − two-layer lasso, all genes | −0.0161 [−0.0266, −0.0055] | −0.0290 [−0.0453, −0.0129] | −0.0070 [−0.0303, +0.0155] |
| joint, all genes − two-layer ridge, all genes | +0.0143 [+0.0043, +0.0250] | +0.0165 [+0.0014, +0.0323] | +0.0078 [−0.0110, +0.0305] |
| joint, all genes − two-gene lasso | +0.0138 [−0.0005, +0.0285] | −0.0007 [−0.0221, +0.0197] | +0.0134 [−0.0299, +0.0559] |
| joint, 100 genes − two-layer lasso, 100 genes | +0.0086 [+0.0011, +0.0163] | +0.0065 [−0.0053, +0.0188] | +0.0048 [−0.0206, +0.0299] |
| joint, 100 genes − two-layer lasso, all genes | −0.0217 [−0.0314, −0.0126] | −0.0267 [−0.0409, −0.0133] | −0.0017 [−0.0408, +0.0321] |

**What the joint tables show** (descriptive; none of it is a conclusion about mechanism):

1. **Over all genes the joint model is below the two-layer lasso on every read-out:** 0.016 on the holdout
   and 0.029 on `test_thinned`, intervals clear of zero; ST155 not resolved. It is above the two-layer
   ridge, and level with two genes on `test_thinned`.
2. **No λ on its path does better.** Along the all-gene path the holdout peaks at the chosen point (0.9003)
   and `test_thinned` one point earlier (0.8765, 93 genes); these columns are report only
   (`joint_allgenes_joint_group_lasso_path_ciprofloxacin.csv`).
3. **On the same 100 genes the joint model is a little above the two-layer lasso** on the holdout (+0.009,
   interval just clear of zero) although validate put it lower (0.9076 against 0.9189).
4. **The all-gene path ended on the working-set cap, not on validate's stopping rule.** The next λ needed
   more than 800 genes. By then validate had fallen at each of the seven points after its best, from
   0.9150 (169 genes) to 0.8856 (770 genes).
5. **The joint model keeps different genes** (`joint_allgenes_joint_group_lasso_weights_ciprofloxacin.csv`;
   rank is by the train standard deviation of the gene's contribution to the logit):
   - 169 genes, 16 of them among the two-layer lasso's 97. **Neither *gyrB* nor *parC* is kept**, nor
     *bla*OXA-4. Kept, with rank: *gyrA* 1, *oprD* (5396) 2, the IS6100 transposase 3, *sul1* 4, *mexR* 5,
     *mexZ* 6, *ampD* 13, *msr(E)* 15, *qnrVC1* 24, *nalD* 57.
   - *gyrA* holds 24 % of the summed contribution and the top ten 48 %.
   - **70 of the 169 are carried by under 5 % of train genomes and 44 by at least 95 %.** The two-layer
     lasso's 97 split 14 and 71; the 14,007 nodes split 4,645 and 5,119. 55 of the 169 have a PAO1 PA
     number, against 76 of the 97.
   - The 100-gene joint fit keeps 35 genes, 10 of them among the two-layer lasso's 33 on that set, and
     does not keep *parC* (`joint_top100_joint_group_lasso_weights_ciprofloxacin.csv`). `pool_top100`
     does not contain *gyrB*.

**Hypotheses offered to David at Checkpoint 2 — not conclusions, and none has been tested.** The first two
are about the estimator, not the biology:

- **One strength where the two-layer head has two.** λ sets both how many genes are kept and how hard each
  kept gene's 960 weights are shrunk. Validate chose very strong shrinkage inside each gene for the
  two-layer head (C₁ = 0.001). The joint model cannot shrink that hard inside a gene without dropping most
  genes. This was stated before the run (methods doc §14.10). A ridge term inside the blocks (a group
  elastic net) is the estimator that restores the second strength.
- **Presence may outweigh sequence under this penalty.** Each dimension is standardised on the zero-imputed
  matrix, so a rare gene's block is close to 960 copies of one presence/absence column, while a core
  gene's signal lies in a few allele directions. A penalty on the block norm could then admit a rare gene
  for its presence before a core gene for its sequence. The two-layer head gives every gene one logit on
  one scale. The count of rare genes kept, and *gyrB* and *parC* dropped, are consistent with this and do
  not show it. A group lasso on presence/absence alone would be one way to test it.
- **Most of the all-gene lasso's gain over two genes may sit in four named genes.** The six-gene arm reads
  as the 97-gene arm does. Whether the other 91 are interchangeable carriers of the same information, or
  add something the read-outs cannot resolve, is open.
- **The other-class genes carry a little ciprofloxacin information that the rest does not replace:** 0.007
  to 0.010, with the caution that the removal was not clean. The Checkpoint-1 hypothesis that this is
  co-acquisition or co-selection is untouched by the refit.

**Where this stretch departed from the plan, all inside the agreed estimators** (methods doc §14.9, §14.10):

- *The joint fit centres each dimension as well as scaling it.* The plan said scale only. With an
  unpenalised intercept the two give the same fit; centring is kept because the solver converges faster.
- *The joint solver uses working sets*, each solved by accelerated proximal gradient, not one proximal
  gradient over all 13.4 million weights. The optimum is the same and is checked at every point.
- *Its path stops early* (validate, the 800-gene working-set cap, or a time budget). The two-layer paths
  ran whole.
- *The all-gene joint fit was submitted when two of the three reference fits had agreed*, before the third
  had finished. The third has since agreed (Gates, above).
- *Elastic-net shares 0.9, 0.5 and 0.1, and the genes of the two refits, are my choices.*

**Code added:** `engine/segment_amr_lr/write_node_block_store.py` and `fit_joint_group_lasso.py` (shared
engine, new modules); `fit_layered_gene_head.py` gained the elastic net, `--exclude-nodes` and the optimality
check; `write_per_node_cross_fit_scores.py` had its cohort sweep factored into `sweep_train_band`, outputs
unchanged. Commands `layer2-elastic-net`, `layer2-refits`, `joint-blocks`, `joint-fit-small`, `joint-fit` and
`joint-collect` of `apps/pa/scripts/run_pa_gene_subset_heads.sh`.

**Run A of the gene-stability plan — the all-gene lasso's own order of entry** (methods doc §15; the
layer-2 lasso over all 14,007 genes on the C₁ = 0.001 matrix of record, at **40 C₂ values per factor of
ten** instead of 4, job 58892956 @ `b62115c`, 4m44s, 241 path points; `gene_stability/`
`lasso_allgenes_fine_layered_gene_head_{entry_order,path,weights,}_ciprofloxacin.csv` and its manifest).
Nothing new was fitted at layer 1.

- **The finer grid chooses 48 genes where the grid of record chose 97, and reads the same.** Validate
  0.9294 against 0.9286, holdout **0.9152** against 0.9164, `test_thinned` **0.9037** against 0.9046,
  ST155 **0.9567** against 0.9530 (AUPRC 0.9544 / 0.9457 / 0.9722; balanced accuracy 0.863 / 0.857 /
  0.893). The 97 were never 97 genes' worth of signal: they are what the coarse grid's next step
  admitted at once. liblinear agrees at the chosen point — same 48 genes, 0 kept by one solver only,
  largest weight difference 4.7 × 10⁻⁵, validate equal to seven places.
- **The first ten to enter, in order** (`…_entry_order_ciprofloxacin.csv`; names joined in session from
  `results/IG_attribution/psa/annotation/`): *gyrA* (1762, PA3168) · *oprD* (5396, PA0958) · *gyrB*
  (3116, PA0004) · *mexZ* (5315, PA2020) · an IS6100 transposase (6262) · *mexR* (3578, PA0424) · *parC*
  (2204, PA4964) · *sdhA* (490, PA1583) · *msr(E)* (12578) · *nalD* (5234, PA3574). **Seven of the first
  ten are established fluoroquinolone mechanisms** — the three targets at ranks 1, 3 and 7, the porin at
  2, the efflux regulators at 4, 6 and 10 — one is a mobile-element marker, one a macrolide gene, and
  *sdhA* has no account. *ampD* is 12th, *bla*OXA-4 25th.
- **From rank 11 the list turns to core housekeeping:** *caiA*, *mnmG*, *polA*, *czcD*, *potE*, *rimP*,
  *purE*, *gltA*, *modA*, *znuA*, *dapD*, *ftsA*, a cytochrome oxidase subunit. Lineage correlates are
  the obvious reading and are what Run B is built to test; it is a reading, not a finding.
- **AUROC against genes admitted** (validate / holdout): 1 → 0.8654 / 0.8457 · 2 → 0.8836 / 0.8623 ·
  3 → 0.8974 / 0.8795 · 5 → 0.9051 / 0.8903 · 6 → 0.9158 / 0.9035 · 8 → 0.9214 / 0.9078 · 12 → 0.9244 /
  0.9115 · 21 → 0.9264 / 0.9133 · 48 (chosen) → 0.9294 / 0.9152. **Six genes reach 0.9035 on the
  holdout**, which is what the six-gene refit of record read (0.9144) without being told the genes.
- **1,236 genes enter somewhere on the path and 292 of them leave again.** That is the lasso swapping
  correlated genes, measured rather than argued, and it is why a single fit's membership cannot be read
  gene by gene.

**Runs B and C of the gene-stability plan — the gene list does not survive resampling, but the model
does** (methods doc §15; jobs 58889209 and 58889745–58889763 @ `b62115c` for layer 1, 58905890 and
58911115–58911124 @ `5b2f4f2` for layer 2; outputs in `gene_stability/`).

**Run C — layer 1 again with its cross-fit folds grouped by `st_key`**, so no train genome is scored by
a head that saw another member of its lineage; everything else is the run of record (31m17s, 741 fold
groups, 14,007 nodes, 0 of 84,042 fits on the iteration cap). Gated against the matrix of record: the
same nodes and genomes in the same order, the **scored rows bit-identical** (the full-fit head is
unchanged either way), and **58 % of train rows moved by more than 0.01** (median 0.013).

- **Grouping the folds costs nothing in prediction:** 46 genes, validate 0.9230, holdout **0.9139**
  against 0.9152, `test_thinned` **0.9071** against 0.9037, ST155 **0.9532** against 0.9567.
- **It changes the list, from rank 8 down.** The first seven are the same genes in nearly the same
  order; only 10 of the first 20 are shared with Run A. *sdhA*, 8th on random folds, leaves the first
  twenty entirely; *sul1* enters 8th; *mexR* falls from 6th to 12th. One fit each, so this is
  suggestive, not a measurement — which is what Run B is for.

**Run B — ten resamples, each keeping or dropping whole lineages.** 741 units (598 typed STs plus each
of 143 untyped genomes), each kept with probability ½: fit sets of 1,017–1,386 genomes, 38–67 %
resistant, every held-out side holding both classes. Each resample had **its own layer 1** on its own
draw with ST-grouped folds (27–34 min each, 0 iteration caps), then its own layer-2 lasso at the fine
path density. The prevalence band was measured over all of train throughout, so every resample was
offered the same 14,007 genes and one denominator serves them all.

- **The model generalises to lineages it has never seen.** Mean over the ten, on each resample's own
  dropped lineages: **0.8893** (0.8497–0.9065), against holdout 0.9016, `test_thinned` 0.8886 and
  ST155 0.9530 — each fitted on about half the genomes of the model of record. So the head is not a
  lineage classifier dressed up, which was the standing worry about thousands of weak scores.
- **The gene list is a different matter. Of the 97 genes the single fit kept, 18 never entered any
  resample's path at all, and 6 entered all ten.** 55 different genes reach some resample's first ten
  and 377 reach some first fifty, but only **8 reach the first thirty in 5 or more of the 10**:

  | gene | node | entered | first 10 | first 30 | median rank | rank in the single fit |
  |---|--:|--:|--:|--:|--:|--:|
  | *gyrA* | 1762 | 10/10 | 1.0 | **1.0** | 1 | 1 |
  | *oprD* | 5396 | 10/10 | 1.0 | **1.0** | 2 | 2 |
  | *mexZ* | 5315 | 10/10 | 0.9 | **1.0** | 4 | 8 |
  | IS6100 transposase | 6262 | 10/10 | 0.8 | **1.0** | 5.5 | 5 |
  | *gyrB* | 3116 | 10/10 | 0.5 | **1.0** | 10.5 | 3 |
  | *mexR* | 3578 | 10/10 | 0.2 | 0.5 | 37 | 4 |
  | *yhbS* | 6014 | 5/10 | 0.5 | 0.5 | 6 | 72 |
  | *gltA* | 269 | 5/10 | 0.0 | 0.5 | 14 | 360 (dropped) |

- **Five genes are chosen every time: *gyrA*, *oprD*, *gyrB*, *mexZ* and the IS6100 transposase.**
- **Genes the single fit ranked high that do not survive:** *mnmG* (rank 7) and *sdhA* (rank 29)
  **entered no resample's path at all**; *polA* (11) entered 2 of 10 at a median rank of 113; *ndk*
  (12) entered 1 of 10 at 798; *nalD* (6) entered 5 of 10 at 60 and never reached a first thirty;
  *ampD* (15) 5 of 10 at 75; *msr(E)* (9) 7 of 10 at 67. *parC* (13) entered only **5 of 10**, though
  at a median rank of 10 when it did.
- **The limitation David set out holds and should be read with the table:** a gene carried by few
  lineages is penalised by this design, because its lineages are absent from about half the draws.
  *qnrVC1* (6/10, median 17.5), *bla*OXA-4 (3/10) and *bla*VIM-2 (4/10) are the genes this most
  affects. The experiment asks which genes act across PsA, not which act within one lineage.

**David's direction at Checkpoint 2 (2026-12-18).**

- **Layer 2 is a lasso.** No elastic-net mix beat it, and the mixes approach it only as their lasso share
  approaches one. The elastic net is closed.
- **The joint group lasso is parked**, to be reconsidered later if at all: the two-layer head is the easier
  model to read and to work with, and the single joint fit read lower. A ridge term inside its blocks and a
  presence/absence group lasso are not being run.
- **The six-gene refit is a sufficiency check, not a way to screen genes** (David). Two limits on it, both
  mine: it left out *parC*, although *parC* is an ARDaP gene, ranks 13 of the lasso's 97 and is kept at
  every C₁ from 0.0001 to 0.1 (the reason was the three-gene arm, which gained nothing from it); and no
  refit left out any one of the six, so the run does not say that all six are needed.

**Two reads made for the next design** (2026-12-18, both from existing artifacts, no new fit):

- **The all-gene lasso's own path at C₁ = 0.001**
  (`lasso_allgenes_layered_gene_head_path_ciprofloxacin.csv`), as genes kept → validate / holdout /
  `test_thinned`: 1 → 0.8654 / 0.8457 / 0.8309; 2 → 0.8845 / 0.8638 / 0.8491; 5 → 0.9051 / 0.8903 / 0.8777;
  6 → 0.9200 / 0.9071 / 0.8966; 21 → 0.9264 / 0.9133 / 0.9019; 97 (chosen) → 0.9286 / 0.9164 / 0.9046;
  293 → 0.9242 / 0.9136 / 0.8981. The path has 4 strengths per factor of ten, so it jumps from 6 to 21 to
  97 genes; which genes sit at the 6- and 21-gene points has not been read.
- **Sequence types among the k6 train genomes** (`splits/ciprofloxacin_split.csv`, column `st_key`, md5
  `648b8ce6…`): 2,429 genomes, 60.9 % resistant, in 598 typed STs plus 143 untyped genomes. 403 STs hold one
  genome; 40 hold at least 10 (1,395 genomes) and 8 hold at least 50 (720 genomes); the largest is ST235
  with 183. Of the 40 STs with at least 10 genomes, 39 hold both resistant and susceptible genomes and one
  is all resistant. A half of train drawn by keeping each ST whole with probability one half (each untyped
  genome its own unit, 741 units) holds 1,214 genomes with a standard deviation of 154.

**The stability table is ordered by summed rank, and six genes separate from the rest**
(`collect_gene_stability` @ `b5f9cd2`, rerun on the ten existing resamples, login node, seconds;
`gene_stability/gene_selection_frequency_ciprofloxacin.csv`). The table had been ordered by how often a
gene reached the first ten, which cannot order genes: one 11th in every resample scores zero there. Two
summed ranks now do it, both smallest-is-best. `sum_of_ranks` adds each resample's rank and gives a
resample a gene never entered that resample's last rank plus one (`absent_rank_per_resample` in the
manifest, 1,195–1,296 over the ten). `sum_of_capped_ranks` counts any rank past 50 as 50, a missed
resample included, so it asks only how near the front a gene gets.

| place | node | gene | summed rank | capped | entered | in first 10 | median rank | single fit |
|--:|--:|---|--:|--:|--:|--:|--:|--:|
| 1 | 1762 | *gyrA* | 10 | 10 | 10/10 | 10 | 1 | 1 |
| 2 | 5396 | *oprD* | 29 | 29 | 10/10 | 10 | 2 | 2 |
| 3 | 5315 | *mexZ* | 50 | 50 | 10/10 | 9 | 4 | 8 |
| 4 | 6262 | IS6100 transposase | 66 | 66 | 10/10 | 8 | 5.5 | 5 |
| 5 | 3116 | *gyrB* | 122 | 122 | 10/10 | 5 | 10.5 | 3 |
| 6 | 3578 | *mexR* | 463 | 331 | 10/10 | 2 | 37 | 4 |
| 7 | 7667 | hypothetical | 2,495 | 487 | 9/10 | 0 | 124 | 38 |
| 8 | 1461 | *rimO* | 2,572 | 455 | 8/10 | 0 | 102 | 1,526 (dropped) |
| 14 | 269 | *gltA* | 3,408 | 321 | 5/10 | 0 | 14 | 360 (dropped) |
| 15 | 2204 | *parC* | 3,432 | 334 | 5/10 | 3 | 10 | 13 |
| 18 | 6014 | *yhbS* | 3,733 | 282 | 5/10 | 5 | 6 | 72 |

- **The order answers both of David's objections to the old table.** *gltA*, which reached no resample's
  first ten, moves from 8th to 14th. *gyrB* was not being pushed down by the resampling — it enters all
  ten and places 5th; it placed low only on the first-ten frequency, where it scores 0.5.
- **A cliff after six genes:** 463 → 2,495, a factor of five, and no other gap in the table is close.
  The first five are the same five under either summed rank, and *mexR* is sixth under both. **Past six
  the two orderings share almost nothing**, which is the honest reading of how far the list goes.
- **Where they disagree, read it as the cap's doing.** A gene that entered one resample at rank 6 and
  missed nine scores 456 capped and about 1,100 uncapped. The uncapped sum rewards entering every path;
  the capped sum rewards entering near the front when it enters. Neither is the answer alone.

**What demotes a gene is lineage-concentration, not a rare determinant** (read in session from
`ardap/db_8f113a9/ardap_hit_tags.parquet` and the ten `fit_ids_r*.txt`; no new fit). David asked whether
the resampling penalises *gyrB* for resting on an uncommon mutation. The determinant counts in k6 train
(2,429 genomes, 741 lineage units) are:

| ARDaP CIP gene | carriers | % of train | lineage units | largest unit | top 3 units |
|---|--:|--:|--:|--:|--:|
| *gyrA* | 1,073 | 44.2 % | 212 | 163 (15.2 %) | 29.6 % |
| *parC* | 702 | 28.9 % | 86 | 139 (19.8 %) | 40.6 % |
| *parE* | 72 | 3.0 % | 25 | — | — |
| *gyrB* | 70 | 2.9 % | 35 | 11 (15.7 %) | 30.0 % |
| *mexR* | 30 | 1.2 % | 10 | 14 (46.7 %) | 76.7 % |
| *mexZ* | **no CIP call in ARDaP** | | | | |

- **David is right that the *gyrB* determinant is uncommon** — 2.9 % of train, against 44.2 % for *gyrA*
  — even though the *gene* is core (2,417 of 2,429 genomes carry it). A half-draw leaves 20–42 carriers.
- **It is none the less not what suffers.** Across the ten resamples *gyrB*'s entry rank runs 4–28 and
  tracks how many carriers the draw kept, mildly and in the expected direction (Spearman −0.36, n = 10).
- ***parC* is what the resampling demotes, and not for rarity.** Every draw keeps 183–534 *parC*
  carriers, yet it enters only 5 of 10, at ranks 2, 3, 10, 19 and 55, with no relation to carriers kept
  (Spearman +0.20). Its 702 carriers sit in 86 units against *gyrA*'s 212, and *parC* calls travel with
  *gyrA* calls. This reads as the lasso substituting one for the other — the correlated-gene
  arbitrariness the resampling was built to expose.
- ***mexR* is the clearest case of the limitation David set.** 77 % of its carriers are in three lineage
  units, its ranks run 8–143, and they bear no relation to carriers kept (Spearman +0.24).
- ***mexZ* ranks third with no ARDaP ciprofloxacin call at all**, and the IS6100 transposase fourth.
  Those two are what the model has that the catalogue does not. **Co-resistance is the first thing to rule
  out for the transposase, but it is not the only reading** — see the mobile-element decision below.
- ⚠ n = 10 resamples. These Spearman values are descriptive; none is a test.

**In flight — the fine two-layer lasso for the nine other PsA drugs** (`fine-chain` @ `cc9e24b`, jobs
58938824–58938861, CPU only). Per drug: layer 1 at C₁ ∈ {0.0001, 0.001, 0.01} (three jobs, 160 G, 16
cores, 2 h) then the all-gene lasso at 40 C₂ per decade behind them (48 G, 4 cores, 2 h), with C₁ and C₂
chosen together on validate and liblinear cross-checking the chosen point. Order of submission, David's
priority: ceftazidime, meropenem, tobramycin, then amikacin, aztreonam, cefepime, imipenem, levofloxacin,
piperacillin-tazobactam. Outputs land in `layered_gene_head/` as `lasso_allgenes_fine_*_<drug>.*`;
ciprofloxacin's equivalent is Run A in `gene_stability/`, run before this stage existed. Cohort sizes read
through `load_splits`: train 1,403–2,627, holdout 789–1,507, `test_thinned` 435–807, `holdout_st` 99–207;
train resistance 25.6 % (amikacin) to 62.1 % (imipenem). The C₁ grid brackets the 0.001 ciprofloxacin
chose from six values; a drug that chooses an end of it needs the grid extended, per the plan's guard.

**The other PsA drugs recover their own mechanisms, and the regulator rather than the pump**
(`lasso_allgenes_fine_layered_gene_head_weights_<drug>.csv` in `layered_gene_head/`; names joined in
session from `results/IG_attribution/psa/annotation/`, expectations checked against
`ardap/db_8f113a9/ardap_hit_tags.parquet` restricted to each drug's own k6 train split).

- **Ceftazidime** (C₁ = 0.01, 199 genes, holdout 0.8826). ⚠ **Provisional, corrected 2026-12-18:** this
  was first recorded as final on the ground that C₁ = 0.01 was interior. It is not — ceftazidime's grid was
  only {0.0001, 0.001, 0.01}, so 0.01 is its **top** end, and the plan's guard requires the grid extended
  upward. Layer 1 at 0.1 and 1 is in flight. Its top four are
  ***ampD* (PA4522), *dacB* (PA3047), *bla*VIM-2 and *ampR* (PA4109)** — the whole AmpC-derepression
  pathway, in order, with a metallo-β-lactamase among them; *bla*IMP-45 is 6th. **It zeroes *ampC* itself**
  (PA4110, solo AUROC 0.584) and keeps its three regulators.
- **Meropenem and tobramycin are provisional** — both chose C₁ at the bottom of the first grid and are
  being refitted (§ in flight). Meropenem's current fit puts ***oprD* first at OR 2.95 per sd**, then
  *bla*VIM-2, *nalD*, *mexR*, *bla*KPC-2, with *bla*NDM-1 14th and *ftsI* (PBP3, the drug's target) 10th.
  Tobramycin's keeps *fusA1* 4th and *aac(6')-Ib* 8th but puts **gyrA first**, and all but excludes
  *mexZ* (rank 103 of 105, weight +0.004) with *mexX* and *mexY* zeroed — the clearest miss of the three.
- **The model prefers regulators to structural genes, consistently.** Meropenem keeps *nalD* and *mexR*
  and zeroes *mexA* and *mexB*; ceftazidime keeps *ampD*, *ampR* and *dacB* and zeroes *ampC*. ARDaP lists
  the structural genes. The reading that fits: a pump or a β-lactamase is near-invariant in sequence, so
  its embedding carries nothing, while the repressor's loss-of-function variation is exactly what an ESM
  embedding sees.
- **One result discriminates between a drug-specific model and a generic MDR axis.** *mexR* and *nalD* are
  3rd and 4th for meropenem and **both zeroed for ceftazidime** — MexAB-OprM effluxes the carbapenem and
  matters far less for the cephalosporin. A model reading only an MDR axis could not do that.
- **And one shows the co-resistance question plainly.** *bla*VIM-2 is in all three drugs' top six, *gyrA*
  is 1st for tobramycin and 7th for ceftazidime, and *intI1* (class 1 integron integrase) is 9th for
  ceftazidime. Nothing in the fit distinguishes a cassette or clone marker from a mechanism — which is the
  case for the parked inference work. **It does not license calling them markers**: see the decision below.
- ⚠ *fusA1* repeats the *gyrB* pattern in another drug: weight **+1.951**, the largest in any of the three
  fits, on a spread of 0.196, the smallest. Little variation, and where it varies it decides.

**Three arms that differ only in what fills a gene's slot** (David, 2026-12-18; built at `ccaf791`).
The two-layer gene head, unchanged in every other respect, with each gene's 960 ESM-C columns replaced by
the frozen contextualised Bacformer store's 960 (`bacformer_frozen_with_pseudogenes`), or by both laid end
to end at 1,920 columns. One driver knob (`PA_EMBEDDING_VARIANT` ∈ `esm`, `bacformer`, `esm_bacformer`)
sets the store, the dirs and the output directory together, so a Bacformer run cannot overwrite the ESM
matrices of record; `esm` resolves byte-identically to every existing path.

- **The two stores are interchangeable by construction.** Both hold 9,044 PsA genomes, cover every genome
  of the ciprofloxacin (4,545) and meropenem (5,000) cohorts, index the same flat protein order and are
  960 columns wide; 25 random genomes agreed on row count exactly. **The prevalence sweep reads only the
  Nuna assignment table, never a `.pt`**, so all three arms screen exactly the same nodes — the comparison
  is the embedding and nothing else.
- **Normalisation is already in the estimator, and was before this arm existed.** Layer 1 fits a
  `StandardScaler` on each training fold and applies it, so every column of every store is centred and
  scaled on train before the ridge sees it. The raw scales differ by a factor of about 22 (one genome's
  ESM rows have sd 0.025, its Bacformer rows 0.56), and that difference is removed per column. For the
  concatenated arm this also means the two blocks arrive on a common per-column footing with no extra
  step. **Whitening is a different thing and is not done** — the columns are scaled, not decorrelated.

**The gate: three known genes, one scan each** (jobs 59066582–59066584, 1–3 min, 3 nodes, C₁ = 0.001,
`…/layered_gene_head*/per_node_cross_fit_logits_ciprofloxacin_c0.001_gate3.npz`). Holdout AUROC of each
gene's own head, one gene at a time:

| gene | split | ESM | Bacformer | ESM+Bacformer |
|---|---|--:|--:|--:|
| *gyrA* | holdout | 0.8457 | 0.8512 | 0.8581 |
| *gyrA* | `test_thinned` | 0.8309 | 0.8268 | 0.8361 |
| *gyrA* | ST155 | 0.9100 | 0.9104 | 0.9076 |
| *gyrB* | holdout | **0.5713** | **0.7231** | **0.7457** |
| *gyrB* | `test_thinned` | 0.5830 | 0.6914 | 0.7242 |
| *gyrB* | ST155 | 0.5228 | 0.5244 | 0.5311 |
| *parC* | holdout | 0.7585 | 0.7779 | 0.7839 |
| *parC* | `test_thinned` | 0.7276 | 0.7556 | 0.7632 |
| *parC* | ST155 | 0.6800 | **0.6257** | 0.6529 |

- **Pipeline verified:** the ESM arm reproduces the solo heads of record — *gyrB* 0.5713 exactly, *gyrA*
  0.8457 against the recorded 0.8452, inside the documented BLAS tolerance. All three arms read 4,545
  genomes and the manifest records widths 960, 960 and 1,920.
- **The result, stated and not interpreted: Bacformer's *gyrB* head is 0.15 above ESM's** (0.7231 vs
  0.5713), and the concatenation is higher again (0.7457). *gyrA* and *parC* move by 0.006–0.019.
- ⚠ **Bacformer's vectors are contextual**, so a *gyrB* slot is not *gyrB* alone: it carries the
  neighbourhood Bacformer attended over. A gain there cannot be attributed to the gene without a test
  that separates the two.
- **Hypotheses, none decided.** (1) Context disambiguates *gyrB*'s variants, which ESM alone cannot
  resolve — the reading that would make Bacformer the better slot. (2) The gain is between-lineage
  information reaching the slot from its neighbours, which would make it the dilution problem in a new
  place. **Two numbers bear on this and point the second way**: within ST155 Bacformer adds nothing to
  *gyrB* (0.5244 vs 0.5228) and is **worse** than ESM for *parC* (0.6257 vs 0.6800) — within one lineage
  there is no between-lineage variance to borrow. ⚠ n = 123 for ST155, and *gyrB* may be near-invariant
  within a clone, so neither number is a test.

**The Bacformer slot, all-gene lasso, ciprofloxacin and meropenem** (jobs 59067995–59068006 @ `ccaf791`;
`…/layered_gene_head_bacformer/lasso_allgenes_fine_layered_gene_head_<drug>.csv`, the `c1_chosen` rows).
Every slot holds that gene's frozen **contextualised** Bacformer vector instead of its ESM-C vector; the
model, the cohort, the split table and the read-outs are otherwise identical.

| drug | arm | C₁ | genes | validate | holdout | `test_thinned` | ST holdout |
|---|---|--:|--:|--:|--:|--:|--:|
| ciprofloxacin | ESM | 0.001 | 97 | 0.9286 | **0.9164** | 0.9046 | 0.9530 |
| ciprofloxacin | Bacformer | 0.001 | 118 | 0.9026 | **0.8960** | 0.8788 | 0.9429 |
| meropenem | ESM | 0.0001 | 124 | 0.8805 | **0.9022** | 0.8721 | 0.8093 |
| meropenem | Bacformer | 0.0001 | 165 | 0.8795 | **0.9001** | 0.8653 | 0.8611 |

- **Both chose an interior C₁** of {10⁻⁶ … 10⁻²}, so the plan's grid guard does not fire. Every chosen
  point converged, none sits at an end of its C₂ path, and the optimality violation is ≤ 3.2 × 10⁻⁴.
- ⚠ **The ciprofloxacin comparison is not like for like on path density.** The ESM number of record comes
  from the coarse path (`lasso_allgenes_…`, 150 rows = 25 C₂ values per C₁); the Bacformer arm ran the fine
  path (1,205 rows = 241 per C₁). A denser path can only improve the C₂ chosen on validate, so the
  asymmetry favours Bacformer and it still lost by 0.0204. **Meropenem is like for like** — both fine.
- **Both arms keep more genes under Bacformer** (118 vs 97, 165 vs 124) **and mostly different ones**:
  ciprofloxacin keeps 17 nodes in common, 101 Bacformer-only and 80 ESM-only; meropenem 38 in common,
  127 and 86.
- **The top of the list is the same mechanism set.** Ciprofloxacin, Bacformer: *gyrA* 1, *oprD* 2, *mexZ* 3,
  IS6100 transposase 4, *parC* 5, *mexR* 10, *nalD* 16. Meropenem, Bacformer: *oprD* 1, *bla*VIM-2 2,
  *nalD* 3, *mexR* 4 — the same first four as ESM, in the same order.
- ***gyrB* is dropped by the Bacformer arm for ciprofloxacin**, though its own head is far stronger there
  (out-of-fold train solo 0.6917 against ESM's 0.5544, and holdout 0.7231 against 0.5713 in the gate). ESM
  keeps it 3rd. The arm keeps PA0007, three genes away, at 100th instead.

**Measured: the Bacformer slot's advantage is mostly global, with a local lift on top**
(`apps/pa/slot_gain_by_locus_distance.py`). PAO1 locus tags run along the chromosome, so
|PA number difference| is a distance in genes. Signal loci are the **ESM arm's own top-20 kept genes** —
no external catalogue. For every node carrying a PA number, the gain is its Bacformer out-of-fold train
solo AUROC minus its ESM one:

| distance to nearest signal locus | nodes (CIP) | mean gain | nodes (MEM) | mean gain |
|---|--:|--:|--:|--:|
| the gene itself | 13 | +0.077 | 8 | +0.052 |
| 1–2 genes away | 52 | **+0.161** | 32 | **+0.114** |
| 3–5 | 71 | +0.141 | 46 | +0.107 |
| 6–20 | 358 | +0.118 | 238 | +0.080 |
| more than 20 | 5,045 | +0.116 | 5,217 | +0.079 |

- **The global term is the larger one.** A node more than 20 genes from any signal locus still gains
  +0.116 (ciprofloxacin); **91.8 % of those 5,045 nodes gain more than 0.05**. Every Bacformer slot is
  carrying something the ESM slot does not, genome-wide.
- **The local term is real and sits where it was predicted.** Immediate neighbours gain about +0.045 above
  that floor, and the genes the Bacformer arm newly keeps near a signal locus are its flanks:
  PA3169 next to *gyrA* PA3168 (solo 0.8079 against ESM's 0.5472, +0.261, kept 8th), PA0957 and PA0955 next
  to *oprD* PA0958 (+0.225, +0.194), PA0423 next to *mexR* PA0424 (+0.212), PA4963 next to *parC* PA4964
  (+0.236), PA2021 next to *mexZ* PA2020 (+0.187). For meropenem the only such gene is *mexA* PA0425,
  next to *mexR*, kept 150th.
- **Hypotheses, none decided.** (1) The global lift is lineage: a contextual vector summarises the genome,
  every slot inherits it, and a near-chance gene becomes a lineage proxy — which would explain more genes
  kept and a lower holdout. (2) The global lift is genuine genomic context that the lasso cannot exploit
  because it is shared across slots. (3) Dropping *gyrB* is substitution: its neighbours now carry the same
  information, so the lasso may take any of them. **What bears on (1):** within ST155 the ciprofloxacin
  Bacformer arm is *below* ESM (0.9429 against 0.9530), but on meropenem's 207-genome ST holdout it is
  **above** (0.8611 against 0.8093). Mixed, and neither is a test.
- ⚠ **No number here was independently recomputed**; the verifier subagent was stopped by the model
  provider's safeguards earlier in this work and has not been retried.

**Measured: what layer 2 is given, slot by slot** (`apps/pa/slot_logit_coupling.py`, ciprofloxacin
layer-1 matrices at C₁ = 0.001, 2,429 train genomes, 599 lineage units, 5,449 node pairs one PAO1 locus
apart). Layer 2 sees one number per gene and can only separate genes whose numbers differ, so two
properties of a slot decide what it can do — how alike the genes look, and how much of that is lineage:

| slot | lineage R² median | mean | p90 | \|r\| adjacent pair | \|r\| random pair | local term |
|---|--:|--:|--:|--:|--:|--:|
| ESM | 0.4383 | 0.4781 | 0.8453 | 0.1273 | **0.0802** | +0.0471 |
| Bacformer | 0.4971 | 0.4465 | 0.6633 | 0.8302 | **0.6523** | +0.1779 |
| ESM+Bacformer | 0.4873 | 0.4533 | 0.7007 | 0.7597 | **0.6027** | +0.1570 |

- **The coupling is overwhelmingly global, not a neighbour effect.** Two Bacformer genes drawn at random
  correlate at 0.6523 against ESM's 0.0802 — an eightfold rise in how alike *any* two genes look.
  Neighbours add 0.178 on top of that, against ESM's 0.047, so the local term is real and nearly four
  times larger, but it is the smaller half of the story.
- **This is a selection problem, not a discrimination problem.** Every individual Bacformer head is as
  good or better (the gate: *gyrA* 0.8512, *gyrB* 0.7231). A lasso over near-collinear columns keeps more
  genes and chooses among them arbitrarily, which is what the arm does: 118 genes against 97, 17 in common.
- **The lineage reading is only partly supported.** Bacformer's median share is higher (+0.0588), but its
  **mean is lower** (0.4465 against 0.4781) and its **p90 much lower** (0.6633 against 0.8453). Bacformer
  spreads a similar amount of lineage over every slot; ESM concentrates far more of it in a minority of
  slots — which fits zero imputation, where an accessory gene's logit is close to presence/absence and
  presence/absence is strongly lineage-structured. ⚠ `st_key` is the unit here, so this measures between-ST
  variance, not phylogeny.
- ⚠ The random-pair control is drawn from the same nodes that form the adjacent pairs, so the two terms
  share a pool; it is a median over one draw of 5,449 pairs at seed 0, and no interval was computed.

**A prediction, recorded before the concatenated arm's lasso returned.** Its layer-1 logits already sit
much closer to Bacformer than to ESM (random pair 0.6027 against 0.6523 and 0.0802), so layer 2 is handed
nearly the same near-collinear design as the Bacformer arm rather than ESM's clean one. **David's
hypothesis (2026-12-18)** is that the concatenation gives each head both the homology detail and the
context and so beats ESM alone by 1–2 points, with the ridge inside each head favouring the ESM half.
The coupling measurement points the other way on the second clause: if the ridge suppressed the Bacformer
half, the concatenated logits would look like ESM's, and they do not. ⚠ This is an argument from what the
logits do, not a reading of the weights — the layer-1 heads are not saved, so the direct test (‖w‖ over
the 960 ESM columns against the 960 Bacformer columns, for a handful of genes) needs a small job and has
not been run.

**The concatenated ESM+Bacformer slot, all-gene lasso** (jobs 59068007–59068018 @ `ccaf791`;
`…/layered_gene_head_esm_bacformer/lasso_allgenes_fine_layered_gene_head_<drug>.csv`, the `c1_chosen`
rows). Every slot holds that gene's ESM-C vector and its frozen contextualised Bacformer vector, 1,920
columns, standardised column by column inside layer 1 as every arm already is.

| drug | slot | C₁ | genes | validate | holdout | `test_thinned` | ST holdout |
|---|---|--:|--:|--:|--:|--:|--:|
| ciprofloxacin | ESM | 0.001 | 97 | 0.9286 | **0.9164** | 0.9046 | 0.9530 |
| ciprofloxacin | Bacformer | 0.001 | 118 | 0.9026 | 0.8960 | 0.8788 | 0.9429 |
| ciprofloxacin | ESM+Bacformer | 0.0001 | **74** | 0.9236 | 0.9119 | 0.8985 | **0.9555** |
| meropenem | ESM | 0.0001 | 124 | 0.8805 | 0.9022 | 0.8721 | 0.8093 |
| meropenem | Bacformer | 0.0001 | 165 | 0.8795 | 0.9001 | 0.8653 | **0.8611** |
| meropenem | ESM+Bacformer | 0.0001 | 129 | 0.8816 | **0.9043** | 0.8720 | 0.8400 |

- **The concatenation is ESM's equal, not its better.** Ciprofloxacin −0.0045 on holdout, meropenem
  +0.0021: both inside the spread we have been treating as noise, and neither is the 1–2 points David's
  hypothesis (2026-12-18) looked for. All three arms chose an interior C₁; every chosen point converged,
  none at a path end, optimality violation ≤ 3.2 × 10⁻⁴.
- **It is the sparsest arm for ciprofloxacin — 74 genes against ESM's 97 and Bacformer's 118 — with the
  same mechanism set at the top**: *gyrA* 1, *oprD* 2, ***gyrB* 3**, IS6100 transposase 4, *mexR* 6,
  *mexZ* 7, *nalD* 8. **It recovers *gyrB*, which the Bacformer arm drops**, at the rank ESM gives it.
  For meropenem its first four are ESM's first four, in order.
- **On the held-out-ST read-out every contextual arm is at or above ESM, in both drugs**: ciprofloxacin
  0.9555 and 0.9429 against 0.9530, meropenem 0.8400 and **0.8611** against 0.8093. Meropenem's is the
  one place Bacformer alone is clearly best, by 0.0518. That read-out is genomes of lineages no head saw.
  ⚠ Both ST holdouts are small (123 and 207 genomes) and this is one draw, not a design.

**Claude's recorded prediction was half right, and the half that failed is the informative one.** Its
premise held — the concatenated logits are nearly as coupled as Bacformer's (random pair 0.6027 against
0.6523, ESM 0.0802) — but the conclusion drawn from it, that layer 2 would struggle with the same
near-collinear design, did not: the arm matched ESM and kept **fewer** genes. **Pairwise \|r\| overstates
the problem**, and the spectrum of the same matrices says why (`apps/pa/slot_logit_coupling.py
--spectrum`, ciprofloxacin at C₁ = 0.001, standardised columns):

| slot | PC1 share | PC1–5 | PCs to 90 % | effective rank |
|---|--:|--:|--:|--:|
| ESM | 9.5 % | 18.8 % | 1,290 | 642.8 |
| Bacformer | 28.0 % | 34.6 % | 1,228 | 267.2 |
| ESM+Bacformer | 26.2 % | 33.1 % | 1,245 | 296.1 |

- **The coupling is mostly one direction.** PC1 holds 28 % of a Bacformer slot's variance against ESM's
  9.5 %, which is what lifts every pair's correlation. **What is left is comparably rich in all three**:
  1,228, 1,245 and 1,290 components to reach 90 %. A lasso can absorb one shared direction; it is not the
  same obstacle as a genuinely low-dimensional slot.
- **Hypothesis, not decided.** If one shared direction is absorbable, Bacformer's 0.020 loss is not about
  coupling at all but about what replaced ESM's gene-specific directions in the remainder — and the
  concatenation keeps those, which is why it recovers *gyrB* and the ESM ordering. **What would test it:**
  the weight split inside a concatenated head, ‖w‖ over the 960 ESM columns against the 960 Bacformer
  columns. The heads are not saved, so this needs a small job on a handful of genes; it is also the test
  of David's second clause, that the ridge favours the ESM half. **Run — see the weight-split block below:
  the ridge favours Bacformer, not ESM, and the hypothesis above is supported from the other side.**
- ⚠ **No number in this block was independently recomputed**; the verifier subagent remains blocked.

**Run cost, for sizing the other eight drugs.** Concatenated layer 1 took 1:47–2:21 per C₁ against 23–26
min for Bacformer (twice the columns, node batch halved to 250), and its layer 2 1:00 and 1:05 against
Bacformer's 1:25 and 1:30 and the ESM arms' 1–17 min. All 24 jobs completed, no failures. The first
concatenated matrix is clean: 4,545 genomes × 14,007 nodes, 0 of 84,042 fits hit the iteration cap.

**The weight split inside a concatenated slot** (jobs 59306468 and 59308897 @ `44e0468` / `2e75340`;
`…/layered_gene_head_esm_bacformer/concat_head_weight_split_ciprofloxacin.csv`, 1,120 rows). Layer 1 keeps
the logit and throws the head away, so the concatenated arm could not be asked **which** store it uses.
`apps/pa/concat_head_weight_split.py` refits twenty genes' full-fit heads — the same scaler, solver and C₁
layer 1 uses — and reports per store the weight it carries, the share of the logit it moves, its own AUROC
on every split, and a permutation floor. Two gene groups: **8 determinants** (the cipro arms' top kept
genes) against **12 controls** the lasso keeps in no arm, each carried by ≥ 95 % of train with an ESM solo
AUROC in [0.48, 0.52], taken at a fixed stride by node id. Means over each group.

| | | ESM | Bacformer | ESM | Bacformer |
|---|---|--:|--:|--:|--:|
| | | *C₁ = 0.0001 (the arm's own)* | | *C₁ = 0.001* | |
| **penalty share** `‖w‖²` | determinants | 0.423 | **0.577** | 0.248 | **0.752** |
| | controls | 0.060 | **0.940** | 0.045 | **0.955** |
| **variance share** of the logit | determinants | **0.398** | 0.294 | **0.476** | 0.341 |
| | controls | 0.083 | **0.915** | 0.116 | **0.919** |

**David's clause is refuted on the measure he named: the ridge does not favour the ESM half.** Bacformer
takes 58 % of the penalty budget for a determinant and 94 % for a control, at every C₁ (ESM's share falls
to 0.101 and 0.016 by C₁ = 0.1). The floor says this is not redundancy: with the ESM half permuted to
noise, Bacformer would take 0.927 of a determinant's budget, so the 0.577 it actually takes is already
pulled back. **But the clause survives on the measure that decides the prediction** — a determinant's ESM
half moves more of the logit (0.398) than it is charged for (0.423 of the budget buys 0.577 of Bacformer's
0.294), because ESM's weight is concentrated on few large-variance directions and Bacformer's is spread.

**What each store is worth alone, and what it is worth within one clone** (head AUROC, C₁ = 0.001):

| store, fitted alone | holdout 1,393 | ST155 123 | fall |
|---|--:|--:|--:|
| ESM, determinants | 0.686 | 0.661 | −0.025 |
| ESM, controls | 0.516 | 0.501 | −0.014 |
| Bacformer, determinants | 0.747 | 0.646 | −0.101 |
| **Bacformer, controls** | **0.714** | **0.536** | **−0.178** |
| both, determinants | 0.754 | 0.650 | −0.103 |

- **Twelve housekeeping genes at chance in ESM (0.516) have a Bacformer half that predicts ciprofloxacin
  at 0.714 on the holdout — and 0.536 within ST155.** That is the global lift of the slot-gain table,
  measured at its source and shown to be lineage: within one clone there is no between-lineage variance
  left and it is gone. Each control sits in a narrow band (0.683–0.729 on holdout), which is what a
  genome-level readout present in every slot looks like.
- **ESM's power is gene-specific; Bacformer's is almost all not.** Determinant minus control, same store:
  ESM **+0.170**, Bacformer **+0.033**. ESM also barely moves within the clone (−0.025 against −0.101).
- **Per gene this separates the slots.** *gyrA*'s Bacformer half is 0.851 and **rises** in ST155 to 0.910,
  so that slot carries real *gyrA* information; *oprD*'s holds (0.749 → 0.755). ***gyrB*'s is 0.723 and
  collapses to 0.524** — barely above the control band to begin with, and nothing within a clone. That is
  why the Bacformer arm drops *gyrB*: the +0.137 its solo AUROC gained over ESM is the genome, not the gene.
  *mexR* is the same (0.727 → 0.487).
- **The two halves do not interact inside a slot.** Permuting one store returns the other's solo AUROC
  almost exactly: mean difference −0.003, largest 0.014 over all twenty genes and both C₁. So a
  concatenated slot is a *sum* of a gene-specific ESM score and a near-common genome score, and the joint
  head beats the better single store by +0.007 for determinants and by nothing at all for controls.
- **Hypothesis, not decided** — it would explain §3.11's three-arm table. If every concatenated column is
  (gene-specific ESM part) + (shared genome part), then the shared part is the one direction the spectrum
  found at PC1 = 26 %, the lasso absorbs it, and what remains is the ESM part: which is why the
  concatenated arm *behaves* like ESM while its logits *look* like Bacformer, and why it recovers *gyrB*.
  **What would test it:** removing the shared direction from every column before layer 2 should leave the
  concatenated arm's holdout AUROC where it is, and should cost the Bacformer arm its 0.896.
- **Gates.** The ST-holdout rerun reproduced run 1's weights **exactly** (max |Δ| = 0.0 on `penalty_share`
  and `w_norm` over all 1,120 rows), so the refactor changed nothing it was not meant to; and
  `fit_head`'s logits equal layer 1's `score_logit` at the same C by unit test, so the split belongs to
  the arm of record. Threads pinned, no worker pool. 4:05 and 4:13, 200 GB, 2 cores.
- ⚠ **No number in this block was independently recomputed**; the verifier subagent remains blocked.

**Decision of record (David, 2026-12-18): a mobile-element hit is a causal candidate, not a dismissal.**
Insertion sequences and integron integrases are not only clone markers. An IS carries its own outward-facing
promoter and can supply one to a downstream gene, and it can interrupt the promoter or the coding sequence of
a repressor or a porin. **If an element inserts at the same site across genomes, that insertion is itself a
resistance mechanism, and the element's node is reporting it.** This is documented for several drugs. So the
IS6100 transposase (node 6262, 4th for ciprofloxacin, entered 10 of 10 resamples) and *intI1* (9th for
ceftazidime) are to be carried as **candidate causal** alongside the co-resistance reading, and no write-up
calls them markers as though that were settled.

- **Claude's framing before this was wrong** in two places (both corrected above): the transposase was called
  "a mobile-element marker … not a mechanism", and *intI1* and *bla*VIM-2 "cassette and clone markers, not
  mechanisms". Neither was measured; both were assumed.
- **What would separate the two readings, and is not yet run.** A clone marker rides a lineage; a causal
  insertion sits at a **consistent site**. Nuna gives each gene's neighbours, so the flanking nodes of the
  IS6100 node's carriers are directly checkable — one site across lineages argues causal, scattered sites
  argue hitchhiking. Two specific pairings are worth testing with it: IS disruption of *oprD* (node 5396 is
  2nd for ciprofloxacin and 1st for meropenem, and an IS in *oprD* is a known carbapenem-resistance route),
  and IS-driven derepression of *mexZ*, *mexR* or *nalD*, all of which the model keeps while zeroing the
  pumps they repress.
- ⚠ The mechanism classes in this block are from Claude's recall of the literature, not checked against a
  source in session. The documented-drug specifics David referred to are not yet pinned to a citation.

**The C₁ extension: eight of nine PsA drugs are settled, and the first pass held**
(`fine-chain` @ `99d7f72`, jobs 59009281–59009289, CPU only; read from
`lasso_allgenes_fine_layered_gene_head_<drug>.csv`, the row where `c1_chosen` is true).
Six drugs had chosen C₁ = 0.0001, the **bottom** of the first grid {0.0001, 0.001, 0.01}; the grid was
extended to 10⁻⁶ and the all-gene lasso refitted over all five strengths, C₁ and C₂ chosen together on
validate. **The chosen C₁ is now interior for every settled drug, and the path never ends at an end.**

| drug | C₁ | grid | genes | validate | holdout | `test_thinned` | `holdout_st` |
|---|--:|---|--:|--:|--:|--:|--:|
| tobramycin | 0.0001 | 10⁻⁶–10⁻² (5) | 105 | 0.9075 | **0.9389** | 0.9193 | 0.9498 |
| levofloxacin | **10⁻⁵** | 10⁻⁶–10⁻² (5) | 159 | 0.9280 | 0.9273 | 0.9102 | 0.9693 |
| amikacin | 0.0001 | 10⁻⁶–10⁻² (5) | 195 | 0.8551 | 0.9161 | 0.8955 | 0.8362 |
| imipenem | 0.001 | 10⁻⁴–10⁻² (3) | 87 | 0.8903 | 0.9115 | 0.8888 | 0.8840 |
| meropenem | 0.0001 | 10⁻⁶–10⁻² (5) | 124 | 0.8805 | 0.9022 | 0.8721 | 0.8093 |
| piperacillin-tazobactam | 0.001 | 10⁻⁴–10⁻² (3) | 148 | 0.8318 | 0.8845 | 0.8500 | 0.6888 |
| cefepime | 0.0001 | 10⁻⁶–10⁻² (5) | 204 | 0.8129 | 0.8507 | 0.8150 | 0.7654 |
| aztreonam | 0.0001 | 10⁻⁶–10⁻² (5) | 166 | 0.7672 | 0.8321 | 0.8012 | 0.5849 |

- **Five of the six refits returned the same model.** Tobramycin, amikacin, meropenem, cefepime and
  aztreonam all kept C₁ = 0.0001 with 10⁻⁵ and 10⁻⁶ now on offer, and their gene counts and every read-out
  are unchanged. **Only levofloxacin moved**, to 10⁻⁵: 118 → 159 genes, validate 0.9258 → 0.9280, holdout
  0.9306 → 0.9273. **The meropenem and tobramycin mechanism reads below are therefore final**, and their
  top tens reproduce node for node.
- **These drugs want a stronger layer-1 penalty than ciprofloxacin** (which chose 0.001 from six values)
  and keep two to four times as many genes: 87–204 against 97. Both point to more diffuse signal and no
  single dominant locus.
- ⚠ **Two near-ties on validate decide a visible holdout difference.** Meropenem: C₁ = 0.0001 wins on
  validate by 0.0004 (0.8805 vs 0.8801) and is 0.007 **lower** on holdout than the C₁ = 0.001 it beat
  (0.9022 vs 0.9096), which also keeps 339 genes rather than 124. The same pattern decided *parC*'s rank in
  the three-gene ciprofloxacin arms. Validate at 433–659 genomes cannot resolve differences this small;
  where it is this close the gene list is not well determined by the data.
- ⚠ **Ceftazidime is not settled.** It chose C₁ = 0.01, the **top** of its three-value grid, so its grid is
  being extended **upward** to 0.1 and 1 (jobs 59009287–59009289, in flight). Its first-pass numbers
  (199 genes, holdout 0.8826) and the AmpC mechanism read below stand only until that lands.
- **The first attempt at the six refits failed in four seconds each** (jobs 58977438–58977455, exit 1).
  The layer-1 writer names its file with Python's `{c:g}`, so C₁ = 0.000001 is written `c1e-06`, while the
  driver built the path from the strength as typed and looked for `c0.000001`. The matrices were complete,
  sitting beside the name that was asked for. Fixed at `99d7f72` by normalising through `printf '%g'`,
  which agrees with Python's formatter on every strength any arm has used;
  `tests/apps/pa/test_gene_subset_driver_c_tag.py` holds the two formatters together. The same mismatch
  silently defeated the "exists; not resubmitted" check, so a rerun would have refitted layer 1 rather
  than reusing it.
- ⚠ No number in this table was recomputed independently; the verifier subagent was stopped by the model
  provider's safeguards earlier in this work and has not been retried.

**Parked at David's direction (2026-12-18): a p-value for every node.** The lasso's weights are a
penalised fit's coefficients — shrunk, without standard errors, and among correlated genes one is kept and
its partner zeroed — so the gene list cannot be read gene by gene without inference behind it. David wants
both a marginal and a conditional p-value per node, reported side by side, and judged it "a big, big, job.
Requiring dedicated agent". The brief is
`src/bacpredict/apps/pa/docs/two_layer_gene_head/attribution_vs_population.md`: the three questions, the
three obstacles (741 lineage units among 2,429 train genomes; the layer-1 score is itself fitted, though
out of fold; 14,007 correlated tests), a ladder from a lineage-corrected marginal score test (minutes) to
multi-split p-values and a 960-dimensional kernel test (CPU-hours), the heavier options named, the
decisions still open, and the artifacts that already exist. **Nothing in it has been run**, and the two
genes it says will test any method first are *gyrB* (largest raw coefficient, 10th-smallest spread,
near-chance solo AUROC) and *parC* (second-largest spread, almost no coefficient, strong solo AUROC) — a
marginal test ranks them in the opposite order to the joint fit.

**Next (superseded by the runs above, kept for the open questions).** (1) A finer layer-2 lasso path over all
14,007 genes that writes the order in which genes enter. (2) Stability selection of the layer-2 lasso: the
lasso refitted on many resamples of train and each gene's selection frequency reported. David's proposal is
to resample whole STs, not random halves, so that a gene that only marks a lineage is not selected when its
lineage is out; it favours genes that act across PsA and disfavours one confined to a single lineage. Open:
all 14,007 genes in every refit or only the 97; how a gene counts as selected; and whether layer 1's
cross-fitting folds, which are random and so let a genome be scored by heads that saw its own ST, should
also be grouped by ST. Further out: a lower prevalence floor (Addendum A); other drugs and cohorts
(Addendum C). The block store is 107 GB on `/nfs/research`, rebuilt in 36 minutes by `joint-blocks`; it is
kept until David says otherwise.

**Concatenation does not beat the pooled mean — the gyrA + gyrB gain is fully additive.** Four arms, each
selecting its L2 penalty on **validate** from `0.001 … 100` so that width and penalty are not confounded
(`run_pa_gene_subset_heads.sh concat`, jobs 57769910–57769913 @ `8df38a8`, 1m18s–1m58s each, BLAS threads pinned
to 1). Read from
`$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/gene_subset_heads/{concat_gyra_gyrb,concat_fq3,pool_gyra_gyrb_selc,pool_fq3_selc}_set_mean_lr_ciprofloxacin.csv`.

| arm | combine | features | C | holdout (1,393) | `test_thinned` (758) | ST155 (123) |
|---|---|--:|--:|--:|--:|--:|
| `concat_gyra_gyrb` | concat | 1,920 | 0.01 | **0.8846** | 0.8711 | **0.9285** |
| `pool_gyra_gyrb_selc` | mean | 960 | 0.10 | 0.8832 | 0.8695 | 0.9265 |
| `concat_fq3` | concat | 2,880 | 0.01 | 0.8836 | 0.8725 | 0.9118 |
| `pool_fq3_selc` | mean | 960 | 0.10 | 0.8801 | **0.8732** | 0.9244 |

**Paired bootstrap of (concat − mean), 2,000 resamples of the same genomes, computed in session from the arms'
own `*_set_mean_scores_ciprofloxacin.npz`:**

| gene set | holdout | `test_thinned` | ST155 |
|---|---|---|---|
| *gyrA*+*gyrB* | +0.0014 [−0.0067, +0.0091] | +0.0017 [−0.0102, +0.0133] | +0.0020 [−0.0318, +0.0357] |
| *gyrA*+*gyrB*+*parC* | +0.0035 [−0.0042, +0.0111] | −0.0007 [−0.0122, +0.0090] | −0.0126 [−0.0390, +0.0000] |

**Every interval straddles zero** (bootstrap p 0.43–0.93) and the sign flips between read-outs. Concatenation
frees the two genes' coefficient vectors and so **contains the mean as the special case of tied weights** — it is
the ceiling of any *additive* use of a gene set. Reaching that ceiling and no further means **the pooled mean is
already extracting everything an additive model can take from *gyrA* and *gyrB***, and nothing in Stage A needs
an interaction to explain it (`apps/pa/gene_subset_prediction_methods.md` §10.1). ⚠ This bounds what Stage A
shows; it does not test whether a *gyrA* × *gyrB* interaction exists. The two arms that could are Stage B, where
attention mixes the genes before pooling, and §13.4's explicit product terms.

**A second, separable finding: the pinned `C = 1` is under-regularised for these arms.** At a penalty selected on
validate, `pool_gyra_gyrb` goes 0.8775 → **0.8832** holdout and 0.8630 → 0.8695 `test_thinned`; `pool_fq3` goes
0.8763 → 0.8801 and 0.8656 → 0.8732. The chosen `C` is 0.10 for both mean arms and 0.01 for both concat arms —
every selected value is below the pinned one. ⚠ The selected-`C` arms are **not** comparable with the pinned arms
above them in this section, which are the numbers of record for the gene-set question; each output row carries
`c` and `c_selected_on` so the two cannot be mixed by accident.

**Stage B of the gene-subset arm — the pool-mask path is built and its gates pass** (apps/pa/scripts/
`train_pa_gene_subset_models.sh`, which sets one arm's environment and delegates to `train_pa_thinned_models.sh`
rather than forking its chain). The encoder keeps the full `attention_mask`; the genome head averages only the
rows a `pool_mask` selects. Gates, in the plan's order: **(2)** with `pool_mask == attention_mask` the logits and
the loss equal the stock model's **bit for bit**; **(3)** an all-zero mask gives `out_proj(norm(0))` and a finite
gradient, not NaN — both unit tests against the real model class. **Stage A/B per root `CLAUDE.md` §0.2 ran on
Codon as a two-link chain per arm** (jobs 57631762–57631801 @ `a79c94a`, k6 ciprofloxacin): all three arms drove
train loss to 0.0000 over the full 200-epoch smoke schedule with train-as-holdout AUROC 1.000, **and link 2
resumed from link 1's checkpoint in every arm** (step 72 / 74 / 76, early-stopping counter restored). Each
`results.json` records the node set it pooled: 1, 3 and 100 nodes, the last with its ranking md5. `pool_gyra_gyrb`,
added afterwards, passed its own two-link smoke before its chain was submitted (57772937 / 57772938 @ `8df38a8`):
train loss 0.7603 → 0.0000, train-as-holdout AUROC 1.000, link 2 resumed from `checkpoint-78` with the
early-stopping counter restored.

⚠ **Two defects the smoke caught that no unit test would have.** Both are fixed, both have regression tests, and
both were invisible until a chain ran. **(a)** `BacformerLargeTrainer.compute_loss` does not call
`model(**inputs)` — it pops four keys by name and drops the rest, so `pool_mask` never reached the forward pass.
The model's own refusal fired instead of the arm silently training on the genome mean, which is what that refusal
was written for. **(b)** `save_pretrained` writes `config.architectures` from `type(model).__name__` and
`from_pretrained` looks that class up inside the file `__module__` names, so a runtime-built subclass wrote
checkpoints that could not be reloaded — **link 1 trained and saved perfectly, link 2 died in 21 s**. The
subclass now borrows its base's `__name__`, `__qualname__` and `__module__`. A one-link smoke would have passed
both times.

**The two-layer head on three cohorts — the design, and what is in flight** (David, 2026-12-19: take the
concatenated slot to the other eight k6 drugs; take ESM **and** concat to every drug on the unthinned random
splits and on the whole-ST holdout). All three draw on the same 7,186-genome PsA set, the same Nuna L7n00
table and the same two stores. They differ only in which genomes are offered to the fit and how the holdout
was drawn. Counts are ciprofloxacin's, read through `load_splits` by the driver's `gate`.

| cohort | split table | train | validate | holdout | test_thinned | ST155 | nodes > 1 % of train |
|---|---|--:|--:|--:|--:|--:|--:|
| k6 thinned (of record) | `thinned_random_holdout/psaonly/sketchlib_prune_k6/splits/` | 2,429 | 600 | 1,393 | 758 | 123 | 14,007 |
| whole set, random holdout | `pseudomonadales_random_holdout/splits/` + `species=paeruginosa` | 4,522 | 1,145 | 1,393 | — | 123 | 13,872 |
| whole set, whole-ST holdout | `psa_st_disjoint/splits/` | 4,482 | 1,181 | 1,520 | — | — | 13,767 |

- **The random-holdout cohort is the k6 cohort with the thinned-out genomes added back, and its holdout is
  k6's.** All 1,393 of its scoreable holdout genomes are k6's 1,393; its ST155 is k6's 123; its validate
  contains k6's 600 and its train contains k6's 2,429. So a k6 arm and a whole-set arm are read on *the same
  genomes* and differ only in what the fit was allowed to see: the comparison is what thinning costs, and
  nothing else. ⚠ That table also carries **5,168 acinetobacter train genomes**, which the species filter is
  what keeps out — read without one, every head would be fitted across species.
- **The whole-ST cohort is a different question, not a harder version of the same one.** Its train, validate
  and holdout STs are mutually disjoint (575 / 170 / 216 STs), and **only 293 of its 1,520 holdout genomes are
  in k6's holdout** — 532 of them are in k6's *train*. Its AUROC is therefore **not comparable** with the
  other two cohorts'; it answers what the model does on a lineage it has never seen.
- **Neither full-cohort table has `thinned_keep`, and `psa_st_disjoint` has no `holdout_st`.** The read-outs a
  table cannot give are left out by `read_readout_ids`, not faked.
- **The node count barely moves** (14,007 → 13,872 → 13,767), so cost scales with genomes alone: **×1.58**.
- **Both stores cover all 7,186 PsA genomes** — `esm_with_pseudogenes` and `bacformer_frozen_with_pseudogenes`,
  zero missing, checked by stat.
- ⚠ **There are ten PsA drugs, not twelve** (every cohort's `splits/` holds exactly ten): amikacin, aztreonam,
  cefepime, ceftazidime, ciprofloxacin, imipenem, levofloxacin, meropenem, piperacillin-tazobactam, tobramycin.

**Measured layer-1 cost on k6** (4,545 genomes, 14,007 nodes, 16 cores, threads pinned), the basis for every
resource line below: ESM 18–45 min at 29–88 GiB; Bacformer 23–34 min at 36–88 GiB; **concatenated 1:47–2:21 at
132–146 GiB** — the concatenated slot is about 1.7× ESM in memory and 4–5× in time, before the ×1.58.

**In flight (2026-12-19), 168 jobs @ `4cbe36f`, all CPU.** Wave A: the k6 concatenated arm on the eight
remaining drugs (40 layer-1 + 8 lasso, 200 GB / 16 cores / 6 h), and the **ESM** arm on both full cohorts
(2 × 50 layer-1 + 2 × 10 lasso, 200 GB / 16 cores / 4 h). C₁ grid `{1e-6 … 1e-2}`, shifted to `{1e-5 … 1e-1}`
for ceftazidime, whose k6 ESM run chose 1e-2. Wave B — the **concatenated** arm on both full cohorts, 100
layer-1 jobs at an estimated 209–231 GiB and ~3:10 each — is held until wave A's full-cohort jobs have
reported their real peak and wall. The CPU queue was empty at submission (115 idle nodes, 0 pending CPU jobs).

**What the driver needed for this, and the defect the gate had** (`42d3613`, `28d6e5f`, `4cbe36f`):
- `PA_SPECIES` threads `--species` through every stage that touches the split table — layer 1, layer 2, the
  gate, the weight split, the verifier. The filter is `load_splits`' own; filtering the table in the driver
  would be **a second reader of the holdout**, which is the shape of the 2026-07 leak.
- `preflight` now refuses a species-pooled table when no species is named, rather than fitting across species.
- ⚠ **The gate compared every run against the k6 ciprofloxacin sizes.** On a full-cohort run those sizes are
  simply wrong; worse, a run *meant* to be full-cohort that was accidentally reading k6 would have **passed**.
  The condition now reads the **split table**, not the cohort directory — `PA_SPLITS` can be set on its own,
  and then the cohort directory still names k6 while the genomes are another cohort's, which is exactly what
  happened on the first attempt and is what the fix was written from. Both paths are printed.
- `PA_JOB_TAG` tags job names and log files, so the same drug at the same strength in the same store is three
  names in `squeue` rather than one. Inert when unset; every existing name is unchanged.
- **Gates run before submission:** all three cohorts read clean through `load_splits`, and k6 still reproduces
  its five recorded sizes exactly.

**Layer 1 was 96 % file-scanning, and the fix is a node-major mirror, not a GPU** (David, 2026-12-19:
*"Is there any way to run some of these layers on GPU?"* then *"can we do better with file management?"*).
Measured before answering, because the answer turns on where the wall actually goes.

| | one node, 16 cores | 14,007 nodes | the job takes |
|---|--:|--:|--:|
| k6, ESM | 0.110 s | 1.6 min | 27 min |
| k6, concat | 0.368 s | 5.4 min | ~120 min |
| whole set, ESM | 0.251 s | 3.7 min | 43 min |
| whole set, concat | 1.810 s | 26.4 min | ~168 min |

Confirmed per batch, not by subtraction: k6 ESM runs **79 s a batch of 500 and fits for 3.4 s of it
(4.3 %)**; k6 concat runs 130 s a batch of 250 and fits for 5.75 s (4.4 %). Fitting
`t_batch = scan + fit × batch` to the two whole-set pilots (jobs 59359358 at batch 500 and 59359359 at
1000, 235 and 345 s a batch) gives **scan = 125 s** — which is 7,183 genomes × 17.4 ms, against the
bench's 18.2 ms — and **fit = 0.22 s a node**. So batch 250 / 500 / 1000 → 168 / 110 / 81 min, and the
floor with one scan is 53 min, of which 51 is fitting.

**Where the 17 ms a genome goes** (benched on real genomes, job 59378865): reading one store file warm is
**2.9 ms**; `records()` is **23.8 ms** for the concatenated slot — two reads, an `hstack` into a 47 MB
float32 array, and 6,101 Python tuples with `str()` keys — and the `Counter` + filter + row copy brings
it to **18.2 ms**. All of that runs to keep 250 of the genome's 6,101 proteins, and all of it is redone
every batch. **The disk is not the bottleneck; re-materialising whole genomes is.**

- **A GPU would attack 4 % of layer 1 and none of the 96 %.** Layer 2 is already minutes. And on Codon
  the CPU queue is empty while the GPU queue is the contended one. **Decided (David, 2026-12-19): no
  GPU.** It becomes the right question only after the layout is fixed, when the fit *is* the wall.
- ⚠ **The three cohorts as planned were ~121 million file opens**, and the same number of whole-genome
  Python passes: `n_batches × n_genomes × n_stores`, per job.

**The mirror** (`engine/embedding/node_major_store.py`, `2d84f95`). The same vectors laid out by Nuna
node instead of by genome, so a consumer reads only the rows it asked for and never opens a genome file.

| | |
|---|---|
| keyed to | (Nuna assignment table, per-protein store) — **no labels, no splits, no drug, no cohort** |
| covers | all **9,044** genomes of `paeruginosa_cabbage_v2` L7n00 and all **69,512** nodes; no prevalence floor, so any cut is served |
| pairs | **55,784,461** (genome, node) — *every* pair in the table is single-copy, so nothing is dropped |
| on disk | **107.1 GB a store** as bfloat16 bits; 214.2 GB had it been float32 |
| the concatenated slot | two mirrors read as one, ESM columns then Bacformer, intersecting the genomes — no third copy |

- **Why bfloat16 bits.** Both stores hold bfloat16 (`(1, 6412, 960)` ESM, `(5719, 960)` Bacformer) and the
  reader widens to float32, so **bfloat16 is the top 16 bits of that float32**: the blocks are those bits
  and widening is a shift. Exact, and half the bytes. `bf16_bits` **refuses** a value whose low 16 bits
  are set rather than rounding it, so a store that is not bfloat16-derived fails loudly.
- **What it buys:** ~121 M file opens becomes ~8,400 shard reads; whole-set concat ~168 min → ~55 min
  (51 of it fitting), k6 ESM 27 min → about 4. Build cost is one pass per store, reused by every job after
  — including the cross-species work, which is why it is scoped to the store and not to a cohort.
- ⚠ **A shard is bounded by its pairs, not its nodes** (`pairs_per_shard`, 4,000,000). Nuna's low node
  ids are its core genes, so the first 5,400 nodes are nearly 5,400 × every genome while the last 5,400
  are a few hundred pairs. Sizing by node count asked for about **375 GB on shard 1** and the first two
  builds were OOM-killed at 240 GB in 3.5 min. A shard now costs about `pairs × dim × 6` bytes — the
  scan's float32, dropped node by node, plus the bfloat16 block being filled — which is **23 GB** at the
  budget. A node whose own carriers exceed the budget takes a shard alone: its rows must stay contiguous
  for the reader. ~14 shards, one genome scan each.
- **The gate is equivalence, and it is a test, not a report:** the same cohort scanned the old way and
  read the new way must give layer 1 a **bit-for-bit identical** score matrix. 33 tests over the mirror
  and layer 1; 750 across the three touched suites.

**Both mirrors are built, and the gate passed exactly.** 9,044 of 9,044 genomes, 0 unreadable, 69,512
nodes, **55,784,461 pairs** — the assignment table's own row count, so no pair was dropped — 25 shards,
100 GiB each; ESM built in 49:57 (job 59400653), Bacformer in 33:33 (59400654). Rebuilding the
ciprofloxacin k6 layer-1 matrix through `--node-store` (59433525) reproduced
`per_node_cross_fit_logits_ciprofloxacin_c0.001.npz` **bit for bit**: 0 of 63,661,815 logits differ, and
`node_ids`, `sample_ids`, `split` and `label` are identical. Not "within tolerance" — equal.

| k6 ciprofloxacin, C₁ = 0.001, 14,007 nodes, 16 cores | wall | MaxRSS | s / 500-node batch |
|---|--:|--:|--:|
| scan path (59067998, Bacformer slot, same cohort and C₁) | 25:21 | 83.5 GB | 51 |
| **mirror** (59433525) | **11:02** | 118.2 GB | **22** |
| mirror, 1 core — a mis-submission, not a measurement (59423277) | 30:38 | 110.6 GB | 63 |

**The mirror is 2.3× on wall, and costs 42 % more memory** — it reads whole contiguous row blocks
instead of one genome at a time. Size `--mem` from the mirror row, not the scan row.

⚠ **Correction, to a number written above.** The "layer 1 is 96 % file-scanning, fitting is 4 %" line
came from a synthetic fit bench and **does not survive this measurement**: with the scan gone, ~16 s of
a 22 s batch remains, so fitting and its dispatch are now most of the wall, not 4 %. The likely cost is
joblib shipping 500 matrices of ~17 MB to its workers every batch. **Do not quote the 4 %.** The no-GPU
decision stands on its own grounds — the CPU queue is empty and the GPU queue is contended — but the
arithmetic behind it must be redone before anyone leans on it again.

Measured on real data while diagnosing that (jobs 59430321, 59431886): reading a whole 7.67 GB shard
takes **4.2 s** by mmap and fancy index, 1.4 s read-then-index, 0.9 s by one seek per node; and
`MultiNodeMajorStore.collect` on a real 500-node batch is **6.2 s** for 2,271,188 kept rows. The read is
not the bottleneck.

⚠ **`--n-jobs` defaults to 1 and the driver passes 16.** A hand-rolled `sbatch` that omits it fits all
84,042 heads on one core and looks like the mirror failing: 63 s a batch against 22. Submit layer 1
through the driver.
- **Not deleted, not replaced:** `write_node_block_store.py` (the joint group lasso's per-drug, float32,
  train/other-split store) stays as it is. The mirror is the general layout; that one is parked with its
  model.

**What was stopped, and what was not** (David, 2026-12-19: *"Stop any jobs that haven't run and once store
is built once, run the jobs on this instead."*). Cancelled: four **layer-2** lasso fits that had not
started (59334451 k6 concat ceftazidime, 59334470 k6 concat pip-tazo, 59334516 rand ceftazidime, 59334577
stdis ceftazidime) — they are fits, not scans, so they cost nothing to redo and are owed a resubmit.
Left running: the layer-1 jobs already hours in, whose matrices are wanted either way. **Not touched:
the `thin-pse-k6-mic-ciprofloxacin` chain, which is not this agent's.** Wave B was never submitted on the
scan path and will run on the mirror instead.

**Wave A landed on the scan path, before the mirror existed:** all **100** full-cohort ESM layer-1 jobs
completed, 39–63 min at 66–110 GiB against the 200 GB requested.

**Owns.**
- `engine/genomes/sketch_assemblies.py`, `engine/genomes/sketchlib/{pixi.toml,pixi.lock}`
- `engine/genomes/stage_assemblies.py`
- `engine/splits/{nearest_neighbour_call_concordance,genome_knn_cpm,thin_population_by_cpm}.py`
- `engine/splits/{apply_thinning_to_split_tables,balance_species_to_reference_rate}.py`, and
  `load_thinned_split_ids` in `engine/splits/load_splits.py`
- `engine/finetune/score_thinned_holdout.py`; the `RESUME` chain-link path of
  `engine/finetune/scripts/finetune_amr_array.sh`
- `apps/pa/scripts/{run_psa_genome_neighbours,train_pa_thinned_models}.sh`
- `apps/pa/count_genomes_to_embed_per_arm.py`
- `engine/segment_amr_lr/node_set_mean_lr.py` (⚠ shared engine), `apps/pa/scripts/run_pa_gene_subset_heads.sh`,
  `apps/pa/gene_subset_prediction_methods.md`, and the `gene_subset_heads/` directory of each cohort it is run on
- `engine/segment_amr_lr/paired_arm_bootstrap.py` (⚠ shared engine),
  `apps/pa/{fit_catalogue_onehot_arms,decompose_two_gene_arm}.py`
- `apps/pa/{slot_gain_by_locus_distance,slot_logit_coupling,concat_head_weight_split}.py` — what a slot's
  store carries: where its advantage sits along the chromosome, what layer 2 is handed, and which store a
  concatenated head leans on
- `engine/embedding/node_major_store.py` (⚠ shared engine) and the mirrors it writes under
  `$AMR/processed/node_major_paeruginosa/`; the `--node-store` path of
  `engine/segment_amr_lr/write_per_node_cross_fit_scores.py`
- `engine/finetune/pooled_subset_model.py` (⚠ shared engine), `PoolMaskDataset` in `engine/finetune/datasets.py`,
  the `--nuna-parquet` / `--pool-nodes` path of `engine/finetune/finetune_amr.py`,
  `apps/pa/scripts/train_pa_gene_subset_models.sh`, and the `models_epoch12/binary_pool_*/` directories it trains
- `$AMR/processed/psa_genome_neighbours/` (Nuna writes `bacformer_means/` into it),
  `$AMR/processed/{acinetobacter,enterobacterales,enterobacter,entero_minor,kpsc,salmonella,ecoli_shigella}_genome_neighbours/`,
  `$AMR/processed/thinned_random_holdout/`, and the assemblies it staged into `$AMR/raw/contigs/`

---

## 4. Artifact dependency table

Every shared artifact, once. **This is the table whose absence caused the drift this file exists to
correct.**

| Artifact | Produced by | Consumed by | Regenerating it invalidates |
|---|---|---|---|
| `<drug>_split.csv` | `engine/splits` | ladder, `ast_gwas`, ceilings, per-gene LR | **Everything** — it defines the holdout |
| `$AMR/processed/psa_genome_neighbours/sketchlib/sketchlib_dists.npz` | `engine/genomes/sketch_assemblies` (`run_psa_genome_neighbours.sh sketch`) | §3.11 concordance, CPM sweep | §3.11's sketchlib arms |
| `$AMR/processed/psa_genome_neighbours/bacformer_means/` | Nuna `population_bias.penetrance_genome_means` | §3.11 concordance, CPM sweep, call-switch | §3.11's Bacformer arms |
| `$AMR/processed/psa_genome_neighbours/bacformer_means_p95/` | Nuna `population_bias.penetrance_genome_means` at `--core-p 0.95 --core-inclusive` | §3.11 arms g, h | §3.11's g and h arms |
| `$AMR/processed/psa_genome_neighbours/concordance_<drug>.csv` | `engine/splits/nearest_neighbour_call_concordance` | §3.11 Step 1 | — |
| `$AMR/processed/psa_genome_neighbours/cpm/cpm_sweep_<drug>.csv` | `engine/splits/genome_knn_cpm sweep` | §3.11 Step 2 | — |
| `$AMR/processed/psa_genome_neighbours/cpm_k5_k10/cpm_sweep_<drug>.csv` | the same, `KS=5,10 GAMMAS=0.8` | §3.11 Step 2 | — |
| `$AMR/processed/psa_genome_neighbours/thin/thin_<drug>.csv` + `…_genomes.csv` | `engine/splits/thin_population_by_cpm` | §3.11 Step 3; the thinned training set | the drug's split and folds |
| `$AMR/processed/psa_genome_neighbours/thin_gamma/thin_<drug>.csv` + `…_genomes.csv` | the same, `MEASURES=sketchlib RULES=prune KS=4,5 GAMMAS=0.85,0.9` | §3.11 — duplicates of the γ 0.80 settings, kept as the evidence that γ is inert | — |
| `$AMR/processed/psa_genome_neighbours/thin_k6/thin_<drug>.csv` + `…_genomes.csv` | the same, `KS=6 GAMMAS=0.7` | §3.11 — the k 6 row of the ladder | the drug's split and folds |
| `$AMR/processed/<unit>_genome_neighbours/{sketchlib/sketchlib_dists.npz, thin/thin_<drug>_sketchlib_prune_k{4,6}_g0.8_genomes.csv}` (acinetobacter, enterobacter, entero_minor, kpsc, salmonella, ecoli_shigella) | `run_psa_genome_neighbours.sh sketch`, `thin` with the unit's settings | the thinned Pseudomonadales and three-order tables | those tables |
| `$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k{4,6}/splits/` | `engine/splits/apply_thinning_to_split_tables` (`train_pa_thinned_models.sh splits`) from `cross_species_psaonly_v2/splits` and the PsA lists | §3.11's Stage C models; read only through `load_splits` / `load_thinned_split_ids` | every thinned PsA model and its read-out |
| `$AMR/processed/thinned_random_holdout/pseudomonadales/sketchlib_prune_k{4,6}/splits/` | the same, from `pseudomonadales_random_holdout/splits` and the PsA and Acinetobacter lists | arm ii (not trained) | arm ii's models |
| `$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/linear_heads/ciprofloxacin/esm_imputed_zero/per_node_lr_ciprofloxacin.csv` | `apps/pa/scripts/run_pa_gene_subset_heads.sh rank` — the per-node screen fitted on the k6 **train** split, from `esm_with_pseudogenes` and the Nuna assignment parquet | `pool_top100` in Stage A and in Stage C | both `pool_top100` arms |
| `$AMR/processed/thinned_random_holdout/psaonly/sketchlib_prune_k6/gene_subset_heads/` | `apps/pa/scripts/run_pa_gene_subset_heads.sh` (`heads`, `concat`, `onehot`) and `apps/pa/decompose_two_gene_arm`, from `esm_with_pseudogenes`, the Nuna assignment parquet, the k6 split table and the ARDaP call tables | §3.11's gene-subset Stage A, concatenation, one-hot and decomposition numbers | those numbers |
| `…/sketchlib_prune_k6/gene_subset_heads/layered_gene_head/per_node_cross_fit_logits_ciprofloxacin_c<C1>.npz` (+ `.manifest.json`) | `run_pa_gene_subset_heads.sh layer1-scores` (`engine/segment_amr_lr/write_per_node_cross_fit_scores`), from `esm_with_pseudogenes`, the Nuna assignment parquet and the k6 split table | `layer1-verify`, `layer2-fit` | every layered number at that C₁ |
| `…/layered_gene_head/<arm>_layered_gene_head{,_path,_weights}_ciprofloxacin.csv`, `…_scores_ciprofloxacin_c<C1>.npz`, and `all_arms_layered_gene_head_{table,paired_bootstrap}_ciprofloxacin.csv` | `layer2-fit`, `layer2-elastic-net` and `layer2-refits` (`fit_layered_gene_head`) from the matrices; `layer2-collect`, which also reads `pool_gyra_selc_set_mean_scores_ciprofloxacin.npz` and rewrites both `all_arms_*` files from every arm table present | §3.11's two-layer gene head numbers; `joint-collect` | those numbers |
| `…/sketchlib_prune_k6/gene_subset_heads/joint_group_lasso/node_blocks_ciprofloxacin/` (`{train,other}_blocks_NNN.npy`, `index.npz`, `manifest.json`, `verification.json`; 107 GB) | `run_pa_gene_subset_heads.sh joint-blocks` (`engine/segment_amr_lr/write_node_block_store`), from `esm_with_pseudogenes`, the Nuna assignment parquet and the k6 split table; verified against the C₁ = 0.01 layer-1 matrix | `joint-fit-small`, `joint-fit` (which refuse a store whose verification has not passed) | every joint group lasso number |
| `…/joint_group_lasso/<arm>_joint_group_lasso{,_path,_weights}_ciprofloxacin.csv`, `…_scores_…npz`, `…_coefficients_…npz`, `…_manifest.json`, and `all_arms_joint_group_lasso_{table,paired_bootstrap}_ciprofloxacin.csv` | `joint-fit-small`, `joint-fit` (`fit_joint_group_lasso`) from the block store; `joint-collect`, which also reads the two-layer arms' score files and `pool_gyra_selc_set_mean_scores_ciprofloxacin.npz` | §3.11's joint group lasso numbers | those numbers |
| `…/psaonly/sketchlib_prune_k6/models_epoch12/binary_pool_{gyra,gyra_gyrb,fq3,top100}/ciprofloxacin/` | `apps/pa/scripts/train_pa_gene_subset_models.sh submit` (`finetune_amr --pool-nodes`) from `esm_with_pseudogenes`, the Nuna assignment parquet, the k6 split table and, for `pool_top100`, the k6 ranking two rows up | `…/psaonly/readout_binary_gene_subset_pools.csv` (`engine.finetune.score_thinned_holdout`) | §3.11's gene-subset Stage C numbers |
| `$AMR/processed/thinned_random_holdout/pseudomonadales_enterobacterales/{unthinned_balanced, sketchlib_prune_k{4,6}}/splits/` | `engine/splits/balance_species_to_reference_rate` over the source table (null) or over `splits_before_balancing/` (thinned), seed 1 | arm iii (not trained); `genomes_to_embed_per_arm.csv` | arm iii's models and the cost table |
| FT `results.json` | `engine/finetune/finetune_amr` | every quoted FT number | Every FT AUROC in §3.1 |
| `eval_scores.npz` | `engine/finetune/evaluate` | paired CI in `collect_comparison` | The CI only |
| per-drug ceiling CSVs (`card_ceiling/…`, `tbprofiler_gene_lr_…`) | `apps/kleb/card_determinant_lr` (CARD) · the retired TB probe (WHO) | `catalogue_ceiling_panel.csv` | The ceiling column |
| `catalogue_ceiling_panel.csv` | `engine/ref_catalogues/build_ceiling_panel` | **`ast_gwas/collect_comparison` only** | The comparison table's ceiling column |
| `visualisations/kp/<drug>/card_determinant_lr_<drug>_family.csv` | ⚠ a **k-fold-probe-vintage mirror**, producer unclear | **the concat ladder's RED ceiling rung** (`build_amr_ladder._catalogue_csv`) | The ladder's ceiling line |
| `unitigs.pyseer.gz` | `ast_gwas/build_cohort_once` | every Kp drug | All Kp unitig GWAS |
| `lineage_clusters.tsv` | `ast_gwas/sublineage_from_metadata` | `--lineage`, permutation null | Calibration only |
| `mge_hits.parquet/` | `kleb_iso_source/map_unitig_hits_genomad` | the MGE/IS/IGR write-ups | §3.3's invasion mapping |
| `$AMR/processed/paeruginosa/binary_ast.csv` | `engine/ast_labels/build_binary_ast_labels` (via `apps/pa/scripts/build_pa_ast_labels.sh`) | PsA split tables (`engine/splits`) | Every PsA split and model (§3.6) |
| `$AMR/processed/paeruginosa/cohort.csv` | the same build | PsA genome acquisition (`genome_route`, reads/assembly accessions) | The PsA genome manifest |
| `$AMR/processed/paeruginosa/genomes/genome_manifest.csv` (+ `ena_filereport_cache.tsv`) | `engine/genomes/plan_genome_sources` (`build_pa_genomes.sh plan`) | the build arrays, `collate` | Every PsA genome built from it; a re-plan that changes a genome's source rebuilds it in place |
| `$AMR/raw/{contigs,prodigal}/<Sample>.{fna,gff}.gz` (keyed by BioSample, shared across organisms) | `engine/genomes/build_genomes` arrays | QC, `collate`, the protein extractor | Protein parquets and ESM-C embeddings of that genome (the PsA `check` stage flags a parquet older than its GFF) |
| `$AMR/processed/paeruginosa/genomes/{genome_qc,embedding_input,st_counts_by_drug}.csv` | `engine/genomes/collate_genomes` | Bakta annotation (`embedding_input.csv` is the cohort annotated and embedded); the held-out-ST choice | The PsA annotation table and embeddings' cohort, the ST holdout, every PsA split |
| `$AMR/raw/ebi_amr_portal/cabbage_v2_20261121/cabbage_v2.csv` | external (given to the project as `cabbage_v2.csv.bz2`); staged and md5-checked 2026-11-21 | `engine/ast_labels/cabbage_v2_phenotype.py` (§3.7); the scoping in `processed/ebi_amr_portal/scoping_cabbage_v2_20261121/` | Every §3.7 label, genome manifest, split and model |
| `$AMR/processed/ebi_amr_portal/cabbage_v2_20261121/phenotype.parquet` (+ `.json`) | `engine/ast_labels/cabbage_v2_phenotype` (run by either `*_cabbage_v2` label script if absent) | both §3.7 label builds | Every §3.7 label; delete it to rebuild from the CSV |
| `$AMR/processed/{paeruginosa,enterobacterales}_cabbage_v2/{binary_ast,cohort,label_counts}.csv` | `build_binary_ast_labels` via `apps/{pa,entero}/scripts/build_*_ast_labels_cabbage_v2.sh` | §3.7 genome acquisition and splits | Every §3.7 genome manifest, split and model |
| `$AMR/processed/{paeruginosa,enterobacterales}_cabbage_v2/genomes/{genome_manifest,reused_genomes}.csv`, `by_scheme/` | `engine/genomes/reuse_built_genomes` + `plan_genome_sources --ncbi-fallback` via `apps/{pa,entero}/scripts/build_*_genomes_cabbage_v2.sh plan` (read-only once written) | the §3.7 build arrays (by row position), QC and collate | Every §3.7 build shard (a re-plan moves `by_scheme/` aside; `missing-tasks` reruns any task whose rows moved) |
| `$AMR/processed/{paeruginosa,enterobacterales}_cabbage_v2/genomes/{genome_qc,embedding_input,st_counts_by_drug}.csv` (+ `embedding_input_unfiltered.csv` for Enterobacterales) | `collate_genomes` over `collate_inputs/` (this cohort's builds + the reused genomes' §3.6 rows) via `build_*_genomes_cabbage_v2.sh collate`, published only after `check-schemes` passes | §3.7 Bakta (the cohort annotated), ESM-C, splits | The §3.7 annotation table, embeddings list and every §3.7 split |
| `apps/{pa,entero}/excluded_genomes_cabbage_v2.tsv` | the earlier Sample of each confirmed pair in `{paeruginosa,enterobacterales}_cabbage_v2/genomes/duplicate_assemblies.csv` (`engine/genomes/find_duplicate_assemblies` over the QC-pass set; §6 2026-11-22) | the §3.7 split builder (`--exclude`) | every §3.7 split |
| `$AMR/processed/{paeruginosa,enterobacterales}_cabbage_v2/genomes/bakta/{built_genomes.csv,bakrep_roster.tsv,ingest_status.tsv,run_roster_*.tsv}` → `genomes/bakta_annotation*.csv` | `reuse_built_genomes bakta-plan` / `bakta-roster` and `bakta.py ingest` / `run` / `collate` via `annotate_*_genomes_cabbage_v2.sh` (run rosters dated, read-only) | the §3.7 protein stage and ESM-C (`bakta_annotation*.csv`) | The proteins and ESM-C embeddings of every genome built for v2 |
| `$AMR/processed/enterobacterales/{binary_ast,cohort,label_counts}.csv` | `engine/ast_labels/build_binary_ast_labels` (via `apps/entero/scripts/build_entero_ast_labels.sh`) | Enterobacterales genome acquisition and splits | Every Enterobacterales genome manifest, split and model |
| `$AMR/raw/bakrep/v2_export_20250612/bakrep-export.tsv.gz` + `$AMR/processed/bakrep_coverage_20261119/` | BakRep's published export; `join.py` | Which genomes take BakRep's Bakta annotation and which get our own Bakta run | The annotation source of every PsA and Enterobacterales genome |
| `$AMR/raw/bakta_db/v5.1_full/` (+ `v5.1_full.md5`, `README.txt`) | copied from nuna's `refs/bakta/db` (job `41494699`); AMRFinderPlus DB `latest` → 2024-07-22.1 | every Bakta run of ours (`engine/genomes/bakta.py`) | Every our-run annotation (a run's fingerprint includes this DB's `version.json` and AMRFinderPlus DB) |
| `$AMR/raw/bakta/<Sample>.bakta.gff3.gz` + `.ingest.json` (BakRep's) or `.run.json` (ours) | `engine/genomes/bakta.py` `ingest` / `run` (`annotate_pa_genomes.sh`) | `bakta.py collate` | Protein parquets and ESM-C embeddings of that genome |
| `$AMR/processed/paeruginosa/genomes/bakta_annotation.csv` | `bakta.py collate` (`annotate_pa_genomes.sh collate`) | `build_pa_embeddings.sh` (its cohort) | PsA protein parquets and ESM-C embeddings |
| `$AMR/processed/enterobacterales/genomes/bakta_annotation_embedding_input_unfiltered.csv` | `bakta.py collate` (`annotate_entero_genomes.sh collate`, `COHORT=embedding_input_unfiltered.csv`) | `build_entero_embeddings.sh` (its cohort, via `ANNOTATION`) | Enterobacterales protein parquets, the Kp link and ESM-C embeddings |
| `$AMR/processed/enterobacterales/genomes/esm_linked_kp.tsv` + the symlinks in `$AMR/processed/esm/` | `build_entero_embeddings.sh link-kp` (`engine/embedding/link_existing_embeddings.py`) over `david/bacformer_processed/esm/klebsiella/` | `build_entero_embeddings.sh submit` (skips genomes with a `.pt`), `check_cohort_store` | `esm_samples_to_embed.txt`; a Kp source `.pt` that changes silently changes our store |
| ESM-C sample lists: `$AMR/processed/paeruginosa/esm_samples{,_smoke}.txt`, `$AMR/processed/enterobacterales/genomes/esm_samples_{to_embed,smoke}.txt` | `build_pa_embeddings.sh` `submit` writes `esm_samples.txt` (sorted Samples of `bakta_annotation.csv`); `build_entero_embeddings.sh` `submit` writes `esm_samples_to_embed.txt` (sorted cohort Samples with no `.pt` in the store yet); `smoke` its own `_smoke` list | `esm_embeddings_array.sh` (`SAMPLES`, md5-pinned) | Pending tasks of an array submitted with the old list: they refuse to run (exit 3) |
| `$AMR/processed/bakta_vs_bakrep_validation/` | `engine/genomes/scripts/validate_bakta_against_bakrep.sh` | the decision to annotate BakRep-less genomes with our own run | — (evidence only) |
| `$AMR/processed/paeruginosa/ani/{psa_heldout_max_ani_to_train,psa_nn_lookup_baseline}.csv` (+ `psa_heldout_split_ids.txt`) | `skani dist` (job `41644484`) → `engine/splits/holdout_lookup_baseline` | the ANI-thinning threshold decision; how much of §3.6's random-holdout AUROC is clonal lookup | — (evidence only). ⚠ Tied to the ST155 split tables: rebuild the splits and these describe a holdout that no longer exists. The 599 MB pairwise TSV behind them is **not** kept (`hpc-work` scratch, swept) — it regenerates in ~10 min on 32 cores |
| `$AMR/processed/paeruginosa/mic_bands/<drug>_mic_bands.csv` + `mic_band_summary.csv` | `apps/pa/mic_distance_bands` over `ast_tests_called.parquet` + `eucast_v15_breakpoints.csv` | `apps/pa/holdout_error_by_mic_distance`; the exclude-vs-multi-class-head decision | — (evidence only). Rebuilt if the breakpoint table or the labels change |
| `$AMR/processed/{protein_sequences,esm}_with_pseudogenes/<Sample>_*` | `apps/pa/scripts/build_pa_embeddings_with_pseudogenes.sh` (extractor `--include-pseudogenes`) | Nuna PsA build; PsA integrated gradients; the rung-2 re-score on it (§3.9) | Every Nuna family assignment and attribution made on it (row order = `flat_index`) |
| `$AMR/tools/ardap/<code sha7>_db<db sha7>/` (+ `PROVENANCE.txt`) | `apps/pa/scripts/install_ardap.sh` | the ARDaP run driver (§3.9) | Every ARDaP call made with it — the database pinned there is the catalogue |
| `$AMR/raw/card/v<release>/` (`localDB`, `card.json`, `README.txt` with md5s) | `apps/pa/scripts/card_rgi_pa.sh setup` (CARD's latest release, `rgi load --local`) | every RGI run (§3.10) | Every RGI call made with it — the release is the catalogue |
| `$AMR/processed/card_rgi/v<release>/<Sample>.rgi.{txt.gz,run.json}` (keyed by BioSample, shared across organisms) | `engine/ref_catalogues/card_rgi` (`card_rgi_pa.sh submit`) | `card_rgi collate` | That genome's row of `rgi_calls.parquet`; a run is redone only if its contigs md5, CARD or RGI version or flags change |
| `$AMR/processed/paeruginosa_cabbage_v2/card_rgi/rgi_calls.parquet` (+ `rgi_genomes.csv`, `manifest.json`) | `card_rgi collate` | `engine/ref_catalogues/card_rgi_ceiling` (§3.10) | Every PsA CARD ceiling. Label-free: a new split does **not** invalidate it |
| `$AMR/processed/paeruginosa_cabbage_v2/card_ceiling_psaonly_v2/` (`<drug>/card_determinant_lr_*`, `card_ceiling_scores_*`, `card_ceiling_summary.csv`, `ft_vs_card_ceiling.csv`) | `card_rgi_pa.sh ceiling` (`card_rgi_ceiling` → `apps/pa/compare_card_ceiling_to_ft`) | §3.10's numbers | Every §3.10 number. **Superseded whenever `cross_species_psaonly_v2/splits` or its models change** — rerun `card_rgi_pa.sh ceiling` |
| `$AMR/processed/paeruginosa_cabbage_v2/determinant_landscape/` (6 CSVs + `manifest.json`) | `apps/pa/determinant_landscape` | `apps/pa/RESISTANCE_DETERMINANTS.md` (§3.10) | Its tables only. **Label-free except `resistance_by_st.csv`**, so a new holdout does not invalidate it — a relabel does |
| `$AMR/processed/psaonly_mic/intervals/<drug>_mic_intervals.csv` (+ `mic_interval_summary.csv`, `mic_interval_conflicts.csv`) | `engine/ast_labels/mic_intervals` over `paeruginosa_cabbage_v2/ast_tests_called.parquet` + `cross_species_psaonly_v2/splits` | `finetune_amr --mic-table` (arms 0′, A, B) and `apps/pa/collect_mic_arms` | Every MIC arm. ⚠ Its cohort is the split tables': rebuild those and this is stale. Pinned per run by the md5 printed in each task's log |
| `$AMR/processed/psaonly_mic/arm0_validate/<drug>_validate_scores.npz` | `engine/finetune/score_split` via `train_pa_mic_models.sh arm0-validate` (inference only over the incumbent's surviving `checkpoint-<step>`) | `apps/pa/collect_mic_arms --validate-scores`, to fit arm 0's logit temperature | — (calibration only). Without it arm 0's tempered calibration is NaN, never its raw number |
| `$AMR/processed/psaonly_mic/models/<arm>/<drug>/{results.json,eval_scores*.npz,mic_sigma.json}` | `apps/pa/scripts/train_pa_mic_models.sh submit` → `finetune_amr --mic-objective` | `apps/pa/collect_mic_arms` → `models/mic_arm_metrics.csv` | — (results). The npz carries `mu`, `lo`, `hi` and `sigma` beside the usual `y_true`/`y_prob`, so existing readers work unchanged |
| `$AMR/processed/paeruginosa/mic_bands/error_by_distance/{error_by_band,near_vs_far,error_concentration,conditional_logit,per_drug_vs_auroc,per_drug_correlations,leave_out_ceiling}.csv` | `apps/pa/holdout_error_by_mic_distance` over `models/<drug>/eval_scores*.npz` + `results.json` | [`docs/holdout_clonality_and_label_noise.md`](docs/holdout_clonality_and_label_noise.md) | — (evidence only). ⚠ Tied to **these** checkpoints and **these** split tables: retrain or re-split and every row is stale |

**`catalogue_ceiling_panel.csv` is reproducible.** It was hand-assembled once, which was itself the
defect this file exists to prevent; `engine/ref_catalogues/build_ceiling_panel` now regenerates it
byte-for-byte from the per-drug CSVs, and the checked-in panels are that command's output (verified:
re-running is byte-identical, and the values differ from the hand-made ones by at most one float64
ULP). It **requires** `--estimator` to be declared and refuses a `deployment_holdout` claim over data
carrying a non-zero spread — so the TB ceiling cannot be relabelled `current` to make a comparison
look like-for-like:

```
python -m bacpredict.engine.ref_catalogues.build_ceiling_panel \
  --ceiling-dir <…>/train_kleb_ast/card_ceiling --catalogue card --grain allele \
  --estimator deployment_holdout --status current \
  --out-csv src/bacpredict/visualisations/kp/catalogue_ceiling_panel.csv
```

**Split-table ↔ deployed-holdout equivalence: verified for all 32 drugs, 0 mismatches.** The weak
form is `n_samples` == the split-table holdout row count. For ertapenem and colistin — the two the
§3.3 comparison rests on — **set membership was verified identical**, which is the form that actually
licenses a paired test. Count equality is necessary, not sufficient: extend the membership check to
each drug as its `eval_scores.npz` lands in the fan-out.

---

## 5. Shared infrastructure

**Cluster.** **EBI Codon is the working cluster; CSD3 is not usable** (David, 2026-12-07) and Isambard's allocation
ends 2026-12-10. **The user says which each session.** Per-cluster detail is in `~/.claude/cluster_ebi_codon.md`,
`~/.claude/cluster_uohpc.md` and `~/.claude/cluster_isambard.md` — do not duplicate it here.

**Codon (2026-12-08, branch `run-on-codon`).** Profile `~/.bashrc.d/codon_env.sh` sets every root and cluster flag
below; checkout `~/workspace/BacPredict`; venv `/nfs/research/jlees/abelson/sw/venvs/bacpredict` (Python 3.12.16,
torch 2.10.0+cu128, transformers 4.57.6 — `uv sync --frozen`, job 49926755), linked as `.venv`; pinned Bacformer and
ESM-C in `$HF_HOME` = `/nfs/research/jlees/abelson/hpc_work/cache/hf` (job 49926756). CPU and GPU smokes pass
(jobs 49926757; 49926758 on an **A100 80GB PCIe**, 49928432 on an H200). How to run a job there, and the submit
rules that differ from CSD3 (no GPU partition named; ≤ 4 h schedules at once): `setup/codon/README.md`. Where each
dataset landed: `/nfs/research/jlees/abelson/DATA_MAP.md` (the copy's record, not repeated here).

⚠ **Codon's GPU cap is per ACCOUNT, and the account is the whole group's.** QOS `gpu_queues` sets
`MaxTRESPerAccount = cpu=205, gres/gpu=16, mem=2400G` (`sacctmgr show qos gpu_queues`, read 2026-12-12): at most 16
GPUs across every running GPU job of account `jlees`, whoever submitted it and whichever GPU type it asks for. A job
over the cap pends with reason `MaxGRESPerAccount`, however short its wall. Read 2026-12-12 23:50 UTC: all 16 were
held by this user's own Nuna arrays, so a 5-minute BacPredict smoke waited behind them. Every GPU estimate for work
here has to be divided across whatever else the account is running.

⚠ **A many-threaded job over a large shared heap can stall on Codon in the kernel's automatic NUMA balancing, and `numactl --localalloc` removes it.** pp-sketchlib's distance stage for E. coli / Shigella (38,717 genomes, 48 threads) froze twice at ~100 % system time with ~44,000 minor faults per second per thread (jobs 52778552, 52792931). Three variants run side by side: under `--localalloc` no system time and the job finished in 18:52 (user 51,159 s, system 60 s, peak 72 GB — `$BACPREDICT_LOGS/ecoli_shigella-neighbours-sketch-52801383.out`); 16 threads without it, 36 % system; `OPENBLAS_NUM_THREADS=1` without it, 99 % system. `run_psa_genome_neighbours.sh sketch` now runs under it by default (`NUMACTL`). A job in this state shows `RUNNING` and writes nothing; `ptrace` is blocked on compute nodes, so read user against system time from `/proc/<pid>/task/*/stat` through `srun --jobid=<id> --overlap`. Method in `~/.claude/cluster_ebi_codon.md`.

**Data roots.** Code resolves the root through `bacpredict.engine.config.resolve_data_root()`
(`--data-root` → `$BACPREDICT_DATA_ROOT` → `$SCRATCHDIR` → CSD3 path → error).

| Cluster | Root |
|---|---|
| CSD3 | `/home/dca36/rds/rds-floto-bacterial-4k08a2yyQLw/david` (referred to as `$R`) |
| CSD3, multi-species AMR (§3.6) | `$R/amr_prediction` (referred to as `$AMR`; `$BACPREDICT_AMR_ROOT` overrides it; its scripts do not read `$BACPREDICT_DATA_ROOT`) |
| Isambard | `$SCRATCHDIR` = `/scratch/u6fp/dca36.u6fp` |
| Codon | `/nfs/research/jlees/abelson` (CSD3's `david/` level dropped); `$BACPREDICT_AMR_ROOT` = `…/amr_prediction`, `$BACPREDICT_DATA_ROOT` = `…/bac_ast_prediction` (not copied) |

**Cohorts — never write a bare count.** Three different numbers exist per organism and they mean
different things:

| Organism | Canonical AST cohort | Deprecated (May) | Embedding superset |
|---|--:|--:|--:|
| Kp | **7,088** | 6,838 | 9,724 |
| TB | **36,692** | 36,684 | 38,257 |

The canonical cohort lives under `$R/bac_ast_prediction/`. **`$R/processed/` is the deprecated May
tree** — the TB ceiling was built there, which is one of its four defects.

**Assembly resolution on CSD3.** TB resolves unchanged. **Kp does not** — there is no flat BioSample
directory and `raw/assemblies` is GCA-keyed whole-*Klebsiella*. Use
`raw/assemblies_file_list.tsv` (`Sample<TAB>path`, already the right format) → 7,080 of 7,088.

**Tests.** `uv run pytest tests/` is the gate — run it rather than trusting a number here. (A count was quoted twice in this file and was wrong both times; it moves with every commit, which makes it exactly the kind of fact that does not belong in a state document.) `tests/docs/` additionally enforces the conventions in §0.

---

## 6. Decisions of record

Dated, and harvested from the agent-memory snapshot in
[`docs/_archive/memory_snapshot_2026-08-14/`](docs/_archive/memory_snapshot_2026-08-14/) before that
directory was consolidated. Several of these existed nowhere else.

### Data-safety guards — losing these causes destructive mistakes

| Date | Decision |
|---|---|
| 2026-08-13 | **`min_size` stays 100** for the invasion lineage clusters. The `min_size=50` variant (17 clusters; moved `other` from 45% to 38%) was measured and **dropped as not worth the complexity**. `lineage_clusters_min50.*` was deleted — **do not regenerate it**. |
| 2026-07-24 | **git-rm scope for contaminated ladder tables.** Untracked auto-generated `visualisations/**/*_amr_ladder_table.csv` **regenerate freely**. The tracked curated publication tables — Kp `azithromycin_card_ladder_table_family.csv`, `azithromycin_card_ladder_family.png`, the `card_esm_vs_ft_*`/`esm_vs_ft_*` chain; TB `rif_ladder_table.csv`/`.md`, `rifampicin_ladder_barplot.png` — are hand-assembled from other code paths. **Confirm the scope with David before deleting any of them.** The label-blind rungs are clean — keep. |
| 2026-08-13 | **Keep `mash_lineage_clusters.tsv`** for the methods comparison. |

### Statistical method

| Date | Decision |
|---|---|
| 2026-12-18 | **A mobile-element hit is a causal candidate, not a dismissal.** An IS carries an outward-facing promoter and can interrupt a repressor's or a porin's; an element inserting at the same site across genomes **is** a resistance mechanism. The IS6100 transposase (node 6262) and *intI1* are carried as candidate causal beside the co-resistance reading, and are never written up as markers as though that were settled. The test that separates the two is insertion-site consistency across lineages, via Nuna's flanking nodes — not yet run. See §3.11. |
| 2026-12-17 | **Gene-subset arm: no further seeds of the pooled-mean fine-tunes; the second-stage (stacked) estimator is the line of work.** David: *"I do not think we need more seeds … The second-stage estimator is clearly what we need to work on. So, yes, we will run the above."* The estimator's own choices (what stage two is trained on, its penalty) are not yet agreed — §3.11. |
| 2026-12-17 | **Two-layer gene head: the estimator's choices, agreed with David.** Layer 1 ridge, one head per Nuna node, cross-fitted on train; layer 2 on raw logits, fitted on train, **ridge first, then lasso as a second sub-phase**, elastic net only if they disagree. Layer-1 C fixed at 0.01 for the initial run, then swept (0.001, 0.1, 1) **before the model is judged**; both strengths chosen on validate. Nodes: **train** prevalence above 1 % (David: *"I wouldn't bother with 7,729. I would do all, but limit to nodes with 1% in first instance"*), the floor being for cross-fitting, not memory. Joint model afterwards: **gene-level penalty only** (group lasso). Penalties are written *ridge* and *lasso*, and the levels are *layers*, not stages (David). Design: `apps/pa/gene_subset_prediction_methods.md` §14. |
| 2026-12-18 | **IG variant-group screen v0.5 is the method of choice for every organism.** Three decisions by David, in order: the effect size is the **geometric mean of the upper arm**, not its arithmetic mean (*"Using the kMean as the effect size is very biased"*); the node universe is **restricted to prevalence > 95 %** before the screen runs, not normalised within band (*"Just restrict whole analysis to > 95% prevalence"*); and the floor is **p50**, not p95 (*"The 3 hits is purely an artefact of our cutoff of p95 … I think we can use a cutoff of p50"*). Hits are ordered by the **Fisher p**; the geometric mean is reported beside it as a *magnitude*, with the within-ST Mantel–Haenszel OR as a diagnostic that gates nothing. **AUROC of attribution against R/S was built and dropped** — it restates the evidence (ρ 0.764 against −log10 p) and cannot see a bimodal division (*"I've changed my mind on auroc. Lets drop it."*). `--effect-size mean --floor-percentile 95` reproduces v0.4; `--transform none --arm-floor 4 --min-carriers 16` reproduces v0.3. Evidence and numbers in §3.9; argument in `results/IG_attribution/ig_attribution_variant_group_method.md`. |
| 2026-12-18 | **Two-layer gene head: layer 2 is a lasso, and the joint group lasso is parked** (David, at Checkpoint 2). No elastic-net mix beat the lasso at layer 2, so the elastic net is closed. The joint group lasso over 14,007 genes read below the two-layer lasso and is harder to interpret; a ridge term inside its blocks and a presence/absence group lasso are **not** being run. The two-layer head is the model the causal investigation works from. Figures in §3.11. |
| 2026-12-17 | **"Synergism" is the word for the within-class dependence component of a two-gene gain** (Hamilton 1987; the same quantity as enhancement), and *gyrA* – *gyrB* synergism for ciprofloxacin is a finding of record: +0.0217 of +0.0405 on the ESM holdout, by a within-class permutation null. David: *"It is used in the maths literature and fits with how biologists think of it."* It is measured as synergism of predictors; whether the mutations' effects are synergistic or substitute for each other is open and parked — §3.11. |
| 2026-12-16 | **The thinned-cohort training programme is cut to MIC interval only, k 6 only, and arm ii is banded at odds 2.** David: *"We can't run null, k 4 and k 6. It is too much on the GPU."* · *"Agree, arm ii (PsA + Acinetobacter) should be balanced at odd 2 as well."* · *"focus on one of binary or mic models. Lets do the mic. And do k 6. And consider just doing two drugs first, rather than 4."* The binary arm is not trained on the thinned cohorts; k 4 and the unthinned null are not trained. **The cost is that nothing separates thinning from cross-species *within* the cross-species cohort** — the dropped null was the only arm that could. The ladder that remains is PsA unthinned → PsA k 6 → Pseudomonadales k 6 banded → full k 6 banded, all scored on the same 1,507-genome PsA holdout, and it measures cross-species gain under thinning. Arm ii is banded because as built its species-only AUROC reached 0.683 on meropenem, past the 0.66 David set when he rejected the band of 3. Costed in §3.11: **428 GPU-h central for four drugs, 896 at the 40-epoch ceiling**; mero + cipro 244 / 512. Which two drugs is open. |
| 2026-12-15 | **Cross-species balancing is a band on the resistance ODDS of width 2, not on the rate.** With the reference's odds `o`, a species is left alone while its own odds lie in `[o/2, o*2]`, and one outside is thinned only as far as the nearer edge; the reference is never thinned. The strict 2026-11-25 rule is `band = 1`. David: *"it should be 2:1 odds ratio, not strict ratio… the model can only get to auroc of 0.66 on any one species… it will do better actually focussing on causes. So the gain of a large number of samples is worth it."* **Odds, not rates, because a band of rates saturates** — at a reference rate above 1/3, `p * 2 ≥ 1` has no ceiling and not one resistant genome is ever dropped. **Width 2, not 3**: 3 adds +11 % more rows but carries species-only AUROC to 0.677 on ceftazidime, past the 0.66 David set as the most species identity may be worth; 2 holds every cell at 0.571–0.635. David, confirming: *"The extra data is small and the extra to auroc is large."* `--rate-band` is kept in the code for reproducibility only. |
| 2026-12-15 | **Early stopping is 12 epochs, evaluated once per epoch** (David: *"In general, in my view the early stopping should be 12 epochs. Long."*). This replaces each comparator's step-based rule wherever it is applied. It forces arm iii onto the long-wall `gpu` partition: five of its twelve runs have an epoch longer than one 4-hour `short_gpu` link, so a chained run would be killed before it ever wrote a checkpoint. |
| 2026-07-19 | **Do not net out lineage.** The exercise is **raw AUROC recovery**. |
| 2026-07-19 | **Non-coding rung = core region** (prevalence ≥ ~0.9), carrier / zero-imputed embedding, **not** presence. Select the best across `upstream ∪ per_unit`; parcel = `baclm_reembed`. The selection band must include core up to 1.0, plus an `n_pos` floor (~20–50) to kill low-n CRISPR artifacts. |
| 2026-07-21 | **The gene rung was mathematically wrong, not merely suboptimal** — selected by carrier-only AUROC but zero-imputed into a *linear* head, so a low-penetrance gene becomes a mostly-zero block the model reads as "no contribution", and concat can *degrade* against FT-mean. Fixed by hard-failing without an imputed ranking. |
| 2026-07-21 | **Screens run imputed AND non-imputed**, in separate plots, with a carrier-vs-imputed density comparison. Not one or the other. |
| 2026-07-16 | **The plain LR fits on train+validate** (it needs no early-stop set) and tests on the untouched **evaluate** split — for both coding and non-coding, so the figure carries one consistent metric. |
| 2026-08-05 | **Keep the carrier-only catalogue comparison; relabel it as a within-carrier question.** The panel had compared an all-sample presence one-hot against a carrier-only embedding LR, so penetrant HGT genes went single-class and showed a blank bar — an artifact, not model failure. |
| 2026-07 | **CARD is the default Kp ceiling; Kleborate is a retained comparator.** This reversed the earlier "Kleborate alone" decision. |
| 2026-08-13 | **Youden on the holdout, one convention for both arms** — with the optimistic-bias caveat stated wherever sens/spec/balanced accuracy appear. |
| 2026-08-13 | **Exclude the `other` cluster from the permutation null** (drop those samples rather than un-shuffling them). The paired real run must be scored on the same subset. |
| 2026-06-26 | **`gene_array_lasso`: groupyr → skglm**, on a user-authored plan. Absence encoding = **zero embedding block** (sparse CSR, never stored); do **not** mean-impute. **Grouping must be a swappable input** — never hard-wire Panaroo into the estimator. Memory levers ranked: CSR sparse → float32 (validate) → warm-started decreasing-alpha path → regrouping → out-of-core last. |
| — | **Kept as a warning:** an earlier unilateral swap to *celer* silently changed the estimator to squared-loss group lasso. That was **wrong and was reverted.** A package change *is* a change of statistical method. |
| 2026-11-18 | **Gene attribution is run on the LOGIT, with each genome's base logit stored beside it.** Attributing `sigmoid(logit)` directly is what the published Bacformer code does, and it **saturates**: 1,895 of 4,242 Salmonella genomes came back with zero attribution variance, contributing nothing. Our two models are more confident still. Storing the logit shift loses nothing because `delta_probability()` reconstructs the bounded −1..1 probability score exactly, so one run yields both scales. |
| 2026-11-18 | **Attribution's primary statistic is per-genome-normalised \|attribution\|; resistant-vs-susceptible per gene is secondary.** David's choice. Per-genome normalisation also makes the logit and probability scales interchangeable for ranking. Zero-variance genomes are **counted and reported**, never silently zeroed — that count is the saturation diagnostic. |
| 2026-11-26 | **Predicting MIC means a censored estimator, not least squares.** A reported MIC is an interval — `≤`/`≥` bound it on one side, and even an exact `= X` means "growth at X/2, none at X" on a doubling ladder. 18.7–45.4 % of PsA tests per drug are censored. The estimator is an **interval-censored Gaussian (Tobit) likelihood on log₂ MIC** in dilutions from the EUCAST R breakpoint; a bare R/S call is the open interval on its side of the breakpoint, which makes **binary cross-entropy the all-censored special case of the same loss** (verified bit-for-bit, `tests/engine/finetune/test_censored_mic_loss.py`). Point imputation is kept **as the comparator** (arm A), not as the method: on known-truth simulation it recovers ~0.58 of the latent MIC scale while its AUROC stays within 0.005 of the censored fit's, so the harm is invisible to AUROC and shows only in the call and the calibration. |
| 2026-11-27 | **The MIC arms are assessed on three read-outs, in order: (a) the R/S call as AUROC, (b) accuracy on the MIC scale against a point model, (c) the same allowing ±1 dilution.** (a) is the primary question and the one the experiment exists to answer — does training on the MIC predict the *call* better than training on the call. (b) is the comparison against arm A and against Maciek's published frozen point model, and needs a correlation **and a slope** added to `mic_agreement`, plus his predictions on our holdout; slope is the discriminating statistic because an attenuated model keeps its correlation. (c) runs only after (a) and (b): essential agreement is the field's convention but a fudge that scores as correct what a clinician would reject, against a ceiling that is the assay's own reproducibility — i.e. exactly what σ was set to — so it flatters every arm by construction. Rationale and references: [`apps/pa/CLAUDE.md`](src/bacpredict/apps/pa/CLAUDE.md). |
| 2026-11-28 | **σ is fixed at 0.5 dilutions during training, not learned, and the alternative runs as its own arm.** σ is set to the reproducibility of the MIC *measurements this cohort is built from*. The published PsA figures that give 0.4 are **within-laboratory** ([*AAC* 2021](https://journals.asm.org/doi/10.1128/aac.00640-21) EA ≥ 90 % → 0.430; [digital-dispense BMD](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8080699/) EA = 92.7 % → 0.394), but `mic_intervals` pools amr_gnn_nguyen2026, cabbage_v2, PATRIC, puffin and NCBI_antibiogram, so the spread that matters is **between-lab** (David, 2026-11-28). Two published lines give it: a multicentre study reports PsA EA of **83.3 %** across sites by CLSI reading ([PubMed 39745470](https://pubmed.ncbi.nlm.nih.gov/39745470/)) → σ = **0.512**; and *AAC* 2021 reports **interlaboratory differences averaging up to ~0.65 log₂ MIC**, with strains varying between labs but not within one → σ 0.460–0.576 as an upper bound. Bracket ~0.46–0.58, point estimate 0.512, so **0.5**; it decomposes as within-lab 0.40 ⊕ between-lab 0.30 and round-trips to 84.3 % EA against 83.3 % measured. **0.4 stays defensible for single-source data, so it runs as `censored_interval_sigma04` rather than being argued about** — `--mic-sigma` makes the scale a run parameter. ⚠ Every figure here is from an abstract or snippet; **read the full texts before this reaches a methods section**. ⚠ This is **measurement reproducibility, not the model's residual SD**, which arm A's validate re-fit measured at **1.74–2.49 dilutions**: holding σ at the measurement scale is a weighting choice, not the MLE, and what remains unexplained is what the re-fit reports. Setting σ to the true residual would flatten the loss until the open-ended bare-call cells outvote the exact ones (1.8×10⁴× at σ = 0.5 vs 2.6× at σ = 2.0), washing out the dilution structure the experiment exists to test. It is **fixed** because μ and σ are jointly non-identified: a bare R/S call's likelihood is `Φ(±μ/σ)`, invariant under scaling the pair, and those are 20–40 % of cells; AdamW's scale-free update then marches the flat valley (measured: σ → 2.5×10⁵ on PsA amikacin, NLL flat, all five drugs). This is also the standard identification constraint for an ordered probit. **The validate re-fit is unchanged** — it holds μ fixed, the only condition under which σ *is* identified. Consequence: Stage B's `--max-loss` for the censored arm is 0.45, because a width-1 exact cell floors at 0.3817. |
| 2026-11-29 | **σ = 0.5 is confirmed as the scale to report; the sweep closed the question rather than reopening it** (David, 2026-11-29). The 2026-11-28 decision set an explicit test: if a looser σ wins, the loss wants a scale near the model's own residual (1.77–2.35 dilutions) rather than the assay's, and the argument reopens. Five points were run — 0.4 / 0.5 / 0.6 / 0.75 / 1.0, one SHA, identical but for the scale. **AUROC peaks at 0.5 and is flat from 0.6 upward**: mean over the four drugs with all five points 0.8608 / 0.8556 / 0.8541 / 0.8540 / 0.8497 for σ = 0.5 / 0.75 / 1.0 / 0.6 / 0.4, so σ = 1.0 is mid-pack and not a step toward the residual; σ = 0.5 beats it by **+0.93 pp** mean (4 of 5 drugs) and is per-drug best on 3 of 5. **MIC slope and essential agreement agree** (0.5895 and 0.6536, both best at σ = 0.5). ⚠ **ECE dissents, monotonically** — σ = 1.0 is best-calibrated on all five drugs before *and* after the validate re-fit (0.0432 vs 0.0650), and this is **not adjudicated**: σ *is* the temperature for a MIC arm (`P(R) = Φ(μᵢ/σ)`) while the BCE arms get a fitted one, so a looser σ buys softer probabilities whether or not it fits better — but the re-fit should neutralise that and only partly does. **Reporting σ = 0.5 is therefore a decision taken on discrimination and MIC-scale recovery, with the calibration read-out dissenting and recorded as open.** ⚠ One seed per cell, and σ = 0.6 / 0.75 / 1.0 sit within 0.2 pp of each other — indistinguishable from one another at this resolution, though not from σ = 0.5. Numbers: `psaonly_mic/models/mic_arm_metrics_sigma_sweep.csv`, §3.8. |
| 2026-11-26 | **Calibration is fitted the same way in every arm, or the comparison credits the estimator with the scaling.** The MIC arms re-fit σ on validate; a binary arm has no σ, so it gets the exact analogue — a **logit temperature** fitted on the same split (Guo et al. 2017, from recall). Like σ it is monotone in the score and crosses 0.5 where the score does, so it cannot move AUROC, AUPRC or the R/S call; it recovers injected over-confidences of 0.4/1.0/2.5 to within 5 % (`tests/engine/finetune/test_censored_mic_loss.py`). **Every arm reports calibration twice** — `*_raw` from the model's own probability, `brier`/`ece` after the validate-fitted scale. An arm with no validate scores reports the tempered figures as **NaN**, never its raw numbers. Storing only `y_prob` would not have sufficed: float32 `sigmoid` saturates to exactly 1.0 from a logit of ~17, so the raw score is saved as `score` in every npz. |
| 2026-11-26 | **σ is re-fitted once, on *validate*, at the selected checkpoint — never on train, never on holdout.** David's correction to the first design, which read it from holdout (leakage). Train would inherit the weights' own over-confidence. Re-fitting one scale parameter on held-out data is temperature scaling, and it is safe because σ provably cannot move a ranking metric: `P(R) = Φ(μ/σ)` is monotone in μ and crosses 0.5 at μ = 0 for every σ, so AUROC, AUPRC and the R/S call are identical whatever σ is. **Checkpoint selection stays `eval_auroc` for every arm**, so the comparison varies the objective and not the stopping rule. The training σ is kept and reported beside the re-fitted one, so the size of the correction is on the record. |
| 2026-11-18 | **A within-lineage repeat of the R-vs-S contrast is what licenses any causal reading of attribution.** A determinant signal survives stratification by TB lineage / Kp sublineage; a lineage marker collapses. Until it is read, attribution is descriptive only. This is why the cohort is stratified on lineage at selection time rather than sampled at random. |

### Embedding and representation

| Date | Decision |
|---|---|
| 2026-12-01 | **AMR fine-tunes train in bf16 master weights, never fp32.** Measured on TB rifampicin: **+0.0743 holdout AUROC** (0.9672 vs 0.8929) under an otherwise identical 35,000-step schedule, pinned base revision, and the byte-identical 7,127-genome holdout (§3.1). **The mechanism is deliberately not being pursued** — an fp32 arm with 152 LayerNorm gains frozen reads 0.8905, recovering none of the gap, so the regularisation hypothesis is refuted and the question that mattered is answered. **Current PsA / CABBAGE / MIC work does not repeat the fp32 condition:** `precision` defaults to `"bf16"` in both `run()` and the arg parser, `finetune_amr_array.sh` passes `--precision "${PRECISION:-bf16}"`, and no launcher in the tree sets fp32 outside `train_rifampicin_precision_arms.sh`. |
| 2026-11-29 | **Pseudogenes are included in every future protein build** (David: "It was never my intention in any of our models"). Bakta's `pseudo=True` CDS are fragment ORFs of a frameshifted or truncated gene; the extractor had skipped them since it was written, so such a gene had no embedding row. The switch is `--include-pseudogenes` (extractor, protein CLI, `reextract_proteins`, `check_cohort_store`, the Bakta gate); **its default stays off** so that no store being extended changes protein order under an agent mid-build. **Stores built without pseudogenes** (all of them, to date): PsA v1 and v2, Enterobacterales, Kp (and Nuna's kp-71k, which reads it), TB. The first store built with them is PsA v2's `*_with_pseudogenes` (§3.9). Flipping the default and rebuilding the others is David's to schedule. |
| 2026-07-16 | **Embed regulatory regions both ways** — fragments at bakta-call granularity **and** whole_igr. It is a comparison, not a choice. **Pooling stays mean**, not max or concat. |
| 2026-07-16 | **Name a regulatory region by the gene it sits 5′ of** (`upstream:<gene>`), not by the flanking pair — keeps regions next to hypotheticals and names them as the catalogues do. |
| 2026-07-09 | **Re-embed all non-coding rather than salvaging the current IGR build.** RNA regions embedded **separately**; all other regions as blocks. Un-truncate long regions via overlapping windows and pool; emit a named-RNA index so `rrs`/`rrl` are locatable by name; keep `protein_embeddings`; do **not** re-run ESM or Bacformer. |
| 2026-07 | **The fragment channel needs its own keying scheme and reader — it is not a relabel.** `fragment_*` regions are IGRs split by adjacent RNA or truncation, so they are not cleanly CDS-flanked and the flank-pair namer drops them. Deferred; whole-IGR parity delivered instead. |
| 2026-07-15 | **IGR identity = the ordered 5′→3′ flanking-gene pair.** Best gene / best IGR = single top by own-LR AUROC. |

### Scope and sequencing

| Date | Decision |
|---|---|
| 2026-12-12 | **Training on the thinned cohort — the design** (David). Thin train and validate at sketchlib `prune` k 4 and k 6; leave the test set whole and record `test_thinned`. Binary and MIC interval models on ciprofloxacin, ceftazidime, meropenem and tobramycin, for three cohorts: PsA alone; Pseudomonadales; and PsA + Acinetobacter + Enterobacterales, whose null is the unthinned cohort balanced to PsA's rate. His answers the same day: **the lists are cohort-wide** (clusters drawn over every split together, accepting that test calls helped draw them); **every species is thinned, within its own species**; **the three-order arm is thinned, then balanced**; **PsA trains now and the others when their data lands**, with the three-order cohort sized and costed first so he can choose between re-embedding on Codon and waiting for CSD3. No loss re-weighting. §3.11. |
| 2026-12-12 | **The cluster graph is constrained by the call, by pruning** (David): an edge to a genome with a different call is dropped, and the concordant neighbours behind it are kept. Not Nuna's ρ rule of halting the walk at the first discordant neighbour, which was run beside it and thins far less. Within-cluster concordance is then 1 by construction, so `reduction`, `neighbour` and the singleton count carry the information. Per drug, over that drug's called genomes. §3.11 |
| 2026-12-12 | **The CPM sweep goes down in k, not in γ** (David): k 5 and 10 at γ 0.80, Bacformer and sketchlib both, after γ 0.80–0.95 moved almost nothing and every k 15/30 setting thinned past the 10–50 % target. Each sweep writes to its own `SWEEP_OUT_DIR`. §3.11 |
| 2026-12-12 | **γ is closed as a parameter for this work**, on measurement rather than preference: at k 4 and k 5, sketchlib `prune`, all ten drugs, γ 0.85 and 0.90 reproduce the γ 0.80 partition byte-identically (240 rows and 40 per-genome files compared, zero mismatches). With the earlier γ 0.95 sweep and the k 6 run at γ 0.70, nothing in 0.70–0.95 moves the clustering. **k and the keep rule are the only levers.** §3.11 |
| 2026-12-12 | **Two more Step 1 arms, at a 95 % penetrance cut** (David): Bacformer mean over families < 95 % (arm g) and ≥ 95 % (arm h), beside the 99 % pair. The cut is a property of the genome-means directory, so each cut is its own directory and `--means-dir` is given once per cut. §3.11 |
| 2026-12-11 | **PsA training cohort: thin it by CPM over genome embeddings, choosing how hard from within-cluster R/S concordance** (David). PsA only; no loss re-weighting; aim for 10–50 % thinning, preferring less; the split is redrawn after thinning, so the ST-disjoint split is not locked in. Step 1 is nearest-neighbour concordance under six measures (sketchlib all/accessory/core, Bacformer mean all/≤ 99 %/> 99 % penetrance); Step 2 a CPM sweep on a mutual k-nearest graph (k 15, 30; γ 0.80–0.95), Bacformer beside sketchlib; Step 3 a per-drug graph cut where the call switches. One drug (meropenem) first. Combining rule for sketchlib core + accessory: each ÷ its cohort max, then Euclidean (PopPUNK's scaling; David's pick). §3.11 |
| 2026-12-07 | **EBI Codon is the working cluster** (CSD3 not usable). **Envs live in `/nfs/research/jlees/abelson/sw`** — the group's `/hps/software` fileset is full and no space is being requested. CSD3's envs were never copied; every env is rebuilt from the repos' locks. David, 2026-12-07. |
| 2026-12-10 | **One line of history: `run-on-codon`** (David: *"We were all supposed to be on run-on-codon. ALL."*, and, asked whether to move BacPredict onto it with the shared checkout's unpushed commits, *"Yes"*). `run-on-codon` already held `main` and every remote branch; the local `refactor/consolidate-engine` tip's 14 unpushed commits were already on it (12 by patch, the two `PROJECT_STATE.md` commits of 2026-11-20 and 2026-11-26 reworded into §3.8) and that tip is archived as tag `archive/refactor/consolidate-engine-local`. `CLAUDE.md` §0.5 now names `run-on-codon` where it named `main`; `~/developer/BacPredict` checks out `run-on-codon`. Then (David: *"archive and remove … they should be off the tree"*) `run-on-codon` became GitHub's default and every other branch — `main`, `refactor/consolidate-engine`, `feat/mic-censored-regression`, `dev`, `restructure/flatten-to-task-folders`, `task5/defense-predictor`, `claude/unitig-amr-bacformer-comparison-y1xvch` — was tagged `archive/<branch>` at its tip (each tag checked equal to the branch on GitHub first) and removed. ⚠ CSD3's `/home/dca36/workspace/BacPredict` is on a removed branch and moves to `run-on-codon` when CSD3 is next reachable. Supersedes the 2026-11-29 one-line-`main` row and the 2026-12-07 exception below. |
| 2026-12-07 | **The Codon port works on a branch, `run-on-codon`** (from `origin/main`, which was checked to contain every other remote branch), not on `main` — an exception to the 2026-11-29 rule below for this stage. The PsA attribution agent branches from it. Merging to `main` is David's call. David, 2026-12-07. |
| 2026-12-07 | **Attribution on Codon writes new sub-folders; CSD3's attribution directories are left untouched**, to be combined later. Resuming one on Codon would recompute every genome: `gene_attribution.same_inputs` compares the absolute store and checkpoint paths each output records. The combine step must map those paths. David, 2026-12-07. |
| 2026-11-29 | **One line of history: `main`.** The two live lines (`refactor/consolidate-engine`, `feat/mic-censored-regression`) were merged — not rebased, because `results.json` files and this file cite their SHAs — and `main` fast-forwarded to the merge. Every agent works in its own worktree detached at `origin/main`, rebases only its own unpushed commits, and pushes `HEAD:main`; never a force-push. The shared checkouts are run from, not developed in. Mechanics: `CLAUDE.md` §0.5. David, 2026-11-29. |
| 2026-07-21 | **GBDT accessory concat is deferred to its own plan** — its own subpackage (not `engine/concat`) and its own output folder. |
| 2026-07-30 | **Cluster migration: keep the laptop bridge** (no Globus). **Prove the headline first**, in parallel with the transfer. **Move baclm-coding too.** The frozen Bacformer store is **not** tape-only, so transferring it directly saves ~50 GPU-h. |
| 2026-08-11 | **Do not use BacLM's SDPA fallback — too slow.** flash-attn can never load on CSD3 (glibc 2.28 against wheels built for 2.32). Port to Isambard, embed there, bring the store back. A stop-gap, **demoted to the last job**. |
| 2026-07-24 | **Target architecture: a clean-core `segment_amr_lr`** — one segment-type parameter, routed through the single `holdout.py` resolver and one fit/score primitive, then delete the duplicates. **Not a greenfield rewrite.** The leaks recurred because of accreted merge/split code and overloaded "gene" vocabulary. |
| 2026-07-21 | **Short CPU array jobs take a tight `--time`**, not the "be generous" default. |
| 2026-11-18 | **captum must be pinned `>=0.9.0`.** captum **0.8.0 pins `numpy<2.0`** and silently drags the whole shared environment back to numpy 1.26 (taking zarr, scanpy and rich down with it) — measured here: a `uv sync` downgraded the shared `.venv` before it was caught and reverted. 0.9.0 drops the pin and locks as a purely additive 20-line change. The venv is shared by several concurrent agents, so this is not a local inconvenience. |

### Multi-species AMR

| Date | Decision |
|---|---|
| 2026-11-18 | **Label rule, every species:** EUCAST v15.0 from the MIC — resistant iff MIC > the R breakpoint, "I" counts as S. A censored MIC that straddles R is dropped, not rescued by the source's call. A test with no MIC keeps the source's own R/S. Portal MICs with no unit recorded (not disk tests) are called as mg/L ("MIC first"). |
| 2026-11-18 | **One ten-drug panel for PsA and Enterobacterales:** ciprofloxacin, ceftazidime, meropenem, tobramycin, amikacin, imipenem, piperacillin-tazobactam, aztreonam, levofloxacin, cefepime. Gentamicin (no EUCAST PsA breakpoint) and colistin dropped; ceftazidime-avibactam and ceftolozane-tazobactam deferred. |
| 2026-11-18 | **Holdout:** one MLST ST with ≥50 genomes, held out zero-shot, alongside other holdouts. Built by `engine/splits` like every other split. |
| 2026-11-18 | **An even genome surface, for publication.** Shovill for every genome assembled from reads, including the 195 Khaledi et al. genomes that NCBI already holds assemblies for. AllTheBacteria assemblies (themselves shovill) where they exist, including the undocumented 2026-09 batch. One Prodigal 2.6.3 run with Prokka's flags on every genome, then `mlst`. Genomes that fail the species check are excluded. RNA-seq-only and ONT-only BioSamples are dropped (shovill is short-read only). Reads under 10× depth are not assembled. New pixi env (bioconda shovill / mlst / prodigal 2.6.3) approved. |
| 2026-11-18 | **ESM-C embeddings are stored in bf16** in a new project_k store. They are computed in bf16, so this is lossless and halves the store. It does not bear on the bf16 attribution finding in §3.1, which concerns the model's logits, not its stored inputs. |
| 2026-11-18 | **Later experiments, not the primary test:** benchmark on AMR-GNN's own cuts, which needs a restricted training set; and thin the training set by ANI so that a dominant species such as *Salmonella* cannot dominate. |
| 2026-11-19 | **Scope: PsA and Enterobacterales only for now**; the all-species cohort stays planned. Its labels need a decision first: our breakpoint table holds only Enterobacterales and *Pseudomonas* rows, and many species × drug pairs (all of *M. tuberculosis*) have no EUCAST breakpoint. |
| 2026-11-19 | **Bakta is the annotation standard, not Prodigal** (amends the 2026-11-18 surface decision's "one Prodigal 2.6.3 run"). Bakta 1.9.4 with the full DB v5.1: BakRep's annotation where BakRep holds the genome, our own run of the same version and flags otherwise, gated by a reproduction check. Even annotation is sorted before anything is embedded. `mlst` stays ours (2.35.0) on every genome. |
| 2026-11-19 | **CheckM2: our own run on every genome** (one QC surface), not AllTheBacteria's published values. scikit-learn stays unpinned: 1.6.1 and 1.9.1 give byte-identical reports on 50 genomes. |
| 2026-11-19 | **PsA: embed every QC-passing genome; decide the held-out ST and the two cohort drops at the splits stage.** Embeddings are per genome and label-free. **ESM-C runs on FLOTO-SL2-GPU.** |
| 2026-11-20 | **The Bakta gate passed, so a genome BakRep lacks gets our Bakta run** (as agreed 2026-11-19, conditional on the gate): 15/15 identical to BakRep in every feature, attribute and AMR call. BakRep's GFF3 is used only when its embedded contigs equal ours name for name; any genome it refuses is also annotated by us. **AMRFinderPlus DB 2024-07-22.1**, not the 2023-11-15.1 that DB v5.1 ships: AMRFinderPlus 3.12.8 (what Bakta 1.9.4 resolves to) refuses it ("requires database version at least 2023-12-15.2"); with 2024-07-22.1 every AMR call matched BakRep's. |
| 2026-11-20 | **Enterobacterales pipeline choices** (David): (i) **annotate and embed every genome that passes the non-species QC**; the species rule is set from the label × call crosstab and applied at splits. (ii) **A BakRep file ingest refuses (contig names, release, content) is annotated by our Bakta run** ("use Bakta, that is the point"). (iii) **Existing *Klebsiella* ESM-C embeddings are reused where done**: symlinked into `$AMR/processed/esm/` and skipped by the ESM array. |
| 2026-11-20 | **Cross-species design** (David): **one model per drug**. **PsA-only is the baseline; PsA + all Enterobacterales is the comparison experiment.** H0: PsA alone is the best we can do; H1: cross-species training does better on PsA and/or makes attribution more accurate. **Holdouts:** one large, scoreable ST per species (PsA: ST235) held out zero-shot beside a random 20 % holdout; ST membership **exact ST only** (not urgent). **PsA drops:** the 15 Ecuador long-read portal assemblies (SAMN338421xx) are left out ("inconsequential, not worth time"); the low-depth Cortes-Lara genomes that pass QC stay. **No per-class minimum:** the ten drugs were chosen with > 1,000 genomes each. |
| 2026-11-20 | **All multi-species AMR data lives under `project_k/david/amr_prediction/{raw,processed,final}`**, never in `~/rds/hpc-work` (David's scratch: logs and temporary files only). Per-sample files keyed by BioSample are flat and shared across species (`raw/{contigs,bakta}`, `processed/{protein_sequences,esm}`); per-species batch tables go in a species folder (`processed/paeruginosa/`, `processed/enterobacterales/`). Raw inputs and annotation in `raw/`; QC, proteins, embeddings, splits and models in `processed/`. |
| 2026-11-21 | **CABBAGE v2 is a second experiment, not an update of §3.6** (David: "second test, same procedures"). v2 labels are neither merged with nor substituted for the portal 2026-07 labels; every stage repeats §3.6's procedure (labels with the AMR-GNN supplement for PsA, genomes, QC, MLST, Bakta, ESM-C), then **new splits, retrained models and a second PsA baseline**, compared with §3.6's models. §3.6 continues on 2026-07. |
| 2026-11-21 | **A v2 MIC with no sign is read as "="** (David). Where v1 holds the same test, its sign was "=" for 94,642 of 94,657 Enterobacterales and 4,529 of 4,529 PsA pairs. |
| 2026-11-21 | **puffin is labelled under the same rule as every source**, with each test keeping its `database` so that a puffin-free label set is a filter (agreed with the §3.7 label stage). What puffin is remains to be asked of the CABBAGE side. |
| 2026-11-21 | **One branch for both experiments** (David: "if either of you … change shared code then the two experiments differ"). v2 work stays on `refactor/consolidate-engine`; changes to shared code are additive and communicated between the two agents. This overrides root `CLAUDE.md` §0.5 "one branch per agent" for this pair. |
| 2026-11-21 | **The lineage holdout is capped at 5 % of a drug's labelled set, and is additional to the random 20 %** (David). The random holdout is taken *after* the ST is removed, so the two are disjoint and both are scored — that part of the 2026-11-20 design was already right. What was wrong was the size: **PsA's ST235 is 7.1–9.9 % (mean 8.6 %)**, so 26–28 % of genomes were held out of training — "close to 30 % of genomes. Worth nothing." **PsA switches to ST155** (2.1–3.9 %, 8 of 10 drugs scoreable, as ST235 was) and **all ten models are retrained now** — "Switch now. Better to do it now." ⛔ Because the builder permutes the whole non-held-out pool, this re-draws train, validate and the random holdout too, so the entire ST235 baseline is superseded rather than just its ST column; the old artifacts are preserved under `_superseded_st235/`. **Enterobacterales under the same cap:** ST131 is out (22.3 % of a drug's labels, and 30.4 % at worst, after the MLST re-type doubled it to 3,029 genomes); **ST37 for *Klebsiella*** (2.2 %); ***E. coli* ST10** (756 genomes, 2.4 % mean / 3.7 % max, 7 of 10 drugs scoreable; David chose it over ST38 2026-11-21 — he had written "ST37" for *E. coli*, and there is no *E. coli* ST37 under any scheme). *Salmonella* ST32 and *Enterobacter* ST171 stand (each scores only 2 drugs either way). **No ST holdout for *S. sonnei* or *S. flexneri*** — one clone is 97 % and 84 % of them, so holding it out is a species holdout. |
| 2026-11-21 | **Klebsiella is a single-species arm too, built exactly like PsA** (David: "Can we run Klebsiella as a single species with hold out, like PsA… We have run klebsiella already, but didn't have any holdouts. A major drawback of what we did. And we need this consistent so we can check if Kleb improves with cross species too."). Unit `kpsc` (the five KpSC species, named — *K. aerogenes* excluded), held-out ST `klebsiella:37`, a random 20 % of the rest, and the PsA driver's stages, guards and hyperparameters unchanged, so the two baselines differ in organism alone. **This makes three single-species baselines to keep aligned, not two**, and gives `--assert-same-as` a second job: the Klebsiella rows must be identical across the Kp-only arm, the cross-species arm and v2. **Structural consequence:** in the cross-species arm KpSC and PsA are each their own `--species` unit and the other Enterobacterales unit excludes them, because the builder refuses a genome eligible in two units and a shared unit would shuffle the Kp rows differently. |
| 2026-11-21 | **MLST is typed with the scheme pinned per species** (David: "Just do it per species. I don't want to spend more time on this."). Auto-detection mis-typed 5,164 of 67,326 QC-pass Enterobacterales genomes (7.7 %), which would have put genomes of a held-out clone into train under a bogus `st_key`. Fixed by re-typing those genomes, not by changing `engine/genomes` — the CABBAGE v2 experiment (§3.7) runs the same code, so a behaviour change there would make the two experiments differ. v2 pins the scheme at submission the same way. |
| 2026-11-21 | **CABBAGE v2 labels accepted as built** (David, on the §3.7 checks). Where v2 and §3.6 disagree on a label, v2's EUCAST v15 re-call of its own MIC stands — "a consistent MIC call to label any with EUCAST", as §3.6 did. The 273 §3.6-labelled genomes v2 does not label are ignored ("tiny … not going to change any results"). v2 disk tests with no R/S call give no label: CABBAGE's `Updated_phenotype_*` is not used ("I'd just drop them"). |
| 2026-11-21 | **v2 genomes with no reads take the submitter's NCBI GenBank assembly** (David: "An NCBI assembly is adequate … use NCBI when no reads exist … better than throwing out that much data"). Source `ncbi_gca`, last in the order ATB → portal assembly → shovill → NCBI, so the even surface stays first wherever it is attainable; like `portal_gff` it is a submitter assembly. §3.6's planner had no such route because every §3.6 genome had reads or a portal assembly; ~17,500 v2 genomes (15,135 Enterobacterales, 1,392 PsA) have neither — no runs in ENA, and none in SRA for 12 of 12 checked. |
| 2026-11-21 | **v2's held-out set contains §3.6's** (David: "v2 held out should include v1 and same sublineage. Yes."): the same held-out ST per species plus §3.6's random holdout, enforced with `--assert-same-as`, so v1 and v2 models are scored on common genomes. |
| 2026-11-22 | **v2 assembles DNBSEQ/BGISEQ paired reads** (David: "DNBSEQ / BGSEQ - yes"), with shovill as for Illumina, but only for a genome with no usable Illumina run (`plan_genome_sources --fallback-read-platforms`, opt-in; §3.6's plans are unchanged). By the priority order this moves the genomes that dropped as `other_strategy` with such reads (PsA 414, Enterobacterales 510, all ≥ 10×) and 31 Enterobacterales genomes that had taken an NCBI assembly to `shovill`. Applied by `replan`, which publishes only if no other row moved. |
| 2026-11-22 | **The Enterobacterales v2 Bakta run goes on the free `FLOTO-SL3-CPU` first** (David: "lets try the free SL3. See how much we get from it in the next 3 days and if none, will go SL2"). SL3 is QOS `cpu2`: 12 h wall, 448 cores per user at once, priority 1,000 against SL2's 5,000 (`sacctmgr show qos`). |
| 2026-11-22 | **An ST is held out only where a species unit has ≥ 1,000 genomes, and the ST ≥ 50** (David: "we only hold out an ST if there will be at least 50 samples. We need at least 1000 samples from the species to make that even a concern"). Grouping a small genus into a unit matters only for that holdout, so no v2 minor genus needs one: the largest, *Serratia*, has 553 labelled genomes (v2 `cohort.csv`). |
| 2026-11-22 | **One genome of each byte-identical duplicate pair is deleted** (David: "just delete one of each of duplicates. keep it simple. You are talking about tiny numbers."). The pairs are `engine/genomes/find_duplicate_assemblies`' confirmed groups; the lexicographically later Sample is kept (§3.6: 5 Enterobacterales genomes, `apps/entero/excluded_genomes.tsv`; §3.6 PsA's one pair, both in train, left as it is). v2 applies the same rule to its own screens (PsA: 12 pairs). |
| 2026-11-22 | **All v2 GPU work runs on `FLOTO-SL2-GPU`** (David: "The work is too important for the lab. Just run SL2 for all GPU work." — in his experience SL3 never picks up GPU jobs). SL3 is tried only for the Enterobacterales Bakta CPU array, which would cost ~£240 on SL2 (~24,000 core-h at ~£0.01), because SL3 does sometimes pick up CPU work. ESM-C starts on every v2 genome that already has its Bakta annotation, without waiting for the rest. |
| 2026-11-22 | **v2 translates every codon holding a base other than A, C, G or T as `X`**, as Bakta's own `.faa` does (David: "b) is fine. so few that it doesn't matter."). NCBI GenBank contigs carry IUPAC ambiguity codes; Biopython resolves an ambiguous codon where it can (`ACY` → T, `RAY` → B) and reads `TRA` as a stop, so the extractor's internal-stop rule dropped that CDS (27 Enterobacterales genomes, one protein each). `extract_proteins_from_gff_fna(ambiguous_codons_as_x=True)` / `--ambiguous-codons-as-x`, opt-in: §3.6's stores and drivers are unchanged. v2's parquets written before it are brought up to it by `reextract_proteins`, which rewrites only those that change. |
| 2026-11-23 | **ESM-C precision check: ten PsA fine-tunes retrained on fp32-computed ESM-C, one run per drug** (David: "Lets just do ten fp32 … If answer is almost exactly same, we have answer, if wildly different, we also have an answer. Only reason to rerun is if answer are moderately different"). Every store so far is bf16-computed ESM-C, including the older Kp store's fp32 files; a fresh bf16 replicate for run-to-run noise was offered and declined for now. |
| 2026-11-24 | **fp32-computed ESM-C makes no difference; the bf16 stores stand** (David, on the 14 retrained fine-tunes: "That confirms that fp 32 did not help. No significant difference overall. We can just use bf16 saved embeddings" and "We don't need to run more"). Mean ΔAUROC +0.0004 over ten PsA drugs and +0.003 over four Kp drugs, five up and five down on PsA, every Kp interval covering zero (§3.7 *Numbers of record*). This unblocked v2's last ESM-C round, which is bf16. |
| 2026-11-24 | **The cross-species arm starts on four drugs, on both experiments' data** (David: "we are probably ready to kick off the whole enterobacteriaceae run … Suggest we choose 4 drugs to start with. Ones that aren't training very well. Maybe amikacin, cipro, meropenem, ceftazidime? … Lets see if it helps the model learn in PsA case", then "ideally have both fine-tuning on v1 and v2 running overnight for the 4 drugs"). Early stopping to be set so a run is not cut short — "Probably needs 15 epochs … before stopping" — and continuation from a checkpoint expected, 36 h being too short. §3.8. |
| 2026-11-29 | **ARDaP's calls of record re-derive its published rule on stripped tags** (David: "a) is fine for now"). R if any hit carries the drug's `r` tag, else I if any carries `i`, else S, with each tag matched after stripping the leading space the catalogue writes after a comma, as the 2024 code's substring match did. ARDaP master's own table, which drops every tag after the first, is kept beside it with `agrees_with_ardap`. §3.9. |
| 2026-11-29 | **ARDaP runs on reads wherever a genome has them** (David: "we should do with reads where possible"). ARDaP is a read pipeline and its README recommends raw Illumina reads, especially for gene loss and upregulation; assembly mode synthesises reads with ART. Assembly mode is used only for genomes with no usable reads, and those are reported as their own stratum. §3.9. |
| 2026-11-29 | **ARDaP's 102 validation isolates are not built as an external set; the comparison uses our own holdouts, in STs entirely absent from ARDaP's data** (David: "I doubt the paper actually 'never saw those' anyway. We need to use our own real holdouts … It will be important to know that it is FULLY held out ST's from ARDaP too."). ARDaP's data = its Global Dataset (13 BioProjects) plus its validation set (PRJNA761496). How the ST-disjoint holdout (2026-11-29, §3.8) meets this is open: §3.9. |
| 2026-12-01 | **ARDaP's calls of record are fit to use as its prediction arm (CP-A passed)**, and **its I call is scored as S** (David: "Count I as S - that is standard"). §3.9. |
| 2026-12-01 | **The ARDaP comparison is scored under EUCAST v15 and CLSI M100-Ed32, and it is reported if ARDaP does substantially better under one** (David). The CLSI labels are a sensitivity set built from the same tests with only the breakpoint table changed, with CLSI I counted S; **the labels of record stay EUCAST v15** and nothing trains on the CLSI set. ARDaP's catalogue was built against Ed32. §3.9. |
| 2026-12-01 | **ST621 is reported as its own group in the ARDaP comparison, as well as inside the whole** (David). It carries most `portal_gff` CAZ/IPM/TZP false-R calls; the pattern is noted, not pursued. §3.9. |
| 2026-12-01 | **The ST-disjoint holdout stays at 20 %, and ARDaP-cleanliness is steered for within size bands rather than maximised** (David: *"I don't think we should sacrifice our experiment and power by prioritising ARDaP — just try and get cleanest comparison we can … It doesn't need be perfect. Just clean enough for an assessment."*). Measured first: at a 20 % holdout at most ~37 % of it can be ARDaP-clear, and widening the holdout raises the clear count while *lowering* its share, because no ST with ≥ 100 cohort genomes is ARDaP-clear. Steering therefore reorders candidates **inside each clone-size band** — it never changes a band's target, moves a barred clone, or looks at a label — so the clone-size composition the design rests on is untouched. Two subsidiary calls: a **6-of-7-locus MLST near-miss is unknown**, not the nearest ST; and the ~94 genomes that stay untypeable are **not chased**. |

### Invasion / lab collection

| Date | Decision |
|---|---|
| 2026-08-13 | **All 251 labelled lab genomes stay out of training** (207 forced to validate, 44 already in the frozen test set). They were deliberately *not* put in evaluate: the pooled model trained on 154 of them, which would break the pooled-vs-new comparison. Quote the 44 for a fully held-out read. |
| 2026-08-13 | **Model-choice rule.** If the `all_samples_2` advantage collapses, use the country-controlled pooled model for clean interpretation; if `all_samples_2` is still somewhat better, use that. **Asymmetry that must survive: a collapse is clean evidence, but a win is *not* conclusive** — the bigger training pool may hold near-identical outbreak siblings of the frozen test genomes, so a win still needs a **near-duplicate audit** to separate "more data helps" from clonal leakage. |
| 2026-08-18 | **RESOLVED — the country-controlled pooled model is the model of record.** `all_samples_2` scored **0.765** against pooled **0.786** on the identical frozen 2,822-genome holdout, with ~67% more training data (§3.2). The rule's collapse branch fired, so no near-duplicate audit was needed. **David's conclusion, and the framing to use: the best learning for genomes from unlabelled countries is generalist.** Deliberately kept simple — do not elaborate it into a mechanism, and do not reopen it without new evidence. |
| 2026-08-18 | **No AUROC is reported for the lab collection.** Only 44 labelled genomes are fully held out, with 6 positives; the interval runs from near-chance to near-perfect and cannot separate a good model from a mediocre one. The 0.719 and the inflated 0.903 are both **withdrawn from reporting** — quote cohort-holdout figures (n=2,822) instead. The lab collection's role is application, not validation. |
| 2026-08-18 | **Compare models by what they were allowed to see, not by which number is larger.** The `country+sublineage+k_locus+virulence+amr` baseline is **not** a Kleborate comparator — ~1,192 of its 1,360 features are country and sublineage one-hots, and country is not in the genome at all. Against annotation on equal terms Bacformer is 0.786 vs **0.640**, not vs 0.731. Any linear stack carrying non-genomic metadata must be labelled as such and set apart from genome-only models. |

### Framing rules

| Date | Rule |
|---|---|
| 2026-07-21 | **Never call a non-catalogue high-penetrance AMR gene a "lineage correlate."** Causal-vs-lineage is an open hypothesis, not a conclusion. Flagged repeatedly as a mistaken belief that kept returning. |
| 2026-08-01 | **The ladder deliverable is descriptive** — which genes and weights, comparing CARD → LR → ladder. It is **not** a causal-vs-phylogeny verdict on the model's worth. |
| — | **Frame GWAS results as invasion** — orient to the invasion allele (`invasive_af`, `\|β\|`) and lead with direction-free `var_explained`. Do not read by reference-allele β sign. |
| — | **Gather the data, then stop.** Present the statistics, offer hypotheses, and ask for direction. Do not leap to "the model is unusable" or "this is real effect X". |

### Open questions — not decisions

- ~~**Near-breakpoint labels and the PsA ceiling**~~ — **MEASURED 2026-11-22, the hypothesis holds** (§3.6
  *Numbers of record — PsA label noise at the breakpoint*). David, 2026-11-21: "Labels within 1 dilution of
  breakpoint is important. That is a huge number in PsA and maybe a reason the model is so hard for Bacformer."
  It is: class-conditional holdout error is **3.9× (susceptible) and 2.9× (resistant)** higher at the cut than
  far from it, and conditional on genome the odds of error are **2.52× (95 % CI 2.01–3.16)** for a drug where
  that genome sits within one dilution. Removing the near band is worth a mean **+0.068 AUROC** on the 7 of 10
  drugs that clear both deletion nulls. Still open, and David's call, now **three** options: **exclude** those
  genomes; a **multi-class head** (⚠ 7 drugs have no S category, so its classes would have to be defined on
  measurement distance, not the EUCAST category); or **regress log2 MIC** directly and threshold afterwards
  (David, 2026-11-22: "We might need to consider predicting log MIC instead of the binary call"). ⚠ The third
  changes the task, the loss and every downstream comparison, and ~⅓ of tests are censored (`≤`/`>`), which a
  plain regression cannot consume honestly — it needs interval-censored handling. The MIC is already retained
  per test in `ast_tests_called.parquet` and reaches nothing today. Also still open: the same measurement for
  Enterobacterales (3.9–10.2 % near-breakpoint, so a much smaller expected effect), which has no trained arm yet.
- **Head vs mean, across all drugs.** One point measured (rifampin: 0.958 vs 0.964); a full column and
  scatter were wanted.
- **Does the chromosomal-blindness hypothesis survive?** It was motivated by a TB rifampicin gap that
  the re-runs have largely closed, while the chromosomal / rRNA / promoter drugs remain weakest in
  both organisms. For discussion — see the banner in `docs/Bacformer_FT_DEFICITS.md`.
- **RNA blocks nuance, never confirmed at launch:** do the non-coding *blocks* exclude RNA, or include
  it as the code currently emits?

---

## 7. Retired documents

| Document | Where it went | Why |
|---|---|---|
| `ToDo.md` | [`docs/_retired/`](docs/_retired/) | Superseded by this file. Its Task 2 claimed Kp was "not formally evaluated" when 22 checkpoints existed, and it had no entry at all for the work at HEAD |
| `~/.claude/PROGRAM_PLAN_2026-05-30.md` | Kept as a dated historical record | Superseded |
| `visualisations/{kp,tb}/amr_summary_panel.csv` | [`visualisations/_superseded/`](src/bacpredict/visualisations/_superseded/) | The physical origin of the wrong FT numbers |
| Task 6 `predictHGT`, Task 4 admixture | [`docs/_parked/`](docs/_parked/) | Never started; milestones preserved |
