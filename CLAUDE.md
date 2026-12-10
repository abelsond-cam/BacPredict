# CLAUDE.md

Guidance for Claude Code working in this repository. Per-task detail lives in each task folder's own `CLAUDE.md`.

> ## ⛔ Read [`PROJECT_STATE.md`](PROJECT_STATE.md) first
>
> **It is the single authority on current state** — status, numbers of record, what is in flight, and
> what is next, per layer. **This file holds conventions only and deliberately contains no results.**
>
> If a number here, in a task `CLAUDE.md`, in a memory, or anywhere else disagrees with
> `PROJECT_STATE.md`, **`PROJECT_STATE.md` wins**. A number is quotable only if it names the artifact
> it was read from. `ToDo.md` is **retired** — see [`docs/_retired/`](docs/_retired/).

## Project purpose

Fine-tune [Bacformer](https://github.com/amina-BS/bacformer) on bacterial genome embeddings to predict downstream phenotypes.

> **⚠️ Consolidated layout (2026-07).** The former parallel task folders (`tb_ast`, `kleb_ast`,
> `pangena_predict`, `tl`) were merged into **one engine + thin per-organism apps** under
> `src/bacpredict/`. See [`src/bacpredict/docs/`](src/bacpredict/docs/) for the pipeline overview. The
> retired [`~/.claude/plans/the-cambridge-hpc-and-dreamy-thacker.md`] plan drove the move.

| Area | Folder | Notes |
|---|---|---|
| **Engine** (organism-agnostic pipeline) | [src/bacpredict/engine/](src/bacpredict/engine/) | stages `ast_labels` · `download` · `embedding` · **`splits`** · `finetune` · `gene_lr` · `segment_amr_lr` · `concat` · `ref_catalogues` · `plots` |
| **App: TB AST** | [src/bacpredict/apps/tb/](src/bacpredict/apps/tb/) | WHO/TB-Profiler adapter, tbprofiler pixi, download helpers |
| **App: Kp AST** | [src/bacpredict/apps/kleb/](src/bacpredict/apps/kleb/) | CARD + Kleborate adapters, AMR sidecar pipeline, metadata curation |
| **App: PsA AST** | [src/bacpredict/apps/pa/](src/bacpredict/apps/pa/) | *P. aeruginosa* — AMR-GNN supplement adapter, MIC arms, run scripts |
| **App: Enterobacterales AST** | [src/bacpredict/apps/entero/](src/bacpredict/apps/entero/) | species units, reference panel, run scripts |
| gene_array_lasso | [src/bacpredict/gene_array_lasso/](src/bacpredict/gene_array_lasso/) | sparse-group lasso over gene-presence arrays (inside the `bacpredict` wheel) |
| **Archived** (concluded TB SNP diagnostic) | [src/bacpredict/_archive/](src/bacpredict/_archive/) | excluded from wheel/ruff/pytest |
| **Archived** (AST-over-time; DefensePredictor short-read stub) | [src/archive/](src/archive/) | `amr_over_time` ran, results mixed; `dp_short_read` deferred. Not in the wheel |
| Isolation source in *Klebsiella* | [src/kleb_iso_source/](src/kleb_iso_source/) | separate package (uses the engine) |
| Pyseer GWAS | [src/bac_pyseer/](src/bac_pyseer/) | separate package |

Mixed-assembly detection and the `predictHGT` embedding diagnostic are **parked** — their milestones
are in [docs/_parked/](docs/_parked/). DefensePredictor on short reads is deferred; its `dp_short_read`
stub is archived under [src/archive/](src/archive/) with its own milestones.

`splits` is the newest stage and the one that must not be bypassed: it materialises a per-drug
`<drug>_split.csv`, and **`engine.splits.load_splits` is the one reader every downstream arm uses**.
Resolving a holdout any other way is what caused the 2026-07 read-out leak (§ *Data-leakage guarantees*).

The single AMR trainer is `bacpredict.engine.finetune.finetune_amr` (run `python -m …`, `--task tb_ast|kleb_ast`; both organisms train in **bf16**).

This root file holds only global conventions and shared-infra docs. **Per-task mechanics and running
notes live in each task folder's `CLAUDE.md`; state and numbers live only in
[`PROJECT_STATE.md`](PROJECT_STATE.md).** Three to four agents run concurrently, one per active task
(see §0.5).

## §0 — Global conventions (apply to every task)

### §0.1 Base model

- All experiments start from the **Bacformer complete-genomes model** (not the MAG-trained model).
- **Refresh the Bacformer weights from Hugging Face first.** Previous local weights had defects since fixed by the authors. Until that refresh happens no benchmark we publish is comparable to current SOTA.
- Earlier runs used the older MAG-trained model — every one of those benchmarks needs re-running once the refreshed complete-genomes model is in place.
- **Bacformer internals — reference of record:** the v2 manuscript *Bacformer_main_text_14062026* (Google Drive id `1yGnKCgJgY56rbDzqtFR8YLZ9bObZLfVa`; D. Abelson 2nd author; the version being submitted) is the source of truth for Bacformer's architecture, its **kNN ESM protein-family construction** (the template for clustering Bacformer protein embeddings into gene families), and its AMR gene-prioritisation. The internal-dev fork of the Bacformer code lives on HPC at `~/workspace/Bacformer-internal` (also a personal GitHub fork).

### §0.2 Three-stage testing protocol

Every experiment goes through these stages in order. **Do not skip ahead.**

| Stage | Purpose | Scale | Folds × seeds | Where |
| :-- | :-- | :-- | :-- | :-- |
| **A. Smoke** | Pipeline runs end-to-end | n=10 | 1 × 1 | **A short GPU sbatch — not the login node.** See below |
| **B. Overfit** | Loss → ~0 on a tiny set | n=10, train=test | 1 × 1 | Local or HPC interactive |
| **C. Full** | Headline result | full data, one canonical drug/task first | 1 × 1 | GPU HPC SLURM, ~36 h budget, early-stopping ≈ 15 epochs |

Folds × seeds (≥5 each) are an **advanced final step**, only for external publication. Do not burn compute on them during exploration.

> **⚠ Stage A must be a short GPU sbatch.** The old "MacBook CPU or HPC login, CUDA disabled" rule
> was wrong for this codebase: Bacformer-large plus per-sample RDS embedding I/O exceeds login-node
> limits, and a CPU login-node Stage A **silently produces empty tensorboard events** — it looks like
> it passed. A ~90 s single-GPU job is the correct smoke test.
>
> This is also why `dtype="auto"` must never be used to load Bacformer: it was introduced to make a
> CPU smoke test work, it resolves to **fp32** for Bacformer-large, and fp32 is measurably worse
> (~5 pp on TB rifampin). Cast explicitly to bf16. The smoke test it was serving is unsupported anyway.

**Known gap — no shared 36 h GPU template.** Per-task Stage C scripts exist but were never unified.
The gotcha they each encode: `--max-steps` must fit the 36 h wall at ~3 s/step, or the run must rely
on early stopping.

### §0.3 Paths

Cluster-dependent working-data root (layout `raw/<task>/`, `processed/<task>/`, `final/` is the same
on both — only the root differs). Code resolves the root via one env var,
`bacpredict.engine.config.resolve_data_root()` (`--data-root` arg → `$BACPREDICT_DATA_ROOT` →
`$SCRATCHDIR` → CSD3 path → error); individual input/output paths stay CLI-overridable.

- **Isambard:** root **`$SCRATCHDIR`** = `/scratch/u6fp/dca36.u6fp` (single root; model
  weights are the exception — `HF_HOME`/`TORCH_HOME` sit on `$PROJECTDIR/david/cache/`).
- **CSD3/UoHPC (operational again 29 Jul 2026; only tape cold-storage down):** root `/home/dca36/rds/rds-floto-bacterial-4k08a2yyQLw/david/`
- Raw data: `<root>/raw/<task>/` · Processed: `<root>/processed/<task>/` · Curated: `<root>/final/`
- Local dev: `/Users/davidabelson/developer/BacPredict/`

**Per-cluster data maps** (actual store locations, counts, env, SBATCH — the lookup for filling any
`--input`/`--output`): [`src/bacpredict/docs/ISAMBARD_DATA.md`](src/bacpredict/docs/ISAMBARD_DATA.md)
(live-verified) · [`src/bacpredict/docs/HPC_DATA.md`](src/bacpredict/docs/HPC_DATA.md) (seeded from
docs; verify on CSD3's return). Storage-tier detail per cluster:
[`~/.claude/cluster_isambard.md`](~/.claude/cluster_isambard.md) ·
[`~/.claude/cluster_uohpc.md`](~/.claude/cluster_uohpc.md).

**Metadata source.** Klebsiella cohort labels (host / isolation source / AMR / study type /
sequencing provenance) come from `metadata_v2_all_samples_and_columns.tsv` produced by the
sibling BacHGT repo. Authoritative description — cohort definition, row keying, every flag, every
column's source —
[`~/developer/BacHGT/src/bac_metadata/METADATA_v2_README.md`](../BacHGT/src/bac_metadata/METADATA_v2_README.md).
The Bacformer-derived `predicted_{antibiotic}_AST` + `EBI_{antibiotic}_AST` columns produced by
this repo are intended to be merged back into v2 (see the README's §12).

### §0.4 What we report at each milestone

For every full run: **AUROC, AUPRC, sensitivity, specificity, balanced accuracy, confusion matrix, calibration curve, per-class breakdown.** Save model checkpoint + a versioned results JSON for diffing.

**For AMR tasks (Tasks 1 and 2), every report MUST additionally be stratified by resistance mechanism — HGT/acquired vs chromosomal point mutation.** Central hypothesis of the programme. Mechanism labels: WHO V2 catalogue (TB), AMRFinderPlus + Kleborate (Kp).

### §0.5a HPC resource requests + storage discipline — see the global cluster docs

**Cluster guidance is now cluster-agnostic and lives at the `~/.claude` level.** Read those before
running or tuning any `#SBATCH` directive — do not re-derive them here:

- [`~/.claude/CLAUDE.md`](~/.claude/CLAUDE.md) → **"Working on HPC clusters"** — the agnostic
  rules that hold on every cluster (storage discipline, no-`du`, logs/caches/envs off `$HOME`,
  code-via-git-not-scp, no login-node compute, be generous with `--time`, keep GPUs saturated).
- **The user says which cluster each session.** Then read the per-cluster doc for exact
  accounts, partitions, node sizes, storage tiers + quotas, and gotchas:
  [`~/.claude/cluster_isambard.md`](~/.claude/cluster_isambard.md) (aarch64 Grace+GH200; `workq`/
  `brics.u6fp`; `$PROJECTDIR` 200 TiB / `$SCRATCHDIR` 5 TiB / `$HOME` 100 GiB) ·
  [`~/.claude/cluster_uohpc.md`](~/.claude/cluster_uohpc.md) (CSD3 x86 `icelake`/`ampere`;
  `FLOTO-*` accounts; RDS `project_k`).

> **As of 29 Jul 2026 CSD3 is fully operational again** (SSH, RDS, `ampere` GPU + CPU jobs; only
> cold-storage *tape* files still inaccessible). Both CSD3 and Isambard are available — confirm
> which cluster each session.

When in doubt: **more**. The cost of asking for more than you need is zero;
the cost of asking for less is the entire job.

### §0.5 Concurrent agents — one line of history (`run-on-codon`), one worktree per agent

> ⚠️ **READ THIS BEFORE ANY GIT COMMAND.** Three to four Claude Code agents edit this
> repository **at the same time**. **There is one line of history: `run-on-codon`** (David, 2026-12-10:
> *"We were all supposed to be on run-on-codon. ALL."* — `PROJECT_STATE.md` §6; it was `main` from 2026-11-29,
> and `main` is an ancestor of it). Every agent starts from `origin/run-on-codon`, works in **its own
> worktree**, and lands its work on `run-on-codon` as a fast-forward. It is the only branch on GitHub and its default.
> The two shared checkouts — the local
> `~/developer/BacPredict` and the single HPC checkout at `/home/dca36/workspace/BacPredict` — are
> not where anyone develops. **Git state (branch, index, working tree, history) is shared and easily
> corrupted**; treat every git operation as something that can destroy or entangle another agent's
> live work. When in doubt, **stop and ask the user** — a question is always cheaper than a recovery.

> **Why.** By November 2026 the agents had drifted onto three branch tips (two live remote lines and
> a stale local one with unpushed commits), and every cross-agent fact had to be tracked by which
> branch it lived on. One line removes that bookkeeping. Merging those lines into `main` was the last
> merge; from here, work is rebased (your own unpushed commits only) and fast-forwarded.

Active area → folder map: TB AST = [src/bacpredict/apps/tb/](src/bacpredict/apps/tb/),
Kp AST = [src/bacpredict/apps/kleb/](src/bacpredict/apps/kleb/),
PsA AST = [src/bacpredict/apps/pa/](src/bacpredict/apps/pa/),
Enterobacterales AST = [src/bacpredict/apps/entero/](src/bacpredict/apps/entero/),
shared engine = [src/bacpredict/engine/](src/bacpredict/engine/),
isolation source = [src/kleb_iso_source/](src/kleb_iso_source/),
GWAS = [src/bac_pyseer/](src/bac_pyseer/). (Task 6 `predict_hgt` retired; the TB SNP diagnostic is
archived under `src/bacpredict/_archive/`.)

**Where you work — your own worktree, detached at `origin/run-on-codon`:**

```bash
git fetch origin
git worktree add -q --detach <your-dir> origin/run-on-codon   # local: your session scratchpad or ~/developer/BacPredict_worktrees/<task>
```

- **Never switch the branch of a checkout you did not create** — that includes both shared checkouts.
- `uv sync` in a worktree needs the `../BacHGT` sibling that `pyproject.toml` names: symlink it beside
  the worktree first (`ln -s ~/developer/BacHGT <parent-of-your-dir>/BacHGT`), then
  `uv sync --group test`. Ruff is not a project dependency: `uvx ruff@<rev in .pre-commit-config.yaml> check src/`.

**Landing work on `run-on-codon` — the only route:**

1. Commit **explicit paths** in your worktree (rules below).
2. `git fetch origin && git rebase origin/run-on-codon` — this rebases **only your own commits that are not
   yet on `origin`**. If it conflicts in a file another agent owns, stop and ask.
3. Re-run the tests your change touches, and ruff.
4. `git push origin HEAD:run-on-codon`. If it is rejected because someone pushed first, repeat 2–4.
   **Never `--force` or `--force-with-lease` to `run-on-codon`.**

Push small and often: long-lived unpushed work is exactly what drifted into three tips. A topic
branch is allowed only with the user's approval, for work that must not land yet, and it is rebased
onto `run-on-codon`, not merged.

**Editing the shared engine affects every organism** — call it out when you touch `src/bacpredict/engine/`.
App-only changes stay within `src/bacpredict/apps/<organism>/` and its tests.
Touch the shared engine ([src/bacpredict/engine/](src/bacpredict/engine/)), top-level configs, or root
docs only when truly necessary, and call it out explicitly so the user can coordinate.

**Commits & pushes — ALL of your work, and ONLY your work:**

- **Include everything *you* did.** A commit/push for a unit of work must capture *every* change
  this agent made for it — never leave your own edits stranded uncommitted across a hand-off.
- **Never include another agent's work without asking first — very clearly.** A commit/push must
  contain *only* changes this agent authored. If `git status` shows modified/staged files you did
  not create, **STOP**: do not `git add -A`, `git add .`, or `git commit -a`. Stage explicit paths
  inside your own task folder only (`git add src/<your_task>/ tests/<your_task>/`). If your changes
  are entangled with a sibling's uncommitted edits, **ask the user before committing anything** —
  describe exactly which files are whose and wait for an explicit go-ahead.
- **Never amend, squash, or rewrite a commit** that may contain another agent's work.

**History — never rewritten:**

- **Never rewrite anything already on `origin`** — no amend, squash, rebase or force-push of a pushed
  commit. `results.json` files and `PROJECT_STATE.md` stamps cite SHAs; rewriting orphans them.
- **Do not merge, reset, cherry-pick across lines, revert, or `git restore`/`checkout -- <file>`**
  over shared history without careful planning and explicit user approval. The one routine history
  operation is step 2 above: rebasing your own unpushed commits onto `origin/run-on-codon`.
- **Never `git stash`.** **Never `git checkout`/`git switch` a shared checkout.** Check
  `git branch --show-current` (or `git log -1` in a detached worktree) immediately before each
  commit and push, not once a session.
- Every old branch (`main`, `refactor/consolidate-engine`, `feat/mic-censored-regression`, `dev`, and four more) was
  removed from GitHub on 2026-12-10 and is kept as an annotated tag `archive/<branch>` at its last tip; the local
  `refactor/consolidate-engine` tip with 14 unpushed commits is `archive/refactor/consolidate-engine-local`. Restore
  one with `git push origin <tag>^{commit}:refs/heads/<branch>`. **Never push to an old branch name** — it
  silently recreates the branch.

**On the shared HPC checkout especially** (`/home/dca36/workspace/BacPredict`):

- It is **run from, not developed in**. Before running a job, check that its `HEAD` is the
  `run-on-codon` SHA you expect (`git -C /home/dca36/workspace/BacPredict log -1 --oneline`).
- Update it only with `git pull --ff-only`, and only when **no queued or chained job reads it**
  (`squeue -u dca36`; resume chains re-read their scripts from the checkout at each link). If one does,
  run from your own CSD3 worktree at your SHA instead, and **do not switch the shared one.**
- **Never delete `.git/index.lock` or other git internals** unless you have confirmed no other
  process or agent is mid-operation — and prefer to flag it to the user instead.

### §0.6 What may be saved as a memory

Memories are unversioned, unreviewable, and loaded into every session. That makes a stale one
actively harmful: it is read constantly and corrected never. Fifty-one of them accumulated eighteen
mutual contradictions, and one — recommending `dtype="auto"` — was the documented root cause of a
precision bug, still filed as durable advice weeks after the fix.

**A fact belongs in a memory only if all three hold:**

1. **Rerun-invariant** — it stays true when a job is re-run. A limit of the machine or of a library
   qualifies; a result does not.
2. **Not repo-shaped** — it is not something the code, the tests, or `PROJECT_STATE.md` already say.
   Anything the repo records belongs in the repo, where it can be reviewed and diffed.
3. **Costly on first contact** — it took a failed job, a wasted turn, or a real debugging session to
   learn.

**Four things that may never appear in a memory**, because each is a dated claim wearing the costume
of a durable one — and all four are greppable, so they can be checked:

- **SLURM job IDs** and **git SHAs** — pointers to a moment, not to a fact.
- **Status words** (`RUNNING`, `PENDING`, `NEXT:`, `★`, `LIVE`) — state belongs in `PROJECT_STATE.md`.
- **Dates used as state** ("as of last Tuesday, X is in flight").
- **Which cluster is currently active** — it changes, and a stale answer is worse than no answer.

**Results and numbers live in `PROJECT_STATE.md` §3**, named against the artifact they were read
from. Two carve-outs: a frozen measurement that *is* the lesson (a controlled A/B whose whole point
is the comparison), and a hard limit of the machine.

**The filename must assert the conclusion, never the superseded belief.** A file called
`isambard-cpu-jobs-need-gpu` whose body says they do not is a retrieval hazard — the name is what
gets matched.

## HPC connection

**Which cluster / login / SSH / storage tiers — see the global cluster docs** (the user says which
cluster each session): [`~/.claude/cluster_isambard.md`](~/.claude/cluster_isambard.md) and
[`~/.claude/cluster_uohpc.md`](~/.claude/cluster_uohpc.md) (CSD3, operational again 29 Jul 2026), plus the
agnostic [`~/.claude/CLAUDE.md`](~/.claude/CLAUDE.md) → "Working on HPC clusters".

- **Python:** always `uv run python` (never `python`/`python3` directly). On Isambard use an
  **aarch64** uv/pixi env (fresh solve) — CSD3/laptop solves don't transfer.
- **Run commands** over ssh (Isambard: `ssh u6fp.aip2.isambard "<command>"`; CSD3: `ssh dca36@login.hpc.cam.ac.uk "<command>"`).
- **Login-node usage** (both clusters): short (<~5–15 min), single-process, CPU-only orchestration
  may run inline; anything heavier (model inference, embedding, training, large-data parses) → a
  SLURM job. On Isambard, login-node processes are additionally *killed* on SSH disconnect — see its
  doc. Worked example of a fine login-node task: regenerating combined figures / summary CSVs from
  saved per-drug `eval_scores.npz` (see [src/bacpredict/engine/scripts/](src/bacpredict/engine/scripts/)).

## Package layout

`src/` holds **one wrapper package plus three standalone packages**, and `src/archive/` (two retired
packages, not shipped). Distribution name is `bacpredict`.

**[src/bacpredict/](src/bacpredict/) — the AMR pipeline.** The engine is organism-agnostic; the apps
are thin adapters that supply only what differs between organisms.

| Engine subpackage | What it does |
|---|---|
| [engine/ast_labels/](src/bacpredict/engine/ast_labels/) | EBI/WHO AST tables → a binary label frame |
| [engine/download/](src/bacpredict/engine/download/) | Acquire and catalogue raw genomic data (BakRep, NCBI Datasets) |
| [engine/embedding/](src/bacpredict/engine/embedding/) | Protein sequences → ESM-C → Bacformer; baclm coding + non-coding |
| [engine/splits/](src/bacpredict/engine/splits/) | **The one holdout authority.** Materialises `<drug>_split.csv`; `load_splits` is the only reader |
| [engine/finetune/](src/bacpredict/engine/finetune/) | `finetune_amr` (the single AMR trainer), `evaluate`, `holdout.py`, `metrics`, `datasets` |
| [engine/gene_lr/](src/bacpredict/engine/gene_lr/) | Per-gene and per-region frozen-embedding logistic regressions |
| [engine/segment_amr_lr/](src/bacpredict/engine/segment_amr_lr/) | The clean-core segment LR (coding / intergenic / rRNA / upstream) |
| [engine/concat/](src/bacpredict/engine/concat/) | The AMR concat ladder |
| [engine/ref_catalogues/](src/bacpredict/engine/ref_catalogues/) | Catalogue determinant handling behind the ceilings |
| [engine/plots/](src/bacpredict/engine/plots/) | Every figure |

Apps: [apps/tb/](src/bacpredict/apps/tb/) (WHO / TB-Profiler) and
[apps/kleb/](src/bacpredict/apps/kleb/) (CARD + Kleborate, AMR sidecar, metadata curation).

Apps for the multi-species work: [apps/pa/](src/bacpredict/apps/pa/) (*P. aeruginosa*) and
[apps/entero/](src/bacpredict/apps/entero/) (Enterobacterales). Also inside the wrapper package:
[gene_array_lasso/](src/bacpredict/gene_array_lasso/).

**Standalone packages** (each with its own `CLAUDE.md`): [bac_pyseer](src/bac_pyseer/) (GWAS —
`kleb_iso_source` for invasion, `ast_gwas` for AMR), [kleb_iso_source](src/kleb_iso_source/)
(invasion fine-tuning), [genome_prep](src/genome_prep/). Archived, not in the wheel:
[archive/amr_over_time](src/archive/amr_over_time/), [archive/dp_short_read](src/archive/dp_short_read/) (stub).

They import engine helpers as `from bacpredict.engine.splits.load_splits import ...`,
`from bacpredict.engine.finetune.metrics import ...`, and so on. They do not import each other —
except that `bac_pyseer.ast_gwas` deliberately reuses `bac_pyseer.kleb_iso_source`'s GGCAT build and
sharded LMM rather than forking them.

> **⚠ Dead paths in older docs and every pre-2026-07-11 memory.** `src/tl/` → `engine/`;
> `src/tb_ast/`, `src/kleb_ast/` → `apps/{tb,kleb}/`; `src/pangena_predict/` → split across
> `engine/gene_lr/` and `_archive/`; `src/predict_hgt/`, `src/admixture/` → never existed / retired,
> see [docs/_parked/](docs/_parked/). Full table in [`PROJECT_STATE.md`](PROJECT_STATE.md) §2.

## Commands

```bash
# Install (editable) — on HPC use uv run python, locally use uv run
uv pip install -e .

# Run an engine stage as a module
uv run python -m bacpredict.engine.finetune.finetune_amr --help

# Run a standalone-package script by path
uv run python src/kleb_iso_source/stratified_isolation_source_sampling.py --help

# Tests
pytest tests/

# Lint
ruff check src/
```

## Training data architecture

Embedding files are large and are **never duplicated per experiment**: an embedding store + small CSVs
recording split assignments and labels.

**1. Embedding stores (read-only, one `.pt` per sample).** There are **two distinct stores** — do not
conflate them (this was the pre-2026-07 confusion):

- **Per-task AST stores (Isambard, current).** The only ESM/baclm/Bacformer embeddings on Isambard.
  One store per organism per stage, holding just that task's AST cohort:
  ```
  $BACPREDICT_DATA_ROOT/processed/train_{tb,kleb}_ast/{esm,baclm,bacformer,protein_sequences,intergenic}/{Sample}_<suffix>.pt
  ```
  Live counts: TB 38,257 · Kp 9,724 (see `src/bacpredict/docs/ISAMBARD_DATA.md`). This is what the
  trainer + all AST engine/apps modules resolve to (`OrganismConfig.data_root()` = `<root>/processed/train_<task>_ast`).
- **Flat whole-Klebsiella store (Cambridge/CSD3 only).** `processed/klebsiella_esm_embeddings/{Sample}_esm_embeddings.pt`
  — the ~84k-genome *whole Klebsiella genomics* set (a superset that includes most Kp-AST samples).
  **Consumed by `kleb_iso_source`, not the AST pipeline**, and it lives only on CSD3 — it is **not**
  present on Isambard. Don't point AST work at it.

Each `.pt` holds `protein_embeddings` (shape `[1, n_proteins, dim]` — TB reads `(1, ~4100, 960)`),
`attention_mask` and `contig_ids`. **No labels.**

> `LabelInjectingFileDataset` reads `data.get("prot_embeddings", data.get("protein_embeddings"))`, so the
> legacy name still loads and is what most tests build. **Every real store, and every `engine/concat`
> module, uses `protein_embeddings`** — write that name in new code. A probe of the TB store on
> 2026-11-28 found `protein_embeddings`, float32, 960-dim.

**2. Label CSV — labels, NOT the holdout.**

| Experiment | CSV path |
|---|---|
| AMR | `bac_ast_prediction/processed/train_<org>_ast/binary_ast_with_split.csv` |
| Isolation-source pair | `processed/<experiment_dir>/binary_<pair_slug>_with_split.csv` |

Columns: `Sample` (joins to `{Sample}_esm_embeddings.pt`), `<label_column>` (binary; NaN allowed), `train_val_eval`.

> **⛔ `train_val_eval` is NOT the holdout of record for any k-fold-trained model — which is all of
> them.** It is a *single-split* partition that k-fold mode ignores entirely, while still sitting
> there looking authoritative. Reading it to resolve "evaluate" is precisely the 2026-07 read-out
> leak (see *Data-leakage guarantees*). Treat this CSV as the **label** source only.

**2b. `<drug>_split.csv` — THE holdout authority.** Materialised by `engine/splits`, one per drug,
read by **`engine.splits.load_splits` and nothing else**. Every arm — trainer, ladder, ceilings,
per-gene LR, `ast_gwas` — resolves its holdout through it, which is what makes their numbers
comparable to each other. Regenerating it invalidates *everything* downstream.

**3. Training (lazy, runtime label injection):** `LabelInjectingFileDataset`
(`bacpredict/engine/finetune/datasets.py`) takes the sample-ID list for one split, a
`label_map: dict[sample_id → int]` built in memory, and the path to the shared embedding store.
`__getitem__` opens one `.pt` at a time and attaches the label. **No labelled `.pt` copies are
created** — the `ast_training/{train,validate,evaluate}/{Sample}_with_ast.pt` layout some older docs
describe does not exist.

**4. Reproducing a result:** `(<drug>_split.csv) + (label CSV) + (training CLI args)`. The split table
pins who was held out; the label CSV pins the labels; CLI args pin checkpoint, LR, and (for k-fold)
`n_folds`/`fold`/`seed`/`evaluate_seed`. Keep both CSVs alongside the checkpoints.

## K-fold CV and split semantics

Single-split mode (default) reads `train_val_eval` from the CSV directly.

K-fold mode (`--n-folds N`) ignores the CSV's `train_val_eval` column and calls `generate_kfold_splits(df, n_folds=N, seed=SEED, evaluate_seed=EVALUATE_SEED)` at training time:

1. **Fixed evaluate holdout** (default 20% of unique Sample IDs) controlled solely by `evaluate_seed` — identical for every `(fold, seed)` combination of an experiment.
2. Shuffle the remaining 80% with `seed`, split into `N` folds (`numpy.array_split`). Fold *i* uses fold *i* as validation, union of others as training.

K-fold splits are **not written to disk** — derived deterministically from `(unique sample IDs, n_folds, seed, evaluate_seed)`. To reproduce, replay those four inputs against the same input CSV. Output checkpoint dirs auto-suffixed `_fold{NN}_seed{S}`.

The Slurm array `--array=0-14` runs 5 folds × 3 seeds = 15 jobs: `FOLD = SLURM_ARRAY_TASK_ID % 5`, `SEED = SLURM_ARRAY_TASK_ID / 5 + 1`.

## Data-leakage guarantees

> ### ⚠ The leak that actually happened was NOT in split generation
>
> Everything below was true and tested throughout, and it did not prevent a real leak — because the
> leak was in **downstream read-out scoring**, one layer away from where the guarantees live.
>
> **What happened.** Models are trained k-fold (fold 0 / seed 1). The ladder, the concat modules and
> the FT genome-mean cache each resolved "evaluate" independently, by reading the CSV's *single-split*
> `train_val_eval` column — a different partition entirely. For the worst-affected Kp drug, **81% of
> the genomes scored as held-out were in the model's own train/validate**, inflating its reported
> AUROC by more than a tenth (the figures are in `PROJECT_STATE.md` §7 and
> `visualisations/_superseded/README.md`).
>
> **Why the guarantees did not catch it.** They assert that a *split* is disjoint. They say nothing
> about whether a *consumer* asked for the right split. Every module that resolved a holdout its own
> way was a separate opportunity to ask wrongly, and one of them did.
>
> **The fix is structural, not a patch.** `engine/splits` materialises a per-drug `<drug>_split.csv`
> and **`load_splits` is the single reader**; the ladder fits on the FT train set and tests on the FT
> holdout, and guards its cache coverage (`9060617` → `eb39ce5` → `25e48cc`). Split-table ↔ deployed
> holdout equivalence is verified for all 32 drugs. **Never resolve a holdout any other way** — if you
> find yourself reading `train_val_eval` directly, you are reproducing this bug.
>
> **The fine-tunes were never affected**, which is why the July checkpoints remain authoritative.

The split logic is designed so that **no Sample ID can appear in more than one split within a single training run**, and the evaluate holdout is preserved across the entire k-fold sweep.

- **Single-split.** `add_splits()` shuffles unique `Sample` values, partitions into train 70 / validate 10 / evaluate 20. Tested in [tests/engine/finetune/test_split_utils.py::test_add_splits_no_overlap](tests/engine/finetune/test_split_utils.py).
- **K-fold.** Evaluate selected first and removed from the pool; remaining samples partitioned into mutually disjoint validation folds. For any `(fold, seed)`: `evaluate ∩ train = ∅`, `evaluate ∩ validate = ∅`, `train ∩ validate = ∅`. Across folds, **train sets share samples** (intrinsic to k-fold; only validate rotates). Evaluate is identical across every `(fold, seed)` when `evaluate_seed` is held constant. Tested in [tests/engine/finetune/test_split_utils.py](tests/engine/finetune/test_split_utils.py) and [tests/apps/kleb/test_pt_training_pipeline.py](tests/apps/kleb/test_pt_training_pipeline.py).

**Caveats — what these guarantees do NOT cover:**

- **Duplicate isolates under different accessions.** Split is over unique `Sample` values. If one biological isolate appears under multiple accessions, those copies are split independently and could land in both train and evaluate. Deduplication is an upstream metadata problem.
- **Bacformer pre-training overlap.** Bacformer was pre-trained on MAGs / complete genomes. Samples in our evaluate set may have been in that corpus — representation-level leakage not addressable by sample splitting in this repo.
- **Changing `--evaluate-seed` mid-experiment.** Evaluate holdout is only stable while `evaluate_seed` is held constant. Pin once per experiment.
- **Pre-existing `train_val_eval` column when `--n-folds` is set.** Ignored in k-fold mode — a sample previously labelled `evaluate` may end up in `train` for some fold. By design; k-fold owns its own splitting. **This is the exact gap the read-out leak fell through** — the column still exists and still looks authoritative to a reader who does not know it is ignored.
- **Anything that resolves a holdout without `engine.splits.load_splits`.** The guarantees above cover split *generation* only. A consumer reading the wrong split is not a split bug and will not be caught by any test of the splitter.

## Code style

- Line length: 120 characters
- Docstrings: NumPy convention
- Ruff rules: B, BLE, C4, D, E, F, I, RUF100, TID, UP, W
- Python 3.10–3.14
