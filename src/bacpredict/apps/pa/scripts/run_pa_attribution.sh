#!/usr/bin/env bash
# Integrated-gradients attribution of the rung-2 P. aeruginosa fine-tunes on the pseudogene-inclusive store,
# PROJECT_STATE §3.9 Track D. From a CSD3 or EBI Codon login node, run from a detached worktree at the SHA to run
# (ARRAY_REPO, the shared .venv linked):
#
#   ARRAY_REPO=<worktree> bash src/bacpredict/apps/pa/scripts/run_pa_attribution.sh <stage> [drug ...]
#
#   baseline  CPU job (D2): ONE cohort-mean protein over the union of the 8 committed cohorts
#             (apps/pa/attribution_cohorts/*.csv), each genome once, from esm_with_pseudogenes/. Run it only after
#             that store has passed its check: a missing genome fails the build.
#   node-baseline <drug>   CPU job: ONE susceptible consensus PER NUNA NODE, from that drug's split table — the
#             wild-type reference substitution uses, computed for every node so a whole genome gets a per-slot
#             baseline. Needs PA_NUNA and PA_SPLIT_DIR. Then run `submit` with PA_NODE_BASELINE set, and IG measures
#             each protein against its own gene's susceptible consensus instead of one generic protein, at no extra
#             cost: IG's baseline is a tensor the same shape as the input, so it is still n_steps passes per genome.
#   smoke     GPU job (D3): the first PA_SMOKE_N (4) genomes of the ciprofloxacin cohort, into OUT/smoke/. Measures
#             s/genome on the full-size store and gives four baseline logits to compare.
#   submit    one GPU array per drug (the 8, or those named), PA_ATTR_SHARDS (10) shards each. PA_ATTR_TIME must be set
#             — from the smoke's measured s/genome × genomes per shard, padded ×3 (a long job). Per the plan this runs
#             only once P4 has been read. A resubmit resumes: finished genomes with the same inputs are skipped.
#   check     per drug: cohort genomes with an output, failures from the shard manifests, s/genome, completeness and the
#             spread of f(baseline) across genomes. A genome counts only if its parquet records this run's inputs
#             (store, baseline sha256, checkpoint, steps, precision); exits 1 if any is missing, stale or failed.
#             Writes OUT/<drug>_ig_fp32/missing.csv.
#   check-smoke   the same, on the smoke's output (it reports 4 of the 300 done)
#
# The method is §3.1's of record: integrated_gradients, cohort-mean baseline, n_steps 200, fp32, the logit target.
# Each task (pa_attribution_task.sh) runs the checkout's code and reads the checkout's committed cohorts.
#
# Output (OUT, default $AMR/processed/paeruginosa_cabbage_v2/attribution):
#   baseline/cohort_mean_protein_union8.{pt,json}   <drug>_ig_fp32/<Sample>_attribution.parquet + shard manifests
#   smoke/ciprofloxacin_ig_fp32   — with a node baseline the directory carries the gate (…_node_zero), and
#   for gradient_shap the draw (…_shap20_random_fp32_node_zero), so two settings never share a filename./
# Overrides: PA_ESM_DIR, PA_PARQUET_DIR, PA_MODELS, PA_ATTR_OUT, PA_ATTR_LOGS, PA_ATTR_SHARDS, PA_ATTR_TIME, PA_SMOKE_N.
# Per-slot baseline: PA_NUNA (assignment parquet), PA_SPLIT_DIR (<drug>_split.csv lives here), PA_NODE_BASELINE (set on
# `smoke`/`submit` to use it; node-baseline writes it to OUT/baseline/node_susceptible_<drug>.pt by default),
# PA_COHORT_DIR (the cohort CSVs to attribute; default apps/pa/attribution_cohorts), PA_MIN_DONORS, PA_BELOW_GATE (zero|hold|cohort_mean), PA_BANK_SIZE (0), PA_DISPLACEMENT (1 to also write
# one-step IG), PA_METHOD (integrated_gradients | gradient_shap), PA_SHAP_{SAMPLES,DRAW,SEED} (random, 0; the
# sample count and the donor gate default to engine/explain/attribution_config.py),
# PA_DEPENDENCY (a SLURM --dependency expression, e.g. afterok:58484366: every job this invocation submits
# waits on it. Scheduling only — no dependent run reads another's output),
# PA_N_STEPS (200; a value other than 200 gets its own directory and job name), PA_JOB_SUFFIX (appended to the
# job name only: two runs that differ solely by model — a different PA_MODELS and PA_ATTR_OUT — would otherwise
# share a name, and live() refuses the second as a duplicate of the first).
# ⚠ These change what every score means, so give them their own PA_ATTR_OUT.
# Cluster: BACPREDICT_{GPU,CPU}_{ACCOUNT,PARTITION}, BACPREDICT_GPU_GRES, BACPREDICT_LOGS — CSD3's when unset; Codon's
# profile (~/.bashrc.d/codon_env.sh) sets them. A partition variable set but EMPTY drops --partition: Codon's submit
# plugin refuses any partition named *gpu* and routes a --gres job itself (short_gpu if <= 4 h, else gpu).
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
ESM=${PA_ESM_DIR:-$ROOT/processed/esm_with_pseudogenes}
PARQ=${PA_PARQUET_DIR:-$ROOT/processed/protein_sequences_with_pseudogenes}
MODELS=${PA_MODELS:-$ROOT/processed/cross_species_psaonly_v2/models}
OUT=${PA_ATTR_OUT:-$ROOT/processed/paeruginosa_cabbage_v2/attribution}
BASELINE=$OUT/baseline/cohort_mean_protein_union8.pt
LOGS=${PA_ATTR_LOGS:-${BACPREDICT_LOGS:-/rds/user/dca36/hpc-work/logs}}
GPU_PARTITION=${BACPREDICT_GPU_PARTITION-ampere} CPU_PARTITION=${BACPREDICT_CPU_PARTITION-icelake-himem}
GPU_FLAGS=(--account="${BACPREDICT_GPU_ACCOUNT:-FLOTO-SL2-GPU}" ${GPU_PARTITION:+--partition="$GPU_PARTITION"}
           --gres="${BACPREDICT_GPU_GRES:-gpu:1}")
CPU_FLAGS=(--account="${BACPREDICT_CPU_ACCOUNT:-FLOTO-PROJECT-K-SL2-CPU}" ${CPU_PARTITION:+--partition="$CPU_PARTITION"})
SHARDS=${PA_ATTR_SHARDS:-10}
NUNA=${PA_NUNA:-$ROOT/processed/paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet}
SPLIT_DIR=${PA_SPLIT_DIR:-$ROOT/processed/cross_species_psaonly_v2/splits}
BELOW_GATE=${PA_BELOW_GATE:-zero} BANK_SIZE=${PA_BANK_SIZE:-0}
METHOD=${PA_METHOD:-integrated_gradients} N_STEPS=${PA_N_STEPS:-200}
DRUGS=(amikacin tobramycin ciprofloxacin meropenem imipenem piperacillin-tazobactam ceftazidime cefepime)
TASK=src/bacpredict/apps/pa/scripts/pa_attribution_task.sh
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"

cfg() {  # one threshold from engine/explain/attribution_config.py, so no gate is written twice.
         # sys.path, not PYTHONPATH: -I implies -E, so the interpreter ignores the environment. The
         # shared .venv has its own bacpredict installed, and this checkout's must win.
    "$REPO/.venv/bin/python" -I -c \
        "import sys; sys.path.insert(0, '$REPO/src')
import bacpredict.engine.explain.attribution_config as c; print(c.$1)"
}
MIN_DONORS=${PA_MIN_DONORS:-$(cfg SUBSTITUTION_GATE_MIN_DONORS)}
COHORT_DIR=${PA_COHORT_DIR:-$REPO/src/bacpredict/apps/pa/attribution_cohorts}
SHAP_SAMPLES=${PA_SHAP_SAMPLES:-$(cfg DONOR_BANK_SIZE)}

pinned() {  # the checkout a task runs from: ARRAY_REPO, clean, with this driver's task script
    local ar=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run}
    git -C "$ar" rev-parse HEAD >/dev/null 2>&1 || { echo "ARRAY_REPO=$ar is not a git checkout" >&2; return 1; }
    [[ -z $(git -C "$ar" status --porcelain --untracked-files=no) ]] || {
        echo "ARRAY_REPO=$ar has modified tracked files: what would run is at no SHA" >&2; return 1; }
    cmp -s "$REPO/$TASK" "$ar/$TASK" || { echo "ARRAY_REPO's $TASK is not this driver's: run from ARRAY_REPO" >&2
                                          return 1; }
    echo "$ar"
}
submit() {  # sbatch, then the resource line the global rules require (read back from SLURM).
            # PA_DEPENDENCY is passed through verbatim (e.g. afterok:12345) so a run can be queued behind
            # another and start as it finishes. It is a *scheduling* order only: nothing in a dependent run
            # reads the other's output, so a wrong id delays or cancels the job, it never mixes two runs.
    local kind=$1 id job; shift; mkdir -p "$LOGS"
    if [[ -n ${PA_DEPENDENCY:-} ]]; then set -- --dependency="$PA_DEPENDENCY" "$@"; fi
    id=$(sbatch --parsable "$@"); id=${id%%;*}
    job=$(scontrol show job "$id")
    echo "JOB $id $(grep -m1 -oE 'JobName=[^ ]+' <<<"$job") | $kind | $(grep -m1 -oE 'ReqTRES=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'TimeLimit=[^ ]+' <<<"$job") | $(grep -m1 -oE 'Partition=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'Account=[^ ]+' <<<"$job")"
}
live() {  # how many of my queued or running jobs are named exactly $1 (a failed squeue exits)
    local jobs; jobs=$(squeue -u "$USER" -h -o '%j') || { echo "squeue failed" >&2; exit 1; }
    grep -cxF "$1" <<<"$jobs" || true
}
drugs() {  # the drugs named on the command line (each must be one of the 8), else all 8
    local d
    (( $# )) || { printf '%s\n' "${DRUGS[@]}"; return; }
    for d in "$@"; do
        [[ " ${DRUGS[*]} " == *" $d "* ]] || { echo "unknown drug $d (expected one of: ${DRUGS[*]})" >&2; exit 2; }
        echo "$d"
    done
}
common() {  # the exports every task gets: the checkout, its SHA, the store, the baseline; LIMIT and N_SHARDS blank
            # unless the stage sets them, so nothing exported in the login shell leaks into a run
    printf 'ALL,REPO=%s,EXPECT_SHA=%s,ESM=%s,PARQ=%s,BASELINE=%s,LIMIT=,N_SHARDS=,NUNA=%s,MIN_DONORS=%s,%s' \
        "$1" "$(git -C "$1" rev-parse HEAD)" "$ESM" "$PARQ" "$BASELINE" "$NUNA" "$MIN_DONORS" \
        "COHORT_DIR=$COHORT_DIR,BELOW_GATE=$BELOW_GATE,BANK_SIZE=$BANK_SIZE,NODE_BASELINE=${PA_NODE_BASELINE:-},DISPLACEMENT=${PA_DISPLACEMENT:-0},METHOD=$METHOD,N_STEPS=$N_STEPS,SHAP_SAMPLES=$SHAP_SAMPLES,SHAP_DRAW=${PA_SHAP_DRAW:-random},SHAP_SEED=${PA_SHAP_SEED:-0}"
}
need_baseline() {  # a per-slot run needs the cohort-mean baseline only as the below-gate fallback
    if [[ -n ${PA_NODE_BASELINE:-} ]]; then
        [[ -s ${PA_NODE_BASELINE} && -s ${PA_NODE_BASELINE%.*}.json ]] || {
            echo "no node baseline (or its manifest) at $PA_NODE_BASELINE: run the node-baseline stage" >&2; exit 1; }
        # An `&& return` here would depend on not being the function's last command under `set -e`.
        if [[ $BELOW_GATE != cohort_mean ]]; then return 0; fi
    fi
    [[ -s $BASELINE && -s ${BASELINE%.*}.json ]] || { echo "no baseline at $BASELINE: run the baseline stage" >&2
                                                     exit 1; }
}
cohort_tag() {  # empty for the default cohorts, else what names this one apart (e.g. thinned_k6)
    local b; b=$(basename "$COHORT_DIR"); b=${b#attribution_cohorts}; b=${b#_}; echo "${b//[^A-Za-z0-9_-]/}"
}
job_tag() {  # a short, SLURM-safe suffix so two settings are two jobs, not one refused by live()
    local tag=""
    if [[ $METHOD == gradient_shap ]]; then tag="-shap"; fi
    if [[ -n ${PA_NODE_BASELINE:-} ]]; then tag="$tag-$BELOW_GATE"; fi
    if [[ $METHOD != gradient_shap && $N_STEPS != 200 ]]; then tag="$tag-s$N_STEPS"; fi
    if [[ -n $(cohort_tag) ]]; then tag="$tag-$(cohort_tag)"; fi
    # The model is not in the tag: it is PA_MODELS, and two models write two PA_ATTR_OUT trees whose run_tag
    # directories have the same name. Name them apart here or live() takes the second for the first.
    if [[ -n ${PA_JOB_SUFFIX:-} ]]; then tag="$tag-${PA_JOB_SUFFIX//[^A-Za-z0-9_-]/}"; fi
    echo "$tag"
}
run_tag() {  # one directory per set of scores. Two below-gate rules write the same filename with the same
             # columns and differ only in a metadata cell, so sharing a directory would let one silently
             # overwrite the other and leave no way to compare them.
    local tag=ig_fp32
    if [[ $METHOD == gradient_shap ]]; then tag="shap${SHAP_SAMPLES}_${PA_SHAP_DRAW:-random}_fp32"; fi
    if [[ -n ${PA_NODE_BASELINE:-} ]]; then tag="${tag}_node_${BELOW_GATE}"; fi
    if [[ $METHOD != gradient_shap && $N_STEPS != 200 ]]; then tag="${tag}_s${N_STEPS}"; fi
    # A different cohort is a different set of scores, exactly as a different below-gate rule is: the parquets
    # have the same names and the same columns, so sharing a directory would let one hide the other and leave
    # `check` comparing a tree against a cohort that did not produce it.
    if [[ -n $(cohort_tag) ]]; then tag="${tag}_$(cohort_tag)"; fi
    echo "$tag"
}
claim() {  # claim <out dir> <sha>: one output directory holds one code version. The resume rule in gene_attribution
           # compares store, baseline, checkpoint and IG steps, not code, so a new SHA must start a new directory.
    local f=$1/CODE_SHA
    if [[ -s $f && $(<"$f") != "$2" ]]; then
        echo "$1 holds outputs of code $(<"$f"), not $2: move them aside, or give PA_ATTR_OUT a new directory" >&2
        exit 1
    fi
    mkdir -p "$1"; echo "$2" >"$f"
}

stage=${1:-}; shift || true
case $stage in
baseline)
    ar=$(pinned)
    [[ ! -e $BASELINE ]] || { echo "$BASELINE exists: move it aside to rebuild (every IG output records its sha256)"
                              exit 1; }
    (( $(live pa-attr-baseline) == 0 )) || { echo "a pa-attr-baseline job is already queued or running" >&2; exit 1; }
    mkdir -p "$OUT/baseline"
    # mem: one genome's tensor at a time (~8,000 × 960 fp32 ≈ 30 MB) plus the running sum; 2 himem cores = 13.5 GB.
    # time: ~1,225 .pt reads from RDS, minutes; a short job, so ~1.5× a 20-minute guess.
    submit CPU "${CPU_FLAGS[@]}" --cpus-per-task=2 --mem=12G \
        --time=00:30:00 --job-name=pa-attr-baseline --chdir="$OUT/baseline" \
        --output="$LOGS/%x-%j.out" --error="$LOGS/%x-%j.out" \
        --export="$(common "$ar"),MODE=baseline" "$ar/$TASK"
    ;;
node-baseline)
    ar=$(pinned)
    d=${1:?name the drug whose labels define "susceptible", e.g. ciprofloxacin}
    [[ " ${DRUGS[*]} " == *" $d "* ]] || { echo "unknown drug $d (expected one of: ${DRUGS[*]})" >&2; exit 2; }
    [[ -s $NUNA ]] || { echo "no Nuna assignment table at $NUNA (set PA_NUNA)" >&2; exit 1; }
    [[ -s $SPLIT_DIR/${d}_split.csv ]] || { echo "no split table at $SPLIT_DIR/${d}_split.csv" >&2; exit 1; }
    (( $(live "pa-node-baseline-$d") == 0 )) || { echo "pa-node-baseline-$d is already queued or running" >&2
                                                  exit 1; }
    # Set PA_NODE_BASELINE rather than appending a second NODE_BASELINE= to the export list: common() already
    # emits one from it, and SLURM's behaviour on a duplicate --export key is not something to rely on.
    PA_NODE_BASELINE=${PA_NODE_BASELINE:-$OUT/baseline/node_susceptible_$d.pt}
    out=$PA_NODE_BASELINE
    [[ ! -e $out ]] || { echo "$out exists: move it aside to rebuild (every IG output records its sha256)"; exit 1; }
    mkdir -p "$(dirname "$out")"
    # mem: one genome at a time (~8,000 x 960 fp32 ~ 30 MB) plus a float64 sum over ~60k nodes (~460 MB) and, with a
    # bank, ~1.1 GB more. time: ~2,700 .pt reads plus two passes over the 56M-row Nuna table; ~1.5x a 60-minute guess.
    submit CPU "${CPU_FLAGS[@]}" --cpus-per-task=4 --mem=24G \
        --time=01:30:00 --job-name="pa-node-baseline-$d" --chdir="$(dirname "$out")" \
        --output="$LOGS/%x-%j.out" --error="$LOGS/%x-%j.out" \
        --export="$(common "$ar"),MODE=node-baseline,DRUG=$d,SPLIT_TABLE=$SPLIT_DIR/${d}_split.csv" \
        "$ar/$TASK"
    ;;
smoke)
    ar=$(pinned); need_baseline
    smoke_job=pa-attr-smoke$(job_tag)
    (( $(live "$smoke_job") == 0 )) || { echo "a $smoke_job job is already queued or running" >&2; exit 1; }
    out=$OUT/smoke/ciprofloxacin_$(run_tag); claim "$out" "$(git -C "$ar" rev-parse HEAD)"
    # time: TB measured 162 s/genome at ~4,000 proteins; PsA genomes run to ~6,400, so ~4-7 min each, four of them,
    # plus the model load: ~35 min, ×1.5. mem: as run_gene_attribution.sh (the model sits on the GPU).
    # --nodes=1 --ntasks=1 are required: CSD3's site filter refuses a sub-node GPU job that leaves the node count open.
    submit "GPU x1" "${GPU_FLAGS[@]}" --nodes=1 --ntasks=1 --cpus-per-task=8 \
        --mem=32G --time=00:50:00 --job-name="$smoke_job" --chdir="$out" \
        --output="$LOGS/%x-%j.out" --error="$LOGS/%x-%j.out" \
        --export="$(common "$ar"),MODE=ig,DRUG=ciprofloxacin,CHECKPOINT=$MODELS/ciprofloxacin,OUT_DIR=$out,LIMIT=${PA_SMOKE_N:-4}" \
        "$ar/$TASK"
    ;;
submit)
    ar=$(pinned); need_baseline
    : "${PA_ATTR_TIME:?set PA_ATTR_TIME from the smoke: measured s/genome × $((300 / SHARDS)) genomes per shard, ×3}"
    sel=$(drugs "$@")  # an assignment, so an unknown drug stops the stage here
    for d in $sel; do  # every drug checked before any is submitted
        [[ -d $MODELS/$d ]] || { echo "no rung-2 model at $MODELS/$d" >&2; exit 1; }
        (( $(live "pa-attr-$d$(job_tag)") == 0 )) || { echo "pa-attr-$d$(job_tag) is already queued or running" >&2
                                                         exit 1; }
    done
    for d in $sel; do
        out=$OUT/${d}_$(run_tag); claim "$out" "$(git -C "$ar" rev-parse HEAD)"
        submit "GPU x1" "${GPU_FLAGS[@]}" --nodes=1 --ntasks=1 --cpus-per-task=8 \
            --mem=32G --time="$PA_ATTR_TIME" --array=0-$((SHARDS - 1)) --job-name="pa-attr-$d$(job_tag)" --chdir="$out" \
            --output="$LOGS/%x-%A_%a.out" --error="$LOGS/%x-%A_%a.out" \
            --export="$(common "$ar"),MODE=ig,DRUG=$d,CHECKPOINT=$MODELS/$d,OUT_DIR=$out,N_SHARDS=$SHARDS" \
            "$ar/$TASK"
    done
    ;;
check | check-smoke)
    need_baseline
    if [[ $stage == check-smoke ]]; then sel=ciprofloxacin; else sel=$(drugs "$@"); fi
    rc=0
    for d in $sel; do
        out=$OUT/${d}_$(run_tag) expect_all=1
        [[ $stage == check ]] || { out=$OUT/smoke/ciprofloxacin_$(run_tag); expect_all=0; }
        [[ -d $out ]] || { echo "$d: no output directory $out"; rc=1; continue; }
        "$REPO/.venv/bin/python" -I - "$COHORT_DIR/$d.csv" "$out" "$expect_all" \
            "$BASELINE" "$MODELS/$d" "$ESM" "$PARQ" "${PA_NODE_BASELINE:-}" "$MIN_DONORS" "$BELOW_GATE" \
            "$METHOD" "$N_STEPS" <<'EOF' || rc=1
# A genome is done only if its parquet was attributed from the inputs this run would use: the same store, baseline
# (sha256), checkpoint, IG steps, precision and method, the keys gene_attribution writes into every parquet's metadata.
# Failures come from the shard manifests, newest file last, for genomes that are not done.
import hashlib, json, sys
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
cohort, out, expect_all = pd.read_csv(sys.argv[1], dtype={"Sample": str}), Path(sys.argv[2]), sys.argv[3] == "1"
node_baseline = sys.argv[8]
want = {b"bacpredict_checkpoint": str(Path(sys.argv[5]).resolve()), b"bacpredict_esm_dir": str(Path(sys.argv[6]).resolve()),
        b"bacpredict_parquet_dir": str(Path(sys.argv[7]).resolve()), b"bacpredict_dtype": "fp32",
        b"bacpredict_method": sys.argv[11],
        b"bacpredict_n_steps": "na" if sys.argv[11] == "gradient_shap" else sys.argv[12]}
# A per-slot run records a node-baseline sha256 and its gate, and (unless cohort_mean is the fallback) no
# cohort-mean baseline at all. Comparing the wrong set would report every genome stale, or worse, accept a
# genome attributed against a different reference as satisfying this run.
if node_baseline:
    want[b"bacpredict_node_baseline_sha256"] = hashlib.sha256(Path(node_baseline).read_bytes()).hexdigest()
    want[b"bacpredict_min_donors"] = sys.argv[9]
    want[b"bacpredict_below_gate"] = sys.argv[10]
    want[b"bacpredict_baseline_sha256"] = (
        hashlib.sha256(Path(sys.argv[4]).read_bytes()).hexdigest() if sys.argv[10] == "cohort_mean" else "none")
else:
    want[b"bacpredict_baseline_sha256"] = hashlib.sha256(Path(sys.argv[4]).read_bytes()).hexdigest()
done, stale = [], []
for s in cohort.Sample:
    p = out / f"{s}_attribution.parquet"
    if p.exists():
        meta = pq.read_schema(p).metadata or {}
        (done if all(meta.get(k, b"").decode() == v for k, v in want.items()) else stale).append(s)
missing = cohort.loc[~cohort.Sample.isin(done), "Sample"]
missing.to_frame().to_csv(out / "missing.csv", index=False)
mans = sorted(out.glob("attribution_manifest_*.json"), key=lambda m: m.stat().st_mtime)
man = pd.DataFrame([r for m in mans for r in json.loads(m.read_text())])
last = man.drop_duplicates("Sample", keep="last").set_index("Sample") if len(man) else pd.DataFrame()
bad = last[(last.status != "ok") & ~last.index.isin(done)] if len(last) else last
print(f"{out.name}: {len(done)}/{len(cohort)} genomes done, {len(stale)} with outputs from other inputs, "
      f"{len(missing)} not done; {len(bad)} of those failed in the newest manifest that lists them")
if len(bad):
    print(bad[["status"] + [c for c in ("error",) if c in bad]].head(10).to_string())
ok = last[(last.status == "ok") & last.index.isin(done)] if len(last) else last
if len(ok) and "seconds" in ok:
    print(f"  s/genome median {ok.seconds.median():.0f} (max {ok.seconds.max():.0f}); "
          f"ms/protein median {(1000 * ok.seconds / ok.n_proteins).median():.1f}; "
          f"proteins median {ok.n_proteins.median():.0f}")
rows = []
for s in done:
    t = pq.read_table(out / f"{s}_attribution.parquet", columns=["attribution_logit", "base_logit", "baseline_logit"])
    a, f, f0 = (t.column(c).to_numpy() for c in ("attribution_logit", "base_logit", "baseline_logit"))
    rows.append((s, len(a), f[0], f0[0], a.sum() - (f[0] - f0[0])))
r = pd.DataFrame(rows, columns=["Sample", "n_proteins", "f_x", "f_baseline", "completeness_abs_err"])
if len(r):
    tail = ("" if sys.argv[11] == "gradient_shap" else
            f"; |completeness error| max {r.completeness_abs_err.abs().max():.4f}")
    print(f"  f(baseline) across genomes: min {r.f_baseline.min():+.4f} max {r.f_baseline.max():+.4f} "
          f"sd {r.f_baseline.std():.4f}{tail}")
    if len(r) <= 10:
        print(r.to_string(index=False))
sys.exit(1 if stale or len(bad) or (expect_all and len(missing)) else 0)
EOF
    done
    exit $rc
    ;;
*)
    sed -n '2,38p' "$0"; exit 2 ;;
esac
