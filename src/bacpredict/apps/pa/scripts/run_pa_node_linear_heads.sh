#!/usr/bin/env bash
# Is a drug's signal in the per-protein embedding at all? One linear head per Nuna node, ESM first and then
# the frozen Bacformer — the *P. aeruginosa* driver. Run from a login node, from a detached worktree at the
# SHA to run (ARRAY_REPO, the shared .venv linked):
#
#   ARRAY_REPO=<worktree> bash src/bacpredict/apps/pa/scripts/run_pa_node_linear_heads.sh <stage>
#
#   bacformer-store-smoke   GPU: the first STORE_SMOKE_N (10) genomes into OUT_SMOKE. Read it before the
#                           full build: it reports s/genome, the row count and the stored dtype, which is
#                           what the full build's wall time is sized from.
#   bacformer-store         GPU array, STORE_SHARDS contiguous shards of every genome with an ESM store.
#                           A resubmit resumes: finished genomes are skipped.
#   check-store             genomes with an output, failures from the shard manifests, s/genome, and the
#                           shape/dtype/finiteness of one written genome. Exits 1 if any genome is missing
#                           or any manifest records a failure.
#   check-store-smoke       the same, over the smoke's output.
#
# The store is organism-agnostic and built once for every drug: each genome's existing ESM-C `.pt` through
# one forward of the never-fine-tuned Bacformer, keeping its real-protein rows in flat order. The task is
# engine/embedding/scripts/bacformer_frozen_store_array.sh; the writer's module docstring has the method.
#
# Overrides: PA_ESM_DIR, PA_BACFORMER_STORE, PA_BACFORMER_STORE_SMOKE, STORE_SHARDS, STORE_TIME,
# STORE_SMOKE_N, STORE_DTYPE, PA_NODE_LOGS.
# Cluster: BACPREDICT_{GPU,CPU}_{ACCOUNT,PARTITION}, BACPREDICT_GPU_GRES, BACPREDICT_LOGS — CSD3's when
# unset; Codon's profile (~/.bashrc.d/codon_env.sh) sets them. A partition variable set but EMPTY drops
# --partition: Codon's submit plugin refuses any partition named *gpu* and routes a --gres job itself
# (short_gpu if <= 4 h, else gpu), so keep every GPU job at or under 4 h.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
ESM=${PA_ESM_DIR:-$ROOT/processed/esm_with_pseudogenes}
STORE=${PA_BACFORMER_STORE:-$ROOT/processed/bacformer_frozen_with_pseudogenes}
STORE_SMOKE=${PA_BACFORMER_STORE_SMOKE:-$ROOT/processed/bacformer_frozen_with_pseudogenes_smoke}
LOGS=${PA_NODE_LOGS:-${BACPREDICT_LOGS:-/rds/user/dca36/hpc-work/logs}}
GPU_PARTITION=${BACPREDICT_GPU_PARTITION-ampere}
GPU_FLAGS=(--account="${BACPREDICT_GPU_ACCOUNT:-FLOTO-SL2-GPU}" ${GPU_PARTITION:+--partition="$GPU_PARTITION"}
           --gres="${BACPREDICT_GPU_GRES:-gpu:1}")
SHARDS=${STORE_SHARDS:-8}
DTYPE=${STORE_DTYPE:-bf16}
SMOKE_N=${STORE_SMOKE_N:-10}
TASK=src/bacpredict/engine/embedding/scripts/bacformer_frozen_store_array.sh
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"

pinned() {  # the checkout a task runs from: ARRAY_REPO, clean, with this driver's task script
    local ar=${ARRAY_REPO:?set ARRAY_REPO to a detached worktree at the SHA to run}
    git -C "$ar" rev-parse HEAD >/dev/null 2>&1 || { echo "ARRAY_REPO=$ar is not a git checkout" >&2; return 1; }
    [[ -z $(git -C "$ar" status --porcelain --untracked-files=no) ]] || {
        echo "ARRAY_REPO=$ar has modified tracked files: what would run is at no SHA" >&2; return 1; }
    cmp -s "$REPO/$TASK" "$ar/$TASK" || { echo "ARRAY_REPO's $TASK is not this driver's: run from ARRAY_REPO" >&2
                                          return 1; }
    echo "$ar"
}
submit() {  # sbatch, then the resource line the global rules require (read back from SLURM)
    local kind=$1 id job; shift; mkdir -p "$LOGS"; id=$(sbatch --parsable "$@"); id=${id%%;*}
    job=$(scontrol show job "$id")
    echo "JOB $id $(grep -m1 -oE 'JobName=[^ ]+' <<<"$job") | $kind | $(grep -m1 -oE 'ReqTRES=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'TimeLimit=[^ ]+' <<<"$job") | $(grep -m1 -oE 'Partition=[^ ]+' <<<"$job")" \
         "| $(grep -m1 -oE 'Account=[^ ]+' <<<"$job")"
}
live() {  # how many of my queued or running jobs are named exactly $1 (a failed squeue exits)
    local jobs; jobs=$(squeue -u "$USER" -h -o '%j') || { echo "squeue failed" >&2; exit 1; }
    grep -cxF "$1" <<<"$jobs" || true
}
common() {  # the exports every task gets: the checkout, its SHA, the store seam, the precision
    echo "ALL,REPO=$1,EXPECT_SHA=$(git -C "$1" rev-parse HEAD),ESM_DIR=$ESM,DTYPE=$DTYPE,LIMIT=,N_SHARDS=,SAMPLES="
}
check_store() {  # check_store <out dir> <expect-all 0|1> [first-N of the work list]
    "$REPO/.venv/bin/python" -I - "$ESM" "$1" "$2" "${3:-0}" <<'EOF'
# Counted against the ESM store's own listing, never against the files that exist: a count of outputs
# would shrink with the cohort and still read as complete. A genome is done only if its .pt is readable,
# holds one plain [n_proteins, dim] matrix, and is finite.
import json, sys
from pathlib import Path
import torch
esm, out, expect_all, limit = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] == "1", int(sys.argv[4])
want = sorted(p.name[: -len("_esm_embeddings.pt")] for p in esm.glob("*_esm_embeddings.pt"))
if limit:  # the smoke built only the head of the work list; the rest are not "missing"
    want = want[:limit]
have = {p.name[: -len("_bacformer_embeddings.pt")] for p in out.glob("*_bacformer_embeddings.pt")}
missing = [s for s in want if s not in have]
part = list(out.glob("*.part"))
rows = [r for m in sorted((out / "manifests").glob("shard_*.json")) for r in json.loads(m.read_text())["genomes"]]
bad = [r for r in rows if r["status"] != "ok"]
ok = [r for r in rows if r["status"] == "ok"]
print(f"{out.name}: {len(have)}/{len(want)} genomes written, {len(missing)} missing, {len(bad)} failed, "
      f"{len(part)} unfinished .part files")
if ok:
    secs = sorted(r["seconds"] for r in ok)
    dims = {r["dim"] for r in ok}
    print(f"  s/genome median {secs[len(secs) // 2]:.2f} (max {secs[-1]:.2f}); dim {dims}; "
          f"proteins {min(r['n_proteins'] for r in ok)}-{max(r['n_proteins'] for r in ok)}")
for r in bad[:10]:
    print(f"  FAILED {r['Sample']}: {r['status']} {r.get('error', '')}")
if have:
    s = sorted(have)[0]
    t = torch.load(out / f"{s}_bacformer_embeddings.pt", map_location="cpu")["protein_embeddings"]
    finite = bool(torch.isfinite(t.float()).all())
    print(f"  {s}: {tuple(t.shape)} {t.dtype} finite={finite}")
    if t.dim() != 2 or not finite:
        sys.exit(1)
if missing and expect_all:
    (out / "missing.csv").write_text("Sample\n" + "\n".join(missing) + "\n")
    print(f"  wrote {out / 'missing.csv'}")
sys.exit(1 if bad or part or (expect_all and missing) else 0)
EOF
}

stage=${1:-}; shift || true
case $stage in
bacformer-store-smoke)
    ar=$(pinned)
    (( $(live pa-bacformer-store-smoke) == 0 )) || { echo "a smoke job is already queued or running" >&2; exit 1; }
    # mem: one genome at a time — a 6,500 x 960 bf16 forward peaked at 0.9 GiB of GPU on the Codon smoke, and the
    # host holds one .pt (~12 MB) plus the model; 32G is ample for a short job. time: 10 genomes at a guessed
    # <= 5 s each plus a ~30 s model load, so 20 min is already ~10x — a short job, kept tight so it backfills.
    submit "GPU x1" "${GPU_FLAGS[@]}" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
        --time=00:20:00 --job-name=pa-bacformer-store-smoke --chdir="$LOGS" \
        --output="$LOGS/%x-%j.out" --error="$LOGS/%x-%j.out" \
        --export="$(common "$ar"),OUT_DIR=$STORE_SMOKE,MANIFEST_DIR=$STORE_SMOKE/manifests,LIMIT=$SMOKE_N" \
        "$ar/$TASK"
    ;;
bacformer-store)
    ar=$(pinned)
    : "${STORE_TIME:?set it from the smoke: s/genome x genomes per shard, padded; keep it <= 04:00:00 or Codon routes the array off short_gpu}"
    (( $(live pa-bacformer-store) == 0 )) || { echo "a pa-bacformer-store array is already queued or running" >&2
                                               exit 1; }
    mkdir -p "$STORE/manifests"
    submit "GPU x1" "${GPU_FLAGS[@]}" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
        --time="$STORE_TIME" --array=0-$((SHARDS - 1)) --job-name=pa-bacformer-store --chdir="$LOGS" \
        --output="$LOGS/%x-%A_%a.out" --error="$LOGS/%x-%A_%a.out" \
        --export="$(common "$ar"),OUT_DIR=$STORE,MANIFEST_DIR=$STORE/manifests,N_SHARDS=$SHARDS" \
        "$ar/$TASK"
    ;;
check-store)       check_store "$STORE" 1 ;;
check-store-smoke) check_store "$STORE_SMOKE" 1 "$SMOKE_N" ;;
*)
    echo "usage: ARRAY_REPO=<worktree> $0 {bacformer-store-smoke|bacformer-store|check-store|check-store-smoke}" >&2
    exit 2 ;;
esac
