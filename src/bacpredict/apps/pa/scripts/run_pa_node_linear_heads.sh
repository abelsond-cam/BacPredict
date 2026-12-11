#!/usr/bin/env bash
# Is a drug's signal in the per-protein embedding at all? One linear head per Nuna node, ESM first and then
# the frozen Bacformer — the *P. aeruginosa* driver. Run from a login node, from a detached worktree at the
# SHA to run (ARRAY_REPO, the shared .venv linked):
#
#   ARRAY_REPO=<worktree> bash src/bacpredict/apps/pa/scripts/run_pa_node_linear_heads.sh <stage>
#
#   bacformer-store-smoke   GPU: the first STORE_SMOKE_N (10) genomes of the work list into OUT_SMOKE. Read it
#                           before the full build: it reports s/genome, row counts and the stored dtype, which
#                           is what the full build's wall time is sized from.
#   bacformer-store         GPU array, STORE_SHARDS contiguous shards of the work list. A resubmit resumes:
#                           finished genomes are skipped.
#   check-store             genomes with an output, failures from the shard manifests, s/genome, and the
#                           shape/dtype/finiteness of a few written genomes. Exits 1 if any genome is missing,
#                           any manifest records a failure, any store's row count disagrees with its input, or
#                           no manifest exists at all.
#   check-store-smoke       the same, over the smoke's output.
#
# The store is organism-agnostic and built once for every drug: each genome's existing ESM-C `.pt` through one
# forward of the never-fine-tuned Bacformer, keeping its real-protein rows in flat order. The task is
# engine/embedding/scripts/bacformer_frozen_store_array.sh; the writer's module docstring has the method.
#
# ⚠ **The work list is a file, not a directory listing.** Each stage writes the sorted sample list to
# $STORE_SAMPLES and hands the array both it and its md5. A shard is a contiguous slice of that list, so if the
# ESM directory gained a file mid-array a discovered list would shift every boundary after it and two tasks
# would own one genome — which is the one way two processes write one output at once. The task re-checks the
# md5 against the bytes it parses, so a list rewritten after submission stops the pending tasks (exit 3)
# instead of silently re-cutting them.
#
# Overrides: PA_ESM_DIR, PA_BACFORMER_STORE, PA_BACFORMER_STORE_SMOKE, STORE_SHARDS, STORE_TIME,
# STORE_SMOKE_N, STORE_DTYPE, PA_NODE_LOGS.
# Cluster: BACPREDICT_{GPU,CPU}_{ACCOUNT,PARTITION}, BACPREDICT_GPU_GRES, BACPREDICT_LOGS — CSD3's when unset;
# Codon's profile (~/.bashrc.d/codon_env.sh) sets them. A partition variable set but EMPTY drops --partition:
# Codon's submit plugin refuses any partition named *gpu* and routes a --gres job itself (short_gpu if <= 4 h,
# else gpu), so keep every GPU job at or under 4 h.
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
ESM=${PA_ESM_DIR:-$ROOT/processed/esm_with_pseudogenes}
STORE=${PA_BACFORMER_STORE:-$ROOT/processed/bacformer_frozen_with_pseudogenes}
STORE_SMOKE=${PA_BACFORMER_STORE_SMOKE:-$ROOT/processed/bacformer_frozen_with_pseudogenes_smoke}
SAMPLES_FILE=${PA_BACFORMER_SAMPLES:-$STORE/store_samples.txt}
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
write_samples() {  # the pinned work list: every genome with an ESM store, sorted, rewritten only when it changes
    local tmp; mkdir -p "$(dirname "$SAMPLES_FILE")"
    tmp=$(mktemp "$SAMPLES_FILE.XXXXXX")
    ls "$ESM" | sed -n 's/_esm_embeddings\.pt$//p' | LC_ALL=C sort -u >"$tmp"
    [[ -s $tmp ]] || { echo "no *_esm_embeddings.pt in $ESM" >&2; rm -f "$tmp"; exit 1; }
    # Rewriting an unchanged list would change nothing but its mtime; leaving it alone also leaves any live
    # array's md5 valid.
    if cmp -s "$tmp" "$SAMPLES_FILE"; then rm -f "$tmp"; else mv "$tmp" "$SAMPLES_FILE"; fi
    echo "work list: $(wc -l <"$SAMPLES_FILE" | tr -d ' ') genomes in $SAMPLES_FILE" >&2
}
samples_md5() { md5sum "$SAMPLES_FILE" | cut -d' ' -f1; }
exports() {  # exports <checkout> <out-dir> <manifest-dir> [LIMIT=n] [N_SHARDS=n] — each name exactly ONCE
             # (--export=ALL carries the login shell's environment, so LIMIT/N_SHARDS/SAMPLES are always
             # written, empty when the stage does not set them; a duplicated name would rely on SLURM's
             # last-wins, which is not documented)
    local ar=$1 out=$2 man=$3 kv limit= shards= s; shift 3
    for kv in "$@"; do
        case $kv in LIMIT=*) limit=${kv#LIMIT=} ;; N_SHARDS=*) shards=${kv#N_SHARDS=} ;;
            *) echo "exports: unexpected $kv" >&2; return 1 ;;
        esac
    done
    s="ALL,REPO=$ar,EXPECT_SHA=$(git -C "$ar" rev-parse HEAD),ESM_DIR=$ESM,DTYPE=$DTYPE"
    s+=",OUT_DIR=$out,MANIFEST_DIR=$man,SAMPLES=$SAMPLES_FILE,SAMPLES_MD5=$(samples_md5)"
    s+=",LIMIT=$limit,N_SHARDS=$shards"
    printf '%s' "$s"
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
check_store() {  # check_store <out dir> [first-N of the work list]
    "$REPO/.venv/bin/python" -I - "$SAMPLES_FILE" "$1" "${2:-0}" <<'EOF'
# Counted against the pinned work list, never against the files that exist: a count of outputs would shrink
# with the cohort and still read as complete. A genome is done only if its .pt holds one plain
# [n_proteins, dim] matrix whose row count equals the input row count its manifest recorded.
import json, sys
from pathlib import Path
import torch
samples_file, out, limit = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
want = [s for s in samples_file.read_text().split("\n") if s.strip()]
if limit:  # the smoke built only the head of the work list; the rest are not "missing"
    want = want[:limit]
have = {p.name[: -len("_bacformer_embeddings.pt")] for p in out.glob("*_bacformer_embeddings.pt")}
missing = [s for s in want if s not in have]
extra = sorted(have - set(want))
part = list(out.glob("*.part"))
mans = sorted((out / "manifests").glob("shard_*.json"))
rows = [r for m in mans for r in json.loads(m.read_text())["genomes"]]
bad = [r for r in rows if r["status"] != "ok"]
ok = [r for r in rows if r["status"] == "ok"]
# A resubmit overwrites its shard's manifest and, with --skip-existing, records only the genomes it still
# had to do -- so these per-genome numbers describe the last pass, not the whole build.
short = [r for r in ok if r.get("input_len") is not None and r["n_proteins"] != r["input_len"]]
zero = [r for r in ok if not r["n_proteins"]]
print(f"{out.name}: {len(want) - len(missing)}/{len(want)} of the work list written, {len(missing)} missing, "
      f"{len(bad)} failed, {len(part)} unfinished .part files, {len(extra)} files outside the list")
print(f"  {len(mans)} shard manifests, {len(rows)} genomes recorded in the last pass of each")
if ok:
    secs = sorted(r["seconds"] for r in ok)
    print(f"  s/genome median {secs[len(secs) // 2]:.2f} (max {secs[-1]:.2f}); dim {sorted({r['dim'] for r in ok})}; "
          f"proteins {min(r['n_proteins'] for r in ok)}-{max(r['n_proteins'] for r in ok)}")
for r in bad[:10]:
    print(f"  FAILED {r['Sample']}: {r['status']} {r.get('error', '')}")
for r in (short + zero)[:10]:
    print(f"  WRONG ROWS {r['Sample']}: wrote {r['n_proteins']} for input {r.get('input_len')}")
shapes = set()
for s in sorted(have)[:5] + sorted(have)[-5:]:
    t = torch.load(out / f"{s}_bacformer_embeddings.pt", map_location="cpu")["protein_embeddings"]
    shapes.add((t.dim(), int(t.shape[-1]), str(t.dtype), bool(torch.isfinite(t.float()).all())))
    print(f"  {s}: {tuple(t.shape)} {t.dtype} finite={bool(torch.isfinite(t.float()).all())}")
bad_shape = [s for s in shapes if s[0] != 2 or not s[3]]
if missing:
    (out / "missing.csv").write_text("Sample\n" + "\n".join(missing) + "\n")
    print(f"  wrote {out / 'missing.csv'}")
if not rows:
    print("  NO manifest rows: an empty manifests/ dir is not evidence of a clean build")
sys.exit(1 if (missing or bad or part or short or zero or bad_shape or not rows) else 0)
EOF
}

stage=${1:-}; shift || true
case $stage in
bacformer-store-smoke)
    ar=$(pinned); write_samples
    (( $(live pa-bacformer-store-smoke) == 0 )) || { echo "a smoke job is already queued or running" >&2; exit 1; }
    # mem: one genome at a time — a 6,500 x 960 bf16 forward peaked at 0.9 GiB of GPU on the Codon smoke, and the
    # host holds one .pt (~12 MB) plus the model; 32G is ample for a short job. time: 10 genomes at a measured
    # 0.2 s each plus a ~60 s model load, so 20 min is already ~15x — a short job, kept tight so it backfills.
    submit "GPU x1" "${GPU_FLAGS[@]}" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
        --time=00:20:00 --job-name=pa-bacformer-store-smoke --chdir="$LOGS" \
        --output="$LOGS/%x-%j.out" --error="$LOGS/%x-%j.out" \
        --export="$(exports "$ar" "$STORE_SMOKE" "$STORE_SMOKE/manifests" "LIMIT=$SMOKE_N")" \
        "$ar/$TASK"
    ;;
bacformer-store)
    ar=$(pinned); write_samples
    : "${STORE_TIME:?set it from the smoke: s/genome x genomes per shard, padded; keep it <= 04:00:00 or Codon routes the array off short_gpu}"
    (( $(live pa-bacformer-store) == 0 )) || { echo "a pa-bacformer-store array is already queued or running" >&2
                                               exit 1; }
    mkdir -p "$STORE/manifests"
    submit "GPU x1" "${GPU_FLAGS[@]}" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
        --time="$STORE_TIME" --array=0-$((SHARDS - 1)) --job-name=pa-bacformer-store --chdir="$LOGS" \
        --output="$LOGS/%x-%A_%a.out" --error="$LOGS/%x-%A_%a.out" \
        --export="$(exports "$ar" "$STORE" "$STORE/manifests" "N_SHARDS=$SHARDS")" \
        "$ar/$TASK"
    ;;
check-store)       write_samples; check_store "$STORE" ;;
check-store-smoke) write_samples; check_store "$STORE_SMOKE" "$SMOKE_N" ;;
*)
    echo "usage: ARRAY_REPO=<worktree> $0 {bacformer-store-smoke|bacformer-store|check-store|check-store-smoke}" >&2
    exit 2 ;;
esac
