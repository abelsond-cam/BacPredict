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
#   heads-named <store>     CPU: one linear head per NAMED node (gyrA/parC/gyrB by default), on the whole
#                           train split, scored on the split table's holdout. <store> is esm | bacformer.
#   heads-all <store>       CPU: one head per node carried single-copy by more than MIN_PREVALENCE of the
#                           train genomes. Needs HEADS_TIME and HEADS_MEM, sized from the named run.
#   read-heads [<store>]    print the named nodes' rows, and where they rank among all fitted nodes.
#
# The head is the one pinned for every read-out step (segment_amr_lr/fit_lr.LOGREG_KW): standardise, then L2
# logistic regression, C = 1, lbfgs, no class weights. Selection number = N_FOLDS-fold out-of-fold AUROC on
# the train carriers; reported number = the full-train fit scored on the holdout carriers. `validate` is not
# used. Heads are fitted on CARRIERS ONLY (present genes, no zero-imputation) — the right comparison for a
# variant in a core gene, where presence/absence carries nothing.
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
# HEADS_IMPUTE=1 fits every node over the FULL read universe with a 0-vector where the node is absent,
# instead of on its carriers only, and writes to its own `*_imputed_zero` directory. That is what makes
# nodes RANKABLE: a carrier-only AUROC is computed on a different subset of the holdout for every node
# (117 to 1,393 genomes of differing difficulty here), so two of them are not on the same denominator and
# a rank over them is not valid. Carrier-only remains the right read for ONE named node on its own.
#
# Overrides: PA_ESM_DIR, PA_BACFORMER_STORE, PA_BACFORMER_STORE_SMOKE, STORE_SHARDS, STORE_TIME,
# STORE_SMOKE_N, STORE_DTYPE, PA_NODE_LOGS, HEADS_IMPUTE.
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
SPLITS=${PA_SPLITS:-$ROOT/processed/cross_species_psaonly_v2/splits}
NUNA=${PA_NUNA:-$ROOT/processed/paeruginosa_cabbage_v2/nuna/nuna_assignments_L7n00.parquet}
HEADS_OUT=${PA_HEADS_OUT:-$ROOT/processed/paeruginosa_cabbage_v2/linear_heads}
DRUG=${PA_DRUG:-ciprofloxacin}
NAMED_NODES=${PA_NAMED_NODES:-1762 2204 3116}   # gyrA, parC, gyrB (Nuna L7n00)
MIN_PREVALENCE=${PA_MIN_PREVALENCE:-0.10}
N_FOLDS=${PA_N_FOLDS:-5}
SEED=${PA_SEED:-1}
HEADS_TASK=src/bacpredict/engine/segment_amr_lr/scripts/per_segment_lr_task.sh
CPU_PARTITION=${BACPREDICT_CPU_PARTITION-icelake-himem}
CPU_FLAGS=(--account="${BACPREDICT_CPU_ACCOUNT:-FLOTO-PROJECT-K-SL2-CPU}"
           ${CPU_PARTITION:+--partition="$CPU_PARTITION"})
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
    local t
    for t in "$TASK" "$HEADS_TASK"; do
        cmp -s "$REPO/$t" "$ar/$t" || { echo "ARRAY_REPO's $t is not this driver's: run from ARRAY_REPO" >&2
                                        return 1; }
    done
    echo "$ar"
}
store_dir() {  # store_dir <esm|bacformer> -> the per-protein store that head reads
    case $1 in esm) echo "$ESM" ;; bacformer) echo "$STORE" ;;
        *) echo "unknown store kind $1 (expected esm or bacformer)" >&2; return 2 ;;
    esac
}
head_out() {  # head_out <esm|bacformer> <named|all> -> this run's output directory
    case $1 in esm) local sub=esm ;; bacformer) local sub=bacformer_frozen ;;
        *) echo "unknown store kind $1" >&2; return 2 ;;
    esac
    # HEADS_IMPUTE redirects to its own directory. The two absence modes produce tables with the same
    # filename and the same columns, differing only in `impute_mode` — writing both to one directory
    # would silently overwrite a ranking with one that is not on the same denominator.
    local suffix=${HEADS_IMPUTE:+_imputed_zero}
    case $2 in named) echo "$HEADS_OUT/$DRUG/$sub/named_nodes$suffix" ;;
        all) echo "$HEADS_OUT/$DRUG/$sub$suffix" ;; esac
}
head_exports() {  # head_exports <checkout> <store kind> <out dir> [SEGMENTS=…] [SEGMENT_BATCH_SIZE=…]
    local ar=$1 kind=$2 out=$3 kv segs= batch=; shift 3
    for kv in "$@"; do
        case $kv in SEGMENTS=*) segs=${kv#SEGMENTS=} ;; SEGMENT_BATCH_SIZE=*) batch=${kv#SEGMENT_BATCH_SIZE=} ;;
            *) echo "head_exports: unexpected $kv" >&2; return 1 ;;
        esac
    done
    local s="ALL,REPO=$ar,EXPECT_SHA=$(git -C "$ar" rev-parse HEAD),SEGMENT_TYPE=node,DRUG=$DRUG"
    s+=",SPLIT_TABLE=$SPLITS/${DRUG}_split.csv,OUT_DIR=$out,EMBED_DIR=$(store_dir "$kind"),STORE_KIND=$kind"
    s+=",NUNA=$NUNA,MIN_PREVALENCE=$MIN_PREVALENCE,N_FOLDS=$N_FOLDS,SEED=$SEED,STORE_DTYPE=float32"
    # MAX_TRAIN_GENOMES is written EMPTY on purpose: the Kleb/TB ranking subsamples train to 2,000 balanced
    # genomes, and this screen deliberately does not — every train genome is fitted.
    s+=",MAX_TRAIN_GENOMES=,N_JOBS=${HEADS_JOBS:-4},SEGMENTS=$segs,SEGMENT_BATCH_SIZE=$batch"
    s+=",IMPUTE_ABSENT_ZERO=${HEADS_IMPUTE:-}"
    printf '%s' "$s"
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
heads-named)
    ar=$(pinned); kind=${1:?"usage: heads-named esm|bacformer"}
    out=$(head_out "$kind" named)
    [[ -s $SPLITS/${DRUG}_split.csv ]] || { echo "no split table at $SPLITS/${DRUG}_split.csv" >&2; exit 1; }
    [[ -s $NUNA ]] || { echo "no Nuna assignment table at $NUNA" >&2; exit 1; }
    (( $(live "pa-heads-named-$kind") == 0 )) || { echo "pa-heads-named-$kind is already live" >&2; exit 1; }
    # mem: the assignment table is 55.8 M rows; dictionary-encoded and filtered to the swept genomes it is a
    # few GB at peak, and three nodes' matrices are 3 x 5,915 x 960 x 4 B = 68 MB. 48G is ~3x the measured
    # peak of the probe that read the same table. time: one read of the table plus one sweep of ~5,900
    # genomes' .pt files; a short job, so ~1.5x a 40-minute guess.
    submit CPU "${CPU_FLAGS[@]}" --cpus-per-task="${HEADS_JOBS:-4}" --mem="${HEADS_MEM:-48G}" \
        --time="${HEADS_TIME:-01:00:00}" --job-name="pa-heads-named-$kind" --chdir="$LOGS" \
        --output="$LOGS/%x-%j.out" --error="$LOGS/%x-%j.out" \
        --export="$(head_exports "$ar" "$kind" "$out" "SEGMENTS=$NAMED_NODES")" "$ar/$HEADS_TASK"
    ;;
heads-all)
    ar=$(pinned); kind=${1:?"usage: heads-all esm|bacformer"}
    out=$(head_out "$kind" all)
    : "${HEADS_TIME:?set it from the named run, scaled by nodes fitted and padded}"
    : "${HEADS_MEM:?set it from the named run MaxRSS plus SEGMENT_BATCH_SIZE x genomes x 960 x 4 bytes}"
    (( $(live "pa-heads-all-$kind") == 0 )) || { echo "pa-heads-all-$kind is already live" >&2; exit 1; }
    submit CPU "${CPU_FLAGS[@]}" --cpus-per-task="${HEADS_JOBS:-16}" --mem="$HEADS_MEM" \
        --time="$HEADS_TIME" --job-name="pa-heads-all-$kind" --chdir="$LOGS" \
        --output="$LOGS/%x-%j.out" --error="$LOGS/%x-%j.out" \
        --export="$(head_exports "$ar" "$kind" "$out" "SEGMENT_BATCH_SIZE=${HEADS_BATCH:-500}")" \
        "$ar/$HEADS_TASK"
    ;;
read-heads)
    kind=${1:-esm}
    "$REPO/.venv/bin/python" -I - "$(head_out "$kind" named)" "$(head_out "$kind" all)" "$DRUG" \
        "$NAMED_NODES" <<'EOF'
# The named nodes' rows, and where they sit among every fitted node -- in two strata, because a core gene
# competes with other core genes, not with accessory presence/absence.
import sys
from pathlib import Path
import pandas as pd
named_dir, all_dir, drug, nodes = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4].split()
oof, ev = f"lr_auroc_{drug}", f"eval_auroc_{drug}"
for label, d in (("named", named_dir), ("all", all_dir)):
    t = d / f"per_node_lr_{drug}.csv"
    if not t.exists():
        print(f"{label}: no table at {t}")
        continue
    df = pd.read_csv(t)
    print(f"\n== {label}: {len(df)} nodes fitted, from {t}")
    rows = df[df.node_id.astype(str).isin(nodes)]
    print(rows[["node_id", "prevalence", oof, ev, "n_train", "n_pos", "n_eval", "n_eval_pos"]].to_string(index=False)
          if len(rows) else "  none of the named nodes are in this table")
    if label == "all" and len(df):
        for name, sub in (("core (prevalence > 0.99)", df[df.prevalence > 0.99]), ("all fitted", df)):
            sub = sub.sort_values(oof, ascending=False).reset_index(drop=True)
            print(f"  rank within {name} (n={len(sub)}):")
            for n in nodes:
                hit = sub.index[sub.node_id.astype(str) == n]
                if len(hit):
                    i = int(hit[0])
                    r = sub.loc[i]
                    print(f"    node {n}: rank {i + 1}/{len(sub)} by out-of-fold "
                          f"({oof}={r[oof]:.3f}, {ev}={r[ev]:.3f})")
            s2 = sub.sort_values(ev, ascending=False).reset_index(drop=True)
            for n in nodes:
                hit = s2.index[s2.node_id.astype(str) == n]
                if len(hit):
                    print(f"    node {n}: rank {int(hit[0]) + 1}/{len(s2)} by holdout")
EOF
    ;;
check-store)       write_samples; check_store "$STORE" ;;
check-store-smoke) write_samples; check_store "$STORE_SMOKE" "$SMOKE_N" ;;
*)
    echo "usage: ARRAY_REPO=<worktree> $0 {bacformer-store-smoke|bacformer-store|check-store|" \
         "check-store-smoke|heads-named <esm|bacformer>|heads-all <esm|bacformer>|read-heads [<store>]}" >&2
    exit 2 ;;
esac
