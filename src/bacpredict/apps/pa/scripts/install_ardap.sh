#!/usr/bin/env bash
# Install ARDaP (Madden et al. 2024, Genome Med 16:78; github.com/dsarov/ARDaP) for the P. aeruginosa catalogue calls,
# from a CSD3 login node. Idempotent: a finished install (INSTALL_COMPLETE beside its PROVENANCE.txt) is left alone.
#
#   $AMR/tools/ardap/<code sha7>_db<db sha7>/  ARDaP's code at a pinned master commit, run as-is (main.nf, bin/,
#                                          modules/), with the paper-era catalogue in place of master's:
#     ardap.sif                            its Apptainer image (Git LFS object, sha256-checked against the pointer)
#     Databases/Pseudomonas_aeruginosa_pao1/  replaced, whole, by the paper-era directory (commit 8f113a9, 2024-05-07):
#                                          the catalogue the paper reports (595 SNP/indel rows, 138 coverage rows). The
#                                          SQLite schema is identical to master's (checked 2026-11-29); master adds one
#                                          antibiotic row and 1,749 SNP/indel rows, mostly ceftolozane-tazobactam.
#     Databases/Resfinder_general/         replaced, whole, by the same commit's: the ResFinder database behind the
#                                          catalogue's acquired-gene calls (every ResFinder hit is an `r` tag at weight
#                                          100). Master's is a later ResFinder release (75 files differ). Both eras run
#                                          it with the same bin/resfinder code, and both apply the same call rule
#                                          (R if any `r` tag, else I if any `i`, else S; master matches tags exactly
#                                          where 2024 matched substrings).
#     PROVENANCE.txt                       code SHA, database SHA and tree hashes, image sha256, Nextflow version, date
#   $AMR/tools/ardap/nextflow/             a pixi project holding Nextflow >= 25.10 (ARDaP's manifest demands
#                                          '!>=25.10.0'; CSD3's module is 23.10). pixi's detached-environments puts the
#                                          env under project_k/david/envs/pixi, never $HOME.
#
# Nothing here edits ARDaP's code or config: the run driver passes --sif and the database by ARDaP's own parameters.
#
#   bash src/bacpredict/apps/pa/scripts/install_ardap.sh
set -euo pipefail

ROOT=${BACPREDICT_AMR_ROOT:-$HOME/rds/rds-floto-bacterial-4k08a2yyQLw/david/amr_prediction}
[[ -d $ROOT ]] || { echo "no AMR root at $ROOT (set BACPREDICT_AMR_ROOT)"; exit 1; }
REPO_URL=https://github.com/dsarov/ARDaP.git
CODE_SHA=5790e0f8f5248ad1b42d5cc0439150f5ef59da12   # master, 2026-11-26
DB_SHA=8f113a9e6ed65a229bfadc96aa1ac2782a129b7c     # the paper-era database, 2024-05-07
DB_DIR=Databases/Pseudomonas_aeruginosa_pao1
RESFINDER_DIR=Databases/Resfinder_general
SIF_SHA256=5b5b3e8132a92e138fa20f861a5cb945b0669ffa6c8ca1bc1e8d629c75859654  # ardap.sif's LFS pointer at CODE_SHA
SIF_BYTES=1248616448
TOOLS=$ROOT/tools/ardap
DEST=$TOOLS/${CODE_SHA:0:7}_db${DB_SHA:0:7}
NF=$TOOLS/nextflow

mkdir -p "$TOOLS"
if [[ -f $DEST/INSTALL_COMPLETE ]]; then
    echo "already installed: $DEST"; cat "$DEST/PROVENANCE.txt"; exit 0
fi

# 1. code at CODE_SHA, LFS objects not fetched (the image is fetched and checked separately below)
part=$DEST.part
rm -rf "$part"
GIT_LFS_SKIP_SMUDGE=1 git clone -q "$REPO_URL" "$part"
git -C "$part" -c advice.detachedHead=false checkout -q --detach "$CODE_SHA"

# 2. the paper-era catalogue and ResFinder directories, whole: master files with no 2024 counterpart must not survive
for d in "$DB_DIR" "$RESFINDER_DIR"; do
    rm -rf "${part:?}/$d"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$part" checkout -q "$DB_SHA" -- "$d"
done
db=$part/$DB_DIR/Pseudomonas_aeruginosa_pao1.db
[[ -s $db ]] || { echo "no database at $db after checking out $DB_SHA"; exit 1; }

# 3. the image: Git LFS media endpoint at CODE_SHA, checked by size and sha256 against the pointer
sif=$part/ardap.sif
pointer=$(git -C "$part" show "$CODE_SHA:ardap.sif")
grep -q "oid sha256:$SIF_SHA256" <<<"$pointer" || { echo "ardap.sif pointer at $CODE_SHA is not $SIF_SHA256:"; echo "$pointer"; exit 1; }
curl -fL --retry 3 -o "$sif.download" "https://media.githubusercontent.com/media/dsarov/ARDaP/$CODE_SHA/ardap.sif"
got_bytes=$(stat -c %s "$sif.download")
[[ $got_bytes == "$SIF_BYTES" ]] || { echo "ardap.sif is $got_bytes bytes, pointer says $SIF_BYTES"; exit 1; }
got_sha=$(sha256sum "$sif.download" | cut -d' ' -f1)
[[ $got_sha == "$SIF_SHA256" ]] || { echo "ardap.sif sha256 $got_sha != $SIF_SHA256"; exit 1; }
mv -f "$sif.download" "$sif"
# the image's own %test: every tool the pipeline calls is present (seconds, single process)
apptainer test "$sif"
n_snp=$(apptainer exec "$sif" sqlite3 "$db" "select count(*) from Variants_SNP_indel")
n_cov=$(apptainer exec "$sif" sqlite3 "$db" "select count(*) from Coverage")
[[ $n_snp == 595 && $n_cov == 138 ]] || { echo "database rows: SNP/indel $n_snp, coverage $n_cov; expected 595, 138"; exit 1; }

# 4. Nextflow >= 25.10 in its own pixi project; its state (NXF_HOME: framework, history) on project_k, never
#    ~/.nextflow — the run driver exports the same NXF_HOME
export NXF_HOME=$NF/nxf_home
mkdir -p "$NF" "$NXF_HOME"
if [[ ! -f $NF/pixi.toml ]]; then
    cat > "$NF/pixi.toml" <<'EOF'
[workspace]
name = "ardap-nextflow"
channels = ["conda-forge", "bioconda"]
platforms = ["linux-64"]

[dependencies]
nextflow = ">=25.10"
openjdk = ">=17,<22"
EOF
fi
(cd "$NF" && pixi install -q)
nf_version=$(cd "$NF" && pixi run -q nextflow -version 2>/dev/null | grep -oE 'version [0-9.]+' | head -1)

# 5. provenance, then the completion marker, then the move into place
cat > "$part/PROVENANCE.txt" <<EOF
ARDaP install for the P. aeruginosa catalogue calls (BacPredict apps/pa)
installed:        $(date -u +%Y-%m-%dT%H:%M:%SZ) by $(git -C "$(dirname "$0")" rev-parse HEAD 2>/dev/null || echo '?') install_ardap.sh
code:             $REPO_URL @ $CODE_SHA
database:         $DB_DIR @ $DB_SHA (git tree $(git -C "$part" rev-parse "$DB_SHA:$DB_DIR"); Variants_SNP_indel $n_snp rows, Coverage $n_cov rows)
database sha256:  $(sha256sum "$db" | cut -d' ' -f1)
resfinder:        $RESFINDER_DIR @ $DB_SHA (git tree $(git -C "$part" rev-parse "$DB_SHA:$RESFINDER_DIR"))
image:            ardap.sif sha256 $SIF_SHA256 ($SIF_BYTES bytes); apptainer test passed
nextflow:         $NF ($nf_version)
EOF
touch "$part/INSTALL_COMPLETE"
rm -rf "$DEST"
mv "$part" "$DEST"
echo "installed: $DEST"
cat "$DEST/PROVENANCE.txt"
