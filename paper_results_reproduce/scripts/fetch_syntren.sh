#!/usr/bin/env bash
# ===========================================================================
# fetch_syntren.sh -- download the SynTReN benchmark data (decision D-030).
#
#     bash fetch_syntren.sh
#
# Downloads data/syntren_p20.zip and data/sachs.zip of the GraN-DAG repository
# (Lachapelle et al., 2019; MIT license) at a pinned commit, checks their
# SHA-256, and extracts:
#     $OMEN_WORK/data/syntren/npy/data<i>.npy, DAG<i>.npy   (i = 1..10)
#     $OMEN_WORK/data/syntren/npy/gran_sachs_DAG1.npy       (convention check)
# fair/cells.py reads the first two (or $OMEN_SYNTREN_DIR if set); the Sachs
# graph is used by fair/tests/test_fair_syntren.py to check that the files
# store A[i, j] = 1 for i -> j.  Only .npy files are extracted, and they are
# loaded with allow_pickle=False.
# ===========================================================================
set -euo pipefail
# shellcheck disable=SC1091
. "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

COMMIT=d86ab59325730d742d67b4a1c964bde5145a9b9c
URL="https://raw.githubusercontent.com/kurowasan/GraN-DAG/$COMMIT/data"
DEST="$OMEN_WORK/data/syntren"
mkdir -p "$DEST/raw" "$DEST/npy"

cd "$DEST/raw"
for f in syntren_p20.zip sachs.zip; do
    [ -f "$f" ] || curl -sSfL -o "$f" "$URL/$f"
done
sha256sum -c - <<'EOF'
ff866971370d6b6eb9648845d69eb81ec5ad9d3640cb33794f876552dc29fe51  syntren_p20.zip
7fc02c1cf6919804684e06962c5f963a240fed28ec14b5c122c35c70ac3753b2  sachs.zip
EOF

"$OMEN_PY" -I - "$DEST" <<'EOF'
import os, sys, zipfile
dest = sys.argv[1]
out = os.path.join(dest, "npy")
zs = zipfile.ZipFile(os.path.join(dest, "raw", "syntren_p20.zip"))
for i in range(1, 11):
    for stem in ("data", "DAG"):
        name = f"syntren/{stem}{i}.npy"
        open(os.path.join(out, f"{stem}{i}.npy"), "wb").write(zs.read(name))
sachs = zipfile.ZipFile(os.path.join(dest, "raw", "sachs.zip"))
open(os.path.join(out, "gran_sachs_DAG1.npy"), "wb").write(
    sachs.read("sachs/continuous/DAG1.npy"))
print(f"{out}: 10 SynTReN datasets and the GraN-DAG Sachs graph")
EOF
