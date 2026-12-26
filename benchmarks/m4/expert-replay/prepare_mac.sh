#!/bin/sh
# Prepare the two pinned source trees and isolated Python environments.
# stdout is deliberately reserved for sourceable ORIG/V exports.
set -eu

OFFICIAL_SHA=2569f221843762823a22cc1395446f097780d09a
MLX_SHA=0345369929c71efba59c0de81039bf97cbf75137
KIT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

usage() {
    echo "usage: $0 [--dry-run] ABSOLUTE_OUTPUT_DIR" >&2
    exit 2
}

dry=0
if [ "${1-}" = "--dry-run" ]; then
    dry=1
    shift
fi
[ "$#" -eq 1 ] || usage
OUT=$1
case $OUT in /*) ;; *) echo 'output directory must be absolute' >&2; exit 2 ;; esac

log() { echo "prepare_mac: $*" >&2; }
quote() {
    # POSIX shell single-quoted representation, including apostrophes.
    printf '%s' "$1" | awk '{gsub(/\047/, "\047\\\047\047"); print "\047" $0 "\047"}'
}
if [ "$dry" -eq 1 ]; then
    log "dry run (no filesystem, git, uv, or network changes)"
    log "clone FlashML-org/FreeToken-metal at $OFFICIAL_SHA"
    log "clone stevezkw1998/freetoken-mlx at $MLX_SHA"
    log "locate an already-installed local Python 3.12 with uv (no download)"
    log "create $OUT/FreeToken-MLX/.venv and install mlx_lm==0.31.3 --no-deps"
    log "sync the locked official environment into $OUT/official-venv"
    printf 'export ORIG=%s\n' "$(quote "$OUT/FreeToken-MLX")"
    printf 'export V=%s\n' "$(quote "$OUT/official-venv/bin/python")"
    exit 0
fi

[ ! -e "$OUT" ] || { echo "output already exists: $OUT" >&2; exit 1; }
mkdir -p "$OUT"

# Keep all uv state inside the requested output and make git non-interactive.
export UV_CACHE_DIR=$OUT/.uv-cache
export GIT_TERMINAL_PROMPT=0
export UV_PROJECT_ENVIRONMENT=$OUT/official-venv

PYTHON=$(uv python find --no-python-downloads 3.12)
ORIG=$OUT/FreeToken-MLX
OFFICIAL=$OUT/FreeToken-metal
git init -q "$OFFICIAL"
git -C "$OFFICIAL" remote add origin https://github.com/FlashML-org/FreeToken-metal.git
git -C "$OFFICIAL" fetch --depth=1 --no-tags origin "$OFFICIAL_SHA" >&2
git -C "$OFFICIAL" checkout --detach FETCH_HEAD >&2
git init -q "$ORIG"
git -C "$ORIG" remote add origin https://github.com/stevezkw1998/freetoken-mlx.git
git -C "$ORIG" fetch --depth=1 --no-tags origin "$MLX_SHA" >&2
git -C "$ORIG" checkout --detach FETCH_HEAD >&2
[ "$(git -C "$OFFICIAL" rev-parse HEAD)" = "$OFFICIAL_SHA" ]
[ "$(git -C "$ORIG" rev-parse HEAD)" = "$MLX_SHA" ]

uv venv "$ORIG/.venv" --python "$PYTHON" >/dev/null
uv pip install --python "$ORIG/.venv/bin/python" --no-deps 'mlx_lm==0.31.3' >&2

# pyproject.toml/uv.lock are the public kit's locked official environment;
# UV_PROJECT_ENVIRONMENT points outside either checkout.
uv sync --project "$KIT" --frozen --no-build --no-dev --python "$PYTHON" --no-python-downloads >&2
V=$OUT/official-venv/bin/python

# Confirm that the wheel's Python implementation is exactly the pinned source.
"$V" - "$OFFICIAL" <<'PY'
import hashlib, pathlib, sys
official = pathlib.Path(sys.argv[1]) / "python" / "ftmetal"
site = pathlib.Path(sys.prefix) / "lib" / "python3.12" / "site-packages" / "ftmetal"
if not official.is_dir() or not site.is_dir():
    raise SystemExit("missing official or installed ftmetal package")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
source = sorted(p.relative_to(official) for p in official.rglob("*.py"))
installed = sorted(p.relative_to(site) for p in site.rglob("*.py"))
if source != installed:
    raise SystemExit("official package Python file set differs from pinned wheel")
for relative in source:
    if digest(official / relative) != digest(site / relative):
        raise SystemExit(f"official package mismatch: {relative}")
PY

ENV_FILE=$OUT/environment.sh
umask 077
{
    printf 'export ORIG=%s\n' "$(quote "$ORIG")"
    printf 'export V=%s\n' "$(quote "$V")"
} > "$ENV_FILE"
printf 'export ORIG=%s\nexport V=%s\n' "$(quote "$ORIG")" "$(quote "$V")"
