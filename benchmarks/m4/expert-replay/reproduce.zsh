#!/bin/zsh
# Reproduce only in a fresh local output directory on the same host. No network calls.
set -eu
cd "${0:A:h}"
: "${ORIG:?Set ORIG to the fixed FreeToken-MLX source checkout}"
: "${V:?Set V to the absolute isolated 3.12 interpreter with uv.lock installed}"
: "${DEST:?Set DEST to a new absolute path for results}"
test "${DEST#/}" != "$DEST"
test ! -e "$DEST"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
case "${1:---dry-run}" in
  --dry-run) live=0 ;;
  --run) live=1 ;;
  --inputs-only) live=2 ;;
  *) echo 'use --dry-run, --inputs-only or --run' >&2; exit 2 ;;
esac
"$V" -B - <<'PY'
from tools_local import *
import subprocess
for name,h in json.loads((ROOT/'freeze.json').read_bytes())['files'].items():
    if name not in ('evidence/routes.json','evidence/reference.npz'):
        check(sha((ROOT/name).read_bytes())==h,name)
env=json.loads((ROOT/'evidence/environment.json').read_bytes())
check(subprocess.check_output(['git','-C',str(FT),'rev-parse','HEAD'],text=True).strip()==env['mlx_commit'],'checkout')
site=Path(sys.executable).parent.parent/'lib/python3.12/site-packages/ftmetal'
for d,path in [('installed',site),('local',FT)]:
    for name,h in env[d].items():check(sha((path/name).read_bytes())==h,name)
index,_=location_table()
print('Verified source pins, locked inputs, and',len(index),'projection headers. Schedule:',json.loads((ROOT/'freeze.json').read_bytes())['schedule'])
PY
if (( ! live ));then
  echo 'Dry run only. No MLX runtime loaded.'
  exit 0
fi
umask 077
mkdir "$DEST"
mkdir "$DEST/raw" "$DEST/results" "$DEST/frozen" "$DEST/frozen/evidence"
cp ./*.py freeze.json PROTOCOL.md uv.lock pyproject.toml "$DEST/frozen/"
cp evidence/*.json evidence/versions.txt "$DEST/frozen/evidence/"
cd "$DEST/frozen"
preflight() {
  "$V" -B run.py "$@" --output "$DEST/raw"
}
preflight oracle --label oracle
cmp evidence/hashes.json "$DEST/raw/oracle/hashes.json"
preflight routes --label routes2
preflight routes --label routes3
cmp "$DEST/raw/routes2/data/routes.json" "$DEST/raw/routes3/data/routes.json"
cp "$DEST/raw/routes2/data/routes.json" evidence/routes.json
verify_generated() {
  "$V" -B - "$1" <<'CHECK'
from pathlib import Path
import hashlib,json,sys
name=sys.argv[1]
actual=hashlib.sha256(Path(name).read_bytes()).hexdigest()
if actual!=json.loads(Path("freeze.json").read_bytes())["files"][name]:
    raise SystemExit("Generated data differs from the frozen digest: "+name+" "+actual)
print("Matched",name,actual)
CHECK
}
verify_generated evidence/routes.json
preflight pilot --arm metal --label pilot-metal
preflight pilot --arm mlx --label pilot-mlx
preflight check --label reference
cp "$DEST/raw/reference/reference.npz" evidence/reference.npz
verify_generated evidence/reference.npz
if (( live == 2 ));then
  echo "Projection, route and reference checks passed. No formal workers started."
  exit 0
fi
for pair in '8 1' '24 1' '24 2' '8 2' '8 3' '8 4';do
  slots=${pair% *}
  block=${pair#* }
  preflight formal --slots "$slots" --block "$block" --label "s$slots-b$block"
done
"$V" -B analyze.py --raw "$DEST/raw" --out "$DEST/results"
