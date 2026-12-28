#!/usr/bin/env bash
# Run from an extracted source kit. Source the PyTorch + CANN environment first.
# bash start_910b2.sh 8 naijavox public1000 ./test-run [8765]
set -euo pipefail
base="$(cd -- "$(dirname -- "$0")" && pwd)"
w="$(dirname -- "$base")"
batch="${1:-8}"
model="${2:-naijavox}"
clips="${3:-public1000}"
state="${4:-serve-$(date +%Y%m%d-%H%M%S)}"
port="${5:-8765}"
mode=()
if [[ ${6:-} == --dry-run ]];then mode=(--dry-run);fi
wait_ms=12
queue=32
graphs=(--max-shapes 3 --warm-shapes 3 --round-batch)
if [[ "$batch" == 8 ]];then graphs=(--max-shapes 5 --warm-shapes 2 3 5 --round-batch);fi
if [[ "$batch" == 32 ]];then wait_ms=40;queue=64;fi
if [[ "$batch" == 40 ]];then
  wait_ms=60;queue=88
  graphs=(--max-shapes 4 --warm-shapes 8 16 --round-batch)
fi
case "$batch" in 8|32|40) ;; *) echo 'Choose 8, 32 or 40' >&2;exit 2;; esac
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
read -r run variant < <(python -B - "$base" "$batch" <<'PY'
from pathlib import Path
import sys,hashlib,json
base=Path(sys.argv[1])
sel=json.loads((base/'selection.json').read_bytes())
run='flat40' if sys.argv[2]=='40' else sel['npu'+sys.argv[2]][0]
opt=json.loads((base/'r2'/(run+'.opts.json')).read_bytes())
def matches(d):
    if opt['opts']['enc']!='off' and not (d/'enc_opt.py').is_file():return False
    return all((d/name).is_file() and hashlib.sha256((d/name).read_bytes()).hexdigest()==opt['hash'][name]
               for name in ('extra.py','npu_mel.py','enc_opt.py') if (d/name).is_file() or name=='extra.py')
dirs=[d for d in base.glob('v*') if d.name[1:].isdigit() and matches(d)]
if not dirs:raise SystemExit('Unknown implementation')
print(run,sorted(dirs,key=lambda d:int(d.name[1:]))[0].name)
PY
)
echo "Selected $run, $variant"
v="$base/$variant"
if [[ -f "$v/sa.asc" ]];then
  # Compile the exact matched sources in place; never load a downloaded binary.
  (cd "$v";for src in sa smallln;do
    if [[ ! -f $src.asc ]];then continue;fi
    lib=sa.so;if [[ $src == smallln ]];then lib=libsmallln.so;fi
    bisheng "$src.asc" --npu-arch=dav-2201 -O2 -fPIC -shared -o "$lib" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++
   done)
fi
exec python -Bu "$w/b2_serve/serve.py" --engine-root "$w" --cmd "$base/r2/$run.cmd" \
  --extra-version "$variant" --model-dir "$model" --manifest "$clips/manifest.jsonl" \
  --run-dir "$state" "${graphs[@]}" --tail-idle 0 --port "$port" --wait-ms "$wait_ms" --queue-size "$queue" "${mode[@]}"

