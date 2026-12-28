#!/usr/bin/env bash
set -eo pipefail
home="$(cd -- "$(dirname -- "$0")" && pwd)"
root="${BENCH_ROOT:-./bench}"
cd "$root"
source env.sh
export PYTHONDONTWRITEBYTECODE=1
cd "$home"
mkdir -p ../opt3
exec 9>>../opt3/lock
flock -n 9
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WHISPER_BLOCK=1
mkdir -p measure runtime
export ENC200_TILE=10 INT10_OPS=fc1 INT10_FIRST=1 INT10_END=31 INT10_ALPHA=.5 INT10_HEAD=1.08
export LOOP17=none MASS8=fa_batch_900 PRE200_TILE=0 BUCKET8=compact
unset F_ATTN F_FFN S_ATTN S_FFN BUCKET8_DMA PYTORCH_NPU_ALLOC_CONF
export GMM18=1 FRONT18=1 HOST18=proc R19_OP=ifa R19_KV=int8
echo "B10, GMM18=$GMM18 FRONT18=$FRONT18"
export FUSE7=pair COMPACT_LAYER=0 SINGLE8=1 PREF8=off
export BUCKET8="${BUCKET8:-compact}" 
if [[ "$#" != 2 || ! "$1" =~ ^[a-z0-9_]{1,30}$ || "$2" != early15 ]]; then
    echo "usage: R34_ARM={P|C|B} bash p34/run100.sh NEW_RUN early15" >&2
    exit 2
fi
for p in "measure/$1" "measure/$1.log" "measure/$1.decoder.json" "measure/$1.options.json" "runtime/$1"; do
    if [[ -e "$p" ]]; then echo "refusing to overwrite $p" >&2; exit 2; fi
done
unset PYTHONOPTIMIZE
test "${ACTIVE23:-oldx4}" = oldx4 || exit 2
export ACTIVE23=oldx4 BUCKET8_DMA=1
export R34_ARM="${R34_ARM:-P}"
case "$R34_ARM" in P|C|B) echo "R34_ARM=$R34_ARM";; *) exit 2;; esac
case "$ACTIVE23" in
    oldx2|19x2) export BUCKET8=tail;;
    oldx4|19x4) export BUCKET8=compact;;
    *) echo "unknown ACTIVE23=$ACTIVE23" >&2; exit 2;;
esac
echo "ACTIVE23=$ACTIVE23 BUCKET8=$BUCKET8"
sha256sum -c --quiet release.sha256
v=engine/b2_round2/v11
if [[ ! -f "measure/compiled34.sha256" ]];then
    test ! -e "$v/libsmallln.so" && test ! -e "$v/sa.so" || exit 1
    for src in sa smallln;do
       lib=sa.so;if [[ $src == smallln ]];then lib=libsmallln.so;fi
       bisheng "$v/$src.asc" --npu-arch=dav-2201 -O2 -fPIC -shared -o "$v/$lib" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime -lstdc++
    done
    sha256sum "$v/libsmallln.so" "$v/sa.so" > measure/compiled34.sha256
fi
sha256sum --strict -c measure/compiled34.sha256
job(){
    echo "BEGIN $*" "$(date -Iseconds)"
    timeout -k 10s 315s python -Bu trial.py "$@" 2>&1 |tee "measure/$1.log"
    echo "END $1" "$(date -Iseconds)"
}

case "$2" in
    full) echo "Use early15 for the three-window control" >&2; exit 2;;
    early15|early17) export COMBO_MODE=early15;;
    *) echo 'Usage: bash p34/run100.sh RUN_NAME early15' >&2; exit 2;;
esac
job "$1" --attn fia --prefill alias --ln --join off
test -s "measure/$1/route34.json"
test -s "measure/$1/summary.json"
echo "P34 COMPLETE $R34_ARM $1"
