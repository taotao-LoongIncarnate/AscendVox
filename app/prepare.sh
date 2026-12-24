#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?initialize CANN before the build}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
sha256sum --strict -c SHA256SUMS
python -B -c 'import sys; assert sys.version_info[:2]==(3,11) and __debug__'
test ! -e result && test ! -e build || { echo "extract a new directory for a new build" >&2; exit 1; }
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != "--with-direct" ]; }; then exit 2; fi
mkdir result build
{
    cp self231.asc build231.sh rows225.asc rows324.asc build/
    python -I -B parallel471.py
    if [ "$#" -eq 1 ]; then bash build692.sh; bash build751.sh; fi
    if [ "$#" -eq 1 ]; then bash build762.sh; fi
    date -u --iso-8601=seconds >result/built.ok
} >result/compile.log 2>&1
echo "ASR_BUILD_OK"
