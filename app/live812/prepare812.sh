#!/usr/bin/env bash
set -euo pipefail
umask 077
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
: "${ASCEND_HOME_PATH:?source the matching CANN environment first}"
command -v bisheng >/dev/null
command -v nm >/dev/null
unset PYTHONOPTIMIZE
exec python -Bu "$root/build812.py"
