#!/usr/bin/env bash
set -eo pipefail
umask 077
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
unset PYTHONOPTIMIZE
if [[ "${1:-}" != fetch ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec python -Bu "$root/launcher.py" "$@"
