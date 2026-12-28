#!/usr/bin/env bash
set -eo pipefail
umask 077
cd /opt/ascendvox
sha256sum --strict --quiet -c runtime.sha256
unset PYTHONOPTIMIZE
export HOME=/tmp/ascendvox-home
mkdir -p "$HOME"
# CANN probes optional driver metadata with grep | cut. No match is normal.
set +o pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-8.5.1/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -o pipefail
# Match the CPU thread budget used for tuning and serving on a single card.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
site=/opt/ascendvox/site
export PYTHONPATH="/opt/ascendvox/app:$site${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$site/torch/lib:$site/torch.libs:$site/torch_npu/lib:$site/scipy.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$HOME"
if [[ ${1:-} == optimize ]]; then
    shift
    exec python3.11 -B -m tools.cv2_optimize "$@"
fi
exec python3.11 -B -m sdk.cosyvoice2 "$@"
