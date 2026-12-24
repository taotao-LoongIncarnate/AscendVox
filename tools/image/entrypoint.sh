#!/usr/bin/env bash
set -eo pipefail
umask 077
if [[ -n "$WHISPER_BOOTLOG" ]]; then
    [[ "$WHISPER_BOOTLOG" =~ ^/state/up-card-[a-zA-Z0-9_-]+\.container\.log$ ]] || exit 2
    ( set -o noclobber; : > "$WHISPER_BOOTLOG" )
    exec > >(tee -a -- "$WHISPER_BOOTLOG") 2>&1
fi
unset PYTHONOPTIMIZE
# The public base image already contains CANN's full environment. Re-source on launch.
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann-8.5.1/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export PYTHONPATH="/opt/whisper/app:/opt/whisper/site:$PYTHONPATH"
site=/opt/whisper/site
export LD_LIBRARY_PATH="$site/torch/lib:$site/torch.libs:$site/torch_npu/lib:$site/av.libs:$site/scipy.libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/opt/whisper/bin:$PATH"
export WHISPER_REGISTRY=/state/models
export HF_HOME=/state/hf-offline
export HOME=/tmp/whisper-home
mkdir -p "$HOME"
cd /opt/whisper/app
if [ -n "$WHISPER_INVENTORY" ]; then
    printf '%s  SHA256SUMS\n' "$WHISPER_INVENTORY" | sha256sum -c --status -
fi
sha256sum --strict --quiet -c SHA256SUMS
exec bash /opt/whisper/app/start.sh "$@"
