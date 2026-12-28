#!/usr/bin/env bash
# Exercise only this release. No downloads, persistent inference service, or user model.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
case "$#" in
  0) probe=0 ;;
  1) if [[ "$1" == --npu ]]; then probe=1; else echo "Usage: bash verify_container.sh [--npu]" >&2; exit 2; fi ;;
  *) echo "Usage: bash verify_container.sh [--npu]" >&2; exit 2 ;;
esac
phase=release
scratch=
finish_check() {
    local result=$?
    if [[ -n "$scratch" ]]; then
        rmdir -- "$scratch/models" "$scratch/data" "$scratch/state" "$scratch" 2>/dev/null || true
    fi
    if (( result )); then printf 'CONTAINER_CHECK_FAILED stage=%s exit=%d\n' "$phase" "$result" >&2; fi
}
trap finish_check EXIT
[[ -f SHA256SUMS && ! -L SHA256SUMS && ! -L examples ]]
if [[ -n "${ASR_RELEASE_SHA256:-}" ]]; then
    [[ "$ASR_RELEASE_SHA256" =~ ^[0-9a-f]{64}$ ]]
    printf '%s  SHA256SUMS\n' "$ASR_RELEASE_SHA256" | sha256sum --check --strict --quiet -
    echo RELEASE_DIGEST_CHECKED
fi
declare -A seen=()
while IFS= read -r row || [[ -n "$row" ]]; do
    [[ "$row" =~ ^[0-9a-f]{64}\ \ ([a-z0-9_./-]+)$ ]]
    file=${BASH_REMATCH[1]}
    case "$file" in
        app.sha256|app.tgz|ascendvox-arm64.tar|dependencies.json|deploy.sh|examples/short_client.py|examples/transcribe_local.py|image.json|requirements.lock|verify_container.sh|verify_release.py) ;;
        *) echo 'Unexpected release artifact' >&2; exit 1 ;;
    esac
    [[ -z "${seen[$file]:-}" && -f "$file" && ! -L "$file" ]]
    seen[$file]=1
done < SHA256SUMS
(( ${#seen[@]} == 11 ))
sha256sum --check --strict --quiet SHA256SUMS
echo RELEASE_FILES_OK

phase=image
load="$(bash deploy.sh load)"
image=${load##*$'\n'}
[[ "$image" =~ ^sha256:[0-9a-f]{64}$ ]]
observed="$(docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}} {{len .RootFS.Layers}}' "$image")"
[[ "$observed" == "$image linux/arm64 8" ]]
printf '%s\n' "$observed"

# Never attach a customer's model, audio, cache or state directory to the tests.
phase=mounts
scratch="$(mktemp -d)"
export ASR_MODELS="$scratch/models" ASR_DATA="$scratch/data" ASR_STATE="$scratch/state"
export ASR_DETACH=0

check_doctor() {
    local kind=$1 output line report= proof
    shift
    output="$(bash deploy.sh doctor "$@")"
    # Preserve the CLI exit code, ignore unrelated CANN startup messages and
    # require exactly one report. Parse it in the image's CPU-only interpreter.
    while IFS= read -r line; do
        if [[ "$line" == '{"ok": '*'}' ]]; then
            [[ -z "$report" ]] || return 1
            report=$line
        fi
    done <<< "$output"
    [[ -n "$report" ]] || return 1
    proof="$(bash deploy.sh python -c '
import json, sys
assert len(sys.argv)==4 and sys.argv[1]=="--device=cpu"
kind=sys.argv[2]
report=json.loads(sys.argv[3])
assert report["ok"] is True and report["cpu"]=="aarch64" and report["system"]=="linux"
assert report["python"].startswith("3.11.") and report["stack"]["torch"]=="2.9.0"
assert report["stack"]["torch-npu"]=="2.9.0" and report["cann"]
assert report["tools"] and all(report["tools"].values())
if kind=="npu":
    npu=report["npu"]
    assert npu["device"]=="npu" and npu["card"]=="910B3"
    assert npu["torch_npu"].split("+")[0]=="2.9.0"
    assert type(npu["total_bytes"]) is int and npu["total_bytes"]>0
else:
    assert kind=="target" and report["resources"]
print("DOCTOR_RECEIPT_OK")
' --device=cpu "$kind" "$report")"
    [[ "${proof##*$'\n'}" == DOCTOR_RECEIPT_OK ]]
}

phase=target
check_doctor target --target --resources
echo TARGET_STACK_OK
phase=cli
catalog="$(bash deploy.sh fetch --list)"
probe_model="$(bash deploy.sh probe --help)"
tune="$(bash deploy.sh tune-batch --help)"
[[ "$catalog" == *"tiny.en"* && "$probe_model" == *"--source"* && "$tune" == *"--validation-manifest"* ]]
short="$(bash deploy.sh online --profile short144 --help)"
batch="$(bash deploy.sh offline --help)"
custom="$(bash deploy.sh register --help)"
probe_cli="$(bash deploy.sh replay-registered --help)"
compare_cli="$(bash deploy.sh compare-registered --help)"
[[ "$compare_cli" == *"--fast-run"* && "$compare_cli" == *"--native-run"* ]]
[[ "$short" == *"--registered"* && "$probe_cli" == *"--native-run"* ]]
start="$(bash deploy.sh up --help)"
[[ "$short" == *"--calibration"* && "$batch" == *"--manifest"* && "$custom" == *"--registry"* && "$start" == *"--profile"* ]]
echo CLI_OK
phase=sdk
sdk="$(bash deploy.sh python -c '
import importlib.metadata as md
from importlib.util import find_spec
import io, json, os, sys, wave
from pathlib import Path
import av
import numpy as np
from faster_whisper import WhisperModel, BatchedInferencePipeline, decode_audio
from faster_whisper.ascend import ShortSession, convert_chinese
assert convert_chinese("語音識別 A1，測試。", "zh-Hans") == "语音识别 A1，测试。"
from speech814 import segments
assert sys.argv[1:]==["--device=cpu"]
assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD")=="0"
assert os.environ.get("ASCENDVOX_CPU_ONLY")=="1" and find_spec("torch_npu") is None
assert all(Path(p).is_dir() for p in ["/models","/data","/state"])
pcm=bytes(2*16000)
f=io.BytesIO()
with wave.open(f,"wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(16000)
    wav.writeframes(pcm)
f.seek(0)
a=decode_audio(f, sampling_rate=16000)
assert a.shape==(16000,) and not a.any() and not segments(pcm)
print("SDK_READY", json.dumps({"av":av.__version__,"numpy":np.__version__,"torch_npu":md.version("torch-npu")}),flush=True)
import torch
torch.set_num_threads(1)
with torch.inference_mode():
    x=torch.tensor([[1.,2.],[3.,4.]],device="cpu")
    assert (x@x).tolist()==[[7.,10.],[15.,22.]]
from transformers import WhisperConfig, WhisperForConditionalGeneration
assert WhisperConfig().model_type=="whisper"
assert WhisperForConditionalGeneration.config_class is WhisperConfig
print("TORCH_CPU_OK",torch.__version__,flush=True)
' --device=cpu)"
[[ "$sdk" == *'SDK_READY {'* && "$sdk" == *'TORCH_CPU_OK 2.9.0'* ]]
printf '%s\n' "$sdk"
echo CONTAINER_CPU_PASS
if (( probe )); then
    phase=npu
    check_doctor npu --npu
    echo CONTAINER_NPU_PROBE_PASS
else
    echo "No NPU requested. For the hardware probe use bash verify_container.sh --npu on the 910B3 host."
fi
