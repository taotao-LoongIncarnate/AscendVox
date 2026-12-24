#!/usr/bin/env bash
# Exercise only this release. No downloads, persistent inference service, or user model.
set -euo pipefail
cd -- "$(dirname -- "$0")"
case "$#" in
  0) probe=0 ;;
  1) if [[ "$1" == --npu ]]; then probe=1; else echo "Usage: bash verify_container.sh [--npu]" >&2; exit 2; fi ;;
  *) echo "Usage: bash verify_container.sh [--npu]" >&2; exit 2 ;;
esac
bash deploy.sh load
docker image inspect --format '{{.Id}} {{.Architecture}} {{len .RootFS.Layers}}' ascendvox:arm64
bash deploy.sh doctor --target
short="$(bash deploy.sh online --profile short144 --help)"
batch="$(bash deploy.sh offline --help)"
custom="$(bash deploy.sh register --help)"
start="$(bash deploy.sh up --help)"
[[ "$short" == *"--calibration"* && "$batch" == *"--manifest"* && "$custom" == *"--registry"* && "$start" == *"--profile"* ]]
echo CLI_OK
bash deploy.sh python -c '
import importlib.metadata as md
import io, json, os, sys, wave
from pathlib import Path
import av
import numpy as np
from faster_whisper import WhisperModel, BatchedInferencePipeline, decode_audio
from faster_whisper.ascend import ShortSession
from speech814 import segments
assert sys.argv[1:] == ["--device=cpu"]
assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD")=="0"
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
from transformers import WhisperConfig
assert WhisperConfig().model_type=="whisper"
print("TORCH_CPU_OK",torch.__version__,flush=True)
' --device=cpu
echo CONTAINER_CPU_PASS
if (( probe )); then
    bash deploy.sh doctor --npu
    echo CONTAINER_NPU_PROBE_PASS
else
    echo "No NPU requested. For the hardware probe use bash verify_container.sh --npu on the 910B3 host."
fi
