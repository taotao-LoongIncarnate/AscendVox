# Install on Ascend, in Docker or as a native kit

[中文](installation.zh-CN.md) · [Compatibility and package forms](components.md) · [First CPU request](start.md)

[Download the SDK and set REL and LEDGER](start.md#install-components) before preparing an ARM64 environment.

## Direct ARM64 installation

Use a Linux aarch64 910B3 host with a compatible driver, CANN 8.5.1, CPython 3.11, venv and pip. These instructions assume a verified staged SDK, the source checkout that produced it and a matched target stack. `REL` and `LEDGER` are defined in [Check the directory](components.md#check-the-directory). The x86 CPU wheelhouse cannot be reused on ARM64.

### Prepare files

On a connected build machine with CPython 3.12, pip and FFmpeg with Flite, select a supported `FAMILY`. Review the [terms](start.md#choose-one-checkpoint) first. The cross-download reads wheel metadata and ELF headers without loading target code.

```bash
export FAMILY=canary
export CACHE="$(mktemp -d)"
python3.12 -m venv "$CACHE/tools"
"$CACHE/tools/bin/python" -Im pip install packaging==24.2
"$CACHE/tools/bin/python" -IB tools/inference_stack.py ascend "$FAMILY" --download "$CACHE/wheels"
python3.12 -IBS examples/samples.py "$CACHE/samples"
python3.12 -IBS examples/checkpoint.py "$FAMILY" --download "$CACHE/weights"
```

Take `wheels`, `samples` and authorized `weights` to the target through your approved channel. Do not copy the builder's venv. If license terms restrict transfers, fetch the model directly on the target. The SDK archive excludes weights, toolkit, driver and dependency wheels.

### Install before sourcing CANN

On the target, keep the same `FAMILY` and set `CACHE` to the target cache directory. Start a clean shell in the corresponding source root. Select one of `components`, `standalone` or `bundle`. The wheel and dependency directories remain read-only.

```bash
set -eu
export ROOT="$PWD" WORK="$(mktemp -d)" FORM=components
printf '%s  %s\n' "$LEDGER" "$REL/SHA256SUMS" | sha256sum --check --strict -
(cd "$REL" && sha256sum --check --strict --quiet SHA256SUMS)
DIST="$REL/$FORM"
if [ "$FORM" = standalone ]; then DIST="$DIST/$FAMILY"; fi
python3.11 -m venv "$WORK/env"
export V="$WORK/env/bin"
cd "$WORK"
"$V/python" -Im pip install --no-index --only-binary=:all: --require-hashes \
  --find-links "$DIST" --find-links "$CACHE/wheels" -r "$REL/locks/$FORM/$FAMILY-ascend.lock"
"$V/python" -Im pip check
"$V/python" -IB "$ROOT/tools/inference_stack.py" ascend "$FAMILY" --host
"$V/ascendvox" doctor "$FAMILY" --files --probe
export MODEL="$("$V/python" -IBS "$ROOT/examples/checkpoint.py" "$FAMILY" --verify "$CACHE/weights")"
```

The CPU probe suppresses the optional accelerator backend in its worker. Neither a passing CPU probe nor a complete dependency audit proves device availability. The Ascend profile includes torch, torch-npu, the requested audio stack and the Python dependencies used by CANN, including Tornado.

### Verify one allocated device

Reserve one idle card through your scheduler. Preserve its mapping. Only continue when `ASCEND_RT_VISIBLE_DEVICES` names the allocated physical slot and exactly one device is visible. Use logical `npu:0` inside that allocation. Set `CANN_ENV` to your administrator's trusted setup script. Source it in a clean Bash shell with the preceding variables available. Some vendor scripts require unset-variable checking to be off during initialization.

```bash
set +u
. "$CANN_ENV"
set -u
: "${ASCEND_RT_VISIBLE_DEVICES:?a single reserved device is required}"
export PATH="$V:$PATH"
"$V/ascendvox" doctor "$FAMILY" --files --npu
"$V/python" -IB "$ROOT/tools/accept_installed.py" "$FAMILY" "$MODEL" "$CACHE/samples" \
  "$WORK/acceptance" --device npu:0 --release "$REL" --ledger "$LEDGER" --form "$FORM"
```

Check `acceptance/receipt.json` for `device_verified`, `fp16_matmul`, the card, version, wheel hashes, execution profile, precision and output fingerprints. `acceptance/sdk/result.json` contains the local result. End the job and release the allocation after testing.

For a direct SDK invocation, use the activated CANN paths in a trusted shell, e.g. `"$V/python" -sPB "$ROOT/examples/infer.py" "$FAMILY" "$MODEL" "$CACHE/samples" "$WORK/sdk" --device npu:0`. Remove empty or untrusted entries from `PYTHONPATH` first. Python `-I` by itself ignores the vendor path. The acceptance runner restores only the verified toolkit directories below `ASCEND_HOME_PATH` inside isolated children. If compiler startup reports a missing `tbe` module, check the CANN installation, environment, interpreter and OPP path. Do not fetch a similarly named package from PyPI.

## Docker on CPU

Use a validated SDK directory and CPU wheelhouse for the same model. From the matching source root on the Linux x86-64 builder, after [checking the release](components.md#check-the-directory), prepare a dedicated context. Use Bash for the wheel array.

```bash
export FAMILY=canary WORK="$(mktemp -d)"
wheel=("$REL/standalone/$FAMILY/"*.whl)
test "${#wheel[@]}" = 1
digest=$(awk -v name="standalone/$FAMILY/${wheel[0]##*/}" '$2==name {print $1}' "$REL/SHA256SUMS")
python3.12 -IBS deployment/cpu/prepare.py "$FAMILY" --sdk "${wheel[0]}" \
  --sha256 "$digest" --download --output "$WORK/context"
docker build --network=none -t "ascendvox-local/$FAMILY:trial" "$WORK/context"
docker run --rm --read-only --network=none --tmpfs /tmp --cap-drop ALL \
  --security-opt=no-new-privileges "ascendvox-local/$FAMILY:trial" doctor "$FAMILY" --files --probe
```

For an offline build, replace `--download` with `--wheelhouse "$CPU_WHEELS"` and preload the [digest-pinned base](../deployment/cpu/Dockerfile). Allow room for image layers and the storage driver's writable copy. See [container examples](../deployment/cpu/README.md). For Canary, set `MODEL` to the authorized .nemo file and `AUDIO` to the generated WAV. Mount only private copies readable by the mapped container user.

```bash
docker run --rm --read-only --network=none --tmpfs /tmp --cap-drop ALL \
  --security-opt=no-new-privileges --mount "type=bind,src=$MODEL,dst=/model.nemo,readonly" \
  --mount "type=bind,src=$AUDIO,dst=/example.wav,readonly" ascendvox-local/canary:trial \
  translate --family canary /model.nemo /example.wav --language en --target-language es --device cpu
```

## Whisper offline native libraries

For the dev2 Large-v3 and NaijaVox DHI workers, follow [the download steps](profiles.md#get-the-runtime) with the tools from `main` and the original dev2 downloads. Set `SRC` to the source root and `RUN` to the absolute download directory. From the extracted `whisper/` directory, run this check after `prepare.py`. It checks the installer hash, resolves host symbols and tests a local build of the vector attention library without allocating an NPU.

```bash
export ASCENDVOX_PYTHON="$(command -v python3.11)"
python3.11 -BS "$SRC/tools/check_dhi_abi.py" --kit "$PWD/kit" --check-compiler "$PWD/kit"
```

The original `bucket8.so`, `sa.so` and `libsmallln.so` require both `GLIBC_2.34` and `GLIBCXX_3.4.29`. Use a compatible ARM64 environment. Keep the system loader intact. For a `decode64.so` error, check that bisheng targets the same runtime as the service Python.

### Stage the dev2 guards

Keep the archive and prepared installer. Choose a fresh output path. This example retains the original binaries.

```bash
python3.11 -BS "$SRC/tools/install_whisper_dev2.py" \
  --archive "$RUN/AscendVox-whisper-0.1.0.dev2.tar.gz" \
  --installer "$RUN/whisper/kit/Direct/AscendVox-Direct-2026.12.27-rc3.run" \
  --out "$RUN/checked" --diagnostics-only
cd "$RUN/checked"
python3.11 -BS compare/deploy.py bulk --key large --plan
```

The dev2 media do not include the optional ARM64 extension. If you have the pinned update, replace `--diagnostics-only` with `--runtime "$UPDATE/runtime"` in a fresh directory. Check the replacement with `python3.11 -BS compare/check_dhi_abi.py --portable compare/dhi/arm64 --check-compiler "$PWD/kit"`. See [the selection rules](profiles.md#stage-the-dev2-deployment-guards) for NaijaVox, saved selections and explicit full-graph fallback. A static plan cannot verify a device.

### Review live performance

[Prepare the English inputs](profiles.md#reproduce-a-preset) first. Run with the original Large-v3 checkpoint and a fresh output path. The initial seed 1579 schedules 44,929 requests over 300 seconds. The tuner can run a second seed.

```bash
python3.11 -BS compare/weights.py large "$RUN/large" --fetch
out="$RUN/live-136"
rc=0
python3.11 -BS compare/npu.py large tune-live --model "$RUN/large" \
  --kit "$PWD/kit" --inputs "$RUN/inputs" --out "$out" --wait-idle 120 \
  --lanes 136 --seconds 300 || rc=$?
printf 'tuning exit %s\n' "$rc"
test -s "$out/tune-live/report.json"
python3.11 -BS compare/deploy.py live --key large --kit "$PWD/kit" \
  --tuning "$out/tune-live" --plan
```

Keep the stage logs and review per-lane failures, rejects, missing finals, delivered throughput, latency and WER separately. A local selection miss alone cannot establish capacity.

## Launch Parakeet, Canary and Nemotron

The original launcher shadows the standard `profile` module during `cProfile` imports. Stage it under a distinct name and verify all 77 sources.

```bash
python3.11 -IBS "$SRC/tools/stage_speech.py" \
  "$RUN/AscendVox-nvidia-speech-0.1.0.dev2.tar.gz" "$RUN/speech-fixed"
cd "$RUN/speech-fixed"
python3.11 -BS run_profile.py --plan parakeet
```

Follow the [kernel build and run steps](profiles.md#build-the-speech-kernels) in this new directory. Keep the old launcher outside it.

## Native kits and services

- [Whisper build inputs](rebuild.md#3-assemble-whisper) pin the historical support files. Build the staged runtime first. [Docker on ARM64](../tools/README.md#arm64-docker-image) and [direct service](customer-direct.md) use different launcher inputs.
- [CosyVoice 2](../deployment/cosyvoice2/README.md) has separate code, online, offline and image paths. [Generate the code and client](rebuild.md#4-assemble-cosyvoice-2). `tools/kit_python.py` verifies both ARM64 interpreter archives. The online kit downloads its own locked inference dependencies when installed.
- [NVIDIA speech kit](rebuild.md#5-assemble-nvidia-speech) supports a family selection. [Import, batch and stream](nvidia-speech.md) with local exports. The wheel and the native staged directory have separate identities.
- For a long-running service keep incompatible dependencies in independent workers. Preserve the [native APIs](sdk.md#start-native-workers), apply admission and authentication at the edge, and exercise a controlled drain before upgrades. Use the [readiness checklist](production-readiness.md) before making a capacity commitment.
