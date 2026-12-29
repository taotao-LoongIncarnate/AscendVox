# Rebuilding AscendVox

Work from a verified source tree on Linux. Keep build outputs, credentials,
wheels, runtime assets and data in separate directories. Check permissions,
disk space and the [notices](../NOTICE.md) first. The full source release,
Python source distribution, Python wheel and each device kit have different
contents. Use the full tree for development, tests and native packaging.

## 1. Check the shared source

Use CPython 3.11 or 3.12 with assertions enabled. Standard-library checks
verify declared source inventories, contracts, CLI compatibility, packaging,
synthetic protocol cases and historical totals. The second check needs NumPy
and permission to open loopback sockets. Both are offline. When Node.js
20 or later is available the first command also tests the standalone
[G.711 gateway](cosyvoice2-gateway.md), duplex sessions and
[mobile player](cosyvoice2-mobile.md). A missing optional runtime is
reported separately.

```bash
export OUT="$(mktemp -d)"
python -B -S tools/check_research.py
python -B tests/test_cpu.py
```

Run the additional suites separately, each with the corresponding CPU
environment from [Whisper setup](first-transcript.md) or
[CosyVoice 2 setup](first-speech.md). Set `ASR_PY` and `TTS_PY` to the
absolute interpreter paths. For conversions and optional integrations
the suites may skip cases requiring other packages, checkpoints or hardware.
Inspect the JSON summaries and test failures. Run `--list` or
`--only SUITE ...` to reproduce a particular case.
For matched ASR or translation runs with your own inputs use the
[paired scoring tool](compare-speech.md) in the full source tree.

```bash
"$ASR_PY" -B tools/check_models.py whisper > "$OUT/asr-source.json"
"$TTS_PY" -B tools/check_models.py cosyvoice2 > "$OUT/tts-source.json"
```

To validate an installed wheel independently, run the
[isolated numerical tests](python-builds.md#test-an-installed-model-without-a-source-checkout)
with `--installed`. The `--inputs` option lists only the selected tests and
fixtures. No model source directories are required for that step.

## 2. Build and install the SDK

Use a dedicated build environment. The default wheel is built through the
source distribution for the current default set. For a partial checkout,
an independent release or the offline installation matrix, follow
[selecting Python builds](python-builds.md) without the full-tree checks above.
The wheel places legacy runtime modules inside the package.
No device runtime, compiler, wheel cache, customer data or model is included.

```bash
python3.12 -m venv "$OUT/builder"
"$OUT/builder/bin/python" -m pip install build==1.2.2.post1 hatchling==1.27.0
"$OUT/builder/bin/python" -B -m build --no-isolation --outdir "$OUT/dist" .
python -B -S tools/check_dist.py "$OUT/dist"
sha256sum "$OUT/dist"/*
```

Install the verified wheel in a new environment, after selecting the PyTorch
build as in the setup guides. Check `python -m pip check`, `ascendvox models`,
`ascendvox doctor FAMILY` and an actual inference from a directory outside
the checkout. The [CPU build procedure](../deployment/cpu/README.md)
uses a pinned base and hash-locked Python packages for each model.

## 3. Assemble Whisper

The native Whisper builder needs 33 external inputs from the earlier public
[source revision](https://github.com/taotao-LoongIncarnate/AscendVox/tree/ddcee51df2f29c488bbcd78bb28e89a26d46d76a).
These are 29 model support files, three numeric tables and the offline
runtime archive. The staging script validates their hashes against the
runtime manifest, compares offline source components and rebuilds two
Python archives. Fetch the exact object. A shallow checkout of the current release may omit it.

```bash
export UPSTREAM="$OUT/inputs"
export STAGE="$OUT/whisper"
git init -q "$UPSTREAM"
git -C "$UPSTREAM" fetch --no-tags --depth=1 https://github.com/taotao-LoongIncarnate/AscendVox.git \
  ddcee51df2f29c488bbcd78bb28e89a26d46d76a
git -C "$UPSTREAM" checkout --detach FETCH_HEAD
test "$(git -C "$UPSTREAM" rev-parse HEAD)" = ddcee51df2f29c488bbcd78bb28e89a26d46d76a
python -B -S tools/stage_runtime.py --upstream "$UPSTREAM" --output "$STAGE"
python -B -S "$STAGE/tools/check_release.py"
python -B -S tests/test_framework.py --stage "$STAGE"
"$ASR_PY" -B tests/test_cpu.py --stage "$STAGE"
python -B -S tests/test_paths.py "$STAGE"
"$OUT/builder/bin/python" -m pip install packaging==24.2
"$OUT/builder/bin/python" -B deployment/check_layer.py "$STAGE"
python -B -S "$STAGE/tools/build_release.py" --output "$OUT/native"
python -B -S "$OUT/native/app/asr.py" doctor
"$ASR_PY" -B tools/check_models.py whisper --stage "$STAGE" > "$OUT/asr-stage.json"
```

For an existing pinned input checkout, omit the Git commands and set
`UPSTREAM` to its absolute path. For ARM64 image inputs and the Ascend driver
requirements see [native and container builds](../tools/README.md).
The [dual-port checks](online-replay.md) exercise the loaded service.

## 4. Assemble CosyVoice 2

The code-only package needs no Whisper assets. Record the printed digest
of `SHA256SUMS` at build time as `CODE_SHA256`. Compare it against a trusted
build record when moving the package between machines. Build the
[standalone HTTP client](cosyvoice2-client.md) from the verified package.

```bash
export CV2="$OUT/cosyvoice2"
CODE_SHA256="$(python -B -S deployment/cosyvoice2/package.py --output "$CV2")"
printf '%s\n' "$CODE_SHA256"
"$TTS_PY" -B tools/check_models.py cosyvoice2 --stage "$CV2" > "$OUT/tts-stage.json"
python -B -S deployment/cosyvoice2/client.py --package "$CV2" \
  --expect "$CODE_SHA256" --output "$OUT/client"
```

The [Ascend kit](../deployment/cosyvoice2/README.md) documents the ARM64
interpreter, online and offline installation, matching package locks,
container inputs, deployment and device verification. Use the standalone
client in a third environment for a service check.

## 5. Assemble NVIDIA speech

Use a [compatible environment](nvidia-speech.md#first-transcription) and a
fresh directory for each selection. For example, to check Parakeet in
isolation, run the following commands in the verified checkout.

```bash
mkdir "$OUT/parakeet"
python -B -S deployment/nvidia_speech/package.py --models parakeet --output "$OUT/parakeet/app"
(cd "$OUT/parakeet/app" && sha256sum --check --quiet SHA256SUMS)
python -B tools/check_models.py parakeet --stage "$OUT/parakeet"
```

For the full kit omit `--models`, verify the staged inventory, then test
each family in that kit. A selected stage uses only the chosen provider
and its required libraries. The full kit also verifies their union
against its own aggregate inventory. The separate [SDK release tests](python-builds.md)
exercise both installation formats independently of this kit.

## 6. Refresh a changed source

For a change private to one model, use its development checkout with
the native inputs of that family. This verifies the old pins and the
selected projection without reading other model implementations. The Whisper native
builder also checks its nested manifests and legacy contracts.

```bash
python -B -S deployment/refresh.py --family whisper ascendvox/_whisper.py
python -B -S deployment/refresh.py --family whisper --write ascendvox/_whisper.py
```

Substitute `--family cosyvoice2` for synthesis. New providers and libraries
may use `--family parakeet`, `--family nemotron`, `--family canary`,
`--family transducer` or `--family fastconformer`. A component review
updates its own inventory and descriptor. Before rebuilding a combined
native kit, review the same changed files with the full inventory set.
To add a mapped, reviewed
source to the selected inventory, also specify `--add-to` with the same
family. Check the resulting projection digest and native builder diff.
The model-only path refuses common code edits. For shared changes,
review the code diff and affected inventories together. A runtime destination
maps to one reviewed source. Overlapping contributions must agree on both
the source and its bytes. The [shared verifier](../deployment/profiles.py)
rejects ambiguous and conflicting entries. Preview the exact paths before
writing. For example, after changing the scheduler run the following at
the source root.

```bash
git diff -- core/scheduler/__init__.py
python -B -S deployment/refresh.py core/scheduler/__init__.py
python -B -S deployment/refresh.py --write core/scheduler/__init__.py
git diff -- app/SHA256SUMS app/live812/sources812.sha256 app/release.json \
  tools/build_release.py deployment/cosyvoice2/sources.sha256 deployment/cosyvoice2/package.py \
  deployment/sdk/ deployment/sdk_manifest.py
```

For new modules, review [the layout](../deployment/layout.json), declare
each owning profile with `--add-to`, and update fixed package checks where
applicable. Review embedded operator pins separately. Re-run the checks,
build from empty directories and compare the actual installed product
with the baseline. Preserve the previous package, digest and runtime
configuration together for rollback.
