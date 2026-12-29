# First inference with each model

[中文](start.zh-CN.md) · [SDK](sdk.md) · [Direct installation and Docker](installation.md) · [Listen and stream](demo.md)

Use the source tree that contains this guide. The helper runs a **real** request on Linux x86-64 with CPython 3.12, pip, venv and FFmpeg built with Flite. Check `ffmpeg -filters 2>&1 | grep flite` first. Allow disk space for the checkpoint, a fresh environment, registration and wheel downloads. The SDK and models are separate downloads.

## Choose one checkpoint

| FAMILY | Public model card | Declared terms | Approximate weight download |
| --- | --- | --- | --- |
| `whisper` | [Systran Tiny.en](https://huggingface.co/Systran/faster-whisper-tiny.en) | MIT | 78 MB |
| `cosyvoice2` | [FunAudioLLM CosyVoice 2](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B) | Apache-2.0 | 3.09 GB |
| `parakeet` | [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | CC BY 4.0 | 2.51 GB |
| `nemotron` | [Nemotron Speech Streaming EN](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) | NVIDIA Open Model License | 2.47 GB |
| `canary` | [Canary 180M Flash](https://huggingface.co/nvidia/canary-180m-flash) | CC BY 4.0 | 737 MB |

Read the model card, usage conditions and any attribution requirements at the [pinned revision](../examples/checkpoints.json). Follow the terms for your intended use, including restrictions on redistribution. Use a voice only with consent. The provided fixture uses FFmpeg's Flite SLT synthetic voice. It needs no microphone or customer data.

## Start from the public release

From the root of this source tree, change `FAMILY` to any one row. The first two commands set the paths. The last command displays the repository, revision, declared license and exact bytes without downloading weights.

```bash
export FAMILY=whisper ROOT="$PWD"
export WORK="$(mktemp -d)/trial"
python3.12 -IBS "$ROOT/examples/checkpoint.py" "$FAMILY"
```

If the terms are acceptable, run the following. It fetches the [public dev2 wheel](https://github.com/taotao-LoongIncarnate/AscendVox/releases/tag/v0.1.0.dev2) by [exact filename, size and SHA256](../deployment/releases/v0.1.0.dev2.json). It installs the locked CPU stack in a new venv, downloads each weight by immutable revision, verifies hashes, generates samples and runs the installed Python SDK outside the checkout.

```bash
python3.12 -IBS "$ROOT/examples/first_run.py" "$FAMILY" --work "$WORK" --accept-model-terms
```

Read `$WORK/run/result.json`. CosyVoice 2 also produces `speech.wav` and `stream.wav`.

## Install components

Install multiple providers into a fresh environment from the SDK archive. The example installs the Whisper and Parakeet interfaces. Select [inference dependencies](components.md) separately.

```bash
export CACHE="$(mktemp -d)"
python3.12 -IBS tools/get_release.py --tag v0.1.0.dev2 sdk --directory "$CACHE"
tar -C "$CACHE" -xzf "$CACHE/AscendVox-sdk-0.1.0.dev2.tar.gz"
export REL="$CACHE/sdk" LEDGER=c21f4d1d99268013e86a15170b4696d2fe7e34493cafcf8f8877afd0f11a57eb
python3.12 -m venv "$CACHE/env"
"$CACHE/env/bin/python" -m pip install --no-index --find-links "$REL/components" -c "$REL/constraints.txt" ascendvox-whisper ascendvox-parakeet
(cd "$CACHE" && env/bin/ascendvox models)
```

Check installed files, CLI and SDK output in a new environment

```bash
export WORK="$(mktemp -d)/trial"
python3.12 -IBS "$ROOT/examples/first_run.py" "$FAMILY" --work "$WORK" --accept-model-terms \
  --release "$REL" --ledger "$LEDGER" --form components
```

### Run offline

Add `--weights /absolute/pinned-directory --wheelhouse /absolute/locked-dependencies` to either command. For public dev2 also supply `--public-assets /absolute/release-files`. Use a **directory** even for Canary. To prepare these caches online after checking the model terms, choose a new external `CACHE` and run from the checkout.

```bash
export CACHE="$(mktemp -d)"
python3.12 -IBS tools/get_release.py --tag v0.1.0.dev2 "$FAMILY" --directory "$CACHE/public"
python3.12 -IBS examples/checkpoint.py "$FAMILY" --download "$CACHE/weights"
python3.12 -m venv "$CACHE/tools"
"$CACHE/tools/bin/python" -Im pip install packaging==24.2
"$CACHE/tools/bin/python" -IB tools/inference_stack.py cpu "$FAMILY" --download "$CACHE/deps"
```

Point `--weights` to `$CACHE/weights`, `--wheelhouse` to `$CACHE/deps` and `--public-assets` to `$CACHE/public`. A partial checkpoint stays under a hidden sibling folder. Repeat the same `checkpoint.py --download` command to resume. Inspect any failed hash before replacing the partial file. For personal checkpoints, use the [import guide](compatibility.md) instead of changing these pins.

## Repeat with the installed CLI or SDK

For a run with automatic downloads, use the following. With `--weights`, substitute your pinned directory for `$WORK/model`. Keep `ROOT`, `FAMILY` and `WORK` from the selected run.

```bash
. "$WORK/venv/bin/activate"
export MODEL="$(python -IBS "$ROOT/examples/checkpoint.py" "$FAMILY" --verify "$WORK/model")"
export AUDIO="$WORK/samples/speech.wav"
cd "$WORK"
ascendvox models
ascendvox doctor "$FAMILY" --files --probe
python -IB "$ROOT/examples/infer.py" "$FAMILY" "$MODEL" "$WORK/samples" "$WORK/again"
```

Use the matching block below. Expected results describe the included synthetic English example on the locked CPU stack. Punctuation, PCM, output lengths and chunk boundaries may change with the device or voice engine. These are smoke checks, not language quality targets.

### Whisper

```bash
ascendvox transcribe --family whisper "$MODEL" "$AUDIO" --language en --device cpu \
  --registry "$WORK/registry" --beam-size 1 --word-timestamps
```

Expect “Please open the window and turn on the light.” The SDK example reports nine words and a nonempty `windowed` result. [Other exports and formats](whisper-import.md).

### CosyVoice 2

```bash
ascendvox synthesize "$MODEL" --device cpu --seed 42 --prompt-wav "$WORK/samples/reference.wav" \
  --prompt-text "$(cat "$WORK/samples/reference.txt")" --text 'Please open the window and turn on the light.' \
  --output "$WORK/one.wav"
```

Play `one.wav`. The CPU example generated 24 kHz mono audio with 84,480 frames. The SDK also received two PCM chunks. [Reference preparation](cosyvoice2-reference.md).

### Parakeet

```bash
ascendvox transcribe --family parakeet "$MODEL" "$AUDIO" --device cpu
```

Expect the same English sentence. The SDK runs two copies in a batch and returns two results in input order.

### Nemotron Speech

```bash
ascendvox transcribe --family nemotron "$MODEL" "$AUDIO" --device cpu
python -IB "$ROOT/examples/stream_nemotron.py" "$MODEL" "$AUDIO" --device cpu
```

Expect incremental JSON lines. The last event has `final=true`, covers 40,640 input samples in this fixture and contains the full English sentence. Empty early partials are valid.

### Canary

```bash
ascendvox transcribe --family canary "$MODEL" "$AUDIO" --language en --device cpu
ascendvox translate --family canary "$MODEL" "$AUDIO" --language en --target-language es --device cpu
```

The first request returns the English text. The second produced “Por favor, abra la ventana y enciende la luz.” in this run. The SDK example also checks two batch results. Keep the [separate scheduling check](validation.md#canary) with the package record.
