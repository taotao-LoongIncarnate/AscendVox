# AscendVox

[![SDK tests](https://github.com/taotao-LoongIncarnate/AscendVox/actions/workflows/sdk.yml/badge.svg?branch=main)](https://github.com/taotao-LoongIncarnate/AscendVox/actions/workflows/sdk.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-2463eb.svg)](LICENSE)
[简体中文](README.zh-CN.md) · [Quickstart](docs/quickstart.md) · [Python API](docs/sdk.md) · [910B3 results](docs/ascend-910b3.md) · [Releases](https://github.com/taotao-LoongIncarnate/AscendVox/releases)

**Run speech recognition, streaming transcription, speech translation and voice synthesis on Huawei Ascend.**
Use one Python API or CLI, install only the models you need, and keep checkpoints and audio on your own machine. A CPU path is available for development.

> **Development preview · 0.1.0.dev1**
> All five families have run on Ascend 910B3 with the checkpoints below.
> For Canary, use the [single-model package](docs/quickstart.md#canary) while we investigate a [timing regression in the combined package](docs/ascend-910b3.md#canary).

## Choose a model

| Task | Model | Checkpoint tested on 910B3 | Get started |
| --- | --- | --- | --- |
| Transcribe recordings, get word times, translate into English | **Whisper** | Tiny.en and Large-v3 Turbo | [First transcript](docs/first-transcript.md) · [Import weights](docs/whisper-import.md) |
| Synthesize speech from an authorized reference | **CosyVoice 2** | 0.5B | [First WAV](docs/first-speech.md) · [Duplex streaming](docs/cosyvoice2-duplex.md) |
| Batch multilingual recordings | **Parakeet** | TDT 0.6B v3 | [Transcribe files](docs/quickstart.md#parakeet) |
| Transcribe incremental English PCM | **Nemotron Speech** | Streaming EN 0.6B | [Stream a WAV](docs/quickstart.md#nemotron-speech) |
| Recognize speech or translate between supported languages | **Canary** | 180M Flash | [Translate speech](docs/quickstart.md#canary) |

See [checkpoint compatibility](docs/compatibility.md) for formats, custom weights and deployment requirements. Install each model's dependencies in its own environment when they differ.

## Try it without a model download

Use Linux, Python 3.11 or 3.12 and a recent pip. This example installs the SDK with one provider, then checks how an amount will be read aloud. No accelerator, PyTorch or voice reference is required.

```bash
git clone https://github.com/taotao-LoongIncarnate/AscendVox.git
cd AscendVox
export WORK="$(mktemp -d)"
python3.12 -m venv "$WORK/venv"
. "$WORK/venv/bin/activate"
python -m pip install -Cmodels=cosyvoice2 .
cd "$WORK"
ascendvox models
ascendvox preview --text-language en-NG --text 'Send ₦2.50 today.'
```

The `reading` field should contain **Send two naira and fifty kobo today.**
For actual speech output, install the [inference dependencies](docs/first-speech.md) and supply a checkpoint.

## Transcribe in Python

Follow [the Whisper setup](docs/first-transcript.md) in a fresh environment. Keep the working directory set in that guide. Set `MODEL` to a trusted local export and `AUDIO` to an English recording. The [five-model quickstart](docs/quickstart.md) includes complete installation commands and examples for the other providers.

```python
import os
import ascendvox as av

result = av.transcribe(
    os.environ["MODEL"],
    os.environ["AUDIO"],
    device="cpu",
    model_options={"registry": os.path.join(os.environ["WORK"], "registry")},
    language="en",
    beam_size=1,
    word_timestamps=True,
)
print(result.text)
print(result.execution.model_id)
```

On an equipped host, [prepare the Ascend runtime](docs/deployment.md) before selecting `npu:0`.
For repeated requests, [keep a model open](docs/sdk.md#reuse-a-loaded-model) and check the execution report.

## Install and deploy

- **Choose the build.** `-Cmodels=whisper` selects source files. `.[whisper]` requests runtime dependencies. Omitting the build selection includes Whisper and CosyVoice 2. [Build bundles or independent components](docs/python-builds.md).
- **Serve requests.** [Whisper streaming](docs/whisper-stream.md) and [batch orders](docs/whisper-orders.md) · [CosyVoice 2 service](deployment/cosyvoice2/README.md) and [HTTP client](docs/cosyvoice2-client.md) · [NVIDIA speech services](docs/nvidia-speech.md#local-http).
- **Deploy offline.** [CPU container builds](deployment/cpu/README.md) · [Ascend deployment](docs/deployment.md) · [Rebuild and verify](docs/rebuild.md).
- **Upgrade an existing installation.** [Whisper-only migration](docs/quickstart.md#upgrade-from-the-whisper-only-repository) · [faster-whisper compatibility](docs/python-whisper.md) · [Changes](CHANGELOG.md).

## What was measured

On the same 910B3, each standalone SDK passed the warm performance screen against its own reference implementation. The five-family bundle passed 9 of 12 paths. The three Canary paths need follow-up. The speech recognition comparison covered **173 recordings across 25 languages in total**, with a different subset per model.

[Device measurements and limits](docs/ascend-910b3.md) · [CPU and packaging checks](docs/evidence.md) · [ASR acceptance](docs/acceptance.md) · [TTS evaluation](docs/cosyvoice2-accept.md)

The earlier [144-stream and 725.59× offline measurements](docs/benchmarks.md) used a specific NaijaVox checkpoint and separate workloads. They do not establish capacity for this preview or for a different checkpoint.

## Contribute

[Add a provider](docs/adapters.md) · [Development and tests](CONTRIBUTING.md) · [Report a bug](https://github.com/taotao-LoongIncarnate/AscendVox/issues/new/choose) · [Security](SECURITY.md)

AscendVox-authored code is available under the [MIT License](LICENSE). [Third-party terms](NOTICE.md) apply to their respective materials. Weights are obtained separately. Use only recordings, voices and checkpoints you are authorized to process.
