# AscendVox

[简体中文](README.zh-CN.md) · [First inference](docs/start.md) · [Listen & stream](docs/demo.md) · [SDK](docs/sdk.md) · [Install on Ascend](docs/installation.md) · [Releases](https://github.com/taotao-LoongIncarnate/AscendVox/releases) · [910B3 benchmarks](docs/profiles.md)

Run speech recognition, streaming transcription, translation and voice synthesis on Huawei Ascend. Use local weights, one Python API and one `ascendvox` command. Develop on CPU and select an NPU explicitly when the host is ready.

[Download 0.1.0.dev2 preview](https://github.com/taotao-LoongIncarnate/AscendVox/releases/tag/v0.1.0.dev2) · [Install multiple models](docs/start.md#install-components) · [FAQ](docs/profiles.md#faq)

## Choose a task

| Task | Model and checkpoint | Example |
| --- | --- | --- |
| Transcribe a file with word times | Whisper Tiny.en · CT2 | [Transcript and windowed segments](docs/start.md#whisper)  · [910B3](docs/profiles.md#whisper) |
| Generate audio from a permitted voice | CosyVoice 2 · 0.5B | [One WAV and streamed PCM](docs/start.md#cosyvoice-2)  · [910B3](docs/profiles.md#cosyvoice-2) |
| Transcribe multilingual recordings in batches | Parakeet TDT · 0.6B v3 | [Batch of two](docs/start.md#parakeet)  · [910B3](docs/profiles.md#parakeet) |
| Process incoming English PCM | Nemotron Speech Streaming EN · 0.6B | [Native stream](docs/start.md#nemotron-speech)  · [910B3](docs/profiles.md#nemotron-speech) |
| Transcribe or translate between supported languages | Canary · 180M Flash | [English to Spanish](docs/start.md#canary)  · [910B3](docs/profiles.md#canary) |

## Run one model

On Linux x86-64, use CPython 3.12 with pip, venv and FFmpeg with Flite. The checkpoint helper displays model terms and download size. Review the model card and run the final command only if you accept the terms. A new environment, synthetic audio and model files go outside the source tree.

```bash
git clone --depth 1 --branch v0.1.0.dev2 https://github.com/taotao-LoongIncarnate/AscendVox.git
cd AscendVox
export ROOT="$PWD" WORK="$(mktemp -d)/trial" FAMILY=whisper
python3.12 -IBS examples/checkpoint.py whisper
python3.12 -IBS examples/first_run.py whisper --work "$WORK" --accept-model-terms
```

The public Tiny.en example should return “Please open the window and turn on the light.” with word timings. [Use another model or an offline cache](docs/start.md). For custom checkpoints see [formats and import](docs/compatibility.md).

## Use Python

After the [first run](docs/start.md), use its activated environment and absolute paths. The SDK returns the execution identity alongside the transcript.

```bash
. "$WORK/venv/bin/activate"
export MODEL="$(python -IBS "$ROOT/examples/checkpoint.py" whisper --verify "$WORK/model")"
export AUDIO="$WORK/samples/speech.wav"
cd "$WORK"
```

```python
import os
import ascendvox as av

result = av.transcribe(
    os.environ["MODEL"], os.environ["AUDIO"], device="cpu",
    model_options={"registry": os.path.join(os.environ["WORK"], "registry")},
    language="en", beam_size=1, word_timestamps=True,
)
print(result.text, result.execution.model_id)
```

[Reuse a loaded model](docs/sdk.md#reuse-a-loaded-model) · [Streaming examples](examples/README.md) · [Online service](docs/deployment.md) · [Offline and batch](docs/field.md)

## Single-card performance

The [910B3 guide](docs/profiles.md) includes all eight Whisper checkpoints, synthesis quality trade-offs and NeMo model settings. Each row uses a separate deployment. The [SDK defaults](docs/compatibility.md) use different settings.

Use the tools on `main` with the dev2 downloads. Check [offline library requirements](docs/profiles.md#stage-the-dev2-deployment-guards) before using Large-v3 or NaijaVox DHI. The [fixed-load example](docs/profiles.md#check-a-live-run-at-a-fixed-load) separates live performance from automatic preset selection.

| Model | Workload | Result |
| --- | --- | --- |
| Whisper Medium | 192 streams, 2 × 120 s | First text P95 98.4 ms overall, 110.7 ms worst stream or window |
| CosyVoice 2 | 2 × 2,048 utterances, warm | 132.36× real time, predicted UTMOS22 4.223 |
| Parakeet v3 | 366 clips, batch 48 | 5,294× warm, 1,756× including process startup |

## Package and deploy

- [Component matrix](docs/components.md) covers the core, five providers and two shared libraries. Use separate virtual environments for incompatible inference stacks. A standalone wheel and a bundle both own `ascendvox`.
- [Build a selected wheel](docs/python-builds.md) with `-Cmodels=whisper`. The default source build includes Whisper and CosyVoice 2. Each model retains its own execution path.
- [Install on ARM64, use Docker or build native kits](docs/installation.md). Verify files with `ascendvox doctor FAMILY --files --probe`. Use `--npu` only on an allocated device.
- [Validation](docs/validation.md) distinguishes functional checks from performance evidence. [Historical device notes](docs/ascend-910b3.md) apply to their recorded versions.

## Develop and maintain

[Contribute](CONTRIBUTING.md) · [CI](.github/workflows/sdk.yml) · [Build the offline docs](docs/site/README.md) · [Release and rollback](docs/maintenance.md) · [Security](SECURITY.md) · [Earlier Whisper work](README.upstream.md)

The project code uses the [MIT license](LICENSE). [Third-party notices](NOTICE.md) and the terms of individual checkpoints still apply. We distribute no model weights or user recordings. Use authorized recordings and obtain consent before synthesizing a voice.
