# Run your first request

Use [the short path](start.md) for a verified public wheel, a consented checkpoint, generated input and expected output. For target-specific dependencies follow the [package matrix](components.md). This page also covers manual and custom inputs.

[Home](../README.md) · [Installation choices](python-builds.md) · [Python API](sdk.md) · [Known limits](ascend-910b3.md)

Choose one family and start with an isolated environment. The examples use
Linux x86-64, CPython 3.12 and a CPU. Python 3.11 also works. For an ARM64
Ascend machine use the [device instructions](#on-ascend) instead of installing
the x86 CPU packages. Model weights and audio stay outside the source tree.

## Install one family

Clone the source, enter the checkout and **change the first line** to one of
`whisper`, `cosyvoice2`, `parakeet`, `nemotron` or `canary`. Use a recent pip.

```bash
export FAMILY=whisper
export AV_ROOT="$PWD"
export WORK="$(mktemp -d)"
python3.12 -m venv "$WORK/env"
. "$WORK/env/bin/activate"
python -m pip install --upgrade pip
if [ "$FAMILY" = cosyvoice2 ]; then
  python -m pip install --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.7.1+cpu' 'torchaudio==2.7.1+cpu'
elif [ "$FAMILY" = whisper ]; then
  python -m pip install --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.9.0+cpu'
else
  python -m pip install --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.7.1+cpu'
fi
python -m pip install -Cmodels="$FAMILY" ".[$FAMILY]"
cd "$WORK"
python -m pip check
ascendvox models
ascendvox doctor "$FAMILY" --files
```

The build setting selects the source. The extra in brackets installs the
family's runtime dependencies. Discovery and integrity checks can succeed
without opening a trained model. Use the commands below to do actual inference.

### Install a release wheel instead

Obtain your family's wheel and `SHA256SUMS` from the
[same release](https://github.com/taotao-LoongIncarnate/AscendVox/releases).
In the environment above, replace the source install line with the following
commands. Set `DOWNLOADS` to the absolute path of a directory containing just
one matching wheel and the checksums. Keep the wheel filename intact.

```bash
export DOWNLOADS=/path/to/downloads
(
  set -eu
  cd "$DOWNLOADS"
  set -- ascendvox-*"$FAMILY"*.whl
  test "$#" -eq 1 && test -f "$1" || exit 1
  awk -v name="$1" '$2 == name {print}' SHA256SUMS | sha256sum --check -
  python -m pip install "$PWD/$1[$FAMILY]"
)
```

The standalone wheels each provide the same `ascendvox` distribution.
Install one per environment. To combine families, use the
[component and bundle instructions](python-builds.md) in a clean environment.
The [combined Canary results](ascend-910b3.md#canary) need further testing.

## Whisper

Use an authorized short English WAV. The fetch step downloads the pinned
[Tiny.en CT2 export](https://huggingface.co/Systran/faster-whisper-tiny.en).
To work offline set `MODEL` to a local export and skip that step.

```bash
export AUDIO=/path/to/english.wav
export MODEL="$WORK/tiny.en"
ascendvox whisper fetch tiny.en --download --output "$MODEL"
ascendvox inspect whisper "$MODEL"
ascendvox transcribe "$MODEL" "$AUDIO" --device cpu --language en \
  --registry "$WORK/registry" --beam-size 1 --word-timestamps
```

Look for `text`, `segments` and `execution.model_id`. Use a multilingual
checkpoint for other languages. See [the Python example](first-transcript.md#call-python)
and [importing a fine-tune](whisper-import.md).

## CosyVoice 2

Supply a short, authorized single-speaker WAV and a UTF-8 file containing the
words actually spoken. Skip `fetch` if you already have a trusted
[CosyVoice2-0.5B export](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B).
Use a fresh output path on each run.

```bash
export MODEL="$WORK/CosyVoice2-0.5B"
export PROMPT=/path/to/authorized-reference.wav
export TRANSCRIPT=/path/to/reference.txt
ascendvox cosyvoice2 fetch --source auto --model-dir "$MODEL"
ascendvox cosyvoice2 verify --model-dir "$MODEL"
ascendvox synthesize "$MODEL" --device cpu --seed 42 --prompt-wav "$PROMPT" \
  --prompt-text "$(cat "$TRANSCRIPT")" --text 'Good morning.' --output "$WORK/first.wav"
```

Listen to the 24 kHz mono WAV and check the words, numbers and pauses.
Shell arguments may be visible to other local users. Use the
[Python API](first-speech.md#call-python) for private text.

## Parakeet

Use a local [Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
export with its tokenizer and configuration. Start with a 16 kHz mono PCM16 WAV.

```bash
export MODEL=/path/to/parakeet-tdt-0.6b-v3
export AUDIO=/path/to/recording.wav
ascendvox inspect parakeet "$MODEL" --analyze
ascendvox transcribe --family parakeet "$MODEL" "$AUDIO" --device cpu
```

For multiple files, use [duration grouping and restored input order](nvidia-speech.md#first-transcription).

## Nemotron Speech

Use a local [Nemotron Speech Streaming EN 0.6B](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
export. The [stream example](../examples/stream_nemotron.py) sends 80 ms
chunks as fast as the reader allows. It prints JSON events. Let the input
iterator finish so that the decoder flushes the last chunk.

```bash
export MODEL=/path/to/nemotron-speech-streaming-en-0.6b
export AUDIO=/path/to/english-16k-mono-pcm16.wav
ascendvox inspect nemotron "$MODEL" --analyze
python "$AV_ROOT/examples/stream_nemotron.py" "$MODEL" "$AUDIO" --device cpu
```

To pace input from a real device, implement the [packet iterator](nvidia-speech.md#use-the-common-ascendvox-entry-points) at the capture boundary. Inspect `final` before committing text.

## Canary

Start with the independent Canary wheel and the
[Canary 180M Flash](https://huggingface.co/nvidia/canary-180m-flash)
NeMo archive. This example translates English speech to Spanish.

```bash
export MODEL=/path/to/canary-180m-flash.nemo
export AUDIO=/path/to/english.wav
ascendvox inspect canary "$MODEL" --analyze
ascendvox translate --family canary "$MODEL" "$AUDIO" --language en \
  --target-language es --device cpu
```

Check the language pair against the loaded prompts. See
[streaming and translation](nvidia-speech.md#streaming-and-translation).

## On Ascend

Match the host driver, CANN, PyTorch and `torch_npu` before installing the
chosen family. Select `npu:0` explicitly in the appropriate device environment.
Check the model identity, actual backend, precision and any fallback in
the execution report. Start with a known short recording and compare to a
trusted reference before admitting traffic.

- [Whisper deployment](deployment.md) and [direct install](customer-direct.md)
- [CosyVoice 2 ARM64 deployment](../deployment/cosyvoice2/README.md)
- [NVIDIA speech execution profiles](nvidia-speech.md#choose-an-execution-path)
- [910B3 results](ascend-910b3.md) and [production checklist](production-readiness.md)

## Upgrade from the Whisper-only repository

Keep your existing checkout, virtual environment and model registry intact.
Clone this version into a separate directory. Use `-Cmodels=whisper` for
a Whisper-only Python build. For the original application, use the
[rebuild instructions](rebuild.md) to stage the runtime from its mapped
sources before deploying. Copying just the `app/` directory can omit required files.

Use a new registry and cache for the new deployment. Run one known request
and check the model ID, selected path, text, timing and resource use. Compare
your target load before switching traffic. Keep the previous deployment
available until the new one passes. For older Python applications see
[faster-whisper compatibility](python-whisper.md).

## Troubleshooting

| Symptom | Check |
| --- | --- |
| A family is absent from `ascendvox models` | Leave the checkout, activate the intended environment and check the selected build. An extra alone does not add missing source files. |
| A checkpoint fails inspection | Keep the tokenizer, preprocessing files and configuration from the same trusted export. Check [compatibility](compatibility.md). |
| A native stream fails to open | Check the checkpoint's streaming support, the device and the input sample rate. The example requires native streaming. |
| A device measurement is unexpectedly slow | Inspect the actual backend and warm-up, separate initial graph capture and compare like-for-like traffic. See [the measurement protocol](ascend-910b3.md). |
