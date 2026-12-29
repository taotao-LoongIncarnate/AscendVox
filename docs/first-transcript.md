# Transcribe a recording

Use [the short path](start.md) for a verified public wheel, a consented checkpoint, generated input and expected output. For target-specific dependencies follow the [package matrix](components.md). This page also covers manual and custom inputs.

Use an isolated Linux environment and a local Whisper checkpoint. Start on CPU
to check your files. For a 910B3, follow the [Ascend deployment guide](deployment.md)
or [direct kit guide](customer-direct.md) for the supported driver, CANN,
torch-npu and compiler combination.

## Install and check the environment

Run from a checked source release. Keep work files outside the source and
the model directory. This example uses x86-64 Linux with CPython 3.12.

```bash
export WORK="$(mktemp -d)"
python3.12 -m venv "$WORK/asr"
. "$WORK/asr/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.9.0+cpu'
python -m pip install -Cmodels=whisper '.[whisper]'
cd "$WORK"
ascendvox doctor whisper --files
ascendvox doctor whisper --probe
```

If you already have the wheel, use the wheel's absolute path followed by
`[whisper]` in place of `-Cmodels=whisper '.[whisper]'`. Use a
[bundle that includes Whisper or the Whisper component](python-builds.md).
Discovery works without extras. A successful doctor check means the required modules are
discoverable. The optional probe also loads the CPU libraries and runs a
small operation. Neither command opens your checkpoint or tests an accelerator.

## Select a checkpoint

Set `MODEL` to your trusted local export. For a small English smoke test,
you can instead request a pinned Tiny.en download into a new directory.

```bash
export MODEL="$WORK/tiny.en"
ascendvox whisper fetch tiny.en --download --output "$MODEL"
```

The download is optional and requires network access. Keep the whole export,
including its original tokenizer. Read the publisher's terms. For a standalone
weight file see [importing your own model](whisper-import.md). An arbitrary
file with the right extension is insufficient.

## Run and inspect the result

Set `AUDIO` to an absolute path for an authorized recording in English. For a
different language, use multilingual weights and change the language code.

```bash
export AUDIO=/data/call.wav
ascendvox inspect whisper "$MODEL"
ascendvox transcribe "$MODEL" "$AUDIO" --device cpu --language en \
  --registry "$WORK/registry" --beam-size 1 --word-timestamps > "$WORK/result.json"
python -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["text"],r["execution"])' "$WORK/result.json"
```

Inspecting an export checks its structure. On first transcription the importer
verifies weights and creates a canonical registration under `$WORK/registry`.
This may require space for a second copy. Keep the complete
`execution.model_id` with your run metadata. Reopen the registration
by path and require that identity on later runs.

```bash
ID=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["execution"]["model_id"])' "$WORK/result.json")
ascendvox inspect whisper "$WORK/registry/$ID"
ascendvox transcribe "$WORK/registry/$ID" "$AUDIO" --device cpu --language en --expected-id "$ID"
```

The JSON includes text, language, duration, segments and the actual execution
path. Word timestamps are estimates. Check them for your domain before using
them for alignment. Use `--device auto` for device selection or explicitly
request the supported Ascend device in the appropriate environment.

## Call Python

```python
import os
import ascendvox as av

options = {"registry": os.path.join(os.environ["WORK"], "registry")}
result = av.transcribe(os.environ["MODEL"], os.environ["AUDIO"], device="cpu",
                       model_options=options, language="en", beam_size=1,
                       temperature=0.0, word_timestamps=True)
print(result.text, result.execution.model_id)
```

For multiple recordings, open one owner with
`with av.open_whisper(source, device="cpu") as model:` and consume each
`model.transcribe(...)` iterator inside the context. See the
[streaming guide](whisper-stream.md), [Python migration guide](python-whisper.md),
[batch routing](whisper-batches.md) and [performance verification](registered-performance.md).
The native `app/asr.py` entry points remain available in assembled releases.
Use `ascendvox whisper transcribe --help` for the original file command with
subtitle output. Direct and fixed performance paths require the prepared
native release and its external inputs.
