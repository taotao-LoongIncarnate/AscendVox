# Run speech tasks with the Python SDK

[Run an installed example](start.md) · [Pick an installation form](components.md) · [Hardware checks](installation.md) · [Streaming player](demo.md)

All installation forms expose the same public imports. Use a fresh interpreter after adding or removing a component. The default registry is process-local. A provider can be registered when its optional inference dependencies are absent. Verify the package and environment before serving requests.

```python
import ascendvox as av
from ascendvox.registry import verify_installation

print(av.__version__)
print(verify_installation())
print(av.list_models())
```

Run `ascendvox doctor FAMILY --files --probe` to import the CPU libraries in an isolated process. Use `--npu` on an allocated Ascend worker. The execution identity belongs to each result. Check that identity before comparing outputs.

### Invoke the CLI from Python

Call the installed executable with an argument list and check the exit status. From the candidate onward, a successful JSON command writes exactly one document to stdout. Help text and nonzero exits are separate cases. Preserve stderr for restricted diagnostic use, without mixing it into the JSON stream.

```python
import json, subprocess, sys
from pathlib import Path

cli = Path(sys.executable).parent / "ascendvox"
proc = subprocess.run([cli, "models"], check=True, capture_output=True)
catalog = json.loads(proc.stdout.decode("utf-8"))
print(catalog)
```

For complete per-family CLI examples with checkpoints and expected output, see [repeat a request](start.md#repeat-with-the-installed-cli-or-sdk).

Install the selected [model extra](quickstart.md#install-one-family) in a clean
environment. Set the example paths to local files you are authorized to
process. The SDK never has to guess a family from a file extension.

| Need | Entry point | Lifetime |
| --- | --- | --- |
| See the installed providers | `av.list_models()` | No engine imports, downloads or device work |
| Check local files | `av.inspect_model(family, source)` or `av.prepare_model(family, source)` | No running engine |
| Get one complete result | `av.transcribe`, `av.translate`, `av.synthesize` or `av.run` | Closes after creating the result |
| Read incremental results | `with av.stream(...) as items` | Closes the iterator before releasing its owner |
| Serve several requests in one process | `with av.worker(...) as worker` | One resident owner until all calls release it |
| Use all native options | `av.open_model`, `av.open_whisper`, `av.open_cosyvoice2`, `av.open_nemo` | Caller controls model and stream lifetime |

## Prepare weights

```bash
ascendvox models
ascendvox doctor whisper --probe
ascendvox prepare whisper "$CHECKPOINT"
ascendvox prepare whisper "$CHECKPOINT" --output "$REGISTRY"
ascendvox inspect whisper "$REGISTRY/$MODEL_ID" --expected-id "$MODEL_ID"
```

The first `prepare` reads the input. The second registers the canonical model.
Save the returned `model_id` as `MODEL_ID` and verify it against an independent
trusted record before production use. A successful structural check alone
does not verify every tensor. For a CosyVoice 2 derivative, first review the
[accepted formats and trust requirements](cosyvoice2-prepare.md).

```bash
ascendvox prepare cosyvoice2 "$EXPORT"
ascendvox prepare cosyvoice2 "$EXPORT" --model-dir "$BASE" \
  --base-id "$BASE_ID" --input-id "$INPUT_ID" --output "$NEW_MODEL"
ascendvox inspect cosyvoice2 "$NEW_MODEL" --expected-id "$DERIVED_ID" --analyze
```

Use `INPUT_ID` from the read-only report, the trusted identity of the
matching training base for `BASE_ID`, and the restored model's own identity
for `DERIVED_ID`. Only use a new directory for a conversion. A complete
floating model can be inspected in place. Keep the source, base and output
identities separate. A device check is a different operation.

## Transcribe or translate speech

```python
import os
import ascendvox as av

model = os.environ["MODEL"]
audio = os.environ["AUDIO"]
result = av.transcribe(model, audio, device="cpu", language="es", beam_size=3)
print(result.text, result.execution.model_id)
english = av.translate(model, audio, device="cpu", language="es",
                       target_language="en", beam_size=3)
print(english.text)
```

```bash
ascendvox translate "$MODEL" "$AUDIO" --device cpu --language es --target-language en
```

Here `MODEL` is a **multilingual Whisper** checkpoint. `language` is the
source language. Whisper supports speech translation into English only.
English-only checkpoints reject translation. Training can further limit
translation quality. Inspect names, amounts, omissions and repetitions on
representative audio, especially with smaller weights.

### Select an NVIDIA provider

Choose a [build](python-builds.md) with the families used below. Each call
returns an `av.Transcript` with the actual execution record and
`result.info.stop`. Access the native hypothesis, including token positions
when available, as `result.segments[0]`. Batch results follow input order. Use an English WAV for this translation example.
Canary requires an explicit source language. A translation also needs a
different, supported target. These models read compatible exports directly.

```python
import os
import ascendvox as av

audio = os.environ["AUDIO"]
result = av.transcribe(os.environ["PARAKEET"], audio, family="parakeet", device="cpu")
print(result.text, result.execution.model_id)
result = av.translate(os.environ["CANARY"], audio, family="canary", device="cpu",
                      language="en", target_language="es")
print(result.text, result.info.stop)
```

For Nemotron, feed raw mono PCM16LE at the checkpoint's sample rate. Keep
the stream open across chunks. The iterator flushes the residual audio on
normal completion. Early exit closes the session and releases the caches.

```python
import wave

with wave.open(audio, "rb") as recording:
    if recording.getparams()[:3] != (1, 2, 16000):
        raise ValueError("expected 16 kHz mono PCM16")
    chunks = iter(lambda: recording.readframes(1600), b"")
    with av.stream("nemotron", os.environ["NEMOTRON"], chunks, task="transcribe",
                   require="native", model_options={"device": "cpu"}) as updates:
        for update in updates:
            print(update.text, update.final)
```

Use `av.run(..., task="transcribe", execution_mode="batch")` for complete
recordings. The [native API](nvidia-speech.md) also supports context
selection, per-item controls, explicit decoder heads and tuned offline orders.

## Preview a reading

Use the CosyVoice 2 provider or kit. These calls run locally with the
standard library. They need no checkpoint, audio, device or running server.

```bash
ascendvox preview --text-language en-GH --text "Pay GHS 4.05 now."
```

```python
import ascendvox as av

phrase = "Pay GHS 4.05 now."
assert av.preview_text(phrase, text_language="en-GH") == "Pay four cedis and five pesewas now."
```

Pass the **original** text and the same `text_language` to `av.synthesize`
or the HTTP client. The CLI uses `ascendvox synthesize ... --text-language en-GH`.
The default remains `auto`. Use `en` or `zh` for explicit English or Mandarin
and `en-GH` or `en-NG` to opt into [local reading rules](cosyvoice2-west-africa.md).
The preview precedes dictionary and voice processing. It cannot predict
pronunciation quality, accent, prosody or speaker similarity. Keep private
text out of shared shell history and logs.

## Reuse a loaded model

```python
import os
import ascendvox as av

with av.worker("whisper", os.environ["MODEL"], task="transcribe",
               model_options={"device": "cpu", "expected_id": os.environ["MODEL_ID"]}) as recognizer:
    for file in (os.environ["AUDIO"], os.environ["SECOND_AUDIO"]):
        print(recognizer.run(file, language="en", beam_size=1).text)
    print(recognizer.status())
```

A worker accepts one caller by default. Only raise `capacity` for a model
and configuration that support concurrent calls. It sets the admission
limit while the model controls physical batch widths. An overloaded worker
raises `av.Busy` immediately. Call `drain()` to stop new work. A false
return means a consumer is still active. An optional timeout in seconds
bounds that wait. Context exit waits for all active calls before releasing
the owner. Always finish your own stream before waiting for it. A count of
admissions includes failed calls.

`av.run(family, source, inputs, task=...)` invokes a complete Python
endpoint. Use `execution_mode="batch"` only when that provider advertises
a Python batch endpoint. The built-in native batch runners below handle
their own formats, parallelism, retries and output files.

## Consume a stream

```python
import os
import ascendvox as av

with av.stream("whisper", os.environ["MODEL"], os.environ["AUDIO"],
               task="transcribe", require="windowed", language="en",
               model_options={"device": "cpu"}) as segments:
    for segment in segments:
        print(segment.start, segment.end, segment.text)
```

Whisper also accepts an iterable of 16 kHz mono PCM16LE chunks. Use the
[model session](whisper-stream.md) for provisional text, strict offsets
and explicit flushing. For synthesis, read complete-input PCM16LE output
in 24 kHz mono chunks. Always leave the context, even on a disconnect.

```python
import os
from pathlib import Path
import ascendvox as av

with av.worker("cosyvoice2", os.environ["MODEL"], task="synthesize",
               execution_mode="stream", require="output",
               model_options={"device": "cpu"}) as speaker:
    with speaker.stream("Good morning.", seed=42, prompt_wav=os.environ["PROMPT"],
                        prompt_text=Path(os.environ["TRANSCRIPT"]).read_text().strip()) as audio:
        print(sum(len(packet) // 2 for packet in audio), "samples")
```

`ascendvox models` lists the family's underlying tasks separately from
the available Python endpoints and native commands. The optional
`require` argument is an exact constraint, checked before loading weights.

| Streaming value | Contract |
| --- | --- |
| `windowed` | Accept incrementally supplied input, decode bounded windows and emit commits |
| `output` | Take complete input and return output in pieces |
| `native` | Reuse the model's incremental state as fresh input arrives |
| `duplex` | Allow concurrent input submission and output consumption |

These are contracts for individual **Python endpoints**. Availability of
an HTTP stream or a native client is independent. For live text input with
CosyVoice 2 use the [duplex client](cosyvoice2-duplex.md).

## Call an existing service

Each installed [model bundle or component](python-builds.md) provides its
clients without PyTorch or model weights. A core-only install has an empty registry.
`ascendvox models` lists client protocols separately from the optional
server dependencies. Use the endpoint, full trusted model ID and
authorized inputs for your deployment.

```python
import os
from pathlib import Path
import ascendvox as av

client = av.open_client("whisper", port=18080, expected_id=os.environ["MODEL_ID"])
result = client.transcribe(Path("utterance.pcm").read_bytes(), language="en")
print(result.text, result.model_id, result.samples)
```

The registered [general Whisper service](deployment.md) takes raw
16 kHz mono signed PCM16 little-endian audio without a WAV header,
up to 30 seconds. The client uses one connection to `127.0.0.1` per
call and a single transport deadline (40 seconds by default). It checks
the response size, model and request identity, language, input digest
and end of sequence. An ambiguous failure raises an exception without
resubmission. A caller may already have consumed server resources.

For a [short service](customer-pool.md) choose
`av.open_client("whisper", protocol="short", port=18080, language="en", expected_id=short_id)`
as a context manager. Use the service's own short model ID. Feed only
new samples and commit only a final result. Each session owns its
utterance and can be reset independently.

For complete WAV recordings choose [`protocol="orders"`](whisper-orders.md)
and pin the full model ID. Call `transcribe_many` to submit files to a
running Direct API and read replies in order. This client leaves the
service running when the context closes.

```python
import ascendvox as av

client = av.open_client("cosyvoice2", "http://127.0.0.1:8000")
client.save_wav("Welcome.", "welcome.wav", voice="demo", stream=False)
```

Use a voice already registered in your authorized service. This returns
the same [synthesis client](cosyvoice2-client.md) as `av.open_tts_client`.
It retains token-file support and the duplex protocol. Pin the model
when starting the synthesis worker. This protocol does not return a
per-utterance checkpoint ID.

With a service supporting preview and the corresponding client, check
the active tokenizer and pronunciation dictionary before submitting an
order. The text is sent to this service. For a local reading without a
connection, use [the offline preview](#preview-a-reading).

```python
reading = client.preview_text("Pay NGN 2500.", text_language="en-NG")
for part in reading["segments"]:
    print(part["text"], part["tokens"])
report = client.save_batch(["first.jsonl", "second.jsonl"], "new-receipts", workers=2)
print(report["completed"], report["failed"])
```

The batch uses the running service for whole utterances. Supply
nonstreaming [synthesis requests](cosyvoice2-client.md) and a new
output directory. Keep failed rows in the receipt. The standalone
HTTP client has its own version and can also be installed separately.

## Start native workers

```bash
ascendvox batch whisper --registered "$REGISTERED" --help
ascendvox serve whisper --registered "$REGISTERED" --help
ascendvox batch cosyvoice2 --help
ascendvox serve cosyvoice2 --help
```

The wrappers pass all remaining arguments through to the selected worker.
Whisper still accepts `offline` and `online` through `ascendvox whisper`.
The original `ascendvox cosyvoice2 batch` and `serve` commands are unchanged.
The native [Whisper manifest](whisper-batches.md) and [CosyVoice 2 orders](cosyvoice2.md)
use each model's own schema. Separate worker environments allow incompatible
dependency and driver combinations.
