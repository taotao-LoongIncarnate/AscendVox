# Run NVIDIA speech models on Ascend

Use [the short path](start.md) for a verified public wheel, a consented checkpoint, generated input and expected output. For target-specific dependencies follow the [package matrix](components.md). This page also covers manual and custom inputs.

This is a development release. Start with a local model you trust and a mono PCM16
WAV at its configured rate, normally 16 kHz. Keep your original export unchanged.
The inference process reads local files and never requests a hub login.

## First transcription

Use Linux and Python 3.11 or 3.12. Install a compatible PyTorch build for the
target first. For Ascend, provision the driver, CANN runtime, PyTorch and the
matching `torch_npu` package together. Select a provider in both the build
setting and the extra. The [build guide](python-builds.md) covers offline
installation and independent updates.

```bash
python -m pip install -Cmodels=parakeet '.[parakeet]'
ascendvox models
ascendvox doctor parakeet
ascendvox parakeet inspect "$MODEL" --analyze
ascendvox parakeet transcribe "$MODEL" en.wav de.wav --device cpu --batch-size 2
ascendvox parakeet transcribe "$MODEL" en.wav de.wav --device npu:0 --profile graph --tokens
```

Set `MODEL` to your own `.nemo` path, unpacked NeMo export or compatible local
Transformers directory. Run `inspect` first. It hashes the input, reads the
model configuration, builds the tokenizer and reports the detected architecture.
`--analyze` additionally loads all declared tensor keys and checks their shapes
and dtypes. Neither mode claims device or accuracy validation.

Use `nemotron` or `canary` in both places for a different family. To follow
all examples in one environment, install the three together from the outset.
No NeMo installation is required for inference. Keep reference software in
a separate environment. The command `ascendvox` and `python -m ascendvox` use
the same entry point. After installation, leave the source directory to
avoid importing a checkout in place of installed code.

```bash
python -m pip install -Cmodels=parakeet,nemotron,canary '.[parakeet,nemotron,canary]'
cd "$HOME"
ascendvox doctor --files
ascendvox transcribe --family parakeet "$MODEL" "$AUDIO" --device cpu
ascendvox translate --family canary "$CANARY" "$AUDIO" --language en --target-language es --device cpu
```

```python
import os
import ascendvox as av

with av.open_nemo(os.environ["MODEL"], device="npu:0") as model:
    print(model.ref)
    print(model.transcribe(["en.wav", "de.wav"], batch_size=2))
    rows = model.transcribe(["en.wav", "de.wav"], batch_size=2,
                            order="duration", return_hypotheses=True)
    for row in rows:
        print(row.text, row.stop, row.execution)
        print(row.y_sequence, [f * model.frame_seconds for f in row.timestamp])
```

Keep one model open across requests. `open_nemo` infers the family.
`open_model("parakeet", path, ...)` additionally checks the family. Pass
`expected_id=...` to enforce a locally approved model ID. Supply a sequence
of filenames or one-dimensional floating-point arrays already sampled at
`model.sample_rate`. Pass a single vector as an array, since a Python list
denotes a batch. Offline `order="duration"` groups similar lengths and
restores input order. For a full offline job use `order="throughput"` to also
merge nearby lengths into the available graph slots on eligible encoders.
It falls back to the duration schedule on CPU or without graph capture.

For Parakeet or Nemotron with an explicit Ascend graph profile, try
`order="compact"` (CLI `--order compact`) when a few long recordings inflate
the padding in a batch. This option can move the partially filled batch to
any position in the duration-sorted list. It restores the original output
order, keeps the same maximum width, and never duplicates a recording. It
scores padding and attention work. Decoder time can still increase, and a
new batch shape can change floating-point rounding. Compare both paths on
your own held-out audio before switching. The offline tuner considers
this schedule when explicitly invoked with `--order auto`.

For jobs that fit in the graph cache, `order="balanced"` (CLI
`--order balanced`) can distribute unused positions across several batches.
It minimizes padded encoder frames first, then attention work, at the minimum
number of batches. It preserves every input and its original result position.
It falls back to compact grouping when the graph allowance or the host work
limit is exceeded. Speed depends on decoder work and graph reuse too.

Batch size defaults to 4. The engine rejects batches
above `max_batch`, which defaults to 64. Set a smaller cap on constrained hosts.

## Use the common AscendVox entry points

`prepare` checks an existing local archive or model directory. It hashes
the contents and verifies the tensor inventory in place. The NVIDIA loader
does not write a derived copy. Keep an independent ID per approved export.

```bash
ascendvox prepare parakeet "$MODEL"
ascendvox transcribe --family parakeet "$MODEL" en.wav --device npu:0
ascendvox batch parakeet "$MODEL" en.wav de.wav --batch-size 2 --order throughput
ascendvox translate --family canary "$CANARY" de.wav --language de --target-language en
```

```python
import os
import ascendvox as av

path = os.environ["MODEL"]
verified = av.prepare_model("parakeet", path)
result = av.transcribe(path, "en.wav", family="parakeet", device="npu:0")
print(result.text, result.segments[0].timestamp, result.info.frame_seconds)
with av.worker("parakeet", path, task="transcribe", execution_mode="batch",
               model_options={"device": "npu:0", "expected_id": verified["model_id"]}) as work:
    for row in work.run(["en.wav", "de.wav"], batch_size=2, order="throughput"):
        print(row.text, row.execution.profile)
```

One `Transcript` retains one complete NeMo-style hypothesis in `segments`.
Timestamps are emission frames. The common task keyword `language` means
the source for Canary and a checkpoint-supported prompt for Nemotron.
Parakeet has no language prompt. Use `av.translate(..., family="canary",
language="de", target_language="en")` for a supported pair. The model's
native `transcribe` method continues to accept `source_lang` and `target_lang`.

For Nemotron, pass an iterable of mono PCM16LE byte packets or floating-point
vectors to the native stream. A normal end of iteration flushes the tail.
Leaving the context early cancels the session.

```python
with open("audio.pcm", "rb") as f:
    packets = iter(lambda: f.read(2560), b"")
    with av.stream("nemotron", os.environ["NEMOTRON"], packets,
                   task="transcribe", require="native", model_options={"device": "npu:0"}) as updates:
        for u in updates:
            print(u.samples, u.encoded_frames, u.final, u.text)
```

The loopback HTTP client needs only the Python standard library. It checks
the family and the optional approved ID before sending audio. Start the matching
service separately. Reopen the client after switching models.

```python
client = av.open_client("parakeet", port=8000, expected_id=verified["model_id"])
print(client.transcribe("en.wav")["text"])
live = av.open_client("nemotron", port=8001, expected_id=os.environ["NEMOTRON_ID"])
with open("audio.pcm", "rb") as f, live.open_stream() as session:
    while packet := f.read(2560):
        print(session.push(packet)["text"])
    print(session.finish()["text"])
```

The HTTP streaming client accepts complete samples, up to two seconds per
packet. A transport or protocol error closes the local session. It never
retries an ambiguously accepted packet. An unreachable server reclaims state
via its idle timeout. Neither loopback interface authenticates remote clients.

`timestamp` contains zero-based encoder frame indices of emitted tokens when
provided by the head. `duration` contains the selected TDT duration or the
head's per-token span. They describe decoder decisions. For word boundaries,
verify an alignment method on the target language and recording domain.
Canary's text generation does not load an external timestamp model.

## Use your own model

| Input | How to select it | Important boundaries |
| --- | --- | --- |
| Parakeet TDT v3, v2, CTC and RNNT | `open_model("parakeet", path)` | Reads the decoder type, vocabulary order, duration table, blank and symbol limit from the export. A hybrid can select `head="aux_ctc"`. |
| Parakeet 1.1B TDT, RNNT, CTC and TDT-CTC | `open_nemo(path)` or `open_nemo(path, head="aux_ctc")` for the hybrid CTC head | Includes saved greedy and batched greedy configurations. The hybrid uses its own local window and global frame. Verify each head against its own reference export. |
| Nemotron Speech Streaming EN and 3.5 ASR Streaming | `open_model("nemotron", path)` | Uses configured causal convolutions and chunked attention. Choose one of the checkpoint's `context=(left, right)` pairs. Language prompts require a prompt-aware model. |
| Canary 1B v2 and 180M Flash | `open_model("canary", path)` | Check the model's tokenizer layout and prompt format. Test each language direction separately. [CPU evidence](evidence.md) covers 180M Flash. |
| Transformers directory | `open_nemo(directory)` | Supported ASR architectures require processor, configuration, tokenizer and complete safetensors or shards. See [compatibility](compatibility.md). |

For a local-attention FastConformer, the supported NeMo `rel_pos_local_attn`
mode has a symmetric positive window, either zero or one global token and
shared Q/K/V projections. Separate global weights and additional global
tokens are rejected. The offline path for `chunked_limited_with_rc` uses
full context and symmetric convolution. Only the configuration and synthetic
offline behavior of that path have been checked. It cannot open a Nemotron
stream.

A NeMo export needs one unambiguous `model_config.yaml`, its
`model_weights.ckpt` and the tokenizer artifacts referenced by that export.
Preserve relative filenames when unpacking. Supply a complete fine-tuned
checkpoint. Merge adapter-only weights with their base using the original
training workflow before export. Reject missing or unexpected tensors, unsafe
archive members, inconsistent vocabulary order and unsupported model variants.
Compressed exports need temporary space for an uncompressed archive. Set
`TMPDIR` to a private directory on a suitable local filesystem. Load only
trusted exports even with restricted tensor deserialization.

An ID incorporates the current checkpoint, configuration and tokenizer.
Models with identical dimensions and different weights have independent
owners. Close old sessions and open a new engine when switching weights.
Recheck text, timestamps, quality and speed on your own held-out examples.
FP32 and FP16 execution need no quantization calibration table. Packed
projections, folded affine weights and positional caches are regenerated from
the current model. `execution.calibration` reports `none`. No quantized
precision is enabled by these commands.

## Choose an execution path

| Option | Behavior |
| --- | --- |
| `device="auto"` | Uses a visible Ascend device when available, otherwise CPU. An explicit unavailable device raises an error. |
| `precision="auto"` | FP32 on CPU and FP16 on NPU. Explicit choices include `float32`, `float16` and `bfloat16`, subject to backend support. |
| `profile="eager"` | Retains separate projections and unmodified normalization layers. Useful for implementation checks. |
| `profile="packed"` | Joins compatible QKV projections, folds inference BatchNorm where applicable and caches position projections within a budget. |
| `profile="graph"` | Requires an Ascend graph backend. Checks captured outputs against warmup and replays matching shapes. Decoder graphs apply to blocked transducers. CTC and Canary still run their heads outside the encoder graph. |
| `profile="auto"` | Selects an eligible graph or packed execution. Check `execution.profile`, `reason`, `rejected` and stage counters. An execution error propagates to the caller. |
| `frontend="stft"` | Use the CPU FP32 feature pipeline. This is the default and supports incremental features on compatible Nemotron exports. |
| `frontend="dft"` | Compute a real FP32 DFT and the export's own Mel bank on the target. Offline only. Requires FP32 matmul without HF32 or autocast, FFT length up to 4096 and per-feature or disabled normalization. |
| `fuse_norm=True` | Use `torch_npu.npu_add_layer_norm` for the FP16 residual branches. A scaled first block keeps its residual in FP32 and runs unfused. |
| `fusion_attention=True` | Use `torch_npu.npu_fusion_attention` with the model's relative scores and a separate visibility mask. The query tile bounds temporary score storage. |

The two encoder fusions are independent, opt-in FP16 NPU paths. They require
an optimized encoder and compatible torch-npu operators. Use `--fuse-norm`
and `--fusion-attention` separately to check each change against your own
reference transcripts and timestamps. Rounding can affect greedy decisions.
The counters `npu_add_layer_norm` and `npu_fusion_attention_layers` count
residual calls and attention layers respectively. A tiled layer can issue
multiple attention calls. Neither switch requires a custom kernel build.

Static shapes are scoped to one owner and dtype. `frame_bucket` controls
encoder-frame rounding and `max_graphs` bounds the number of live capture
slots, including decoder slots. A new width or length can incur a cold capture.
Track `encoder_captures`, `decoder_captures`, `graph_evictions` and the
ratio of valid to physical frames before changing the limits. Long recordings
use tiled relative attention. Its arithmetic cost still grows quadratically with
the total number of frames for full-context Parakeet. Avoid batches that mix
very short clips with hours of audio. Parakeet and Canary both expose
`transcribe_long` with family-specific stitching and stop reasons.

### Long Parakeet recordings

```bash
ascendvox parakeet transcribe "$MODEL" meeting.wav --window-seconds 60 \
  --overlap-seconds 4 --batch-size 4 --tokens
```

```python
import os
import ascendvox as av

with av.open_nemo(os.environ["MODEL"], max_batch=4) as model:
    result = model.transcribe_long("meeting.wav", max_seconds=60,
                                   overlap_seconds=4, batch_size=4)
    print(result.text, result.complete, result.needs_review)
    for window in result.segments:
        if window.needs_review:
            print(window.start_sample / result.sample_rate, window.join, window.stop)
```

The reader decodes a local file progressively, groups up to `batch_size`
windows and keeps segment hypotheses in memory. The default window is
30 seconds. Hard cuts reuse two seconds or one quarter of a window,
whichever is smaller. Overlap must be between zero and one quarter of
the window. Quiet cuts need no overlap. The joiner looks for matching
pairs of token IDs on the original PCM clock, then renders the combined
trace once. `token_samples` gives positions on that clock. `segments`
retains the local hypotheses and the kept slices `[first_token:stop_token]`.

Check `needs_review` even for a complete recording. An ambiguous cut
falls back to the overlap midpoint. An empty hypothesis or an unaligned
hard cut also needs review. All-zero windows skip inference. Bounded
context can change words even when a join succeeds.

### Optional Ascend C build on 910B3

From a verified source checkout, source the CANN development environment
containing `bisheng`. Choose two fresh directories outside the checkout.
The staged kit includes reviewed Ascend C source. The Python wheel can
use an existing trusted build without invoking a compiler.

```bash
python -BS deployment/nvidia_speech/package.py --output "$KIT"
cd "$KIT"
sha256sum -c --quiet SHA256SUMS
KERNEL_ID=$(python -BS -m kernels.temporal --output "$KERNELS")
python -B -m ascendvox parakeet transcribe "$MODEL" en.wav de.wav \
  --device npu:0 --precision float16 --profile graph --pack-gates \
  --kernel-dir "$KERNELS" --expected-kernel-id "$KERNEL_ID" --tokens
```

Keep the build directory under your own control. A digest detects changes
but does not authenticate a third-party shared object. The loader checks the
manifest, source pins, binary digests and device before loading native code.
It never discovers executables alongside a checkpoint. Pass `kernel_dir`
and `expected_kernel_id` to Python for the same behavior. Omit both to use
the PyTorch operators.

The FP16 kernels handle compatible symmetric depthwise convolution with
SiLU, joint frame lookup and greedy transducer decisions. A causal checkpoint
with LayerNorm, nine taps and 128-aligned width can use `ascendc_causal9`.
The causal kernel keeps eight GLU input frames per layer and produces
pre-normalization output. Check `ascendc_depthwise_silu`,
`ascendc_gather_joint` and `ascendc_decision` for observed use.
`pack_gates=True` merges predictor affine transforms for
TDT and RNNT. Leave it off for CTC and Canary. `replay_interval=1` reuses
immutable inputs within a decoding call and can skip impossible completion
checks. Values up to 8 group progress checks at the cost of possible idle
steps. The default 0 retains checks after each graph block. Nonzero values
require an explicit transducer graph profile.

`fuse_gates=True` additionally combines LSTM activations with a masked state
update for unprojected FP16 predictors of width 16 to 32768 in steps of 16.
It requires packed gates and a local kernel build. Inspect `ascendc_lstm_gate`
and compare the resulting transcripts and time labels on held-out data.
Small state differences can accumulate. Leave both gate options off for CTC.

`fuse_input=True` (`--fuse-input`) combines a greedy decision with retrieving
the selected embedding and the previous hidden state for the first predictor
layer. It requires `pack_gates`, a trusted native build and an FP16 embedding
width divisible by 16 up to 16384. The `ascendc_decision_input` counter
replaces `ascendc_decision` for this path. This option is independent of
`fuse_gates`. Rebuild the native operators after updating their sources.

For a resident v3 transducer, this example uses the complete offline order.
Choose a physical width that fits the available memory. Recheck when the
length distribution, precision, input domain or model changes.

```bash
ascendvox parakeet transcribe "$MODEL" "$AUDIO"/*.wav \
  --device npu:0 --precision float16 --profile graph --frontend dft \
  --kernel-dir "$KERNELS" --expected-kernel-id "$KERNEL_ID" \
  --pack-gates --fuse-gates --replay-interval 1 \
  --batch-size 16 --frame-bucket 32 --max-graphs 8 --order throughput
```

The SDK returns the same recording order even if the physical batches change.
For the measured inputs, the first order includes graph creation. Keep the
engine open to reuse the compiled shapes. Report cold and warm orders separately.

On a 910B3 with room for twelve graph slots, also benchmark this configuration
on your own recordings. The 173-clip v3 development order used 14.67 GB of
peak reserved accelerator memory. Other lengths, models and widths can use more.

```bash
ascendvox parakeet transcribe "$MODEL" "$AUDIO"/*.wav \
  --device npu:0 --precision float16 --profile graph --frontend dft \
  --kernel-dir "$KERNELS" --expected-kernel-id "$KERNEL_ID" \
  --pack-gates --fuse-gates --replay-interval 1 --fuse-norm --fusion-attention \
  --batch-size 32 --frame-bucket 8 --max-graphs 12 --order balanced
```

The CLI invocation includes startup. Use an open SDK engine for repeated
orders. Recheck timing labels separately even when every word matches.

For a high precision TDT regression run, use FP32 with HF32 disabled for
both convolution and matrix multiplication. This path needs more memory.
It uses the PyTorch graph backend without loading the FP16 native kernels.
In one 190-recording comparison on a 910B3, peak
reserved memory reached 32.50 GB, versus 17.59 GB for the FP16 run.

```python
import os
import torch
import torch_npu
import ascendvox as av

# Set the precision policy once in a dedicated inference process.
torch.npu.matmul.allow_hf32 = False
torch.npu.conv.allow_hf32 = False
with av.open_nemo(os.environ["MODEL"], device="npu:0", precision="float32",
                  profile="graph", frontend="dft", frame_bucket=8,
                  max_graphs=12, pack_gates=True, replay_interval=1) as model:
    rows = model.transcribe(["en.wav", "de.wav"], batch_size=32,
                            order="balanced", return_hypotheses=True)
    print([row.text for row in rows])
```

### Tune on a private calibration set

Use recordings disjoint from those used to report accuracy or speed. Keep
the device idle during selection. This search optimizes steady-state offline
transcription at a chosen precision. It does not establish a
streaming service limit.

```bash
ascendvox parakeet tune "$MODEL" calibration/*.wav --batch-size 4 --device npu:0 \
  --order auto --repeats 5 --output "$PLAN"
ascendvox parakeet transcribe "$MODEL" held-out.wav --tuning "$PLAN"
```

The first packed run at the requested precision supplies a reference for
the search. With `--order auto`, batch size is an upper limit. The tuner first
measures a fixed set of policies at that width, then tries smaller batches,
compact graph scheduling and compatible operator fusions. On Ascend it also
tests eight-frame buckets for Parakeet and Nemotron with up to twelve graph
slots. For a partial last batch that fits this budget it compares compact
and balanced grouping at the same width. Use a representative mix of lengths
and an order larger than one full batch to exercise both. The default `fifo`,
`duration` and `throughput` modes keep the requested width and order policy.
Use at least one full batch of representative audio. A candidate is eligible
only when every run returns identical
texts, token IDs, frames, durations and stop reasons. The fastest median
among eligible warm trials wins. The search includes one cold call per
candidate, outside the median. Each policy has fresh execution state and
graph ownership. Candidates reuse a verified CPU weight snapshot within
one search. The tuner checks tensor identities and versions after each
trial, then verifies the source on disk again. It reads the calibration
waveforms once, so the timed region excludes disk I/O.
This equivalence check complements a separate NeMo quality comparison.

For Parakeet text applications, `--frame-tolerance 1` (Python
`frame_tolerance=1`) allows at most one encoder frame of deviation per
timestamp or duration from the packed reference. On v3 this is 80 ms.
Text, IDs and stop reasons must still match, and repeats must agree
exactly with the candidate's own first output. Keep the default zero for
alignment work. The bound applies to the calibration recordings only.

Use `av.tune_nemo(path, recordings, device="npu:0", batch_size=4)` to
obtain a plan in memory and `av.open_nemo(path, tuning=plan)` to load it.
Keep the plan private. It contains aggregate digests, timing, environment and
execution counters. It carries no audio, paths, texts, token sequences or
executable code. Changing the model, Python stack, worker threads or device
can require a new run. Tuning with `--kernel-dir` adds eligible native
policies. Supply that trusted directory again only if `needs_kernel` is true.
The CLI also prints the selected width, order and plan ID. Version 4 plans
record the timing tolerance and separate fingerprints for the reference
and the winning output. Regenerate older plans. Check the result on separate
recordings using the `tools/parakeet_bench.py run --tuning` workflow.

## Streaming and translation

```python
import os
import wave
import ascendvox as av

with av.open_model("nemotron", os.environ["STREAM_MODEL"], device="npu:0") as m:
    print(m.network.encoder.context, m.frame_seconds)
    with wave.open("en.wav", "rb") as wav, m.open_stream() as session:
        assert wav.getparams()[:3] == (1, 2, m.sample_rate)
        size, regular = session.packet_sizes or (m.sample_rate // 10,) * 2
        while data := wav.readframes(size):
            update = session.push(data)
            print(update.samples, update.text)
            size = regular
        print(session.finish().text)
```

Each `push` accepts mono PCM16LE bytes or a floating-point vector.
`session.packet_sizes` suggests the first and regular packet lengths
in mono samples. The Python HTTP client reads this optional field from
the response that opens the stream. Older servers may omit the hint.
In that case choose a supported packet size for both, such as 80 ms.
Packet lengths can change during a stream. Send the actual remaining
samples at the end. Avoid waiting for extra audio just to fill a packet.

For a 512-point centered FFT, 160-sample hop and 8× subsampling at
16 kHz, the default hint is 256 samples followed by 1280 samples per
call. With `coalesce_stream=True`, the hint groups a full encoder chunk
when it fits the two-second transport limit. A right context of one gives
1536 and 2560 samples. Use `m.stream_packet_sizes(full_chunk=False)`
for a regular cadence of one encoder frame instead. The SDK derives
the grid from the loaded export and the active attention context.

`text` is the complete committed prefix. Append only `new_ids` and
`new_frames` to build a token trace. Call `finish()` once or pass
`final=True` with the last chunk. The final call flushes analysis and
stride tails. Use `close()` to cancel. With multiple streams, call
`m.stream_step([(session_a, chunk_a, False), (session_b, chunk_b, True)])`
to batch ready chunks. Never submit the same stream twice in a batch.
Each session retains its own feature history, convolution tails, attention
keys and values and predictor state. Chunk size is `right + 1` encoder
frames. Shorter client packets need not yield text immediately. An endpoint
or VAD policy belongs to the application.

For small packets try `coalesce_stream=True` when opening a Nemotron engine,
or `ascendvox nemotron serve "$STREAM_MODEL" --coalesce-stream`. The session
acknowledges each packet and holds a private copy of samples until a complete
encoder chunk can be produced. It always processes the final packet and
flushes early if the buffer reaches its limit. Each session can hold up to
65,536 samples this way. Compare `deferred_packets`, `frontend_calls`,
`new_mel_frames` and `new_encoder_frames` with the original path.

`batch_subsample=True` or `--batch-subsample` also batches compatible
causal convolution calls. Streams keep separate tails. Rows must match
in length and stride phase, so a short final packet can run separately.
Check `subsample_rows` versus `subsample_batches`, then compare token
IDs, timestamps and error rates. FP16 results can vary with batch width.

To move graph capture ahead of the first live packet, reserve the complete
set of stream widths and run the warm-up before the server accepts traffic.

```bash
ascendvox nemotron serve "$STREAM_MODEL" --device npu:0 --precision float16 \
  --profile graph --batch-size 8 --max-graphs 24 --coalesce-stream \
  --warm-streams --replay-interval 1 --block-size 9 --tail-block-size 2
```

For each width from one to the batch limit the warm-up primes an encoder
graph and a decoder graph, plus a shorter decoder graph when a tail block is
configured. Reserve two graph slots per width, or three with a tail block.
The temporary streams are discarded before serving. Warm-up adds startup
time and reserved memory. `--block-size` controls the RNN-T decoder replay
length. `--tail-block-size` applies only to live streams. Select block sizes
on real packet traces, then check final timing and text against the same
model and context.

Global-context Parakeet uses complete recordings. Sending isolated pieces
to `transcribe` changes the context and cannot provide native Nemotron
semantics.

```python
import os
import ascendvox as av

with av.open_model("canary", os.environ["CANARY_MODEL"], device="npu:0") as m:
    print(m.transcribe(["en.wav"], source_lang="en", target_lang="en", pnc=True))
    print(m.transcribe(["en.wav"], source_lang="en", target_lang="de", pnc=True))
```

Use codes supported by that export. When passing lists of prompt settings,
supply one value per input in the original order.

## Local HTTP

```bash
ascendvox parakeet serve "$MODEL" --device npu:0 --batch-size 8 --port 8000
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=parakeet -F file=@en.wav -F response_format=verbose_json
```

The three `serve` commands accept `--freeze-startup` in a dedicated CLI
process. After loading and any requested warm-up, this runs a full Python
collection and excludes existing objects from cyclic scans while serving.
Collection for new objects stays enabled. The option requires the main
thread, enabled cyclic GC and an empty frozen generation. Some interpreters
start with frozen objects and will reject it. Omit the flag on those hosts.
It affects the whole process and is never enabled by the SDK. Measure
startup time, resident memory and request latency on your worker.

The transcription route accepts `audio/wav` or a multipart `file`. For
multipart, `model` may be the family or exact model ID. `response_format`
accepts `json`, `text` or `verbose_json`. Greedy decoding requires a zero
`temperature` if supplied. Use `language` for a prompt-aware model.
For Canary use `source_lang`, `target_lang` and `pnc=true|false`.
Unknown fields are rejected. This implements a subset of common transcription
clients. It does not resample recordings or fetch files from URLs.

To avoid capturing new Parakeet graphs during a request, warm the entire
range of permitted lengths and batch widths before opening the listener.
Here is a 30-second service with a maximum batch size of four.

```bash
ascendvox parakeet serve "$MODEL" --device npu:0 --precision float16 \
  --profile graph --frontend dft --batch-size 4 --recording-seconds 30 \
  --frame-bucket 128 --max-graphs 24 --warm-recordings --port 8000
```

The Python equivalent is `model.warm_recordings(batch_size=4, recording_seconds=30)`
on a newly opened Parakeet graph session. With 16 kHz input, a 160-sample hop,
no extra Mel padding and 8× subsampling, three lengths (128, 256 and 384
encoder frames) cover all recordings up to 30 seconds. Four widths need
12 encoder slots. A TDT or RNNT head needs 12 additional decoder slots.
CTC needs only the encoder slots. The planner reads the export's actual
dimensions and rejects insufficient graph capacity before running synthetic
silence. Startup time and reserved memory increase. The CLI writes warmup
time, shapes and counts to stderr. Keep this instance dedicated to the
advertised limits. A request outside that range through a separate SDK
caller can cause eviction.

With a Parakeet graph session, `--group-shapes` serves the oldest queued
recording with other requests in the same encoder length bucket. This
keeps the same wait budget and admission limits. It saves padding when
the queue mixes durations, but small batches may reduce capacity. Model
precision and physical batch width can still affect token decisions.

Add `--fixed-width` to `--group-shapes` to fill short batches with
one-hop synthetic silence. Only real requests receive results. A warm
TDT server with `--batch-size 4 --frame-bucket 192 --recording-seconds 30`
and a standard v3 export then needs four slots, two for each recording
length. Pass `fixed_width=True` to `warm_recordings` and enable the same
dispatch policy when using Python. This reduces graph storage and can
increase latency. `padding_rows` and `padding_frames` count extra rows
and encoder-frame capacity used by silence. Check repeatability with
the intended model and traffic before relying on stable decisions.

Run `ascendvox nemotron serve "$STREAM_MODEL" ...` for native PCM sessions.

| Request | Body and headers | Response |
| --- | --- | --- |
| `POST /v1/audio/streams` | Empty body, optional `X-Language` | HTTP 201, opaque `id`, sample rate and offset 0 |
| `POST /v1/audio/streams/{id}` | `application/octet-stream`, up to 2 seconds of complete PCM16LE samples. Set `X-Sample-Offset` to the preceding response offset and `X-Final` to 0 or 1. | Full text, new IDs, frame indices, next sample offset and final flag |
| `DELETE /v1/audio/streams/{id}` | Empty body | Cancels the session |

The server binds to IPv4 loopback. Use local non-browser clients with a
`Content-Length`, a loopback Host header and no Origin. It omits raw requests,
session IDs and audio from logs. It has no authentication or TLS. Do not
expose it directly to an untrusted network. Keep session IDs private.

Use `client.open_stream(keep_alive=True)` to reuse one socket for sequential
packets. The local HTTP/1.1 server accepts an explicit `Connection: keep-alive`
for successful open and nonterminal PCM requests. It closes the connection on
finalization, cancellation or error. Each live connection consumes a slot,
including while it waits for another packet. The socket I/O timeout (10 s by
default) is independent of the stream idle deadline. For applications with
long pauses use the default one-request connections. After a transport error
discard the session. The SDK never resends a potentially committed packet.

One worker owns the model. Connections, queued requests, batch width,
session count, audio duration and idle time are independently bounded.
Use `--help` for limits. Defaults include a 3 ms coalescing window, 30 s
inference deadline, 30 s recording cap, 64 queued jobs, 64 streams and 60 s
idle expiry. The deadline starts on admission, after upload and validation.
Only one chunk per session can be in flight. A conflicting offset or pending
chunk returns 409. Full queues return 429, missing sessions return 404.
After an inference failure or timeout, discard the session and start a new
one. An abandoned device job can finish internally before its buffers are
released. Health reports admission and batch counters without transcripts.

## Validate before deployment

Check the [model revisions and terms](../licenses/NVIDIA-Speech-NOTICE.md)
and the [scope of the CPU comparisons](evidence.md). Keep source and calibration recordings disjoint from test
recordings. Measure the target arrival pattern, first nonempty response,
final latency, failure and timeout counts, memory, sustained throughput and
WER/CER at the intended precision. A fast batch benchmark cannot establish
maximum stable live concurrency or cost per hour without those measurements.

For an independent runtime test start at the verified checkout root. This
example stages only Nemotron. Omit `--models` for the combined NVIDIA kit.
Use a fresh staging directory and an interpreter with that model's dependencies.

```bash
STAGE="$(mktemp -d)"
python -B -S deployment/nvidia_speech/package.py --models nemotron --output "$STAGE/app"
(cd "$STAGE/app" && sha256sum -c SHA256SUMS --quiet)
python -B tools/check_models.py nemotron --stage "$STAGE"
```
