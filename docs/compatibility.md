# Checkpoint and execution support

For exact wheel versions, dependencies and supported stack combinations see the [package matrix](components.md). For a reviewed checkpoint and full inference example use [first inference](start.md).

The family name selects an implementation. A checkpoint, its configuration
and its preprocessing files identify what will actually run. Use a new owner
when changing any of them. Start with a local CPU result, then test the
target accelerator with the same inputs.

| Family and input | Preflight and import | Local execution | Ascend execution | Evidence in this candidate |
| --- | --- | --- | --- | --- |
| Whisper, pinned Tiny.en CT2 | Validate CT2, tokenizer and canonical registration | Eager, file and Python API | Select using verified geometry and runtime | One English synthetic recording on CPU |
| Whisper, Hugging Face multilingual Tiny | Safetensors export with local metadata | Eager FP32 on CPU | Requires a new device check | English input, switch between two resident checkpoints, reject crossed IDs |
| Whisper, other local exports and fine-tunes | [Format requirements](whisper-import.md) and [per-checkpoint scope](whisper-compatibility.md) | Eager for accepted architectures | Direct and optimized profiles have additional shape, precision, operator and calibration conditions | Format and regression tests vary by checkpoint |
| Whisper, fixed Large-v3 and NaijaVox | Pinned hashes and native release assets | Use the registration route for a CPU baseline | Retains fixed execution, short-utterance and fast offline paths where supported | [Historical measurements](benchmarks.md) apply to their original build only |
| CosyVoice 2, pinned 0.5B | Verify all snapshot files separately, analyze components and retain model ID | FP32 synthesis with an authorized prompt | Eager, fused and graph candidates with model-specific tuning | Real 24 kHz synthesis on CPU |
| CosyVoice 2, matching fine-tunes | [Component validation](cosyvoice2-import.md), tokenizer and frontend pins | Verify and synthesize per checkpoint | Re-evaluate solver, kernel, quantization and graph coverage | No blanket compatibility or quality claim for derived weights |
| Parakeet TDT 0.6B v3 | Local Transformers export, checked shapes, tokenizer and configuration | Offline recognition, full hypotheses and batches | FastConformer, packed predictor, optional graph and Ascend C paths | One synthetic English utterance and a duplicate batch on CPU |
| Nemotron Speech Streaming EN 0.6B | Local Transformers export with causal encoder and context settings | Complete recording, batch, native chunked PCM | Recheck streaming state, right context, graph coverage and flush on target | All 28 CPU stream updates matched the independent implementation |
| Canary 180M Flash | NeMo archive with aggregate vocabulary and language prompts | Recognition and translation, explicit directions | Verify encoder and decoder independently | English recognition and English-to-Spanish speech translation on CPU |

For other [NVIDIA speech checkpoints](nvidia-speech.md), run
`ascendvox inspect FAMILY PATH --analyze` and a task-specific validation.
The output language, prompt format and supported decoder heads depend on
the exported model. See [checkpoint notices](../licenses/NVIDIA-Speech-NOTICE.md).

## Device coverage

See the [matched 910B3 runs](ascend-910b3.md) for Tiny.en, Large-v3 Turbo,
CosyVoice 2 0.5B, Parakeet TDT 0.6B v3, Nemotron Speech Streaming EN 0.6B
and Canary 180M Flash. The package, workload and device matter. In particular,
use the independent Canary package for performance evaluation while the
combined package is under review.

## Read the report

1. `ascendvox models` lists code installed for each family and missing Python packages.
   A reserved adapter without an implementation is absent from the list.
2. `ascendvox doctor FAMILY` checks module discovery without starting a device.
   Add `--probe` to import those packages and check CPU libraries in an
   isolated process. It checks basic matrix and audio operations and reports
   versions. Only the CPU worker hides the optional NPU backend so that an
   unconfigured driver cannot be mistaken for a broken CPU installation.
   Exit code 1 indicates missing packages or a failed probe. Install
   the matching extra or use the family kit. Neither test certifies a device.
   On a host with the matching Ascend stack and one visible device,
   `ascendvox doctor FAMILY --npu` explicitly runs and synchronizes a 32×32
   FP16 matrix multiplication in a worker. It checks device placement, dtype,
   shape and every returned value. `device_verified` refers only to this
   arithmetic probe. A model still needs its own operator, inference and
   performance checks. Without `--npu` the diagnostic never starts this worker.
3. `ascendvox inspect FAMILY PATH` reports its verification level. A Whisper
   `structure_only` result never certifies tensor values. Open a verified
   registration to check canonical tensor bytes and metadata. For CosyVoice 2
   use `--analyze` for additional component checks. The pinned snapshot
   downloader also has its own `verify` command.
4. The one-shot APIs report the actual owner, device, precision, profile and
   reason. A requested profile that cannot run fails. Automatic selection can
   choose a compatible path on the same weights. Inspect per-stage counters,
   including eager tails, before measuring an optimized path.

## Import your own weights

Use the [unified SDK](sdk.md#prepare-weights) to inspect local inputs.
The `validation` field distinguishes a structural probe from a verified
registration, inventory check or strict component reload. Check
`weights_verified` and `device_verified` separately.

**Whisper.** Supported variants include single and sharded safetensors, specific
PyTorch ZIP exports, CT2, GGML, MLX and selected quantized layouts. The
[import guide](whisper-import.md) documents conversion, size limits, paired
metadata and tokenizer checks. Conversion can change precision. Compare
decoded text and word timing against your original runtime. Use
`ascendvox whisper register --help` to review options. A registration ID
identifies the canonical result, distinct from a digest of one input file.

**CosyVoice 2.** Supply the corresponding configuration, LLM, Flow, HiFT,
tokenizer and acoustic frontends. Follow the [local import guide](cosyvoice2-import.md).
Use [GGUF](cosyvoice2-gguf.md), [MLX](cosyvoice2-mlx.md) or
[weight-only conversion](cosyvoice2-dequant.md) only where the mapping is supported.
A converted tensor layout does not imply native low-bit execution.

**Voice references.** Use a recording, transcript and voice registry only for
the authorized purpose. Do not share a resident engine or voice cache across
untrusted tenants. Load an isolated voice registry for each authorization
scope. Treat cached prompt features and voice packs as sensitive. Rebuild
them for the new owner if the checkpoint or frontend changes.

## Choose the interface

| Workload | Whisper | CosyVoice 2 |
| --- | --- | --- |
| One item | [Transcription](first-transcript.md) | [Synthesis](first-speech.md) |
| Keep an engine open | `av.open_whisper` | `av.open_cosyvoice2` |
| Batch | [Manifest and batch size](whisper-batches.md) | [Order files](cosyvoice2.md) through `ascendvox cosyvoice2 batch` |
| Incremental input | [Session and endpoints](whisper-stream.md) | [Duplex text](cosyvoice2-duplex.md) |
| Service | [Two listeners](deployment.md) serving `/v1/transcribe`, health at `/healthz` | [Synthesis](cosyvoice2-http.md) at `/v1/tts`, health at `/health` |
| Acceptance | [ASR protocol](acceptance.md) | [TTS protocol](cosyvoice2-accept.md) |

An HTTP request can carry a whole recording or a complete sentence. Streaming
audio and incremental input are separate capabilities. For batch synthesis
the order runner schedules single-utterance requests. Keep ASR and TTS
in separate environments when their device stack or dependency versions differ.
