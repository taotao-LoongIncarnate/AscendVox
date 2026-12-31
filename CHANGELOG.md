# Changes

## Unreleased

* Bump the Whisper source component to 0.1.0.dev4 for vector decoder load diagnostics. The core and numerical kernels are unchanged.

* Check the [Whisper DHI loader and compiler](docs/profiles.md#check-whisper-native-libraries) against the selected ARM64 host. Guard local selections and require explicit consent for an eligible full-graph fallback. Keep dev2 media unchanged.
* Report live tuning misses separately from inference failures. [Stage the NeMo launchers](docs/profiles.md#build-the-speech-kernels) outside the standard library module name `profile`.

## 0.1.0.dev2 · Ascend deployment profiles

* Download [per-model deployments](docs/profiles.md) for eight Whisper checkpoints, CosyVoice 2, Parakeet, Nemotron Speech and Canary. Use a separate environment for each runtime.

* Finalize Canary text at the end of a single-recording transcription or translation.
  Strings and hypotheses now match NeMo's single-recording boundary handling.
  Raw tokenizer pieces, internal spacing, multi-recording batches and streaming
  updates keep their original semantics. FastConformer and its three providers
  advance together to component revision 0.1.0.dev8.


* Keep the five independent model wheels. Add a directly installable release directory with a versioned core, five providers, FastConformer and transducer. [Package compatibility](docs/components.md) describes the resolver constraints, combined builds and hash-locked CPU and Ascend profiles.
* Separate JSON output from native diagnostics in the installed CLI and `python -m ascendvox`. CosyVoice synthesis stdout can be passed directly to `json.loads`. Retain Python API behavior.
* Compare the full stored Whisper CPU system to an independent double-precision QR reference and check its symmetry. The existing output tolerances and inference kernels are unchanged.
* Add the [five real examples](docs/start.md), [offline documentation](docs/site/README.md), [stream replay](docs/demo.md), and [ARM64 installation checks](docs/installation.md). Verify public assets and prepare both pinned CPython inputs for the native voice kit.
* Gate releases with scoped and complete build matrices, installed-package tests and rollback checks. Recheck [Canary placement](docs/validation.md#canary) separately from functional acceptance. No upstream speed or quality comparison is implied.

## 0.1.0.dev1 · five-model development preview

* Choose Whisper, CosyVoice 2, Parakeet, Nemotron Speech or Canary
  through one Python API and CLI. Build one family, a selected bundle
  or separately versioned components. The default still includes only
  Whisper and CosyVoice 2.
* Publish [matched 910B3 checks](docs/ascend-910b3.md) and the Canary
  bundle caveat. Existing Large-v3 service numbers remain historical.
* License original AscendVox code under [MIT](LICENSE). Model assets
  remain separate. Retain the [third-party notices](NOTICE.md).
* Upgrading from the Whisper-only repository? See the
  [migration note](docs/quickstart.md#upgrade-from-the-whisper-only-repository)
  before reusing any deployment directory.

* Preserve per-folder languages for long Whisper orders and reuse verified
  CT2 registrations that supply their own tokenizer. Keep each stream bound
  to one listener when assigning new requests.

* Add an eight-slot `playback` preset for complete sentences in the
  [CosyVoice 2 launcher](deployment/cosyvoice2/OPERATIONS.md). Check refund
  names and currency units independently from amounts.

* Accept [Parakeet 1.1B exports](docs/nvidia-speech.md) with local attention,
  a shared global token or a saved greedy decoder. Keep the unified offline
  encoder separate from Nemotron streaming state.

* [Balance recording batches](docs/nvidia-speech.md) under an explicit graph
  profile and adapt the first packet to a Nemotron stream. Clients also
  accept an older service that provides no packet-size hint.

* [Test release isolation](docs/python-builds.md#verify-a-release) with a
  real failed sibling in a sparse checkout. Recheck the retained jobs
  after copying them to another directory.

* Connect a Python speech client to CosyVoice 2 using the optional
  [local Node.js adapter](docs/cosyvoice2-speech.md). Keep this client
  separate from the inference package and use only a local service token.

* Compare and [export selected takes](docs/cosyvoice2-audition.md) offline.
  Changing the results folder clears the previous order, including when
  verification fails. The mobile player can schedule short blocks early
  with an opt-in playback margin.

* [Transcribe long Parakeet recordings](docs/nvidia-speech.md) with
  bounded windows on the original sample clock. Matching recording
  shapes and batching Nemotron streams by stride phase are opt-in.

* [Prewarm Parakeet recording graphs and reuse a Nemotron stream connection](docs/nvidia-speech.md).
  The streaming engine can hold short packets until the next complete
  encoder input. The FastConformer library owns two optional FP16
  Ascend bindings for residual normalization and relative attention.

* Load reviewed G.711 prompts once for [phone menus](docs/cosyvoice2-gateway.md).
  Each call keeps its own packet clock and cancellation signal. Test
  interruptions and playback limits in the [mobile example](docs/cosyvoice2-mobile.md).

* [Run release jobs independently](docs/python-builds.md#keep-release-jobs-independent).
  A broken provider fails the jobs that request it. Other jobs retain
  their own verified archives and reports. Verify a single retained job
  against the selected sources using only the Python standard library.

* Attach to the [Whisper batch API](docs/whisper-orders.md) from the
  Whisper component or a joint build. Submit complete recordings with
  bounded concurrency and preserve the order of replies. The standalone
  tools also support resumable batches, calibration and tuning.

* Choose [Parakeet, Nemotron Speech or Canary](docs/nvidia-speech.md)
  independently or alongside Whisper and CosyVoice 2. The default source
  selection remains Whisper and CosyVoice 2. Each installed provider
  advertises its supported tasks through the same SDK and CLI.
* Share FastConformer and transducer implementations through versioned
  libraries with distinct file ownership. Canary has no dependency on
  the transducer package. The installed file check now verifies library
  dependencies and unexpected source files.
* Use [independent, joint or exhaustive build checks](docs/python-builds.md#verify-a-release)
  for offline validation. Large bundle version labels use a stable digest.
  Build a fresh environment for this core and matching component releases.
* Use the [NVIDIA task and HTTP clients](docs/nvidia-speech.md#use-the-common-ascendvox-entry-points)
  with a pinned model identity. Common tasks return `Transcript`, including
  the native hypothesis under `segments[0]`. A new compact order groups
  recordings by measured shapes. The optional causal convolution and fused
  predictor require a matching local operator build.
* Match playback levels across an [offline voice menu](docs/cosyvoice2-listening.md)
  and forward incremental G.711 audio to a [phone gateway](docs/cosyvoice2-gateway.md).
  Test local Opus or PCM playback under bandwidth limits with the
  [mobile player](docs/cosyvoice2-mobile.md). The synthesis component now
  starts distinct scripts first when offline workers share speech tokens.
  The Node.js example handles frame boundaries, pacing and interruptions.

## 0.1.0.dev0 · development preview

### For users

* [Build a single model, combine a set or install individual components](docs/python-builds.md).
  The same Python API and CLI discover the selected providers. Verify installed
  files with `ascendvox doctor --files`. Run a model's tests directly against
  its installed runtime with `tools/check_models.py FAMILY --installed`.
* Check [text readings](docs/sdk.md#preview-a-reading) with `ascendvox preview`
  or `av.preview_text`. The SDK, service and standalone client share
  opt-in English reading rules for Ghana and Nigeria. Choose task-specific
  CLI options with `--family`.
* CosyVoice 2 component 0.1.0.dev1 and [HTTP client 0.15.0](docs/cosyvoice2-client.md)
  can preview the server's actual input and submit multiple orders to a
  running service. Older [voice packs](docs/cosyvoice2-voices.md) may require
  a rebuild from the original authorized recordings after reading changes.
* Restore [offline kit upgrades](docs/cosyvoice2-release.md) from verified
  local tarballs and write each reconstruction to a new file.

* Use [task endpoints](docs/sdk.md) to translate multilingual Whisper
  speech into English, register or restore local inputs, reuse a resident
  owner and choose exact streaming behavior. Start native workers with
  `ascendvox batch` and `ascendvox serve`.
* Use [`av.open_client`](docs/sdk.md#call-an-existing-service) for a running
  service from the corresponding model package. Whisper supports complete utterances pinned
  to a registered model and the existing short-session protocol. CosyVoice
  2 retains its existing audio, telephony and duplex clients.
* Write offline CosyVoice 2 orders in the [local setup page](deployment/cosyvoice2/START.html).
  Sample them during [tuning](docs/cosyvoice2-tuning.md) and review results
  and per-item failures in the listening page. Remeasure old tuning plans
  because v10 records the offline pipeline selection.
* Discover Whisper and CosyVoice 2, inspect local weights and run a single
  recording or synthesis request with [one SDK](README.md).
  Each family keeps its own dependencies and native deployment options.
* Read the model ID and actual execution profile in the output. Require the
  expected identity when reopening a checkpoint. Review the
  [checkpoint matrix](docs/compatibility.md) for verification limits.
* Keep existing Whisper registration, batch, streaming, subtitle, HTTP,
  fixed-model and accelerated execution paths. Use the independent
  CosyVoice 2 synthesis, voice conversion, duplex, batch and HTTP clients.
* Assemble a wheel from audited source inventories and build a
  [model-specific CPU image](deployment/cpu/README.md) offline.

### For integrators

* [Compare recognition and translation](docs/compare-speech.md) by
  language and direction. Match responses by request ID and distinguish
  the first scheduled play from repeated attempts.
* Separate user tasks and input modes from legacy backend operation names.
  Preserve model-specific adapters, operators, schedulers and cache owners.
* Share the scheduler lifecycle and expose both telephone input and output
  codecs at the existing module path. Verify common package destinations
  by source and digest.
* Check the source, reconstructed runtime, standalone clients and Python
  distributions independently. See [build steps](docs/rebuild.md) and
  [evidence boundaries](docs/evidence.md).

The development preview has no general hardware capacity or quality guarantee.
The earlier [Whisper release](https://github.com/taotao-LoongIncarnate/AscendVox/tree/ddcee51df2f29c488bbcd78bb28e89a26d46d76a)
remains the source of the [published benchmarks](docs/benchmarks.md).
