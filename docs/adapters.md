# Adding a speech model

Keep checkpoint loading, tokenization, feature extraction, decoding and device
specializations inside the model family. The common runtime decides which
of the family's declared candidates is compatible with a particular request.
A model may use several tasks, schedules or backing engines.

## Separate user intent from execution

| Layer | Responsibility | Example |
| --- | --- | --- |
| Public entry | Discover available families and optional packages, open an owner | `ascendvox.registry()`, `av.open_model(...)` |
| Task and mode | State the intended result and whether inputs arrive individually, in batches or as a stream | `transcribe/single`, `voice_conversion/stream` |
| Operation | Call a model's existing worker without rewriting its workload | Whisper `offline`, CosyVoice 2 `online` |
| Profile | Choose a verified implementation and report rejected candidates | `eager`, `direct`, `graph` |
| Transport and lifetime | Own the protocol, timeouts, queue, cancellation and drain | A local iterator or an HTTP listener |

The standard-library [contract](../core/contract.py) keeps legacy
`Request` calls valid. A `TaskRequest` binds an explicit task and mode.
[Runtime](../core/runtime.py) checks the route, owner, candidate, and every
required operator before invoking the adapter. A family that exposes
multiple tasks on the same operation can supply `task_for(request, payload)`
to reject incompatible input or infer the task for an older caller.
The adapter may still use a specialized scheduler, a persistent worker or
model-specific graphs. Never take a second model's weights as a fallback.

## Declare SDK endpoints independently of native engines

A [provider](../ascendvox/registry.py) declares immutable routes. Expose a
Python endpoint only when the package implements the corresponding
call. The operation name can be shared by multiple tasks. Task-specific
tokens, source and target language validation, feature geometry and
decoder algorithms stay local to the model. The SDK passes model-loading
options separately from request options.

* `Endpoint(call)` receives a resident owner, input and keyword task.
  Return a complete value for a single or batch call. A batch receives
  the model's own workload. Do not flatten it into repeated calls.
* `Endpoint(call, streaming="native")` must return an iterator with
  `close()`. Declare native only when the model advances state on new
  input. A window decoder takes `windowed`, incremental output from a
  complete input takes `output` and bidirectional submission takes
  `duplex`. The [SDK guide](sdk.md#consume-a-stream) describes selection.
* An optional `validate(task=..., **options)` can reject impossible
  requests before loading. Verify weight-dependent capabilities against
  the actual owner. A resident worker rechecks options on every call.
* Map `workflows` to the model's native CLI commands for `serve` and
  `batch`. The model retains its parser, optimizer, response schema,
  native scheduler and error status. Reserve the top-level command names.
* Map `clients` to factories for independently usable protocols. A factory
  may return a stateless request client or a connection with explicit
  lifetime. Do not open sockets while discovering model capabilities.
  Keep caller dependencies separate from those required to host the model.
* Add a `commands` entry for each supported CLI task. A
  `TaskCommand(arguments, run)` requires a matching single-request endpoint.
  The first function receives `(parser, task)` to register model-specific
  flags. The second receives `(args, catalog)` and returns a JSON-ready result.
  Only the selected family's parser is configured. The common CLI owns
  `--family` and `args.action`. Inspect options with
  `ascendvox transcribe --family whisper --help`. Other decoders may expose
  different precision, time control and language options.
* A synthesis provider can offer `preview_text(text, *, text_language)`
  for local reading checks. Share the actual model frontend and reject
  unsupported language choices. Do not load a voice, contact a service or
  execute a model to preview the reading.

Use a caller-owned `Registry` to test an experimental provider without
changing package discovery. The [conformance probes](../tests/test_execution_contract.py)
exercise a provider that supports a different translation language pair
and an incremental stream, with no shared implementation assumptions.

## Combine operator libraries

Use `shared.combine(local)` to build a fresh [operator catalog](../kernels/__init__.py).
An identical signature with a different source is rejected. Specify an
exact ABI on both `Kernel` and `Need` when strides, cache organization or
tensor packing differ. A missing ABI never matches an explicit one.
An individual `Need` may select a precision different from the model's
overall precision. Mixed-precision kernels still require exact matches.

Set `Candidate.specialization` to a deterministic fingerprint when the
compiled graph depends on additional shape or context policy. Never
include user content. Treat graph identity, live device allocation and
stream state as separate checks. The same graph may accept independent
users only if the executor can keep their states isolated.

For example, the optional [residual normalization and attention
bindings](../kernels/transformer.py) take an explicit backend and keep
no model state. The [FastConformer SDK](../sdk/nvidia_speech.py) checks
the profile, device, dtype, supported shapes and operator availability
before binding them. Its encoder owns the relative positions, visibility,
scaled residual branches and stream caches. Keep those decisions with
the model when reusing an operator.

The FastConformer component owns this module for its three consumers.
Before using it from another architecture, put the shared implementation
in a library both architectures can require, migrate ownership in one
review and exercise mixed installations and upgrades. Each installed
file must have exactly one owner. Keep a reference path and compare
model results as well as individual tensors. Layer counters describe
execution choices. Confirm device work and timing separately.

## Try a minimal adapter

Run this example at the source root with Python 3.11 or 3.12. It demonstrates
dispatch only. The example has no trained weights and is absent from
`ascendvox models`.

```python
from core.contract import Candidate, ModelRef
from core.runtime import Runtime
from kernels import Catalog
from sdk import Client

class Probe:
    family = "probe"
    capabilities = {"predict": ("eager",)}
    routes = {("classify", "single"): "predict", ("detect", "batch"): "predict"}

    def candidates(self, request, payload):
        return (Candidate("eager"),)

    def invoke(self, plan, payload):
        return plan.request.task, len(payload)

client = Client(Runtime(Catalog()).register(Probe()))
ref = ModelRef("probe", "test", "weights", "frontend", "cpu", "fp32")
assert client.run_task(ref, "classify", [0, 1]) == ("classify", 2)
assert client.run_task(ref, "detect", [[0], [1]], mode="batch") == ("detect", 2)
```

The [cross-model tests](../tests/test_unified.py) cover mismatched payloads,
rejected explicit profiles, missing installations and graph separation.
To provide an application-specific loader, explicitly register an
`av.Provider` with a caller-owned `av.Registry`. A provider exposes the family,
its routes, pairs of import and distribution names, and local `open` and
`inspect` functions. If a model needs a different owner for each route,
provide `open_task(source, *, task, mode, **options)` as well. The registry
checks support before calling it. A call without a task always uses `open`.
Checkpoint files cannot register code.

The installed wheel reads each family's route map in its own namespace.
Discovery leaves the host application's import paths untouched. Opening a
legacy engine activates its original absolute imports. Use separate worker
processes if your application already has a conflicting top-level package
such as `models` or `sdk`. The SDK rejects an already loaded conflicting
package before invoking the engine.

## Validate a new family

Use a matched reference, a small test with several recordings and an
independent pressure test. Exercise alternating owners, interleaved
streams, cancelled iterators, an empty final block and real tail widths.
For recognizers and speech translators retain the original references,
time of the last input, first visible text, first committed text and
termination of every attempt. The [comparison tool](compare-speech.md)
joins the results by ID and reports incomplete pairs and repeats.
Check state reuse, timestamps and device execution separately.

## Integrate a built-in implementation

1. Add a verifier and an adapter under `models/<family>/`. Validate geometry,
   dtype, vocabulary or frontend, prompt conventions and complete tensor bounds
   before materialization. Read files with restricted loaders. Never execute
   code declared by checkpoint metadata.
2. Build a `ModelRef` from the verified identity. Include model, weight,
   configuration, tokenizer or frontend, device, precision and calibration
   identity. Each owner must reject a mismatched reference before invocation.
   See the [Whisper adapter](../models/whisper/adapter.py),
   [synthesis adapter](../models/cosyvoice2/adapter.py) and
   [FastConformer adapter](../models/fastconformer/adapter.py). Parakeet
   and Nemotron reuse the [transducer implementation](../models/transducer/decoding.py).
   Nemotron owns its rolling state and Canary owns its prompt and decoder.
   Installing a common library alone never registers a model.
3. Declare supported operations and ordered candidates. Register kernel needs
   by device, precision, layout and physical width. Return a reason for each
   blocked optimization. Treat an explicit profile as a hard requirement.
   Include the task, mode and plan in graph keys. Bind executable caches to
   the actual runtime build, owner and allocation. Never reuse a different
   customer's prompt, KV state or quantization table.
4. Implement the model-specific context manager. Close streams on error,
   bound queues and buffers, apply deadlines to queued work and drain requests
   exactly once. Avoid sharing process-wide device settings across incompatible
   owners. Separate service processes are supported.
5. Export `PROVIDER` in `ascendvox/_<family>.py`. Add a checked source
   inventory and [distribution descriptor](python-builds.md#add-a-family).
   The installed SDK reads provider records generated for that selection.
   The explicit development list in [discovery](../ascendvox/registry.py)
   serves unpackaged source and native kits. A task may be exposed in the SDK
   before a new CLI shortcut exists. Report only implemented capabilities.
   No model switch belongs in `core/`.
6. Verify the standalone model and its independent component first. Check
   co-installation before adding it to the default set.
   Test unsupported shapes, damaged weights, missing optional
   packages, explicit rejection and automatic fallback, incompatible calibration,
   cancellation, queue shutdown and two model identities in one process.
   Add a real checkpoint test and a baseline comparison before publishing
   claims. See [rebuilding](rebuild.md) and [evidence](evidence.md).
