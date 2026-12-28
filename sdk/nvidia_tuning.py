"""Opt-in offline tuning on local recordings, exact by default.

A result carries only fixed option names, identities, counters and timings.
It can neither name an executable nor supply paths to weights or shared objects.
"""
from __future__ import annotations

from contextlib import contextmanager
import gc
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
from statistics import median
from time import perf_counter_ns

from core.graph import fingerprint

_SCHEMA = "ascendvox.speech.tuning.v4"
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _require(check, message):
    if not check:
        raise ValueError(message)


def _choices(device, kind, kernel, *, dft=False, gate=False):
    """Whitelist of policies. No options from a file are forwarded to torch."""
    choices = {"packed": dict(profile="packed")}
    transducer = kind in ("tdt", "rnnt")
    _require(type(dft) is bool and type(gate) is bool
             and (not gate or kernel and transducer)
             and (not dft or kind != "canary")
             and (device != "cpu" or not (kernel or gate or dft)), "incompatible tuning capabilities")
    if device == "cpu":
        choices["eager"] = dict(profile="eager")
        if transducer:
            choices["packed_gates"] = dict(profile="packed", pack_gates=True)
        elif kind == "canary":
            choices["packed_decoder"] = dict(profile="packed", decoder="packed")
        return choices
    _require(device.startswith("npu:"), "tuning requires CPU or NPU")
    choices["graph"] = dict(profile="graph")
    accelerated = dict(profile="graph")
    if transducer:
        accelerated.update(pack_gates=True, replay_interval=1)
        choices["graph_gates"] = dict(accelerated)
    if kind == "canary":
        accelerated.update(decoder="packed")
        choices["graph_canary"] = dict(accelerated)
    if kernel:
        accelerated.update(native=True)
        choices["graph_native"] = dict(accelerated)
    if kind != "canary":
        choices["graph_b16"] = dict(accelerated, frame_bucket=16)
        choices["graph_b64"] = dict(accelerated, frame_bucket=64)
        choices["graph_b128"] = dict(accelerated, frame_bucket=128)
    if gate:
        choices["graph_fused"] = dict(accelerated, fuse_gates=True)
    if dft:
        choices["graph_dft"] = dict(accelerated, frontend="dft")
        choices["graph_dft_b16"] = dict(accelerated, frontend="dft", frame_bucket=16)
        choices["graph_dft_b128"] = dict(accelerated, frontend="dft", frame_bucket=128)
        if gate:
            choices["graph_fused_dft"] = dict(choices["graph_dft"], fuse_gates=True)
            choices["graph_fused_dft_b128"] = dict(choices["graph_dft_b128"], fuse_gates=True)
    return choices


def _snapshot(state):
    # assign=True can alias a CPU parameter. Catch unintended in-place writes
    # between trials, including writes through an aliased view.
    return tuple((k, id(t), t.data_ptr(), t._version) for k, t in state.items())


@contextmanager
def _calibration(source, expected_id):
    """Reuse one verified CPU state only within this calibration invocation."""
    import torch
    from models.fastconformer.source import load_source
    from sdk.nvidia_speech import Engine

    with torch.inference_mode(False):
        bundle = load_source(source, expected_id=expected_id)
    stamp = _snapshot(bundle.state)
    owner = bundle.model_id

    class TrialEngine(Engine):
        def _load_source(self, path, *, expected_id):
            _require(path is source and expected_id == owner, "changed calibration owner")
            return bundle

    @contextmanager
    def open_trial(**options):
        with TrialEngine(source, expected_id=owner, **options) as engine:
            yield engine
        _require(stamp == _snapshot(bundle.state), "calibration mutated source tensors")

    try:
        yield open_trial
        # The source on disk may have changed while the search was running.
        # Recompute its complete component identity without loading tensors.
        load_source(source, tensors=False, expected_id=owner)
    finally:
        # Release promptly even when the local class is waiting for cyclic GC.
        bundle = None


def _software(family):
    import torch
    from models.fastconformer import adapter, encoder, frontend, graphs, network, orders, source
    from kernels import spectral, temporal, transformer
    from sdk import nvidia_speech
    from importlib import import_module

    _require(family in ("parakeet", "nemotron", "canary"), "unsupported tuning family")
    modules = [adapter, encoder, frontend, graphs, network, orders, source, temporal, spectral, transformer, nvidia_speech,
               import_module("models.fastconformer.huggingface")]
    if family == "canary":
        modules.extend(import_module("models.canary." + key) for key in ("decoder", "aggregate", "prompt"))
    else:
        modules.append(import_module("models.transducer.decoding"))
    if family == "nemotron":
        modules.append(import_module("models.nemotron.streaming"))
    hashes = {m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules}
    hashes["search"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(machine=platform.machine(), python=platform.python_version(),
                runtime=fingerprint(hashes), torch=str(torch.__version__), threads=torch.get_num_threads())


def _device_info(device, family):
    info = _software(family)
    if device != "cpu":
        import torch
        import torch_npu
        info.update(torch_npu=str(torch_npu.__version__), matmul_hf32=torch.npu.matmul.allow_hf32,
                    conv_hf32=torch.npu.conv.allow_hf32,
                    accelerator=torch.npu.get_device_name(torch.device(device).index))
    return info


def _signature(hypotheses):
    return tuple(fingerprint([h.text, h.y_sequence, h.timestamp, h.duration, h.stop]) for h in hypotheses)


def _eligible(trial, tolerance):
    if not trial["mismatches"]:
        return True
    if not tolerance or not trial["stable"]:
        return False
    changed = trial["differences"]
    return (not any(changed[k] for k in ("text", "y_sequence", "stop"))
            and trial["max_frame_delta"] is not None
            and trial["max_frame_delta"] <= tolerance)


def _winner(trials, tolerance=0):
    passed = [k for k, v in trials.items() if _eligible(v, tolerance)]
    _require(passed, "no stable, output-equivalent profile")
    return min(passed, key=lambda name: (median(trials[name]["warm_ns"]), trials[name]["first_ns"], name))


def _schedules(info, choices, trials):
    """Derive the second-stage search from the first measurements, also on restore."""
    size, order = info["batch_limit"], info["requested_order"]
    _require(order in ("auto", "fifo", "duration", "throughput"), "unknown offline order")
    extra = info["optimizations"]
    _require(type(extra) is dict and set(extra) == {"fuse_norm", "fusion_attention", "fuse_input"}
             and all(type(v) is bool for v in extra.values())
             and (not any(extra.values()) or order == "auto" and info["device"].startswith("npu:")
                  and info["precision"] == "float16")
             and (not extra["fuse_input"] or info["kernel_id"] and info["kind"] in ("tdt", "rnnt")),
             "invalid optimization capabilities")
    default = "throughput" if order == "auto" else order
    # Older v4 receipts predate the fine bucket trials. Reconstruct their
    # exact search space too. Runtime identity is checked separately at open.
    fine = info.get("fine_buckets", False)
    _require(type(fine) is bool and (not fine or order == "auto" and info["kind"] != "canary"
             and info["device"].startswith("npu:")), "invalid fine bucket capability")
    schedules = {k: (p, size, default) for k, p in choices.items()}
    if order != "auto":
        return schedules
    # Regular policies are measured at the requested upper bound. For the
    # second stage prefer a graph satisfying the original gate. When none
    # has passed yet, retry the closest one with different padding.
    def score(key):
        v = trials[key]
        penalty = 0 if _eligible(v, info.get("frame_tolerance", 0)) else v["mismatches"]
        return penalty, median(v["warm_ns"]), v["first_ns"], key

    graphs = [k for k, p in choices.items() if p["profile"] == "graph"]
    key = min(graphs or choices.keys(), key=score)
    base = choices[key]
    policy = "compact" if graphs and info["kind"] != "canary" else default
    # Test even splits near the cap and one smaller resident batch, without
    # enumerating the Cartesian product of widths, frontends and operators.
    count = info["items"]
    groups = (count + size - 1) // size
    widths = {size, (count+groups-1)//groups, (count+groups)//(groups+1), (size+1)//2}
    for width in sorted(widths):
        if width != size or policy != default:
            schedules[f"{key}_{policy}_w{width}"] = (base, width, policy)
    if graphs:
        for flag in ("fuse_norm", "fusion_attention", "fuse_input"):
            if extra[flag] and (flag != "fuse_input" or base.get("native")):
                schedules[f"{key}_{flag}"] = (dict(base, **{flag: True}), size, policy)
        if extra["fuse_norm"] and extra["fusion_attention"]:
            schedules[f"{key}_encoder"] = (dict(base, fuse_norm=True, fusion_attention=True), size, policy)
        if fine:
            # A coarse bucket can hide a useful fused path. Measure the
            # most capable compatible graph separately, without presuming
            # it will pass the same output gate or win on a new model.
            source = next(k for k in ("graph_fused_dft", "graph_dft", "graph_fused", "graph_native",
                                      "graph_gates", "graph") if k in graphs)
            per_group = 2 if info["kind"] in ("tdt", "rnnt") else 1
            capacity = min(12, max(8, groups * per_group))
            params = dict(choices[source], frame_bucket=8, max_graphs=capacity)
            schedules[f"{source}_compact_b8"] = (params, size, policy)
            fused = {flag: True for flag in ("fuse_norm", "fusion_attention") if extra[flag]}
            if fused:
                schedules[f"{source}_compact_b8_encoder"] = (dict(params, **fused), size, policy)
            if count % size and groups * per_group <= capacity:
                schedules[f"{source}_balanced_b8"] = (params, size, "balanced")
                if fused:
                    schedules[f"{source}_balanced_b8_encoder"] = (dict(params, **fused), size, "balanced")
    return schedules


def _select(info, schedules):
    key = _winner(info["trials"], info.get("frame_tolerance", 0))
    params, width, order = schedules[key]
    return dict(selected=key, batch_size=width, order=order, needs_kernel=params.get("native", False))


def _trial(model, items, batch_size, repeats, language, sync, reference, order):
    durations = []
    mismatches = 0
    cold_counts = {}
    differences = {k: 0 for k in ("text", "y_sequence", "timestamp", "duration", "stop")}
    first_digest, stable, maximum = None, True, 0
    for i in range(repeats+1):
        sync()
        start = perf_counter_ns()
        result = model.transcribe(items, batch_size=batch_size, language=language, return_hypotheses=True,
                                  order=order)
        sync()
        durations.append(perf_counter_ns() - start)
        if i == 0:
            cold_counts = dict(model.counts)
        _require(len(result) == len(items), "missing tuning output")
        current = fingerprint(_signature(result))
        if first_digest is None:
            first_digest = current
        stable &= current == first_digest
        if reference is None:
            _require(any(x.text.strip() for x in result), "no speech recognized in calibration input")
            reference = tuple(result)
        for row, baseline in zip(result, reference, strict=True):
            changed = False
            for k in differences:
                if getattr(row, k) != getattr(baseline, k):
                    differences[k] += 1
                    changed = True
            mismatches += changed
            if changed and maximum is not None:
                # Frame differences have a meaning only for the same tokens.
                if (row.y_sequence != baseline.y_sequence
                        or len(row.timestamp) != len(baseline.timestamp)
                        or len(row.duration) != len(baseline.duration)):
                    maximum = None
                else:
                    for key in ("timestamp", "duration"):
                        pairs = zip(getattr(row, key), getattr(baseline, key), strict=True)
                        maximum = max(maximum, max((abs(x-y) for x, y in pairs), default=0))
    return reference, dict(first_ns=durations[0], warm_ns=durations[1:], mismatches=mismatches,
                           output_digest=first_digest, stable=stable, max_frame_delta=maximum,
                           differences=differences, cold_counts=cold_counts, total_counts=dict(model.counts))


def tune(source, audio, *, family=None, device="auto", precision="auto", batch_size=4, repeats=3, order="fifo",
         expected_id=None, kernel_dir=None, expected_kernel_id=None, head=None, context=None, language=None,
         frame_tolerance=0):
    """Keep all decisions exact unless Parakeet timing drift is explicitly enabled."""
    items = list(audio) if isinstance(audio, (tuple, list)) else [audio]
    _require(type(batch_size) is int and 1 <= batch_size <= 64 and len(items) >= batch_size,
             "choose a batch size covered by the calibration set")
    _require(type(repeats) is int and 3 <= repeats <= 30, "tuning requires 3..30 timed repeats")
    _require(kernel_dir is not None or expected_kernel_id is None, "missing trusted kernel directory")
    _require(language is None or isinstance(language, str), "use a single language prompt")
    _require(order in ("fifo", "duration", "throughput", "auto"), "unknown offline order")
    _require(type(frame_tolerance) is int and frame_tolerance in (0, 1),
             "frame_tolerance must be 0 or 1 encoder frame")
    kernel_id = None
    if kernel_dir is not None:
        from kernels.temporal import verify
        kernel_id = verify(kernel_dir, expected_kernel_id)
    with _calibration(source, expected_id) as candidate:
        return _measure(candidate, items, family, device, precision, batch_size, repeats, order,
                        kernel_dir, kernel_id, head, context, language, frame_tolerance)


def _measure(candidate, items, family, device, precision, batch_size, repeats, order,
             kernel_dir, kernel_id, head, context, language, frame_tolerance):
    import torch
    from models.fastconformer.frontend import waveform

    trials, reference = {}, None
    with candidate(family=family, device=device, precision=precision,
                   head=head, context=context, profile="packed") as model:
        ref, kind = model.ref, model.network.kind
        _require(not frame_tolerance or ref.family == "parakeet", "frame_tolerance requires Parakeet")
        _require(ref.device == "cpu" or ref.device.startswith("npu:"), "tuning requires CPU or NPU")
        if kernel_id:
            _require(ref.device.startswith("npu:") and ref.precision == "float16",
                     "native tuning requires an FP16 NPU")
        env = _device_info(ref.device, ref.family)
        front = model.network.arch.frontend
        capabilities = dict(dft=(ref.device.startswith("npu:") and kind != "canary"
                                 and env["matmul_hf32"] is False and front.fft <= 4096
                                 and front.normalize != "all_features"), gate=False)
        extra = dict(fuse_norm=False, fusion_attention=False, fuse_input=False)
        if order == "auto" and ref.device.startswith("npu:") and ref.precision == "float16":
            import torch_npu
            from kernels import transformer
            extra.update(transformer.capabilities(torch_npu, model.network.arch.encoder))
        if kernel_id:
            from kernels.temporal import Temporal
            capabilities["gate"] = Temporal.accepts_gate(model.network.head)
            extra["fuse_input"] = order == "auto" and Temporal.accepts_input(model.network.head)
        options = _choices(ref.device, kind, kernel_id, **capabilities)
        sync = (lambda: None) if ref.device == "cpu" else lambda: torch.npu.synchronize(ref.device)
        # Freeze all samples once. Loading a different recording between
        # trials must not influence selection. File decoding is not timed.
        frozen = [waveform(x, model.sample_rate).clone() for x in items]
        samples = sum(x.numel() for x in frozen)
        ordered = [sha256(x.numpy().tobytes()).hexdigest() for x in frozen]
        signal = fingerprint(ordered)
        initial = "throughput" if order == "auto" else order
        reference, trials["packed"] = _trial(model, frozen, batch_size, repeats, language, sync, None, initial)
        _require(not trials["packed"]["mismatches"], "baseline output changed between runs")
        info = dict(schema=_SCHEMA, family=ref.family, model_id=ref.model_id, kind=kind, device=ref.device,
                    precision=ref.precision, environment=env, kernel_id=kernel_id,
                    capabilities=capabilities, optimizations=extra, requested_order=order,
                    fine_buckets=order == "auto" and kind != "canary" and ref.device.startswith("npu:"),
                    context=list(model.network.encoder.context), language=language,
                    batch_limit=batch_size, repeats=repeats, items=len(items), samples=samples,
                    frame_tolerance=frame_tolerance,
                    rate=model.sample_rate, input_digest=signal, reference_digest=fingerprint(_signature(reference)))
    del model

    def measure(name, params, width, policy):
        opts = dict(params)
        if opts.pop("native", False):
            opts.update(kernel_dir=kernel_dir, expected_kernel_id=kernel_id)
        gc.collect()
        with candidate(family=ref.family, device=ref.device,
                       precision=ref.precision, head=head, context=context, **opts) as model:
            _require(model.network.kind == kind, "decoder changed during tuning")
            _, trials[name] = _trial(model, frozen, width, repeats, language, sync, reference, policy)

    for name, params in options.items():
        if name != "packed":
            measure(name, params, batch_size, initial)
    schedules = _schedules(info, options, trials)
    for name, (params, width, policy) in schedules.items():
        if name not in trials:
            measure(name, params, width, policy)
    info["trials"] = trials
    info.update(_select(info, schedules))
    info["selected_digest"] = trials[info["selected"]]["output_digest"]
    info["plan_id"] = fingerprint(info)
    return info


def _read(plan):
    if isinstance(plan, (str, Path)):
        path = Path(plan)
        _require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 1 << 20,
                 "invalid offline tuning file")
        plan = json.loads(path.read_bytes())
    _require(isinstance(plan, dict) and plan.get("schema") == _SCHEMA, "unknown tuning schema")
    doc = dict(plan)
    pin = doc.pop("plan_id", None)
    _require(pin == fingerprint(doc), "invalid tuning digest")
    return doc, pin


def resolve(tuning):
    """Reconstruct the measured policy without executing a model or accessing a device."""
    doc, pin = _read(tuning)
    try:
        model_id, dev, dtype, kind = (doc[k] for k in ("model_id", "device", "precision", "kind"))
        batch, kernel, trials = doc["batch_limit"], doc["kernel_id"], doc["trials"]
        _require(isinstance(model_id, str) and _DIGEST.fullmatch(model_id)
                 and (kernel is None or isinstance(kernel, str) and _DIGEST.fullmatch(kernel))
                 and type(batch) is int and 1 <= batch <= 64 and type(doc["repeats"]) is int
                 and 3 <= doc["repeats"] <= 30 and type(doc["items"]) is int and doc["items"] >= batch
                 and dtype in ("float32", "float16", "bfloat16")
                 and re.fullmatch(r"cpu|npu:[0-9]{1,3}", dev), "invalid tuning identity")
        _require(set(doc["capabilities"]) == {"gate", "dft"}, "unknown offline capabilities")
        choices = _choices(dev, kind, kernel, **doc["capabilities"])
        _require(choices.keys() <= trials.keys(), "incomplete search space")
        tolerance = doc["frame_tolerance"]
        _require(type(tolerance) is int and tolerance in (0, 1) and (not tolerance or doc["family"] == "parakeet")
                 and _DIGEST.fullmatch(doc["reference_digest"]), "invalid timing tolerance or reference")
        for trial in trials.values():
            total = trial["mismatches"]
            _require(type(total) is int and 0 <= total <= doc["items"]*(doc["repeats"]+1)
                     and len(trial["warm_ns"]) == doc["repeats"]
                     and all(type(v) is int and v > 0 for v in [trial["first_ns"], *trial["warm_ns"]]),
                     "invalid tuning observations")
            diff = trial["differences"]
            _require(type(diff) is dict and set(diff) == {"text", "y_sequence", "timestamp", "duration", "stop"}
                     and all(type(v) is int and 0 <= v <= total for v in diff.values())
                     and sum(diff.values()) >= total, "invalid tuning differences")
            delta, stable = trial["max_frame_delta"], trial["stable"]
            _require(type(stable) is bool and _DIGEST.fullmatch(trial["output_digest"])
                     and (delta is None or (type(delta) is int and delta >= 0
                          and bool(delta) == bool(diff["timestamp"] or diff["duration"])))
                     and (not diff["y_sequence"] or delta is None)
                     and (total or delta == 0)
                     and (not stable or all(x % (doc["repeats"]+1) == 0 for x in (total, *diff.values())))
                     and ((stable and trial["output_digest"] == doc["reference_digest"]) == (total == 0)),
                     "invalid tuning timing or stability")
        schedules = _schedules(doc, choices, trials)
        _require(trials.keys() == schedules.keys(), "different search space")
        _require(not trials["packed"]["mismatches"] and type(doc["needs_kernel"]) is bool
                 and type(doc["batch_size"]) is int
                 and all(doc[k] == v for k, v in _select(doc, schedules).items()),
                 "invalid tuning decision")
        params, _, _ = schedules[doc["selected"]]
        _require(doc["selected_digest"] == trials[doc["selected"]]["output_digest"],
                 "selected output digest mismatch")
        return doc, pin, dict(params)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("malformed tuning record") from exc


def restore(source, tuning, *, family=None, expected_id=None, kernel_dir=None, expected_kernel_id=None,
            device="auto", precision="auto", profile="auto", head=None, context=None):
    """Apply only a known policy. Re-check model and backend on every deployment."""
    from sdk.nvidia_speech import Engine
    doc, pin, opts = resolve(tuning)
    try:
        model_id, dev, dtype, kind = (doc[k] for k in ("model_id", "device", "precision", "kind"))
        batch, kernel, order = doc["batch_size"], doc["kernel_id"], doc["order"]
        _require(family in (None, doc["family"]) and expected_id in (None, model_id)
                 and device in ("auto", dev) and precision in ("auto", dtype)
                 and profile in ("auto", opts["profile"]) and head in (None, kind)
                 and (context is None or list(context) == doc["context"]), "requested options conflict with tuning")
        native = opts.pop("native", False)
        if native:
            _require(kernel_dir is not None and expected_kernel_id in (None, kernel),
                     "supply the matching trusted kernel directory")
            opts.update(kernel_dir=kernel_dir, expected_kernel_id=kernel)
        else:
            _require(kernel_dir is None and expected_kernel_id is None,
                     "selected policy does not use custom kernels")
        _require(_device_info(dev, doc["family"]) == doc["environment"], "tuning environment changed")
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("malformed tuning record") from exc
    model = Engine(source, family=doc["family"], expected_id=model_id, device=dev, precision=dtype,
                   head=kind if doc["family"] == "parakeet" else None,
                   context=doc["context"] if doc["family"] == "nemotron" else None, **opts)
    if model.network.kind != kind or list(model.network.encoder.context) != doc["context"]:
        model.close()
        raise ValueError("tuned decoder or context changed")
    model.tuning_id, model.default_batch, model.default_order = pin, batch, order
    model.reason += ", offline calibration " + pin
    selected = doc["trials"][doc["selected"]]
    if selected["mismatches"]:
        model.reason += f", observed timing difference up to {selected['max_frame_delta']} encoder frame"
    return model
