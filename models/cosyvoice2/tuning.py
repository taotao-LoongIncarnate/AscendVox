"""CosyVoice 2 plan identity and conservative selection. No model loading on import."""
from collections import Counter
from hashlib import sha256 as digest
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import re
import stat

from core.graph import fingerprint
from .limits import (OVERLAP, PROJECTIONS, QWEN_LAYERS, SEGMENT_LIMIT, SPEECH_LIMIT,
                     flow_nodes, flow_widths, graph_options, hift_shapes, prefill_shapes, stream_ends)
from .requests import decode_request


SCHEMA = "cv2-tuning-v10"
DEFAULTS = dict(max_batch=1, batch_wait_ms=2., first_hop=None, flow_steps=10, flow_schedule="cosine", flow_graph_frames=[],
                flow_batch_size=1, flow_graph_precision="fp32", flow_encoder_graph=False, continuous=False,
                w8a8=False, calibration_sha256=None, skip_layers=[], fast_decode=False, hift_graph_frames=[],
                prefill_graph_lengths=[], offline_pipeline=False)
LIMITS = dict(max_ttfa_ms=1500., max_signal_ms=2000., max_stall_ms=0., min_voice_cosine=.94,
              min_mel_cosine=.85, max_duration_delta=.1, max_pause_growth_ms=120., max_rms_db=3.)
MAX_ROWS = 64
MAX_OPTIONS = 16
MAX_SECONDS = 60
_MAX_REPLAYS_PER_SEGMENT = SEGMENT_LIMIT * SPEECH_LIMIT
_DECODE = re.compile(r"(prefill|replay|join)/([1-9][0-9]?)(?:/([1-9][0-9]?))?")
_SHA = re.compile(r"[a-f0-9]{64}")
_RUNTIME = (
    "core/batching/streams.py", "core/contract.py", "core/runtime.py", "core/graph/__init__.py",
    "core/scheduler/__init__.py", "kernels/__init__.py", "sdk/cosyvoice2.py", "sdk/__init__.py",
    "evaluation/tts.py", "evaluation/tts_quality.py", "core/quantization/__init__.py",
)


class TuningError(ValueError):
    """Safe diagnostic without input content, external paths or backend exception strings."""


def require(ok, why):
    if not ok:
        raise TuningError(why)


def _number(value, low=0., high=1e12):
    return type(value) in (float, int) and low <= value <= high


def _count(value, low, high):
    return type(value) is int and low <= value <= high


def _hash(value):
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _keys(obj, expected):
    require(isinstance(obj, dict) and obj.keys() == set(expected), "unexpected tuning fields")


def _version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _runtime():
    root = Path(__file__).resolve().parents[2]
    paths = [root / rel for rel in _RUNTIME] + list((root / "models/cosyvoice2").glob("*.py"))
    return {p.relative_to(root).as_posix(): digest(p.read_bytes()).hexdigest() for p in paths}


def target_for(device, precision="auto", *, lexicon_sha256=None, graph_reference=False):
    """Resolve the runtime and the measured width-one reference for this target."""
    import torch
    from .engine import _resolve

    backend, precision, baseline, _ = _resolve(device, precision, "auto")
    if graph_reference:
        require(baseline == "fused" and backend.type == "npu" and precision in ("bf16", "fp16"),
                "a graph reference requires an Ascend BF16 or FP16 target")
        baseline = "graph"
    runtime = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "dependencies": {k: _version(k) for k in (
            "torchaudio", "onnxruntime", "tokenizers", "numpy", "soundfile", "safetensors", "pyyaml")},
        "threads": torch.get_num_threads(), "interop": torch.get_num_interop_threads(),
        "code": _runtime(),
    }
    if lexicon_sha256 is not None:
        require(_hash(lexicon_sha256), "invalid pronunciation SHA-256")
        runtime["lexicon"] = lexicon_sha256
    hardware = {"machine": platform.machine(), "cpu": torch.backends.cpu.get_cpu_capability(),
                "cpu_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()}
    if backend.type == "npu":
        import torch_npu
        from .engine import base_format_selected

        prop = torch.npu.get_device_properties(backend.index)
        hardware.update(name=torch.npu.get_device_name(backend.index),
                        memory=int(getattr(prop, "total_memory", 0)))
        runtime.update(torch_npu=str(getattr(torch_npu, "__version__", _version("torch-npu"))),
                       explicit_base_format=base_format_selected(),
                       jit_off=getattr(torch.npu, "is_jit_compile_false", lambda: None)(),
                       cann=str(getattr(getattr(torch_npu, "version", None), "cann", None)),
                       matmul_hf32=str(getattr(getattr(torch.npu, "matmul", None), "allow_hf32", None)),
                       internal_format=str(getattr(getattr(torch.npu, "config", None),
                                                   "allow_internal_format", None)))
    return dict(device=str(backend), precision=precision, baseline=baseline,
                hardware=fingerprint(hardware), runtime=fingerprint(runtime))


def configuration(changes, target, workers, allow_approximate):
    """Complete only a fixed allowlist. Never pass arbitrary JSON keys to the SDK."""
    config = dict(DEFAULTS, profile=target["baseline"])
    require(isinstance(changes, dict) and changes.keys() <= config.keys(), "unknown tuning parameter")
    config.update(changes)
    profile, frames = config["profile"], config["flow_graph_frames"]
    if not (target["device"] == "cpu" or target["precision"] == "fp32"):
        require(profile in ("eager", "fused", "graph"), "unknown executor")
    else:
        require(profile == "eager", "only eager available at this precision")
    require(_count(config["max_batch"], 1, workers), "batch exceeds measured workers")
    require(type(config["fast_decode"]) is bool and (not config["fast_decode"] or
            (allow_approximate and profile == "graph" and target["precision"] == "bf16")),
            "fast_decode requires a BF16 graph and --allow-approximate")
    require(type(config["continuous"]) is bool
            and (not config["continuous"] or (profile == "graph" and config["max_batch"] >= 2)),
            "continuous batching requires a graph with at least two lanes")
    require(_number(config["batch_wait_ms"], 0., 1000.), "invalid batch wait")
    config["batch_wait_ms"] = float(config["batch_wait_ms"])
    require(config["first_hop"] is None or _count(config["first_hop"], 5, 100), "invalid first hop")
    flow_nodes(config["flow_steps"], config["flow_schedule"])
    require(allow_approximate or (config["first_hop"] is None and config["flow_steps"] == 10),
            "first hop or step changes require --allow-approximate")
    require(isinstance(frames, list) and (not frames or profile == "graph"), "invalid flow graph sizes")
    width, dtype = config["flow_batch_size"], config["flow_graph_precision"]
    graph_options(frames, width, dtype)
    prompts = config["prefill_graph_lengths"]
    require(isinstance(prompts, list) and (not prompts or profile == "graph"), "invalid prefill lengths")
    config["prefill_graph_lengths"] = list(prefill_shapes(prompts))
    lengths = config["hift_graph_frames"]
    require(isinstance(lengths, list) and (not lengths or profile == "graph"), "invalid HiFT graph lengths")
    hift_shapes(lengths, width)
    config["hift_graph_frames"] = list(lengths)
    require(type(config["offline_pipeline"]) is bool and
            (not config["offline_pipeline"] or (profile == "graph" and width > 1 and not lengths)),
            "offline_pipeline requires batched Flow without fixed HiFT graphs")
    require(width <= workers, "flow batch exceeds measured workers")
    require(allow_approximate or dtype == "fp32", "fp16 flow requires --allow-approximate")
    require(type(config["flow_encoder_graph"]) is bool
            and (not config["flow_encoder_graph"] or (frames and allow_approximate)),
            "encoder graph requires frame buckets and --allow-approximate")
    enabled, pin, skip = config["w8a8"], config["calibration_sha256"], config["skip_layers"]
    require(type(enabled) is bool and isinstance(skip, list) and len(skip) < QWEN_LAYERS
            and all(_count(i, 0, QWEN_LAYERS - 1) for i in skip) and skip == sorted(set(skip)),
            "invalid quantization settings")
    if enabled:
        require(allow_approximate and target["device"].startswith("npu:") and target["precision"] in ("bf16", "fp16")
                and _hash(pin), "W8A8 requires an Ascend target, --allow-approximate and pinned calibration")
    else:
        require(pin is None and not skip, "unexpected W8A8 options")
    config["skip_layers"] = list(skip)
    config["flow_graph_frames"] = list(frames)
    return config


def candidates(target, workers, allow_approximate, extra=None, *, calibration_sha256=None):
    """The first entry is always a dense, width-one control for these same weights."""
    require(_count(workers, 1, 32) and type(allow_approximate) is bool, "invalid candidate policy")
    options = [{}]
    if extra is None:
        if workers > 1:
            options.append(dict(max_batch=workers))
        if target["device"] != "cpu" and target["precision"] != "fp32":
            options.extend(dict(profile="graph", max_batch=workers, flow_graph_frames=frames)
                           for frames in ([], [256, 512]))
            width = max(n for n in (1, 2, 4, 8) if n <= workers)
            if width > 1:
                options.append(dict(options[-1], flow_batch_size=width))
            if allow_approximate:
                fp32 = options[-1]
                options.append(dict(fp32, flow_encoder_graph=True))
                options.append(dict(fp32, flow_graph_precision="fp16"))
                options.append(dict(fp32, flow_graph_precision="fp16", flow_encoder_graph=True))
            if workers > 1:
                # Pair each graph with the same acoustic path and scheduling
                # limits. The fixed-batch candidate wins a tie, as before.
                options += [dict(cfg, continuous=True) for cfg in options if cfg.get("profile") == "graph"]
    else:
        require(isinstance(extra, list) and len(extra) < MAX_OPTIONS, "expected a list of at most 15 candidates")
        options.extend(extra)
    if calibration_sha256 is not None:
        require(_hash(calibration_sha256), "invalid calibration digest")
        if extra is None:
            # Match the floating control and its graph peer. Further layer
            # exclusions and combinations require an explicit candidate list.
            options.extend((dict(w8a8=True), dict(profile="graph", max_batch=workers, w8a8=True,
                                                   flow_graph_frames=[256, 512])))
        require(any(isinstance(option, dict) and option.get("w8a8") is True for option in options),
                "calibration supplied without a W8A8 candidate")
    configs = []
    for option in options:
        if isinstance(option, dict) and option.get("w8a8") is True:
            require(calibration_sha256 is not None
                    and option.get("calibration_sha256", calibration_sha256) == calibration_sha256,
                    "candidate does not match calibration input")
            option = dict(option, calibration_sha256=calibration_sha256)
        configs.append(configuration(option, target, workers, allow_approximate))
    require(len(configs) <= MAX_OPTIONS, "too many tuning candidates")
    require(len(set(map(fingerprint, configs))) == len(configs), "duplicate candidate or repeated baseline")
    return configs


def _flow_buckets(counts):
    """Minimise total padded frames under the six-graph limit.

    A bucket ends at the largest aligned extent it serves. Each partition is
    contiguous because dispatch picks the smallest fitting extent. There are
    at most 40 aligned extents, so an exact search is cheap on the host.
    """
    sizes = sorted(counts)
    if len(sizes) <= 6:
        return sizes
    cumulative = [0]
    for size in sizes:
        cumulative.append(cumulative[-1] + counts[size])
    # prefix length -> (executed frames, bucket endpoints). For equal costs
    # prefer the smaller first bucket, then the smaller second bucket, etc.
    best = {0: (0, ())}
    for buckets in range(1, 7):
        following = {}
        for end in range(buckets, len(sizes) + 1):
            size = sizes[end - 1]
            following[end] = min(
                (cost + size * (cumulative[end] - cumulative[start]), endpoints + (size,))
                for start, (cost, endpoints) in best.items() if start < end)
        best = following
    return list(best[len(sizes)][1])


def _fitted_shapes(warmup, policy, hop):
    """Predict exact 22-token streaming boundaries from the measured final prefixes."""
    flow, hift = Counter(), Counter()

    def bucket(frames):
        if frames <= 2048:
            multiple = 32 if frames <= 512 else 64
            flow[(frames + multiple - 1) // multiple * multiple] += 1

    for event in warmup:
        if event["event"] != "flow" or not event.get("final"):
            continue
        total, frames = event["tokens"], event["frames"]
        # The baseline renders one row per event. Final prefixes include all
        # speech tokens and do not need the three extra lookahead positions.
        prompt = frames // 2 - total
        bucket(frames)
        if not policy["stream"]:
            continue
        offset = 0
        for end in stream_ends(prompt, hop, 22):
            if end + 3 > total:
                break
            bucket(2 * (prompt + end))
            n = 2 * (end - offset) + (OVERLAP if offset else 0)
            if n <= 512:
                hift[n] += 1
            offset = end

    return _flow_buckets(flow), sorted(hift)


def shortlist(target, policy, warmup, calibration_sha256=None, *, chunk_size=25):
    """Size a few graph candidates from the existing single-lane warmup."""
    workers = policy["workers"]
    flow = Counter()
    hift, prompts = Counter(), Counter()
    for event in warmup:
        if event["event"] == "first_token":
            prompts.update(n for n in event.get("lengths", ()) if 3 <= n <= 512)
        if event["event"] == "flow" and event["frames"] <= 1024:
            flow[max(64, (event["frames"] + 63) // 64 * 64)] += 1
        if event["event"] == "hift" and 8 < event["frames"] <= 512:
            hift[event["frames"]] += 1
    # Keep the largest observed extent and a smaller, high-traffic bucket.
    frames = sorted({max(flow), flow.most_common(1)[0][0]}) if flow else []
    lengths = sorted(n for n, count in hift.most_common(3) if count > policy["warmup"])
    graph = dict(profile="graph", max_batch=workers, flow_graph_frames=frames, hift_graph_frames=lengths,
                 prefill_graph_lengths=sorted(n for n, _ in prompts.most_common(8)))
    # Keep a width-one graph control: changing all Qwen batch widths at once
    # can shift sampling even when every acoustic candidate is accurate.
    # With a graph control and no fitted shapes the first trial already
    # exercises precisely this executor.
    extra = ([dict(graph, max_batch=1)]
             if target["baseline"] != "graph" or frames or lengths or prompts else [])
    width = max(n for n in (1, 2, 4, 8) if n <= workers)
    join = policy["rows"] > workers > 1
    if workers > 1:
        extra.append(dict(graph, flow_batch_size=width if frames else 1, continuous=join))
    if frames and policy["allow_approximate"]:
        extra.append(dict(graph, flow_graph_precision="fp16", flow_encoder_graph=True))
    if policy["allow_approximate"]:
        fitted, chunks = _fitted_shapes(warmup, policy, chunk_size)
        if fitted:
            # Match Qwen, chunk boundaries and graph coverage. Only change the
            # solver so a four-step win can be attributed to fewer evaluations.
            acoustic = dict(graph, flow_graph_frames=fitted, flow_graph_precision="fp16",
                            flow_encoder_graph=True, first_hop=22 if policy["stream"] else None,
                            continuous=join, hift_graph_frames=chunks if policy["stream"] else lengths,
                            batch_wait_ms=1.)
            extra.extend((dict(acoustic, flow_schedule="fitted", flow_steps=6),
                          dict(acoustic, flow_schedule="multistep", flow_steps=4)))
            if target["precision"] == "bf16" and workers >= 4:
                # Measure acoustic batching independently of fused Qwen. A
                # change to sampling can otherwise hide a useful Flow speedup.
                lanes = min(8, workers)
                batch = dict(acoustic, max_batch=lanes, continuous=policy["rows"] > lanes,
                             flow_schedule="multistep", flow_steps=4, flow_batch_size=4)
                if not policy["stream"]:
                    # Full offline utterances have different true lengths.
                    # Use a separate vocoder stream instead of fixed tail graphs.
                    batch.update(offline_pipeline=True, hift_graph_frames=[])
                extra.extend((batch, dict(batch, fast_decode=True)))
    if calibration_sha256:
        extra.append(dict(graph, w8a8=True))
    return candidates(target, workers, policy["allow_approximate"], extra,
                      calibration_sha256=calibration_sha256)


def validate_policy(policy):
    _keys(policy, ("corpus", "rows", "workers", "stream", "buffer_ms", "warmup", "repeat",
                   "allow_approximate", "limits", "timeout_s"))
    require(_hash(policy["corpus"]) and _count(policy["rows"], 1, MAX_ROWS)
            and _count(policy["workers"], 1, min(32, policy["rows"]))
            and type(policy["stream"]) is bool and _count(policy["buffer_ms"], 0, 5000)
            and _count(policy["warmup"], 1, 5) and _count(policy["repeat"], 2, 20)
            and type(policy["allow_approximate"]) is bool and _number(policy["timeout_s"], .1, 3600),
            "invalid measurement policy")
    limits = policy["limits"]
    _keys(limits, LIMITS)
    for key, high in (("max_duration_delta", .25), ("min_mel_cosine", 1.), ("min_voice_cosine", 1.),
                      ("max_pause_growth_ms", 1000.), ("max_rms_db", 10.),
                      ("max_ttfa_ms", 3600000.), ("max_signal_ms", 3600000.), ("max_stall_ms", 3600000.)):
        require(_number(limits[key], 0., high), "invalid quality or timing limit")


_EVIDENCE = (
    "load_ms", "warmup_ms", "wall_s", "audio_s", "trimmed_s", "active_s", "effective_s",
    "ttfa_p95_ms", "signal_p95_ms", "stall_max_ms", "stalled", "voice_min", "mel_min",
    "duration_delta", "pause_growth_ms", "rms_delta_db", "clip_fraction", "peak_in_flight",
)
_FAILURES = ("unsupported", "load", "warmup", "inference", "measurement", "invalid_audio", "timeout")


def _continuous_rows(hist, width, peak, total, repeat):
    """Count admitted text segments, not decode steps or padded graph lanes."""
    require(isinstance(hist, dict) and hist, "missing continuous decode counts")
    prefill, replay, joins = Counter(), Counter(), set()
    new, live = Counter(), Counter()
    for key, count in hist.items():
        match = _DECODE.fullmatch(key) if isinstance(key, str) else None
        require(match and (match[1] == "join") == bool(match[3]) and _count(count, 1, total * 100000),
                "invalid continuous decode counter")
        n, existing = int(match[2]), int(match[3] or 0)
        require(n + existing <= min(width, peak), "impossible continuous decode width")
        if match[1] == "prefill":
            prefill[n] = count
        elif match[1] == "replay":
            replay[n] = count
        else:
            # A join is the intersection of two observations of one step.
            # Each consumes one prefill/n and one replay/existing event.
            joins.add((existing, n))
            new[n] += count
            live[existing] += count
    require(new <= prefill and live <= replay, "inconsistent continuous join counts")
    initial = prefill - new
    # Each measured round drains before the next, so needs a fresh start.
    require(initial.total() >= repeat, "missing continuous batch starts")
    # A completed segment needs a replay after prefill, even if only to
    # decide EOS. Each admission step has a distinct subsequent replay
    # containing at least its newly admitted lanes. Check all width cutoffs.
    spare = 0
    for n in range(width, 0, -1):
        spare += replay[n] - prefill[n]
        require(spare >= 0, "insufficient continuous replays for admitted widths")
    # Any wider active set must be reachable from an initial batch by joining
    # already active lanes. These aggregate counts do not encode step order.
    reachable = max(initial)
    for existing, incoming in sorted(joins):
        require(existing <= reachable, "unreachable continuous join")
        reachable = max(reachable, existing + incoming)
    require(max(replay) <= reachable, "unreachable continuous replay width")
    admitted = sum(n * count for n, count in prefill.items())
    continued = sum(n * count for n, count in replay.items())
    require(admitted % repeat == 0 and admitted <= continued <= admitted * _MAX_REPLAYS_PER_SEGMENT,
            "inconsistent continuous segment or token counts")
    return admitted


def _routes(stats, cfg, total, repeat=1):
    """Bind measured shapes and precisions to the actual selected executor."""
    routes = stats["routes"]
    keys = ["decode", "flow", "hift"]
    if cfg["w8a8"]:
        keys.append("w8a8")
    if cfg["prefill_graph_lengths"]:
        keys.append("prefill")
    _keys(routes, keys)
    if cfg["w8a8"]:
        expected_layers = [i for i in range(QWEN_LAYERS) if i not in cfg["skip_layers"]]
        observed = routes["w8a8"]
        _keys(observed, ("layers", "projections", "calibration_sha256"))
        require(isinstance(observed["layers"], list) and all(type(i) is int for i in observed["layers"])
                and observed["layers"] == expected_layers and type(observed["projections"]) is int
                and observed["projections"] == len(expected_layers) * len(PROJECTIONS)
                and observed["calibration_sha256"] == cfg["calibration_sha256"],
                "W8A8 projection evidence does not match the executor")
    peak = stats["peak_in_flight"]
    expected = {"fp32/0/1/1": 1}
    fmt = cfg["flow_graph_precision"] + ("+encoder" if cfg["flow_encoder_graph"] else "")
    available = flow_widths(cfg["flow_batch_size"], cfg["flow_graph_precision"], cfg["fast_decode"])
    for n in cfg["flow_graph_frames"]:
        for actual in range(1, cfg["flow_batch_size"] + 1):
            width = next(w for w in available if w >= actual)
            expected[f"{fmt}/{n}/{width}/{actual}"] = actual

    def sum_rows(hist, choices):
        require(isinstance(hist, dict) and hist and hist.keys() <= choices.keys(), "invalid execution shape")
        require(all(_count(count, 1, total * 100000) and choices[key] <= peak for key, count in hist.items()),
                "inconsistent execution count")
        return sum(choices[k] * v for k, v in hist.items())

    if cfg["continuous"]:
        decodes = _continuous_rows(routes["decode"], cfg["max_batch"], peak, total, repeat)
    else:
        decodes = sum_rows(routes["decode"], {str(n): n for n in range(1, cfg["max_batch"]+1)})
    if cfg["prefill_graph_lengths"]:
        prompts = {f"graph/{n}": 1 for n in cfg["prefill_graph_lengths"]}
        prompts.update({f"direct/{n}": n for n in range(1, cfg["max_batch"] + 1)})
        require(sum_rows(routes["prefill"], prompts) == decodes, "mismatched prefill count")
    flows = sum_rows(routes["flow"], expected)
    widths = {str(n): n for n in range(1, cfg["flow_batch_size"]+1)}
    shapes = hift_shapes(cfg["hift_graph_frames"], cfg["flow_batch_size"])
    widths.update({f"graph/{n}/{b}": b for b, n in shapes})
    hifts = sum_rows(routes["hift"], widths)
    require(total <= decodes <= flows == hifts, "mismatched execution counts")


def _validate_result(row, policy):
    total = policy["rows"] * policy["repeat"]
    _keys(row, ("options", "failed", "attempted", "completed", "evidence"))
    count, stats = row["completed"], row["evidence"]
    require(_count(row["attempted"], 0, total) and _count(count, 0, row["attempted"]), "invalid completion count")
    if row["failed"] is not None:
        require(row["failed"] in _FAILURES and stats is None, "invalid failure reason")
        return
    require(count == total, "incomplete measurement")
    _keys(stats, (*_EVIDENCE, "routes"))
    for key in _EVIDENCE:
        low, high = (-1., 1.) if key in ("voice_min", "mel_min") else (0., 1e12)
        require(_number(stats[key], low, high), "invalid measurement")
    require(stats["wall_s"] > 0 and stats["warmup_ms"] > 0 and stats["load_ms"] > 0
            and 0 < stats["effective_s"] <= stats["active_s"] <= stats["trimmed_s"]
            <= stats["audio_s"] <= total * MAX_SECONDS
            and 0 < stats["ttfa_p95_ms"] <= stats["signal_p95_ms"] and stats["clip_fraction"] <= 1.
            and _count(stats["stalled"], 0, total)
            and (stats["stalled"] > 0) == (stats["stall_max_ms"] > 0)
            and _count(stats["peak_in_flight"], 1, policy["workers"]), "inconsistent measurements")


def rejections(stats, policy, cfg):
    limits = policy["limits"]
    failed = []
    routes = stats["routes"]
    observed = routes["decode"]
    width = str(cfg["max_batch"])
    if ("replay/" + width if cfg["continuous"] else width) not in observed:
        failed.append("unobserved_decode_width")
    if cfg["continuous"] and not any(key.startswith("join/") for key in observed):
        failed.append("unobserved_continuous_join")
    if cfg["flow_graph_frames"]:
        used = {tuple(map(int, key.split("/")[1:])) for key in routes["flow"] if key != "fp32/0/1/1"}
        if not used or not any(actual == cfg["flow_batch_size"] for _, _, actual in used):
            failed.append("unobserved_flow_width")
        if cfg["flow_graph_precision"] == "fp16" or cfg["flow_encoder_graph"]:
            # Verify each length and each physical width, without asking a
            # variable-length workload to exercise their Cartesian product.
            needed = flow_widths(cfg["flow_batch_size"], cfg["flow_graph_precision"], cfg["fast_decode"])
            if (not set(cfg["flow_graph_frames"]) <= {n for n, _, _ in used}
                    or not set(needed) <= {w for _, w, _ in used}):
                if cfg["flow_graph_precision"] == "fp16":
                    failed.append("unobserved_fp16_graph")
                if cfg["flow_encoder_graph"]:
                    failed.append("unobserved_encoder_graph")
    if cfg["prefill_graph_lengths"] and not any(key.startswith("graph/") for key in routes["prefill"]):
        failed.append("unobserved_prefill_graph")
    if cfg["hift_graph_frames"] and not any(key.startswith("graph/") for key in routes["hift"]):
        failed.append("unobserved_hift_graph")
    if stats["clip_fraction"] > 0:
        failed.append("clipping")
    if policy["stream"]:
        for key, limit in (("ttfa_p95_ms", "max_ttfa_ms"), ("signal_p95_ms", "max_signal_ms"),
                           ("stall_max_ms", "max_stall_ms")):
            if stats[key] > limits[limit]:
                failed.append(key)
    for key, limit in (("duration_delta", "max_duration_delta"), ("pause_growth_ms", "max_pause_growth_ms"),
                       ("rms_delta_db", "max_rms_db")):
        if stats[key] > limits[limit]:
            failed.append(key)
    for key, limit in (("voice_min", "min_voice_cosine"), ("mel_min", "min_mel_cosine")):
        if stats[key] < limits[limit]:
            failed.append(key)
    return failed


def select(target, policy, results):
    """Use the same checks to create and re-open the plan. A failed baseline cannot calibrate peers."""
    validate_policy(policy)
    require(isinstance(results, list) and 1 <= len(results) <= MAX_OPTIONS, "invalid candidate count")
    options, scores, calibration = set(), [], None
    for i, row in enumerate(results):
        _validate_result(row, policy)
        cfg = configuration(row["options"], target, policy["workers"], policy["allow_approximate"])
        require(not policy["stream"] or not cfg["offline_pipeline"], "offline pipeline used for streaming")
        key = fingerprint(cfg)
        require(key == fingerprint(row["options"]) and key not in options, "noncanonical or duplicate executor")
        options.add(key)
        if cfg["w8a8"]:
            require(calibration in (None, cfg["calibration_sha256"]), "mixed calibration inputs")
            calibration = cfg["calibration_sha256"]
        if not i:
            require(cfg == configuration({}, target, policy["workers"], False), "missing baseline")
        if row["failed"] is not None:
            continue
        stats = row["evidence"]
        _routes(stats, cfg, row["completed"], policy["repeat"])
        if rejections(stats, policy, cfg):
            continue
        cost = stats["wall_s"] / stats["effective_s"]
        rank = (stats["signal_p95_ms"], stats["ttfa_p95_ms"], cost) if policy["stream"] else (cost,)
        scores.append((rank, i))
    if results[0]["failed"] is not None or not scores:
        return None
    timing = {"ttfa_p95_ms", "signal_p95_ms", "stall_max_ms"}
    if set(rejections(results[0]["evidence"], policy, results[0]["options"])) - timing:
        return None  # An unstable quality reference cannot validate a replacement.
    return min(scores)[1]


def make_plan(inventory, target, policy, results):
    winner = select(target, policy, results)
    payload = dict(schema=SCHEMA, model_id=inventory.model_id, target=target, policy=policy,
                   results=results, selected=winner, quality_approved=False)
    return dict(payload, digest=fingerprint(payload))


def read_regular(path, maximum):
    """Bound allocations and reject final symlinks, FIFOs and devices."""
    location = Path(path)
    require(location.is_file() and not location.is_symlink(), "expected regular local file")
    fd = os.open(location, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as data:
        st = os.fstat(data.fileno())
        require(stat.S_ISREG(st.st_mode) and 0 < st.st_size <= maximum, "empty or oversized local file")
        raw = data.read(maximum + 1)
        require(len(raw) == st.st_size, "local file size changed during read")
        return raw


def load_tuning(path, inventory, *, device, precision="auto", sha256=None, lexicon_sha256=None):
    """Return only checked executor kwargs. Prefer an independently obtained SHA-256 in production."""
    plan = _verified_plan(path, inventory, device=device, precision=precision, sha256=sha256,
                          lexicon_sha256=lexicon_sha256)
    return dict(plan["results"][plan["selected"]]["options"])


def _verified_plan(path, inventory, *, device, precision, sha256, lexicon_sha256=None):
    raw = read_regular(path, 256 << 10)
    require(sha256 is None or (_hash(sha256) and digest(raw).hexdigest() == sha256),
            "unexpected tuning file SHA-256")
    plan = decode_request(raw)
    _keys(plan, ("schema", "model_id", "target", "policy", "results", "selected", "quality_approved", "digest"))
    stored = plan.pop("digest")
    require(_hash(stored) and fingerprint(plan) == stored and plan["schema"] == SCHEMA
            and plan["quality_approved"] is False, "invalid tuning plan")
    require(plan["model_id"] == inventory.model_id, "tuning model identity mismatch")
    require(isinstance(plan["target"], dict), "invalid tuning target")
    actual = target_for(device, precision, lexicon_sha256=lexicon_sha256,
                        graph_reference=plan["target"].get("baseline") == "graph")
    require(actual == plan["target"], "tuning target or runtime mismatch")
    chosen = select(actual, plan["policy"], plan["results"])
    require(type(plan["selected"]) is int and chosen is not None and chosen == plan["selected"],
            "no valid measured selection")
    return plan
