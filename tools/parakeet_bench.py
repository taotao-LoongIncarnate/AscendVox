"""Paired local, offline Parakeet trials. Run each engine in a clean process.

Only load trusted NeMo archives. The reference runtime may instantiate classes
named by their configuration. Keep all recordings, labels and reports private.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from dataclasses import asdict
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.wer import words
from tools.whisper_eval.long_form import distance

SCHEMA = "ascendvox.parakeet.offline.v1"
RATE = 16000
ENCODER_FUSIONS = {"fuse_norm": "npu_add_layer_norm", "fusion_attention": "npu_fusion_attention_layers"}
FIELDS = ("request_id", "path", "language", "source", "cluster", "reference")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_digest(path):
    """Bind an archive as-is or every regular file in one unpacked export."""
    if not path.is_dir():
        require(path.is_file() and path.suffix.lower() == ".nemo", "expected a local NeMo archive or directory")
        return file_sha(path)
    require(not path.is_symlink(), "linked model directory")
    entries = {}
    pending = [path]
    while pending:
        for child in pending.pop().iterdir():
            require(not child.is_symlink(), "linked model component")
            if child.is_dir():
                pending.append(child)
                continue
            require(child.is_file(), "unexpected model component")
            entries[child.relative_to(path).as_posix()] = file_sha(child)
    require({"model_config.yaml", "model_weights.ckpt"} <= entries.keys(), "incomplete unpacked NeMo export")
    return digest(["ascendvox.nemo.directory.v1", entries])


def write(path, value):
    with path.open("xb") as f:
        f.write(encoded(value) + b"\n")


def parse_json(text):
    def unique(pairs):
        row = dict(pairs)
        require(len(row) == len(pairs), "duplicate JSON key")
        return row

    def reject(value):
        raise ValueError("invalid JSON number " + value)

    return json.loads(text, object_pairs_hook=unique, parse_constant=reject)


def load(path):
    return parse_json(path.read_text(encoding="utf-8"))


def freeze(manifest):
    """Bind an ordered, path-independent set of clips and their references."""
    inputs, files, ids, signals = [], [], set(), set()
    with manifest.open(encoding="utf-8") as src:
        for n, line in enumerate(src, 1):
            row = parse_json(line)
            require(isinstance(row, dict) and all(isinstance(row.get(k), str) and row[k].strip() for k in FIELDS)
                    and words(row["reference"]), f"invalid or unlabeled input at line {n}")
            item = {k: row[k] for k in FIELDS if k != "path"}
            path = (manifest.parent / row["path"]).resolve(strict=True)
            require(path.is_file() and path.suffix.lower() == ".wav", "expected a local .wav file")
            with wave.open(str(path), "rb") as audio:
                require(audio.getparams()[:3] == (1, 2, RATE) and audio.getcomptype() == "NONE",
                        "expected 16 kHz mono PCM16 WAV")
                samples = audio.getnframes()
                require(samples > 0, "empty WAV")
                signal = hashlib.sha256()
                for start in range(0, samples, 65536):
                    count = min(samples-start, 65536)
                    pcm = audio.readframes(count)
                    require(len(pcm) == 2*count, "incomplete WAV")
                    signal.update(pcm)
            item.update(samples=samples, pcm_sha256=signal.hexdigest(), wav_sha256=file_sha(path))
            require(item["request_id"] not in ids and item["pcm_sha256"] not in signals,
                    "duplicate request ID or PCM within order")
            ids.add(item["request_id"])
            signals.add(item["pcm_sha256"])
            inputs.append(item)
            files.append(str(path))
    require(inputs, "empty manifest")
    return inputs, files


def disjoint(inputs, excluded):
    for key in ("request_id", "pcm_sha256", "cluster", "reference"):
        def values(rows):
            return {tuple(words(row[key])) if key == "reference" else row[key] for row in rows}

        require(values(inputs).isdisjoint(values(excluded)), "evaluation overlaps exclusion by " + key)


def integer_list(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    require(isinstance(value, (list, tuple)) and all(type(v) is int and v >= 0 for v in value),
            "expected a sequence of nonnegative integer decisions")
    return list(value)


def decoded(hyp, owner, blank_id):
    """Preserve lexical decisions and the native frame labels for CTC."""
    require(isinstance(hyp.text, str), "missing transcript")
    sequence = hyp.y_sequence
    raw = None
    if owner is None and getattr(sequence, "ndim", 1) == 2:
        # NeMo CTC transcribe returns trimmed frame log-probabilities here.
        require(sequence.shape[1] == blank_id + 1, "unexpected CTC blank or vocabulary")
        raw = integer_list(sequence.argmax(dim=-1))
        frames = [i for i, t in enumerate(raw) if t != blank_id and (i == 0 or t != raw[i-1])]
        ids, durations = [raw[i] for i in frames], None
    else:
        ids = integer_list(sequence)
        frames = getattr(hyp, "timestamp", None)
        if isinstance(frames, dict):
            frames = frames.get("timestep")
        durations = getattr(hyp, "duration" if owner else "token_duration", None)
        frames = integer_list(frames) if frames is not None and len(frames) else None
        durations = integer_list(durations) if durations is not None and len(durations) else None
    require(frames is None or (len(frames) == len(ids) and frames == sorted(frames)), "misaligned frames")
    require(durations is None or len(durations) == len(ids), "misaligned durations")
    result = dict(text=hyp.text, tokens=ids, frames=frames, durations=durations)
    if raw is not None:
        result["frame_argmax"] = raw
    if owner:
        if hasattr(hyp, "stop"):
            require(hyp.stop == "end_of_audio", "incomplete offline hypothesis")
            result["stop"] = hyp.stop
        route = asdict(hyp.execution)
        require(all(route[k] == owner[k] for k in ("family", "model_id", "precision", "device")),
                "wrong checkpoint or backend executed")
        result["execution"] = route
    return result


def matches_device(requested, actual):
    return actual == requested or (":" not in requested and actual.split(":")[0] == requested)


def native_decoding(net, requested):
    """Choose an exported head through NeMo's documented hybrid-model API."""
    if requested == "aux_ctc":
        require(hasattr(net, "ctc_decoding") and "aux_ctc" in net.cfg, "missing auxiliary CTC head")
        net.change_decoding_strategy(decoder_type="ctc", verbose=False)
        require(net.cur_decoder == "ctc", "failed to switch to auxiliary CTC")
        return requested, net.cfg.aux_ctc.decoding, net.ctc_decoding.blank_id
    cfg = net.cfg.decoding
    head = "ctc" if "joint" not in net.cfg else cfg.get("model_type") or ("tdt" if cfg.get("durations") else "rnnt")
    require(head in ("tdt", "rnnt", "ctc") and requested in (None, head), "requested head unavailable")
    return head, cfg, net.decoding.blank_id


def adapter(spec, stack, torch):
    model = spec["model"]
    device = spec["device"]
    if spec["engine"] == "nemo":
        from nemo.collections.asr.models import ASRModel

        options = {}
        if spec.get("unpacked"):
            from nemo.core.connectors.save_restore_connector import SaveRestoreConnector
            connector = SaveRestoreConnector()
            connector.model_extracted_dir = model
            options["save_restore_connector"] = connector
        net = ASRModel.restore_from(restore_path=model, map_location=torch.device("cpu"), **options).eval().to(device)
        param = next(net.parameters())
        require(param.dtype == torch.float32 and matches_device(device, str(param.device)), "wrong NeMo target")
        head, cfg, blank = native_decoding(net, spec["head"])
        family = "nemotron" if net.cfg.encoder.get("causal_downsampling") else "parakeet"
        require(family == spec["family"], "requested family differs from the restored model")
        route = dict(family=family, head=head, version=metadata.version("nemo_toolkit"), model_class=type(net).__name__,
                     device=str(param.device), precision=str(param.dtype), strategy=cfg.get("strategy"),
                     model_type=cfg.get("model_type"), max_symbols=(cfg.get("greedy") or {}).get("max_symbols"),
                     durations=list(cfg.get("durations") or []), blank_id=blank)
        require(route["strategy"] in ("greedy", "greedy_batch"), "only greedy NeMo decoding is paired")
        return net, dict(num_workers=0, verbose=False), route, None

    import ascendvox

    extras = dict(spec["options"])
    if "frontend" in spec:
        extras.update(frontend=spec["frontend"])
    if spec["kernel_requested"]:
        extras.update(kernel_dir=spec["kernel_dir"], expected_kernel_id=spec["expected_kernel_id"])
    if spec["pack_gates"]:
        extras.update(pack_gates=True)
    if spec.get("fuse_gates"):
        require(spec["pack_gates"] and spec["kernel_requested"], "gate fusion needs packing and a kernel")
        extras.update(fuse_gates=True)
    if spec.get("fuse_input"):
        require(spec["pack_gates"] and spec["kernel_requested"] and spec["head"] in (None, "tdt", "rnnt"),
                "input fusion needs packed gates, a kernel and a transducer")
        extras.update(fuse_input=True)
    interval = spec.get("replay_interval", 0)
    extras.update(device=device, precision=spec["precision"], profile=spec["profile"], head=spec["head"])
    if spec.get("tuning_id"):
        native = {k: extras[k] for k in ("kernel_dir", "expected_kernel_id") if k in extras}
        session = ascendvox.open_nemo(model, tuning=spec["tuning"], family=spec["family"], device=device,
                                      precision=spec["precision"], profile=spec["profile"], head=spec["head"],
                                      **native)
    elif interval:
        require(device.split(":")[0] == "npu" and spec["profile"] == "graph",
                "a replay interval requires the NPU graph profile")
        session = ascendvox.open_nemo(model, replay_interval=interval, **extras)
    else:
        session = ascendvox.open_model(spec["family"], model, **extras)
    net = stack.enter_context(session)
    owner = asdict(net.ref)
    require(owner["family"] == spec["family"] and owner["precision"] == spec["precision"]
            and matches_device(device, owner["device"]), "wrong AscendVox target")
    kernel_id = getattr(net, "kernel_id", None)
    packed = getattr(net.network.head, "gates_packed", False)
    require(spec["kernel_requested"] == bool(kernel_id) and spec["expected_kernel_id"] in (None, kernel_id),
            "requested and loaded kernels differ")
    require(spec["pack_gates"] == packed, "requested and active gate packing differ")
    fused = getattr(net, "gate", False)
    require(fused == spec.get("fuse_gates", False), "requested and active gate fusion differ")
    fused_input = getattr(net, "decision_input", False)
    require(fused_input == spec.get("fuse_input", False) and (not fused_input or net.network.kind in ("tdt", "rnnt")),
            "requested transducer input fusion unavailable")
    capacity = getattr(getattr(net, "graphs", None), "capacity", None)
    require("max_graphs" not in extras or capacity == extras["max_graphs"], "unexpected graph capacity")
    if spec["kernel_requested"]:
        decision = "decision_input" if fused_input else "decision"
        probes = (("depthwise", "ascendc_depthwise_silu"), ("causal_depthwise", "ascendc_causal9"),
                  (decision, "ascendc_" + decision), ("gate", "ascendc_lstm_gate"))
        spec["kernel_counts"] = [name for flag, name in probes if getattr(net, flag, False)]
        require(spec["kernel_counts"], "no active native kernel")
    frontend = getattr(net, "frontend", "stft")
    require(frontend == spec.get("frontend", "stft"), "requested and active frontends differ")
    active = getattr(net, "replay_interval", 0)
    require(active == interval and (not interval or net.network.kind in ("tdt", "rnnt")),
            "requested replay interval unavailable")
    route = dict(version=ascendvox.__version__, ref=owner, head=net.network.kind, replay_interval=active,
                 kernel_requested=spec["kernel_requested"], kernel_id=kernel_id, pack_gates=packed,
                 fuse_gates=fused, fuse_input=fused_input, max_graphs=capacity,
                 family=owner["family"], blank_id=net.vocab_size, frontend=frontend)
    if spec.get("tuning_id"):
        require(net.tuning_id == spec["tuning_id"] and net.default_batch == spec["batch_size"]
                and net.default_order == spec["whole_order"], "unexpected active tuning policy")
        route.update(tuning_id=net.tuning_id)
    for option in ENCODER_FUSIONS:
        enabled = getattr(net, option, False)
        require(enabled is extras.get(option, False), "unexpected encoder fusion")
        if enabled:
            route[option] = True
    if spec.get("whole_order") in ("compact", "balanced"):
        arch = net.network.arch
        spec["planner"] = route["planner"] = dict(hop=arch.frontend.hop, pad_to=arch.frontend.pad_to,
                                                   factor=arch.encoder.factor, quantum=net.frame_bucket,
                                                   slots=capacity // (2 if net.transducer else 1))
    require(spec["head"] in (None, route["head"]), "wrong AscendVox head")
    transcription = {"order": spec["whole_order"]} if spec.get("whole_order") else {}
    return net, transcription, route, owner


def physical_plan(samples, width, policy, planner=None):
    """Expected SDK groups, indexed in original input order. Timing is unavailable here."""
    indices = list(range(len(samples)))
    if policy in ("duration", "throughput", "compact", "balanced"):
        indices.sort(key=lambda index: -samples[index])
    if policy in ("compact", "balanced"):
        from models.fastconformer.orders import balanced_order, compact_order
        require(type(planner) is dict and set(planner) == {"hop", "pad_to", "factor", "quantum", "slots"}
                and all(type(v) is int for v in planner.values()) and 0 < planner["hop"] <= min(samples)
                and 0 <= planner["pad_to"] <= 4096 and planner["factor"] in (2, 4, 8, 16)
                and 1 <= planner["quantum"] <= 2048 and 0 <= planner["slots"] <= 128, "invalid planner")
        plan = balanced_order if policy == "balanced" else compact_order
        groups, targets = plan(samples, indices, width, **planner)
        return [dict(rows=len(group), indices=group, physical_mel_frames=len(group)*target*planner["factor"])
                for group, target in zip(groups, targets, strict=True)]
    return [dict(rows=len(group), indices=group)
            for i in range(0, len(indices), width) if (group := indices[i:i+width])]


def observe_batches(spec, replies):
    """One distinct shared Execution object per actual AscendVox batch."""
    groups = physical_plan(spec["sample_counts"], spec["batch_size"], spec["whole_order"], spec.get("planner"))
    seen = set()
    for group in groups:
        indices = group["indices"]
        receipt = replies[indices[0]].execution
        require(id(receipt) not in seen and all(replies[i].execution is receipt for i in indices),
                "physical batch evidence differs from the SDK plan")
        if "physical_mel_frames" in group:
            require(receipt.counts.get("physical_mel_frames") == group["physical_mel_frames"]
                    and receipt.counts.get("planned_bucket_batches") == 1, "physical padding differs from plan")
        seen.add(id(receipt))
    return groups


def check_input_kernel(counts):
    native = counts.get("ascendc_decision_input")
    decoded = counts.get("decoder_decision_input_calls")
    require(type(native) is int and type(decoded) is int and native == decoded > 0
            and counts.get("ascendc_decision", 0) == 0,
            "missing or inconsistent decision input calls")


def check_encoder_fusions(options, counts):
    for option, counter in ENCODER_FUSIONS.items():
        value = counts.get(counter, 0)
        require(type(value) is int and value >= 0 and (value > 0) is options.get(option, False),
                "wrong encoder fusion counts for " + option)


def trial(spec, api, owner, blank_id, sync, sink):
    """Time one resident order through final output, including tail and failures."""
    start = perf_counter_ns()
    whole = spec.get("whole_order")
    width = len(spec["files"]) if whole else spec["batch_size"]
    batches, calls = [], []
    for pos in range(0, len(spec["files"]), width):
        batch = spec["files"][pos:pos+width]
        before = perf_counter_ns()
        try:
            replies = list(api(batch))
            require(len(replies) == len(batch), "SDK output count mismatch")
            results = [decoded(h, owner, blank_id) for h in replies]
            if owner:
                for result in results:
                    check_encoder_fusions(spec.get("options", {}), result["execution"]["counts"])
            if owner and spec.get("frontend") == "dft":
                require(all(r["execution"]["counts"].get("dft_batches", 0) > 0 for r in results),
                        "requested DFT frontend did not execute")
            if owner and spec.get("replay_interval"):
                require(all(r["execution"]["counts"].get("decoder_borrowed_blocks", 0) > 0 for r in results),
                        "requested decoder graph replay did not execute")
            if owner and spec.get("fuse_input"):
                for result in results:
                    check_input_kernel(result["execution"]["counts"])
            if owner and spec.get("kernel_requested"):
                require(all(r["execution"]["counts"].get(key, 0) > 0
                            for r in results for key in spec["kernel_counts"]),
                        "requested kernel did not execute")
            if owner and spec["profile"] != "auto":
                require(all(r["execution"]["profile"] == spec["profile"] for r in results),
                        "explicit profile not executed")
            if owner and whole:
                batches = observe_batches(spec, replies)
        except Exception as exc:
            # No partial batch receives credit when mapping rows is uncertain.
            message = str(exc).replace(spec["kernel_dir"], "<kernel>") if spec.get("kernel_dir") else str(exc)
            results = [dict(error=type(exc).__name__, message=message[:512]) for _ in batch]
        sync()
        latency = perf_counter_ns() - before
        for i, result in enumerate(results):
            result["request_id"] = spec["ids"][pos+i]
            sink.write(encoded(result)+b"\n")
        sink.flush()
        calls.append(dict(rows=len(batch), latency_ns=latency))
    elapsed = perf_counter_ns() - start
    if whole:
        return dict(order_ns=elapsed, sdk_calls=calls, batches=batches)
    return dict(order_ns=elapsed, batches=calls)


def internal_format():
    import torch_npu

    value = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    if isinstance(value, bytes):
        value = value.decode("ascii")
    require(value in ("", "enable", "disable"), "unrecognized internal format")
    return value


def accelerator(spec, torch):
    """Select the actual card in this private worker before the first model allocation."""
    kind, _, index = spec["device"].partition(":")
    if kind == "cpu":
        return None, None, {}
    if kind == "npu":
        import torch_npu  # Registers torch.npu, including when backend autoload is disabled.
    backend = getattr(torch, kind)
    idx = int(index or "0")
    require(backend.is_available() and idx < backend.device_count(), "accelerator unavailable")
    backend.set_device(idx)
    require(backend.current_device() == idx, "accelerator index mismatch")
    if kind == "npu":
        switches = ((backend.matmul, "allow_hf32"), (backend.conv, "allow_hf32"))
        details = dict(torch_npu=metadata.version("torch-npu"),
                       allow_internal_format_before=internal_format())
    else:
        switches = ((torch.backends.cuda.matmul, "allow_tf32"), (torch.backends.cudnn, "allow_tf32"))
        details = dict(cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    for operation, (module, flag) in zip(("matmul", "conv"), switches, strict=True):
        if spec["precision"] == "float32":
            setattr(module, flag, False)
            require(getattr(module, flag) is False, "reduced precision enabled in FP32 trial")
        details[operation+"_"+flag] = getattr(module, flag)
    return backend, idx, details


def check_startup_gc(settings, context):
    enabled = settings.get("freeze_startup", False)
    require(type(enabled) is bool and enabled == ("startup_gc" in context), "inconsistent startup GC")
    if enabled:
        receipt = context["startup_gc"]
        require(type(receipt) is dict and set(receipt) == {"objects", "elapsed_ns", "collected"}
                and all(type(v) is int and v >= int(k != "collected") for k, v in receipt.items()),
                "invalid startup GC receipt")


def worker(folder):
    """This process receives audio paths and IDs only, with no reference labels."""
    spec = load(folder / "spec.json")
    require(spec["tool_sha256"] == file_sha(Path(__file__)), "worker source changed")
    start = perf_counter_ns()
    import torch

    torch.set_num_threads(spec["threads"])
    backend, idx, details = accelerator(spec, torch)
    with ExitStack() as stack:
        model, options, route, owner = adapter(spec, stack, torch)
        if backend:
            def sync():
                backend.synchronize(idx)
        else:
            def sync():
                pass
        sync()
        startup = {}
        if spec.get("freeze_startup"):
            from serving.worker_gc import freeze_startup
            startup["startup_gc"] = stack.enter_context(freeze_startup())
        load_ns = perf_counter_ns() - start

        def api(batch):
            return model.transcribe(batch, batch_size=spec["batch_size"], return_hypotheses=True, **options)

        with (folder/"outputs.jsonl").open("xb") as sink:
            runs = [trial(spec, api, owner, route.get("blank_id"), sync, sink) for _ in range(spec["runs"])]
        device = dict(torch=torch.__version__, python=platform.python_version(), platform=platform.platform(),
                      threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                      affinity=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)
        device["matmul_precision"] = torch.get_float32_matmul_precision()
        if backend:
            if "torch_npu" in details:
                details.update(allow_internal_format_after=internal_format(),
                               engine_allow_internal_format=getattr(model, "allow_internal_format", None))
            device.update(details, device_name=backend.get_device_name(idx), device_index=idx,
                          peak_allocated_bytes=backend.max_memory_allocated(idx),
                          peak_reserved_bytes=backend.max_memory_reserved(idx))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    device.update(peak_rss_bytes=usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                  user_cpu_s=usage.ru_utime, system_cpu_s=usage.ru_stime)
    write(folder / "worker.json", dict(load_ns=load_ns, environment=device, route=route, runs=runs, **startup))


def apply_tuning(args):
    """Bind the policy once, while keeping hardware and executable trust explicit."""
    from sdk.nvidia_tuning import resolve

    require(args.engine == "ascendvox", "offline tuning requires AscendVox")
    doc, pin, options = resolve(args.tuning)
    require(args.family == doc["family"] and args.head in (None, doc["kind"])
            and args.device == doc["device"] and args.precision == doc["precision"]
            and args.threads == doc["environment"]["threads"] and args.profile in ("auto", options["profile"])
            and args.batch_size in (None, doc["batch_size"]) and args.whole_order in (None, doc["order"])
            and (args.kernel_dir is not None) == doc["needs_kernel"]
            and (args.expected_kernel_id is None or args.expected_kernel_id == doc["kernel_id"]),
            "requested target, batch, or kernel conflicts with tuning")
    require(not doc["language"], "this benchmark does not supply a language prompt")
    require(args.frontend is args.decoder is args.frame_bucket is args.block_size is args.max_graphs is None
            and not (args.pack_gates or args.fuse_gates or args.fuse_input or args.replay_interval or
                     args.fuse_norm or args.fusion_attention), "tuning controls all kernel and frontend choices")
    args.batch_size, args.whole_order, args.head = doc["batch_size"], doc["order"], doc["kind"]
    for key in ("profile", "frame_bucket", "max_graphs", "frontend", "pack_gates", "fuse_gates", "fuse_input",
                "replay_interval", "fuse_norm", "fusion_attention"):
        if key in options:
            setattr(args, key, options[key])
    return dict(doc, plan_id=pin)


def run(args):
    require(args.model.is_dir() or (args.model.is_file() and args.model.suffix.lower() == ".nemo"),
            "use one trusted .nemo checkpoint or unpacked directory")
    if args.model.is_dir():
        require(not args.output.resolve().is_relative_to(args.model.resolve()), "keep output outside the model")
    plan = apply_tuning(args) if args.tuning else None
    if args.batch_size is None:
        args.batch_size = 4
    require(min(args.batch_size, args.runs, args.threads, args.timeout_s) > 0, "positive counts required")
    options = {k: getattr(args, k) for k in ("decoder", "block_size", "frame_bucket", "max_graphs")
               if getattr(args, k) is not None}
    options.update({k: True for k in ENCODER_FUSIONS if getattr(args, k)})
    if args.engine == "nemo":
        require(args.whole_order in (None, "fifo"), "NeMo whole-order input must be fifo")
        require(not options and not args.frontend and not args.kernel_dir and not args.expected_kernel_id
                and not args.pack_gates and not args.fuse_gates and not args.fuse_input and not args.replay_interval,
                "frontend, decoder, bucket and kernel options are AscendVox-only")
        require(args.precision == "float32" and args.profile == "auto", "NeMo reference uses default FP32 greedy")
        require(re.fullmatch(r"cpu|cuda(:[0-9]+)?", args.device), "NeMo target must be cpu or cuda")
    else:
        require(re.fullmatch(r"cpu|npu(:[0-9]+)?", args.device), "AscendVox target must be cpu or npu")
    if any(k in options for k in ENCODER_FUSIONS):
        require(args.device.split(":")[0] == "npu" and args.precision == "float16" and args.profile != "eager",
                "encoder fusion needs packed or graph execution on an FP16 NPU")
    if args.whole_order in ("compact", "balanced"):
        require(args.device.split(":")[0] == "npu" and args.profile == "graph",
                "compact and balanced orders require an explicit Ascend graph profile")
    if args.max_graphs is not None:
        require(1 <= args.max_graphs <= 128, "max_graphs must be in 1..128")
    if args.fuse_gates or args.fuse_input:
        require(args.pack_gates and args.kernel_dir, "fusion requires --pack-gates and --kernel-dir")
    if args.fuse_input:
        require(args.head in (None, "tdt", "rnnt"), "--fuse-input requires a transducer head")
    if args.replay_interval:
        require(args.device.split(":")[0] == "npu" and args.profile == "graph"
                and args.head in (None, "tdt", "rnnt"), "replay requires an NPU transducer graph")
    if args.expected_kernel_id is not None:
        require(args.kernel_dir and re.fullmatch("[0-9a-f]{64}", args.expected_kernel_id),
                "expected a trusted kernel directory and lower-case SHA-256")
    tool_sha = file_sha(Path(__file__))
    model_sha = model_digest(args.model)
    require(not args.expect_sha256 or model_sha == args.expect_sha256, "unexpected NeMo export digest")
    inputs, files = freeze(args.manifest)
    excluded = []
    for path in args.exclude:
        other, _ = freeze(path)
        disjoint(inputs, other)
        excluded.append(digest(other))
    settings = {k: getattr(args, k) for k in ("engine", "device", "precision", "profile", "batch_size",
                                             "runs", "threads", "deployment")}
    settings.update(family=args.family, head=args.head, options=options,
                    kernel_requested=args.kernel_dir is not None, pack_gates=args.pack_gates,
                    replay_interval=args.replay_interval, fuse_gates=args.fuse_gates, fuse_input=args.fuse_input)
    if args.model.is_dir():
        settings["unpacked"] = True
    if args.frontend is not None:
        settings.update(frontend=args.frontend)
    if args.whole_order:
        settings.update(whole_order=args.whole_order)
    if args.freeze_startup:
        settings["freeze_startup"] = True
    if plan:
        settings["tuning_id"] = plan["plan_id"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1")
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp)
        write(folder/"spec.json", dict(settings, model=str(args.model.resolve()), files=files, tool_sha256=tool_sha,
                                       tuning=plan,
                                       kernel_dir=str(args.kernel_dir.absolute()) if args.kernel_dir else None,
                                       expected_kernel_id=args.expected_kernel_id,
                                       sample_counts=[r["samples"] for r in inputs],
                                       ids=[r["request_id"] for r in inputs]))
        begin = perf_counter_ns()
        subprocess.run([sys.executable, "-I", "-B", __file__, "_worker", tmp],
                       env=env, check=True, timeout=args.timeout_s)
        process_ns = perf_counter_ns() - begin
        report = load(folder/"worker.json")
        with (folder/"outputs.jsonl").open(encoding="utf-8") as src:
            for record in report["runs"]:
                record["results"] = [parse_json(next(src, "")) for _ in inputs]
            require(next(src, None) is None, "extra responses")
    require((inputs, files) == freeze(args.manifest) and model_sha == model_digest(args.model),
            "input or model changed during transcription")
    report.update(schema=SCHEMA, tool_sha256=tool_sha, settings=settings, model_sha256=model_sha,
                  inputs=inputs, order_sha256=digest(inputs), excluded_orders=excluded, process_ns=process_ns)
    report["summary"] = summarize(report)
    report["report_sha256"] = digest(report)
    return report


def errors(item, result):
    # A failed call is scored as the empty hypothesis. Count it separately
    # from a successful, empty transcript and preserve it in both denominators.
    ref = words(item["reference"])
    hyp = words(result.get("text", ""))
    a, b = "".join(ref), "".join(hyp)
    return dict(words=len(ref), characters=len(a), word_errors=distance(ref, hyp), char_errors=distance(a, b),
                failed=int("error" in result), empty=int("error" not in result and not hyp))


def quality(pairs):
    rows = [errors(item, result) for item, result in pairs]
    totals = {key: sum(row[key] for row in rows) for key in rows[0]}
    return dict(totals, clips=len(rows), wer=totals["word_errors"]/totals["words"],
                cer=totals["char_errors"]/totals["characters"])


def throughput(samples, elapsed_ns):
    return samples * 1_000_000_000 / (RATE * elapsed_ns)


def timing(inputs, runs):
    if not runs:
        return None
    good, nonempty, failed, empty = 0, 0, 0, 0
    for record in runs:
        for item, result in zip(inputs, record["results"], strict=True):
            if "error" in result:
                failed += 1
                continue
            good += item["samples"]
            if words(result["text"]):
                nonempty += item["samples"]
            else:
                empty += 1
    ns = sum(r["order_ns"] for r in runs)
    whole = "sdk_calls" in runs[0]
    field = "sdk_calls" if whole else "batches"
    latency = sorted(b["latency_ns"] for r in runs for b in r[field])
    prefix = "sdk_call" if whole else "batch"
    result = dict(planned=len(inputs)*len(runs), completed_seconds=good/RATE, failed=failed, empty=empty,
                  wall_ns=ns, completed_rtfx=throughput(good, ns), nonempty_rtfx=throughput(nonempty, ns))
    result[prefix+"_count"] = len(latency)
    for name, q in (("p50", .5), ("p95", .95), ("max", 1.)):
        result[f"{prefix}_{name}_ms"] = latency[math.ceil(q*len(latency))-1]/1e6
    if whole:
        physical = sum(len(r["batches"]) for r in runs) if all(r["batches"] for r in runs) else None
        result.update(physical_batch_count=physical, batch_count=physical,
                      batch_p50_ms=None, batch_p95_ms=None, batch_max_ms=None)
    return result


def summarize(report):
    inputs, runs = report["inputs"], report["runs"]
    first = runs[0]["results"]
    drift = sum(any(record["results"][i].get(k) != initial.get(k)
                    for record in runs[1:] for k in ("error", "text", "tokens", "frames", "durations"))
                for i, initial in enumerate(first))
    total = timing(inputs, runs)
    return dict(unique_clips=len(inputs), clusters=len({x["cluster"] for x in inputs}),
                audio_seconds=sum(x["samples"] for x in inputs)/RATE, unstable_clips=drift,
                first_quality=quality(zip(inputs, first, strict=True)), first_order=timing(inputs, runs[:1]),
                hot_orders=timing(inputs, runs[1:]), all_orders=total,
                process_completed_rtfx=total["completed_seconds"]*1e9/report["process_ns"])


def valid_sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def reported_head(doc):
    """Use observed heads, including native receipts predating the head field."""
    route, settings = doc["route"], doc["settings"]
    requested = settings.get("head")
    head = route.get("head")
    old = route.get("model_type")
    choices = ("tdt", "rnnt", "ctc", "aux_ctc")
    if settings["engine"] == "nemo":
        if old in choices:
            require(head in (None, old) or (head, old) == ("aux_ctc", "ctc"), "prediction head mismatch")
            head = head or old
        if head is None:
            model = route.get("model_class")
            if model == "EncDecCTCModelBPE":
                head = "ctc"
            elif model in ("EncDecRNNTBPEModel", "EncDecRNNTBPEModelWithPrompt") and "durations" in route:
                head = "tdt" if route["durations"] else "rnnt"
    require((head is None or head in choices) and requested in (None, head), "unexpected prediction head")
    return head


def verify_identity(doc):
    require(type(doc["settings"].get("unpacked", False)) is bool, "invalid unpacked source flag")
    require(valid_sha256(doc.get("model_sha256")) and isinstance(doc.get("excluded_orders"), list)
            and all(map(valid_sha256, doc["excluded_orders"])), "model or exclusion digest mismatch")
    for field in ("tool_sha256", "bench_sha256"):
        require(field not in doc or valid_sha256(doc[field]), "invalid tool digest")
    for row in doc["inputs"]:
        require(isinstance(row, dict) and type(row.get("samples")) is int and row["samples"] > 0
                and all(isinstance(row.get(k), str) and row[k].strip() for k in FIELDS if k != "path")
                and words(row["reference"]) and valid_sha256(row.get("wav_sha256"))
                and valid_sha256(row.get("pcm_sha256")), "invalid input metadata")


def verify(doc):
    checksum = doc.get("report_sha256")
    require(checksum == digest({k: v for k, v in doc.items() if k != "report_sha256"}), "run digest mismatch")
    require(doc["schema"] == SCHEMA, "wrong run schema")
    inputs, runs = doc["inputs"], doc["runs"]
    require(inputs and digest(inputs) == doc["order_sha256"], "unbound inputs")
    verify_identity(doc)
    ids = [x["request_id"] for x in inputs]
    require(len(set(ids)) == len(inputs) == len({x["pcm_sha256"] for x in inputs}), "duplicate recording")
    settings = doc["settings"]
    check_startup_gc(settings, doc)
    if "startup_gc" in doc:
        require(doc["load_ns"] >= doc["startup_gc"]["elapsed_ns"], "startup GC not included in load")
    require(settings["engine"] in ("ascendvox", "nemo") and
            all(type(settings[k]) is int and settings[k] > 0 for k in ("batch_size", "threads", "runs")),
            "invalid run settings")
    family = settings.get("family", "parakeet")
    require(family in ("parakeet", "nemotron") and doc["route"].get("family", family) == family,
            "unexpected model family")
    reported_head(doc)
    if "tuning_id" in settings or "tuning_id" in doc["route"]:
        require(settings["engine"] == "ascendvox" and settings.get("whole_order")
                and isinstance(settings.get("tuning_id"), str) and re.fullmatch("[0-9a-f]{64}", settings["tuning_id"])
                and settings["tuning_id"] == doc["route"].get("tuning_id"), "tuning policy mismatch")
    for key in ENCODER_FUSIONS:
        value = settings.get("options", {}).get(key, False)
        require(type(value) is bool and value is doc["route"].get(key, False)
                and (not value or settings["engine"] == "ascendvox" and settings["device"].split(":")[0] == "npu"
                     and settings["precision"] == "float16" and settings["profile"] != "eager"),
                "invalid encoder fusion route")
    capacity = settings.get("options", {}).get("max_graphs")
    if capacity is not None:
        require(settings["engine"] == "ascendvox" and type(capacity) is int and 1 <= capacity <= 128
                and doc["route"].get("max_graphs") == capacity, "graph capacity mismatch")
    fused = settings.get("fuse_gates", False)
    require(type(fused) is bool and doc["route"].get("fuse_gates", False) is fused, "gate fusion mismatch")
    fused_input = settings.get("fuse_input", False)
    require(type(fused_input) is bool and doc["route"].get("fuse_input", False) is fused_input
            and (not fused_input or doc["route"].get("head") in ("tdt", "rnnt")), "input fusion mismatch")
    if fused or fused_input:
        require(settings["engine"] == "ascendvox" and settings.get("pack_gates") and settings.get("kernel_requested")
                and doc["route"].get("pack_gates") and doc["route"].get("kernel_id"), "missing packed gate kernel")
    frontend = settings.get("frontend", "stft")
    require(frontend in ("stft", "dft") and doc["route"].get("frontend", "stft") == frontend
            and ("frontend" not in settings or settings["engine"] == "ascendvox"), "frontend mismatch")
    interval = settings.get("replay_interval", 0)
    require(type(interval) is int and 0 <= interval <= 8 and doc["route"].get("replay_interval", 0) == interval,
            "replay interval mismatch")
    if interval:
        require(settings["engine"] == "ascendvox" and settings["device"].split(":")[0] == "npu"
                and settings["profile"] == "graph" and doc["route"]["head"] in ("tdt", "rnnt"),
                "replay requires an NPU transducer graph")
    if settings["engine"] == "ascendvox":
        owner = doc["route"]["ref"]
        require(owner["family"] == family and settings["precision"] == owner["precision"]
                and matches_device(settings["device"], owner["device"]), "unexpected AscendVox owner")
    require(len(runs) == settings["runs"] > 0, "incomplete run")
    width = settings["batch_size"]
    whole = settings.get("whole_order")
    require(whole in (None, "fifo", "duration", "throughput", "compact", "balanced")
            and (settings["engine"] == "ascendvox" or whole in (None, "fifo")), "invalid order policy")
    planner = doc["route"].get("planner")
    if whole in ("compact", "balanced"):
        graphs = doc["route"].get("max_graphs")
        head = doc["route"].get("head")
        require(settings["device"].split(":")[0] == "npu" and settings["profile"] == "graph"
                and head in ("tdt", "rnnt", "ctc", "aux_ctc") and type(graphs) is int and 1 <= graphs <= 128
                and type(planner) is dict and planner.get("slots") == graphs // (2 if head in ("tdt", "rnnt") else 1)
                and planner.get("quantum") == settings.get("options", {}).get("frame_bucket", 32),
                "inconsistent graph planning settings")
    else:
        require(planner is None, "unexpected graph plan")
    sizes = [min(width, len(inputs) - i) for i in range(0, len(inputs), width)]
    for record in runs:
        rows = record["results"]
        require([r["request_id"] for r in rows] == ids, "misaligned results")
        require(("sdk_calls" in record) == bool(whole), "wrong timing scope")
        calls = record["sdk_calls"] if whole else record["batches"]
        require([c["rows"] for c in calls] == ([len(inputs)] if whole else sizes), "unexpected batch plan")
        require(all(c["latency_ns"] > 0 for c in calls)
                and record["order_ns"] >= sum(c["latency_ns"] for c in calls), "impossible order timing")
        if whole:
            failed = sum("error" in r for r in rows)
            require(failed in (0, len(rows)), "partial SDK order reported as complete")
            visible = settings["engine"] == "ascendvox" and not failed
            expected = physical_plan([x["samples"] for x in inputs], width, whole, planner) if visible else []
            require(record["batches"] == expected, "unexpected physical batch layout")
            for group in expected:
                executions = [rows[i]["execution"] for i in group["indices"]]
                require(all(e == executions[0] for e in executions), "inconsistent physical batch evidence")
                if whole in ("compact", "balanced"):
                    counts = executions[0]["counts"]
                    require(counts.get("planned_bucket_batches") == 1
                            and counts.get("physical_mel_frames") == group["physical_mel_frames"],
                            "inconsistent physical padding evidence")
        for result in record["results"]:
            if "error" in result:
                require(set(result) == {"request_id", "error", "message"}, "ambiguous failure")
                continue
            require(isinstance(result["text"], str), "missing text")
            ids_ = integer_list(result["tokens"])
            for key in ("frames", "durations"):
                if result[key] is not None:
                    require(len(integer_list(result[key])) == len(ids_), "misaligned " + key)
            if settings["engine"] == "ascendvox":
                owner, actual = doc["route"]["ref"], result["execution"]
                check_encoder_fusions(settings.get("options", {}), actual["counts"])
                if fused_input:
                    check_input_kernel(actual["counts"])
                if fused:
                    require(actual["counts"].get("ascendc_lstm_gate", 0) > 0, "missing LSTM gate kernel execution")
                if frontend == "dft":
                    require(actual["counts"].get("dft_batches", 0) > 0, "missing DFT frontend execution")
                if interval:
                    require(actual["counts"].get("decoder_borrowed_blocks", 0) > 0, "missing decoder graph replay")
                require(all(actual[k] == owner[k] for k in ("family", "model_id", "device", "precision"))
                        and settings["profile"] in ("auto", actual["profile"]), "execution does not match owner")
    require(doc["process_ns"] >= doc["load_ns"] + sum(r["order_ns"] for r in runs), "impossible process timing")
    require(doc["summary"] == summarize(doc), "inconsistent summary")


def group_stats(rows):
    a = quality((item, base) for item, base, _ in rows)
    b = quality((item, candidate) for item, _, candidate in rows)
    good = [(x, y) for _, x, y in rows if "error" not in x and "error" not in y]
    return dict(baseline=a, candidate=b, paired=len(good), clusters=len({r[0]["cluster"] for r in rows}),
                delta_wer_pp=100*(b["wer"]-a["wer"]), delta_cer_pp=100*(b["cer"]-a["cer"]),
                text_differences=sum(x["text"] != y["text"] for x, y in good),
                normalized_differences=sum(words(x["text"]) != words(y["text"]) for x, y in good),
                token_differences=sum(x["tokens"] != y["tokens"] for x, y in good))


def replay_checks(doc, paired_runs):
    """Within-arm drift is distinct from cross-arm output equality."""
    first = doc["runs"][0]["results"]
    result = []
    for i, order in enumerate(doc["runs"]):
        rows = order["results"]
        both = [(x, y) for x, y in zip(first, rows, strict=True) if "error" not in x and "error" not in y]
        differences = {name: sum(x[name] != y[name] for x, y in both)
                       for name in ("text", "tokens", "frames", "durations")}
        result.append(dict(run=i, paired=i < paired_runs, failed=sum("error" in y for y in rows),
                           empty=sum("error" not in y and not words(y["text"]) for y in rows),
                           error_changes=sum(x.get("error") != y.get("error")
                                             for x, y in zip(first, rows, strict=True)),
                           changes_from_first=differences))
    return result


def delivery_checks(result, require_exact):
    summary = result["all_runs"]
    arms = (result["baseline"], result["candidate"])
    complete = not any(arm["unpaired_runs"] for arm in arms)
    nonempty = not any(row["failed"] or row["empty"] for arm in arms for row in arm["replays"])
    common = (summary["paired"] == summary["planned"] and not summary["empty_either"]
              and not summary["text_differences"] and not summary["token_differences"])
    return dict(fully_paired=complete, all_orders_nonempty=nonempty, paired_raw_exact=common,
                exact_all_orders=complete and common, require_exact=require_exact,
                failed=not nonempty or require_exact and not (complete and common))


def compare(base, candidate):
    for doc in (base, candidate):
        verify(doc)
    for key in ("model_sha256", "order_sha256", "excluded_orders"):
        require(base[key] == candidate[key], key + " mismatch")
    require(base["settings"].get("unpacked", False) == candidate["settings"].get("unpacked", False),
            "export format mismatch")
    # Whole-order sweeps keep exact audio pairing even when their physical
    # grouping or invocation count differs. Do not derive like-for-like costs.
    allow_sweep = any(d["settings"].get("whole_order") for d in (base, candidate))
    changed = [k for k in ("runs", "batch_size", "threads", "whole_order")
               if base["settings"].get(k) != candidate["settings"].get(k)]
    if changed and not allow_sweep:
        raise ValueError(changed[0] + " mismatch")
    paired_runs = min(len(base["runs"]), len(candidate["runs"]))
    require(base["settings"].get("family", "parakeet") == candidate["settings"].get("family", "parakeet"),
            "family mismatch")
    require(reported_head(base) == reported_head(candidate), "prediction head mismatch")
    require(candidate["settings"]["engine"] == "ascendvox", "candidate must use AscendVox")
    inputs = base["inputs"]
    rows = list(zip(inputs, base["runs"][0]["results"], candidate["runs"][0]["results"], strict=True))
    groups = {}
    for key in ("language", "source", "duration"):
        parts = {}
        for row in rows:
            if key == "duration":
                length = row[0]["samples"]/RATE
                name = "<5s" if length < 5 else "5-15s" if length <= 15 else "15-30s" if length <= 30 else ">30s"
            else:
                name = row[0][key]
            parts.setdefault(name, []).append(row)
        groups[key] = {name: group_stats(items) for name, items in parts.items()}

    differences = []
    totals = dict(planned=len(inputs)*paired_runs, paired=0, empty_either=0, paired_nonempty_samples=0,
                  text_differences=0, token_differences=0, normalized_differences=0,
                  frames_compared=0, frames_differences=0, durations_compared=0, durations_differences=0)
    for turn, (x, y) in enumerate(zip(base["runs"][:paired_runs], candidate["runs"][:paired_runs], strict=True)):
        for item, a, b in zip(inputs, x["results"], y["results"], strict=True):
            changes = {}
            if "error" in a or "error" in b:
                changes["failures"] = [a.get("error"), b.get("error")]
            else:
                totals["paired"] += 1
                if not words(a["text"]) or not words(b["text"]):
                    totals["empty_either"] += 1
                    changes["empty"] = True
                else:
                    totals["paired_nonempty_samples"] += item["samples"]
                if a["text"] != b["text"]:
                    totals["text_differences"] += 1
                    changes["raw_text"] = True
                    totals["normalized_differences"] += int(words(a["text"]) != words(b["text"]))
                if a["tokens"] != b["tokens"]:
                    totals["token_differences"] += 1
                    changes["first_token_index"] = next(
                        (i for i, pair in enumerate(zip(a["tokens"], b["tokens"])) if pair[0] != pair[1]),
                        min(len(a["tokens"]), len(b["tokens"])))
                else:
                    for key in ("frames", "durations"):
                        if a[key] is not None and b[key] is not None:
                            totals[key+"_compared"] += 1
                            if a[key] != b[key]:
                                changes[key] = True
                                totals[key+"_differences"] += 1
            if changes:
                differences.append(dict(run=turn, request_id=item["request_id"], **changes))

    def arm(doc):
        return dict(report_sha256=doc["report_sha256"], settings=doc["settings"], route=doc["route"],
                    summary=doc["summary"], environment=doc["environment"], load_ns=doc["load_ns"],
                    process_ns=doc["process_ns"], unpaired_runs=len(doc["runs"])-paired_runs,
                    replays=replay_checks(doc, paired_runs),
                    paired_nonempty_rtfx=None if changed else throughput(
                        totals["paired_nonempty_samples"], doc["summary"]["all_orders"]["wall_ns"]))

    return dict(schema=SCHEMA+".comparison", model_sha256=base["model_sha256"], order_sha256=base["order_sha256"],
                same_tool=bool(base.get("tool_sha256")) and base["tool_sha256"] == candidate.get("tool_sha256"),
                quality_only=bool(changed), unmatched_settings=changed, paired_runs=paired_runs,
                baseline=arm(base), candidate=arm(candidate), first_quality=group_stats(rows), groups=groups,
                all_runs=totals, differences=differences)


def frame_rules(config, head=None):
    """Read the same centered Mel and depthwise strides using only scalar metadata."""
    p, e = config["preprocessor"], config["encoder"]
    rate = p.get("sample_rate", config.get("sample_rate"))
    require(type(rate) is int and rate == RATE == config.get("sample_rate", rate),
            "input sample rate differs from checkpoint")
    require(not p.get("exact_pad") and not p.get("snip_edges") and p.get("frame_splicing", 1) == 1
            and e.get("subsampling") == "dw_striding" and not e.get("reduction"),
            "unsupported frame geometry")

    def samples(key):
        value = p.get("n_"+key)
        if value is None:
            seconds = p.get(key)
            require(type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0,
                    "invalid analysis window or stride")
            value = int(seconds * rate)
        require(type(value) is int and value > 0, "invalid analysis sample count")
        return value

    hop, window = samples("window_stride"), samples("window_size")
    fft = p.get("n_fft")
    if fft is None:
        fft = 1 << (window - 1).bit_length()
    factor, causal = e["subsampling_factor"], e.get("causal_downsampling", False)
    require(type(fft) is int and fft >= window and not fft % 2 and type(causal) is bool
            and type(factor) is int and factor >= 2 and not factor & (factor-1), "invalid FFT or subsampling")
    decoding = config.get("decoding") or {}
    primary = "ctc" if "joint" not in config else (
        decoding.get("model_type") or ("tdt" if decoding.get("durations") else "rnnt"))
    hybrid = config.get("target", config.get("_target_", "")).split(".")[-1] == "EncDecHybridRNNTCTCBPEModel"
    head = primary if head is None else head
    require(primary in ("ctc", "tdt", "rnnt") and
            (head == primary or head == "aux_ctc" and hybrid and config.get("aux_ctc")),
            "prediction head not in the archive")
    limit, table = 1, []
    if head in ("tdt", "rnnt"):
        greedy = decoding.get("greedy") or {}
        limit = greedy.get("max_symbols")
        if limit is None:
            limit = greedy.get("max_symbols_per_step")
        require(type(limit) is int and limit > 0, "unknown or invalid per-frame symbol cap")
        table = integer_list(decoding.get("durations") or [])
        require((head == "tdt") == bool(table) and len(table) == len(set(table)), "invalid duration table")
    return dict(head=head, sample_rate=rate, hop_samples=hop, n_fft=fft, subsampling_factor=factor,
                causal=causal, max_symbols=limit, durations=table)


def frame_count(rules, samples):
    # NeMo masks the additional centered STFT frame before length propagation.
    length = samples // rules["hop_samples"]
    require(length > 0, "missing valid Mel frames")
    for _ in range(rules["subsampling_factor"].bit_length() - 1):
        length = length // 2 + 1 if rules["causal"] else (length + 1) // 2
    return length


def check_frames(rules, samples, row, blank, native):
    """Verify necessary emission constraints. Blank transitions are unobserved."""
    length = frame_count(rules, samples)
    ids = integer_list(row["tokens"])
    require(all(t < blank for t in ids), "token outside lexical vocabulary")
    frames = integer_list(row["frames"]) if row["frames"] is not None else []
    times = integer_list(row["durations"]) if row["durations"] is not None else None
    require(len(frames) == len(ids) and (times is None or len(times) == len(ids)), "missing or misaligned frames")
    ctc = rules["head"] in ("ctc", "aux_ctc")
    tdt = rules["head"] == "tdt"
    require("frame_argmax" not in row or ctc, "unexpected CTC evidence")
    require(not native or not ctc or "frame_argmax" in row, "missing CTC frame labels")
    if "frame_argmax" in row:
        labels = integer_list(row["frame_argmax"])
        require(len(labels) == length and all(t <= blank for t in labels), "invalid CTC frame count or label")
        kept = [i for i, t in enumerate(labels) if t != blank and (i == 0 or t != labels[i-1])]
        require(frames == kept and ids == [labels[i] for i in kept], "inconsistent CTC frame decisions")
    if tdt:
        require(native or not ids or times is not None, "missing AscendVox TDT durations")
        require(times is None or all(t in rules["durations"] for t in times), "invalid TDT duration")
    else:
        require(times is None or all(t == 1 for t in times), "unexpected CTC or RNNT duration")
    # A blank can normally advance by one frame. If no 0 or 1 exists,
    # every silent interval must be a sum of the configured positive jumps.
    sparse = tdt and min(rules["durations"]) > 1
    reachable = [True]
    previous, streak, earliest = -1, 0, 0
    for i, frame in enumerate(frames):
        require(earliest <= frame < length, "illegal frame position or duration jump")
        if sparse:
            # With no raw duration, the first jump after a token is also
            # unknown. It must be positive and uses the very same table.
            gap = frame - (previous if times is None and i else earliest)
            while len(reachable) <= gap:
                n = len(reachable)
                reachable.append(any(d <= n and reachable[n-d] for d in rules["durations"]))
            require(reachable[gap], "impossible blank jump")
        streak = streak + 1 if frame == previous else 1
        require(streak <= rules["max_symbols"], "per-frame symbol cap exceeded")
        if ctc:
            require(not i or ids[i] != ids[i-1] or frame > previous+1, "unseparated repeated CTC label")
        # RNNT's public duration of 1 is a placeholder, not a forced advance.
        # The final TDT jump may extend beyond the last valid encoder frame.
        jump = (times[i] if times is not None else min(rules["durations"])) if tdt else 0
        earliest = frame + jump
        previous = frame
    return length


def audit_frames(arm, config, blank):
    route = arm["route"]
    rules = frame_rules(config, reported_head(arm))
    native = arm["settings"]["engine"] == "nemo"
    if native and rules["head"] in ("tdt", "rnnt"):
        require(route.get("max_symbols") in (None, rules["max_symbols"]) and
                route.get("durations", rules["durations"]) == rules["durations"], "native decoding policy mismatch")
    orders = []
    for order in arm["runs"]:
        checked = encoded = labels = durations = raw = 0
        for item, row in zip(arm["inputs"], order["results"], strict=True):
            if "error" in row:
                continue
            encoded += check_frames(rules, item["samples"], row, blank, native)
            checked += 1
            labels += len(row["tokens"])
            durations += len(row["durations"] or ())
            raw += len(row.get("frame_argmax", ()))
        orders.append(dict(checked=checked, encoded_frames=encoded, frame_labels=labels,
                           duration_labels=durations, ctc_argmax_labels=raw))
    return dict(rules=rules, orders=orders)


def lexical_audit(base, candidate, path, parent=None):
    """Rebuild component identity and decode every returned lexical sequence on the host."""
    from models.fastconformer.source import TextCodec, load_nemo

    def archive(file):
        require(file.is_dir() or (file.is_file() and file.suffix.lower() == ".nemo"),
                "audit expects a local NeMo export")
        source = load_nemo(file, tensors=False)
        return source, source.container or model_digest(file)

    bundle, identity = archive(path)
    require(base["model_sha256"] == candidate["model_sha256"] == identity
            and all(d["settings"].get("unpacked", False) == path.is_dir() for d in (base, candidate)),
            "audit checkpoint does not match the paired archives")
    codec = TextCodec(bundle.config, bundle.tokenizer)
    size = len(bundle.tokenizer)
    added = set()
    result = dict(model_id=bundle.model_id, vocabulary_sha256=bundle.vocabulary, vocabulary_size=size)
    if parent is not None:
        old, parent_id = archive(parent)
        previous = [old.tokenizer.id_to_piece(i) for i in range(len(old.tokenizer))]
        known = set(previous)
        current = [bundle.tokenizer.id_to_piece(i) for i in range(size)]
        added = {i for i, piece in enumerate(current) if piece not in known}
        result["parent"] = dict(model_sha256=parent_id, vocabulary_sha256=old.vocabulary,
                                vocabulary_size=len(previous), common_prefix=next(
                                    (i for i, pair in enumerate(zip(previous, current)) if pair[0] != pair[1]),
                                    min(size, len(previous))), added_types=len(added),
                                removed_types=len(known.difference(current)))

    def audit(arm):
        if arm["settings"]["engine"] == "ascendvox":
            ref = arm["route"]["ref"]
            require(ref["model_id"] == bundle.model_id and ref["weights"] == bundle.weights,
                    "model identity disagrees with the loaded checkpoint")
        else:
            require(arm["route"]["blank_id"] == size, "unexpected native blank index")
        orders = []
        for order in arm["runs"]:
            checked = tokens = hits = clips = 0
            types = set()
            mismatches = []
            for row in order["results"]:
                if "error" in row:
                    continue
                ids = row["tokens"]
                require(all(t < size for t in ids), "token outside lexical vocabulary")
                checked += 1
                tokens += len(ids)
                if codec.decode(ids) != row["text"]:
                    mismatches.append(row["request_id"])
                if parent is not None:
                    new = [t for t in ids if t in added]
                    types.update(new)
                    clips += bool(new)
                    hits += len(new)
            stats = dict(checked=checked, tokens=tokens, text_mismatches=mismatches)
            if parent is not None:
                stats.update(added_token_hits=hits, added_token_clips=clips, added_token_types=len(types))
            orders.append(stats)
        return orders

    result.update(baseline=audit(base), candidate=audit(candidate))
    checked = {name: audit_frames(doc, bundle.config, size) for name, doc in
               (("baseline", base), ("candidate", candidate))}
    require(checked["baseline"]["rules"] == checked["candidate"]["rules"], "different frame rules")
    result["frames"] = checked
    return result


def intervals(base, candidate, draws, seed, output):
    """Recheck first-pass WER using the repository's isolated count-only reviewer."""
    from tools.whisper_eval.resample import independent, SCRIPT_SHA256

    require(draws >= 0 and seed >= 0, "nonnegative draws and seed required")
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "counts.csv"
        codes = {}
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("unit", "cluster", "group", "ref", "replays", "base_errors", "test_errors"))
            pairs = zip(base["inputs"], base["runs"][0]["results"], candidate["runs"][0]["results"], strict=True)
            for i, (item, x, y) in enumerate(pairs):
                if "error" in x or "error" in y:
                    return {"status": "incomplete_pairs"}
                a, b = errors(item, x), errors(item, y)
                cluster = codes.setdefault(item["cluster"], len(codes))
                writer.writerow((i, cluster, item["language"], a["words"], 1, a["word_errors"], b["word_errors"]))
        sha, result = independent(path, len(base["inputs"]), draws, seed)
    for arm, key in ((base, "base_pct"), (candidate, "test_pct")):
        expected = arm["summary"]["first_quality"]
        require(result["overall"]["ref"] == expected["words"] and
                math.isclose(result["overall"][key], 100*expected["wer"], abs_tol=1e-9),
                "independent WER differs")
    return dict(status="descriptive_only", reviewer_sha256=SCRIPT_SHA256, counts_sha256=sha, **result)


def cost_scenario(result, rates, currency):
    """Whole-host scenario, with a single shared denominator and no billing minimum."""
    require(not result.get("quality_only"), "cannot compare costs across different SDK or batch plans")
    require(currency and re.fullmatch("[A-Z]{3}", currency), "give a three-letter --currency")
    require(all(math.isfinite(r) and r > 0 for r in rates), "positive finite whole-host rates required")
    samples = result["all_runs"]["paired_nonempty_samples"]
    costs = dict(currency=currency, whole_host=True, scenario_only=True, paired_nonempty_seconds=samples/RATE)
    for label, rate in zip(("baseline", "candidate"), rates, strict=True):
        arm = result[label]
        process = throughput(samples, arm["process_ns"])
        resident = arm["paired_nonempty_rtfx"]
        costs[label] = dict(hourly_rate=rate,
                            process_per_1000_hours=1000*rate/process if process else None,
                            orders_per_1000_hours=1000*rate/resident if resident else None)
    return costs


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = cli.add_subparsers(dest="action", required=True)
    a = sub.add_parser("run", help="one isolated arm on a trusted NeMo archive or directory", allow_abbrev=False)
    a.add_argument("--engine", choices=("nemo", "ascendvox"), required=True)
    a.add_argument("--family", choices=("parakeet", "nemotron"), default="parakeet")
    a.add_argument("--head", choices=("tdt", "rnnt", "ctc", "aux_ctc"), help="default: exported primary head")
    a.add_argument("--frontend", choices=("stft", "dft"), help="AscendVox only, default: stft")
    a.add_argument("--decoder", choices=("auto", "reference", "eager", "blocked"), help="AscendVox only")
    a.add_argument("--block-size", type=int, help="AscendVox only")
    a.add_argument("--frame-bucket", type=int, help="AscendVox only")
    a.add_argument("--max-graphs", type=int, help="AscendVox graph pool capacity, 1..128")
    a.add_argument("--kernel-dir", type=Path, help="trusted local AscendVox native kernel directory")
    a.add_argument("--expected-kernel-id", help="require this trusted kernel manifest SHA-256")
    a.add_argument("--pack-gates", action="store_true", help="explicitly pack TDT/RNNT predictor gates")
    a.add_argument("--fuse-gates", action="store_true", help="require packed gates and a trusted LSTM kernel")
    a.add_argument("--fuse-input", action="store_true", help="fuse TDT/RNNT decision and predictor input")
    a.add_argument("--fuse-norm", action="store_true")
    a.add_argument("--fusion-attention", action="store_true")
    a.add_argument("--replay-interval", type=int, choices=range(9), default=0,
                   help="nonzero requires a TDT/RNNT NPU graph and observed decoder replays")
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--exclude", type=Path, action="append", default=[], help="reject overlap with another order")
    a.add_argument("--expect-sha256", help="verify a trusted archive digest before loading")
    a.add_argument("--device", default="cpu")
    a.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    a.add_argument("--profile", default="auto")
    a.add_argument("--tuning", type=Path, help="restore an exact policy from the same runtime, device and precision")
    a.add_argument("--batch-size", type=int, help="physical batch width, default 4 or the tuned value")
    a.add_argument("--whole-order", choices=("fifo", "duration", "throughput", "compact", "balanced"),
                   help="one SDK call per order, independent physical batching. NeMo supports fifo only")
    a.add_argument("--runs", type=int, default=2)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--freeze-startup", action="store_true",
                   help="freeze the dedicated worker's startup heap and include its cost in load time")
    a.add_argument("--timeout-s", type=int, default=7200)
    a.add_argument("--deployment", choices=("native", "container", "passthrough", "unknown"), default="unknown")
    b = sub.add_parser("compare", help="recompute paired quality for matching inputs", allow_abbrev=False)
    b.add_argument("--baseline", type=Path, required=True)
    b.add_argument("--candidate", type=Path, required=True)
    b.add_argument("--require-exact", action="store_true", help="also require full pairing and identical raw text and token IDs")
    b.add_argument("--max-wer-increase-pp", type=float, help="first pass, overall and in each language")
    b.add_argument("--verify-model", type=Path, help="verify local .nemo identity, token decoding and frame constraints")
    b.add_argument("--vocabulary-parent", type=Path, help="compare token coverage to a second local .nemo")
    b.add_argument("--quality-draws", type=int, help="resample first-pass WER by cluster, 0 checks counts only")
    b.add_argument("--quality-seed", type=int, default=1217)
    b.add_argument("--hourly-rates", nargs=2, type=float, metavar=("BASE", "CANDIDATE"))
    b.add_argument("--currency", help="whole-host hourly rate currency")
    for p in (a, b):
        p.add_argument("--output", type=Path, required=True)
    args = cli.parse_args(argv)
    os.umask(0o077)
    if args.output.is_symlink() or args.output.exists() or args.output.resolve().is_relative_to(ROOT):
        cli.error("use a new private output outside the checkout")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.action == "run":
        result = run(args)
        verify(result)
        summary = result["summary"]
        failed = bool(summary["all_orders"]["failed"])
    else:
        base, candidate = load(args.baseline), load(args.candidate)
        result = compare(base, candidate)
        if args.quality_draws is not None:
            result["wer_review"] = intervals(base, candidate, args.quality_draws, args.quality_seed, args.output)
        if args.hourly_rates is not None or args.currency is not None:
            require(args.hourly_rates is not None, "--currency requires --hourly-rates")
            result["cost"] = cost_scenario(result, args.hourly_rates, args.currency)
        summary = result["all_runs"]
        checks = delivery_checks(result, args.require_exact)
        failed = checks["failed"]
        require(not args.vocabulary_parent or args.verify_model, "--vocabulary-parent needs --verify-model")
        if args.verify_model:
            audit = lexical_audit(base, candidate, args.verify_model, args.vocabulary_parent)
            result["lexical_audit"] = audit
            failed |= any(row["text_mismatches"] for label in ("baseline", "candidate") for row in audit[label])
        limit = args.max_wer_increase_pp
        if limit is not None:
            require(math.isfinite(limit) and limit >= 0, "expected a finite nonnegative error budget")
            metrics = [result["first_quality"], *result["groups"]["language"].values()]
            failed |= any(g["delta_wer_pp"] > limit for g in metrics)
        result["checks"] = dict(checks, max_wer_increase_pp=limit, failed=bool(failed))
    write(args.output, result)
    print(json.dumps(summary, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_worker":
        worker(Path(sys.argv[2]))
    else:
        try:
            raise SystemExit(main())
        except (OSError, ValueError, KeyError, TypeError, wave.Error, subprocess.SubprocessError) as exc:
            print(f"parakeet_bench: {exc}", file=sys.stderr)
            raise SystemExit(2)
