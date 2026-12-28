"""Benchmark local CosyVoice 2 candidates and save a machine-bound, auditable plan."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import gc
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import sys
from time import monotonic, perf_counter_ns
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.batching.streams import cancellation, check_cancelled
from core.graph import fingerprint
from core.runtime import Unsupported
from evaluation.tts import MS, SECOND, PCMPlayback, summary
from evaluation.tts_quality import QUIET_POWER, RATE, cosine
from models.cosyvoice2.inventory import _trial_inspection, inspect_model
from models.cosyvoice2.limits import MAX_CALIBRATION_BYTES, PROJECTIONS, QWEN_LAYERS
from models.cosyvoice2.requests import decode_request, validate_request
from models.cosyvoice2.tuning import (
    LIMITS, MAX_ROWS, MAX_SECONDS, TuningError, candidates, configuration, make_plan, read_regular, rejections,
    require, shortlist, target_for, validate_policy,
)
from sdk.cosyvoice2 import CosyVoice2, _load_configured_voices, _new_file, _voice_options, use_npu_base_format


class InvalidAudio(ValueError):
    pass


def _requests(path):
    lines = read_regular(path, MAX_ROWS * 65538).splitlines()
    require(0 < len(lines) <= MAX_ROWS, "expected 1..64 calibration rows")
    requests = []
    for index, line in enumerate(lines, 1):
        try:
            require(len(line) <= 65536, "oversized calibration row")
            row = decode_request(line)
            require(isinstance(row, dict) and type(row.get("seed")) is int and type(row.get("stream")) is bool,
                    "every calibration row needs explicit stream and integer seed")
            # Validate the shape now and check actual registration after loading each model.
            requests.append(validate_request(row, (row.get("voice"),)))
        except ValueError as exc:
            if isinstance(exc, TuningError):
                raise
            raise TuningError(f"invalid calibration request on line {index}") from None
    require(len({r["stream"] for r in requests}) == 1, "measure streaming and offline separately")
    return requests


def sample_orders(path, size, *, voice=None):
    """Take a deterministic mix of real offline orders with bounded working memory."""
    from heapq import nsmallest
    from offline.tts import _lines

    require(type(size) is int and 1 <= size <= MAX_ROWS, "invalid tuning sample size")
    def valid():
        with Path(path).open("rb") as source:
            for index, line in enumerate(_lines(source)):
                if not line:
                    continue
                try:
                    row = decode_request(line)
                    if not isinstance(row, dict):
                        continue
                    args = validate_request(row, (voice or row.get("voice"),))
                except ValueError:
                    continue  # the batch executor still reports each rejected line
                if args["stream"]:
                    continue
                rank = sha256(index.to_bytes(8, "big") + line).digest()
                # Never change the customer's actual seed or edit the order file.
                if args["seed"] is None:
                    row["seed"] = int.from_bytes(rank[:4], "big")
                row["stream"] = False
                group = (args["voice"], args["mode"], args.get("text_language"), len(args["text"]).bit_length())
                yield rank, index, group, row

    # A bounded reservoir avoids selecting only the first page of a sorted
    # export. First include different voices, modes, languages and lengths.
    pool = nsmallest(8 * size, valid())
    require(pool, "no eligible nonstreaming rows to measure")
    seen, picked, rest = set(), [], []
    for _, index, group, row in pool:
        target = rest if group in seen else picked
        target.append((index, row))
        seen.add(group)
    return [row for _, row in sorted((picked + rest)[:size])]


def _voices(model, rows):
    """Fingerprint the prompt actually used, even when a file name was reused."""
    identities = {}
    for voice in sorted({r["voice"] for r in rows}):
        prompt = model._prompt(voice, "", None, False)

        def content(tensor):
            return sha256(tensor.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()

        identities[voice] = fingerprint([prompt.text, prompt.speech, content(prompt.mel), content(prompt.embedding)])
    return fingerprint(identities)


def _synthesize(model, request, policy):
    player = PCMPlayback(RATE, policy["buffer_ms"])
    pcm = bytearray()
    deadline = monotonic() + policy["timeout_s"]
    start = perf_counter_ns()
    with cancellation(None, deadline), closing(model.synthesize(**request)) as chunks:
        for chunk in chunks:
            check_cancelled()
            if not isinstance(chunk, bytes) or not chunk or len(pcm) + len(chunk) > RATE * 2 * MAX_SECONDS:
                raise InvalidAudio
            player.receive(perf_counter_ns(), chunk)
            pcm.extend(chunk)
        check_cancelled()
    end = perf_counter_ns()
    if player.incomplete or player.frames < RATE // 10:
        raise InvalidAudio
    trial = player.finish(start, start, end)
    if trial.metrics["first_signal_play_ms"] is None:
        raise InvalidAudio
    return trial, pcm


def _features(pcm, speaker):
    """Post-measurement CPU diagnostics. Neither PCM nor features are written to disk."""
    import numpy as np
    import torch
    from models.cosyvoice2.frontend import _matcha

    # The file-based quality checker uses the same 20 ms energy rule.
    # Here no files are materialized, including between candidates.
    integers = np.frombuffer(pcm, dtype="<i2").astype("int64")
    offsets = np.arange(0, len(integers), RATE // 50)
    lengths = np.diff(np.append(offsets, len(integers)))
    energy = np.add.reduceat(integers ** 2, offsets)
    above = np.flatnonzero(energy >= QUIET_POWER * lengths)
    if not above.size or integers.max() == integers.min():
        raise InvalidAudio
    starts = offsets[above]
    ends = starts + lengths[above]
    active = int(lengths[above].sum()) / RATE
    trimmed = int(ends[-1] - starts[0]) / RATE
    info = dict(audio_s=len(integers) / RATE, rms=math.sqrt(int(energy.sum()) / len(integers)) / 32768,
                leading_ms=int(starts[0]) * 1000 / RATE, trailing_ms=(len(integers) - int(ends[-1])) * 1000 / RATE,
                pause_ms=int((starts[1:] - ends[:-1]).max(initial=0)) * 1000 / RATE,
                clip_fraction=np.count_nonzero((integers == -32768) | (integers == 32767)) / len(integers))
    sample = io.BytesIO()
    with wave.open(sample, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    sample.seek(0)
    voice = speaker(sample)
    # Compare the coarse time-frequency pattern independently of gain and the
    # exact sample phase. This does not measure pronunciation or intelligibility.
    values = integers.astype("float32") / 32768
    with torch.inference_mode():
        mel = _matcha(torch.from_numpy(values)[None]).transpose(1, 2)
        curve = torch.nn.functional.adaptive_avg_pool1d(mel, 96)
        pattern = curve - curve.mean(-1, keepdim=True)
        if not torch.isfinite(pattern).all() or float(pattern.norm()) <= 1e-5:
            raise InvalidAudio
        content = torch.nn.functional.normalize(pattern.flatten(), dim=0).numpy()
    return dict(info, trimmed_s=trimmed, active_s=active, voice=voice, content=content)


def _paired(base, item):
    # Cap credited time per request at the control's audible interval.
    return dict(
        effective_s=min(base["active_s"], item["active_s"]), active_s=item["active_s"],
        voice=cosine(base["voice"], item["voice"]),
        mel=max(-1., min(1., float(base["content"] @ item["content"]))),
        duration=max(abs(item[k] / base[k] - 1.) for k in ("audio_s", "trimmed_s", "active_s")),
        pause=max(0., *(item[k] - base[k] for k in ("leading_ms", "pause_ms", "trailing_ms"))),
        rms_db=abs(20 * math.log10(item["rms"] / base["rms"])),
        clipping=item["clip_fraction"],
    )


def _evidence(load_ms, warm_ms, wall_s, trials, pairs):
    stats = summary(trials, min(t.sent for t in trials))
    # summary's percentiles use per-request timestamps. Throughput uses only
    # measured rounds, excluding the separate CPU quality passes in between.
    trimmed = min(stats["audio_s"], stats["trimmed_audio_s"])
    active = min(trimmed, sum(p["active_s"] for p in pairs))
    return dict(load_ms=load_ms, warmup_ms=warm_ms, wall_s=wall_s, audio_s=stats["audio_s"],
                trimmed_s=trimmed, active_s=active, effective_s=min(active, sum(p["effective_s"] for p in pairs)),
                ttfa_p95_ms=stats["ttfa_ms"]["p95"], signal_p95_ms=stats["first_signal_play_ms"]["p95"],
                stall_max_ms=stats["stall_ms"]["p100"], stalled=stats["stalled_streams"],
                voice_min=min(p["voice"] for p in pairs), mel_min=min(p["mel"] for p in pairs),
                duration_delta=max(p["duration"] for p in pairs), pause_growth_ms=max(p["pause"] for p in pairs),
                rms_delta_db=max(p["rms_db"] for p in pairs), clip_fraction=max(p["clipping"] for p in pairs),
                peak_in_flight=stats["peak_in_flight"])


def _w8a8_evidence(model, config):
    """Check the actual modules after inference, including floating exclusions."""
    import torch
    from models.cosyvoice2.quantization import W8A8Linear, DTYPES

    engine = model.model
    require(engine.w8a8 is True and len(engine.lm.layers) == QWEN_LAYERS
            and model.ref.precision in DTYPES, "wrong W8A8 runtime")
    layers, projections = [], 0
    for index, layer in enumerate(engine.lm.layers):
        for key in PROJECTIONS:
            module = getattr(layer, key)
            if index in config["skip_layers"]:
                require(type(module) is torch.nn.Linear and module.weight.dtype == DTYPES[model.ref.precision]
                        and module.weight.device == engine.device, "wrong W8A8 layer exclusion")
                continue
            require(type(module) is W8A8Linear and not module.simulate
                    and module.weight.device == engine.device and module.weight.device.type == "npu"
                    and module.weight.dtype == torch.int8 and module.scale.dtype == torch.float32
                    and module.dtype == DTYPES[model.ref.precision], "unverified W8A8 projection")
            projections += 1
        if index not in config["skip_layers"]:
            layers.append(index)
    return dict(layers=layers, projections=projections, calibration_sha256=config["calibration_sha256"])


def _speaker(inventory, pin):
    """Use one CPU CAMPPlus for scoring across the entire search."""
    encoder = None

    def encode(sample):
        nonlocal encoder
        if encoder is None:
            from models.cosyvoice2.frontend import SpeakerEncoder
            encoder = SpeakerEncoder(inventory.path("campplus.onnx"), trusted_sha256=pin)
        return encoder(sample)

    return encode


def _run(open_model, rows, policy, options, control, speaker, warmup_shapes=None):
    """One model at a time. Never re-use a failed or partially warmed candidate."""
    measured = dict(options=options, attempted=0, completed=0, failed=None, evidence=None)
    stage = "load"
    start = perf_counter_ns()
    try:
        with open_model(options) as model:
            load_ms = (perf_counter_ns() - start) / MS
            stage = "warmup"
            start = perf_counter_ns()
            with ThreadPoolExecutor(max_workers=policy["workers"]) as pool:
                def synthesize(row):
                    try:
                        return _synthesize(model, row, policy)
                    except Exception as exc:
                        return exc.with_traceback(None)

                if warmup_shapes is not None:
                    model.model.trace = warmup_shapes.append
                for _ in range(policy["warmup"]):
                    for warm in pool.map(synthesize, rows):
                        if isinstance(warm, Exception):
                            raise warm
                if warmup_shapes is not None:
                    model.model.trace = None
                warm_ms = (perf_counter_ns() - start) / MS
                model.execution_counts(reset=True)
                trials, pairs, wall = [], [], 0
                for _ in range(policy["repeat"]):
                    stage = "inference"
                    start = perf_counter_ns()
                    batch = list(pool.map(synthesize, rows))
                    wall += perf_counter_ns() - start
                    errors = [item for item in batch if isinstance(item, Exception)]
                    measured["attempted"] += len(batch)
                    measured["completed"] += len(batch) - len(errors)
                    if errors:
                        raise errors[0]
                    stage = "measurement"
                    for i, (trial, pcm) in enumerate(batch):
                        features = _features(pcm, speaker)
                        if i == len(control):
                            control.append(features)
                        trials.append(trial)
                        pairs.append(_paired(control[i], features))
                    del batch
            measured["evidence"] = _evidence(load_ms, warm_ms, wall / SECOND, trials, pairs)
            measured["evidence"]["routes"] = model.execution_counts()
            if options.get("w8a8"):
                measured["evidence"]["routes"]["w8a8"] = _w8a8_evidence(model, options)
    except TuningError:
        raise
    except Exception as exc:
        # Diagnostics never include exception text, paths or user-supplied inputs.
        if isinstance(exc, TimeoutError):
            stage = "timeout"
        elif isinstance(exc, Unsupported):
            stage = "unsupported"
        elif isinstance(exc, InvalidAudio):
            stage = "invalid_audio"
        measured.update(failed=stage, evidence=None)
    return measured


def _release(target):
    # Call only after all request workers have joined and local tensor references are gone.
    gc.collect()
    if target["device"].startswith("npu:"):
        import torch
        torch.npu.synchronize()
        torch.npu.empty_cache()


def tune(opts):
    return _measure(opts, _requests(opts.requests))


def _check_calibration(inventory, precision, path, pin):
    """Reject stale scales before the benchmark, even if the float baseline fails."""
    from models.cosyvoice2.llm import Qwen
    from models.cosyvoice2.quantization import read_calibration
    from models.cosyvoice2.weights import load_state

    lm = Qwen({k: v.float() for k, v in load_state(inventory, "llm").items()}).eval()
    read_calibration(lm, inventory, precision, path, expected_sha256=pin)
    inventory.verify()


def _fit_observed_lanes(configs, results, policy, reasons):
    """Adapt only future trials. Existing evidence and acceptance rules stay unchanged."""
    current = results[-1]
    if not current["evidence"] or not any(reason.startswith("unobserved_") for reason in reasons):
        return
    routes = current["evidence"]["routes"]
    lanes = policy["workers"]
    flow = 8
    if "unobserved_decode_width" in reasons:
        # Replay keys count occupied lanes. Joining and prefilling don't define
        # decode width. Leave room for variation in request arrival times.
        peak = max((int(key.split("/")[-1]) for key in routes["decode"]
                    if key.isdigit() or key.startswith("replay/")), default=1)
        lanes = 1 << (peak.bit_length() - 1)
    if "unobserved_flow_width" in reasons:
        peak = max(int(key.split("/")[-1]) for key in routes["flow"])
        flow = 1 << (peak.bit_length() - 1)

    pending = []
    for original in configs[len(results):]:
        cfg = dict(original)
        if cfg["max_batch"] > lanes:
            cfg["max_batch"] = lanes
            cfg["continuous"] = lanes > 1 and policy["rows"] > lanes and cfg["profile"] == "graph"
        if "unobserved_continuous_join" in reasons and cfg["max_batch"] == current["options"]["max_batch"]:
            cfg["continuous"] = False
        cfg["flow_batch_size"] = min(cfg["flow_batch_size"], lanes, flow)
        if cfg["flow_batch_size"] == 1:
            cfg["offline_pipeline"] = False
        if "unobserved_hift_graph" in reasons and cfg["hift_graph_frames"] == current["options"]["hift_graph_frames"]:
            cfg["hift_graph_frames"] = []
        if cfg not in pending and cfg not in configs[:len(results)]:
            pending.append(cfg)
    configs[len(results):] = pending


def _adapt_width(configs, results, policy, reasons):
    """Compare the normal one- and multi-lane graphs before reducing later widths."""
    measured = results[-1]["options"]
    if (measured["profile"] != "graph" or measured["max_batch"] == 1
            or measured["flow_graph_precision"] != "fp32" or measured["flow_steps"] != 10):
        return
    single = next((r["evidence"] for r in results[:-1] if r["options"] == dict(
        measured, max_batch=1, continuous=False, flow_batch_size=1)), None)
    width_drift = ("duration_delta" in reasons and single is not None
                   and single["duration_delta"] <= policy["limits"]["max_duration_delta"])
    if width_drift:
        # Skip the extra wide acoustic comparison if its regular Qwen
        # width has already failed. Shrinking it would duplicate the single
        # acoustic candidate or ask one active lane to prove a four-row path.
        configs[len(results):] = [cfg for cfg in configs[len(results):]
                                 if not (cfg["flow_graph_precision"] == "fp16"
                                         and not cfg["fast_decode"] and cfg["flow_batch_size"] > 1)]
    for cfg in configs[len(results):]:
        if cfg["flow_graph_precision"] != "fp16":
            continue
        # Fast decode has its own arithmetic and needs four active lanes to
        # exercise a width-four acoustic graph. Keep it as a separate trial.
        if width_drift and not cfg["fast_decode"]:
            cfg["max_batch"] = 1
        if cfg["max_batch"] == 1 or ("unobserved_continuous_join" in reasons
                                    and cfg["max_batch"] == measured["max_batch"]):
            cfg["continuous"] = False


def _measure(opts, rows):
    """Consume a single, already validated snapshot of the measured workload."""
    with _trial_inspection():
        inv, plan = _trials(opts, rows)
    inv.verify()
    return plan


def _trials(opts, rows):
    pin = opts.calibration_sha256
    require((opts.calibration is None) == (pin is None), "provide both calibration file and SHA-256")
    if pin is not None:
        require(opts.allow_approximate and sha256(read_regular(opts.calibration, MAX_CALIBRATION_BYTES)).hexdigest()
                == pin, "W8A8 requires --allow-approximate and the expected calibration digest")
    extra = None
    if opts.candidates is not None:
        extra = decode_request(read_regular(opts.candidates, 65536))
        require(isinstance(extra, list), "expected an array of executor options")
    policy = dict(corpus=fingerprint(rows), rows=len(rows), workers=opts.workers, stream=rows[0]["stream"],
                  buffer_ms=opts.buffer_ms, warmup=opts.warmup, repeat=opts.repeat, timeout_s=opts.timeout,
                  allow_approximate=opts.allow_approximate,
                  limits={key: getattr(opts, key) for key in LIMITS})
    validate_policy(policy)
    pins = {k: v for k, v in (("campplus.onnx", opts.campplus_sha256),
                              ("speech_tokenizer_v2.onnx", opts.speech_tokenizer_sha256)) if v}
    inv = inspect_model(opts.model_dir, trusted_frontends=pins)
    from models.cosyvoice2.pronunciation import optional_lexicon
    path = getattr(opts, "lexicon", None)
    dictionary = optional_lexicon(path, getattr(opts, "lexicon_sha256", None))
    dictionary_pin = dictionary.sha256 if dictionary else None
    graph_reference = getattr(opts, "graph_reference", False)
    require(not graph_reference or getattr(opts, "quick", False), "--graph-reference requires --quick")

    def resolve():
        return target_for(opts.device, opts.precision, lexicon_sha256=dictionary_pin,
                          graph_reference=graph_reference)

    target = resolve()
    quick = getattr(opts, "quick", False) and target["baseline"] in ("fused", "graph")
    configs = ([configuration({}, target, opts.workers, False)] if quick else
               candidates(target, opts.workers, opts.allow_approximate, extra, calibration_sha256=pin))
    require(not policy["stream"] or not any(cfg["offline_pipeline"] for cfg in configs),
            "offline_pipeline requires nonstreaming requests")
    if pin is not None:
        _check_calibration(inv, target["precision"], opts.calibration, pin)
    voices = None

    def open_model(config):
        nonlocal voices
        model = CosyVoice2(inv.root, device=target["device"], precision=target["precision"],
                          trusted_frontends=pins, calibration=opts.calibration if config["w8a8"] else None,
                          lexicon=path, lexicon_sha256=dictionary_pin, **config)
        try:
            require(model.ref.model_id == inv.model_id and model.ref.precision == target["precision"]
                    and model.ref.device == target["device"] and model.plan.profile == config["profile"],
                    "executor identity changed")
            _load_configured_voices(model, opts)
            actual = _voices(model, rows)
            require(voices is None or actual == voices, "voice set changed")
            voices = actual
        except BaseException:
            model.close()
            raise
        return model

    control, results = [], []
    # A packaged voice needs no speech tokenizer. Avoid loading a half-gigabyte
    # tokenizer per candidate just to compare synthesized speaker embeddings.
    speaker = _speaker(inv, pins.get("campplus.onnx"))
    warmup = [] if quick else None
    while len(results) < len(configs):
        options = configs[len(results)]
        try:
            result = _run(open_model, rows, policy, options, control, speaker, warmup)
        finally:
            _release(target)
        results.append(result)
        stats = result["evidence"]
        reasons = [result["failed"]] if stats is None else rejections(stats, policy, options)
        print(json.dumps(dict(candidate=len(results)-1, profile=options["profile"], reference=target["baseline"],
                              attempted=result["attempted"], completed=result["completed"], rejected_by=reasons,
                              measurements=stats)), flush=True)
        if results[0]["failed"] is not None:
            break
        if warmup is not None:
            configs = shortlist(target, policy, warmup, pin, chunk_size=inv.chunk_size)
            warmup = None
        elif quick:
            _adapt_width(configs, results, policy, reasons)
            _fit_observed_lanes(configs, results, policy, reasons)
    if pin is not None:
        require(sha256(read_regular(opts.calibration, MAX_CALIBRATION_BYTES)).hexdigest() == pin,
                "calibration changed during tuning")
    require(target == resolve(), "runtime changed during tuning")
    policy["corpus"] = fingerprint([policy["corpus"], voices])
    return inv, make_plan(inv, target, policy, results)


def add_options(parser):
    _voice_options(parser)
    parser.add_argument("--requests", required=True, type=Path, help="local seeded homogeneous JSONL")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--npu-base-format", action="store_true")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--buffer-ms", type=int, default=120)
    parser.add_argument("--timeout", type=float, default=180.)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--candidates", type=Path, help="JSON list of extra executor options replacing the auto list")
    modes.add_argument("--quick", action="store_true", help="size a short Ascend search from baseline warmup")
    parser.add_argument("--graph-reference", action="store_true",
                        help="with --quick compare against standard single-lane Ascend graph decode and FP32 acoustics")
    parser.add_argument("--allow-approximate", action="store_true",
                        help="allow first hop, solver, acoustic graph and calibrated W8A8 candidates")
    parser.add_argument("--calibration", type=Path, help="include calibrated Ascend W8A8 in the candidate set")
    parser.add_argument("--calibration-sha256", help="independently verified SHA-256 of the calibration file")
    for key, default in LIMITS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=default)
    parser.add_argument("--campplus-sha256")
    parser.add_argument("--speech-tokenizer-sha256")
    return parser


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new plan file outside source and model")
    return add_options(parser)


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        require(args.voice_pack_sha256 is None or args.voice_pack is not None,
                "--voice-pack-sha256 requires --voice-pack")
        require(not args.output.resolve().is_relative_to(args.model_dir.resolve()),
                "never write a plan to the input model")
        with _new_file(args.output) as output:
            if args.npu_base_format:
                use_npu_base_format(args.device)
            plan = tune(args)
            data = (json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
            output.write(data)
    except Exception as exc:
        reason = str(exc) if isinstance(exc, TuningError) else type(exc).__name__
        print(json.dumps(dict(error=reason, stage="tuning")), file=sys.stderr)
        return 2
    chosen = plan["selected"]
    print(json.dumps(dict(selected=chosen, options=None if chosen is None else plan["results"][chosen]["options"],
                          sha256=sha256(data).hexdigest(), quality_approved=False)))
    return 0 if chosen is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
