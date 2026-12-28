"""Collect loopback CosyVoice 2 U-Net Triton RPCs or compare saved reports without a server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Full, Queue
import re
import sys
from threading import Event
from time import perf_counter_ns
import uuid
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.tts import RATE, corpus
from core.graph import fingerprint
from evaluation.tts import DEFAULT_SIGNAL_DBFS, SECOND, WINDOW_MS, PCMPlayback, Playback, Trial, summary
from evaluation.tts_quality import totals, waveform
from models.cosyvoice2.requests import decode_request, parse_request
from offline.tts import output_directory, staged_wav
from sdk.cosyvoice2 import _new_file, load_voices

SCHEMA = "cv2-triton-v1"
MODEL = "cosyvoice2"
REVISION = "06becc8476ae40d1cb9afe8143e7311e650a301c"
PINS = {
    "cosyvoice2/1/model.py": "99f8395c19613d79b63a0b9fabe676f4ab96a756281f0296727685b6a9153ee1",
    "cosyvoice2/config.pbtxt": "85c15b2f9bce4e9890a6b8922ad14cf72c15cbb9f7d05bdc0bbbd0762f013ab2",
    "token2wav/1/model.py": "b2361718950ceec0bde19e1dd0011885696998ec53dc5e428375f1a1e2c30319",
    "token2wav/config.pbtxt": "9269d2f700fa1c3b71583aaa905be95c4ef37365d38b7f11dfeb2352a489e4ee",
    "tensorrt_llm/config.pbtxt": "6fa4de3b881520ac78ed72542168363a51ab975f29a234b8cc35c50dc1c1fd94",
    "audio_tokenizer/1/model.py": "2980af4e71e05358db6d552abe0227b3e97fb89c26ca7a6901a4634427de17c4",
    "audio_tokenizer/config.pbtxt": "a498bd163ddf5e4bdb35a5422bbc9140415d172f7e4b951317d4477011f8f269",
    "speaker_embedding/1/model.py": "a36e106713b08feca7c7704f8e3bf6add3b48c5e7028a2fc4a5015c574e4e5f4",
    "speaker_embedding/config.pbtxt": "317de399cad7d54334cbb342f41156c5a253ab8c0ef30817b67d7bac28215e7e",
}
SAMPLING = dict(seed=42, top_p=.95, top_k=50, temperature=.8, repetition_penalty=1.1, max_tokens=750)
MAX_FRAMES = SAMPLING["max_tokens"] * 960
BOUNDARY = "loopback-grpc-new-channel-through-pcm16-and-close"
MODELS = {
    MODEL: ({"reference_wav": "FP32", "reference_wav_len": "INT32", "reference_text": "BYTES",
             "target_text": "BYTES"}, {"waveform": "FP32"}),
    "token2wav": ({"target_speech_tokens": "INT32", "prompt_speech_tokens": "INT32",
                   "prompt_speech_feat": "FP16", "prompt_spk_embedding": "FP16", "token_offset": "INT32",
                   "finalize": "BOOL"}, {"waveform": "FP32"}),
    "tensorrt_llm": ({"input_ids": "INT32", "input_lengths": "INT32", "random_seed": "UINT64",
                      "runtime_top_k": "INT32", "runtime_top_p": "FP32", "temperature": "FP32",
                      "repetition_penalty": "FP32"}, {"output_ids": "INT32", "sequence_length": "INT32"}),
    "audio_tokenizer": ({"reference_wav": "FP32", "reference_wav_len": "INT32"}, {"prompt_speech_tokens": "INT32"}),
    "speaker_embedding": ({"reference_wav": "FP32"}, {"prompt_spk_embedding": "FP16"}),
}


class Invalid(ValueError):
    """Only literal, local error codes may appear in a report."""


def require(ok, why):
    if not ok:
        raise Invalid(why)


def endpoint(value):
    # Exclude hostnames, resolver URIs and even noncanonical spellings of loopback.
    match = re.fullmatch(r"(?:127\.0\.0\.1|\[::1\]):([1-9][0-9]{0,4})", value)
    require(match and int(match[1]) <= 65535, "explicit_loopback_required")
    return value


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid_sha256")
    return value


def verify_sources(root):
    directory = root.resolve(strict=True) / "runtime/triton_trtllm/model_repo"
    for name, expected in PINS.items():
        path = directory / name
        require(path.is_file() and path.resolve() == path and path.stat().st_size < 2**20
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected, "unexpected_source")


class Voices:
    def __init__(self):
        self.data = {}

    def add_zero_shot_spk(self, text, audio, name):
        require(name.strip() and len(name) <= 256 and isinstance(text, str) and text.strip()
                and "\0" not in text and len(text.encode()) <= 4096, "invalid_prompt")
        with wave.open(str(audio), "rb") as wav:
            count = wav.getnframes()
            require((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2)
                    and 1600 <= count <= 480000, "expected_16khz_mono_pcm16")
            pcm = wav.readframes(count)
        require(len(pcm) == count * 2, "truncated_prompt")
        self.data[name] = text, pcm


def prepare(opts):
    require(bool(opts.voices) == opts.allow_prompt_upload, "explicit_prompt_upload_consent_required")
    if opts.voices:
        prompts = Voices()
        load_voices(prompts, opts.voices)
        voices = prompts.data
        fixture = fingerprint({name: (text, hashlib.sha256(pcm).hexdigest())
                               for name, (text, pcm) in voices.items()})
    else:
        voices = {"001": None}
        fixture = digest(opts.cache_001_sha256)
    bodies, stream = corpus(opts.workload)
    jobs = []
    for body in bodies:
        job = parse_request(body, voices)
        require(job["mode"] == "zero_shot" and job["speed"] == 1 and job["seed"] == SAMPLING["seed"],
                "requires_zero_shot_speed_1_seed_42")
        require(any(ch.isalnum() for ch in job["text"]), "expected_utterance")
        jobs.append((job["text"], voices[job["voice"]]))
    conditions = dict(workload_sha256=hashlib.sha256(b"\n".join(bodies)).hexdigest(),
                      inputs=len(jobs), unique_inputs=len(set(bodies)), stream=stream, rate=RATE,
                      fixture_id=fixture, prompts="upload_16k" if opts.voices else "cached_001",
                      declared_weights_sha256=opts.weights_sha256, source=REVISION, boundary=BOUNDARY,
                      sampling=dict(SAMPLING), first_hop=15 if stream else None,
                      chunk_strategy="exponential" if stream else None, capture=bool(opts.audio_dir),
                      signal_window_ms=WINDOW_MS, concurrency=opts.concurrency, repeat=opts.repeat,
                      timeout=opts.timeout, buffer_ms=opts.buffer_ms, signal_dbfs=opts.signal_dbfs,
                      warmup=opts.warmup, max_ttfa_ms=opts.max_ttfa_ms, max_stall_ms=opts.max_stall_ms)
    return jobs, conditions


def inspect_server(client, *, stream, upload, timeout):
    """Check the public RPC signature. It cannot establish the server's weight or GPU identity."""
    observed = {}
    for name, (inputs, outputs) in MODELS.items():
        if not upload and name in ("audio_tokenizer", "speaker_embedding"):
            continue
        meta = client.get_model_metadata(name, client_timeout=timeout)
        cfg = client.get_model_config(name, model_version="1", client_timeout=timeout).config
        llm = name == "tensorrt_llm"
        require(meta.name == cfg.name == name and list(meta.versions) == ["1"]
                and cfg.backend == ("tensorrtllm" if llm else "python")
                and cfg.max_batch_size > 0, "model_contract")
        expected = stream if name in (MODEL, "tensorrt_llm") else False
        require(cfg.model_transaction_policy.decoupled is expected, "transaction_policy")
        for fields, required in ((meta.inputs, inputs), (meta.outputs, outputs)):
            found = {f.name: f.datatype for f in fields}
            require(len(found) == len(fields) and (llm or found == required)
                    and required.items() <= found.items(), "tensor_contract")
            if name == MODEL:
                for field in fields:
                    shape = (-1, -1) if field.name in ("reference_wav", "waveform") else (-1, 1)
                    require(tuple(field.shape) == shape, "tensor_shape")
        if name == MODEL and "dynamic_chunk_strategy" in cfg.parameters:
            require(cfg.parameters["dynamic_chunk_strategy"].string_value == "exponential", "unexpected_hop")
        if llm:
            for key, setting in (("enable_kv_cache_reuse", "false"), ("exclude_input_in_output", "true")):
                require(key in cfg.parameters and cfg.parameters[key].string_value.lower() == setting,
                        "llm_settings")
        observed[name] = dict(max_batch_size=cfg.max_batch_size, decoupled=expected,
                              instances=[group.count for group in cfg.instance_group],
                              queue_delay_us=cfg.dynamic_batching.max_queue_delay_microseconds)
    return observed


def rpc_inputs(grpc, np, text, prompt):
    tensors = []

    def add(name, data, dtype):
        item = grpc.InferInput(name, list(data.shape), dtype)
        item.set_data_from_numpy(data)
        tensors.append(item)

    if prompt is not None:
        transcript, pcm = prompt
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32).reshape(1, -1) / np.float32(32768.)
        add("reference_wav", samples, "FP32")
        add("reference_wav_len", np.array([[samples.size]], dtype=np.int32), "INT32")
        add("reference_text", np.array([[transcript.encode()]], dtype=object), "BYTES")
    add("target_text", np.array([[text.encode()]], dtype=object), "BYTES")
    return tensors


def packet(reply, request_id, stream, np):
    header = reply.get_response()
    require(header.id == request_id, "wrong_response_id")
    final = not stream
    if "triton_final_response" in header.parameters:
        flag = header.parameters["triton_final_response"]
        require(flag.HasField("bool_param"), "invalid_final_marker")
        final = flag.bool_param
    if not header.outputs:
        require(stream and final and header.model_name in ("", MODEL) and header.model_version in ("", "1"),
                "missing_waveform")
        return b"", True
    require(header.model_name == MODEL and header.model_version == "1" and len(header.outputs) == 1,
            "wrong_model_or_output_count")
    tensor = header.outputs[0]
    require(tensor.name == "waveform" and tensor.datatype == "FP32" and len(tensor.shape) == 2
            and tensor.shape[0] == 1 and 0 <= tensor.shape[1] <= MAX_FRAMES, "invalid_waveform_header")
    values = reply.as_numpy("waveform")
    require(values is not None and values.dtype == np.float32 and values.shape == tuple(tensor.shape)
            and np.isfinite(values).all(), "invalid_waveform")
    pcm = np.rint(np.clip(values, -1, 1) * 32768).clip(-32768, 32767).astype("<i2").tobytes()
    return pcm, final


class Transport:
    """One connection per measured request. No resolver names, proxies or model fallbacks."""
    def __init__(self, opts):
        self.server = endpoint(opts.server)
        self.upload = opts.allow_prompt_upload
        import numpy
        import tritonclient.grpc as grpc
        self.np, self.grpc = numpy, grpc

    def client(self):
        args = [("grpc.enable_http_proxy", 0), ("grpc.enable_retries", 0),
                ("grpc.max_receive_message_length", 4 << 20)]
        return self.grpc.InferenceServerClient(url=self.server, verbose=False, channel_args=args)

    def inspect(self, stream, timeout):
        with closing(self.client()) as client:
            return inspect_server(client, stream=stream, upload=self.upload, timeout=timeout)

    def replies(self, job, stream, deadline):
        text, prompt = job
        require(self.upload == (prompt is not None), "prompt_policy")
        rid = uuid.uuid4().hex
        args = dict(model_name=MODEL, model_version="1", request_id=rid,
                    inputs=rpc_inputs(self.grpc, self.np, text, prompt),
                    outputs=[self.grpc.InferRequestedOutput("waveform")])
        with closing(self.client()) as client:
            remaining = (deadline - perf_counter_ns()) / SECOND
            require(remaining > 0, "deadline")
            if not stream:
                result = client.infer(**args, client_timeout=remaining)
                yield packet(result, rid, False, self.np)
                return
            inbox, overflow = Queue(maxsize=16), Event()

            def callback(result, error):
                try:
                    inbox.put_nowait((result, error))
                except Full:
                    overflow.set()

            done = False
            client.start_stream(callback=callback, stream_timeout=remaining)
            try:
                client.async_stream_infer(**args, enable_empty_final_response=True)
                while not done:
                    require(not overflow.is_set(), "response_overflow")
                    try:
                        item, error = inbox.get(timeout=max(0, (deadline - perf_counter_ns()) / SECOND))
                    except Empty:
                        raise Invalid("missing_final_or_timeout") from None
                    require(error is None and item is not None, "stream_rpc_error")
                    pcm, done = packet(item, rid, True, self.np)
                    yield pcm, done
            finally:
                client.stop_stream(cancel_requests=not done)
            require(inbox.empty() and not overflow.is_set(), "response_after_final")


def request(transport, job, opts, stream, capture=None):
    """Read through terminal status. A callback alone does not make audio playable."""
    play = PCMPlayback(RATE, opts.buffer_ms, opts.signal_dbfs)
    data = bytearray() if capture else None
    seams, arrivals = [], []
    done = False
    sent = perf_counter_ns()
    deadline = sent + int(opts.timeout * SECOND)
    try:
        with closing(transport.replies(job, stream, deadline)) as responses:
            for pcm, final in responses:
                now = perf_counter_ns()
                require(now <= deadline, "deadline")
                require(not done and type(final) is bool and (stream or final), "invalid_termination")
                require(isinstance(pcm, bytes) and len(pcm) % 2 == 0, "invalid_pcm")
                if pcm:
                    if play.frames:
                        seams.append(play.frames)
                    play.receive(now, pcm)
                    arrivals.append(now - sent)
                    require(play.frames < MAX_FRAMES, "token_limit_or_oversize")
                    if data is not None:
                        data.extend(pcm)
                done = final
        end = perf_counter_ns()
        require(end <= deadline, "deadline")
        require(done and play.frames > 0, "incomplete_or_empty_response")
        trial = play.finish(sent, sent, end)
        if data is not None:
            with staged_wav(*capture, RATE) as (_, wav):
                wav.writeframes(data)
        return trial, seams, arrivals, hashlib.sha256(data).hexdigest() if data is not None else None
    except Exception as exc:
        # gRPC status strings may contain the full prompt or details about the host.
        code = str(exc) if isinstance(exc, Invalid) else "rpc_or_client_failure"
        return Trial(sent, sent, perf_counter_ns(), error=code), [], [], None


def aggregate(trials, conditions, hourly_cost):
    result = summary(trials, 0, hourly_cost=hourly_cost, max_ttfa_ms=conditions["max_ttfa_ms"],
                     max_stall_ms=conditions["max_stall_ms"])
    result["failed"] = result["scheduled"] - result["completed"]
    return result


def _replay(item, conditions, pcm=None):
    """Recompute buffer/stall timing, plus RMS onset when the exact PCM is available."""
    begin, end, metrics = item["begin_ns"], item["end_ns"], item["metrics"]
    frames = round(metrics["audio_s"] * RATE)
    seams, times = item["seams"], item["packet_times_ns"]
    require((conditions["stream"] or not seams) and sorted(set(seams)) == seams
            and all(type(i) is int and 0 < i < frames for i in seams), "invalid_seams")
    require(len(times) == len(seams) + 1 and sorted(times) == times
            and all(type(ns) is int and 0 <= ns <= end - begin for ns in times), "invalid_arrivals")
    if pcm is None:
        player = Playback(RATE, conditions["buffer_ms"])
    else:
        require(len(pcm) == frames * 2, "duration_mismatch")
        player = PCMPlayback(RATE, conditions["buffer_ms"], conditions["signal_dbfs"])
    previous = 0
    for stop, ns in zip([*seams, frames], times):
        player.receive(begin + ns, stop - previous if pcm is None else pcm[2 * previous:2 * stop])
        previous = stop
    expected = player.finish(begin, begin, end).metrics
    require(all(metrics[key] == value for key, value in expected.items()), "playback_mismatch")


def quality(report, directory):
    """Verify numbered WAVs against the run, then compute acoustic diagnostics separately."""
    require(report["conditions"]["capture"] and directory.is_dir() and not directory.is_symlink(), "missing_capture")
    expected = report["results"]["completed"]
    require(len(list(directory.glob("*.wav"))) == expected and expected > 0, "wav_count")
    records = report.get("items") if report["schema"] != "tts-http-v2" else [{} for _ in range(expected)]
    measured = []
    for index, row in enumerate(records):
        if row.get("error"):
            continue
        path = directory / f"{index:06d}.wav"
        require(not path.is_symlink() and path.is_file() and path.stat().st_size <= (2 * MAX_FRAMES + 4096),
                "invalid_capture")
        if report["schema"] == SCHEMA:
            with wave.open(str(path), "rb") as wav:
                require(wav.getnframes() < MAX_FRAMES, "invalid_capture")
                pcm = wav.readframes(wav.getnframes())
            require(hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"], "wrong_capture")
            _replay(row, report["conditions"], pcm)
        metrics = waveform(path, row.get("seams", ()))
        if "metrics" in row:
            require(metrics["audio_s"] == row["metrics"]["audio_s"], "duration_mismatch")
        measured.append(metrics)
    require(len(measured) == expected and math.isclose(sum(m["audio_s"] for m in measured),
            report["results"]["audio_s"], rel_tol=1e-9), "duration_mismatch")
    return dict(totals(measured), content_bound=report["schema"] == SCHEMA,
                known_seams=report["schema"] != "tts-http-v2")


def collect(opts, *, mock=None):
    jobs, conditions = prepare(opts)
    verify_sources(opts.upstream)
    stream = conditions["stream"]
    client = mock if mock is not None else Transport(opts)
    observed = client.inspect(stream, opts.timeout)
    planned = len(jobs) * opts.repeat
    report = dict(schema=SCHEMA, origin="simulation" if mock is not None else "loopback_grpc",
                  server_artifacts_verified=False, hardware_verified=False, eos_observed=False,
                  quality_approved=False, complete=False, conditions=conditions,
                  declared=dict(gpu=opts.gpu, cards=opts.cards, build_sha256=opts.build_sha256),
                  observed=observed, hourly_cost=opts.hourly_cost, planned=planned, items=[])
    warm = []
    for i in range(opts.warmup):
        trial = request(client, jobs[i % len(jobs)], opts, stream)[0]
        warm.append(trial)
        if trial.error:
            break
    if warm:
        report["warmup"] = summary(warm, warm[0].sent)
        if warm[-1].error:
            report.update(error="warmup_failed", unsubmitted=planned)
            return report
    output = output_directory(opts.audio_dir) if opts.audio_dir else nullcontext()
    with output as directory:
        def issue(i):
            capture = (directory, i) if directory is not None else None
            return request(client, jobs[i % len(jobs)], opts, stream, capture)
        start = perf_counter_ns()
        with ThreadPoolExecutor(max_workers=opts.concurrency) as pool:
            trials = []
            for trial, seams, times, sha in pool.map(issue, range(planned)):
                begin, end = trial.sent - start, trial.end - start
                trials.append(Trial(begin, begin, end, trial.metrics, trial.error))
                report["items"].append(dict(begin_ns=begin, end_ns=end, metrics=trial.metrics,
                                            error=trial.error or None, seams=seams, packet_times_ns=times,
                                            pcm_sha256=sha))
    result = report["results"] = aggregate(trials, conditions, opts.hourly_cost)
    try:
        if observed != client.inspect(stream, opts.timeout):
            report["error"] = "server_settings_changed"
    except Exception:
        report["error"] = "postflight_unavailable"
    if opts.audio_dir and result["completed"]:
        try:
            report["quality"] = quality(report, opts.audio_dir)
        except Exception:
            report["error"] = "invalid_capture"
    report["complete"] = result["completed"] == planned and not report.get("error")
    return report


def _validate(report):
    """Catch incompatible or internally inconsistent records, not a proof of server provenance."""
    schema = report["schema"]
    require(schema in (SCHEMA, "tts-http-v2", "cv2-native-v1"), "unknown_schema")
    r, c = report["results"], report["conditions"]
    require(all(type(c[k]) is int and c[k] > 0 for k in ("inputs", "repeat", "concurrency"))
            and type(c["warmup"]) is int and c["warmup"] >= 0
            and type(c["stream"]) is type(c["capture"]) is bool and c.get("rps") is None
            and r["drain_s"] is None, "expected_closed_loop")
    n = c["inputs"] * c["repeat"]
    require(r["completed"] == r["scheduled"] == n and not r["errors"] and not report.get("error")
            and (schema == "tts-http-v2" or report["complete"] is True), "incomplete_run")
    require(c["rate"] == RATE and c["signal_window_ms"] == WINDOW_MS, "wrong_pcm_contract")
    for key in ("audio_s", "audio_s_per_s", "requests_per_s", "wall_s"):
        require(type(r[key]) in (int, float) and math.isfinite(r[key]) and r[key] > 0, "invalid_result")
    require(math.isclose(r["audio_s"] / r["wall_s"], r["audio_s_per_s"])
            and math.isclose(n / r["wall_s"], r["requests_per_s"])
            and math.isclose(r["trimmed_audio_s"] / r["wall_s"], r["trimmed_audio_s_per_s"])
            and 0 <= r["trimmed_audio_s_per_s"] <= r["audio_s_per_s"]
            and 1 <= r["peak_in_flight"] <= c["concurrency"], "invalid_throughput")
    low = r["low_energy_streams"]
    require(type(low) is int and 0 <= low <= n and r["low_energy_rate"] == low / n
            and (low == n) == (r["first_signal_play_ms"]["p95"] is None) == (r["trimmed_audio_s"] == 0),
            "invalid_onset")
    cost = report["hourly_cost"]
    require((cost is None and r["cost_per_audio_hour"] is None) or
            (type(cost) in (float, int) and math.isfinite(cost) and cost >= 0
             and math.isclose(cost / r["audio_s_per_s"], r["cost_per_audio_hour"])), "invalid_cost")
    if schema != SCHEMA:
        return
    require(report["origin"] in ("loopback_grpc", "simulation") and report["server_artifacts_verified"] is False
            and report["hardware_verified"] is False and report["eos_observed"] is False
            and report["quality_approved"] is False and len(report["items"]) == report["planned"] == n,
            "invalid_origin")
    require(c["boundary"] == BOUNDARY and c["source"] == REVISION and c["sampling"] == SAMPLING
            and c["prompts"] in ("cached_001", "upload_16k")
            and c["first_hop"] == (15 if c["stream"] else None)
            and c["chunk_strategy"] == ("exponential" if c["stream"] else None), "invalid_profile")
    for key in ("workload_sha256", "fixture_id", "declared_weights_sha256"):
        digest(c[key])
    digest(report["declared"]["build_sha256"])
    expected = set(MODELS)
    if c["prompts"] == "cached_001":
        expected -= {"audio_tokenizer", "speaker_embedding"}
    require(set(report["observed"]) == expected, "incomplete_metadata")
    for name, observed in report["observed"].items():
        decoupled = c["stream"] and name in (MODEL, "tensorrt_llm")
        require(observed["decoupled"] is decoupled and observed["max_batch_size"] > 0
                and observed["queue_delay_us"] >= 0 and all(v >= 0 for v in observed["instances"]),
                "inconsistent_metadata")
    cards = report["declared"]["cards"]
    require(type(cards) is int and 1 <= cards <= 128, "invalid_deployment")
    if c["warmup"]:
        w = report["warmup"]
        require(w["completed"] == w["scheduled"] == c["warmup"], "incomplete_warmup")
    trials = []
    for item in report["items"]:
        begin, end, m = item["begin_ns"], item["end_ns"], item["metrics"]
        require(type(begin) is type(end) is int and 0 <= begin < end and not item["error"]
                and (end - begin) / 1e6 == m["complete_ms"] and 0 < m["audio_s"] < MAX_FRAMES / RATE
                and 0 <= m["first_pcm_ms"] <= m["ttfa_ms"] <= m["complete_ms"], "invalid_trial")
        _replay(item, c)
        if c["capture"]:
            digest(item["pcm_sha256"])
        trials.append(Trial(begin, begin, end, m))
    require(fingerprint(aggregate(trials, c, report["hourly_cost"])) == fingerprint(r), "summary_mismatch")


def _panel(report):
    r = report["results"]
    out = {k: r[k] for k in ("scheduled", "completed", "wall_s", "audio_s", "audio_s_per_s",
                             "trimmed_audio_s_per_s", "requests_per_s", "low_energy_streams", "stalled_streams",
                             "stalls", "peak_in_flight", "mean_in_flight", "cost_per_audio_hour")}
    out["hourly_cost"] = report["hourly_cost"]
    for k in ("first_pcm_ms", "ttfa_ms", "first_signal_play_ms", "stall_ms", "complete_ms", "rtf"):
        for p in ("p50", "p95", "p99"):
            value = out[k + "_" + p] = r[k][p]
            require(value is not None or (k == "first_signal_play_ms"
                    and r["low_energy_streams"] == r["completed"]), "missing_metric")
    require(all(v is None or type(v) in (float, int) and math.isfinite(v) and v >= 0
                for v in out.values()), "invalid_metric")
    if report["schema"] == SCHEMA:
        c = report["conditions"]
        out.update(boundary=BOUNDARY, prompts=c["prompts"], sampling=dict(SAMPLING), first_hop=c["first_hop"],
                   declared_cards=report["declared"]["cards"])
    elif report["schema"] == "cv2-native-v1":
        out.update(boundary="native_call_through_device_drain", prompts="registered", sampling="native_ras")
    else:
        out.update(boundary="http_new_connection_through_eof", prompts="server_managed", sampling="unknown")
    return dict(out, schema=report["schema"])


def compare(candidate, baseline, *, diagnostic=False, candidate_audio=None, baseline_audio=None):
    _validate(candidate)
    _validate(baseline)
    a, b = baseline["conditions"], candidate["conditions"]
    require(candidate["schema"] == SCHEMA and all(a[k] == b[k] for k in (
        "workload_sha256", "stream", "concurrency", "inputs", "repeat", "warmup", "buffer_ms",
        "signal_dbfs", "capture")), "workload_or_playout_mismatch")
    out = dict(schema="cv2-triton-comparison-v1", candidate=_panel(candidate), baseline=_panel(baseline),
               quality_approved=False, server_artifacts_verified=False, hardware_verified=False,
               origin=candidate["origin"], cost_basis="whole_deployment_per_completed_audio_hour",
               workload={k: b[k] for k in ("stream", "concurrency", "inputs", "repeat", "warmup",
                                           "buffer_ms", "signal_dbfs", "capture")})
    if baseline["schema"] == SCHEMA:
        require(candidate["origin"] == baseline["origin"], "simulation_mismatch")
        out.update(same_declared_build=candidate["declared"]["build_sha256"] == baseline["declared"]["build_sha256"],
                   same_observed_settings=candidate["observed"] == baseline["observed"])
    else:
        require(candidate["origin"] != "simulation", "simulation_mismatch")
    if diagnostic:
        out.update(scope="side_by_side_only", caveats=[
            "sampling_or_hop_may_differ", "prompt_cache_and_features_not_verified",
            "timing_or_protocol_boundaries_may_differ", "server_weights_not_proven"])
    else:
        require(baseline["schema"] == SCHEMA and fingerprint(a) == fingerprint(b), "requires_identical_triton_runs")
        x, y = baseline["results"], candidate["results"]
        out.update(scope="matched_rpc_conditions",
                   audio_s_per_s_ratio=y["audio_s_per_s"] / x["audio_s_per_s"],
                   trimmed_audio_s_per_s_ratio=(y["trimmed_audio_s_per_s"] / x["trimmed_audio_s_per_s"]
                                                if x["trimmed_audio_s_per_s"] else None),
                   requests_per_s_ratio=y["requests_per_s"] / x["requests_per_s"],
                   duration_ratio=y["audio_s"] / x["audio_s"],
                   ttfa_p95_delta_ms=y["ttfa_ms"]["p95"] - x["ttfa_ms"]["p95"],
                   stall_p99_delta_ms=y["stall_ms"]["p99"] - x["stall_ms"]["p99"],
                   first_signal_play_p95_delta_ms=(
                       None if x["low_energy_streams"] or y["low_energy_streams"]
                       else y["first_signal_play_ms"]["p95"] - x["first_signal_play_ms"]["p95"]))
    require(bool(baseline_audio) == bool(candidate_audio), "paired_audio_required")
    if candidate_audio:
        out["candidate"]["waveform"] = quality(candidate, candidate_audio)
        out["baseline"]["waveform"] = quality(baseline, baseline_audio)
    return out


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = p.add_subparsers(dest="action", required=True)
    run = commands.add_parser("collect", allow_abbrev=False)
    run.add_argument("workload", type=Path)
    run.add_argument("--upstream", type=Path, required=True, help="pinned CosyVoice source checkout")
    run.add_argument("--server", required=True, help="explicit 127.0.0.1:PORT or [::1]:PORT")
    prompts = run.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--voices", type=Path)
    prompts.add_argument("--cache-001-sha256", help="declared SHA-256 of preloaded speaker table")
    run.add_argument("--allow-prompt-upload", action="store_true", help="send local prompt PCM and transcript")
    run.add_argument("--weights-sha256", required=True, help="declared digest of the exact model inventory")
    run.add_argument("--build-sha256", required=True, help="declared digest of the compiled deployment inventory")
    run.add_argument("--gpu", required=True, help="public GPU model label supplied by the operator")
    run.add_argument("--cards", type=int, required=True)
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--warmup", type=int, default=1)
    run.add_argument("--repeat", type=int, default=1)
    run.add_argument("--buffer-ms", type=int, default=120)
    run.add_argument("--signal-dbfs", type=float, default=DEFAULT_SIGNAL_DBFS)
    run.add_argument("--timeout", type=float, default=180)
    run.add_argument("--max-ttfa-ms", type=float)
    run.add_argument("--max-stall-ms", type=float)
    run.add_argument("--hourly-cost", type=float)
    run.add_argument("--audio-dir", type=Path)
    pair = commands.add_parser("compare", allow_abbrev=False)
    pair.add_argument("candidate", type=Path, help="Triton JSON report")
    pair.add_argument("baseline", type=Path, help="matched Triton report, or SDK/HTTP with --diagnostic")
    pair.add_argument("--diagnostic", action="store_true", help="juxtapose only, without performance ratios")
    pair.add_argument("--candidate-audio", type=Path)
    pair.add_argument("--baseline-audio", type=Path)
    for command in (run, pair):
        command.add_argument("--output", type=Path)
    opts = p.parse_args(argv)
    if opts.action == "collect":
        endpoint(opts.server)
        require(bool(opts.voices) == opts.allow_prompt_upload, "explicit_prompt_upload_consent_required")
        if opts.output and opts.audio_dir:
            require(opts.output.resolve() != opts.audio_dir.resolve(), "distinct_outputs_required")
        digest(opts.weights_sha256)
        digest(opts.build_sha256)
        if opts.cache_001_sha256 is not None:
            digest(opts.cache_001_sha256)
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .+_-]{0,39}", opts.gpu) and 1 <= opts.cards <= 128,
                "invalid_deployment")
        require(1 <= opts.concurrency <= 256 and 0 <= opts.warmup <= 100000 and 1 <= opts.repeat <= 100000
                and 0 < opts.timeout <= 86400 and 0 <= opts.buffer_ms <= 30000 and -120 <= opts.signal_dbfs <= 0
                and all(v is None or 0 <= v <= 1e12 for v in (opts.max_ttfa_ms, opts.max_stall_ms, opts.hourly_cost)),
                "invalid_options")
    for path in (opts.output, getattr(opts, "audio_dir", None)):
        if path:
            require(not path.exists() and not path.is_symlink() and path.parent.is_dir()
                    and not path.resolve().is_relative_to(ROOT), "exclusive_outputs_outside_source_required")
    return opts


def main(argv=None):
    try:
        opts = parse_args(argv)
        if opts.action == "collect":
            report = collect(opts)
            code = int(not report["complete"] or report["results"]["qualified"] != report["planned"])
        else:
            report = compare(decode_request(opts.candidate.read_bytes()), decode_request(opts.baseline.read_bytes()),
                             diagnostic=opts.diagnostic, candidate_audio=opts.candidate_audio,
                             baseline_audio=opts.baseline_audio)
            code = 0
        output = json.dumps(report, indent=2, allow_nan=False)
        if opts.output:
            with _new_file(opts.output) as f:
                f.write((output + "\n").encode())
        else:
            print(output)
        return code
    except Exception as exc:
        print(str(exc) if isinstance(exc, Invalid) else type(exc).__name__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
