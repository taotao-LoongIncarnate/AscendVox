"""Run paired native CosyVoice 2 benchmarks with a single caller and pre-registered voices."""
import argparse
from contextlib import closing, nullcontext
from functools import partial
import hashlib
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import tempfile
from threading import Event, Lock
from time import perf_counter_ns
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.tts import RATE, corpus
from core.graph import fingerprint
from evaluation.tts import DEFAULT_SIGNAL_DBFS, SECOND, WINDOW_MS, PCMPlayback, Trial, summary
from models.cosyvoice2.inventory import _architecture, inspect_model
from models.cosyvoice2.limits import frame_buckets
from models.cosyvoice2.requests import decode_request, parse_request
from models.cosyvoice2.text import normalize
from offline.tts import output_directory, staged_wav
from sdk.cosyvoice2 import _new_file, _pcm, load_voices

SCHEMA = "cv2-native-v1"


class Fixtures:
    """Hash the actual recording, register each voice once and verify its exact token IDs."""
    def __init__(self, engine):
        self.engine = engine
        self.identities = {}

    def add_zero_shot_spk(self, text, audio, name):
        if (not name.strip() or len(name) > 256 or not isinstance(text, str) or not text.strip()
                or len(text) > 4096 or normalize(text) != text or audio.stat().st_size > 128 << 20):
            raise ValueError("use a canonical prompt and a bounded recording")
        with audio.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        tokens, speech = self.engine.register(text, audio, name)
        if (not 1 <= len(speech) <= 750 or not 1 <= len(tokens) <= 1024
                or list(tokens) != self.engine.encode(text)):
            raise ValueError("inconsistent prompt")
        with audio.open("rb") as f:
            if digest != hashlib.file_digest(f, "sha256").hexdigest():
                raise ValueError("changed recording")
        self.identities[name] = (text, digest, tokens, speech)

    def requests(self, path):
        bodies, stream = corpus(path)
        jobs = [parse_request(body, self.identities) for body in bodies]
        tokens = []
        for job in jobs:
            # Cached instruction prompts in this upstream revision do not replace the transcript.
            if job["mode"] not in ("zero_shot", "cross_lingual") or job["seed"] is None:
                raise ValueError("use a seeded zero-shot or cross-lingual workload")
            ids = self.engine.encode(job["text"])
            if not 1 <= len(ids) <= 80 or not any(c.isalnum() for c in job["text"]):
                raise ValueError("use one pre-normalized utterance per request")
            tokens.append(ids)
        return jobs, dict(workload_sha256=hashlib.sha256(b"\n".join(bodies)).hexdigest(),
                          fixture_id=fingerprint([self.identities, tokens]), voices=len(self.identities),
                          inputs=len(jobs), unique_inputs=len(set(bodies)), stream=stream)


def _device(torch, device):
    if device == "cpu":
        if torch.cuda.is_available():
            raise RuntimeError("expected CPU-only execution")
        return platform.machine(), lambda: None
    if device == "cuda":
        backend = torch.cuda
        if not torch.version.cuda or not backend.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    else:
        import torch_npu  # registers the NPU backend
        backend = torch.npu
        if not backend.is_available():
            raise RuntimeError("Ascend unavailable")
    backend.set_device(0)
    return backend.get_device_name(0), partial(backend.synchronize, 0)


def _resident(model, device):
    lm = model.llm if hasattr(model, "llm") else model.lm
    for network in (lm, model.flow, model.hift):
        locations = {str(p.device) for p in network.parameters()}
        if locations != {"cuda:0" if device == "cuda" else device}:
            raise RuntimeError("unexpected model placement")


def official(inv, fp16):
    """Instantiate only approved inference components, never execute a model YAML."""
    from transformers import Qwen2Config, Qwen2ForCausalLM, AutoTokenizer
    from omegaconf import DictConfig
    from matcha.utils.audio import mel_spectrogram
    from cosyvoice.cli.model import CosyVoice2Model
    from cosyvoice.cli.frontend import CosyVoiceFrontEnd
    from cosyvoice.tokenizer.tokenizer import get_qwen_tokenizer
    from cosyvoice.llm.llm import Qwen2Encoder, Qwen2LM
    from cosyvoice.utils.common import ras_sampling
    from cosyvoice.flow.decoder import CausalConditionalDecoder
    from cosyvoice.flow.flow_matching import CausalConditionalCFM
    from cosyvoice.flow.flow import CausalMaskedDiffWithXvec
    from cosyvoice.transformer.upsample_encoder import UpsampleConformerEncoder
    from cosyvoice.hifigan.generator import HiFTGenerator
    from cosyvoice.hifigan.f0_predictor import ConvRNNF0Predictor

    def options(values):
        return {k: v for k, v in values.items() if k != "@"}
    cfg = _architecture(inv.chunk_size)
    blank = str(inv.root / "CosyVoice-BlankEN")
    lm = options(cfg["llm"])
    lm["sampling"] = partial(ras_sampling, **options(lm["sampling"]))
    init = Qwen2ForCausalLM(Qwen2Config.from_pretrained(blank, local_files_only=True))
    with patch.object(Qwen2ForCausalLM, "from_pretrained", return_value=init):
        lm["llm"] = Qwen2Encoder(blank)
    llm = Qwen2LM(**lm)
    flow = options(cfg["flow"])
    flow["encoder"] = UpsampleConformerEncoder(**options(flow["encoder"]))
    dec = options(flow["decoder"])
    dec["cfm_params"] = DictConfig(dict(dec["cfm_params"]["content"], training_cfg_rate=.2, reg_loss_type="l1"))
    dec["estimator"] = CausalConditionalDecoder(**options(dec["estimator"]))
    flow["decoder"] = CausalConditionalCFM(**dec)
    hift = options(cfg["hift"])
    hift["f0_predictor"] = ConvRNNF0Predictor(**options(hift["f0_predictor"]))
    model = CosyVoice2Model(llm, CausalMaskedDiffWithXvec(**flow), HiFTGenerator(**hift), fp16)
    model.load(*(str(inv.path(name + ".pt")) for name in ("llm", "flow", "hift")))
    extractor = partial(mel_spectrogram, **options(cfg["feat_extractor"]))
    local = partial(AutoTokenizer.from_pretrained, local_files_only=True, trust_remote_code=False)
    without_tn = {"wetext": None, "ttsfrd": None}
    with patch.object(AutoTokenizer, "from_pretrained", local), patch.dict(sys.modules, without_tn):
        tokenizer = get_qwen_tokenizer(blank, skip_special_tokens=True)
        frontend = CosyVoiceFrontEnd(lambda: tokenizer, extractor, inv.frontend_bytes("campplus.onnx"),
                                      inv.frontend_bytes("speech_tokenizer_v2.onnx"))
    return model, frontend


class Reference:
    def __init__(self, opts, inv, deployment):
        from tools.cv2_parity import REVISIONS, _upstream
        _upstream(opts.upstream.resolve(strict=True))
        self.model, self.frontend = official(inv, opts.precision == "fp16")
        _resident(self.model, opts.device)
        self.reset = opts.reset_hop
        self.initial = self.model.token_hop_len
        if self.initial != inv.chunk_size:
            raise ValueError("upstream chunk size mismatch")
        self.encode = self.frontend.tokenizer.encode
        deployment.update(revisions=REVISIONS, profile="upstream-pytorch",
                          hop_policy="reset" if self.reset else "persistent",
                          tokenizer_providers=self.frontend.speech_tokenizer_session.get_providers(),
                          flow_precision=opts.precision, sampling_device=opts.device,
                          fp16_autocast=opts.precision == "fp16", tf32=False if opts.device == "cuda" else None)

    def register(self, text, audio, name):
        row = self.frontend.frontend_zero_shot("", text, str(audio), RATE, "")
        del row["text"], row["text_len"]
        self.frontend.spk2info[name] = row
        return row["prompt_text"][0].tolist(), row["flow_prompt_speech_token"][0].tolist()

    def hop(self):
        if self.reset:
            self.model.token_hop_len = self.initial
        return self.model.token_hop_len

    def inference(self, job):
        import torch
        torch.manual_seed(job["seed"])
        if job["mode"] == "zero_shot":
            data = self.frontend.frontend_zero_shot(job["text"], "", None, RATE, job["voice"])
        else:
            data = self.frontend.frontend_cross_lingual(job["text"], None, RATE, job["voice"])
        return self.model.tts(**data, stream=job["stream"], speed=job["speed"])

    def close(self):
        pass


class Candidate:
    def __init__(self, opts, inv, deployment):
        from sdk import open_cosyvoice2
        self.sdk = open_cosyvoice2(inv.root, device=opts.device, precision=opts.precision,
                                   profile=opts.profile, flow_graph_frames=opts.flow_graph_frames,
                                   flow_graph_precision=opts.flow_graph_precision)
        if self.sdk.inventory != inv or self.sdk.ref.precision != opts.precision:
            raise RuntimeError("unexpected SDK model or precision")
        engine = self.sdk.model
        _resident(engine, opts.device)
        self.encode = engine.text.encode
        deployment.update(profile=engine.profile, hop_policy="per_request", sampling_device="cpu",
                          tokenizer_providers=engine.frontend.tokenizer.get_providers(),
                          flow_graph_frames=opts.flow_graph_frames, flow_precision=opts.flow_graph_precision,
                          dynamic_flow_precision="fp32", fp16_autocast=False,
                          execution_id=self.sdk.ref.calibration)

    def register(self, text, audio, name):
        self.sdk.add_zero_shot_spk(text, audio, name)
        prompt = self.sdk._prompt(name, "", None, False)
        return prompt.text, prompt.speech

    def hop(self):
        return self.sdk.model.hop

    def inference(self, job):
        args = dict(stream=job["stream"], speed=job["speed"], text_frontend=False, seed=job["seed"])
        if job["mode"] == "zero_shot":
            return self.sdk.inference_zero_shot(job["text"], "", None, job["voice"], **args)
        return self.sdk.inference_cross_lingual(job["text"], None, job["voice"], **args)

    def close(self):
        self.sdk.close()


def _finite(chunks):
    import torch
    with closing(chunks):
        for result in chunks:
            wav = result["tts_speech"]
            if wav.device.type != "cpu" or wav.ndim != 2 or wav.shape[0] != 1 or not wav.numel():
                raise ValueError("expected a mono CPU waveform")
            if not wav.is_floating_point() or not torch.isfinite(wav).all():
                raise ValueError("invalid audio")
            yield {"tts_speech": wav.float()}


def measure(generate, sync, buffer_ms, signal_dbfs, capture=None):
    """Time through host PCM16 conversion and generator teardown, including the final drain."""
    playback = PCMPlayback(RATE, buffer_ms, signal_dbfs)
    seams = []
    data = bytearray() if capture is not None else None
    sync()
    start = perf_counter_ns()
    try:
        with closing(generate()) as packets:
            for packet in packets:
                now = perf_counter_ns()
                if playback.frames:
                    seams.append(playback.frames)
                playback.receive(now, packet)
                if playback.incomplete or playback.frames > 300 * RATE:
                    raise ValueError("invalid or oversized chunk")
                if data is not None:
                    data.extend(packet)
        sync()
        trial = playback.finish(start, start, perf_counter_ns())
        if data is not None:
            with staged_wav(*capture, RATE) as (_, wav):
                wav.writeframes(data)
        return trial, seams
    except Exception as exc:
        return Trial(start, start, perf_counter_ns(), error=type(exc).__name__), []


def _worker(opts, cache, channel):
    # Keep framework logs, including exceptions in upstream background threads, off the report channel.
    import threading
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    logging.disable(logging.CRITICAL)
    os.environ.pop("onnx_path", None)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      HF_HOME=cache, MPLCONFIGDIR=cache, NUMBA_CACHE_DIR=cache, XDG_CACHE_HOME=cache,
                      TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS=str(opts.threads),
                      OPENBLAS_NUM_THREADS=str(opts.threads), MKL_NUM_THREADS=str(opts.threads))
    if opts.device != "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        start = perf_counter_ns()
        channel.send(("stage", "device"))
        import torch
        torch.set_num_threads(opts.threads)
        torch.set_num_interop_threads(1)
        name, sync = _device(torch, opts.device)
        channel.send(("stage", "model"))
        inv = inspect_model(opts.model_dir)
        if not inv.summary()["reference_match"]:
            raise ValueError("expected pinned official CosyVoice 2 model")
        deployment = dict(engine=opts.engine, device=opts.device, hardware=name, precision=opts.precision,
                          torch=torch.__version__, cuda=torch.version.cuda, threads=opts.threads,
                          hift_precision="fp32", python=platform.python_version())
        if opts.device == "npu:0":
            import torch_npu
            deployment["torch_npu"] = torch_npu.__version__
        with closing((Reference if opts.engine == "upstream" else Candidate)(opts, inv, deployment)) as engine:
            import onnxruntime
            deployment["onnxruntime"] = onnxruntime.__version__
            if opts.engine == "upstream":
                import transformers
                deployment["transformers"] = transformers.__version__
            sync()
            loaded = perf_counter_ns()
            channel.send(("stage", "fixtures"))
            fixtures = Fixtures(engine)
            load_voices(fixtures, opts.voices)
            jobs, conditions = fixtures.requests(opts.workload)
            sync()
            deployment.update(init_s=(loaded - start) / SECOND, fixtures_s=(perf_counter_ns() - loaded) / SECOND)
            conditions.update(model_id=inv.model_id, concurrency=1, rate=RATE, capture=bool(opts.audio_dir),
                              warmup=opts.warmup, repeat=opts.repeat, buffer_ms=opts.buffer_ms,
                              signal_dbfs=opts.signal_dbfs, signal_window_ms=WINDOW_MS, timeout=opts.timeout,
                              text_frontend=False, flow_steps=10)
            channel.send(("ready", (deployment, conditions)))
            failure, lock = Event(), Lock()

            def thread_failed(_):
                # Upstream streaming polls an end flag set only on normal LLM exit.
                failure.set()
                with lock:
                    channel.send(("error", "ThreadError"))

            def generate():
                yield from _pcm(_finite(engine.inference(row)))
                if failure.is_set():
                    raise RuntimeError("worker thread failed")

            output = output_directory(opts.audio_dir) if opts.audio_dir else nullcontext()
            with output as directory, patch.object(threading, "excepthook", thread_failed):
                for warm, count in ((True, opts.warmup), (False, len(jobs) * opts.repeat)):
                    for index in range(count):
                        row = jobs[index % len(jobs)]
                        capture = None if warm or directory is None else (directory, index)
                        hop = engine.hop() if row["stream"] else None
                        with lock:
                            channel.send(("begin", (warm, hop, perf_counter_ns())))
                        trial, seams = measure(generate, sync, opts.buffer_ms, opts.signal_dbfs, capture)
                        with lock:
                            if failure.is_set():
                                return
                            channel.send(("trial", (trial, seams)))
                        if trial.error:
                            return  # an interrupted generator can leave the reference caches dirty
            channel.send(("stage", "recheck"))
            inv.verify()
        channel.send(("verified", True))
    except Exception as exc:
        channel.send(("error", type(exc).__name__))
    finally:
        channel.close()


def _collect(channel, opts):
    """Use a separate clock watchdog even when a generator never yields after a worker error."""
    report = dict(schema=SCHEMA, complete=False, quality_approved=False, stage="start", items=[])
    attempts, warmup = [], []
    running = None
    while True:
        try:
            if not channel.poll(opts.timeout if running else opts.startup_timeout):
                report["error"] = "RequestTimeout" if running else "WorkerTimeout"
                break
            kind, value = channel.recv()
        except (EOFError, OSError):
            report["error"] = "WorkerStopped"
            break
        if kind == "stage":
            report["stage"] = value
        elif kind == "ready":
            report["deployment"], report["conditions"] = value
        elif kind == "begin":
            running = value
            report["stage"] = "warmup" if value[0] else "measurement"
        elif kind == "trial":
            warm, hop, _ = running
            running = None
            trial, seams = value
            (warmup if warm else attempts).append(trial)
            if not warm:
                report["items"].append(dict(initial_hop=hop, seams=seams, error=trial.error or None,
                                            metrics=trial.metrics))
            if trial.error:
                report["error"] = trial.error
                break
        elif kind == "error":
            report["error"] = value
            break
        elif kind == "verified":
            report["stage"] = "complete"
            break
    if running:
        warm, hop, start = running
        trial = Trial(start, start, perf_counter_ns(), error=report["error"])
        (warmup if warm else attempts).append(trial)
        if not warm:
            report["items"].append(dict(initial_hop=hop, seams=[], error=trial.error, metrics=None))
    if warmup:
        report["warmup"] = summary(warmup, warmup[0].sent)
    if "conditions" in report:
        planned = report["conditions"]["inputs"] * opts.repeat
        completed = sum(not t.error for t in attempts)
        report.update(planned=planned, attempted=len(attempts), failed=len(attempts) - completed,
                      unsubmitted=planned - len(attempts))
        if attempts:
            report["results"] = summary(attempts, attempts[0].sent, hourly_cost=opts.hourly_cost)
            report["hourly_cost"] = opts.hourly_cost
        report["complete"] = (report["stage"] == "complete" and "error" not in report
                              and len(warmup) == opts.warmup and completed == planned)
    return report


def run(opts):
    ctx = multiprocessing.get_context("spawn")
    reader, sender = ctx.Pipe(duplex=False)
    with tempfile.TemporaryDirectory() as cache, reader, sender:
        process = ctx.Process(target=_worker, args=(opts, cache, sender))
        process.start()
        sender.close()
        report = {}
        try:
            report = _collect(reader, opts)
        finally:
            process.join(timeout=30 if report.get("complete") else 2)
            if process.is_alive():
                if report.get("complete"):
                    report.update(stage="shutdown", error="ShutdownTimeout", complete=False)
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        if process.exitcode and "error" not in report:
            report.update(stage="shutdown", error="WorkerExit", complete=False)
    return report


def compare(candidate, baseline):
    """Only compare complete native runs. A different launch hop changes streaming work."""
    if (baseline.get("schema") != SCHEMA or candidate.get("schema") != SCHEMA
            or fingerprint(baseline["conditions"]) != fingerprint(candidate["conditions"])
            or baseline["deployment"]["threads"] != candidate["deployment"]["threads"]):
        raise ValueError("incompatible conditions")
    expected = baseline["conditions"]["inputs"] * baseline["conditions"]["repeat"]
    for data in (baseline, candidate):
        metrics = data["results"]
        if (data["complete"] is not True or not expected == metrics["scheduled"] == metrics["completed"]
                or len(data["items"]) != expected or any(item["error"] for item in data["items"])
                or not all(type(metrics[k]) in (float, int) and math.isfinite(metrics[k]) and metrics[k] > 0
                           for k in ("audio_s", "audio_s_per_s", "requests_per_s"))):
            raise ValueError("incomplete run")
    if [row["initial_hop"] for row in candidate["items"]] != [row["initial_hop"] for row in baseline["items"]]:
        raise ValueError("different initial hops")
    a, b = baseline["results"], candidate["results"]
    result = {k + "_ratio": b[k] / a[k] for k in ("audio_s", "audio_s_per_s", "requests_per_s")}
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("invalid ratios")
    for name, rank in (("ttfa_ms", "p95"), ("first_signal_play_ms", "p95"), ("stall_ms", "p99")):
        if name == "first_signal_play_ms" and (a["low_energy_streams"] or b["low_energy_streams"]):
            delta = None
        else:
            if not all(type(m[name][rank]) in (float, int) and math.isfinite(m[name][rank])
                       and m[name][rank] >= 0 for m in (a, b)):
                raise ValueError("invalid timing")
            delta = b[name][rank] - a[name][rank]
        result[name + "_" + rank + "_delta"] = delta
    result["same_precision_labels"] = all(baseline["deployment"][key] == candidate["deployment"][key]
                                           for key in ("precision", "flow_precision"))
    return result


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workload", type=Path)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--voices", type=Path, required=True)
    p.add_argument("--engine", choices=("upstream", "ascendvox"), required=True)
    p.add_argument("--device", choices=("cuda", "npu:0", "cpu"), required=True)
    p.add_argument("--upstream", type=Path, help="pinned local checkout, upstream engine only")
    p.add_argument("--reset-hop", action="store_true", help="reset upstream stream hop before every request")
    p.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--profile", choices=("eager", "graph", "fused"), default="eager")
    p.add_argument("--flow-graph-frames", type=int, nargs="+", default=[])
    p.add_argument("--flow-graph-precision", choices=("fp32", "fp16"), default="fp32")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--buffer-ms", type=int, default=120)
    p.add_argument("--signal-dbfs", type=float, default=DEFAULT_SIGNAL_DBFS)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--hourly-cost", type=float)
    p.add_argument("--timeout", type=int, default=180, help="watchdog seconds per request")
    p.add_argument("--startup-timeout", type=int, default=600, help="watchdog seconds per initialization stage")
    p.add_argument("--audio-dir", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if ((args.engine == "upstream" and (not args.upstream or args.device == "npu:0" or args.precision == "bf16"))
            or (args.engine == "ascendvox" and (args.upstream or args.reset_hop or args.device == "cuda"))
            or (args.device == "cpu" and args.precision != "fp32")
            or (args.profile != "eager" and (args.device != "npu:0" or args.precision == "fp32"))
            or (args.flow_graph_frames and args.profile != "graph")
            or (args.flow_graph_precision != "fp32" and not args.flow_graph_frames)):
        p.error("incompatible engine, device, precision or profile")
    try:
        frame_buckets(args.flow_graph_frames)
    except ValueError as error:
        p.error(str(error))
    if (not 0 <= args.buffer_ms <= 300000 or not -120 <= args.signal_dbfs <= 0
            or not 1 <= args.threads <= 256 or not 0 <= args.warmup <= 100000
            or not 1 <= args.repeat <= 100000 or not 1 <= args.timeout <= 86400
            or not 1 <= args.startup_timeout <= 86400
            or (args.hourly_cost is not None and not 0 <= args.hourly_cost <= 1e12)):
        p.error("invalid benchmark settings")
    for path in (args.output, args.audio_dir):
        if path and (path.exists() or path.is_symlink() or not path.parent.is_dir()
                     or path.resolve().is_relative_to(ROOT)):
            p.error("use new outputs outside this checkout")
    return args


def main(argv=None):
    args = parse_args(argv)
    report = run(args)
    code = 0 if report["complete"] else 1
    if args.compare and report["complete"]:
        try:
            report["comparison"] = compare(report, decode_request(args.compare.read_bytes()))
        except (TypeError, ValueError, KeyError, AttributeError, OSError, OverflowError):
            report["comparison"] = {"unavailable": "incompatible_or_invalid_baseline"}
            code = 2
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        try:
            with _new_file(args.output) as f:
                f.write((payload + "\n").encode("utf-8"))
        except OSError:
            print("failed to write report", file=sys.stderr)
            return 2
    else:
        print(payload)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
