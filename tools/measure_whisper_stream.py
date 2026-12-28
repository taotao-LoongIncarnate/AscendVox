"""Measure the registered Whisper stream on local PCM. Keep only text-free evidence."""
from __future__ import annotations

import argparse
from dataclasses import fields
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "app"), str(ROOT / "tools")]
import av_paths
from models.whisper.shape import canonical, digest, emit, identity, load, require
from models.whisper.search import TokenLimitError
from whisper_eval.long_form import read_wave
from whisper_eval.plan import HASH, RATE, annotations, inputs, new_dir
from whisper_eval.sdk_stream import LEGACY, MAX_AUDIO, Settings, legacy_totals, plan_for, replay, review


def materialize(manifest, references, settings, *, with_clusters=False):
    """Assemble the recording once. Only PCM is passed to the stream."""
    for path in (manifest, references):
        require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 4 << 20,
                "expected local JSONL files of at most 4 MiB")
    root = manifest.parent.resolve(strict=True)
    description, ids, content = [], set(), set()
    pcm = bytearray()
    for rid, language, path in inputs(manifest):
        require(path.absolute() == path.resolve(strict=True) and path.resolve().is_relative_to(root)
                and 0 < path.stat().st_size <= 2 * RATE * 120 + 4096,
                "use regular local WAV files up to 120 seconds")
        n, data = read_wave(path)
        pin = sha256(data).digest()
        require(rid not in ids and pin not in content and n <= 120 * RATE
                and len(description) < 512, "duplicate or oversized input")
        if description:
            require(language == description[0]["language"], "use one fixed language per run")
            pcm.extend(bytes(settings.gap_ms * 32))
        pcm.extend(data)
        require(len(pcm) <= MAX_AUDIO * 2, "input exceeds one hour")
        description.append(dict(request_id=rid, language=language, samples=n))
        ids.add(rid)
        content.add(pin)
    require(description, "empty workload")
    pin, labels, clusters = annotations(references, description)
    clips = [[row["samples"], len(ref), sum(map(len, ref))]
             for row, ref in zip(description, labels, strict=True)]
    items = (pcm, clips, description[0]["language"], labels, pin)
    return items + (clusters,) if with_clusters else items


def audit(folder, *, publish=False):
    """Independent of the inference stack, device, input audio and reference files."""
    plan = load(folder / "plan.json")
    trace = load(folder / "trace.json", 128 << 20)
    require(trace.keys() == {"plan_sha256", "binding", "events", "scores"}
            and trace["plan_sha256"] == identity(plan), "wrong plan binding")
    bound = trace["binding"]
    require(bound.keys() == {"device", "dtype", "model_id", "cache_key", "probe_sha256", "tool_sha256", "vad"}
            and bound["device"] == ("cpu" if plan["settings"]["device"] == "cpu" else "npu")
            and bound["dtype"] == plan["settings"]["compute_type"] and bound["model_id"] == plan["model_id"]
            and all(HASH.fullmatch(bound[k]) for k in ("cache_key", "probe_sha256", "tool_sha256")),
            "model or device differs from plan")
    if plan["settings"]["vad"] == "silero":
        vad = bound["vad"]
        require(vad.keys() == {"model_sha256", "provider", "onnxruntime"}
                and vad["model_sha256"] == "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"
                and vad["provider"] == "CPUExecutionProvider"
                and vad["onnxruntime"] == "1.32.0", "invalid Silero runtime")
    else:
        require(bound["vad"] is None, "unexpected model")
    result = review(plan, trace["events"], trace["scores"])
    result.update(plan_sha256=identity(plan), trace_sha256=identity(trace))
    if publish:
        require(plan["schema"] != LEGACY, "cannot issue legacy reports")
        emit(folder / "report.json", result)
    else:
        previous = load(folder / "report.json")
        if plan["schema"] == LEGACY:
            # Only the cumulative field ever used a version-dependent float sum.
            old = previous.get("cumulative_service_ms")
            require(type(old) is float and old in legacy_totals(trace["events"]), "report changed")
            result["cumulative_service_ms"] = old
        require(canonical(previous) == canonical(result), "report changed")
    return result


def run(args, phase):
    cfg = Settings(**{f.name: getattr(args, f.name) for f in fields(Settings)})
    phase[0] = "inputs"
    require((args.registered / "model.json").is_file(), "use an existing local registration")
    pcm, clips, language, labels, label_pin = materialize(args.manifest, args.references, cfg)
    plan = plan_for(cfg, clips, language, args.expect_id, sha256(pcm).hexdigest(), label_pin)
    options = cfg.options(language, args.silero_model)
    phase[0] = "output"
    folder = new_dir(args.output, args.registered)
    emit(folder / "plan.json", plan)
    phase[0] = "runtime"
    import faster_whisper
    from whisper_eval import sdk_stream
    from models.whisper import streaming
    from audio import vad
    require(faster_whisper.__version__ == "0+ascendvox" and
            Path(faster_whisper.__file__).resolve() == ROOT / "app/faster_whisper/__init__.py",
            "use the local SDK")
    detector = None
    if args.silero_model is not None:
        phase[0] = "silero"
        from audio.silero import PROVIDER, SHA256, VERSION, load_model
        load_model(args.silero_model)
        detector = dict(model_sha256=SHA256, provider=PROVIDER, onnxruntime=VERSION)
    phase[0] = "registered_model"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "binding"
        with faster_whisper.WhisperModel(args.registered, expected_id=args.expect_id, run_dir=path,
                                         device=cfg.device, compute_type=cfg.compute_type,
                                         cpu_threads=1, local_files_only=True) as model:
            bound = load(path / "loaded.json")
            observed = "npu" if cfg.device == "910B3" else "cpu"
            require(model.model_id == args.expect_id == bound["model_id"] and model.device == observed
                    and bound["device"] == observed and bound["dtype"] == cfg.compute_type,
                    "requested device, model or precision unavailable")
            binding = {k: bound[k] for k in ("device", "dtype", "model_id", "cache_key", "probe_sha256")}
            binding["vad"] = detector
            binding["tool_sha256"] = identity([digest(name) for name in
                (__file__, sdk_stream.__file__, streaming.__file__, vad.__file__, ROOT / "app/SHA256SUMS")])
            sync = lambda: None
            if observed == "npu":
                import torch
                sync = torch.npu.synchronize
            phase[0] = "warmup"
            with model.stream(**options) as stream:
                # One complete clip, same packet shape, explicit independent reset.
                for start in range(0, clips[0][0], cfg.packet):
                    end = min(start + cfg.packet, clips[0][0])
                    stream.feed(memoryview(pcm)[2*start:2*end], start_sample=start)
                stream.flush(end_sample=clips[0][0])
                sync()
                stream.reset()
                phase[0] = "replay"
                events, scores = replay(cfg, clips, stream, pcm, labels, sync)
    phase[0] = "evidence"
    emit(folder / "trace.json", dict(plan_sha256=identity(plan), binding=binding, events=events, scores=scores))
    return audit(folder, publish=True)


def parser():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = cli.add_subparsers(dest="action", required=True)
    verify = actions.add_parser("review", help="recompute metrics without model, audio or labels", allow_abbrev=False)
    verify.add_argument("--output", required=True, type=Path, help="existing evidence directory")
    trial = actions.add_parser("run", help="replay one continuous stream", allow_abbrev=False)
    for name in ("registered", "manifest", "references", "output"):
        trial.add_argument("--" + name, type=Path, required=True)
    trial.add_argument("--expect-id", required=True)
    trial.add_argument("--clock", choices=("projected", "realtime"), required=True,
                       help="projected uses measured costs and estimated arrivals, realtime paces actual calls")
    trial.add_argument("--device", choices=("cpu", "910B3"), required=True)
    trial.add_argument("--compute-type", choices=("float16", "float32"), default="float16")
    trial.add_argument("--metric", choices=("wer", "cer"), required=True)
    trial.add_argument("--vad", choices=("off", "acoustic", "silero"), default="acoustic")
    trial.add_argument("--silero-model", type=Path)
    trial.add_argument("--early-pause", action="store_true")
    for f in fields(Settings):
        if f.name not in ("clock", "device", "compute_type", "metric", "vad", "early_pause"):
            trial.add_argument("--" + f.name.replace("_", "-"), default=f.default,
                               type=float if f.name in ("max_error_percent", "retry_no_speech_threshold") else int)
    return cli


def main():
    args = parser().parse_args()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
    phase = ["review" if args.action == "review" else "settings"]
    try:
        result = audit(args.output) if args.action == "review" else run(args, phase)
    except Exception as exc:
        # Paths, labels, input identifiers and exception messages remain private.
        hints = {
            "settings": "Check durations, preview, device and quality limits.",
            "inputs": "Check registration, WAV format, relative paths, language, labels and duplicate inputs.",
            "output": "Choose a new private directory outside the app and model folders.",
            "runtime": "Check the isolated AscendVox SDK installation.",
            "silero": "Check the pinned Silero file and optional CPU ONNX Runtime.",
            "registered_model": "Check model ID, runtime dependencies and the requested device.",
            "warmup": "Check the first input, word alignment and available memory.",
            "replay": "Replay or lexical accounting failed. No valid result was published.",
            "evidence": "Evidence failed audit. Do not use the partial report.",
            "review": "Verify the plan, trace and report are complete and unmodified.",
        }
        if isinstance(exc, TokenLimitError):
            hints["warmup"] = "No EOS on warmup. Compare without previews and check the final token limit."
        print(json.dumps(dict(result="rejected", phase=phase[0], category=type(exc).__name__,
                              hint=hints[phase[0]])), file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in result.items() if k != "per_clip_ms"}, allow_nan=False))
    return 0 if result["within_requested_limits"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
