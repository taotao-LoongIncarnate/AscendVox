"""Private worker. Run only in a fresh -I subprocess using the chosen interpreter."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from importlib.metadata import distribution, version
from pathlib import Path
import math
import platform
import re
import sys
from time import monotonic_ns, process_time_ns, sleep

ROOT = Path(__file__).resolve().parents[2]
app = None
if __name__ == "__main__":
    app = Path(sys.argv[5]) if sys.argv[5] else None
    # Also honor --app for the pre-import bookkeeping layer of the original
    # backend. The compatibility path is removed before importing its SDK.
    layout = app or (Path(sys.argv[6]) if len(sys.argv) > 6 else ROOT / "app")
    packages = layout if (layout / "core").is_dir() else layout.parent
    sys.path[:0] = [str(ROOT / "tools"), str(packages)]

from whisper_eval.plan import check_ct, digest, emit, identity, inputs, load, read_clip, read_plan, require, source
from whisper_eval.placement import cuda_inventory, validate
from whisper_eval import language, long_form, sdk_greedy
from whisper_eval.plan import sdk_budget
from models.whisper.shape import canonical

if __name__ == "__main__" and app is None:
    # A staged distribution stores its bookkeeping packages alongside the
    # AscendVox compatibility module. Remove that directory before importing FW.
    sys.path.remove(str(packages))


def ct_stamps(model_dir, plan):
    names = sorted(plan["conversion"]["converted"])
    require(names == sorted(x.name for x in (model_dir / "model").iterdir()), "changed CT2 directory")
    return [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            for s in ((model_dir / "model" / name).lstat() for name in names)]


def load_backend(plan, request, model_dir, output, app):
    """Bind to the requested provider. A local conversion always includes its own tokenizer."""
    import numpy

    provider = request["provider"]
    origin = plan["origin"]
    device = request["device"]
    compute = request["compute_type"]
    kwargs = dict(device=device, device_index=0, compute_type=compute, local_files_only=True,
                  cpu_threads=request["cpu_threads"], num_workers=request["workers"])
    evidence = dict(provider=provider, model_id=origin["model_id"], weights_sha256=origin["files"]["model.safetensors"],
                    device=device, compute_type=compute, python=platform.python_version(),
                    machine=platform.machine(), numpy=numpy.__version__)
    automatic = "language_detection" in plan
    languages = set(origin["prompts"]) if automatic else {row["language"] for row in plan["clips"]}
    if provider == "ascendvox":
        # Import the checkout's compatibility module only in this branch.
        sys.path.insert(0, str(app))
        import faster_whisper as fw

        require(Path(fw.__file__).resolve() == app / "faster_whisper/__init__.py" and
                fw.__version__ == "0+ascendvox", "loaded a different faster_whisper module")
        if device == "npu" and compute == "float32":
            # Only this isolated worker owns these process-global settings.
            import torch
            import torch_npu
            for op in (torch.npu.matmul,torch.npu.conv):
                op.allow_hf32=False
                require(op.allow_hf32 is False, "could not disable HF32 in the diagnostic worker")
        if "npu_layout" in request:
            kwargs["npu_layout"] = request["npu_layout"]
        model = fw.WhisperModel(str(model_dir), **kwargs, expected_id=origin["model_id"], run_dir=output / "binding")
        ctx = model._ctx
        if "npu_layout" in request:
            evidence["npu_layout"] = ctx.plan["sdk_npu_layout"]["layout"]
        require(source(ctx.card) == origin and model.model_id == ctx.loaded["model_id"] == origin["model_id"]
                and ctx.plan["engine"] == "eager" and model.device == ctx.loaded["device"] == device
                and ctx.loaded["dtype"] == compute and not model.calibration,
                "unconfirmed AscendVox owner, route, calibration or device")
        evidence.update(route="WhisperModel.eager", runtime=ctx.runtime, loaded=ctx.loaded,
                        host=model._owner.host, graph_key=ctx.plan["graph_key"],
                        arithmetic=ctx.plan.get("cpu_reference", ctx.plan.get("npu_reference","fp16")))
        if "cpu_fp32" in plan:
            from whisper_eval.precision import check_loaded
            evidence["expanded"] = check_loaded(plan["cpu_fp32"], model)
    else:
        import ctranslate2
        import faster_whisper as fw
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import get_suppressed_tokens
        from whisper_eval.probe import feature_digest

        pkg = distribution("faster-whisper")
        require(provider == "faster-whisper" and fw.__version__ == pkg.version and
                Path(fw.__file__).resolve() == pkg.locate_file("faster_whisper/__init__.py").resolve()
                and not Path(fw.__file__).resolve().is_relative_to(ROOT / "app"),
                "upstream faster-whisper distribution shadowed")
        require(plan["conversion"], "freeze with --converted for upstream comparison")
        check_ct(model_dir, origin, plan["conversion"])
        if device == "cuda":
            evidence["cuda"] = cuda_inventory(ctranslate2)
        model = fw.WhisperModel(str(model_dir / "model"), **kwargs)
        engine = model.model
        require(engine.model_is_loaded and engine.device == device and engine.device_index == [0]
                and engine.compute_type == compute and engine.num_workers == kwargs["num_workers"]
                and engine.n_mels == model.feature_extractor.mel_filters.shape[0] == origin["mels"],
                "wrong CT2 placement, compute type, concurrency or features")
        features = model.feature_extractor
        require((features.sampling_rate, features.hop_length, features.n_fft, features.nb_max_frames)
                == (16000, 160, 400, 3000), "CT2 front end differs from registered preprocessing")
        require(languages.issubset(model.supported_languages),
                "unsupported language code in unmodified faster-whisper, remapping is not allowed")
        for lang in languages:
            tokenizer = Tokenizer(model.hf_tokenizer, engine.is_multilingual, task="transcribe", language=lang)
            prompt = model.get_prompt(tokenizer, [], without_timestamps=True)
            require(tokenizer.language_code == lang and prompt == origin["prompts"][lang]
                    and sorted(get_suppressed_tokens(tokenizer, origin["suppress"][:])) == origin["suppress"]
                    and tokenizer.eot == origin["eos"], "upstream prompt or suppression mismatch")
        evidence.update(route="WhisperModel.ctranslate2", devices=engine.device_index, workers=engine.num_workers,
                        runtime={k: version(k) for k in ("faster-whisper", "ctranslate2", "tokenizers", "av")},
                        conversion_sha256=identity(plan["conversion"]), arithmetic=engine.compute_type,
                        feature_sha256=feature_digest(pkg))
    require(languages.issubset(model.supported_languages), "unsupported language hint")
    if "text_verification" in plan:
        require(evidence["runtime"]["tokenizers"] == plan["text_verification"]["version"],
                "text verification requires the pinned tokenizers release")
    if automatic:
        source_model = model if provider == "ascendvox" else model.model
        evidence["language_support"] = dict(advertised=sorted(model.supported_languages),
                                             multilingual=source_model.is_multilingual, mode="auto")
        language.capabilities(plan, evidence)
    validate(evidence)
    evidence["feature_padding"] = "faster_whisper" if provider == "faster-whisper" else plan.get("ascend_padding", "waveform")
    evidence["module_sha256"] = digest(Path(sys.modules[fw.WhisperModel.__module__].__file__))
    return model, evidence


class Inference:
    def __init__(self, model, plan, provider, runtime=None):
        self.model, self.plan, self.provider = model, plan, provider
        self.api_tokens, self.cap = sdk_budget(plan, provider, runtime or {})
        self.padding = None
        if provider == "ascendvox":
            import inspect
            if "feature_padding" in inspect.signature(model.transcribe).parameters:
                self.padding = plan.get("ascend_padding", "waveform")
            else:
                require(plan.get("ascend_padding", "waveform") == "waveform",
                        "this AscendVox SDK does not implement the requested feature policy")
        self.denied = set(plan["origin"]["suppress"]) | {plan["origin"]["eos"]}

    def __call__(self, pcm, lang, *, on_segment=None):
        import numpy as np
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        options = dict(self.plan["decoding"])
        options["max_new_tokens"] = self.api_tokens
        # Upstream appends control tokens to its argument in place.
        options["suppress_tokens"] = options["suppress_tokens"][:]
        if self.padding is not None:
            options["feature_padding"] = self.padding
        auto = self.plan.get("language_detection")
        if auto:
            options.update(language_detection_segments=auto["segments"],
                           language_detection_threshold=auto["threshold"])
        segments, info = self.model.transcribe(samples, language=None if auto else lang, **options)
        # Detection and decoding are separate observations. Keep a valid detection
        # even if the lazy iterator later raises or returns an empty transcript.
        prediction = None
        if auto:
            try:
                prediction = dict(code=info.language, probability=info.language_probability,
                                  rank=info.all_language_probs)
                language.verify(prediction, self.plan["origin"]["prompts"])
            except (AttributeError, TypeError, ValueError):
                # Consume the iterator even when the ranking is unusable.
                list(segments)
                return dict(error="invalid_language")
        try:
            values = list(map(on_segment, segments)) if on_segment is not None else list(segments)
            if "long_form" in self.plan:
                result = long_form.collect(values, len(samples), self.provider, self.cap,
                                           self.plan["origin"]["vocab"], self.denied)
            else:
                result = self.transcript(values)
        except Exception as exc:
            if not auto:
                raise
            result = dict(error=error_name(exc))
        if (not auto and info.language != lang) or not math.isfinite(info.duration) or abs(
                info.duration - len(samples) / 16000) > 1 / 16000:
            return dict(error="input_binding")
        if auto:
            result["prediction"] = prediction
        return result

    def transcript(self, values):
        if not values or not any(s.text.strip() for s in values):
            return dict(error="empty")
        if len(values) != 1:
            return dict(error="unexpected_segmentation")
        seg = values[0]
        tokens = list(seg.tokens)
        if not tokens or not all(type(t) is int and 0 <= t < self.plan["origin"]["vocab"]
                                 and t not in self.denied for t in tokens):
            return dict(error="invalid_tokens")
        if len(tokens) >= self.cap:
            return dict(error="possible_truncation")
        return dict(error=None, text=seg.text, tokens=tokens)


def drain(engine):
    """A synchronous CT2 result can be visible just before the worker retires."""
    start = monotonic_ns()
    while engine.num_active_batches or engine.num_queued_batches:
        require(monotonic_ns() - start < 5_000_000_000, "CT2 did not drain")
        sleep(.001)
    return monotonic_ns() - start


def error_name(exc):
    """Allowlist actionable decoding failures. Never serialize arbitrary exception messages."""
    if isinstance(exc, RuntimeError):
        if re.fullmatch(r"decoder row [0-9]+ reached the token limit before EOS( at every temperature)?", str(exc)):
            return "no_eos"
        if str(exc) == "nonempty segment produced no text":
            return "empty"
    return type(exc).__name__


def offline(plan, manifest, output, workers, infer, engine=None, *, beam=None):
    """Bounded audio memory. Read, validate and deliver in order, including errors."""
    def task(pair):
        start = monotonic_ns()
        i, item = pair
        expected = plan["clips"][i]
        observed = api_ns = None
        if beam is not None:
            width = plan["decoding"]["beam_size"]
            prior = sdk_greedy.beam_counts(beam, width)
        clock = {} if "segment_times" in plan else None
        if clock is not None:
            clock.update(api_offset_ns=None, segment_ns=[])

            def observe(segment):
                clock["segment_ns"].append(monotonic_ns() - start)
                return segment
        try:
            row, pcm = read_clip(item, continuous="long_form" in plan)
            observed = identity(row)
            if row != expected:
                result = dict(error="changed_input")
            else:
                language_hint = None if "language_detection" in plan else row["language"]
                before = monotonic_ns()
                if clock is None:
                    result = infer(pcm, language_hint)
                    api_ns = monotonic_ns() - before
                else:
                    clock["api_offset_ns"] = before - start
                    try:
                        result = infer(pcm, language_hint, on_segment=observe)
                    finally:
                        # Even failed lazy iterators can have delivered early segments.
                        api_ns = monotonic_ns() - before
        except Exception as exc:
            result = dict(error=error_name(exc))
        if beam is not None:
            after = sdk_greedy.beam_counts(beam, width)
            result["beam_work"] = {k: v-prior[k] for k, v in after.items()}
        if clock is not None:
            result.update(clock)
        return dict(index=i, input_sha256=observed, elapsed_ns=monotonic_ns() - start, api_ns=api_ns, **result)

    orders = []
    with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for j in range(plan["workload"]["orders"]):
            begin, cpu = monotonic_ns(), process_time_ns()
            path = output / f"order-{j:03}.jsonl"
            items = list(inputs(manifest))
            require(len(items) == len(plan["clips"]), "manifest count changed")
            failures = 0
            with path.open("xb") as stream:
                results = (pool.map if pool else map)(task, enumerate(items))
                for row in results:
                    failures += int(row["error"] is not None)
                    stream.write(canonical(row) + b"\n")
                    stream.flush()  # Keep independently completed rows even if the worker is later interrupted.
            retirement = drain(engine) if engine is not None else 0
            orders.append(dict(begin_ns=begin, finish_ns=monotonic_ns(), failed=failures,
                               process_cpu_ns=process_time_ns()-cpu, retirement_ns=retirement))
    for j, row in enumerate(orders):
        row["sha256"] = digest(output / f"order-{j:03}.jsonl")
    return orders


def main():
    started = monotonic_ns()
    require(__debug__ and sys.flags.isolated, "run under isolated Python with assertions enabled")
    model_dir, manifest, plan_dir, output = map(Path, sys.argv[1:5])
    request = load(output / "request.json")
    plan = read_plan(plan_dir)
    from whisper_eval.run import check_request
    check_request(request, plan)
    upstream = request["provider"] == "faster-whisper"
    stamps = ct_stamps(model_dir, plan) if upstream else None
    model, evidence = load_backend(plan, request, model_dir, output, app)
    try:
        infer = Inference(model, plan, request["provider"], evidence["runtime"])
        if "generation_budget" in plan:
            evidence["generation_budget"] = dict(max_new_tokens=infer.api_tokens, steps=infer.cap)
        if plan["workload"]["kind"] == "online":
            from whisper_eval.online import serve
            stats = serve(infer, request, output)
        else:
            kind = sdk_greedy.key(request)
            scope = (model.accelerate_greedy(**request[kind]) if kind == "greedy" else
                     model.accelerate_beam(**request[kind]) if kind == "beam" else nullcontext())
            with scope as measured:
                stats = {"ready_ns": monotonic_ns()}
                stats["orders"] = offline(plan, manifest, output, request["workers"], infer,
                                          model.model if upstream else None,
                                          beam=measured if kind == "beam" else None)
            if kind:
                evidence[kind] = sdk_greedy.receipt(measured, request, plan["origin"])
        if request["provider"] == "ascendvox":
            model._ctx.same(model._ctx.snap)
        else:
            require(stamps == ct_stamps(model_dir, plan), "converted model changed during measurement")
            stats["retirement_ns"] = drain(model.model)
    finally:
        if request["provider"] == "ascendvox":
            model.close()
    emit(output / "completed.json", dict(started_ns=started, stopped_ns=monotonic_ns(), evidence=evidence,
                                          request_sha256=identity(request), **stats))


if __name__ == "__main__":
    main()
