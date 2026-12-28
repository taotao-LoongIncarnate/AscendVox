"""Keep TTS inspection, reference handling, tuning and synthesis model-local."""
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys

from .registry import Endpoint, Provider, ROOT, TaskCommand, _activate, _routes


def inspect(source, *, analyze=False, expected_id=None, **options):
    _activate()
    from models.cosyvoice2.inventory import inspect_model
    inv = inspect_model(source, **options)
    if expected_id is not None and inv.model_id != expected_id:
        raise ValueError("CosyVoice 2 model identity mismatch")
    result = inv.summary()
    result.update(check="file_integrity", weights_verified=True, device_verified=False)
    if analyze:
        from models.cosyvoice2.weights import analyze_weights
        result["components"] = analyze_weights(inv)
        result["check"] = "tensor_analysis"
    return result


def prepare(source, *, output=None, **options):
    """Keep all format detection, source pins and reload checks in the native importer."""
    _activate()
    from tools.cv2_prepare import prepare as restore
    report = restore(source, output=output, **options)
    verified = report["validation"] in ("inventory", "components_reloaded")
    return dict(report, family="cosyvoice2", weights_verified=verified, device_verified=False)


def prepare_arguments(parser):
    parser.add_argument("--output", type=Path, help="new directory for the restored model")
    parser.add_argument("--model-dir", type=Path, help="complete training base for a derived export")
    parser.add_argument("--base-id", help="expected ID for the training base")
    parser.add_argument("--input-id", help="require a previously inspected input identity")
    parser.add_argument("--component", choices=("llm", "flow", "hift", "hifigan"),
                        help="role of a single native checkpoint")
    parser.add_argument("--analyze", action="store_true", help="reload components of a complete model on CPU")
    parser.add_argument("--weights-sha256", help="trusted digest of a compatible custom MLX export")
    parser.add_argument("--gguf-base-bias", action="store_true",
                        help="explicitly inherit the pinned base bias for a supported partial export")


def open_model(*args, **options):
    _activate()
    from sdk import open_cosyvoice2
    return open_cosyvoice2(*args, **options)


def http_client(*args, **options):
    _activate()
    from sdk import open_tts_client
    return open_tts_client(*args, **options)


def preview(text, *, text_language):
    _activate()
    from models.cosyvoice2.reading import preview_text
    return preview_text(text, text_language=text_language)


def arguments(parser, task):
    _activate()
    from models.cosyvoice2.reading import TEXT_LANGUAGES
    parser.add_argument("source", type=Path, help="local CosyVoice 2 checkpoint")
    parser.add_argument("--text", required=True)
    parser.add_argument("--text-language", choices=TEXT_LANGUAGES, default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--profile", choices=("auto", "eager", "fused", "graph"), default="auto")
    parser.add_argument("--expected-id")
    parser.add_argument("--seed", type=int)
    ref = parser.add_mutually_exclusive_group(required=True)
    ref.add_argument("--prompt-wav", type=Path, help="authorized reference recording")
    ref.add_argument("--voice", help="speaker trained into the checkpoint")
    parser.add_argument("--prompt-text", help="exact transcript of the reference recording")


def run_cli(args, catalog):
    from . import synthesize
    if bool(args.prompt_wav) != bool(args.prompt_text and args.prompt_text.strip()):
        raise ValueError("give --prompt-text with --prompt-wav, or --voice for a trained speaker")
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("use a new output path")
    result = synthesize(args.source, args.text, family=args.family, catalog=catalog,
                        prompt_wav=args.prompt_wav, prompt_text=args.prompt_text or "",
                        voice=args.voice or "", seed=args.seed, mode="sft" if args.voice else "zero_shot",
                        text_language=args.text_language, device=args.device,
                        model_options=dict(profile=args.profile, expected_id=args.expected_id))
    result.save(args.output)
    return dict(output=str(args.output), sample_rate=result.sample_rate, frames=result.frames,
                execution=asdict(result.execution))


def command(argv):
    _activate()
    if argv and argv[0] in ("fetch", "verify"):
        script = ROOT / "tools" / "cv2_fetch.py"
        return subprocess.call([sys.executable, "-I", "-B", "-S", str(script), *argv])
    if argv and argv[0] in ("prepare", "import", "convert", "dequant", "gguf", "mlx", "tune",
                           "optimize", "calibrate", "voices"):
        script = ROOT / "tools" / ("cv2_" + argv[0] + ".py")
        return subprocess.call([sys.executable, "-B", str(script), *argv[1:]])
    if argv in (["-h"], ["--help"]):
        print("Weight tools: fetch, verify, prepare, import, convert, dequant, gguf, mlx")
        print("Voice and performance tools: voices, calibrate, tune, optimize")
    from sdk.cosyvoice2 import main
    return main(argv)


def chunks(model, text, *, task, voice="", **options):
    if (task == "voice_conversion") != (options.get("mode") == "vc"):
        raise ValueError("voice_conversion requires mode='vc' and a matching route")
    return model.synthesize(text, voice=voice, **options)


def stream(model, text, *, task, **options):
    if "stream" in options:
        raise ValueError("streaming is already selected")
    return chunks(model, text, task=task, stream=True, **options)


def render(model, text, *, task, **options):
    from . import Execution, Speech
    with closing(chunks(model, text, task=task, **options)) as packets:
        pcm = b"".join(packets)
    coverage = model.execution_counts()
    counts = {key: sum(values.values()) for key, values in coverage.items()}
    execution = Execution(
        "cosyvoice2", model.ref.model_id, model.ref.device, model.ref.precision,
        model.model.profile, model.model.reason, "w8a8" if model.model.w8a8 else "none",
        model.plan.rejected, counts, coverage)
    return Speech(pcm, model.sample_rate, execution)


PROVIDER = Provider("cosyvoice2", _routes("cosyvoice2"), (
    ("torch", "torch"), ("torchaudio", "torchaudio"), ("numpy", "numpy"), ("yaml", "PyYAML"),
    ("safetensors", "safetensors"), ("tokenizers", "tokenizers"),
    ("onnxruntime", "onnxruntime"), ("soundfile", "soundfile"),
    ("inflect", "inflect"),
), open_model, inspect, command, prepare=prepare, prepare_arguments=prepare_arguments, endpoints={
    (task, mode): endpoint
    for task in ("synthesize", "voice_conversion")
    for mode, endpoint in (("single", Endpoint(render)), ("stream", Endpoint(stream, "output")))
}, workflows={"serve": "serve", "batch": "batch"}, clients={"http": http_client},
    commands={"synthesize": TaskCommand(arguments, run_cli)}, preview_text=preview)
