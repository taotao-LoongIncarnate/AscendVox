"""Bridge the packaged SDK and the established Whisper tools."""
from dataclasses import asdict
from pathlib import Path
import subprocess
import sys

from .registry import APP, Endpoint, Provider, TaskCommand, Unavailable, _activate, _routes


def inspect(source, **options):
    _activate()
    from models.whisper.registry import probe, verify
    path = Path(source).expanduser()
    if (path / "model.json").is_file():
        if options.keys() - {"expected_id"}:
            raise ValueError("a registration includes its metadata, supply only expected_id")
        card, _ = verify(path, **options)
        return dict(family="whisper", check="verified_registration", model_id=card["model_id"],
                    weights=card["files"]["model.safetensors"], tensor_count=card["tensor_count"],
                    weights_verified=True, device_verified=False)
    if "expected_id" in options:
        raise ValueError("verify a registered ID against a registration or use prepare with --output")
    return {**probe(path, **options), "family": "whisper"}


def prepare(source, *, output=None, metadata_root=None, expected_id=None, weights_sha256=None,
            languages=None, ct2_tokenizer=None, expected_tokenizer_sha256=None):
    """Probe an export or register and recheck the exact canonical snapshot."""
    _activate()
    from models.whisper.registry import register, verify
    options = {key: value for key, value in dict(metadata_root=metadata_root, languages=languages,
               expected_id=expected_id, ct2_tokenizer=ct2_tokenizer,
               expected_tokenizer_sha256=expected_tokenizer_sha256).items() if value is not None}
    if output is None:
        if weights_sha256 is not None:
            raise ValueError("a full weight digest check requires prepare with --output")
        result = inspect(source, **options)
        return dict(result, status="inspected", validation=result["check"])
    if (Path(source).expanduser() / "model.json").is_file():
        raise ValueError("already registered, omit --output to verify the existing registration")
    result = register(source, output, expected=weights_sha256, **options)
    verify(Path(result["root"]), expected_id=result["model_id"])
    return dict(result, family="whisper", status="registered", validation="verified_registration",
                weights_verified=True, device_verified=False)


def prepare_arguments(parser):
    parser.add_argument("--output", type=Path, help="registry directory for canonical snapshots")
    parser.add_argument("--metadata-root", type=Path, help="paired metadata for a standalone weight file")
    parser.add_argument("--weights-sha256", help="trusted SHA-256 for one original weight file")
    parser.add_argument("--expected-id", help="require the exact canonical Whisper ID")
    parser.add_argument("--ct2-tokenizer", type=Path, help="external tokenizer for a compatible CT2 export")
    parser.add_argument("--expected-tokenizer-sha256", help="required digest of an external tokenizer")


def open_model(*args, **options):
    _activate()
    from sdk import open_whisper
    if options.pop("profile", "auto") not in ("auto", "eager"):
        raise Unavailable("the Whisper Python session uses eager, use the native CLI for direct or fast")
    return open_whisper(*args, **options)


def http_client(*args, **options):
    _activate()
    from sdk.ascend import TranscriptionClient
    return TranscriptionClient(*args, **options)


def orders_client(*, port, expected_id, timeout=600, language=None):
    _activate()
    from sdk.ascend import open_order_client
    return open_order_client(port=port, expected_id=expected_id, timeout=timeout, language=language)


def short_client(*args, expected_id, **options):
    _activate()
    from sdk.ascend import ShortSession
    if expected_id is None:
        raise ValueError("supply the trusted short service model ID")
    return ShortSession(*args, expected_id=expected_id, **options)


def command(argv):
    # Retain the original worker's argv, subprocess boundary and exit code.
    return subprocess.call([sys.executable, "-B", str(APP / "asr.py"), *argv])


def validate_language(*, task, target_language=None, **options):
    if task == "translate":
        if target_language != "en":
            raise Unavailable("Whisper speech translation only supports target_language='en'")
    elif target_language is not None:
        raise ValueError("choose translate to set a target language")


def recognize(model, audio, *, task, target_language=None, **decode):
    from . import Execution, Transcript
    if task == "translate" and not model.is_multilingual:
        raise Unavailable("translation requires a multilingual Whisper checkpoint")
    segments, info = model.transcribe(audio, task=task, **decode)
    rows = tuple(segments)
    calibration = model.calibration or {}
    execution = Execution(
        "whisper", model.model_id, str(model.device), model.compute_type, model._ctx.plan["engine"],
        model.device_reason, calibration.get("status", "none"),
        counts={key: calibration[key] for key in ("hits", "bypassed", "fallback_count") if key in calibration})
    return Transcript("".join(row.text for row in rows).strip(), rows, info, execution)


def stream(model, chunks, *, task, **options):
    return model.transcribe_stream(chunks, task=task, **options)


def arguments(parser, task):
    if task == "translate":
        parser.add_argument("--target-language", default="en")
    parser.add_argument("source", type=Path, help="local export or verified registration")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--expected-id")
    parser.add_argument("--metadata-root", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--language")
    parser.add_argument("--compute-type", choices=("float16", "float32"), default="float16")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--word-timestamps", action="store_true")


def run_cli(args, catalog):
    from . import transcribe, translate
    call = translate if args.action == "translate" else transcribe
    target = {"target_language": args.target_language} if args.action == "translate" else {}
    result = call(args.source, str(args.audio), family=args.family, device=args.device, catalog=catalog,
                  model_options=dict(registry=args.registry, metadata_root=args.metadata_root,
                                     expected_id=args.expected_id, compute_type=args.compute_type),
                  language=args.language, beam_size=args.beam_size, word_timestamps=args.word_timestamps,
                  **target)
    return dict(text=result.text, language=result.info.language, duration=result.info.duration, **target,
                segments=[asdict(row) for row in result.segments], execution=asdict(result.execution))


PROVIDER = Provider("whisper", _routes("whisper"), (
    ("numpy", "numpy"), ("torch", "torch"), ("transformers", "transformers"),
    ("safetensors", "safetensors"), ("tokenizers", "tokenizers"), ("av", "av"),
    ("scipy", "scipy"), ("opencc", "opencc-python-reimplemented"),
), open_model, inspect, command, prepare=prepare, prepare_arguments=prepare_arguments, endpoints={
    ("transcribe", "single"): Endpoint(recognize, validate=validate_language),
    ("translate", "single"): Endpoint(recognize, validate=validate_language),
    ("transcribe", "stream"): Endpoint(stream, "windowed"),
}, workflows={"serve": "online", "batch": "offline"},
    clients={"http": http_client, "short": short_client, "orders": orders_client},
    commands={task: TaskCommand(arguments, run_cli) for task in ("transcribe", "translate")})
