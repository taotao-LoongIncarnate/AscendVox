"""Speech inference on Ascend. No framework, model, network or device at import."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import wave

from .registry import Endpoint, Provider, Registry, TaskCommand, Unavailable, _activate, _release, registry
from ._worker import Busy, Worker, outputs

__version__ = "0.1.0.dev2"
if _release() is not None:
    __version__ = _release()["version"]
__all__ = [
    "Busy", "Endpoint", "Execution", "Provider", "Registry", "Speech", "Transcript", "Unavailable", "Worker",
    "inspect_model", "list_models", "open_client", "open_cosyvoice2", "open_model", "open_tts_client",
    "open_nemo", "tune_nemo",
    "open_whisper", "prepare_model", "preview_text", "registry", "run", "stream", "synthesize", "TaskCommand",
    "transcribe", "translate", "worker",
]


@dataclass(frozen=True)
class Execution:
    """Observed owner and backend. A selected profile alone is not a speed measurement."""
    family: str
    model_id: str
    device: str
    precision: str
    profile: str
    reason: str
    calibration: str
    rejected: tuple[str, ...] = ()
    counts: dict[str, int] = field(default_factory=dict)
    # Keep per-stage hits, including eager tails under a graph profile.
    coverage: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Transcript:
    """Materialized output. Use open_whisper for lazy iterators and streaming."""
    text: str
    segments: tuple[Any, ...]
    info: Any
    execution: Execution


@dataclass(frozen=True)
class Speech:
    """Complete mono PCM16LE. Use open_cosyvoice2 to consume incremental chunks."""
    pcm: bytes = field(repr=False)
    sample_rate: int
    execution: Execution

    def __post_init__(self):
        if not self.pcm or len(self.pcm) % 2 or self.sample_rate <= 0:
            raise ValueError("expected nonempty mono PCM16 audio")

    @property
    def frames(self):
        return len(self.pcm) // 2

    def save(self, path):
        """Publish a complete WAV to a new file only."""
        _activate()
        from sdk._files import _new_file
        with _new_file(path) as output, wave.open(output, "wb") as wav:
            wav.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
            wav.writeframes(self.pcm)
        return Path(path)


def list_models():
    """List the installed families and their task/mode pairs without loading weights."""
    return registry().describe()


def inspect_model(family, source, **options):
    """Check local inputs. Each model reports exactly how far verification went."""
    return registry().inspect(family, source, **options)


def prepare_model(family, source, *, output=None, **options):
    """Identify a local input or build a verified model with an explicit destination.

    Whisper uses a content-addressed registry. CosyVoice 2 restores a
    derived export into a new directory and requires a pinned training base.
    """
    return registry().prepare(family, source, output=output, **options)


def open_model(family, source, *, task=None, mode="single", **options):
    """Open an independent resident model. The caller owns its lifetime."""
    return registry().open(family, source, task=task, mode=mode, **options)


def _nemo(family):
    available = {item["family"] for item in list_models()} & {"parakeet", "nemotron", "canary"}
    if not available or (family is not None and family not in available):
        raise Unavailable("install the selected NVIDIA speech provider")
    _activate()


def open_nemo(source, **options):
    """Open an installed NVIDIA speech family by inspected local checkpoint identity."""
    _nemo(options.get("family"))
    from sdk.nvidia_speech import open_engine
    return open_engine(source, **options)


def tune_nemo(source, audio, **options):
    """Measure local execution policies and bind the result to the active model and backend."""
    _nemo(options.get("family"))
    from sdk.nvidia_tuning import tune
    return tune(source, audio, **options)


def open_whisper(*args, **options):
    """Open the local faster-whisper compatibility session with its full options."""
    return registry().get("whisper").open(*args, **options)


def open_cosyvoice2(*args, **options):
    """Open the local synthesis engine with its full model-specific options."""
    return registry().get("cosyvoice2").open(*args, **options)


def open_client(family, *args, protocol="http", catalog=None, **options):
    """Connect to an existing service. The model provider owns its wire protocol and limits."""
    providers = registry() if catalog is None else catalog
    return providers.open_client(family, *args, protocol=protocol, **options)


def open_tts_client(*args, **options):
    """Use the standard-library HTTP client without starting the synthesis engine."""
    return registry().open_client("cosyvoice2", *args, **options)


def preview_text(text, *, family="cosyvoice2", text_language="auto", catalog=None):
    """Preview a family's standard reading without weights, audio or a network connection."""
    provider = (registry() if catalog is None else catalog).get(family)
    if provider.preview_text is None:
        raise Unavailable(f"{family} has no text reading preview")
    return provider.preview_text(text, text_language=text_language)


def _binding(family, task, mode, catalog, options, require=None):
    providers = registry() if catalog is None else catalog
    provider = providers.get(family, task=task, mode=mode)
    endpoint = provider.endpoint(task, mode, require=require)
    if options is not None and endpoint.validate:
        endpoint.validate(task=task, **options)
    return endpoint, open_model if catalog is None else providers.open


@contextmanager
def worker(family, source, *, task, execution_mode="single", capacity=1, require=None,
           model_options=None, catalog=None):
    """Reuse one model across requests. On exit stop admission and drain before release.

    Capacity controls simultaneous callers, never the model's physical batch
    width. Raise it only for owners which support concurrent requests.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    endpoint, opener = _binding(family, task, execution_mode, catalog, None, require)
    with opener(family, source, task=task, mode=execution_mode, **(model_options or {})) as owner:
        bound = Worker(owner, endpoint, task, capacity)
        try:
            yield bound
        finally:
            bound._finish()


def run(family, source, inputs, *, task, execution_mode="single", model_options=None, catalog=None, **options):
    """Open a verified owner and return the endpoint's complete single or batch result."""
    if execution_mode not in ("single", "batch"):
        raise ValueError("choose single or batch, use stream() for incremental output")
    endpoint, opener = _binding(family, task, execution_mode, catalog, options)
    with opener(family, source, task=task, mode=execution_mode, **(model_options or {})) as owner:
        return endpoint.call(owner, inputs, task=task, **options)


@contextmanager
def stream(family, source, inputs, *, task, require=None, model_options=None, catalog=None, **options):
    """Yield the selected model's iterator. Close it before the owner, including on disconnect.

    Set require to 'native', 'windowed', 'output' or 'duplex' to constrain
    the exact stream semantics. The model owns all states and emitted items.
    """
    endpoint, opener = _binding(family, task, "stream", catalog, options, require)
    with opener(family, source, task=task, mode="stream", **(model_options or {})) as owner:
        with outputs(endpoint.call, owner, inputs, task, options) as output:
            yield output


def transcribe(source, audio, *, family="whisper", device="auto", model_options=None, **decode):
    """Transcribe one recording. Preserve the Whisper task='translate' spelling."""
    task = decode.pop("task", "transcribe")
    if task == "translate":
        return translate(source, audio, family=family, device=device, model_options=model_options, **decode)
    if task != "transcribe":
        raise ValueError("unknown transcription task")
    return run(family, source, audio, task=task, model_options=dict(device=device, **(model_options or {})),
               **decode)


def translate(source, audio, *, target_language="en", family="whisper", device="auto", model_options=None,
              **decode):
    """Translate speech. 'language' denotes the source, 'target_language' the requested text language."""
    if not isinstance(target_language, str) or not target_language.strip():
        raise ValueError("give a target language")
    return run(family, source, audio, task="translate", target_language=target_language,
               model_options=dict(device=device, **(model_options or {})), **decode)


def synthesize(source, text, *, family="cosyvoice2", prompt_wav=None, prompt_text="", voice="", device="cpu",
               model_options=None, **synthesis):
    """Synthesize one utterance from an authorized reference or registered speaker."""
    task = "voice_conversion" if synthesis.get("mode") == "vc" else "synthesize"
    return run(family, source, text, task=task, voice=voice, prompt_wav=prompt_wav, prompt_text=prompt_text,
               model_options=dict(device=device, **(model_options or {})), **synthesis)
