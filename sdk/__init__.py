"""Unified synchronous API. Importing the SDK does not load any model or runtime."""
from core.contract import ModelRef, Request, TaskRequest
from core.runtime import Runtime, Unsupported


def default_runtime():
    from importlib.util import find_spec
    if find_spec("models.whisper") is None:
        # A synthesis-only kit has no unbound Whisper worker. Its engines
        # register local adapters when their verified weights are opened.
        from kernels import Catalog
        return Runtime(Catalog())
    from models import RESERVED
    from models.whisper.adapter import WhisperAdapter
    from models.whisper.operators import catalog
    from .whisper import Backend

    runtime = Runtime(catalog()).register(WhisperAdapter(Backend()))
    for family, conditions in RESERVED.items():
        runtime.reserve(family, conditions)
    return runtime


class Client:
    """A registry is local to this client unless explicitly shared."""
    def __init__(self, runtime=None):
        self.runtime = runtime if runtime is not None else default_runtime()

    def describe(self):
        return self.runtime.describe()

    def plan(self, model, operation, payload, *, profile="auto", width=1):
        return self.runtime.plan(Request(model, operation, profile, width), payload)

    def run(self, model, operation, payload, *, profile="auto", width=1):
        return self.runtime.run(Request(model, operation, profile, width), payload)

    def plan_task(self, model, task, payload, *, mode="single", profile="auto", width=1):
        request = self.runtime.request_for(model, task, mode, profile=profile, width=width)
        return self.runtime.plan(request, payload)

    def run_task(self, model, task, payload, *, mode="single", profile="auto", width=1):
        request = self.runtime.request_for(model, task, mode, profile=profile, width=width)
        return self.runtime.run(request, payload)

    def online(self, model, payload, **opts):
        return self.run(model, "online", payload, **opts)

    def offline(self, model, payload, **opts):
        return self.run(model, "offline", payload, **opts)

    def transcribe(self, model, payload, **opts):
        return self.run(model, "transcribe", payload, **opts)


def open_whisper(*args, **kwargs):
    """Load a local export or a verified registration with the compatibility SDK."""
    from .whisper import runtime_path
    from pathlib import Path
    from importlib.util import find_spec
    app = runtime_path()
    spec = find_spec("faster_whisper")
    if spec is None or not spec.origin or Path(spec.origin).resolve() != app / "faster_whisper/__init__.py":
        raise Unsupported("the loaded faster_whisper belongs to another installation")
    from faster_whisper import WhisperModel
    return WhisperModel(*args, **kwargs)


def open_cosyvoice2(*args, **kwargs):
    """Open an independently verified, local CosyVoice 2 checkpoint."""
    from .cosyvoice2 import CosyVoice2
    return CosyVoice2(*args, **kwargs)


def open_tts_client(*args, **kwargs):
    """Connect to an HTTP speech service with the standard-library client."""
    from .tts_client import TTSClient
    return TTSClient(*args, **kwargs)


__all__ = ["open_cosyvoice2", "open_tts_client", "Client", "ModelRef", "Request", "TaskRequest", "Runtime", "Unsupported", "open_whisper"]
