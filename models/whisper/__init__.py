"""Whisper model family and the fixed geometry of the specialized Ascend kernels."""
from types import MappingProxyType

ROUTES = MappingProxyType({
    ("transcribe", "single"): "transcribe",
    ("translate", "single"): "transcribe",
    ("transcribe", "batch"): "offline",
    ("transcribe", "stream"): "online",
})
