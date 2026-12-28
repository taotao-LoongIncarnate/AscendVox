"""CosyVoice 2 inference. No model or framework is loaded at import time."""
from types import MappingProxyType

FAMILY = "cosyvoice2"
ROUTES = MappingProxyType({
    (task, mode): operation
    for task in ("synthesize", "voice_conversion")
    for mode, operation in (("single", "offline"), ("stream", "online"))
})


class SpeechTokenLimit(RuntimeError):
    """A complete-text decoder exhausted its token budget without an end marker."""
