"""Ascend compatibility interface. Install in an isolated environment."""
from .audio import decode_audio, iter_audio
from .utils import available_models, download_model, format_timestamp
from .transcribe import (
    BatchedInferencePipeline, Segment, StreamUpdate, TranscriptionInfo, TranscriptionOptions,
    VadOptions, WhisperModel, WhisperStream, Word,
)

__all__ = [
    "WhisperModel", "BatchedInferencePipeline", "Word", "Segment", "TranscriptionInfo",
    "TranscriptionOptions", "VadOptions", "decode_audio", "WhisperStream", "StreamUpdate", "iter_audio",
    "available_models", "download_model", "format_timestamp", "__version__",
]
__version__ = "0+ascendvox"
