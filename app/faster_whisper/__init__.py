"""Ascend compatibility interface. Install in an isolated environment."""
from .audio import decode_audio
from .transcribe import WhisperModel, Word, Segment, TranscriptionInfo, TranscriptionOptions, VadOptions
from .transcribe import BatchedInferencePipeline
__all__ = ["WhisperModel","BatchedInferencePipeline","Word","Segment","TranscriptionInfo","TranscriptionOptions","VadOptions","decode_audio"]
__version__ = "0+ascendvox"
