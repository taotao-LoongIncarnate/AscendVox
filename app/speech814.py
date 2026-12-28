"""Backward-compatible VAD and word alignment imports."""
import av_paths
from audio.vad import VadOptions, segments
from models.whisper.alignment import align, on_timeline

__all__ = ["VadOptions", "segments", "align", "on_timeline"]
