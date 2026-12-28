"""Common faster-whisper utilities exposed by the local Ascend distribution."""
import logging

import av_paths
from audio.subtitles import format_timestamp, iter_subtitles, render_subtitles
from models.whisper.sources import available_models, download_model


def get_logger():
    return logging.getLogger("faster_whisper")


def get_end(segments):
    """Prefer the last aligned word, with a segment boundary if no words exist."""
    def get(obj,key):
        return obj.get(key) if isinstance(obj,dict) else getattr(obj,key,None)
    for segment in reversed(segments):
        words=get(segment,"words")
        if words:
            return get(words[-1],"end")
    if segments:
        return get(segments[-1],"end")


__all__=["available_models","download_model","get_logger","get_end","format_timestamp",
         "iter_subtitles","render_subtitles"]
