"""Local acoustic detector by default, or an explicitly pinned Silero v6 model."""
from audio.vad import (VadOptions, SileroVadOptions, _options, segments, collect_chunks,
                       SpeechTimestampsMap)
from .audio import pcm16, decode_audio

def get_speech_timestamps(audio, vad_options=None, sampling_rate=16000, **kwargs):
    if sampling_rate != 16000 or (vad_options is not None and kwargs):
        raise ValueError("use 16 kHz input and one set of VAD options")
    opts, _, _ = _options(vad_options or kwargs)
    if isinstance(opts, SileroVadOptions):
        from audio.silero import detect
        spans = detect(decode_audio(audio), opts)
    else:
        spans = segments(pcm16(audio), True, opts)
    return [{"start":a,"end":b} for a,b in spans]
