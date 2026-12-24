"""VAD helpers using the application's local acoustic activity detector."""
from speech814 import VadOptions, segments
from .audio import pcm16

def get_speech_timestamps(audio, vad_options=None, sampling_rate=16000, **kwargs):
    if sampling_rate != 16000 or (vad_options and kwargs):
        raise ValueError("use 16 kHz input and one set of VAD options")
    return [{"start":a,"end":b} for a,b in segments(pcm16(audio),True,vad_options or kwargs)]
