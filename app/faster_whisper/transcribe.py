"""Compatibility signatures for the Python SDK. Decoding belongs to the adapter."""
from __future__ import annotations
from functools import wraps
from inspect import Parameter, signature
import os
import numpy as np
import av_paths
from audio.decode import iter_audio
from models.whisper.alignment import merge_punctuations
from models.whisper.encoded import forward_batch, generate_batch, generate_one, generate_segments
from models.whisper.streaming import WhisperStream, StreamUpdate
from models.whisper.shape import require
from models.whisper.tokenizer import Tokenizer, get_suppressed_tokens
from models.whisper.transcription import (
    WhisperDecoder, Word, Segment, TranscriptionInfo, TranscriptionOptions, VadOptions, get_compression_ratio,
)


# Preserve the older AscendVox fourth positional integer for beam width.
# Normal calls follow the upstream order, including its optional bool there.
def _timestamp_options(method):
    params = signature(method)
    legacy_beam = params.parameters["batch_size"].kind == Parameter.KEYWORD_ONLY

    @wraps(method)
    def call(self, *args, **kwargs):
        if legacy_beam and len(args) == 4 and type(args[3]) is int:
            if "beam_size" in kwargs:
                raise TypeError("multiple values for argument 'beam_size'")
            kwargs["beam_size"], args = args[3], args[:3]
        explicit = params.bind(self, *args, **kwargs).arguments
        # Existing callers that omit both controls keep whole-window timing.
        # Explicit upstream requests select the timestamp decoder directly.
        if ("timestamp_mode" not in explicit and
                (explicit.get("without_timestamps") is False or
                 explicit.get("max_initial_timestamp", 1.) != 1.)):
            kwargs["timestamp_mode"] = "tokens"
        if kwargs.get("timestamp_mode") == "tokens" and "without_timestamps" not in explicit:
            kwargs["without_timestamps"] = False
        return method(self, *args, **kwargs)
    return call


class WhisperModel(WhisperDecoder):
    """One local eager model. Use a fresh owner when changing checkpoints."""
    def fit_language_pair(self, pair, recordings, output, *, feature_padding="waveform", closed_set=False):
        """Learn pair labels or explicitly fit a closed-set prompt router. Return the profile SHA256."""
        from models.whisper.language_pair import fit
        with self._gate:
            self._check()
            return fit(self, pair, recordings, output, feature_padding, closed_set=closed_set)

    def language_pair(self, profile, *, sha256, closed_set=False):
        """Load a label resolver. A closed-set prompt router requires closed_set=True again."""
        from models.whisper.language_pair import load_pair
        with self._gate:
            self._check()
            return load_pair(self, profile, sha256, closed_set=closed_set)

    def accelerate_greedy(self, *, mode="auto", max_slots=4, check_every=4, strict=False,
                          short_profile=None, short_profile_sha256=None):
        """Scope fixed greedy steps. Explicit short-graph compresses 1-4 s, single-language utterances."""
        from models.whisper.scored_decoder import acceleration
        if mode == "short-graph":
            from functools import partial
            from models.whisper.sdk_short import ShortSession
            factory = partial(ShortSession, profile=short_profile, pin=short_profile_sha256)
            return acceleration(self, mode, max_slots, check_every, strict, factory=factory)
        require(short_profile is None and short_profile_sha256 is None, "short profiles require short-graph")
        return acceleration(self, mode, max_slots, check_every, strict)

    def accelerate_beam(self, *, mode="auto", max_slots=2, strict=False):
        """Opt into fixed-address search for independent FP16 Whisper segments."""
        from models.whisper.beam_decoder import beam_acceleration
        return beam_acceleration(self, mode, max_slots, strict)

    def generate_with_fallback(self, encoder_output, prompt, tokenizer, options):
        """Decode one detached state and return the complete winner and quality scores."""
        return generate_one(self, encoder_output, prompt, tokenizer, options)

    def generate_segments(self, features, tokenizer, options, log_progress, encoder_output=None):
        """Iterate segments from full features with their final guard frame."""
        return generate_segments(self, features, tokenizer, options, log_progress, encoder_output)

    @_timestamp_options
    def transcribe(self, audio, language=None, task="transcribe", log_progress=False,
                   beam_size=5, best_of=5, patience=1., length_penalty=1., repetition_penalty=1.,
                   no_repeat_ngram_size=0, temperature=0., compression_ratio_threshold=2.4,
                   log_prob_threshold=-1., no_speech_threshold=None, condition_on_previous_text=True,
                   prompt_reset_on_temperature=.5, initial_prompt=None, prefix=None, suppress_blank=True,
                   suppress_tokens=(-1,), without_timestamps=False, max_initial_timestamp=1.,
                   word_timestamps=False, prepend_punctuations="\"'“¿([{-",
                   append_punctuations="\"'.。,，!！?？:：”)]}、", multilingual=False,
                   vad_filter=False, vad_parameters=None, max_new_tokens=None, chunk_length=None,
                   clip_timestamps="0", hallucination_silence_threshold=None, hotwords=None,
                   language_detection_threshold=.5, language_detection_segments=1, *, batch_size=1,
                   timestamp_mode="window", repeat_initial_prompt=False, feature_padding="waveform",
                   retry_no_repeat_ngram_size=0):
        """Transcribe local audio. Iterate the result to run generation.

        clip_timestamps uses seconds. Explicit without_timestamps=False or
        timestamp_mode="tokens" enables constrained timestamp pairs. Omitting
        both keeps the historical whole-window route. With word_timestamps,
        timestamp_mode="alignment" uses the raw word path on the same
        encoder state. It does not itself request another decode.
        """
        # Keep all public options visible to the SDK without duplicating defaults.
        options = dict(locals())
        del options["self"], options["audio"]
        from sdk.whisper import transcribe
        return transcribe(self, audio, options)

    def stream(self, **options):
        """Start an independent stream. Feed new audio only and flush at EOF."""
        return WhisperStream(self, **options)

    def transcribe_stream(self, chunks, **options):
        """Yield committed segments from a local file or an iterable of PCM chunks.

        A bytes object denotes mono PCM16LE at 16 kHz. Pass a binary file or
        path for a WAV/container. Use stream() to receive provisional output.
        """
        require(options.get("preview_interval") is None, "use stream() for preview output")
        use_file = isinstance(chunks, (str, os.PathLike, np.ndarray)) or hasattr(chunks, "read")
        if use_file:
            chunks = iter_audio(chunks)
        elif isinstance(chunks, (bytes, bytearray, memoryview)):
            chunks = (chunks,)
        with self.stream(**options) as stream:
            try:
                for chunk in chunks:
                    yield from stream._committed(chunk)
                yield from stream.flush().committed
            finally:
                if use_file:
                    chunks.close()


class BatchedInferencePipeline:
    """Batch encoder windows and independent decoder paths within a model owner."""
    def __init__(self, model: WhisperModel):
        require(isinstance(model, WhisperModel), "pass a local WhisperModel instance")
        self.model = model
        self.last_speech_timestamp = 0.

    def generate_segment_batched(self, features, tokenizer, options):
        """Generate independent padded Mel rows using the first requested temperature."""
        return generate_batch(self.model, features, tokenizer, options)

    def forward(self, features, tokenizer, chunks_metadata, options):
        """Render one list of segment dictionaries per offset and duration."""
        return forward_batch(self, features, tokenizer, chunks_metadata, options)

    @_timestamp_options
    def transcribe(self, audio, language=None, task="transcribe", log_progress=False,
                   beam_size=5, best_of=5, patience=1., length_penalty=1., repetition_penalty=1.,
                   no_repeat_ngram_size=0, temperature=0., compression_ratio_threshold=2.4,
                   log_prob_threshold=-1., no_speech_threshold=None, condition_on_previous_text=False,
                   prompt_reset_on_temperature=.5, initial_prompt=None, prefix=None, suppress_blank=True,
                   suppress_tokens=(-1,), without_timestamps=True, max_initial_timestamp=1.,
                   word_timestamps=False, prepend_punctuations="\"'“¿([{-",
                   append_punctuations="\"'.。,，!！?？:：”)]}、", multilingual=False,
                   vad_filter=True, vad_parameters=None, max_new_tokens=None, chunk_length=None,
                   clip_timestamps=None, hallucination_silence_threshold=None, batch_size=8, hotwords=None,
                   language_detection_threshold=.5, language_detection_segments=1, *,
                   timestamp_mode="window", repeat_initial_prompt=None, feature_padding="waveform",
                   retry_no_repeat_ngram_size=0):
        """Group independent windows. A supplied VAD dict keeps its own defaults."""
        options = dict(locals())
        del options["self"], options["audio"]
        if vad_filter and vad_parameters is None:
            options["vad_parameters"] = dict(min_silence_duration_ms=160)
        if repeat_initial_prompt is None:
            options["repeat_initial_prompt"] = not condition_on_previous_text
        return self.model.transcribe(audio, **options)


def restore_speech_timestamps(segments, speech_chunks, sampling_rate, *, sample_exact=False):
    """Restore manually concatenated audio. Model VAD outputs already use original time.

    By default, use faster-whisper's centisecond clock. With sample_exact,
    bound each word to contiguous retained audio and restore the window seek
    on the original 10 ms frame clock. Neither mode changes text or tokens.
    """
    from dataclasses import replace
    from audio.vad import SpeechTimestampsMap

    if type(sample_exact) is not bool:
        raise ValueError("sample_exact must be boolean")
    clock = SpeechTimestampsMap(speech_chunks, sampling_rate)
    for segment in segments:
        if sample_exact:
            seek, _ = clock.get_original_samples(segment.seek / 100, segment.seek / 100)
            words = segment.words
            if words:
                words = []
                for word in segment.words:
                    a, b = clock.get_original_samples(word.start, word.end, word=True)
                    words.append(replace(word, start=a / sampling_rate, end=b / sampling_rate))
                start, end = words[0].start, words[-1].end
            else:
                a, b = clock.get_original_samples(segment.start, segment.end)
                start, end = a / sampling_rate, b / sampling_rate
            yield replace(segment, seek=seek * 100 // sampling_rate, words=words, start=start, end=end)
            continue
        if segment.words:
            words = []
            for word in segment.words:
                group = clock.get_chunk_index((word.start + word.end) / 2)
                words.append(replace(word, start=clock.get_original_time(word.start, group),
                                     end=clock.get_original_time(word.end, group)))
            yield replace(segment, words=words, start=words[0].start, end=words[-1].end)
        else:
            start = clock.get_original_time(segment.start)
            end = clock.get_original_time(segment.end, is_end=True)
            # At a splice a zero-duration cue must not start after its end.
            if segment.start <= segment.end and end < start:
                end = start
            yield replace(segment, start=start, end=end)
