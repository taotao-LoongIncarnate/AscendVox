"""A synthetic sample clock for long streaming windows and manual VAD splices."""
from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i+1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "tools"))
from faster_whisper import Segment, WhisperModel, Word
from faster_whisper.transcribe import restore_speech_timestamps
from faster_whisper.vad import collect_chunks, SpeechTimestampsMap
from audio.vad import StreamSegmenter, segments
from whisper_eval.sdk_stream import Settings, plan_for, replay, review

RATE = 16000


def tone(n):
    return np.rint(10000*np.sin(2*np.pi*300*np.arange(n)/RATE)).astype("<i2")


def two_pauses():
    pcm = tone(3 * RATE)
    pcm[18240:21760] = 0  # 1.14 to 1.36 seconds
    pcm[24960:27520] = 0  # 1.56 to 1.72 seconds
    return pcm


def capture(pcm, *, packet, vad=False, seconds=2., lookback=1000, options=None, previews=False):
    stream = StreamSegmenter(seconds, vad, options, pause_lookback_ms=lookback)
    got = []
    for offset in range(0, len(pcm), packet):
        part = memoryview(pcm[offset:offset+packet])
        got.extend(stream.push(part))
        assert stream.samples == offset+len(part)
        assert 0 <= stream.pending <= stream.buffer_limit
        if previews:
            stream.preview()
    got.extend(stream.push(b"", final=True))
    assert stream.samples == len(pcm) and not stream.pending
    return got


class Repeater:
    """Two distinct utterances with identical words must both survive."""
    model_id = "fixture"
    supported_languages = ("en",)
    stream = WhisperModel.stream
    transcribe_stream = WhisperModel.transcribe_stream

    def _check(self):
        return self

    def transcribe(self, pcm, **options):
        opts = SimpleNamespace(initial_prompt=None, temperatures=(0.,), suppress_tokens=(), multilingual=False)
        info = SimpleNamespace(transcription_options=opts, language="en")
        return iter([cue(0., len(pcm)/RATE, [Word(0., len(pcm)/RATE, " repeat", 1.)])]), info


def cue(start, end, words=None, seek=0):
    text = "".join(w.word for w in words) if words else " value"
    return Segment(1, seek, start, end, text, [1], -.1, 1., .1, words, 0., "en")


class LongRecording(unittest.TestCase):
    def test_last_safe_valley_and_nonoverlap(self):
        pcm = two_pauses()
        for vad in (False, True):
            with self.subTest(vad=vad):
                raw = capture(pcm, packet=1600, vad=vad, previews=True)
                self.assertEqual(len(raw), 2)
                self.assertTrue(24960 < raw[1][0] < 27520)
                self.assertEqual(raw[1][0], len(raw[0][1])//2)
                self.assertEqual(b"".join(part for _, part in raw), pcm.tobytes())
                for packet in (503, 32000, len(pcm)):
                    self.assertEqual(raw, capture(pcm, packet=packet, vad=vad))

    def test_disabled_short_lookback_and_high_energy_noise(self):
        pcm = two_pauses()
        for vad in (False, True):
            for lookback in (0, 150):
                self.assertEqual(capture(pcm, packet=1600, vad=vad, lookback=lookback)[1][0], 32000)
        quiet_edge = pcm.copy()
        quiet_edge[31000:32000] = 0
        self.assertEqual(capture(quiet_edge, packet=1600)[1][0], 32000)
        # A spectrally flat, loud consonant or noise is not a safe pause.
        pcm[pcm == 0] = np.random.default_rng(4).integers(-16000, 16000, np.count_nonzero(pcm == 0))
        for vad in (False, True):
            self.assertEqual(capture(pcm, packet=1600, vad=vad)[1][0], 32000)
        self.assertEqual(capture(np.zeros(len(pcm), "<i2"), packet=1000, vad=True), [])

    def test_no_artificial_tail_or_extra_pcm_at_exact_limit(self):
        pcm = two_pauses()[:32000]
        for vad in (False, True):
            with self.subTest(vad=vad):
                s = StreamSegmenter(2., vad, pause_lookback_ms=1000)
                self.assertFalse(list(s.push(memoryview(pcm))))
                self.assertFalse(list(s.push(b"")))
                self.assertEqual((s.pending, s.samples), (32000, 32000))
                self.assertLessEqual(s.pending, s.buffer_limit)
                self.assertEqual(list(s.push(b"", final=True)), [(0, pcm.tobytes())])
                s.reset()
                self.assertEqual(list(s.push(memoryview(pcm), final=True)), [(0, pcm.tobytes())])
                self.assertEqual(list(StreamSegmenter(2., vad).push(memoryview(pcm))), [(0, pcm.tobytes())])

    def test_minimum_duration_applies_once_to_a_long_accepted_utterance(self):
        opts = dict(min_silence_duration_ms=750, min_speech_duration_ms=600, speech_pad_ms=200)
        pcm = tone(4*RATE)
        pcm[18400:24800] = 0  # A pause too short to create a separate utterance.
        pcm[33280:57600] = 0  # A genuine gap followed by an isolated short burst.
        pcm[60800:] = 0
        for lookback in (0, 1000):
            for packet in (1600, 5701, len(pcm)):
                with self.subTest(lookback=lookback, packet=packet):
                    rows = capture(pcm, packet=packet, vad=True, options=opts,
                                   lookback=lookback, previews=True)
                    used = np.zeros(len(pcm), dtype=bool)
                    for start, data in rows:
                        stop = start + len(data)//2
                        self.assertFalse(used[start:stop].any())
                        self.assertEqual(data, pcm[start:stop].tobytes())
                        used[start:stop] = True
                    self.assertTrue(used[:33280][pcm[:33280] != 0].all())
                    self.assertFalse(used[57600:60800].any())

    def test_impossible_minimum_is_rejected_only_for_bounded_acoustic_streams(self):
        opts = dict(min_speech_duration_ms=600)
        for cap, extra in ((.5, {}), (2., dict(max_speech_duration_s=.5))):
            with self.subTest(cap=cap):
                with self.assertRaisesRegex(ValueError, "min_speech_duration_ms"):
                    StreamSegmenter(cap, True, {**opts, **extra})
        # Offline VAD can inspect the entire turn before choosing smaller windows.
        pcm = tone(2*RATE)
        self.assertEqual(segments(pcm.tobytes(), True, opts, .5),
                         [(a, a+RATE//2) for a in range(0, len(pcm), RATE//2)])
        exact = capture(pcm, packet=901, seconds=.5, vad=True,
                        options=dict(min_speech_duration_ms=500))
        self.assertEqual(b"".join(part for _, part in exact), pcm.tobytes())
        with self.assertRaisesRegex(ValueError, "minimum speech duration"):
            Settings("projected", "cpu", "float32", "wer", "acoustic",
                     window_ms=500, preview_ms=0, min_speech_ms=600)

    def test_continuation_cannot_admit_a_later_noise_burst_or_leak_between_calls(self):
        opts = dict(min_silence_duration_ms=500, min_speech_duration_ms=600, speech_pad_ms=0)
        s = StreamSegmenter(2., True, opts)
        self.assertEqual(len(list(s.push(tone(32000).tobytes()))), 1)
        self.assertFalse(list(s.push(bytes(3840)+tone(2400).tobytes(), final=True)))
        s.reset()
        self.assertEqual(len(list(s.push(tone(32000).tobytes()))), 1)
        s.reset()
        self.assertFalse(list(s.push(tone(2400).tobytes(), final=True)))

    def test_one_hour_uses_the_input_pcm_once_even_with_repeated_pauses(self):
        from hashlib import sha256
        # Keep successive pauses away from a 30 s multiple. A naturally
        # quiet end already permits the original hard cut.
        block = tone(9*RATE//2+17)
        block[52800:57920] = 0
        stream = StreamSegmenter(30., False, pause_lookback_ms=5000)
        sent, delivered = sha256(), sha256()
        offset = cuts = 0
        for i in range(801):
            if i < 800:
                sent.update(block)
            for start, chunk in stream.push(memoryview(block) if i < 800 else b"", final=i == 800):
                self.assertEqual(start, offset)
                self.assertTrue(0 < len(chunk)//2 <= 30*RATE)
                cuts += len(chunk)//2 < 30*RATE
                delivered.update(chunk)
                offset += len(chunk)//2
            self.assertLessEqual(stream.pending, 30*RATE)
        self.assertGreater(cuts, 100)
        self.assertEqual((offset, stream.samples, stream.pending), (len(block)*800, len(block)*800, 0))
        self.assertEqual(delivered.digest(), sent.digest())

    def test_unaligned_inputs_and_changing_windows(self):
        rng = Random(224)
        for seconds in (.51, .91, 1.25, 2.05, 5.03):
            pcm = tone(12*RATE+97)
            for i in range(7, len(pcm), 19111):
                pcm[i:i+rng.randint(1700, 3500)] = 0
            expected = capture(pcm, packet=len(pcm), seconds=seconds, lookback=30000)
            edge = 0
            for start, part in expected:
                self.assertEqual(start, edge)
                edge += len(part)//2
                self.assertTrue(0 < len(part)//2 <= round(seconds*RATE))
                self.assertEqual(part, pcm[start:edge].tobytes())
            self.assertEqual(edge, len(pcm))
            self.assertEqual(expected, capture(pcm, packet=777, seconds=seconds, lookback=30000))
            opts = dict(window_size_samples=777, speech_pad_ms=200, min_silence_duration_ms=500)
            rows = capture(pcm, packet=391, vad=True, seconds=seconds, options=opts, previews=True)
            self.assertEqual(rows, capture(pcm, packet=len(pcm), vad=True, seconds=seconds, options=opts))
            used = np.zeros(len(pcm), dtype=bool)
            for start, part in rows:
                end = start + len(part)//2
                self.assertEqual(part, pcm[start:end].tobytes())
                self.assertFalse(used[start:end].any())
                used[start:end] = True
            self.assertTrue(used[pcm != 0].all())

    def test_actual_stream_surface_never_deduplicates_repeated_words(self):
        pcm = two_pauses()
        opts = dict(vad_filter=False, chunk_length=2., pause_lookback_ms=900)
        model = Repeater()
        expected = list(model.transcribe_stream([pcm], **opts))
        self.assertEqual(len(expected), 2)
        self.assertEqual(expected[0].text, expected[1].text)
        self.assertEqual(expected[0].words[-1].end, expected[1].words[0].start)
        self.assertEqual([row.id for row in expected], [1, 2])
        with model.stream(**opts, preview_interval=.5, require_offsets=True) as s:
            first = s.feed(pcm[:32000], start_sample=0)
            self.assertFalse(first.committed)
            self.assertTrue(first.preview)
            self.assertEqual(s.pending_samples, 32000)
            next_reply = s.feed(pcm[32000:], start_sample=32000, allow_preview=False)
            self.assertFalse(next_reply.preview)
            result = next_reply.committed + s.flush(end_sample=len(pcm)).committed
            self.assertEqual(list(result), expected)
        for bad in (None, True, 1., -1, 30001):
            with self.assertRaisesRegex(ValueError, "pause_lookback_ms"):
                model.stream(pause_lookback_ms=bad)
        with self.assertRaisesRegex(ValueError, "Silero"):
            model.stream(vad_parameters=dict(silero_model="unused"), pause_lookback_ms=1000)

    def test_replay_accepts_only_planned_boundary_changes_and_counts_real_repetitions(self):
        raw = two_pauses().tobytes()
        clips = [[len(raw)//2, 2, 12]]
        settings = Settings("projected", "cpu", "float32", "wer", "off",
                            window_ms=2000, preview_ms=0, pause_lookback_ms=1000)
        plan = plan_for(settings, clips, "en", "wsp-"+"a"*64, "b"*64, "c"*64)
        with Repeater().stream(**settings.options("en", None)) as stream:
            events, scores = replay(settings, clips, stream, raw, [["repeat", "repeat"]], lambda: None)
        result = review(plan, events, scores)
        self.assertEqual(result["quality"]["words"]["errors"], 0)
        self.assertEqual(result["boundaries"]["repeat_candidates"]["words"]["units"], 1)
        self.assertEqual(events[19]["pending"], 32000)
        self.assertGreater(events[20]["pending"], 1600)
        old = plan_for(replace(settings, pause_lookback_ms=0), clips, "en", "wsp-"+"a"*64, "b"*64, "c"*64)
        self.assertNotIn("pause_lookback_ms", old["settings"])
        self.assertNotIn("min_speech_ms", old["settings"])
        with self.assertRaisesRegex(ValueError, "pending"):
            review(old, events, scores)
        # The 360 ms shift does not fit a plan allowing only 300 ms.
        shorter = plan_for(replace(settings, pause_lookback_ms=300), clips, "en",
                           "wsp-"+"a"*64, "b"*64, "c"*64)
        with self.assertRaisesRegex(ValueError, "pause"):
            review(shorter, events, scores)
        events[19]["pending"] -= 1
        with self.assertRaisesRegex(ValueError, "pause"):
            review(plan, events, scores)
        with self.assertRaisesRegex(ValueError, "pause"):
            replace(settings, vad="silero")
        with self.assertRaisesRegex(ValueError, "minimum speech"):
            replace(settings, min_speech_ms=100)
        guarded = replace(settings, vad="acoustic", min_speech_ms=600)
        self.assertEqual(guarded.options("en", None)["vad_parameters"]["min_speech_duration_ms"], 600)


class SpeechClock(unittest.TestCase):
    spans = [dict(start=1601, end=17601), dict(start=80003, end=96003)]

    def test_legacy_middle_vs_sample_bounded_and_seek(self):
        word = Word(.9, 1.2, " repeat", .9)
        row = cue(.9, 1.2, [word], seek=50)
        old, = restore_speech_timestamps([row], self.spans, RATE)
        new, = restore_speech_timestamps([row], self.spans, RATE, sample_exact=True)
        self.assertEqual((old.start, old.end, old.seek), (4.90, 5.20, 50))
        self.assertEqual((new.start, new.end, new.seek), (80003/RATE, 83203/RATE, 60))
        self.assertEqual(new.words, [replace(word, start=new.start, end=new.end)])
        self.assertEqual((row.start, row.words[0].start, row.seek), (.9, .9, 50))
        self.assertEqual(replace(new, start=row.start, end=row.end, seek=row.seek, words=row.words), row)
        self.assertIsNot(new.words, row.words)

    def test_adjacent_retained_spans_cannot_shorten_a_word(self):
        chunks = [dict(start=1601, end=17601), dict(start=17601, end=25601),
                  dict(start=25601, end=33601), dict(start=50000, end=58000)]
        clock = SpeechTimestampsMap(chunks, RATE)
        # Cross two bookkeeping boundaries, then an actual gap in the source.
        self.assertEqual(clock.get_original_samples(.9, 1.6, word=True), (16001, 27201))
        self.assertEqual(clock.get_original_samples(.9, 2.2, word=True), (16001, 33601))
        self.assertEqual(clock.get_original_samples(1.99, 2.01, word=True), (50000, 50160))
        original = cue(.9, 1.6, [Word(.9, 1.6, " repeat", .9)])
        restored, = restore_speech_timestamps([original], chunks, RATE, sample_exact=True)
        self.assertEqual((restored.start, restored.end), (16001/RATE, 27201/RATE))

    def test_splice_point_and_text_only(self):
        clock = SpeechTimestampsMap(self.spans, RATE)
        self.assertEqual(clock.get_original_samples(1., 1.), (80003, 80003))
        self.assertEqual(clock.get_original_samples(15999/RATE, 1., word=True), (17600, 17601))
        self.assertEqual(clock.get_original_samples(.99, 1.01, word=True), (80003, 80163))
        self.assertEqual(clock.get_original_samples(.99, 1.01), (17441, 80163))
        rows = [cue(0., 1.), cue(1., 1.), cue(1., 2.003)]
        old = list(restore_speech_timestamps(rows, self.spans, RATE))
        self.assertEqual((old[1].start, old[1].end), (5., 5.))
        new = list(restore_speech_timestamps(rows, self.spans, RATE, sample_exact=True))
        self.assertEqual([(round(r.start*RATE), round(r.end*RATE)) for r in new],
                         [(1601, 17601), (80003, 80003), (80003, 96003)])

    def test_collect_and_restore_several_groups_on_the_original_sample_grid(self):
        pcm = np.arange(50000, dtype=np.float32)
        spans = [dict(start=17, end=8003), dict(start=18001, end=18236), dict(start=23201, end=48333)]
        groups, metadata = collect_chunks(pcm, spans, RATE, max_duration=.6)
        self.assertGreater(len(groups), 2)
        for values, meta in zip(groups, metadata, strict=True):
            clock = SpeechTimestampsMap(meta["segments"], RATE)
            for p in range(0, len(values), 37):
                left, right = clock.get_original_samples(p/RATE, (p+1)/RATE, word=True)
                self.assertEqual((left, right), (int(values[p]), int(values[p])+1))
            row, = restore_speech_timestamps([cue(0., len(values)/RATE)], meta["segments"], RATE,
                                             sample_exact=True)
            self.assertEqual((row.start, row.end), (int(values[0])/RATE, (int(values[-1])+1)/RATE))

    def test_invalid_points_and_empty_input(self):
        clock = SpeechTimestampsMap(self.spans, RATE)
        for start, end in [(-1, 0), (2.1, 2.2), (1., .9), (True, 0), (float("nan"), 1)]:
            with self.assertRaises(ValueError):
                clock.get_original_samples(start, end)
        with self.assertRaises(ValueError):
            SpeechTimestampsMap([], RATE).get_original_samples(0, 0)
        with self.assertRaises(ValueError):
            list(restore_speech_timestamps([], self.spans, RATE, sample_exact=1))
        self.assertEqual(list(restore_speech_timestamps([], [], RATE, sample_exact=True)), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
