"""Synthetic audio compatibility. Run from a checkout or with --stage PATH."""
from dataclasses import replace
import importlib.util
import io
import math
from pathlib import Path
import sys
import unittest
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT / "app"))
from faster_whisper import decode_audio, Word, Segment
from faster_whisper.audio import pad_or_trim, pcm16, iter_audio
from faster_whisper.vad import get_speech_timestamps, collect_chunks, SpeechTimestampsMap
from faster_whisper.transcribe import restore_speech_timestamps
from audio.vad import clip_ranges, segments
from audio.decode import detection_prefix, format_timestamp


def wav(samples, rate):
    fp = io.BytesIO()
    with wave.open(fp, "wb") as w:
        w.setnchannels(1 if samples.ndim == 1 else samples.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())
    return fp.getvalue()


class Decoding(unittest.TestCase):
    def test_exact_pcm_and_channels(self):
        x = np.arange(-32768, 32768, dtype=">i2")
        self.assertEqual(pcm16(x), x.astype("<i2").tobytes())
        self.assertEqual(pcm16(x[::3]), x[::3].astype("<i2").tobytes())
        stream = io.BytesIO(wav(np.stack((x, x[::-1]), axis=1), 8000))
        left, right = decode_audio(stream, sampling_rate=8000, split_stereo=True)
        self.assertFalse(stream.closed)
        np.testing.assert_array_equal(left * 32768, x)
        np.testing.assert_array_equal(right * 32768, x[::-1])
        self.assertEqual((left.dtype, right.dtype), (np.float32, np.float32))

    @unittest.skipUnless(importlib.util.find_spec("av"), "requires the runtime PyAV package")
    def test_resampling_preserves_channel_isolation(self):
        x = (10000 * np.sin(np.arange(8000) * (2 * np.pi * 440 / 8000))).astype(np.int16)
        data = wav(np.stack((x, x * 0), axis=1), 8000)
        left, right = decode_audio(data, split_stereo=True)
        self.assertEqual((len(left), len(right)), (16000, 16000))
        self.assertGreater(float(np.abs(left).max()), 0.29)
        self.assertEqual(float(np.abs(right).max()), 0.)
        self.assertEqual(len(decode_audio(data, sampling_rate=32000)), 32000)
        chunks = list(iter_audio(data, chunk_samples=101))
        self.assertEqual(len(chunks[-1]), 16000 % 101)
        np.testing.assert_array_equal(np.concatenate(chunks), decode_audio(data))

    @unittest.skipUnless(importlib.util.find_spec("av"), "requires the runtime PyAV package")
    def test_legacy_wav_title_does_not_block_resampling(self):
        def chunk(tag, data):
            return tag + len(data).to_bytes(4, "little") + data + b"\x00" * (len(data) % 2)

        # A Latin-1 INFO tag in an otherwise valid 8 kHz telephone recording.
        source = wav(np.arange(8000), 8000)
        info = chunk(b"LIST", b"INFO" + chunk(b"INAM", b"Caf\xe9\x00"))
        tagged = chunk(b"RIFF", source[8:36] + info + source[36:])
        expected = decode_audio(source)
        self.assertEqual(len(expected), 16000)
        np.testing.assert_array_equal(decode_audio(tagged), expected)
        chunks = iter_audio(io.BytesIO(tagged), chunk_samples=513)
        np.testing.assert_array_equal(np.concatenate(list(chunks)), expected)

    def test_progressive_reader_never_consumes_the_full_wav(self):
        source = np.arange(16001, dtype=np.int16)

        class File(io.BytesIO):
            def read(self, n=-1):
                assert 0 <= n <= 2000, "unbounded read"
                return super().read(n)

        fp = File(wav(source, 16000))
        iterator = iter_audio(fp, chunk_samples=1000)
        first = next(iterator)
        self.assertLess(fp.tell(), 2100)
        data = [first, *iterator]
        self.assertEqual(len(data[-1]), 1)
        self.assertFalse(fp.closed)
        np.testing.assert_array_equal(np.concatenate(data) * 32768, source)
        with self.assertRaises(EOFError):
            list(iter_audio(wav(source, 16000)[:-2], chunk_samples=1000))

    def test_direct_language_prefix_bounds_and_fidelity(self):
        samples = np.arange(16000 * 75, dtype=np.int16)
        for windows in (1, 2, 3):
            fp = io.BytesIO(wav(samples, 16000))
            target = samples[:480000 * windows]
            self.assertEqual(detection_prefix(fp, windows), target.astype("<i2").tobytes())
            self.assertEqual(fp.tell(), 44 + 2 * len(target))
            self.assertFalse(fp.closed)
            self.assertEqual(detection_prefix(samples.astype(">i2"), windows), pcm16(target))

        class Stream:
            def read(self):
                return wav(samples, 16000)

        self.assertEqual(detection_prefix(Stream(), 1), pcm16(samples[:480000]))

    def test_format_timestamp(self):
        self.assertEqual(format_timestamp(0), "00:00.000")
        self.assertEqual(format_timestamp(59.9996), "01:00.000")
        self.assertEqual(format_timestamp(3599.9997), "01:00:00.000")
        self.assertEqual(format_timestamp(60.255, True, ","), "00:01:00,255")
        self.assertEqual(format_timestamp(100 * 3600), "100:00:00.000")
        for invalid in (-1., float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                format_timestamp(invalid)

    def test_invalid_inputs_and_trim(self):
        for value in [np.zeros((2, 10)), np.array([np.nan]), np.array([2.]), "https://invalid.local/audio"]:
            with self.assertRaises(ValueError):
                decode_audio(value)
        for opts in [dict(split_stereo=1), dict(sampling_rate=False), dict(sampling_rate=0)]:
            with self.assertRaises(ValueError):
                decode_audio(b"", **opts)
        with self.assertRaises(EOFError):
            decode_audio(wav(np.arange(8000), 16000)[:-4])
        x = np.arange(12).reshape(3, 4)
        np.testing.assert_array_equal(pad_or_trim(x, 2), x[:, :2])
        np.testing.assert_array_equal(pad_or_trim(x, 5, axis=0), np.pad(x, ((0, 2), (0, 0))))
        with self.assertRaises(ValueError):
            pad_or_trim(x, -2)


class Timeline(unittest.TestCase):
    def test_exact_integer_sample_limits_and_strict_subsample_floors(self):
        from audio.vad import StreamSegmenter, _sample_cap

        # 8001 / 16000 * 16000 rounds down to 8000.999999999999.
        n = 8001
        duration = n / 16000
        audio = np.zeros(2*n, dtype=np.int16)
        expected = [(0, n), (n, 2*n)]
        self.assertEqual(segments(audio.tobytes(), False, max_seconds=duration), expected)
        self.assertEqual(clip_ranges([0], len(audio), duration), expected)
        self.assertEqual(StreamSegmenter(duration, False).cap, n)
        chunks, _ = collect_chunks(audio, [dict(start=0, end=2*n)], max_duration=duration)
        self.assertEqual([len(x) for x in chunks], [n, n])
        for rate in (16000, 44100, 48000):
            for limit in range(1, 30*rate, 137):
                exact = limit / rate
                self.assertEqual(_sample_cap(exact, rate), limit)
                self.assertEqual(_sample_cap(math.nextafter(exact, 0), rate), limit - 1)
                self.assertEqual(_sample_cap(math.nextafter(exact, math.inf), rate), limit)

    def test_clips_on_the_sample_clock(self):
        size = 62 * 16000 + 1
        for values in ["0", " ", None, []]:
            self.assertIsNone(clip_ranges(values, size))
        expected = [(4000, 16000), (32000, 512000), (512000, 992000), (992000, size)]
        for values in ["0.25,1, 2", [.25, 1, 2, 70], [{"start": .25, "end": 1}, {"start": 2, "end": 70}]]:
            self.assertEqual(clip_ranges(values, size), expected)
        for invalid in [[1., 2., 1.5], [2., 2.], [-1.], "NaN", [True], [{"start": 0}], [99]]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                clip_ranges(invalid, size)

    def test_hard_cut_and_vad_intervals(self):
        x = np.zeros(6 * 16000, dtype=np.int16)
        tone = np.rint(10000 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000))
        x[16000:32000] = tone
        x[64000:80000] = tone
        opts = dict(min_silence_duration_ms=300, speech_pad_ms=80)
        intervals = get_speech_timestamps(x, **opts)
        self.assertEqual(len(intervals), 2)
        for row, start in zip(intervals, (16000, 64000), strict=True):
            self.assertLessEqual(row["start"], start)
            self.assertGreaterEqual(row["end"], start + 16000)
        spans = segments(pcm16(x), True, opts, .25)
        self.assertTrue(all(0 <= a < b <= len(x) and b - a <= 4000 for a, b in spans))
        self.assertTrue(all(b <= c for (_, b), (c, _) in zip(spans, spans[1:])))
        keep = np.zeros_like(x, dtype=bool)
        for a, b in spans:
            keep[a:b] = True
        self.assertTrue(keep[x != 0].all())
        self.assertFalse(keep[48000])

    def test_explicit_splice_mapping(self):
        x = np.arange(200, dtype=np.float32)
        spans = [dict(start=12, end=22), dict(start=60, end=64), dict(start=100, end=126)]
        arrays, meta = collect_chunks(x, spans, 10, 1.5)
        self.assertEqual([len(a) for a in arrays], [14, 15, 11])
        self.assertEqual([d["offset"] for d in meta], [0., 1.4, 2.9])
        np.testing.assert_array_equal(np.concatenate(arrays), np.r_[x[12:22], x[60:64], x[100:126]])
        self.assertEqual(meta[1]["segments"], [{"start": 100, "end": 115}])
        mapping = SpeechTimestampsMap(spans, 10)
        self.assertEqual(mapping.get_original_time(1, is_end=True), 2.2)
        self.assertEqual(mapping.get_original_time(1), 6.)
        original = Segment(1, 0, 0., 1., "t", [1], -.1, .1, .05, None, 0.)
        voiced = replace(original, start=1., end=1.4, words=[Word(1., 1.4, "t", .9)])
        rows = list(restore_speech_timestamps([original, voiced], spans, 10))
        self.assertEqual([(r.start, r.end) for r in rows], [(1.2, 2.2), (6., 6.4)])
        self.assertEqual(voiced.words[0].start, 1.)
        self.assertEqual(rows[1].words[0].start, 6.)
        for bad in [spans[::-1], [dict(start=-1, end=10)], [dict(start=0, end=.1)]]:
            with self.assertRaises(ValueError):
                collect_chunks(x, bad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
