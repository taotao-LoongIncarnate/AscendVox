"""Streaming VAD against full reanalysis under changing chunk sizes and resets."""
from pathlib import Path
import sys
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i+2]
sys.path.insert(0, str(ROOT / "app"))
import av_paths
from audio import vad as acoustic
from audio.vad import StreamSegmenter, segments

RATE = 16000


class FullReanalysis(StreamSegmenter):
    """Uncached control arm using the production full-recording detector."""
    def _scores(self, pcm):
        return acoustic._activity(pcm, self.window)


def varying_speech():
    """Deterministic tempo changes, long/short pauses, quiet and noisy turns."""
    rng = np.random.default_rng(304)
    t = np.arange(RATE * 2) / RATE
    source = (np.sin(2 * np.pi * (210 * t + 21 * t**2)) + .1 * np.sin(2*np.pi*830*t))
    source *= .55 + .42 * np.sin(2 * np.pi * 5.3 * t)
    pieces = []
    for speed, gain, silence in [(.65, 9000, 2.49), (.87, 12, .103), (1.2, 25, .55),
                                 (1.7, 22000, 3.12), (.45, 3500, .0), (1., 40, .6)]:
        values = np.interp(np.arange(0, len(source), speed), np.arange(len(source)), source)
        noise = rng.normal(0, min(25., gain / 10), size=len(values))
        pieces.extend([np.rint(gain * values + noise), np.zeros(round(RATE * silence))])
    return np.concatenate(pieces).astype("<i2")


class StreamCache(unittest.TestCase):
    def test_same_commits_and_previews_with_changing_tempo(self):
        x = varying_speech()
        for window, gap, pad, duration in [(160, 120, 19, 2.34), (512, 600, 181, 30.),
                                           (777, 1000, 75, 3.), (2048, 0, 0, 1.12)]:
            with self.subTest(window=window, interval=duration):
                opts = dict(window_size_samples=window, min_silence_duration_ms=gap, speech_pad_ms=pad)
                a, b = (cls(duration, True, opts) for cls in (FullReanalysis, StreamSegmenter))
                rng = np.random.default_rng(901)
                count = previous = 0
                while count < len(x):
                    block = memoryview(x[count:count + int(rng.integers(1, 7201))])
                    count += len(block)
                    final = count == len(x)
                    expected = list(a.push(block, final=final))
                    actual = list(b.push(block, final=final))
                    self.assertEqual([(k, len(v)) for k, v in actual], [(k, len(v)) for k, v in expected])
                    self.assertTrue(actual == expected)
                    self.assertEqual((a.offset, a.pending, a.samples), (b.offset, b.pending, count))
                    self.assertTrue(a.preview() == b.preview())
                    self.assertLessEqual(b._cached, b.pending // window)
                    if b._stats is not None:
                        self.assertLessEqual(b._stats.nbytes, 8 * ((b.buffer_limit + window - 1) // window))
                    for start, pcm in actual:
                        self.assertGreaterEqual(start, previous)
                        previous = start + len(pcm) // 2
                        self.assertTrue(x[start:previous].tobytes() == pcm)
                        self.assertLessEqual(len(pcm) // 2, b.cap)
                self.assertGreater(previous, len(x) - 2 * RATE)
                self.assertEqual(b.pending, 0)
                self.assertIsNone(b._stats)

    def test_partial_frames_never_become_permanent(self):
        data = varying_speech()[:6400]
        data[::300] = -15000
        stream = StreamSegmenter(5., True, dict(min_silence_duration_ms=500, speech_pad_ms=0))
        previous = 0
        for stop in (1, 13, 511, 512, 513, 1023, 1024, 1025, 2769, 5933, 6400):
            self.assertEqual(list(stream.push(memoryview(data[previous:stop]))), [])
            previous = stop
            expected = segments(data[:stop].tobytes(), True, stream.options)
            self.assertEqual(stream._spans(), expected)
            self.assertEqual(stream._spans(), expected)
        stream.reset()
        self.assertEqual((stream.pending, stream.samples, stream.preview()), (0, 0, []))
        self.assertEqual(list(stream.push(bytes(12800), final=True)), [])

    def test_complete_frames_are_not_transformed_twice(self):
        t = np.arange(8 * RATE) / RATE
        raw = np.rint(18000 * np.sin(2*np.pi*220*t)).astype("<i2")
        session = StreamSegmenter(30., True)
        frame_count = 0
        original = acoustic._frame_statistics

        def observed(pcm, window):
            nonlocal frame_count
            frame_count += (len(pcm) + window - 1) // window
            return original(pcm, window)

        with patch.object(acoustic, "_frame_statistics", observed):
            for j in range(0, len(raw), 1600):
                self.assertFalse(list(session.push(memoryview(raw[j:j+1600]))))
                self.assertTrue(session.preview())
            self.assertEqual(list(session.push(b"", final=True)), [(0, raw.tobytes())])
        # Each complete frame once plus at most one partial frame for
        # every 100 ms preview and each 500 ms endpoint probe.
        self.assertLessEqual(frame_count, len(raw) // session.window + 80 + 16)
        self.assertEqual(session._cached, 0)
        self.assertIsNone(session._stats)
        list(session.push(memoryview(raw[:8000])))
        self.assertIsNotNone(session._stats)
        session.reset()
        self.assertIsNone(session._stats)
        self.assertEqual(session.samples, 0)

    def test_long_digital_silence_has_bounded_peak(self):
        packet = bytes(2 * RATE)
        vad = StreamSegmenter(30., True)
        tracemalloc.start()
        try:
            for _ in range(15 * 60):
                self.assertFalse(list(vad.push(packet)))
                self.assertLess(vad.pending, RATE)
            self.assertFalse(list(vad.push(b"", final=True)))
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual((vad.samples, vad.pending), (RATE * 15 * 60, 0))
        self.assertLess(peak, 2 * 30 * RATE)
        self.assertLess(current, RATE * 2)
        vad.reset()
        self.assertEqual(vad.samples, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
