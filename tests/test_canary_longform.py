"""Canary pause and overlap policies, with exact source-sample coverage."""
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i + 2]
sys.path.insert(0, str(ROOT))
from models.canary import transcribe_long
from models.canary.longform import _splice, _windows


class Splice(unittest.TestCase):
    def test_strong_and_weak_matches(self):
        for left, right, expected in (
            ("half a million jobs", "MILLION jobs, today.", ", today."),
            ("half a million jobs.", "MILLION jobs, today.", "today."),
            ("la ville de Café Bleu", "Cafe\u0301 bleu reste", "reste"),
            ("Первая часть фразы", "ЧАСТЬ ФРАЗЫ дальше", "дальше"),
        ):
            self.assertEqual(_splice(left, right, 1.), (expected, 2))
        for left, right in (
            ("notice that", "that that works"), ("begin go go", "go go again"),
            ("a b c b c", "b c again"), ("a b c", "b c b c again"),
            ("say it twice", "say it twice"), ("a b c", "b c"),
            ("we'll re-enter", "re-enter later"), ("we know it's", "it’s interesting"),
            ("hello", "world"), ("in a different city", "in another city"),
        ):
            self.assertEqual(_splice(left, right, 1.), (right, 0))


class Fixture:
    ref = SimpleNamespace(family="canary", model_id="fixture")
    sample_rate = 16000
    closed = False
    max_batch = 8

    def __init__(self, rows=(), *, translation=False):
        prompt = SimpleNamespace(is_translation=translation)
        self.network = SimpleNamespace(codec=SimpleNamespace(prompt=lambda *args: prompt))
        self.rows = iter(rows)
        self.groups = []

    def transcribe(self, data, **kwargs):
        self.groups.append((data, kwargs))
        out = []
        for _ in data:
            text, stop = next(self.rows)
            out.append(SimpleNamespace(text=text, stop=stop, execution=SimpleNamespace(model_id=self.ref.model_id)))
        return out


class LongForm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy as np
        except ImportError:
            raise unittest.SkipTest("requires NumPy")
        cls.np = np
        cls.rate = Fixture.sample_rate

    def tone(self, samples):
        return (.24 * self.np.sin(2 * self.np.pi * 223.5 * self.np.arange(samples) / self.rate)).astype("float32")

    def test_original_clock_and_tail(self):
        limit = 4 * self.rate
        for n in (limit - 1, limit, limit + 1, 2 * limit, 10 * limit + 17):
            x = self.tone(n)
            end = 0
            for offset, chunk, reason, common in _windows(x, limit, self.rate):
                self.assertLessEqual(len(chunk), limit)
                self.assertEqual(offset + common, end)
                self.assertEqual(reason, "start" if not end else "window")
                self.assertEqual(common, self.rate if end else 0)
                end = offset + len(chunk)
                self.np.testing.assert_array_equal(x[offset:end], chunk)
                self.assertGreaterEqual(len(chunk), self.rate)
            self.assertEqual(end, n)

    def test_pause_preserves_repeated_phrase(self):
        x = self.tone(6 * self.rate)
        x[3 * self.rate:4 * self.rate] = 0
        pcm = self.np.rint(x * 32768).astype("<i2")
        src = BytesIO()
        with wave.open(src, "wb") as wav:
            wav.setparams((1, 2, self.rate, 0, "NONE", ""))
            wav.writeframes(pcm.tobytes())
        src.seek(0)
        model = Fixture([("A clear answer.", "eos"), ("Clear answer again.", "eos")])
        with patch.dict(sys.modules, {"av": None, "onnxruntime": None}):
            out = transcribe_long(model, src, max_seconds=4., overlap_seconds=1., source_lang="en")
        self.assertEqual(out.text, "A clear answer. Clear answer again.")
        self.assertEqual(len(model.groups), 1)
        self.assertEqual(model.groups[0][1]["source_lang"], "en")
        self.np.testing.assert_array_equal(self.np.concatenate(model.groups[0][0]), pcm / 32768.)
        self.assertEqual(out.samples, out.processed_samples)
        self.assertTrue(out.complete)
        self.assertFalse(out.needs_review)
        a, b = out.segments
        self.assertEqual(b.boundary, "pause")
        self.assertEqual(a.end_sample, b.start_sample)
        self.assertGreater(a.end_sample, 3 * self.rate)
        self.assertLess(a.end_sample, 4 * self.rate)
        self.assertFalse(src.closed)

    def test_overlap_and_raw_stops(self):
        x = self.tone(6 * self.rate)
        for stop in ("eos", "length", "pad"):
            model = Fixture([("the market closes", stop), ("Market closes early.", "eos")])
            out = transcribe_long(model, x, max_seconds=4., overlap_seconds=1., batch_size=1)
            a, b = out.segments
            self.assertEqual(a.stop, stop)
            self.assertEqual(b.hypothesis.text, "Market closes early.")
            self.assertEqual(out.processed_samples, out.samples + self.rate)
            self.assertEqual(b.overlap_samples, self.rate)
            self.assertEqual(b.removed_words, 2 if stop == "eos" else 0)
            self.assertEqual(out.complete, stop == "eos")
            self.assertEqual(out.needs_review, stop != "eos")
            self.assertEqual(out.text, "the market closes early." if stop == "eos"
                             else "the market closes Market closes early.")
        model = Fixture([("and that", "eos"), ("that ends.", "eos")])
        out = transcribe_long(model, x, max_seconds=4., overlap_seconds=1.)
        self.assertTrue(out.needs_review)
        self.assertEqual(out.text, "and that that ends.")

    def test_empty_eos_after_start_and_pause_requires_review(self):
        x = self.tone(6 * self.rate)
        x[3 * self.rate:4 * self.rate] = 0
        out = transcribe_long(Fixture([("", "eos"), ("  ", "eos")]), x,
                              max_seconds=4., overlap_seconds=1.)
        self.assertEqual([s.boundary for s in out.segments], ["start", "pause"])
        self.assertTrue(out.complete)
        self.assertTrue(out.needs_review)
        self.assertTrue(all(s.needs_review for s in out.segments))
        self.assertEqual(out.text, "")

    def test_translated_edge_matches_do_not_remove_words(self):
        x = self.tone(6 * self.rate)
        for opts in (dict(source_lang="es", target_lang="en"), {}):
            with self.subTest(options=opts):
                model = Fixture([("the market closes", "eos"), ("Market closes early.", "eos")],
                                translation=True)
                out = transcribe_long(model, x, max_seconds=4., overlap_seconds=1., **opts)
                self.assertEqual(out.text, "the market closes Market closes early.")
                self.assertEqual(out.segments[1].removed_words, 0)
                self.assertTrue(out.complete)
                self.assertTrue(out.needs_review)

    def test_silence_and_short_identity(self):
        x = self.np.zeros(11 * self.rate, dtype="float32")
        out = transcribe_long(Fixture(), x, max_seconds=4., overlap_seconds=.5)
        self.assertTrue(out.complete)
        self.assertEqual(out.processed_samples, 0)
        self.assertFalse(out.needs_review)
        self.assertEqual(out.samples, len(x))
        self.assertTrue(all(s.stop == "silence" for s in out.segments))
        self.assertEqual(out.text, "")
        x[-1] = 1. / 32768
        out = transcribe_long(Fixture([(" yes", "eos")]), x)
        self.assertEqual(out.text, " yes")
        self.assertEqual(out.samples, len(x))

    def test_invalid(self):
        for opts in (dict(max_seconds=0), dict(max_seconds=float("nan")), dict(batch_size=True),
                     dict(max_seconds=3, overlap_seconds=1.), dict(max_new_tokens=0)):
            with self.assertRaises(ValueError):
                transcribe_long(Fixture(), self.tone(self.rate), **opts)
        with self.assertRaises(ValueError):
            transcribe_long(Fixture(), self.tone(0))
        with self.assertRaises(ValueError):
            transcribe_long(Fixture(), self.np.array([self.np.nan]))


if __name__ == "__main__":
    unittest.main()
