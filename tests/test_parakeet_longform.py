"""Token joins are defined on the source's sample clock, even across model batches."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i + 2]
sys.path.insert(0, str(ROOT))

from models.parakeet.longform import Segment, _splice, _tokens, transcribe_long

RATE = 16000


def hypothesis(ids, ticks, model="a", stop="end_of_audio"):
    return SimpleNamespace(y_sequence=tuple(ids), timestamp=tuple(ticks), text="".join(map(str, ids)),
                           stop=stop, execution=SimpleNamespace(model_id=model))


def piece(start, end, ids, ticks):
    return Segment(start, end, "window", 0, "window", 0, len(ids), False, hypothesis(ids, ticks))


class Edges(unittest.TestCase):
    def test_time_and_token_gates(self):
        a = piece(0, 200, [0, 5, 6, 7, 8], [10, 11, 14, 16, 18])
        b = piece(100, 300, [5, 6, 7, 8, 9], [2, 4, 6, 9, 10])
        self.assertEqual(_splice(a, b, 10), (3, 2, "aligned"))
        self.assertEqual(_splice(a, piece(100, 300, [5, 6], [8, 9]), 10), (3, 0, "midpoint"))
        a = piece(0, 200, [3, 3], [14, 15])
        b = piece(100, 300, [3, 3, 3], [4, 5, 5])
        self.assertEqual(_splice(a, b, 10), (1, 1, "midpoint"))
        self.assertEqual(_splice(a, replace(b, hypothesis=None), 10), (1, 0, "midpoint"))
        for ticks in ([15, 14], [2], [-1, 1], [12, 21]):
            with self.assertRaisesRegex(ValueError, "emission"):
                _tokens(piece(0, 200, [3, 3], ticks), 10)

    def test_no_crossing_or_duplicate_ownership_at_identical_times(self):
        rng = random.Random(1217)
        for _ in range(600):
            start = rng.randrange(100, 180)
            def sample(offset):
                k = rng.randrange(1, 35)
                return piece(offset, offset + 200, [rng.randrange(4) for _ in range(k)],
                             sorted(rng.randrange(20) for _ in range(k)))
            a, b = sample(0), sample(start)
            i, j, kind = _splice(a, b, 10)
            left, right = _tokens(a, 10)[1][:i], _tokens(b, 10)[1][j:]
            ticks = left + right
            self.assertEqual(ticks, tuple(sorted(ticks)))
            if kind == "aligned":
                self.assertEqual(a.hypothesis.y_sequence[i-1:i+1], b.hypothesis.y_sequence[j-1:j+1])
            else:
                mid = (start + 200) // 2
                self.assertTrue(all(t < mid for t in left))
                self.assertTrue(all(t >= mid for t in right))


class Fixture:
    ref = SimpleNamespace(family="parakeet", model_id="a")
    sample_rate = RATE
    max_batch = 8
    default_batch = 1
    closed = False

    def __init__(self, rows=()):
        arch = SimpleNamespace(encoder=SimpleNamespace(factor=8), frontend=SimpleNamespace(hop=160))
        self.network = SimpleNamespace(arch=arch, codec=SimpleNamespace(decode=lambda ids: "".join(map(str, ids))))
        self.rows = iter(rows)
        self.groups = []

    def transcribe(self, audio, **kw):
        self.groups.append((audio, kw))
        return [next(self.rows) for _ in audio]


class Windows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy as np
        except ImportError:
            raise unittest.SkipTest("requires NumPy")
        cls.np = np

    def test_aligned_overlap_nonintegral_frame_offset(self):
        pcm = self.np.full(RATE*7, 1234, dtype="<i2")
        for batch in (1, 2):
            src = BytesIO()
            with wave.open(src, "wb") as writer:
                writer.setparams((1, 2, RATE, 0, "NONE", ""))
                writer.writeframes(pcm.tobytes())
            src.seek(0)
            owner = Fixture([hypothesis([1, 2, 3, 4, 5], [10, 39, 41, 46, 48]),
                             hypothesis([2, 3, 4, 5, 6], [1, 4, 8, 11, 20])])
            out = transcribe_long(owner, src, max_seconds=4, overlap_seconds=1, batch_size=batch)
            self.assertFalse(src.closed)
            self.assertEqual((out.samples, out.processed_samples), (7*RATE, 8*RATE))
            self.assertEqual((out.text, out.y_sequence), ("123456", (1, 2, 3, 4, 5, 6)))
            self.assertEqual(out.token_samples, (12800, 49920, 52480, 58240, 62080, 73600))
            self.assertEqual(out.segments[1].join, "aligned")
            self.assertEqual(len(owner.groups), 2//batch)
            self.assertEqual(out.segments[1].hypothesis.y_sequence, (2, 3, 4, 5, 6))
            self.assertTrue(out.complete and not out.needs_review)

    def test_silence_unaligned_empty_and_bad_input(self):
        silence = self.np.zeros(RATE*8, dtype="float32")
        owner = Fixture()
        out = transcribe_long(owner, silence, max_seconds=4, overlap_seconds=1)
        self.assertTrue(out.complete and not out.needs_review)
        self.assertEqual((out.processed_samples, out.text, owner.groups), (0, "", []))
        data = self.np.full(7*RATE, .1, dtype="float32")
        owner = Fixture([hypothesis([1, 2], [10, 47]), hypothesis([3, 4], [4, 22])])
        out = transcribe_long(owner, data, max_seconds=4, overlap_seconds=1)
        self.assertEqual((out.text, out.segments[1].join, out.needs_review), ("14", "midpoint", True))
        for value in (hypothesis([], []), hypothesis([2], [10], stop="limit")):
            out = transcribe_long(Fixture([value]), data)
            self.assertTrue(out.needs_review)
            self.assertEqual(out.complete, value.stop == "end_of_audio")
        with self.assertRaisesRegex(ValueError, "foreign"):
            transcribe_long(Fixture([hypothesis([1], [0], model="b")]), data)
        for kw in (dict(batch_size=True), dict(batch_size=9), dict(order="bad"), dict(max_seconds=float("nan")),
                   dict(overlap_seconds=-1), dict(max_seconds=3, overlap_seconds=1), dict(max_seconds=.9)):
            with self.assertRaises(ValueError):
                transcribe_long(Fixture(), silence, **kw)
        with self.assertRaises(ValueError):
            transcribe_long(Fixture(), silence[:0])


if __name__ == "__main__":
    unittest.main()
