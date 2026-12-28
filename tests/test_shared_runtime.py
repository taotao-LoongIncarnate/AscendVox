"""Cross-model regressions on CPU. No network, model weights or third-party libraries."""
from collections import deque
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import sys
import tempfile
import threading
from types import SimpleNamespace as Row
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audio.telephony import PhoneDecoder, TelephonyEncoder
from core.scheduler import reserve_advanced, take_ready, wait_for_fill
from deployment.profiles import compose, read_layout, read_pins, verify_profiles
from evaluation.wer import distance


class SharedScoring(unittest.TestCase):
    @staticmethod
    def reference(a, b):
        previous = list(range(len(b) + 1))
        for i, symbol in enumerate(a, 1):
            current = [i]
            for j, other in enumerate(b, 1):
                current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (symbol != other)))
            previous = current
        return previous[-1]

    def test_exact_words_characters_and_legacy_import(self):
        sys.path.insert(0, str(ROOT / "tools"))
        try:
            from whisper_eval.long_form import distance as original
            from regional_score import edits
        finally:
            sys.path.pop(0)
        self.assertIs(original, distance)
        sequences = ["".join(row) for n in range(6) for row in product("a中", repeat=n)]
        for a, b in product(sequences, repeat=2):
            expected = self.reference(a, b)
            self.assertEqual((distance(a, b), distance(list(a), list(b)), edits(a, b)), (expected,) * 3)
        random = Random(2026)
        for n in (6, 7, 31, 32, 63, 64, 65, 129):
            for _ in range(5):
                a = random.choices(["ɑ", "ɕ", "中", "e\u0301", "é"], k=n)
                b = random.choices(a, k=n + 5)
                expected = self.reference(a, b)
                self.assertEqual((distance(a, b), distance(b, a), edits(a, b)), (expected,) * 3)
        self.assertEqual(distance([[1]] * 70, [[2]] * 61), 70)

    def test_long_sequences_and_sparse_symbols(self):
        labels = [f"w{i}" for i in range(5000)]
        self.assertEqual(distance(labels, labels[1:] + ["tail"]), 2)
        self.assertEqual(distance("ab" * 3000, "ba" * 3000), 2)
        self.assertEqual(distance(labels, labels[:50] + labels[-20:]), 4930)
        self.assertEqual(distance("a" * 8192, "z" * 8192), 8192)


class Clock:
    """Stand-in for a condition under the queue owner's monotonic clock."""
    def __init__(self, on_wait=None):
        self.now = 0
        self.waits = []
        self.on_wait = on_wait

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def wait(self, duration):
        self.waits.append(duration)
        self.now += duration
        if self.on_wait:
            self.on_wait()

    def __call__(self):
        return self.now


def job(i, *, start=0, deadline=3, priority=False):
    return Row(id=i, start=start, deadline=deadline, priority=priority, deferred=False)


class Scheduling(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.queue = deque()
        self.expired = []
        self.stop = threading.Event()

    def take(self, width=4, **options):
        return take_ready(self.queue, self.clock, self.stop, width, .25, self.clock,
                          self.expired.append, **options)

    def test_stream_finish_callback_rechecks_after_arrival(self):
        self.queue.append(job(1))
        self.clock.on_wait = lambda: self.queue.append(job(2, priority=True))
        seen = []

        def release(queue, cutoff):
            seen.append((len(queue), cutoff))
            return queue[-1].priority

        self.assertEqual([j.id for j in self.take(finish_wait=release)], [1, 2])
        self.assertEqual(seen, [(1, .25), (2, .25)])
        self.assertEqual(self.clock.waits, [.1])
        self.assertFalse(self.queue or self.expired)

    def test_expiry_drain_empty_and_stop_complete_once(self):
        self.queue.extend((job(1, deadline=0), job(2), job(3)))
        self.assertEqual([r.id for r in self.take(1)], [2])
        self.assertEqual([r.id for r in self.take(draining=lambda: True)], [3])
        self.assertFalse(self.take(draining=lambda: True))
        self.queue.append(job(4))
        self.stop.set()
        self.assertFalse(self.take())
        self.assertFalse(self.clock.waits)
        self.assertEqual([r.id for r in self.expired], [1])
        self.assertEqual([r.id for r in self.queue], [4])

    def test_cancelled_waiter_and_head_of_line_deadline(self):
        self.queue.append(job(1))
        self.clock.on_wait = self.queue.clear
        self.assertFalse(self.take(finish_wait=lambda q, _: q[0].priority))
        self.assertEqual(self.clock.waits, [.1])
        self.queue.extend((job(2), job(3, deadline=.15)))
        self.assertEqual([r.id for r in self.take()], [2, 3])
        self.assertEqual(self.clock.waits, [.1])

    def test_wait_budget_is_in_owner_ticks(self):
        self.queue.append(job(1, deadline=1000))
        clock = Clock()
        n = wait_for_fill(self.queue, clock, self.stop, 2, 50,
                          lambda: round(clock.now * 1000), ticks_per_second=1000)
        self.assertEqual((n, clock.waits), (1, [.05]))

    def test_priority_bursts_never_starve_an_older_claim(self):
        self.queue.append(job(0))
        claimed = []
        for i in range(1, 51):
            self.queue.append(job(i, start=i / 1000, priority=True))
            batch, displaced = reserve_advanced(self.queue, 1, .2)
            claimed.extend(j.id for j in batch)
            self.assertEqual(displaced, int(i == 1))
        claimed.extend(j.id for j in self.take())
        self.assertEqual(claimed[:2], [1, 0])
        self.assertEqual(sorted(claimed), list(range(51)))


class Phone(unittest.TestCase):
    def test_bidirectional_split_at_every_byte_and_flush(self):
        for src, dst, size in (("alaw", "pcma", 1), ("mulaw", "pcmu", 1), ("pcm_s16le", "s16le", 2)):
            for count in (1, 60, 61, 479, 480, 481, 1441):
                with self.subTest(codec=src, frames=count):
                    pcm = Random(count).randbytes(count * 2)
                    enc, reference = TelephonyEncoder(src), TelephonyEncoder(src)
                    data = b"".join(enc.feed(pcm[i:i+1]) for i in range(len(pcm))) + enc.finish()
                    self.assertEqual(data, reference.feed(pcm) + reference.finish())
                    self.assertEqual(len(data), size * ((count + 2) // 3))
                    self.assertRaises(ValueError, enc.finish)
                    dec = PhoneDecoder(dst, backend="python")
                    result = b"".join(dec.feed(data[i:i+size], start_sample=i // size)
                                      for i in range(0, len(data), size))
                    result += dec.feed(b"", final=True)
                    self.assertEqual(result, PhoneDecoder(dst, backend="python").feed(data, final=True))
                    self.assertEqual(len(result), 4 * ((count + 2) // 3))
                    self.assertRaises(ValueError, dec.feed, b"", final=True)


class Inventories(unittest.TestCase):
    def test_same_path_different_sources_or_content(self):
        a = {"a": ("src/a", "0" * 64)}
        self.assertEqual(compose(a, a), a)
        for name, source, pin in (("a", "src/b", "0"), ("a", "src/a", "1"),
                                  ("A", "src/a", "0"), ("a/child", "src/a", "0"),
                                  ("../a", "src/a", "0"), ("a", "/a", "0")):
            self.assertRaises(ValueError, compose, a, {name: (source, pin * 64)})

    def test_layout_is_not_last_writer_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            file = root / "layout.json"
            for value in ('{"a":"b","a":"b"}', '{"a":"../b"}', '{"./a":"b"}', '{"a":null}'):
                file.write_text(value)
                self.assertRaises(ValueError, read_layout, file)
            pin = sha256(b"test").hexdigest()
            file.write_text(f"{pin}  a\n{pin}  a\n")
            self.assertRaises(ValueError, read_pins, file)
            sample = root / "a"
            sample.write_bytes(b"test")
            inventories = {"first": {"a": pin}, "second": {"a": pin}}
            verify_profiles(root, {"a": "a"}, inventories)
            self.assertRaises(ValueError, verify_profiles, root, {"a": "a", "b": "b"}, inventories)
            sample.write_bytes(b"fake")
            self.assertRaises(ValueError, verify_profiles, root, {"a": "a"}, inventories)
            link = root / "alias"
            link.symlink_to(file)
            self.assertRaises(ValueError, read_layout, link)

    def test_isolated_model_ownership(self):
        asr = read_pins(ROOT / "app/SHA256SUMS")
        tts = read_pins(ROOT / "deployment/cosyvoice2/sources.sha256")
        self.assertFalse(any("cosyvoice2" in key or "/tts" in key for key in asr))
        self.assertFalse(any("whisper" in key or "live812" in key for key in tts))
        for key in ("sdk/__init__.py", "audio/telephony.py", "core/scheduler/__init__.py"):
            self.assertEqual(asr[key], tts[key])


if __name__ == "__main__":
    unittest.main()
