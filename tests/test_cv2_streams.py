"""Deterministic queue, ownership and error isolation checks for incremental microbatches."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from queue import Full
import sys
from threading import Event
from time import monotonic
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    ROOT = Path(sys.argv[i + 1]).resolve(strict=True) / "app"
    del sys.argv[i:i + 2]
sys.path.insert(0, str(ROOT))

from core.batching.streams import ContinuousBatcher, StreamBatcher, cancellation, check_cancelled


def read(batcher, item):
    try:
        return list(batcher.stream(item))
    except Exception as exc:
        return exc


class StreamTests(unittest.TestCase):
    def test_one_bad_row_and_later_batch_survive(self):
        def produce(items):
            yield [ValueError("bad row") if x == 0 else x for x in items]
            yield [None if x == 0 else x * 2 for x in items]

        with closing(StreamBatcher(produce, 2, wait=.5)) as b, ThreadPoolExecutor(2) as pool:
            bad, good = pool.map(lambda item: read(b, item), [0, 3])
            self.assertIsInstance(bad, ValueError)
            self.assertEqual(str(bad), "bad row")
            self.assertEqual(good, [3, 6])
            self.assertEqual(list(pool.map(lambda item: read(b, item), [4, 5])), [[4, 8], [5, 10]])

    def test_no_partial_commit_of_malformed_step(self):
        for step in ([None], [None, None, None]):
            with closing(StreamBatcher(lambda items: iter([step]), 2, wait=.5)) as b:
                with ThreadPoolExecutor(2) as pool:
                    a, c = pool.map(lambda item: read(b, item), [0, 1])
                self.assertIsInstance(a, RuntimeError)
                self.assertIsInstance(c, RuntimeError)
                self.assertIsNot(a, c)

    def test_shared_failure_has_independent_tracebacks_and_no_request_data(self):
        def fail(items):
            raise ValueError("private request")

        with closing(StreamBatcher(fail, 2, wait=.5)) as b, ThreadPoolExecutor(2) as pool:
            a, c = pool.map(lambda item: read(b, item), [0, 1])
            self.assertIsInstance(a, ValueError)
            self.assertIsInstance(c, ValueError)
            self.assertIsNot(a, c)
            self.assertNotIn("private", str(a))
            self.assertNotIn("private", str(c))

    def test_queue_deadline_while_producer_blocked(self):
        entered, release = Event(), Event()

        def produce(items):
            entered.set()
            release.wait(3)
            yield items

        with closing(StreamBatcher(produce, 1, timeout=.2, queue_limit=1)) as b, ThreadPoolExecutor(2) as pool:
            first = pool.submit(read, b, 1)
            try:
                self.assertTrue(entered.wait(1))
                second = pool.submit(read, b, 2)
                with b.gate:
                    self.assertTrue(b.gate.wait_for(lambda: len(b.pending) == 1, 1))
                self.assertIsInstance(read(b, 3), Full)
                self.assertIsInstance(second.result(1), TimeoutError)
                self.assertFalse(b.pending)
            finally:
                release.set()
            self.assertEqual(first.result(1), [1])

    def test_disconnect_detaches_only_one_consumer(self):
        waiting, release, cancel = Event(), Event(), Event()

        def produce(items):
            yield items
            waiting.set()
            release.wait(3)
            yield items

        with closing(StreamBatcher(produce, 2, wait=.5)) as b, ThreadPoolExecutor(2) as pool:
            def client():
                with cancellation(cancel, monotonic() + 2):
                    return read(b, 1)

            first, other = pool.submit(client), pool.submit(read, b, 2)
            try:
                self.assertTrue(waiting.wait(1))
                cancel.set()
                self.assertIsInstance(first.result(1), TimeoutError)
                self.assertFalse(other.done())
            finally:
                release.set()
            self.assertEqual(other.result(1), [2, 2])

    def test_work_stops_when_last_consumer_detaches(self):
        started, resume, noticed = Event(), Event(), Event()
        signals = [Event(), Event()]

        def produce(items):
            started.set()
            resume.wait(4)
            try:
                check_cancelled()
            except TimeoutError:
                noticed.set()
                raise
            yield items

        with closing(StreamBatcher(produce, 2, wait=1.)) as batch, ThreadPoolExecutor(2) as pool:
            def run(index):
                with cancellation(signals[index], monotonic() + 6):
                    return read(batch, index)
            try:
                results = [pool.submit(run, i) for i in range(2)]
                self.assertTrue(started.wait(3))
                for index, signal in enumerate(signals):
                    signal.set()
                    self.assertIsInstance(results[index].result(2), TimeoutError)
            finally:
                resume.set()
            self.assertTrue(noticed.wait(2))
            self.assertEqual(read(batch, 3), [3])

    def test_solo_preserves_fifo_and_deadlines(self):
        held, go = Event(), Event()
        seen = []

        def produce(items):
            seen.append(tuple(items))
            if items == [0]:
                held.set()
                go.wait(6)
            yield items

        with closing(StreamBatcher(produce, 6, wait=0)) as batch, ThreadPoolExecutor(7) as pool:
            def run(i):
                return list(batch.stream(i, solo=i in (2, 5)))
            tasks = [pool.submit(run, 0)]
            try:
                self.assertTrue(held.wait(2))
                for i in range(1, 7):
                    tasks.append(pool.submit(run, i))
                    with batch.gate:
                        self.assertTrue(batch.gate.wait_for(lambda: len(batch.pending) == i, 2))
            finally:
                go.set()
            self.assertEqual([job.result(2) for job in tasks], [[i] for i in range(7)])
            self.assertEqual(seen, [(0,), (1,), (2,), (3, 4), (5,), (6,)])

    def test_pending_disconnect_prevents_later_execution(self):
        waiting, release, cancel = Event(), Event(), Event()
        executed = []

        def produce(items):
            executed.extend(items)
            waiting.set()
            release.wait(3)
            yield items

        with closing(StreamBatcher(produce, 1)) as b, ThreadPoolExecutor(2) as pool:
            first = pool.submit(read, b, 1)
            try:
                self.assertTrue(waiting.wait(1))

                def client():
                    with cancellation(cancel, monotonic() + 2):
                        return read(b, 2)

                second = pool.submit(client)
                with b.gate:
                    self.assertTrue(b.gate.wait_for(lambda: len(b.pending) == 1, 1))
                cancel.set()
                self.assertIsInstance(second.result(1), TimeoutError)
                self.assertFalse(b.pending)
            finally:
                release.set()
            self.assertEqual(first.result(1), [1])
            self.assertEqual(read(b, 3), [3])
            self.assertEqual(executed, [1, 3])

    def test_close_wakes_consumer_without_cross_thread_generator_close(self):
        waiting, release, closed = Event(), Event(), Event()

        def produce(items):
            try:
                waiting.set()
                release.wait(3)
                yield items
            finally:
                closed.set()

        with closing(StreamBatcher(produce, 1)) as b, ThreadPoolExecutor(2) as pool:
            reader = pool.submit(read, b, 1)
            try:
                self.assertTrue(waiting.wait(1))
                closer = pool.submit(b.close)
                self.assertTrue(b.stop.wait(1))
                self.assertIsInstance(reader.result(1), RuntimeError)
                self.assertFalse(closed.is_set())
                self.assertFalse(closer.done())
            finally:
                release.set()
            closer.result(1)
            self.assertTrue(closed.is_set())
            self.assertIsInstance(read(b, 2), RuntimeError)

    def test_expired_scope_restores_caller_state(self):
        with closing(StreamBatcher(lambda rows: iter([rows]), 1)) as b:
            with cancellation(Event(), monotonic() - 1):
                self.assertRaises(TimeoutError, check_cancelled)
                self.assertIsInstance(read(b, 1), TimeoutError)
            self.assertEqual(read(b, 2), [2])

    def test_cancellation_check_follows_innermost_request(self):
        event = Event()
        with cancellation(event, monotonic() + 5):
            check_cancelled()
            event.set()
            self.assertRaises(TimeoutError, check_cancelled)
            with cancellation(Event(), monotonic() + 5):
                check_cancelled()
            self.assertRaises(TimeoutError, check_cancelled)
        check_cancelled()


class ContinuousTests(unittest.TestCase):
    def test_cancel_during_session_open_skips_first_prefill(self):
        opening, resume, disconnect = Event(), Event(), Event()
        received = []
        @contextmanager
        def produce():
            opening.set()
            if not resume.wait(5):
                raise RuntimeError("test stalled")
            def step(lanes, new):
                received.extend(new.values())
                return {i: None for i in lanes}
            yield step

        def cancellable(b):
            with cancellation(disconnect, monotonic() + 15):
                return read(b, "departed")

        with closing(ContinuousBatcher(produce, 2, wait=.5)) as b, ThreadPoolExecutor(2) as pool:
            left, right = pool.submit(cancellable, b), pool.submit(read, b, "active")
            self.assertTrue(opening.wait(5))
            disconnect.set()
            self.assertIsInstance(left.result(5), TimeoutError)
            resume.set()
            self.assertEqual(right.result(5), [])
        self.assertEqual(received, ["active"])

    def test_expired_head_never_combines_solo_with_followers(self):
        from core.batching.streams import _Row
        for cls in (StreamBatcher, ContinuousBatcher):
            with closing(cls(lambda: None, 4)) as b, b.gate:
                rows = [_Row(item, 5, 2, item == 1) for item in range(3)]
                rows[0].deadline = monotonic() - 1
                b.pending.extend(rows)
                self.assertEqual(b._ready(4), [rows[1]])
                self.assertTrue(rows[0].done.is_set())
                self.assertEqual(list(b.pending), [rows[2]])

    def test_do_not_spend_entire_deadline_on_batch_wait(self):
        @contextmanager
        def produce():
            yield lambda lanes, new: {i: None for i in lanes}
        for cls, make in ((StreamBatcher, lambda items: [[None] * len(items)]), (ContinuousBatcher, produce)):
            with closing(cls(make, 4, wait=1.)) as b, cancellation(None, monotonic() + .5):
                self.assertEqual(read(b, 1), [])

    def test_suppressed_or_delayed_shared_exception_is_terminal_and_redacted(self):
        for suppress in (True, False):
            @contextmanager
            def produce():
                def step(lanes, new):
                    if len(lanes) == 2:
                        return {lanes[0]: None, lanes[1]: "ok"}
                    raise ValueError("previous-tenant")
                try:
                    yield step
                except ValueError:
                    if not suppress:
                        raise
            with closing(ContinuousBatcher(produce, 2, wait=.5)) as b, ThreadPoolExecutor(2) as pool:
                futures = [pool.submit(read, b, item) for item in range(2)]
                outputs = [f.result(5) for f in futures]
                self.assertIn([], outputs)
                error = next(x for x in outputs if isinstance(x, Exception))
                self.assertNotIn("tenant", str(error))

    def test_reuse_only_free_lane_before_long_order_finishes(self):
        entered, release, retired = Event(), Event(), Event()
        trace = []

        @contextmanager
        def produce():
            rows = {}
            def step(lanes, new):
                rows.update(new)
                turn = len(trace)
                trace.append((tuple(lanes), dict(new)))
                if not turn:
                    entered.set()
                    if not release.wait(5):
                        raise RuntimeError("test stalled")
                return {i: rows[i] if turn < {"long": 4, "short": 1, "next": 3}[rows[i]] else None
                        for i in lanes}
            try:
                yield step
            finally:
                retired.set()

        with closing(ContinuousBatcher(produce, 2, wait=.5)) as b, ThreadPoolExecutor(3) as pool:
            first = pool.submit(read, b, "long")
            second = pool.submit(read, b, "short")
            self.assertTrue(entered.wait(5))
            third = pool.submit(read, b, "next")
            with b.gate:
                self.assertTrue(b.gate.wait_for(lambda: len(b.pending) == 1, timeout=5))
            release.set()
            self.assertEqual(first.result(5), ["long"] * 4)
            self.assertEqual(second.result(5), ["short"])
            self.assertEqual(third.result(5), ["next"])
            self.assertTrue(retired.wait(5))
        short = next(k for k, v in trace[0][1].items() if v == "short")
        self.assertEqual(trace[2], ((0, 1), {short: "next"}))
        self.assertEqual([row[0] for row in trace], [(0, 1)] * 4 + [(1 - short,)])

    def test_replacements_survive_cancellation_and_row_failure(self):
        entered, release = Event(), Event()
        history = []
        disconnected = Event()

        @contextmanager
        def produce():
            items = {}
            def step(lanes, new):
                items.update(new)
                index = len(history)
                history.append(dict(new))
                if index == 0:
                    entered.set()
                    if not release.wait(5):
                        raise RuntimeError("test stalled")
                check_cancelled()
                return {i: ValueError("local") if items[i] == "new" else items[i] if index < 2 else None
                        for i in lanes}
            yield step

        def cancelable(b):
            with cancellation(disconnected, monotonic() + 10):
                return read(b, "old")

        with closing(ContinuousBatcher(produce, 2, wait=.5)) as b, ThreadPoolExecutor(3) as pool:
            old = pool.submit(cancelable, b)
            kept = pool.submit(read, b, "keep")
            self.assertTrue(entered.wait(5))
            disconnected.set()
            self.assertIsInstance(old.result(5), TimeoutError)
            new = pool.submit(read, b, "new")
            with b.gate:
                self.assertTrue(b.gate.wait_for(lambda: b.pending, timeout=5))
            release.set()
            self.assertEqual(kept.result(5), ["keep", "keep"])
            self.assertIsInstance(new.result(5), ValueError)
        replaced = next(k for k, v in history[0].items() if v == "old")
        self.assertEqual(history[1], {replaced: "new"})

    def test_invalid_keys_or_shared_failure_do_not_commit(self):
        for data in ({1: 1}, {0: None, 2: 2}, {False: 1, True: 2}, [1, 2], None):
            @contextmanager
            def produce():
                def step(lanes, new):
                    if data is None:
                        raise ValueError("private")
                    return data
                yield step
            with closing(ContinuousBatcher(produce, 2, wait=.5)) as b, ThreadPoolExecutor(2) as pool:
                left, right = pool.map(lambda x: read(b, x), [1, 2])
                for err in (left, right):
                    self.assertIsInstance(err, Exception)
                    self.assertNotIn("private", str(err))
                self.assertIsNot(left, right)

    def test_no_new_work_after_close(self):
        entered, release = Event(), Event()
        @contextmanager
        def produce():
            def step(lanes, new):
                entered.set()
                release.wait(5)
                return {i: 1 for i in lanes}
            yield step

        with closing(ContinuousBatcher(produce, 1)) as b, ThreadPoolExecutor(3) as pool:
            live = pool.submit(read, b, 1)
            self.assertTrue(entered.wait(5))
            stopped = pool.submit(b.close)
            self.assertTrue(b.stop.wait(5))
            self.assertIsInstance(read(b, 2), RuntimeError)
            release.set()
            stopped.result(5)
            self.assertIsInstance(live.result(5), RuntimeError)


if __name__ == "__main__":
    unittest.main()
