"""Failed replies keep their status, and only bound server clocks enter distributions."""
import unittest
from unittest.mock import patch

import test_online_replay_general as fixture


client = fixture.client


class FailureTiming(unittest.TestCase):
    def setUp(self):
        self.case = fixture.Replay()
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)

    def test_bound_timeout_clock_and_invalid_payloads(self):
        ready = dict(mode="eager", queue_timeout_ms=30000, execution_plan=dict(max_tokens=256),
                     bound_model=dict(projection=51866))
        target = (1, "file1", "en", 2000, "a"*64)
        response = dict(request_id="a", language="en", mode="eager", pcm_sha256="a"*64,
                        ok=False, eos=False, error="queue_timeout", tokens=[], text="",
                        timing_ms=dict(queue=30000, backend=0, server=30001))

        def checked(update):
            return client.verify_failure(client.canonical(dict(response, **update)), ready, "a", target, 504, 30002)

        self.assertEqual(checked({}), response["timing_ms"])
        for update in [dict(request_id="b"), dict(language="fr"), dict(mode="DEXQ"),
                       dict(pcm_sha256="b"*64), dict(ok=0), dict(eos=True), dict(error="not_ready"),
                       dict(tokens=[1]), dict(text="untrusted"),
                       dict(timing_ms=dict(queue=30000, backend=1, server=30001)),
                       dict(timing_ms=dict(queue=29999, backend=0, server=30000)),
                       dict(timing_ms=dict(queue=True, backend=0, server=30000)),
                       dict(timing_ms=dict(queue=30000, backend=0, server=30003)),
                       dict(timing_ms=dict(queue=30000, backend=0, server=29999))]:
            with self.subTest(override=update), self.assertRaises(ValueError):
                checked(update)

    def test_real_no_eos_timings_and_no_payload_retention(self):
        case = self.case
        def partial(queries, rows):
            for query, row in zip(queries, rows):
                if query.pcm[0] == 24:
                    row.update(eos=False, text="do-not-retain")
        case.sim.transform = partial
        with case.live():
            report = case.replay(interval_ms=5)
        self.assertFalse(report["ok"])
        self.assertEqual(report["accounting"], "matched")
        for stats in [report["total"], *report["listeners"]]:
            timing = stats["failure_timing"]
            self.assertEqual(stats["failed"], stats["errors"]["http_422"])
            self.assertEqual(timing["server_verified"], stats["failed"])
            self.assertEqual(timing["client_measured"], stats["failed"])
            self.assertEqual(timing["server_unverified"], 0)
            self.assertEqual(timing["client_missing"], 0)
            self.assertGreaterEqual(timing["arrival_to_end_ms"]["p95"], timing["response_ms"]["p95"])
            self.assertGreaterEqual(timing["server_ms"]["p50"], timing["queue_ms"]["p50"])
        self.assertNotIn(b"do-not-retain", (case.output / "events.jsonl").read_bytes())
        self.assertTrue(all(row.get("failure_verified") for row in case.events() if row["status"] == 422))

    def test_corrupt_error_identity_retains_http_code_and_blocks_lane(self):
        case = self.case
        original = fixture.web.Handler.respond
        def corrupt(handler, status, data, close=False):
            if status == 422:
                data = dict(data, pcm_sha256="0"*64)
            original(handler, status, data, close)

        def partial(queries, rows):
            for row in rows:
                row["eos"] = False
        case.sim.transform = partial
        with case.live(), patch.object(fixture.web.Handler, "respond", corrupt):
            report = case.replay()
        self.assertFalse(report["ok"])
        self.assertEqual(report["total"]["errors"], {"http_422": 2, "not_sent": 4})
        timing = report["total"]["failure_timing"]
        self.assertEqual((timing["server_verified"], timing["server_unverified"]), (0, 6))
        self.assertEqual((timing["client_measured"], timing["client_missing"]), (2, 4))
        self.assertIsNone(timing["queue_ms"])
        self.assertIsNone(timing["server_ms"])
        self.assertIsNotNone(timing["response_ms"])
        self.assertTrue(all("timing_ms" not in e for e in case.events()))

    def test_windows_never_pool_failed_clocks_with_successes(self):
        rows = client.audio_schedule([(0, "test", "en", 16000, "x")], 2, 1, 1)
        rows[0].update(sent_ms=1000, end_ms=1004, status=200, error=None, reused=True,
                       changed=False, timing_ms=dict(queue=1, backend=1, server=3))
        rows[1].update(sent_ms=1001, end_ms=31006, status=504, error="http_504", reused=True,
                       failure_verified=True, timing_ms=dict(queue=30000, backend=0, server=30001))
        stats = client.audio_windows(rows, 2, 1, 1, 60000)["windows"][0]
        self.assertFalse(stats["passed"])
        self.assertEqual(stats["response_ms"]["p95"], 4)
        self.assertEqual(stats["queue_ms"]["p95"], 1)
        self.assertEqual(stats["failure_timing"]["response_ms"]["p95"], 30005)
        self.assertEqual(stats["failure_timing"]["queue_ms"]["p95"], 30000)


if __name__ == "__main__":
    unittest.main()
