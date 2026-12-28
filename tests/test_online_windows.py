"""Independent full-recording clocks and unchanged live dual-port serving."""
import json
import subprocess
import sys
import unittest
from unittest.mock import patch
from collections import Counter

# The fixture processes --stage and imports the client from that build.
import test_online_replay_general as fixture
from online_owner_fixture import make_manifest

client = fixture.client


def signed(*sizes):
    return [(i, f"fixture{i}", "en", n, str(i)) for i, n in enumerate(sizes)]


def complete(events, latency=20):
    for row in events:
        row.update(sent_ms=row["due_ms"], end_ms=row["due_ms"] + latency,
                   error=None, status=200, changed=False, reused=True,
                   timing_ms=dict(queue=2, backend=3, server=5))
    return events


class Windows(unittest.TestCase):
    def test_shuffled_seed_vectors_distinct_recording_clocks_and_unmodified_tail(self):
        sizes = (3201, 3705, 14999, 12601, 15601)
        clocks = []
        for seed, digest in [(0, "a2903c207e8b466f0103232529448faef651cf469d3ec9206b326b3838b3f52e"),
                             (17, "18b9cd1d8b91a35b13b8039af753dd188774fb3acaba8ac9ee314d0be76207b9")]:
            rows = client.audio_schedule(signed(*sizes), 8, 10, 1, "shuffled", seed)
            self.assertEqual(client.arrival_binding(rows, "shuffled", seed)["arrival_sha256"], digest)
            self.assertEqual({r["index"] for r in rows if r["due_ms"] <= 10000}, set(range(len(sizes))))
            self.assertLess(max(Counter(r["due_ms"] for r in rows).values()), 8)
            for left, right in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(dict(left, side=1, lane=left["lane"]+1), right)
            across = client.audio_schedule(signed(*sizes), 12, 10, 1, "shuffled", seed)
            for lane in range(8):
                mine = [r for r in rows if r["lane"] == lane]
                self.assertEqual([r["index"] for r in mine], [r["index"] for r in across if r["lane"] == lane])
                n = 0
                for i, row in enumerate(mine):
                    self.assertLess(n, 160000)
                    n += sizes[row["index"]]
                    self.assertEqual(n, row["due_ms"] * 16)
                    if i:
                        self.assertEqual(mine[i-1]["next_due_ms"], row["due_ms"])
                self.assertGreater(n, 160000)
            report = client.audio_windows(complete(rows), 8, 10, 1, 100)
            self.assertTrue(report["passed"])
            self.assertEqual(report["tail"]["planned"], 8)
            clocks.append([r["due_ms"] for r in rows])
        self.assertNotEqual(*clocks)

    def test_reject_malformed_seed_incomplete_order_and_synchronous_substitute(self):
        order = signed(16000, 8000)
        for pattern, seed in [("cyclic", 0), ("other", None), *(("shuffled", v)
                              for v in (None, False, -1, 1 << 63, 3.0, "3"))]:
            with self.subTest(pattern=pattern, seed=seed), self.assertRaises(ValueError):
                client.audio_schedule(order, 4, 2, 1, pattern, seed)
        with self.assertRaisesRegex(ValueError, "different recording lengths"):
            client.audio_schedule(signed(8000, 8000), 4, 2, 1, "shuffled", 0)
        with self.assertRaisesRegex(ValueError, "all arrivals synchronized"):
            client.audio_schedule(order, 4, 2, 1, "shuffled", 17)
        with self.assertRaisesRegex(ValueError, "entire manifest"):
            client.audio_schedule(order, 2, 1, 1, "shuffled", 17)
        with patch.object(client, "MAX_PACED_EVENTS", 4), self.assertRaises(ValueError):
            client.audio_schedule(order, 4, 2, 1, "shuffled", 29)

    def test_independent_contiguous_clocks_and_intact_tail(self):
        order = signed(16000, 8000, 8000)
        rows = client.audio_schedule(order, 6, 1, 1)
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["due_ms"] for r in rows], [500]*4 + [1000]*4 + [1500]*2)
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual((left["side"], right["side"]), (0, 1))
            self.assertEqual(left["lane"]+1, right["lane"])
            for field in ("pair", "index", "samples", "due_ms", "next_due_ms"):
                self.assertEqual(left[field], right[field])
        for lane in range(6):
            elapsed = 0
            prev = None
            for row in (r for r in rows if r["lane"] == lane):
                self.assertEqual(row["samples"], order[row["index"]][3])
                if prev:
                    self.assertEqual(prev["next_due_ms"], row["due_ms"])
                elapsed += row["samples"]
                self.assertEqual(elapsed, row["due_ms"] * 16)
                prev = row
            self.assertGreaterEqual(elapsed, 16000)
        report = client.audio_windows(complete(rows), 6, 1, 1, 20)
        self.assertTrue(report["passed"])
        part = report["windows"][0]
        self.assertEqual((part["planned"], part["pairs"], part["paced_clients"]), (8, 4, 6))
        self.assertEqual((part["unsent_at_end"], part["in_flight_at_end"]), (0, 4))
        self.assertEqual(report["tail"]["planned"], 2)
        self.assertEqual(report["tail"]["on_time"], 2)
        self.assertEqual(report["tail"]["captures_across_boundary"], 2)
        self.assertEqual(part["completed_after_window"], 4)
        self.assertIsNone(report["first_missed_plan"])
        self.assertEqual([r["tail"] for r in rows], [False]*8+[True]*2)

    def test_no_drift_for_fractional_ms_captures_or_uneven_client_counts(self):
        order = signed(3201, 3705, 14999, 12601, 15601)
        for clients in (2, 4, 14, 128):
            with self.subTest(clients=clients):
                rows = client.audio_schedule(order, clients, 60, 30)
                cumulative = [0]*clients
                for row in rows:
                    lane = row["lane"]
                    cumulative[lane] += row["samples"]
                    self.assertEqual(row["due_ms"]*16, cumulative[lane])
                self.assertTrue(all(v >= 60*16000 for v in cumulative))
                report = client.audio_windows(complete(rows), clients, 60, 30, 100)
                self.assertEqual(report["passed_windows"], 2)
                self.assertTrue(all(w["paced_clients"] == clients for w in report["windows"]))

    def test_late_unsent_changed_and_blocked_lanes_remain_in_their_due_window(self):
        rows = complete(client.audio_schedule(signed(16000), 4, 2, 1))
        rows[0].update(sent_ms=None, end_ms=None, error="not_sent", status=None, reused=False)
        rows[1].update(sent_ms=1100, end_ms=1105)
        rows[2].update(changed=True)
        rows[4].update(sent_ms=None, end_ms=None, error="not_sent", status=None, reused=False)
        report = client.audio_windows(rows, 4, 2, 1, 100)
        self.assertFalse(report["passed"])
        first, second = report["windows"]
        self.assertEqual((first["planned"], first["successful"], first["changed"]), (4, 3, 1))
        self.assertEqual((first["unsent_at_end"], first["in_flight_at_end"]), (2, 2))
        self.assertEqual((first["on_time"], first["pairs_on_time"], first["paced_clients"]), (1, 0, 1))
        self.assertEqual(first["listeners"][0]["on_time"], 0)
        self.assertEqual(first["listeners"][1]["on_time"], 1)
        self.assertEqual(first["arrival_to_end_ms"]["p95"], 105)
        self.assertEqual(first["response_ms"]["p95"], 20)
        self.assertEqual((second["unsent_at_end"], second["in_flight_at_end"]), (2, 3))
        self.assertEqual((second["on_time"], second["pairs_on_time"]), (3, 1))
        self.assertEqual(report["passed_windows"], 0)

    def test_loose_deadline_does_not_qualify_a_serial_backlog(self):
        rows = complete(client.audio_schedule(signed(8000), 2, 1, 1))
        rows[0].update(end_ms=1001)
        rows[2].update(sent_ms=1002, end_ms=1022)
        report = client.audio_windows(rows, 2, 1, 1, 2000)
        self.assertFalse(report["passed"])
        part = report["windows"][0]
        self.assertEqual((part["on_time_clients"], part["paced_clients"]), (2, 1))
        self.assertEqual((part["pairs_on_time"], part["pairs"]), (2, 2))
        self.assertEqual(part["pairs_kept_pace"], 1)
        self.assertEqual(part["kept_pace"], 3)
        self.assertFalse(rows[0]["kept_pace"])
        self.assertEqual(report["first_missed_plan"], rows[0])

    def test_tails_are_compulsory_and_do_not_hide_behind_a_passed_window(self):
        rows = complete(client.audio_schedule(signed(12000), 2, 1, 1))
        rows[-1].update(end_ms=1520.001)
        report = client.audio_windows(rows, 2, 1, 1, 20)
        self.assertEqual(report["passed_windows"], 1)
        self.assertEqual(report["tail"]["pairs_on_time"], 0)
        self.assertFalse(report["passed"])

    def test_no_partial_order_or_unbounded_plan(self):
        for args in ((signed(16000,16000), 2, 1, 1), (signed(16001), 4, 1, 1),
                     (signed(1), 2, 30, 30), (signed(1000), 5, 2, 1),
                     (signed(16000), 2, 3, 2), (signed(16000), 2, 0, 0),
                     (signed(16000), 2, 10001, 1), (signed(0), 2, 30, 30)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                client.audio_schedule(*args)
        with patch.object(client, "MAX_PACED_EVENTS", 4), self.assertRaises(ValueError):
            client.audio_schedule(signed(12000), 4, 1, 1)


class Live(unittest.TestCase):
    def setUp(self):
        self.case = host = fixture.Replay()
        host.setUp()
        self.addCleanup(host.doCleanups)

    def order(self, scale=1):
        host = self.case
        folder = host.root / "speech"
        folder.mkdir()
        host.manifest = host.opts["manifest"] = make_manifest(folder, (16000*scale, 8000*scale, 8000*scale))
        return host.reference()

    def test_cli_separate_lanes_and_complete_end_to_end_evidence(self):
        case = self.case
        # Leave room for a contended CI host. This case uses the real client
        # clock, unlike the deterministic fault cases below.
        reference = self.order(scale=4)
        with case.live():
            result = subprocess.run([sys.executable, "-B", "-S", str(fixture.ROOT / "tools/replay_online.py"),
                                     "--owner", str(case.ctx.run), "--expect-id", case.ctx.key,
                                     "--device", "cpu", "--engine", "eager", "--manifest", str(case.manifest),
                                     "--reference", str(reference), "--clients", "6", "--audio-seconds", "4",
                                     "--window-seconds", "4", "--deadline-ms", "3000", "--stop",
                                     "--output", str(case.output), "--stop-timeout", "10"],
                                    capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
        summary = json.loads(result.stdout)
        self.assertEqual(summary, json.loads((case.output / "summary.json").read_bytes()))
        self.assertEqual(summary["traffic"], "continuous_audio")
        self.assertEqual(summary["arrival_pattern"], "cyclic")
        self.assertIsNone(summary["arrival_seed"])
        self.assertEqual(summary["accounting"], "matched")
        self.assertLessEqual(summary["drain"]["owner_exit_ms"], summary["drain"]["observed_ms"])
        self.assertLessEqual(summary["drain"]["observed_ms"], summary["drain"]["verified_ms"])
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["trace_sha256"], client.digest(case.output / "events.jsonl"))
        self.assertEqual(summary["plan_sha256"], client.digest(case.output / "plan.json"))
        self.assertEqual(summary["total"]["successful"], case.one.calls)
        self.assertEqual(summary["total"]["planned"], 10)
        self.assertEqual(summary["audio_clock"]["passed_windows"], 1)
        self.assertEqual(summary["audio_clock"]["tail"]["successful"], 2)
        self.assertEqual(summary["audio_clock"]["windows"][0]["paced_clients"], 6)
        self.assertTrue(all(e["kept_pace"] and e["reused"] for e in case.events()))
        self.assertGreaterEqual(summary["elapsed_s"], 6)

    def test_arrival_lag_disqualifies_real_successes_even_when_counts_match(self):
        case = self.case
        reference = self.order()
        original = client.replay

        def lag(ready, signed, tasks, rows, clients, timeout):
            signatures = original(ready, signed, tasks, rows, clients, timeout)
            rows[-1]["sent_ms"] += 2000
            rows[-1]["end_ms"] += 2000
            return signatures

        with case.live(), patch.object(client, "replay", lag):
            report = case.replay(clients=6, audio_seconds=1, window_seconds=1, deadline_ms=1000,
                                 reference=reference)
        self.assertEqual(report["total"]["successful"], 10)
        self.assertEqual(report["accounting"], "matched")
        self.assertFalse(report["ok"])
        self.assertIn("audio_window_or_tail_failed", report["issues"])
        self.assertIsNone(report["complete_audio_x"])
        self.assertFalse(case.events()[-1]["on_time"])

    def test_previous_traffic_disqualifies_good_window_timings(self):
        case = self.case
        reference = self.order()
        original = client.replay

        def ideal_clock(ready, signed, tasks, rows, clients, timeout):
            signatures = original(ready, signed, tasks, rows, clients, timeout)
            for row in rows:
                row.update(sent_ms=row["due_ms"], end_ms=row["due_ms"]+20)
            return signatures

        with case.live():
            self.assertTrue(case.replay(stop=False)["ok"])
            with patch.object(client, "replay", ideal_clock):
                report = case.replay(clients=6, audio_seconds=1, window_seconds=1, deadline_ms=1000,
                                     reference=reference, output=case.root / "paced")
        self.assertEqual(report["total"]["successful"], 10)
        self.assertEqual(report["accounting"], "failed")
        self.assertFalse(report["ok"])
        self.assertTrue(report["audio_clock"]["timing_pass"])
        self.assertFalse(report["audio_clock"]["passed"])
        self.assertIsNone(report["complete_audio_x"])

    def test_unsupported_modes_fail_before_contacting_either_port(self):
        case = self.case
        valid = dict(clients=6, audio_seconds=1, window_seconds=1, deadline_ms=1000, reference=self.order())
        with case.live(), patch.object(client, "drive") as drive:
            for changes in (dict(deadline_ms=None), dict(deadline_ms=0), dict(reference=None), dict(stop=False),
                            dict(interval_ms=2), dict(repeats=2), dict(audio_seconds=None), dict(arrival_seed=3),
                            dict(arrival_pattern="shuffled"),
                            dict(audio_seconds=None, window_seconds=None, deadline_ms=None, arrival_pattern="cyclic")):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    case.replay(**dict(valid, **changes))
        self.assertEqual(case.one.calls, 0)
        drive.assert_not_called()


if __name__ == "__main__":
    unittest.main()
