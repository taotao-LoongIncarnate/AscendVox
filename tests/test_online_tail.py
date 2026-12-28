"""Retained real loopback events with simulated logits and deterministic corruptions."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_online_replay_general as fixture
from online_owner_fixture import make_manifest, make_owner
from test_online_selection import edit
import audit_online_tail as tail

client = fixture.client


def loopback_misses(result, rows, deadline):
    """A shared CI host can be late. Independently verify that such a run fails for timing only."""
    assert result["accounting"] == "matched" and result["changed"] == 0
    assert result["total"]["planned"] == result["total"]["successful"] == len(rows) > 0
    misses = []
    for row in rows:
        assert row["status"] == 200 and row["reused"] is True and row["error"] is None and row["changed"] is False
        assert row["due_ms"] - 1e-6 <= row["sent_ms"] <= row["end_ms"]
        on_time = row["end_ms"] <= row["due_ms"] + deadline
        paced = on_time and row["end_ms"] <= row["next_due_ms"]
        assert row["on_time"] is on_time and row["kept_pace"] is paced
        if not paced:
            misses.append(row)
    assert result["ok"] is (not misses)
    assert result["issues"] == (["audio_window_or_tail_failed"] if misses else [])
    return misses


class ConnectionLoss(unittest.TestCase):
    def test_verified_clock_cannot_qualify_a_lost_connection_or_enable_a_retry(self):
        first = dict(client.event(0, 0, 0, 16000, 1000), next_due_ms=2000)
        second = dict(client.event(1, 1, 0, 16000, 2000), next_due_ms=3000)
        timing = dict(queue=1., backend=8., server=10.)
        closed = dict(first, sent_ms=1001, end_ms=1012, status=200, error="connection_lost",
                      timing_ms=timing, reused=False, failure_verified=True)
        schedule = [first, second]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.jsonl"

            def review(a, b):
                path.write_bytes(b"".join(client.canonical(e)+b"\n" for e in (a, b)))
                return tail.read_events(path, schedule)

            self.assertEqual(review(closed, second), [closed, second])
            for mutation in (dict(reused=True), dict(failure_verified=False), dict(changed=False),
                             dict(error="http_200"), dict(status=422), dict(signature="1"*64),
                             dict(timing_ms=dict(timing, server=12.))):
                with self.subTest(fields=list(mutation)), self.assertRaises(tail.BAD_INPUT):
                    review(dict(closed, **mutation), second)
            with self.assertRaisesRegex(ValueError, "invalid request clock"):
                review(closed, dict(second, sent_ms=2001, end_ms=2012, status=200, error=None,
                                    changed=False, timing_ms=timing, reused=True))


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = cls.case = fixture.Replay()
        case.setUp()
        cls.addClassCleanup(case.doCleanups)
        audio = case.root / "recordings"
        audio.mkdir()
        case.manifest = make_manifest(audio, (9000, 9000, 9000))
        ctx, one, _ = make_owner(case.root / "baseline", "offline", 1)
        with redirect_stdout(io.StringIO()):
            assert fixture.offline(ctx, one, [case.manifest], time.monotonic_ns()) == 0
        cls.trial = case.root / "trial"
        case.ctx, case.one, case.sim = make_owner(cls.trial, "online", 4, run="live", capacity=48)
        case.output = cls.trial / "replay"
        case.opts.update(owner=case.ctx.run, output=case.output, manifest=case.manifest,
                         clients=4, audio_seconds=2, window_seconds=1, deadline_ms=1000, reference=ctx.run)
        with case.live():
            cls.original = case.replay()
        cls.misses = loopback_misses(cls.original, case.events(), 1000)
        cls.build = tail.recorded(fixture.ROOT)
        cls.args = SimpleNamespace(reference=ctx.run, manifest=case.manifest, expect_id=case.ctx.key,
                                   recorded_stage=fixture.ROOT, deadline_ms=1000, min_seconds=0,
                                   require_reply_proof=True)

    def review(self):
        return tail.trial(self.args, self.trial, self.build, ["init"])

    def launch(self, name, code, *extra):
        output = self.case.root / name
        result = subprocess.run([sys.executable, "-IBS", fixture.ROOT / "tools/audit_online_tail.py",
                                 "--reference", self.args.reference, "--manifest", self.args.manifest,
                                 "--expect-id", self.args.expect_id, "--trial", self.trial,
                                 "--deadline-ms", "1000", "--output", output, *extra], capture_output=True)
        self.assertEqual(result.returncode, code, result.stderr)
        claim = json.loads(result.stdout)
        self.assertEqual(claim, client.load(output / "online-audit.json"))
        self.assertEqual(claim["exit_code"], code)
        self.assertFalse(claim["production_approved"] or claim["stable_capacity_verified"])
        for file in output.glob("*.json"):
            for private in ("fixture0", "fixture1", "fixture2", str(self.case.root), '"ports"', '"owner_pid"'):
                self.assertNotIn(private, file.read_text())
        return claim["trials"]

    @contextmanager
    def corrupt(self, change):
        path = self.case.output / "events.jsonl"
        data = path.read_bytes()
        rows = self.case.events()
        change(rows)
        path.write_bytes(b"".join(client.canonical(row) + b"\n" for row in rows))
        try:
            with edit(self.case.output / "summary.json", lambda r: r.update(trace_sha256=client.digest(path))):
                yield
        finally:
            path.write_bytes(data)

    def test_intact_signatures_windows_and_whole_tail(self):
        self.assertTrue(self.build["proof"])
        checked = self.review()
        self.assertEqual(checked["reply_check"], "matched_delivered")
        self.assertEqual(checked["queue_capacity"], 48)
        self.assertEqual(checked["passed_windows"], 2-len({m["window_index"] for m in self.misses if not m["tail"]}))
        self.assertEqual(checked["tail_requests"], 4)
        d = checked["diagnostics"]
        self.assertEqual(d["wave_sizes"]["4"]["waves"], 4)
        self.assertEqual(d["total"]["planned"], 16)
        self.assertEqual(d["total"]["missed"], len(self.misses))
        self.assertEqual(d["parts"][-1]["index"], None)
        self.assertEqual(self.launch("good", 2 if self.misses else 0, "--require-reply-proof")[0]["status"],
                         "failed" if self.misses else "met_recorded_targets")

    def test_unmet_duration_and_duplicate_trials_do_not_count_as_stability(self):
        short = self.launch("too-short", 2 if self.misses else 3, "--min-seconds", "300")
        self.assertEqual(short[0]["evidence_gaps"], ["short_recording_horizon"])
        both = self.launch("duplicate", 2, "--trial", self.trial)
        self.assertEqual(len(both), 2)
        self.assertEqual(both[1]["phase"], "duplicate_trace")

    def test_rehash_cannot_hide_swaps_omissions_clock_or_deadline_changes(self):
        for change in (lambda rows: rows.reverse(), lambda rows: rows.pop(), lambda rows: rows.append(rows[-1]),
                       lambda rows: rows[2].update(lane=0), lambda rows: rows[0].update(on_time=not rows[0]["on_time"]),
                       lambda rows: rows[0].update(sent_ms=0.), lambda rows: rows[-1].update(tail=False),
                       lambda rows: rows[0].update(changed=True), lambda rows: rows[0].update(reused=False),
                       lambda rows: rows[0]["timing_ms"].update(backend=1000000.)):
            with self.corrupt(change), self.assertRaises(ValueError):
                self.review()

    def test_tampered_owner_queue_peak_window_claims_or_reply_proof(self):
        for item, mutate in (("live/ready.json", lambda r: r.update(queue_capacity=20)),
                             ("live/exit.json", lambda r: r["counts"].update(backend_rows=1)),
                             ("live/exit.json", lambda r: r.update(stopped_cleanly=False)),
                             ("live/exit.json", lambda r: r["stage_ms"].update(encoder_ms=1e30)),
                             ("replay/summary.json", lambda r: r.update(peak_queue=49)),
                             ("replay/summary.json", lambda r: r.update(reply_sha256="a"*64)),
                             ("replay/summary.json", lambda r: r.pop("reply_sha256")),
                             ("replay/summary.json", lambda r: r["audio_clock"]["tail"].update(on_time=-1)),
                             ("replay/summary.json", lambda r: r["drain"].update(verified_ms=-1.))):
            with edit(self.trial / item, mutate), self.assertRaises(ValueError):
                self.review()
        with edit(self.case.output / "summary.json", lambda r: r.pop("reply_sha256")):
            self.assertEqual(self.launch("tampered", 2)[0]["phase"], "reply_proof")

    def test_downgrading_both_files_cannot_erase_expected_aggregate(self):
        plan = self.case.output / "plan.json"
        def erase(summary):
            summary.pop("reply_proof")
            summary.pop("reply_sha256")
            summary["plan_sha256"] = client.digest(plan)
        with edit(plan, lambda p: p.pop("reply_proof")), edit(self.case.output / "summary.json", erase):
            with self.assertRaises((KeyError, ValueError)):
                self.review()

    def test_unverified_legacy_evidence_and_failure_positions(self):
        events = self.case.events()
        signatures = ["a"*64, "b"*64, "c"*64]
        events[0]["error"] = "http_429"
        expected = [None] + [signatures[e["index"]] for e in events[1:]]
        newer = dict(reply_sha256=client.identity(expected))
        self.assertEqual(tail.reply_proof({}, {}, events, signatures, False), "legacy_flags_only")
        self.assertEqual(tail.reply_proof({"reply_proof": client.REPLY_PROOF}, newer, events, signatures, True),
                         "matched_delivered")
        events[1]["error"] = "http_429"
        with self.assertRaises(ValueError):
            tail.reply_proof({"reply_proof": client.REPLY_PROOF}, newer, events, signatures, True)


class Shuffled(unittest.TestCase):
    def test_seeded_cli_real_loopback_and_reconstructed_trace(self):
        case = fixture.Replay()
        case.setUp()
        self.addCleanup(case.doCleanups)
        audio = case.root / "recordings"
        audio.mkdir()
        case.manifest = make_manifest(audio, (9000, 10000, 11000))
        ctx, one, _ = make_owner(case.root / "baseline", "offline", 1)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(fixture.offline(ctx, one, [case.manifest], time.monotonic_ns()), 0)
        path = case.root / "trial"
        case.ctx, case.one, case.sim = make_owner(path, "online", 4, run="live", capacity=48)
        case.output = path / "replay"
        with case.live():
            result = subprocess.run([sys.executable, "-BS", fixture.ROOT / "tools/replay_online.py",
                                     "--owner", case.ctx.run, "--expect-id", case.ctx.key, "--device", "cpu",
                                     "--engine", "eager", "--manifest", case.manifest, "--reference", ctx.run,
                                     "--clients", "4", "--audio-seconds", "2", "--window-seconds", "1",
                                     "--arrival-pattern", "shuffled", "--arrival-seed", "17", "--stop",
                                     "--deadline-ms", "1000", "--output", case.output], capture_output=True, timeout=30)
        self.assertIn(result.returncode, (0, 2), result.stderr)
        summary = client.load(case.output / "summary.json")
        self.assertEqual(summary, json.loads(result.stdout))
        misses = loopback_misses(summary, case.events(), 1000)
        self.assertEqual(result.returncode, 2 if misses else 0, result.stderr)
        args = SimpleNamespace(reference=ctx.run, manifest=case.manifest, expect_id=case.ctx.key,
                               recorded_stage=fixture.ROOT, deadline_ms=1000, min_seconds=0, require_reply_proof=True)
        report = tail.trial(args, path, tail.recorded(fixture.ROOT), ["inputs"])
        self.assertEqual(report["status"], "failed" if misses else "met_recorded_targets")
        self.assertEqual(report["diagnostics"]["total"]["missed"], len(misses))
        self.assertEqual(report["arrival_pattern"], "shuffled")
        self.assertEqual(report["arrival_seed"], 17)
        self.assertEqual(report["arrival_sha256"], "5f99c2cb925fc27b3a2505bc0c6c3c1dbb9fa91f0dee372411244dbd8d1f1dab")
        self.assertEqual(report["tail_requests"], 4)
        self.assertEqual(report["diagnostics"]["total"]["planned"], 16)


class PhysicalTiming(unittest.TestCase):
    """Host times constrain batch membership but do not prove row order."""
    def setUp(self):
        self.front = dict(mode="full", rows=3, computed_frames=9000, compact_rows=0, prepared_rows=0)
        self.execution = dict(accounting="matched", peak_queue=2, final_sha256="a"*64,
                              drain=dict(stop_ns=40_000_000, owner_exit_ms=1., observed_ms=2., verified_ms=3.),
                              frontend=self.front, physical_widths={"1":1, "2":1})
        self.owner = dict(execution_plan=dict(eager_frontend="full"), queue_timeout_ms=30000, batch_size=2,
                          ready_ns=1, exit_ns=41_000_000, counts={"accepted":3, "200":3}, calls=3,
                          physical_widths=self.execution["physical_widths"], frontend=self.front,
                          stage_ms=dict(features_ms=.5, transfer_ms=.5, encoder_ms=.5, decoder_ms=2.,
                                        output_ms=0., batch_ms=3.5))
        self.events = []
        for i, t in enumerate((10., 10., 20.)):
            event = client.event(None, i, i, 1600, t)
            event.update(ordinal=0, next_due_ms=t+100., owner_index=0, signature="b"*64, changed=False, reused=True,
                         status=200, error=None, sent_ms=t, end_ms=t+3.2, on_time=True, kept_pace=True, tail=False,
                         window_index=0, capture_start_ms=t-100., capture_crossed_boundary=False, completed_after_window=False,
                         timing_ms=dict(queue=1., backend=2., server=3.))
            self.events.append(event)

    def verify(self):
        tail.check_physical_timing(self.owner, self.events, self.execution, pool=True)

    def test_equal_nanoseconds_from_separate_batches_and_ambiguous_intervals(self):
        self.verify()
        # Overlapping client clocks on an overloaded CPU cannot disprove two equal-duration batches.
        for event in self.events:
            event.update(sent_ms=9., end_ms=30.)
        self.verify()
        self.owner["stage_ms"].update(batch_ms=4.5, decoder_ms=3.)
        with self.assertRaises(ValueError):
            self.verify()

    def test_outside_owner_clock_or_different_per_row_backend(self):
        for key, obj, value in (("backend", self.events[1]["timing_ms"], 0.),
                                ("backend", self.events[1]["timing_ms"], 1.9999),
                                ("backend", self.events[1]["timing_ms"], 2.00000001),
                                ("exit_ns", self.owner, 3_000_000),
                                ("batch_ms", self.owner["stage_ms"], 3.7),
                                ("encoder_ms", self.owner["stage_ms"], 2e30),
                                ("features_ms", self.owner["stage_ms"], -1.)):
            with self.subTest(key=key, value=value):
                prev = obj[key]
                obj[key] = value
                with self.assertRaises(ValueError):
                    self.verify()
                obj[key] = prev
        # The alleged single-row batch overlaps the two-row batch, even with all possible wire delays.
        self.events[2].update(sent_ms=11., end_ms=14.2)
        with self.assertRaises(ValueError):
            self.verify()

    def test_wait_failures_do_not_supply_model_rows(self):
        self.events[0].update(status=422, error="http_422", signature=None, failure_verified=True)
        del self.events[0]["changed"]
        self.verify()
        rejected = dict(self.events[0], status=429, error="http_429", timing_ms=dict(queue=0., backend=0., server=.1))
        self.events.append(rejected)
        self.verify()
        rejected["timing_ms"]["backend"] = .01
        with self.assertRaises(ValueError):
            self.verify()

    def test_unexpected_execution_metadata_cannot_be_republished(self):
        for item in (self.execution, self.execution["drain"], self.front, self.events[0],
                     self.events[1]["timing_ms"], self.owner["counts"], self.owner["stage_ms"]):
            item["other"] = "synthetic unrestricted text"
            with self.assertRaises(ValueError):
                self.verify()
            item.pop("other")
        self.events[0].update(error="unbounded note", status=None, signature=None)
        with self.assertRaises(ValueError):
            self.verify()


class Attribution(unittest.TestCase):
    def test_late_loopback_requires_timing_failure_and_rejects_other_failures(self):
        summary = dict(total=dict(planned=1, successful=1), accounting="matched", changed=0,
                       ok=False, issues=["audio_window_or_tail_failed"])
        row = dict(status=200, reused=True, changed=False, error=None, due_ms=500, next_due_ms=1050,
                   sent_ms=650, end_ms=1100, on_time=True, kept_pace=False)
        self.assertEqual(loopback_misses(summary, [row], 1000), [row])
        for broken in (dict(summary, ok=True), dict(summary, issues=[]), dict(summary, accounting="failed")):
            with self.assertRaises(AssertionError):
                loopback_misses(broken, [row], 1000)
        with self.assertRaises(AssertionError):
            loopback_misses(summary, [dict(row, status=429)], 1000)

    def test_reconstruct_legacy_default_and_reject_any_protocol_substitution(self):
        signed = [(i, str(i), "en", n, "-") for i, n in enumerate((9000, 10000, 11000))]
        legacy = dict(clients=4, audio_seconds=2, window_seconds=1)
        rows, info = tail.arrivals(signed, legacy, legacy, {"arrivals": False})
        self.assertEqual(info["arrival_pattern"], "cyclic")
        self.assertEqual(rows, client.audio_schedule(signed, 4, 2, 1))
        fields = client.arrival_binding(client.audio_schedule(signed, 4, 2, 1, "shuffled", 17), "shuffled", 17)
        current = dict(legacy, **fields)
        self.assertEqual(tail.arrivals(signed, current, current, {"arrivals": True})[1], fields)
        for newer, plan, result in [(False, current, current), (False, legacy, current), (True, legacy, legacy),
                                    (True, current, legacy), (True, dict(current, arrival_seed=29), current),
                                    (True, current, dict(current, arrival_sha256="f"*64)),
                                    (True, current, dict(current, arrival_version=None))]:
            with self.subTest(newer=newer, plan=plan), self.assertRaises(ValueError):
                tail.arrivals(signed, plan, result, {"arrivals": newer})

    def test_failure_groups_keep_rejections_late_delivery_pace_and_tails_separate(self):
        rows = client.audio_schedule([(0, "local", "en", 9600, "unused")], 4, 1, 1)
        for row in rows:
            row.update(sent_ms=row["due_ms"], end_ms=row["due_ms"] + 20,
                       error=None, status=200, changed=False, reused=True,
                       timing_ms=dict(queue=1., backend=3., server=5.))
        rows[0].update(error="http_429", status=429, failure_verified=True)
        rows[1].update(end_ms=rows[1]["due_ms"] + 750)
        rows[-1].update(end_ms=rows[-1]["due_ms"] + 650)
        rows[-2].update(changed=True)
        client.audio_windows(rows, 4, 1, 1, 700)
        result = tail.diagnostic(rows, 4, 9600)
        self.assertEqual(result["total"]["outcomes"], {"paced": 4, "late": 1, "behind_next_recording": 1,
                                                        "http_429": 1, "changed": 1})
        self.assertEqual(result["missed_at_full_arrival"], 4)
        first, last = result["missed_waves"]
        self.assertEqual(first["misses_per_listener"], [1, 1])
        self.assertEqual(last["cycle"], 2)
        self.assertTrue(last["tail"])
        self.assertIsNone(tail.diagnostic(rows, 4, 9600, "shuffled")["missed_waves"][-1]["cycle"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
