"""Independent client, real eager One and HTTP owners, deterministic simulated infer."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    index = sys.argv.index("--stage")
    ROOT = Path(sys.argv[index+1]).resolve(strict=True)
    del sys.argv[index:index+2]
APP = ROOT / "app"
sys.path[:0] = [str(APP if (APP / "core").is_dir() else ROOT), str(APP), str(APP / "kit/app"),
                str(ROOT / "tools")]
import replay_online as client
import serve142 as web
import calib813
import eager_backend
from eager_backend import offline, online
from online_owner_fixture import make_manifest, make_owner
from serving.eager import Owner

WATCHDOG = 10
PIN = "d"*64


@contextmanager
def simulated_install(ctx, sim, *, misses=0):
    # Exercise execute(), apply(), One and final publication. Substitute the
    # hardware loading and packing only. The gate is the live, mutable state.
    receipt, ctx.loaded = ctx.loaded, None
    ctx.require_tuned = not misses
    ctx.tuning = dict(profile=ctx.run.parent / "not-loaded", pin=PIN)

    def backend(active):
        active.loaded = receipt
        client.emit(active.run / "loaded.json", receipt)
        return sim

    def install(owner, profile, bound, *, expected_sha256):
        info = dict(status="int8", active=True, selected_layers=[0, 2], sha256=expected_sha256,
                    fingerprint="f"*64, hits=0, bypassed=0, fallback_count=0)
        owner._gate813 = SimpleNamespace(info=info)

        def count(queries, rows):
            key = "bypassed" if info["bypassed"] < misses else "hits"
            info[key] += 1

        owner.transform = count
        return info

    with patch.object(eager_backend, "backend", backend), patch.object(calib813, "install", install):
        yield


@contextmanager
def close_successful_replies(*ports, enabled=True):
    """Close after a complete, valid response on selected local test listeners."""
    if not enabled:
        yield
        return
    original = web.Handler.respond

    def respond(handler, status, data, close=False):
        if status == 200 and handler.server.server_port in ports and data.get("request_id"):
            close = True
        return original(handler, status, data, close)

    with patch.object(web.Handler, "respond", respond):
        yield


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = make_manifest(self.root)
        self.ctx, self.one, self.sim = make_owner(self.root, "online", 4)
        self.output = self.root / "replay"
        self.opts = dict(owner=self.ctx.run, manifest=self.manifest, output=self.output,
                         expect_id=self.ctx.key, device="cpu", engine="eager", clients=2, repeats=1,
                         interval_ms=0, timeout=WATCHDOG, stop=True, stop_timeout=WATCHDOG,
                         require_width=None, reference=None, calibration_sha256=None)

    @contextmanager
    def live(self, *, calibrated=False, misses=0):
        published = threading.Event()
        original_save = web.save

        def save(path, obj):
            original_save(path, obj)
            if path.name == "ready.json":
                published.set()

        if calibrated:
            self.ctx, self.one, self.sim = make_owner(self.root / "single", "online", None)
            self.ctx.run = self.opts["owner"] = self.ctx.run.parent / "live"
        fixture = simulated_install(self.ctx, self.sim, misses=misses) if calibrated else nullcontext()
        with fixture, patch.object(web, "save", save), redirect_stdout(io.StringIO()), ThreadPoolExecutor(1) as pool:
            if calibrated:
                service = pool.submit(eager_backend.execute, self.ctx, "online", [], [0, 0], web.now())
            else:
                service = pool.submit(online, self.ctx, self.one, [0, 0], web.now())
            try:
                if not published.wait(WATCHDOG):
                    if service.done():
                        service.result()
                    self.fail("owner did not become ready")
                yield json.loads((self.ctx.run / "ready.json").read_bytes())
            finally:
                if not service.done():
                    (self.ctx.run / "STOP").touch()
                self.assertEqual(service.result(WATCHDOG), 0)

    def reference(self, calibrated=False, repeats=1):
        ctx, one, sim = make_owner(self.root / "offline", "offline", None if calibrated else 2)
        with redirect_stdout(io.StringIO()):
            if calibrated:
                ctx.run = ctx.run.parent / "reference"
                with simulated_install(ctx, sim):
                    self.assertEqual(eager_backend.execute(ctx, "offline", [self.manifest]*repeats,
                                                          [], time.monotonic_ns()), 0)
            else:
                self.assertEqual(offline(ctx, one, [self.manifest], time.monotonic_ns()), 0)
        return ctx.run

    def replay(self, **options):
        return client.run(SimpleNamespace(**dict(self.opts, **options)))

    def events(self):
        return [json.loads(line) for line in (self.output / "events.jsonl").read_bytes().splitlines()]

    def test_shared_queue_is_bound_at_publication_and_shutdown(self):
        self.ctx, self.one, self.sim = make_owner(self.root / "wide", "online", 4, capacity=48)
        self.opts["owner"] = self.ctx.run
        with self.live() as ready:
            self.assertEqual(ready["queue_capacity"], 48)
            self.assertEqual(ready["execution_plan"]["queue_capacity"], 48)
            for tamper in (dict(queue_capacity=20), dict(queue_capacity=48.0), dict(batch_wait_ms=False),
                           dict(queue_timeout_ms=0)):
                with self.subTest(tamper=tamper), self.assertRaisesRegex(ValueError, "eager"):
                    client.verify_queue(dict(ready, **tamper))
            summary = self.replay(reference=self.reference())
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["queue_capacity"], 48)
        self.assertTrue(1 <= summary["peak_queue"] <= 48)

    def test_batch_wait_is_bound_to_plan_and_measured_without_forced_fill(self):
        self.ctx,self.one,self.sim = make_owner(self.root / "hold", "online", 4, wait_ms=2)
        self.opts["owner"] = self.ctx.run
        with self.live() as ready:
            self.assertEqual((ready["batch_wait_ms"],ready["execution_plan"]["batch_wait_ms"]),(2,2))
            with self.assertRaisesRegex(ValueError,"eager"):
                client.verify_queue(dict(ready,batch_wait_ms=0))
            summary = self.replay(reference=self.reference())
        self.assertTrue(summary["ok"])
        final = client.load(self.ctx.run / "exit.json")
        client.verify_queue(final)
        for k in ("fill_waits","fill_attempts","fill_ns"):
            with self.subTest(k=k), self.assertRaisesRegex(ValueError,"impossible"):
                client.verify_queue(dict(final,counts=dict(final["counts"],**{k:-1})))

    def test_changed_schedule_or_impossible_peak_invalidates_shutdown(self):
        original = client.load
        def tamper(path):
            record = original(path)
            if path.name == "exit.json":
                record["counts"]["peak_queue"] = 31
            return record
        with self.live(), patch.object(client, "load", tamper):
            summary = self.replay()
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["accounting"], "failed")

    def test_cli_all_pairs_actual_width_and_private_evidence(self):
        # Hold the first inference until at least two other rows are waiting.
        # This forces a physical batch without relying on thread timing.
        submitted = threading.Event()
        lock, count = threading.Lock(), 0
        original_submit = Owner.submit

        def submit(owner, *args):
            nonlocal count
            outcome = original_submit(owner, *args)
            with lock:
                count += int(outcome[0] == 0)
                if count >= 3:
                    submitted.set()
            return outcome

        def transform(queries, rows):
            if not submitted.wait(WATCHDOG):
                raise RuntimeError("clients did not make concurrent progress")

        self.sim.transform = transform
        reference = self.reference()
        with patch.object(Owner, "submit", submit), self.live():
            result = subprocess.run([sys.executable, "-B", "-S", str(ROOT / "tools/replay_online.py"),
                                     "--owner", str(self.ctx.run), "--expect-id", self.ctx.key,
                                     "--engine", "eager", "--device", "cpu", "--manifest", str(self.manifest),
                                     "--reference", str(reference), "--output", str(self.output), "--stop",
                                     "--clients", "4", "--repeats", "2", "--require-width", "2",
                                     "--timeout", str(WATCHDOG), "--stop-timeout", str(WATCHDOG)],
                                    capture_output=True, timeout=WATCHDOG*3)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary, json.loads((self.output / "summary.json").read_bytes()))
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["accounting"], "matched")
        self.assertEqual(summary["total"]["successful"], 12)
        self.assertEqual([m["successful"] for m in summary["listeners"]], [6, 6])
        self.assertEqual(summary["changed"], 0)
        self.assertEqual(summary["physical_widths"], {str(k): v for k, v in self.one.widths.items()})
        self.assertGreaterEqual(max(self.one.widths), 2)
        self.assertEqual(self.one.calls, 12)
        self.assertGreater(summary["complete_audio_x"], 0)
        events = self.events()
        self.assertEqual(len(events), 12)
        self.assertEqual([(e["pair"], e["side"]) for e in events], [(i//2, i%2) for i in range(12)])
        self.assertTrue(all(e["reused"] and e["status"] == 200 for e in events))
        for file in self.output.iterdir():
            payload = file.read_bytes()
            for field in (b"fixture0", b"test0.pcm", b"en 23", b'"tokens"', b'"text"', b'"pcm_sha256"'):
                self.assertNotIn(field, payload)

    def test_stop_detects_prior_traffic_and_keeps_planned_clock(self):
        with self.live():
            first = self.replay(stop=False, interval_ms=2)
            self.assertTrue(first["ok"])
            self.assertEqual(first["accounting"], "not_requested")
            self.assertIsNotNone(first["total"]["send_lag_ms"])
            self.assertEqual([e["due_ms"] for e in self.events()], [0, 0, 2, 2, 4, 4])
            self.assertFalse((self.ctx.run / "STOP").exists())
            second = self.replay(output=self.root / "repeat")
        self.assertFalse(second["ok"])
        self.assertEqual(second["accounting"], "failed")
        self.assertEqual(second["total"]["successful"], 6)
        self.assertIsNone(second["complete_audio_x"])

    def test_calibrated_cli_checks_each_call_against_plain_reference(self):
        reference = self.reference()
        with self.live(calibrated=True):
            result = subprocess.run([sys.executable, "-B", "-S", str(ROOT / "tools/replay_online.py"),
                                     "--owner", str(self.ctx.run), "--expect-id", self.ctx.key,
                                     "--engine", "eager", "--device", "cpu", "--manifest", str(self.manifest),
                                     "--reference", str(reference), "--output", str(self.output), "--stop",
                                     "--calibration-sha256", PIN, "--stop-timeout", str(WATCHDOG)],
                                    capture_output=True, timeout=WATCHDOG*3)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["physical_widths"], {"1": 6})
        self.assertEqual(summary["calibration_sha256"], PIN)
        self.assertIsNone(summary["reference_calibration_sha256"])
        self.assertEqual(summary["calibration"], dict(status="int8", fingerprint="f"*64,
                                                      selected_layers=[0, 2], hits=6, bypassed=0, fallback_count=0))
        self.assertNotIn("calibration", client.load(self.ctx.run / "loaded.json"))
        self.assertEqual(client.load(self.ctx.run / "applied.json")["hits"], 0)
        self.assertEqual(client.load(self.ctx.run / "calibration-final.json")["hits"], 6)

    def test_calibrated_reference_checks_every_repeat_and_all_final_counters(self):
        reference = self.reference(calibrated=True, repeats=2)
        with self.live(calibrated=True):
            trace = reference / "outputs/001.trace.json"
            saved = trace.read_bytes()
            data = json.loads(saved)
            data["rows"][1][6] = 500
            trace.write_text(json.dumps(data))
            with patch.object(client, "drive") as drive, self.assertRaises(ValueError):
                self.replay(reference=reference, calibration_sha256=PIN)
            drive.assert_not_called()
            trace.write_bytes(saved)
            outputs = reference / "outputs/001.jsonl"
            saved = outputs.read_bytes()
            rows = [json.loads(line) for line in saved.splitlines()]
            rows[0]["text"] += " changed"
            outputs.write_bytes(b"".join(client.canonical(row)+b"\n" for row in rows))
            with patch.object(client, "drive") as drive, self.assertRaisesRegex(ValueError, "diverged"):
                self.replay(reference=reference, calibration_sha256=PIN)
            drive.assert_not_called()
            outputs.write_bytes(saved)
            summary = self.replay(reference=reference, calibration_sha256=PIN)
        self.assertTrue(summary["ok"])
        self.assertEqual(summary["reference_calibration_sha256"], PIN)
        root = self.ctx.run
        evidence = client.load(root / "exit.json")
        path = root / "calibration-final.json"
        end = client.load(path)
        for mutation in (dict(hits=5), dict(hits=7), dict(hits=True), dict(bypassed=1), dict(bypassed=False),
                         dict(fallback_count=1), dict(status="native"), dict(active=False), dict(sha256="e"*64),
                         dict(fingerprint="b"*64), dict(selected_layers=[1, 3]), dict(selected_layers=[2, 0])):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                path.write_text(json.dumps(dict(end, **mutation)))
                client.verified_calibration(root, evidence, PIN)
        for malformed in (None, [], 1):
            with self.subTest(invalid=malformed), self.assertRaises(ValueError):
                path.write_text(json.dumps(malformed))
                client.verified_calibration(root, evidence, PIN)

    def test_full_http_success_with_one_calibration_bypass_fails_accounting(self):
        with self.live(calibrated=True, misses=1):
            summary = self.replay(calibration_sha256=PIN)
        self.assertEqual(summary["total"]["successful"], 6)
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["accounting"], "failed")
        self.assertEqual(summary["issues"], ["calibration_not_verified"])
        self.assertIsNone(summary["calibration"])
        self.assertIsNone(summary["complete_audio_x"])
        end = client.load(self.ctx.run / "calibration-final.json")
        self.assertEqual((end["hits"], end["bypassed"]), (5, 1))

    def test_calibration_requires_explicit_pin_stop_and_initial_match(self):
        with self.live(calibrated=True) as ready, patch.object(client, "drive") as drive:
            for options in ({}, dict(calibration_sha256="e"*64), dict(calibration_sha256=PIN.upper()),
                            dict(calibration_sha256=PIN, stop=False), dict(calibration_sha256=PIN, engine="direct")):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    self.replay(**options)
            root = self.ctx.run
            state = ready["bound_model"]["calibration"]
            for change in (dict(hits=1), dict(active=False), dict(fallback_count=False),
                           dict(selected_layers=[]), dict(selected_layers=[2, 2])):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    updated = dict(state, **change)
                    ready["bound_model"]["calibration"] = updated
                    (root / "applied.json").write_text(json.dumps(updated))
                    (root / "ready.json").write_text(json.dumps(ready))
                    self.replay(calibration_sha256=PIN)
            self.assertFalse((root / "STOP").exists())
        drive.assert_not_called()
        self.assertFalse(self.sim.inputs)

    def test_plain_replay_excludes_calibrated_or_stale_evidence(self):
        reference = self.reference(calibrated=True)
        with self.live() as ready, patch.object(client, "drive") as drive:
            with self.assertRaises(ValueError):
                self.replay(reference=reference)
            root = self.ctx.run
            with self.assertRaises(ValueError):
                self.replay(calibration_sha256=PIN)
            client.emit(root / "calibration-final.json", {})
            with self.assertRaises(ValueError):
                self.replay()
            state = client.load(reference / "applied.json")
            ready["bound_model"]["calibration"] = state
            client.emit(root / "applied.json", state)
            with self.assertRaises(ValueError):
                client.binding(root, ready, client.load(root / "loaded.json"), PIN)
        drive.assert_not_called()
        self.assertEqual(self.one.calls, 0)

    def test_partial_final_publication_waits_with_finite_budget(self):
        path = self.root / "partial.json"
        path.write_bytes(b'{"hits":')
        with patch.object(client, "time") as clock:
            clock.monotonic.return_value = 1
            clock.sleep.side_effect = lambda delay: path.write_bytes(b'{"hits":6}\n')
            client.wait_calibration(path, 2)
            clock.sleep.assert_called_once()
            clock.monotonic.return_value = 2
            with self.assertRaisesRegex(ValueError, "timed out"):
                client.wait_calibration(self.root / "absent.json", 2)
            alias = self.root / "alias.json"
            alias.symlink_to(path)
            with self.assertRaisesRegex(ValueError, "unsafe"):
                client.wait_calibration(alias, 2)

    def test_configured_width_does_not_count_as_a_physical_batch(self):
        only_one = threading.Lock()
        original = Owner.submit

        def serial(server, *args):
            with only_one:
                code, future = original(server, *args)
                if not code:
                    future.result(WATCHDOG)
                return code, future

        with self.live(), patch.object(Owner, "submit", serial):
            summary = self.replay(require_width=2)
        self.assertEqual(summary["configured_width"], 4)
        self.assertEqual(summary["physical_widths"], {"1": 6})
        self.assertEqual(summary["issues"], ["required_width_not_observed"])
        self.assertEqual(summary["accounting"], "matched")
        self.assertFalse(summary["ok"])

    def test_changed_input_after_planning_is_never_sent(self):
        original = client.read_request

        def read(row, path):
            if row["index"] == 1:
                raise ValueError("pcm_digest_changed")
            return original(row, path)

        with self.live(), patch.object(client, "read_request", read):
            summary = self.replay()
        self.assertEqual(self.one.calls, 4)
        self.assertEqual(summary["total"]["errors"], {"input_changed": 2})
        self.assertEqual(summary["total"]["planned"], 6)
        self.assertFalse(summary["ok"])

    def test_tampered_offline_reference_rejected_before_transmission(self):
        reference = self.reference()
        trace = reference / "outputs/000.trace.json"
        data = json.loads(trace.read_bytes())
        data["rows"][0][6] = 500
        trace.write_text(json.dumps(data))
        with self.live(), patch.object(client, "drive") as drive, self.assertRaises(ValueError):
            self.replay(reference=reference)
        drive.assert_not_called()
        self.assertEqual(self.one.calls, 0)

    def test_no_eos_and_text_changes_do_not_disappear_from_results(self):
        def transform(queries, rows):
            for query, row in zip(queries, rows):
                if query.pcm[0] == 23:
                    row["text"] += " changed"
                if query.pcm[0] == 24:
                    row["eos"] = False

        self.sim.transform = transform
        with self.live():
            summary = self.replay(reference=self.reference())
        self.assertFalse(summary["ok"])
        self.assertEqual(summary["accounting"], "matched")
        self.assertEqual(summary["total"]["planned"], 6)
        self.assertEqual(summary["total"]["errors"], {"http_422": 2})
        self.assertEqual(summary["changed"], 2)
        self.assertIsNone(summary["complete_audio_x"])

    def test_invalid_identity_stops_its_connection_but_retains_remaining_events(self):
        original = web.Handler.respond

        def respond(handler, status, data, close=False):
            if handler.server.server_port == ports[0] and data.get("request_id"):
                data = dict(data, request_id="wrong")
            return original(handler, status, data, close)

        with self.live() as ready, patch.object(web.Handler, "respond", respond):
            ports = ready["ports"]
            summary = self.replay()
        self.assertFalse(summary["ok"])
        self.assertEqual(self.one.calls, 4)
        self.assertEqual(summary["total"]["errors"], {"invalid_reply": 1, "not_sent": 2})
        self.assertEqual([e["status"] for e in self.events()], [200, 200, None, 200, None, 200])

    def test_close_is_not_followed_by_an_unverified_reconnection(self):
        with self.live() as ready, close_successful_replies(ready["ports"][1]):
            summary = self.replay()
        self.assertEqual(self.one.calls, 4)
        self.assertEqual(summary["total"]["errors"], {"connection_lost": 1, "not_sent": 2})
        self.assertEqual(summary["total"]["failure_timing"]["server_verified"], 1)
        closed, = [e for e in self.events() if e["error"] == "connection_lost"]
        self.assertTrue(client.closed_reply(closed))
        self.assertGreater(closed["timing_ms"]["backend"], 0)
        self.assertFalse(summary["ok"])

    def test_failed_health_on_one_side_sends_no_audio_to_either_side(self):
        original = web.Handler.respond

        def respond(handler, status, data, close=False):
            if handler.server.server_port == ports[1] and handler.command == "GET":
                data = dict(data, pid=data["pid"]+1)
            return original(handler, status, data, close)

        with self.live() as ready, patch.object(web.Handler, "respond", respond):
            ports = ready["ports"]
            summary = self.replay()
            self.assertFalse((self.ctx.run / "STOP").exists())
        self.assertEqual(self.one.calls, 0)
        self.assertEqual(summary["total"]["errors"], {"not_sent": 6})
        self.assertEqual(summary["accounting"], "unverified")

    def test_invalid_requests_fail_before_contacting_a_model(self):
        with self.live(), patch.object(client, "drive") as drive:
            for invalid in (dict(expect_id="lv3-"+"0"*64), dict(engine="direct"), dict(device="910B3"),
                            dict(clients=3), dict(clients=8), dict(stop=False, require_width=2),
                            dict(require_width=5), dict(interval_ms=float("nan")), dict(repeats=0)):
                with self.subTest(args=invalid), self.assertRaises(ValueError):
                    self.replay(**invalid)
            (self.root / "test0.pcm").write_bytes(b"\x01\x00"*4)
            with self.assertRaises(ValueError):
                self.replay()
        drive.assert_not_called()
        self.assertEqual(self.one.calls, 0)

    @patch.object(client, "check_deployment")
    def test_direct_report_checks_each_side_with_no_card(self, check_deployment):
        ready = dict(pid=123, model=self.ctx.key, execution_plan={"engine": "direct"},
                     bound_model={"probe_sha256": "b"*64}, mode="DEXQ", release="AscendVox", active=5)
        events = [dict(side=s, status=200) for s in [0, 0, 1]]
        for i, responses in enumerate(([2, 1], [1, 2])):
            root = self.root / f"direct{i}"
            root.mkdir()
            counts = [{"accepted": n, "200": n} for n in responses]
            report = dict(ready, stopped_cleanly=True, drained=True, failed=None, errors=[],
                          handled=3, responses=counts, model_cleanup="closed")
            (root / "exit.json").write_text(json.dumps(report))
            if i == 0:
                self.assertEqual(client.drain(root, ready, events, 1), ({}, None))
            else:
                with self.assertRaises(ValueError):
                    client.drain(root, ready, events, 1)
        self.assertEqual(check_deployment.call_count, 2)

    def test_http_launch_failure_invalidates_a_dedicated_run(self):
        with self.assertRaisesRegex(ValueError, "response went missing"):
            client.reconcile({"accepted": 1, "200": 1, "worker_start_failed": 1}, [dict(status=200)])

    def test_registered_tiny_uses_wsp_id_on_both_listeners(self):
        self.ctx, self.one, self.sim = make_owner(self.root / "tiny", "online", 2, tiny=True)
        self.assertEqual(self.ctx.geom.family(), "tiny")
        with self.live(), self.subTest(key=self.ctx.key):
            summary = self.replay(owner=self.ctx.run, expect_id=self.ctx.key)
        self.assertTrue(summary["ok"])
        self.assertTrue(summary["model_id"].startswith("wsp-"))
        self.assertEqual([side["successful"] for side in summary["listeners"]], [3, 3])


if __name__ == "__main__":
    unittest.main()
