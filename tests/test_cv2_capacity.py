"""Small synthetic timelines and a loopback-only streaming service. No models required."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import sleep
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.tts import MS, SECOND, PCMPlayback, Trial
from tools import cv2_capacity as cap

SOUND = b"\x00\x10" * 480
SILENT = b"\0" * 960


def plan(**options):
    p = dict(fixture_sha256="a" * 64, workload_sha256="b" * 64, inputs=1,
             unique_inputs=1, levels=[1.], workers=2, repeat=120, rounds=2, warmup=1,
             window_s=30, buffer_ms=20, max_audio_s=10, signal_dbfs=-45, timeout=5.)
    return dict(p, **options)


def simulate(p, level=1., *, latency_ms=100, bad=None, slow=(), queue=None, drain=False):
    count = p["inputs"] * p["repeat"]
    trials = []
    for i in range(count):
        due = int(i * SECOND / level)
        sent = due + (queue(i) if queue else 0) * MS
        first = sent + (1900 if i in slow else latency_ms) * MS
        if bad == "error" and i == 0:
            trials.append(Trial(due, sent, first, error="private message"))
            continue
        player = PCMPlayback(24000, p["buffer_ms"])
        player.receive(first, SILENT if bad == "quiet" and i == 0 else SOUND)
        if bad == "stall" and i == 0:
            first += 70 * MS
            player.receive(first, SOUND)
        end = first + (20 * SECOND if drain and i == count - 1 else 0)
        trials.append(player.finish(due, sent, end))
    return cap.summarize(p, trials, 0, int(count * SECOND / level))


def assess(p, runs, **policy):
    return cap.assess(p, runs, dict(cap.DEFAULTS, **policy), 12.)


def invoke(*args):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = cap.main(list(map(str, args)))
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


class Capacity(unittest.TestCase):
    def test_bidirectional_contiguous_envelope_and_no_pooling(self):
        p = plan(levels=[1., 2., 3.], repeat=300)
        expected = [1, 2, 3, 3, 2, 1]
        self.assertEqual([v for _, _, v in cap.schedule(p)], expected)
        runs = [simulate(p, level, bad="error" if i == 4 else None) for i, level in enumerate(expected)]
        verdict = assess(p, runs)
        first, second, third = verdict["levels"]
        self.assertEqual(verdict["highest_contiguous_candidate"], 1)
        self.assertEqual((first["status"], second["status"], third["status"]),
                         ("candidate", "rejected", "candidate"))
        self.assertEqual([x["measurement_index"] for x in second["passes"]], [1, 4])
        self.assertEqual(second["completed"], 599)
        self.assertEqual(second["passes"][1]["failed"], ["request_errors"])
        self.assertAlmostEqual(first["audio_s_per_s"], .02)
        self.assertAlmostEqual(first["cost_per_trimmed_hour"], 600.)
        self.assertNotIn("private", json.dumps(runs))

    def test_window_and_schedule_checks(self):
        p = plan()
        good = simulate(p)
        cases = [
            (simulate(p, bad="quiet"), "low_energy"),
            (simulate(p, bad="error"), "request_errors"),
            (simulate(p, bad="stall"), "stall"),
            (simulate(p, drain=True), "drain"),
            (simulate(p, queue=lambda i: 60 if i >= 90 else 0), "queue_growth"),
            (simulate(p, queue=lambda i: 120), "queue"),
            (simulate(p, slow=(110, 111)), "ttfa"),
        ]
        self.assertEqual(cases[-1][0]["ttfa_ms"]["p95"], 100.)
        self.assertEqual(cases[-1][0]["windows"][-1]["ttfa_p95_ms"], 1900.)
        for row, code in cases:
            with self.subTest(code=code):
                r = assess(p, [good, row])
                self.assertIsNone(r["highest_contiguous_candidate"])
                self.assertIn(code, r["levels"][0]["failed"])
        self.assertAlmostEqual(cases[3][0]["wall_s"], 139.1)
        self.assertAlmostEqual(cases[3][0]["drain_s"], 19.1)
        r = assess(p, [good, good], max_signal_ms=90.)
        self.assertEqual(r["levels"][0]["failed"], ["signal"])

    def test_insufficient_never_becomes_long_term_evidence(self):
        for p, code in [(plan(rounds=1), "unpaired_rounds"), (plan(rounds=3), "unpaired_rounds"),
                        (plan(repeat=95), "signal_count"), (plan(window_s=10), "window_coverage"),
                        (plan(levels=[2.]), "arrival_span")]:
            with self.subTest(code=code):
                verdict = assess(p, [simulate(p, p["levels"][0])] * p["rounds"])
                self.assertIsNone(verdict["highest_contiguous_candidate"])
                self.assertEqual(verdict["levels"][0]["status"], "insufficient")
                self.assertIn(code, verdict["levels"][0]["insufficient"])
        self.assertRaises(ValueError, assess, plan(), [], min_count=1)
        self.assertRaises(ValueError, assess, plan(), [], max_queue_ms=float("nan"))

    def test_closed_loop_realtime_and_occupancy(self):
        p = plan(workers=None, levels=[2], repeat=240)
        def closed(duration_ms, audio_s):
            trials = []
            for i in range(240):
                due = i * SECOND // 2
                player = PCMPlayback(24000, 20)
                player.receive(due + MS, SOUND)
                result = player.finish(due, due, due + duration_ms * MS)
                result.metrics.update(audio_s=audio_s, trimmed_audio_s=audio_s)
                trials.append(result)
            row = cap.summarize(p, trials, 0, None)
            return assess(p, [row, row])["levels"][0]

        good = closed(1000, 1.1)
        self.assertEqual(good["status"], "candidate")
        self.assertIsNone(good["drain_max_s"])
        self.assertIn("below_realtime", closed(1000, .8)["failed"])
        under = closed(550, 1.1)
        self.assertEqual(under["peak_in_flight"], 2)
        self.assertIn("unreached_concurrency", under["insufficient"])

    def test_corrupt_or_unbounded_evidence_rejected(self):
        p = plan()
        good = simulate(p)
        for key, value in (("completed", True), ("peak_in_flight", 99), ("wall_s", float("nan")),
                           ("audio_s", -1), ("errors", {"secret": 2}), ("windows", []),
                           ("drain_s", 1.), ("trimmed_audio_s", 100.), ("arrival_span_s", 200.)):
            with self.subTest(key=key):
                self.assertRaises(ValueError, assess, p, [good, dict(good, **{key: value})])
        for changes in [dict(workers=33), dict(warmup=0), dict(levels=[2., 1.]), dict(levels=[1., 1.]),
                        dict(levels=[float("nan")]), dict(repeat=9000), dict(rounds=8, repeat=7000),
                        dict(levels=[.01], repeat=1000), dict(signal_dbfs=-121), dict(timeout=0)]:
            self.assertRaises(ValueError, cap.validate_plan, dict(p, **changes))
        broken = deepcopy(good)
        broken["windows"][1]["start_s"] = 0
        self.assertRaises(ValueError, assess, p, [good, broken])
        broken = deepcopy(good)
        broken["windows"][1]["queue_p95_ms"] = 1000
        self.assertRaises(ValueError, assess, p, [good, broken])
        self.assertRaises(ValueError, assess, p, [good])

    def test_empty_responses_stop_ladder_and_no_zero_cost(self):
        p = plan(levels=[1., 2.])
        failed = [Trial(i * SECOND, i * SECOND, i * SECOND + MS, error="http_429") for i in range(120)]
        row = cap.summarize(p, failed, 0, 120 * SECOND)
        verdict = assess(p, [row])
        self.assertTrue(verdict["stopped_early"])
        self.assertEqual(row["errors"], {"http_429": 120})
        self.assertIsNone(verdict["levels"][0]["cost_per_trimmed_hour"])
        self.assertEqual(verdict["levels"][1]["status"], "insufficient")
        self.assertRaises(ValueError, assess, p, [row, simulate(p, 2.)])

    def test_offline_report_rebuilds_the_ranking_and_omits_cached_text(self):
        from tools import cv2_report
        p = plan()
        with TemporaryDirectory() as folder:
            saved = []
            for latency in (100, 90):
                payload = dict(schema=cap.SCHEMA, conditions=p, measurements=[simulate(p, latency_ms=latency)] * 2,
                               policy=cap.DEFAULTS, hourly_cost=None)
                source = Path(folder) / f"private-{latency}.json"
                saved.append(source)
                record = dict(payload, digest=cap.fingerprint(payload), assessment="private", comparison="private",
                              quality_approved=False, stable_capacity_claimed=False)
                source.write_text(json.dumps(record))
            result = cv2_report.review(saved[1], saved[0])
            self.assertEqual(result["comparison"]["levels"][0]["worst_ttfa_p95_ms_delta"], -10)
            self.assertEqual(result["assessment"]["levels"][0]["completed"], 240)
            page = cv2_report.page(result, "zh", "A&B </script> test").decode()
            self.assertNotIn("private", page)
            self.assertNotIn("A&B </script>", page)
            self.assertIn('lang="zh"', page)
            self.assertIn("script-src 'sha256-", page)
            self.assertNotIn("@DATA@", page)


class Service(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        with self.server.lock:
            self.server.calls += 1
            status = next(self.server.sequence, "ok")
        if self.headers.get_all("Authorization", []) != self.server.expected_auth:
            status = "unauthorized"
        if status in ("unauthorized", "forbidden", "redirect"):
            self.send_response({"unauthorized": 401, "forbidden": 403, "redirect": 307}[status],
                               "private diagnostic")
            if status == "redirect":
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/v1/tts")
            self.send_header("Connection", "close")
            self.end_headers()
            return
        if status in ("busy", "overload"):
            self.send_response(429 if status == "busy" else 503)
            self.send_header("Connection", "close")
            self.end_headers()
            return
        if status == "delay":
            sleep(.025)
        self.send_response(200)
        self.send_header("Content-Type", "audio/pcm")
        self.send_header("X-Sample-Rate", "24000")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        body = SILENT if status == "quiet" else SILENT + SOUND
        packet = b"%x\r\n" % len(body) + body + b"\r\n"
        self.wfile.write(packet + (b"" if status == "truncate" else b"0\r\n\r\n"))


class Endpoint(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "private-workload"
        self.path.write_text('{"text":"private content","voice":"private speaker","stream":true,"seed":5}')
        server = self.server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
        server.sequence = iter(())
        server.expected_auth = []
        server.calls, server.lock = 0, Lock()
        thread = Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 1.)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/v1/tts"
        self.args = ["run", self.path, "--fixture-id", "private fixture", "--url", self.url,
                     "--rates", "20", "--workers", "1", "--repeat", "2", "--timeout", "2"]

    def authenticated(self):
        path = self.path.with_name("private-file")
        path.write_bytes(b"private-synthetic-value\r\n")
        path.chmod(0o600)
        self.server.expected_auth = ["Bearer private-synthetic-value"]
        return path

    def checked(self, *args):
        code, out, err = invoke(*args)
        for hidden in ("private", str(self.path.parent), "Authorization", "Bearer", "token_file"):
            self.assertNotIn(hidden, out + err)
        return code, out, err

    def test_real_duplex_mixed_with_whole_sentences(self):
        from serving.tts import TTSHTTPServer

        texts = []

        class Speech:
            sample_rate = 24000

            def list_available_spks(self):
                return ["demo"]

            def synthesize(self, text, **options):
                parts = [text] if isinstance(text, str) else text
                captured = []
                for part in parts:
                    captured.append(part)
                    yield b"\x00\x10" * 960
                texts.append((captured, options["seed"]))

        args = dict(voice="demo", mode="cross_lingual", stream=True, seed=17)
        parts = ["Your refund is GH", "₵35.", "50."]
        live = dict(args, text=parts, interval_ms=5)
        whole = dict(args, text="Done.")
        self.path.write_text(json.dumps(live) + "\n" + json.dumps(whole))
        cred = self.authenticated()
        with (TTSHTTPServer(Speech(), port=0, token_file=cred, concurrency=3) as server,
              patch.object(cap.duplex, "_token", wraps=cap.duplex._token) as reader):
            thread = Thread(target=server.serve_forever, args=(.01,), daemon=True)
            thread.start()
            try:
                rc, data, err = self.checked("run", self.path, "--url", f"http://127.0.0.1:{server.server_port}/v1/tts",
                                             "--token-file", cred, "--fixture-id", "private fixture",
                                             "--concurrency", "1", "--repeat", "1", "--rounds", "1", "--timeout", "3")
            finally:
                server.shutdown()
                thread.join(2)
        self.assertEqual((rc, err), (1, ""))
        reader.assert_called_once_with(cred)
        self.assertNotIn("refund", data)
        run, = json.loads(data)["measurements"]
        self.assertEqual((run["completed"], run["errors"]), (2, {}))
        self.assertAlmostEqual(run["audio_s"], .16)
        self.assertEqual(texts, [(parts, 17), (parts, 17), (["Done."], 17)])

    def test_live_workload_covers_arrival_timing_in_digest(self):
        row = dict(text=["Send", " money."], voice="demo", mode="cross_lingual", stream=True, seed=17)
        self.path.write_text(json.dumps(dict(row, interval_ms=50)))
        first = cap.workload(self.path)
        self.path.write_text(json.dumps(dict(row, interval_ms=200)))
        self.assertNotEqual(first, cap.workload(self.path))
        for bad in (row, dict(row, interval_ms=True), dict(row, interval_ms=3, text=["Hi", ""])):
            self.path.write_text(json.dumps(bad))
            self.assertRaises(ValueError, cap.workload, self.path)

    def test_authenticated_warmup_every_measurement_and_offline_replay(self):
        # The credential is transport-only. Old plans and their digests still
        # work, and offline reassessment requires neither the file nor a server.
        path = self.authenticated()
        with patch.object(cap.duplex, "_token", wraps=cap.duplex._token) as reader:
            rc, data, err = self.checked(*self.args, "--token-file", path)
            reader.assert_called_once_with(path)
        self.assertEqual((rc, err, self.server.calls), (1, "", 5))
        report = json.loads(data)
        self.assertEqual(report["schema"], "cv2-capacity-v1")
        self.assertTrue(all(row["completed"] == 2 and not row["errors"] for row in report["measurements"]))
        saved = self.path.with_name("saved")
        saved.write_text(data)
        path.unlink()
        original_run = cap.run

        def legacy(opts):
            del opts.token_file  # options supplied by callers predating this switch
            return original_run(opts)

        with patch.object(cap.duplex, "_token", side_effect=AssertionError("unexpected file read")):
            rc, replay, err = self.checked("replay", saved)
            self.assertEqual((rc, err, self.server.calls), (1, "", 5))
            self.assertEqual(json.loads(replay), report)
            self.assertEqual(self.checked("replay", saved, "--token-file", path)[0], 2)
            self.server.expected_auth = []
            with patch.object(cap, "run", legacy):
                rc, fresh, err = self.checked(*self.args, "--compare", saved)
        self.assertEqual((rc, err, self.server.calls), (1, "", 10))
        fresh = json.loads(fresh)
        self.assertEqual(fresh["conditions"], report["conditions"])
        self.assertEqual(fresh["comparison"]["baseline_digest"], report["digest"])

    def test_authenticated_closed_loop_and_warmup_or_stage_refusal(self):
        path = self.authenticated()
        args = ("run", self.path, "--url", self.url.replace("127.0.0.1", "localhost"), "--fixture-id", "closed",
                "--concurrency", "2", "--repeat", "2", "--rounds", "2", "--timeout", "2")
        rc, data, err = self.checked(*args, "--token-file", path)
        self.assertEqual((rc, err, self.server.calls), (1, "", 5))
        self.assertEqual(json.loads(data)["assessment"]["levels"][0]["completed"], 4)
        self.server.sequence = iter(["ok", "forbidden", "forbidden"])
        rc, data, err = self.checked(*args, "--token-file", path)
        self.assertEqual((rc, err, self.server.calls), (1, "", 8))
        report = json.loads(data)
        self.assertTrue(report["assessment"]["stopped_early"])
        self.assertEqual(report["measurements"][0]["errors"], {"http_4xx": 2})
        self.server.sequence = iter(["forbidden", "redirect"])
        for expected in ("authentication", "warmup"):
            rc, out, err = self.checked(*args, "--token-file", path)
            self.assertEqual((rc, out), (2, ""))
            self.assertIn(expected, err)
        path.write_bytes(b"private-wrong")
        for extra in ((), ("--token-file", path)):
            rc, out, err = self.checked(*args, *extra)
            self.assertEqual((rc, out), (2, ""))
            self.assertIn("authentication", err)
        self.assertEqual(self.server.calls, 12)  # one warmup each, no redirects or retries

    def test_invalid_files_and_disallowed_targets_never_send(self):
        path = self.path.with_name("private-file")
        self.assertEqual(self.checked(*self.args, "--token-file", path)[0], 2)
        self.assertEqual(self.checked(*self.args, "--token-file", path.parent)[0], 2)
        for invalid in (b"", b" \n", b"private value", b"private\xff", b"private\r\nX-Test: value", b"a"*4097):
            path.write_bytes(invalid)
            rc, out, err = self.checked(*self.args, "--token-file", path)
            self.assertEqual((rc, out), (2, ""))
            self.assertIn("invalid token file", err)
        path = self.authenticated()
        cls, host, port, route = cap.local_target(self.url)
        with patch.object(cap.duplex, "_token", side_effect=AssertionError("unexpected file read")), \
             patch.object(cap.tts, "request", side_effect=AssertionError("unexpected connection")):
            for target in ((cls, "remote.invalid", port, route), (cls, host, port, "/other"),
                           (object(), host, port, route), (cls, host, 0, route)):
                self.assertRaises(ValueError, cap.collect, plan(), [b"{}"], target, token_file=path)
            rc, out, _ = self.checked(*self.args, "--token-file", path, "--url", "http://remote.invalid:80/v1/tts")
            self.assertEqual((rc, out), (2, ""))
        self.assertEqual(self.server.calls, 0)

    def test_live_and_replay_do_not_emit_content(self):
        rc, data, err = invoke(*self.args)
        self.assertEqual((rc, err), (1, ""))
        self.assertNotIn("private", data)
        self.assertNotIn(self.url, data)
        report = json.loads(data)
        self.assertFalse(report["stable_capacity_claimed"] or report["quality_approved"])
        self.assertEqual(self.server.calls, 5)
        self.assertEqual(report["assessment"]["levels"][0]["completed"], 4)
        self.assertIsNone(report["assessment"]["highest_contiguous_candidate"])
        for r in report["measurements"]:
            self.assertGreaterEqual(r["first_signal_play_ms"]["p95"] - r["ttfa_ms"]["p95"], 19.9999)
            self.assertAlmostEqual(r["trimmed_audio_s"], .04)
        saved = self.path.with_name("report")
        report["assessment"] = {"private": "forged approval"}
        saved.write_text(json.dumps(report))
        with patch.object(cap.tts, "measure", side_effect=AssertionError("unexpected network call")), \
             patch.object(cap.tts, "request", side_effect=AssertionError("unexpected network call")):
            rc, replay, err = invoke("replay", saved, "--max-signal-ms", "0", "--hourly-cost", "2")
        self.assertEqual((rc, err), (1, ""))
        self.assertNotIn("private", replay)
        row = json.loads(replay)["assessment"]["levels"][0]
        self.assertIn("signal", row["failed"])
        self.assertGreater(row["cost_per_trimmed_hour"], row["cost_per_audio_hour"])
        self.assertEqual(invoke("replay", saved, "--compare", saved)[0], 2)
        self.assertEqual(invoke(*self.args, "--fixture-id", "different", "--compare", saved)[0], 2)
        self.assertEqual(self.server.calls, 5)
        report["measurements"][0]["completed"] = 1
        saved.write_text(json.dumps(report))
        self.assertEqual(invoke("replay", saved)[0], 2)

    def test_actual_overload_quiet_and_truncation(self):
        self.server.sequence = iter(["ok", "busy", "overload"])
        rc, data, err = invoke(*self.args)
        self.assertEqual((rc, err, self.server.calls), (1, "", 3))
        report = json.loads(data)
        self.assertTrue(report["assessment"]["stopped_early"])
        self.assertEqual(report["measurements"][0]["errors"], {"http_429": 1, "http_5xx": 1})
        self.server.sequence = iter(["ok", "quiet", "truncate"])
        rc, data, err = invoke(*self.args)
        self.assertEqual((rc, err), (1, ""))
        row = json.loads(data)["measurements"][0]
        self.assertEqual((row["completed"], row["low_energy_streams"]), (1, 1))
        self.assertEqual(row["errors"], {"invalid_response": 1})
        self.server.sequence = iter(["busy"])
        self.assertEqual(invoke(*self.args)[0], 2)

    def test_fixed_rate_retains_late_requests_and_drain(self):
        self.server.sequence = iter(["ok"] + ["delay"] * 4)
        rc, data, err = invoke(*self.args, "--rates", 250, "--rounds", 1, "--repeat", 4,
                               "--max-queue-ms", 10)
        self.assertEqual((rc, err, self.server.calls), (1, "", 5))
        report = json.loads(data)
        measured = report["measurements"][0]
        self.assertEqual(measured["scheduled"], measured["completed"])
        self.assertGreater(measured["client_queue_ms"]["p95"], 40)
        self.assertGreater(measured["drain_s"], .06)
        rejected = report["assessment"]["levels"][0]["failed"]
        self.assertIn("drain", rejected)
        self.assertIn("queue", rejected)

    def test_reject_before_sending(self):
        for url in ("http://remote.invalid:80/v1/tts", "https://localhost:80/v1/tts",
                    self.url + "?private", self.url + "#private", self.url.replace("v1/tts", "other"),
                    self.url.replace("127.0.0.1", "private@127.0.0.1"), self.url + "\n"):
            rc, out, err = invoke(*self.args, "--url", url)
            self.assertEqual((rc, out), (2, ""))
            self.assertNotIn("private", err)
        self.assertEqual(cap.local_target("http://localhost:1234/v1/tts")[1], "127.0.0.1")
        self.assertEqual(cap.local_target("http://[::1]:1234/v1/tts")[1], "::1")
        self.assertEqual(invoke(*self.args, "--repeat", "12000")[0], 2)
        self.assertEqual(invoke(*self.args, "--max-queue-ms", "inf")[0], 2)
        self.assertEqual(invoke(*self.args, "--workers", "private")[0], 2)
        for content in [b'{"text":"private","text":"a"}', b'{"text":"private","stream":true}',
                        b"private", b'[1]', b'{"text":"private","stream":false,"seed":1}', b'x' * 65537]:
            self.path.write_bytes(content)
            rc, out, err = invoke(*self.args)
            self.assertEqual((rc, out), (2, ""))
            self.assertNotIn("private", err)
        self.assertEqual(self.server.calls, 0)

    def test_reassessment_and_fair_comparison_from_aggregates(self):
        p = plan()
        paths = []
        for run, latency in enumerate((100, 90)):
            payload = dict(schema=cap.SCHEMA, conditions=p, measurements=[simulate(p, latency_ms=latency)] * 2,
                           policy=cap.DEFAULTS, hourly_cost=12 - run * 3)
            path = self.path.with_name(str(run))
            path.write_text(json.dumps(dict(payload, digest=cap.fingerprint(payload), assessment=None,
                                            comparison=None, quality_approved=False, stable_capacity_claimed=False)))
            paths.append(path)
        rc, out, err = invoke("replay", paths[1], "--compare", paths[0])
        self.assertEqual((rc, err), (0, ""))
        delta = json.loads(out)["comparison"]["levels"][0]
        self.assertEqual(delta["worst_ttfa_p95_ms_delta"], -10)
        self.assertEqual([p["signal_p95_delta_ms"] for p in delta["paired"]], [-10, -10])
        self.assertAlmostEqual(delta["cost_per_trimmed_hour_ratio"], .75)
        rc, out, err = invoke("replay", paths[1], "--compare", paths[0], "--max-ttfa-ms", "95")
        self.assertEqual(rc, 0)
        delta = json.loads(out)["comparison"]["levels"][0]
        self.assertEqual(delta["baseline"], "rejected")
        self.assertNotIn("worst_ttfa_p95_ms_delta", delta)
        self.assertEqual(self.server.calls, 0)


if __name__ == "__main__":
    unittest.main()
