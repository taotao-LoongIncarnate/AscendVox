"""Deterministic speech metrics and a loopback-only HTTP transport fixture."""
from contextlib import redirect_stdout
from copy import deepcopy
import http.server
import io
import json
from pathlib import Path
from random import Random
import struct
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
import wave

PACKAGES = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    arg = sys.argv.index("--stage")
    PACKAGES = Path(sys.argv[arg+1]).resolve(strict=True) / "app"
    del sys.argv[arg:arg+2]
sys.path.insert(0, str(PACKAGES))
from benchmarks import tts
from evaluation.tts import MS, SECOND, PCMPlayback, Playback, Trial, ranks, summary
from evaluation.tts_quality import cosine, evaluate, main, waveform


class Timing(unittest.TestCase):
    def test_threshold_and_multiple_stalls(self):
        clock = Playback(24000, 80)
        for t, n in [(10, 960), (30, 960), (130, 240), (171, 240)]:
            clock.receive(t*MS, n)
        t = clock.finish(0, 5*MS, 210*MS)
        self.assertEqual(t.metrics, {
            "audio_s": .1, "first_pcm_ms": 10, "ttfa_ms": 30, "max_gap_ms": 100,
            "stall_ms": 51, "max_stall_ms": 31, "stalls": 2,
            "eof_tail_ms": 39, "complete_ms": 210, "rtf": 2.1})
        report = summary([t], 0, max_ttfa_ms=30, max_stall_ms=50)
        self.assertEqual(report["qualified"], 0)
        self.assertEqual(report["client_queue_ms"]["p95"], 5)

    def test_no_stall_on_time_or_after_audio(self):
        clock = Playback(24000, 0)
        clock.receive(0, 240)
        clock.receive(10*MS, 240)
        m = clock.finish(0, 0, SECOND).metrics
        self.assertEqual((m["ttfa_ms"], m["stalls"], m["eof_tail_ms"]), (0, 0, 990))
        short = Playback(24000, 80)
        short.receive(MS, 100)
        self.assertEqual(short.finish(0, 0, 5*MS).metrics["ttfa_ms"], 5)

    def test_windows_and_drain(self):
        clock = Playback(24000, 80)
        clock.receive(MS, 24000)
        good = clock.finish(0, 0, 10*MS)
        late = Trial(SECOND, 2*SECOND, 3*SECOND, error="TimeoutError")
        result = summary([good, late], 0, schedule_end=2*SECOND, window_s=1, hourly_cost=10)
        self.assertEqual((result["scheduled"], result["qualified"], result["completed"]), (2, 1, 1))
        self.assertEqual(result["windows"][1]["ttfa_p95_ms"], None)
        self.assertEqual(result["errors"], {"TimeoutError": 1})
        self.assertEqual(result["drain_s"], 1)
        self.assertEqual(result["peak_in_flight"], 1)
        self.assertAlmostEqual(result["mean_in_flight"], 1.01/3)
        self.assertEqual(result["audio_s_per_s"], 1/3)
        self.assertEqual(result["cost_per_audio_hour"], 30)
        self.assertEqual(summary([good], 0, schedule_end=SECOND)["wall_s"], 1)
        self.assertIsNone(summary([late], 0, hourly_cost=10)["cost_per_audio_hour"])
        self.assertEqual(ranks(range(1, 21)), {"p50": 10, "p95": 19, "p99": 20, "p100": 20})

    def test_refuse_invalid_input(self):
        p = Playback(24000, 0)
        self.assertRaises(ValueError, p.finish, 0, 1, 2)
        self.assertRaises(ValueError, p.receive, 0, 0)
        p.receive(10, 1)
        self.assertRaises(ValueError, p.receive, 9, 1)
        self.assertRaises(ValueError, p.finish, 0, 0, 9)
        self.assertRaises(ValueError, Playback, 0, 1)
        self.assertRaises(ValueError, summary, [], 0)
        self.assertRaises(ValueError, summary, [Trial(1, 1, 1, error="e")], 1)

    def test_fixed_rate_includes_late_submission(self):
        now = 17

        def slow(body, *, due, capture):
            nonlocal now
            sent = now
            now += 2*SECOND
            return Trial(due, sent, now, error="slow")

        with patch.object(tts, "perf_counter_ns", lambda: now), patch.object(tts, "request", slow):
            trials, start, end = tts.measure([b""], 3, 1, 1, None)
        self.assertEqual([t.sent - t.due for t in trials], [0, SECOND, 2*SECOND])
        report = summary(trials, start, schedule_end=end)
        self.assertEqual((report["drain_s"], report["scheduled"], report["qualified"]), (3, 3, 0))


def pcm(value, frames=480):
    return struct.pack("<h", value) * frames


class Signal(unittest.TestCase):
    def test_buffer_wait_overlaps_detection(self):
        p = PCMPlayback(24000, 80)
        p.receive(20*MS, pcm(0) + pcm(500))
        p.receive(200*MS, pcm(500) + pcm(0))
        m = p.finish(5*MS, 12*MS, 210*MS).metrics
        self.assertEqual((m["ttfa_ms"], m["stalls"]), (195, 0))
        self.assertEqual(m["first_signal_detect_ms"], 15)
        self.assertEqual(m["first_signal_offset_ms"], 20)
        self.assertEqual(m["first_signal_play_ms"], 215)
        self.assertEqual(m["trimmed_audio_s"], .04)

    def test_only_stalls_before_first_window_sample_count(self):
        p = PCMPlayback(24000, 0)
        sound = pcm(-1000)
        p.receive(0, pcm(0) + sound[:1])
        p.receive(120*MS, sound[1:480])
        p.receive(180*MS, sound[480:] + pcm(0))
        p.receive(300*MS, pcm(0))
        m = p.finish(0, 0, 320*MS).metrics
        self.assertEqual((m["stalls"], m["stall_ms"]), (3, 240))
        self.assertEqual(m["first_signal_offset_ms"], 20)
        self.assertEqual(m["first_signal_play_ms"], 120)
        self.assertEqual(m["first_signal_detect_ms"], 180)
        self.assertEqual(m["trimmed_audio_s"], .02)

    def test_short_final_window_scored_at_eof_without_padding(self):
        p = PCMPlayback(24000, 80)
        p.receive(10*MS, pcm(0))
        p.receive(30*MS, pcm(185, 7))
        m = p.finish(0, 0, 200*MS).metrics
        self.assertEqual(m["ttfa_ms"], 200)
        self.assertEqual(m["first_signal_offset_ms"], 20)
        self.assertEqual(m["first_signal_detect_ms"], 200)
        self.assertEqual(m["first_signal_play_ms"], 220)
        self.assertEqual(m["trimmed_audio_s"], 7/24000)

    def test_independent_of_byte_boundaries_and_keeps_internal_pause(self):
        data = pcm(0) + pcm(184) + pcm(185) + pcm(0) + pcm(-185) + pcm(0, 41)
        def measure(size):
            p = PCMPlayback(24000, 0)
            for idx in range(0, len(data), size):
                p.receive(MS, data[idx:idx + size])
            return p.finish(0, 0, 2*MS).metrics

        expected = measure(len(data))
        self.assertEqual(expected["first_signal_offset_ms"], 40)
        self.assertEqual(expected["trimmed_audio_s"], .06)
        for size in (1, 2, 37, 959, 960, 961, 1961):
            self.assertEqual(measure(size), expected)

    def test_rms_threshold_and_invalid_audio(self):
        data = pcm(3000, 1) + pcm(0, 479) + pcm(0, 479) + pcm(-4100, 1)
        for threshold, offset in ((-50, 0), (-45, 20), (-40, None)):
            p = PCMPlayback(24000, 0, threshold)
            p.receive(MS, data)
            self.assertEqual(p.finish(0, 0, 2*MS).metrics["first_signal_offset_ms"], offset)
        for threshold in (-121, 1, float("nan"), True):
            self.assertRaises(ValueError, PCMPlayback, 24000, 80, threshold)
        p = PCMPlayback(24000, 0, 0)
        p.receive(0, pcm(-32768))
        p.receive(MS, b"x")
        self.assertTrue(p.incomplete)
        self.assertRaises(ValueError, p.finish, 0, 0, MS)
        self.assertRaises(ValueError, p.receive, 0, b"y")

    def test_network_fragmentation_matches_sample_by_sample_player(self):
        rng = Random(7719)
        for _ in range(40):
            buffer = rng.choice([0, 7, 20, 51, 80])
            start = rng.randrange(5) * 480
            data = pcm(0, start) + pcm(-2000, rng.randrange(1, 1440))
            clock = PCMPlayback(24000, buffer)
            pos, now = 0, 13*MS
            arrivals = []
            while pos < len(data):
                now += rng.randrange(40*MS)
                packet = data[pos:pos + rng.randrange(1, 1300)]
                clock.receive(now, packet)
                pos += len(packet)
                arrivals.extend([now] * (pos//2 - len(arrivals)))
            end = now + 10*MS
            m = clock.finish(0, 10*MS, end).metrics
            threshold = max(1, buffer*24)
            ready = arrivals[threshold-1] if len(arrivals) >= threshold else end
            ticks = ready * 24000
            for arrival in arrivals[:start]:
                ticks = max(ticks, arrival * 24000) + SECOND
            expected = max(ticks, arrivals[start]*24000) / (24000*MS)
            detected = arrivals[start+479] if start+480 <= len(arrivals) else end
            self.assertEqual(m["first_signal_play_ms"], expected)
            self.assertEqual(m["first_signal_detect_ms"], detected / MS)

    def test_quiet_output_and_failed_attempt_have_distinct_denominators(self):
        def trial(at, value):
            p = PCMPlayback(24000, 0)
            p.receive(at + MS, pcm(0) + pcm(value) + pcm(0))
            return p.finish(at, at, at + 2*MS)

        ok = trial(0, 500)
        quiet = trial(SECOND, 100)
        failed = Trial(2*SECOND, 2*SECOND, 3*SECOND, error="IncompleteRead")
        result = summary([ok, quiet, failed], 0, window_s=1)
        self.assertEqual((result["completed"], result["qualified"], result["scheduled"]), (2, 2, 3))
        self.assertEqual((result["low_energy_streams"], result["low_energy_rate"]), (1, .5))
        self.assertEqual(result["first_signal_play_ms"]["p95"], 21)
        self.assertEqual(result["trimmed_audio_s_per_s"], .02/3)
        self.assertEqual(result["audio_s_per_s"], .12/3)
        self.assertIsNone(result["windows"][1]["first_signal_play_p95_ms"])
        self.assertEqual(result["windows"][1]["low_energy_streams"], 1)
        self.assertIsNone(summary([failed], 0)["low_energy_rate"])
        self.assertEqual(summary([failed], 0)["trimmed_audio_s_per_s"], 0)
        self.assertEqual(summary([quiet], 0)["low_energy_rate"], 1)
        for key in ("first_signal_offset_ms", "first_signal_detect_ms", "first_signal_play_ms"):
            self.assertIsNone(summary([quiet], 0)[key]["p95"])

        def report(outcome):
            return {"schema": tts.SCHEMA, "conditions": {"fixture_id": "same", "inputs": 1, "repeat": 1},
                    "results": summary([outcome], outcome.due)}

        delta = tts.compare(report(ok), report(quiet))
        self.assertIsNone(delta["trimmed_audio_s_per_s_ratio"])
        self.assertIsNone(delta["first_signal_play_p95_delta_ms"])
        self.assertEqual(delta["low_energy_delta_pp"], -100)
        self.assertEqual(tts.compare(report(quiet), report(ok))["trimmed_audio_s_per_s_ratio"], 0)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.close_connection = True
        item = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        case = item["voice"]
        self.send_response(503 if case == "busy" else 200)
        self.send_header("Content-Type", "audio/pcm")
        self.send_header("X-Sample-Rate", "8000" if case == "rate" else "24000")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if case in ("rate", "busy"):
            return
        if case in ("signal_odd", "signal_truncated", "quiet"):
            data = pcm(0 if case == "quiet" else 3000)
            if case == "signal_odd":
                data += b"x"
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            if case != "signal_truncated":
                self.wfile.write(b"0\r\n\r\n")
            return
        if case != "empty":
            self.wfile.write(b"1\r\n\x01\r\n")
        if case != "odd" and case != "empty":
            self.wfile.write(b"3\r\n\x02\x03\x04\r\n")
        if case == "partial_end":
            self.wfile.write(b"0\r\n")
        elif case != "truncated":
            self.wfile.write(b"0\r\n\r\n")


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/v1/tts"
        cls.worker = threading.Thread(target=cls.server.serve_forever)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join()

    def test_reject_partial_and_empty_audio(self):
        for case, expected in (("odd", "invalid_pcm"), ("empty", "invalid_pcm"),
                               ("signal_odd", "invalid_pcm"), ("signal_truncated", "IncompleteRead"),
                               ("truncated", "IncompleteRead"), ("rate", "invalid_headers"),
                               ("busy", "http_503"), ("partial_end", "IncompleteRead")):
            record = tts.request(json.dumps({"voice": case}), target=tts.endpoint(self.url),
                                 headers={}, timeout=5, buffer_ms=10)
            self.assertEqual(record.error, expected)
            self.assertIsNone(record.metrics)

    def test_quiet_pcm_is_a_complete_response(self):
        record = tts.request(json.dumps({"voice": "quiet"}), target=tts.endpoint(self.url),
                             headers={}, timeout=5, buffer_ms=10)
        self.assertFalse(record.error)
        self.assertEqual(record.metrics["trimmed_audio_s"], 0)
        self.assertIsNone(record.metrics["first_signal_play_ms"])

    def test_cli_threshold_does_not_change_transport_qualification(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "work"
            path.write_text(json.dumps(dict(text="example", voice="test", stream=True)))
            args = [str(path), "--url", self.url, "--signal-dbfs", "-10", "--fixture-id", "demo"]
            with redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(tts.main(args), 0)
            result = json.loads(buf.getvalue())["results"]
            self.assertEqual(result["low_energy_rate"], 1)
            self.assertEqual(result["qualified"], 1)
            self.assertIsNone(result["first_signal_play_ms"]["p95"])
            self.assertEqual(result["trimmed_audio_s_per_s"], 0)

    def test_replay_and_save(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            text = "synthetic input"
            body = json.dumps(dict(text=text, voice="v1", stream=True))
            path = root / "workload"
            path.write_text(body + "\n")
            buf = io.StringIO()
            args = [str(path), "--url", self.url, "--concurrency", "2", "--repeat", "4",
                    "--warmup", "1", "--rps", "1000", "--fixture-id", "test",
                    "--audio-dir", str(root / "audio")]
            with redirect_stdout(buf):
                self.assertEqual(tts.main(args), 0)
            self.assertNotIn(text, buf.getvalue())
            report = json.loads(buf.getvalue())
            self.assertEqual(report["schema"], "tts-http-v2")
            self.assertEqual(report["conditions"]["signal_dbfs"], -45)
            self.assertEqual(report["conditions"]["signal_window_ms"], 20)
            self.assertEqual(report["results"]["completed"], 4)
            self.assertEqual(report["results"]["audio_s"], 8/24000)
            self.assertEqual(report["results"]["trimmed_audio_s"], 8/24000)
            for i in range(4):
                with wave.open(str(root / "audio" / f"{i:06d}.wav")) as wav:
                    self.assertEqual(wav.readframes(4), b"\x01\x02\x03\x04")
            self.assertEqual(tts.compare(report, report)["audio_s_per_s_ratio"], 1)
            self.assertEqual(tts.compare(report, report)["first_signal_play_p95_delta_ms"], 0)
            with self.assertRaisesRegex(ValueError, "tts-http-v1"):
                tts.compare(report, dict(report, schema="tts-http-v1"))
            altered = deepcopy(report)
            altered["conditions"]["signal_dbfs"] = -50
            self.assertRaises(ValueError, tts.compare, altered, report)
            altered = deepcopy(report)
            altered["conditions"]["rps"] = 1
            self.assertRaises(ValueError, tts.compare, altered, report)
            altered = deepcopy(report)
            altered["results"]["completed"] = 3
            self.assertEqual(tts.compare(altered, report), {"unavailable": "candidate_incomplete"})
            self.assertRaises(ValueError, tts.compare, report, altered)
            path.write_text(body + "\n" + body.replace("true", "false"))
            self.assertRaises(ValueError, tts.corpus, path)

    def test_no_unencrypted_external_endpoint(self):
        for bad in ("http://example.org", "http://localhost@other", "http://[::]",
                    "https://example.org?a=1", "file:///tmp/foo"):
            self.assertRaises(ValueError, tts.endpoint, bad)
        self.assertEqual(tts.endpoint("http://localhost")[1], "127.0.0.1")
        self.assertEqual(tts.endpoint("http://[::1]:9000")[1], "::1")


class Quality(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.wav = self.root / "sample.wav"
        self.meta = self.root / "data"
        self.write([0, 32767, -32768, 0, 0, 3000, 0])
        self.item = {"id": "one", "language": "zh", "reference": "你好，世界！", "unit": "char",
                     "prompt_embedding": [1, 0],
                     "candidate": {"wav": self.wav.name, "hypothesis": "你好界", "seams": [960],
                                   "embedding": [0, 1]},
                     "baseline": {"wav": self.wav.name, "hypothesis": "你好世界", "embedding": [1, 0]}}

    def write(self, levels):
        with wave.open(str(self.wav), "wb") as f:
            f.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            f.writeframes(b"".join(struct.pack("<h", v)*480 for v in levels))

    def test_joins_and_pauses(self):
        stats = waveform(self.wav, [959, 960])
        self.assertEqual((stats["leading_ms"], stats["trailing_ms"], stats["pause_ms"]), (20, 20, 40))
        self.assertEqual(stats["clip_fraction"], 2/7)
        self.assertEqual(stats["seam_step"], 65535/32768)
        self.assertRaises(ValueError, waveform, self.wav, [960, 960])
        self.wav.write_bytes(self.wav.read_bytes()[:-4])
        self.assertRaises(ValueError, waveform, self.wav)
        self.write([0])
        self.assertTrue(waveform(self.wav)["quiet"])
        self.write([5000, 5000])
        self.assertTrue(waveform(self.wav)["constant"])

    def test_paired_scores_and_thresholds(self):
        en = deepcopy(self.item)
        en.update(id="two", language="en", reference="One, TWO three.", unit="word")
        en["candidate"]["hypothesis"] = "one two"
        en["baseline"]["hypothesis"] = "one two three"
        self.meta.write_text("\n".join(map(json.dumps, [self.item, en])))
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main([str(self.meta), "--max-error-rate", "0.25", "--max-regression-pp", "10",
                         "--min-cosine", "0.5", "--max-seam-step", "1"])
        self.assertEqual(code, 1)
        zh, english = json.loads(buf.getvalue())["groups"]
        self.assertEqual(zh["candidate"]["error_rate"], .25)
        self.assertEqual(zh["baseline"]["mean_cosine"], 1)
        self.assertEqual(zh["regression_pp"], 25)
        self.assertEqual(zh["failed_checks"], ["regression_pp", "min_cosine", "max_seam_step"])
        self.assertEqual(english["candidate"]["error_rate"], 1/3)
        self.assertIn("error_rate", english["failed_checks"])

    def test_missing_evidence_and_duplicates(self):
        self.assertRaises(ValueError, cosine, [1], [0])
        self.assertRaises(ValueError, cosine, [float("nan")], [1])
        self.meta.write_text((json.dumps(self.item) + "\n") * 2)
        self.assertRaises(ValueError, evaluate, self.meta)
        self.item.pop("baseline")
        self.meta.write_text(json.dumps(self.item))
        self.assertRaises(ValueError, evaluate, self.meta, min_cosine=-1.05)
        self.assertRaises(ValueError, evaluate, self.meta, max_regression_pp=2)
        self.item["candidate"].pop("hypothesis")
        self.meta.write_text(json.dumps(self.item))
        self.assertRaises(ValueError, evaluate, self.meta)

    def test_optional_frontend_encoder(self):
        calls = []

        def encode(wav):
            calls.append(Path(wav).name)
            return [1.0] * 192

        self.item.pop("prompt_embedding")
        self.item["prompt_wav"] = "prompt.wav"
        self.item["candidate"].pop("embedding")
        self.item["baseline"].pop("embedding")
        self.meta.write_text("\n".join(json.dumps(dict(self.item, id=i)) for i in ("a", "b")))
        self.assertRaises(ValueError, evaluate, self.meta)
        result = evaluate(self.meta, encoder=encode, min_cosine=.99)
        self.assertEqual(result["groups"][0]["failed_checks"], [])
        self.assertEqual(calls, ["prompt.wav"] + ["sample.wav"]*4)


if __name__ == "__main__":
    unittest.main()
