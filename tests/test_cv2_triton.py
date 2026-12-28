"""Small fake transport tests. No Triton libraries, service or devices required."""
from contextlib import redirect_stderr
from copy import deepcopy
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_triton as tt

MS = 1_000_000


def pcm(ms, level=1000):
    return level.to_bytes(2, "little", signed=True) * (24 * ms)


class Fake:
    def __init__(self, packets):
        self.packets = packets
        self.calls = []

    def inspect(self, stream, timeout):
        return {name: dict(decoupled=stream and name != "token2wav", max_batch_size=16,
                           instances=[1], queue_delay_us=0) for name in ("cosyvoice2", "tensorrt_llm", "token2wav")}

    def replies(self, job, stream, deadline):
        self.calls.append(job)
        for item in self.packets:
            if isinstance(item, Exception):
                raise item
            yield item


class Gates(unittest.TestCase):
    def test_literal_loopback_only(self):
        for url in ("127.0.0.1:8001", "[::1]:8001"):
            self.assertEqual(tt.endpoint(url), url)
        for url in ("0.0.0.0:8001", "localhost:1", "127.0.0.1:0", "127.0.0.1:65536", "127.0.0.1:1\n",
                    "dns:///127.0.0.1:1", "https://127.0.0.1:80", "127.0.0.1:1@remote", "127.1:8001",
                    "[::ffff:127.0.0.1]:8001", "203.0.113.1:8001", "unix:/demo"):
            self.assertRaises(tt.Invalid, tt.endpoint, url)

    def test_proxy_retries_disabled(self):
        transport = tt.Transport.__new__(tt.Transport)
        transport.server = "127.0.0.1:8001"
        transport.grpc = MagicMock()
        transport.client()
        args = transport.grpc.InferenceServerClient.call_args.kwargs
        self.assertEqual(args["url"], "127.0.0.1:8001")
        settings = dict(args["channel_args"])
        self.assertEqual(settings["grpc.enable_http_proxy"], 0)
        self.assertEqual(settings["grpc.enable_retries"], 0)

    def test_metadata_and_component_checks(self):
        client = MagicMock()

        def fields(types):
            return [NS(name=k, datatype=v, shape=[-1, -1 if k in ("reference_wav", "waveform") else 1])
                    for k, v in types.items()]

        meta = {n: NS(name=n, versions=["1"], inputs=fields(ins), outputs=fields(outs))
                for n, (ins, outs) in tt.MODELS.items()}
        configs = {n: NS(config=NS(name=n, max_batch_size=16, parameters={},
                                   instance_group=[NS(count=1)], dynamic_batching=NS(max_queue_delay_microseconds=0),
                                   backend="tensorrtllm" if n == "tensorrt_llm" else "python",
                                   model_transaction_policy=NS(decoupled=n in ("cosyvoice2", "tensorrt_llm"))))
                   for n in tt.MODELS}
        settings = configs["tensorrt_llm"].config.parameters
        settings.update(enable_kv_cache_reuse=NS(string_value="False"), exclude_input_in_output=NS(string_value="True"))
        client.get_model_metadata.side_effect = lambda name, **_: meta[name]
        client.get_model_config.side_effect = lambda name, **_: configs[name]

        def inspect(**opts):
            return tt.inspect_server(client, **dict(dict(stream=True, upload=False, timeout=1), **opts))

        self.assertEqual(len(inspect()), 3)
        self.assertEqual(len(inspect(upload=True)), 5)
        self.assertRaises(tt.Invalid, inspect, stream=False)
        with patch.object(meta[tt.MODEL], "versions", ["1", "2"]):
            self.assertRaises(tt.Invalid, inspect)
        with patch.object(meta[tt.MODEL].outputs[0], "shape", [-1, 2]):
            self.assertRaises(tt.Invalid, inspect)
        with patch.object(meta["token2wav"], "name", "token2wav_dit"):
            self.assertRaises(tt.Invalid, inspect)
        with patch.object(settings["enable_kv_cache_reuse"], "string_value", "True"):
            self.assertRaises(tt.Invalid, inspect)
        meta["speaker_embedding"].outputs.clear()
        self.assertRaises(tt.Invalid, inspect, upload=True)
        self.assertEqual(len(inspect()), 3)

    def test_pin_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d)
            fixture = source / "runtime/triton_trtllm/model_repo/cosyvoice2/1/model.py"
            fixture.parent.mkdir(parents=True)
            fixture.write_text("raise AssertionError()")
            self.assertRaises(tt.Invalid, tt.verify_sources, source)


class Protocol(unittest.TestCase):
    def run_request(self, events, *, stream=True, opts=None):
        return tt.request(Fake(events), ("synthetic", None),
                          opts or NS(buffer_ms=120, signal_dbfs=-45, timeout=1), stream)

    def test_empty_callback_and_final_with_audio(self):
        responses = [(b"", False), (pcm(20, 0), False), (pcm(100), False), (pcm(60), True)]
        with patch.object(tt, "perf_counter_ns", side_effect=[v * MS for v in (0, 5, 10, 40, 300, 330)]):
            trial, seams, arrivals, _ = self.run_request(responses)
        self.assertEqual(arrivals, [10 * MS, 40 * MS, 300 * MS])
        self.assertEqual(seams, [480, 2880])
        self.assertEqual(trial.metrics["first_pcm_ms"], 10)
        self.assertEqual(trial.metrics["ttfa_ms"], 40)
        self.assertEqual(trial.metrics["first_signal_play_ms"], 60)
        self.assertEqual(trial.metrics["stall_ms"], 140)
        self.assertEqual(trial.metrics["audio_s"], .18)
        self.assertEqual(trial.metrics["complete_ms"], 330)

    def test_final_marker_needed(self):
        for responses in ([], [(b"", True)], [(pcm(10), False)], [(b"a", True)],
                          [(pcm(10), True), (b"", True)], [(pcm(10), False), RuntimeError("private detail")]):
            trial, seams, times, digest = self.run_request(responses)
            self.assertTrue(trial.error)
            self.assertIsNone(trial.metrics)
            self.assertNotIn("private", trial.error)
            self.assertEqual((seams, times, digest), ([], [], None))
        trial, _, _, _ = self.run_request([(pcm(20), False), (b"", True)])
        self.assertFalse(trial.error)
        self.assertEqual(trial.metrics["complete_ms"], trial.metrics["ttfa_ms"])
        trial, _, _, _ = self.run_request([(pcm(20), False), (b"", True)], stream=False)
        self.assertTrue(trial.error)

    def test_length_cap_is_not_valid_eos(self):
        with patch.object(tt, "MAX_FRAMES", 480):
            trial, _, _, _ = self.run_request([(pcm(10), False), (pcm(10), True)])
            self.assertEqual(trial.error, "token_limit_or_oversize")
            trial, _, _, _ = self.run_request([(pcm(19), True)])
            self.assertFalse(trial.error)

    def test_deadline_applies_to_teardown(self):
        with patch.object(tt, "perf_counter_ns", side_effect=[0, 40 * MS, 1001 * MS, 1002 * MS]):
            trial, _, _, _ = self.run_request([(pcm(200), True)])
        self.assertEqual(trial.error, "deadline")

    def test_flags_and_wrong_request(self):
        header = NS(id="r", model_name="", model_version="", outputs=[], parameters={})
        result = NS(get_response=lambda: header)
        self.assertRaises(tt.Invalid, tt.packet, result, "r", True, None)
        header.parameters["triton_final_response"] = NS(HasField=lambda k: k == "bool_param", bool_param=True)
        self.assertEqual(tt.packet(result, "r", True, None), (b"", True))
        self.assertRaises(tt.Invalid, tt.packet, result, "other", True, None)
        self.assertRaises(tt.Invalid, tt.packet, result, "r", False, None)
        header.parameters["triton_final_response"].HasField = lambda _: False
        self.assertRaises(tt.Invalid, tt.packet, result, "r", True, None)

    def test_unary_protocol_with_fake_grpc(self):
        tr = tt.Transport.__new__(tt.Transport)
        tr.grpc, tr.np, tr.upload = MagicMock(), None, False
        client = MagicMock()
        tr.client = lambda: client
        expected = [(pcm(20), True)]
        with patch.object(tt, "rpc_inputs", return_value=[]), patch.object(tt, "packet", return_value=expected[0]):
            result = list(tr.replies(("synthetic", None), False, tt.perf_counter_ns() + tt.SECOND))
        self.assertEqual(result, expected)
        client.start_stream.assert_not_called()
        client.close.assert_called_once()
        args = client.infer.call_args.kwargs
        self.assertGreater(args["client_timeout"], 0)
        self.assertEqual((args["model_name"], args["model_version"]), ("cosyvoice2", "1"))
        self.assertTrue(args["request_id"])

    def test_real_callback_flow_with_fake_grpc(self):
        tr = tt.Transport.__new__(tt.Transport)
        tr.grpc, tr.np, tr.upload = MagicMock(), None, False
        client = MagicMock()
        tr.client = lambda: client
        job = ("synthetic", None)
        callback = None

        def start(**kw):
            nonlocal callback
            callback = kw["callback"]

        def run(events):
            def produce(**kw):
                self.assertTrue(kw["enable_empty_final_response"])
                for event in events:
                    callback(event, None)
            client.async_stream_infer.side_effect = produce
            with patch.object(tt, "rpc_inputs", return_value=[]), patch.object(tt, "packet", lambda r, *a: r):
                return list(tr.replies(job, True, tt.perf_counter_ns() + tt.SECOND))

        client.start_stream.side_effect = start
        events = [(pcm(20), False), (b"", True)]
        self.assertEqual(run(events), events)
        client.stop_stream.assert_called_with(cancel_requests=False)
        self.assertRaises(tt.Invalid, run, [*events, (b"", True)])
        self.assertRaises(tt.Invalid, run, [None])
        client.stop_stream.assert_called_with(cancel_requests=True)
        self.assertRaises(tt.Invalid, run, [(b"", False)] * 18)
        self.assertRaises(tt.Invalid, list, tr.replies(("x", ("secret", b"data")), True, tt.SECOND))

    def test_failures_count_in_wall_and_cost(self):
        play = tt.PCMPlayback(tt.RATE, 80)
        play.receive(20 * MS, pcm(100))
        rows = [play.finish(0, 0, 100 * MS), tt.Trial(100 * MS, 100 * MS, tt.SECOND, error="timeout")]
        r = tt.aggregate(rows, dict(max_ttfa_ms=10, max_stall_ms=0), 1)
        self.assertEqual((r["scheduled"], r["completed"], r["qualified"], r["failed"]), (2, 1, 0, 1))
        self.assertEqual((r["wall_s"], r["audio_s_per_s"], r["cost_per_audio_hour"]), (1, .1, 10))

    @unittest.skipUnless(find_spec("numpy"), "array conversion requires NumPy")
    def test_tensor_and_pcm_conversion(self):
        import numpy as np
        header = NS(id="r", model_name=tt.MODEL, model_version="1", parameters={},
                    outputs=[NS(name="waveform", datatype="FP32", shape=[1, 5])])
        wave = np.array([[-2, -.5, 0, .5, 1]], dtype=np.float32)
        reply = NS(get_response=lambda: header, as_numpy=lambda k: wave)
        data, final = tt.packet(reply, "r", False, np)
        self.assertTrue(final)
        self.assertEqual(struct.unpack("<5h", data), (-32768, -16384, 0, 16384, 32767))
        for value in (np.zeros(5, dtype=np.float32), wave.astype(np.float64), wave * np.nan):
            reply.as_numpy = lambda k: value
            self.assertRaises(tt.Invalid, tt.packet, reply, "r", False, np)
        grpc = NS(InferInput=lambda n, shape, kind: NS(set_data_from_numpy=lambda a: tensors.update({n: a})))
        tensors = {}
        tt.rpc_inputs(grpc, np, "test", None)
        self.assertEqual(set(tensors), {"target_text"})
        tt.rpc_inputs(grpc, np, "test", ("intro", struct.pack("<2h", -32768, 16384)))
        self.assertEqual(tensors["reference_wav"].tolist(), [[-1., .5]])
        self.assertEqual(tensors["reference_wav_len"].tolist(), [[2]])
        self.assertEqual(tensors["reference_text"].tolist(), [[b"intro"]])


class Runs(unittest.TestCase):
    def setUp(self):
        fixture = tempfile.TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        self.workload = self.root / "data.jsonl"
        self.row = dict(voice="001", text="private words", seed=42, stream=True)
        self.workload.write_text(json.dumps(self.row) + "\n")
        self.common = ["collect", str(self.workload), "--server", "127.0.0.1:8001", "--upstream", "unused",
                       "--gpu", "simulated", "--cards", "1", "--weights-sha256", "1" * 64, "--build-sha256", "2" * 64]
        self.cached = ["--cache-001-sha256", "3" * 64]

    def collect(self, *, events=None, extra=(), transport=None):
        if events is None:
            events = [(pcm(60), False), (pcm(100), False), (b"", True)]
        opts = tt.parse_args([*self.common, *self.cached, *extra])
        with patch.object(tt, "verify_sources"), patch.object(tt, "Transport", side_effect=AssertionError):
            return tt.collect(opts, mock=transport or Fake(events))

    def test_upload_requires_explicit_consent(self):
        voices = self.root / "voices.json"
        voices.write_text(json.dumps({"001": dict(prompt_text="private prompt", prompt_wav="prompt.wav")}))
        with wave.open(str(self.root / "prompt.wav"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "uncompressed"))
            f.writeframes(b"\0\0" * 1600)
        options = [*self.common, "--voices", str(voices)]
        with patch.object(tt, "Transport", side_effect=AssertionError), redirect_stderr(StringIO()) as stream:
            self.assertEqual(tt.main(options), 2)
            self.assertEqual(tt.main([*self.common, *self.cached, "--allow-prompt-upload"]), 2)
            self.assertNotIn("private", stream.getvalue())
        args = tt.parse_args([*options, "--allow-prompt-upload"])
        jobs, conditions = tt.prepare(args)
        self.assertEqual(len(jobs[0][1][1]), 3200)
        self.assertEqual(conditions["prompts"], "upload_16k")
        self.assertNotIn("private", json.dumps(conditions))
        voices.write_text(json.dumps({"001": dict(prompt_text="private", prompt_wav=str(Path(__file__).resolve()))}))
        self.assertRaises(ValueError, tt.prepare, args)

    def test_input_restrictions(self):
        for change in (dict(voice="new"), dict(stream=None), dict(seed=7), dict(seed=None), dict(mode="sft"),
                       dict(stream=False, speed=1.2), dict(mode="cross_lingual")):
            self.workload.write_text(json.dumps(dict(self.row, **change)))
            self.assertRaises(ValueError, tt.prepare, tt.parse_args([*self.common, *self.cached]))
        for key, value in (("--timeout", "nan"), ("--signal-dbfs", "1"), ("--concurrency", "0"),
                           ("--buffer-ms", "-1"), ("--hourly-cost", "inf")):
            self.assertRaises(tt.Invalid, tt.parse_args, [*self.common, *self.cached, key, value])

    def test_zero_shot_order_and_metrics(self):
        client = Fake([(pcm(60), False), (pcm(100), False), (b"", True)])
        report = self.collect(transport=client, extra=["--repeat", "3", "--concurrency", "2"])
        self.assertEqual(len(client.calls), 4)
        self.assertTrue(all(prompt is None for _, prompt in client.calls))
        self.assertTrue(report["complete"])
        self.assertEqual(report["origin"], "simulation")
        self.assertEqual(report["results"]["completed"], 3)
        self.assertEqual(report["warmup"]["completed"], 1)
        self.assertEqual(report["items"][0]["seams"], [1440])
        self.assertNotIn("private", json.dumps(report))
        self.assertFalse(report["quality_approved"])
        self.assertFalse(report["server_artifacts_verified"])
        self.workload.write_text(json.dumps(dict(self.row, stream=False)))
        offline = self.collect(events=[(pcm(80), True)])
        self.assertTrue(offline["complete"])
        self.assertEqual(offline["results"]["stalls"], 0)
        self.assertEqual(offline["items"][0]["seams"], [])

    def test_replay_reconstructs_timing_and_onset(self):
        directory = self.root / "capture"
        report = self.collect(extra=["--audio-dir", str(directory)])
        row = report["items"][0]
        row["metrics"]["first_signal_play_ms"] += 1
        self.assertRaisesRegex(tt.Invalid, "playback_mismatch", tt.quality, report, directory)
        report = self.collect()
        row = report["items"][0]
        times = row["packet_times_ns"]
        for invalid in ([], times + [1], [1, 0], [-1, 0], [0, row["end_ns"] + 1], [0, 0]):
            row["packet_times_ns"] = invalid
            self.assertRaisesRegex(tt.Invalid, "invalid_arrivals|playback_mismatch", tt.compare, report, report)

    def test_capture_and_mispaired_audio(self):
        a, b = self.root / "a", self.root / "b"
        base = self.collect(extra=["--audio-dir", str(a)])
        alt = self.collect(extra=["--audio-dir", str(b)])
        result = tt.compare(alt, base, candidate_audio=b, baseline_audio=a)
        self.assertEqual(result["duration_ratio"], 1.)
        self.assertEqual(result["candidate"]["waveform"]["seams"], 1)
        self.assertTrue(result["candidate"]["waveform"]["content_bound"])
        wav = b / "000000.wav"
        wav.write_bytes(wav.read_bytes()[:-2] + b"xx")
        self.assertRaises(tt.Invalid, tt.compare, alt, base, candidate_audio=b, baseline_audio=a)
        self.assertRaises(tt.Invalid, tt.compare, alt, base, candidate_audio=b)

    def test_failed_warmup_and_remote_failures(self):
        events = [(pcm(40), False), RuntimeError("do not echo private status")]
        warm = self.collect(events=events)
        self.assertEqual(warm["error"], "warmup_failed")
        self.assertNotIn("results", warm)
        directory = self.root / "bad"
        report = self.collect(events=events, extra=["--audio-dir", str(directory), "--warmup", "0", "--repeat", "2"])
        self.assertFalse(report["complete"])
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(report["results"]["failed"], 2)
        self.assertEqual(report["results"]["audio_s"], 0)
        self.assertEqual(list(directory.iterdir()), [])
        self.assertRaises(tt.Invalid, tt.compare, report, report)

    def test_postflight_must_match(self):
        client = Fake([(pcm(120), True)])
        for changed, expected in (({"different": True}, "server_settings_changed"),
                                  (OSError("private"), "postflight_unavailable")):
            client.inspect = MagicMock(side_effect=[{}, changed])
            report = self.collect(transport=client)
            self.assertFalse(report["complete"])
            self.assertEqual(report["error"], expected)
            self.assertEqual(report["results"]["completed"], 1)

    def test_comparison_recomputes_and_separates_origins(self):
        report = self.collect()
        result = tt.compare(report, report)
        self.assertEqual(result["audio_s_per_s_ratio"], 1)
        self.assertEqual(result["ttfa_p95_delta_ms"], 0)
        self.assertEqual(result["origin"], "simulation")
        for trail, key, value in (([], "origin", "loopback_grpc"), ([], "complete", False),
                                  (["conditions"], "boundary", "other"), (["conditions"], "fixture_id", "4" * 64),
                                  (["conditions"], "workload_sha256", "4" * 64),
                                  (["conditions"], "prompts", "upload_16k"),
                                  (["conditions", "sampling"], "seed", 7),
                                  (["observed", "cosyvoice2"], "decoupled", False),
                                  (["observed", "token2wav"], "queue_delay_us", -1),
                                  (["results", "ttfa_ms"], "p95", .5), (["items", 0], "end_ns", 0)):
            bad = deepcopy(report)
            target = bad
            for part in trail:
                target = target[part]
            target[key] = value
            self.assertRaises(tt.Invalid, tt.compare, report, bad)
        quiet = self.collect(events=[(pcm(240, 0), True)])
        self.assertIsNone(tt.compare(quiet, report)["first_signal_play_p95_delta_ms"])

    def test_cost_and_load_denominators(self):
        fixture = self.collect(extra=["--hourly-cost", "3.50"])
        result = tt.compare(fixture, fixture)
        raw = result["candidate"]
        self.assertEqual(raw["cost_per_audio_hour"], 3.5 / raw["audio_s_per_s"])
        self.assertEqual(raw["prompts"], "cached_001")
        self.assertEqual(raw["first_hop"], 15)
        self.assertFalse(result["hardware_verified"])
        self.assertEqual(raw["boundary"], tt.BOUNDARY)
        for category, key, value in (("results", "cost_per_audio_hour", 0), ("conditions", "rps", 1),
                                     ("conditions", "stream", 1), ("results", "peak_in_flight", 2),
                                     ("results", "drain_s", 4), ("results", "low_energy_streams", 1)):
            invalid = deepcopy(fixture)
            invalid[category][key] = value
            self.assertRaises(tt.Invalid, tt.compare, fixture, invalid, diagnostic=True)

    def test_diagnostic_only_for_existing_schemas(self):
        fixture = self.collect()
        for schema in ("tts-http-v2", "cv2-native-v1"):
            # Exercise only the offline report parser. Never invoke or label a live client.
            fake = {**fixture, "schema": schema}
            self.assertRaises(tt.Invalid, tt.compare, fixture, fake, diagnostic=True)
            candidate = {**fixture, "origin": "loopback_grpc"}
            self.assertRaises(tt.Invalid, tt.compare, candidate, fake)
            result = tt.compare(candidate, fake, diagnostic=True)
            self.assertEqual(result["scope"], "side_by_side_only")
            self.assertTrue(result["caveats"])
            self.assertNotEqual(result["candidate"]["boundary"], result["baseline"]["boundary"])
            self.assertNotEqual(result["candidate"]["sampling"], result["baseline"]["sampling"])
            self.assertNotEqual(result["candidate"]["prompts"], result["baseline"]["prompts"])
            self.assertNotIn("duration_ratio", result)

    def test_compare_cli_cannot_connect_or_overwrite(self):
        path, dest = self.root / "input.json", self.root / "comparison.json"
        path.write_text(json.dumps(self.collect()))
        args = ["compare", str(path), str(path), "--output", str(dest)]
        with patch.object(tt, "Transport", side_effect=AssertionError), redirect_stderr(StringIO()):
            self.assertEqual(tt.main(args), 0)
            self.assertEqual(json.loads(dest.read_bytes())["scope"], "matched_rpc_conditions")
            self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
            self.assertEqual(tt.main(args), 2)


if __name__ == "__main__":
    unittest.main()
