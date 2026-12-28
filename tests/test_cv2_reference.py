"""No model, network or accelerator needed. Also run with -B -S."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_reference as bench

MS = 1_000_000


def pcm(ms, level=1000):
    return level.to_bytes(2, "little", signed=True) * (24 * ms)


def packets(*chunks):
    yield from chunks


class Timing(unittest.TestCase):
    def test_playout_starvation_and_seams(self):
        sync = MagicMock()
        times = [0, 10, 40, 300, 330]
        with patch.object(bench, "perf_counter_ns", side_effect=[t * MS for t in times]):
            trial, seams = bench.measure(lambda: packets(pcm(20, 0), pcm(100), pcm(60)), sync, 120, -45)
        self.assertEqual(sync.call_count, 2)
        self.assertEqual(seams, [480, 2880])
        self.assertEqual(trial.metrics["first_pcm_ms"], 10)
        self.assertEqual(trial.metrics["ttfa_ms"], 40)
        self.assertEqual(trial.metrics["first_signal_play_ms"], 60)
        self.assertEqual(trial.metrics["audio_s"], .18)
        self.assertEqual(trial.metrics["stall_ms"], 140)
        self.assertEqual(trial.metrics["complete_ms"], 330)
        self.assertEqual(trial.metrics["eof_tail_ms"], 30)

    def test_failure_does_not_publish_partial_audio(self):
        def partial():
            yield pcm(40)
            raise RuntimeError("private words")

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "audio"
            with bench.output_directory(folder) as output:
                for generate in (partial, lambda: packets(b"a"), lambda: packets()):
                    trial, seams = bench.measure(generate, lambda: None, 120, -45, (output, 0))
                    self.assertIn(trial.error, ("ValueError", "RuntimeError"))
                    self.assertEqual(seams, [])
                    self.assertIsNone(trial.metrics)
                    self.assertEqual(list(folder.iterdir()), [])
                trial, _ = bench.measure(lambda: packets(pcm(40)), lambda: None, 120, -45, (output, 0))
            self.assertEqual(trial.metrics["ttfa_ms"], trial.metrics["complete_ms"])
            with wave.open(str(folder / "000000.wav")) as wav:
                self.assertEqual(wav.getframerate(), bench.RATE)
                self.assertEqual(wav.readframes(960), pcm(40))


class Workload(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        folder = Path(scratch.name)
        self.audio = folder / "prompt.wav"
        self.audio.write_bytes(b"FAKE")
        self.voices = folder / "voices.json"
        self.voices.write_text(json.dumps({"private": {"prompt_wav": "prompt.wav", "prompt_text": "hello"}}))
        self.path = folder / "requests.jsonl"
        self.job = dict(voice="private", text="test", seed=19, stream=False)

    def fixture(self, token=3, prompt=(2,), target=(2,)):
        engine = NS(register=lambda *a: (prompt, [token]), encode=lambda x: [2] if x == "hello" else list(target))
        fixture = bench.Fixtures(engine)
        bench.load_voices(fixture, self.voices)
        return fixture

    def test_identity_uses_tokens_audio_and_workload(self):
        self.path.write_text(json.dumps(self.job) + "\n")
        _, conditions = self.fixture().requests(self.path)
        self.assertNotIn("private", json.dumps(conditions))
        self.assertNotIn("hello", json.dumps(conditions))
        key = conditions["fixture_id"]
        self.assertNotEqual(key, self.fixture(token=42).requests(self.path)[1]["fixture_id"])
        self.assertNotEqual(key, self.fixture(target=(1, 2)).requests(self.path)[1]["fixture_id"])
        self.path.write_text(json.dumps(dict(self.job, seed=20)) + "\n")
        self.assertNotEqual(conditions["workload_sha256"], self.fixture().requests(self.path)[1]["workload_sha256"])
        self.audio.write_bytes(b"changed")
        self.assertNotEqual(key, self.fixture().requests(self.path)[1]["fixture_id"])

    def test_manifest_escapes_and_frontend_drift(self):
        self.assertRaises(ValueError, self.fixture, prompt=(6,))
        self.voices.write_text(json.dumps({"private": {"prompt_wav": "prompt.wav", "prompt_text": " test "}}))
        self.assertRaises(ValueError, self.fixture)
        self.voices.write_text(json.dumps({"private": {"prompt_wav": str(Path(__file__).resolve()),
                                                        "prompt_text": "hello"}}))
        self.assertRaises(ValueError, self.fixture)

    def test_requires_seed_and_supported_single_segment(self):
        fixture = self.fixture()
        for opts in (dict(seed=None), dict(seed=True), dict(mode="sft"), dict(text="..."), dict(stream=1),
                     dict(mode="instruct2", instruct_text="instruction"), dict(voice="missing")):
            self.path.write_text(json.dumps(dict(self.job, **opts)) + "\n")
            self.assertRaises(ValueError, fixture.requests, self.path)
        self.path.write_text(json.dumps(self.job) + "\n")
        self.assertRaises(ValueError, self.fixture(target=(2,) * 81).requests, self.path)
        self.path.write_text(json.dumps(self.job) + "\n" + json.dumps(dict(self.job, stream=True)) + "\n")
        self.assertRaises(ValueError, fixture.requests, self.path)


class Watchdog(unittest.TestCase):
    def collect(self, events, repeat=1, warmup=0):
        channel = MagicMock()
        records = [("ready", (dict(precision="fp32", flow_precision="fp32", threads=2),
                              dict(inputs=1, repeat=repeat, fixture_id="opaque", warmup=warmup))), *events]
        channel.poll.side_effect = [True] * len(records) + [False]
        channel.recv.side_effect = records
        args = NS(timeout=60, startup_timeout=600, repeat=repeat, warmup=warmup, hourly_cost=10)
        with patch.object(bench, "perf_counter_ns", return_value=1000 * MS):
            return bench._collect(channel, args)

    def sample(self, warm=False, hop=25, offset=0):
        playback = bench.PCMPlayback(bench.RATE, 120)
        playback.receive(offset + 45 * MS, pcm(200))
        trial = playback.finish(offset, offset, offset + 100 * MS)
        return [("begin", (warm, hop, offset)), ("trial", (trial, []))]

    def test_timeout_after_partial_success(self):
        result = self.collect([*self.sample(), ("begin", (False, 25, 150 * MS))], repeat=3)
        self.assertFalse(result["complete"])
        self.assertEqual(result["results"]["scheduled"], 2)
        self.assertEqual(result["results"]["completed"], 1)
        self.assertEqual(result["results"]["errors"], {"RequestTimeout": 1})
        self.assertEqual((result["failed"], result["unsubmitted"]), (1, 1))
        self.assertEqual(result["items"][1]["error"], "RequestTimeout")

    def test_uncaught_thread_error_prevents_success(self):
        result = self.collect([("begin", (False, 25, 0)), ("error", "ThreadError")])
        self.assertEqual(result["failed"], 1)
        self.assertFalse(result["complete"])
        self.assertEqual(result["results"]["errors"], {"ThreadError": 1})
        self.assertIsNone(result["results"]["ttfa_ms"]["p95"])

    def test_warmup_failure_not_measured(self):
        result = self.collect([("begin", (True, 25, 0))], repeat=2, warmup=1)
        self.assertEqual((result["attempted"], result["unsubmitted"]), (0, 2))
        self.assertEqual(result["warmup"]["errors"], {"RequestTimeout": 1})
        self.assertNotIn("results", result)

    def test_clean_split_and_final_verification(self):
        records = [*self.sample(warm=True), *self.sample(offset=500 * MS)]
        report = self.collect([*records, ("verified", True)], warmup=1)
        self.assertTrue(report["complete"])
        self.assertEqual(report["results"]["wall_s"], .1)
        self.assertEqual(report["results"]["cost_per_audio_hour"], 5.)
        self.assertEqual(len(report["items"]), 1)
        self.assertFalse(self.collect(records, warmup=1)["complete"])

    def test_ab_rejects_mismatched_or_incomplete(self):
        baseline = self.collect([*self.sample(), ("verified", True)])
        candidate = deepcopy(baseline)
        self.assertEqual(bench.compare(candidate, baseline)["audio_s_per_s_ratio"], 1)
        candidate["deployment"]["precision"] = "fp16"
        self.assertFalse(bench.compare(candidate, baseline)["same_precision_labels"])
        for path, key, value in (([], "schema", "tts-http-v2"), ([], "complete", False),
                                 (["items", 0], "initial_hop", 50), (["conditions"], "fixture_id", "other"),
                                 (["deployment"], "threads", 8), (["results", "ttfa_ms"], "p95", -1),
                                 (["results"], "scheduled", 0), (["results"], "audio_s_per_s", float("nan"))):
            alt = deepcopy(candidate)
            obj = alt
            for part in path:
                obj = obj[part]
            obj[key] = value
            self.assertRaises(ValueError, bench.compare, alt, baseline)


class Configuration(unittest.TestCase):
    def test_reject_cross_backend_options(self):
        common = ["data", "--model-dir", "m", "--voices", "v"]
        ref = ["--engine", "upstream", "--upstream", "src"]
        candidate = ["--engine", "ascendvox"]
        for invalid in (ref + ["--device", "npu:0"], candidate + ["--device", "cuda"],
                        candidate + ["--device", "cpu", "--precision", "bf16"],
                        ref + ["--device", "cuda", "--precision", "bf16"], ref + ["--device", "cpu", "--repeat", "0"],
                        candidate + ["--device", "cpu", "--flow-graph-frames", "256"],
                        candidate + ["--device", "cpu", "--hourly-cost", "nan"],
                        candidate + ["--device", "cpu", "--reset-hop"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                bench.parse_args([*common, *invalid])
        args = bench.parse_args([*common, *ref, "--device", "cuda", "--precision", "fp16", "--reset-hop"])
        self.assertEqual(args.device, "cuda")
        self.assertTrue(args.reset_hop)

    def test_no_silent_cuda_fallback(self):
        torch = NS(version=NS(cuda=None), cuda=NS(is_available=lambda: False))
        self.assertRaises(RuntimeError, bench._device, torch, "cuda")
        torch.version.cuda = "12.6"
        self.assertRaises(RuntimeError, bench._device, torch, "cuda")
        torch.cuda.is_available = lambda: True
        self.assertRaises(RuntimeError, bench._device, torch, "cpu")
        cpu = NS(parameters=lambda: [NS(device="cpu")])
        gpu = NS(parameters=lambda: [NS(device="cuda:0")])
        self.assertRaises(RuntimeError, bench._resident, NS(llm=gpu, flow=cpu, hift=gpu), "cuda")

    def test_clean_interpreter_import_failure_is_private(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "report.json"
            args = [sys.executable, "-I", "-B", "-S", str(Path(bench.__file__)), "private-request",
                    "--model-dir", "private-model", "--voices", "private-voices", "--engine", "ascendvox",
                    "--device", "cpu", "--output", str(dest)]
            result = subprocess.run(args, capture_output=True, timeout=30)
            self.assertEqual((result.returncode, result.stdout, result.stderr), (1, b"", b""))
            raw = dest.read_text()
            self.assertNotIn("private-", raw)
            report = json.loads(raw)
            self.assertFalse(report["complete"])
            self.assertNotIn("results", report)
            self.assertEqual(report["stage"], "device")
            self.assertEqual(report["error"], "ModuleNotFoundError")
            self.assertEqual(dest.stat().st_mode & 0o777, 0o600)
            overwrite = subprocess.run(args, capture_output=True, timeout=30)
            self.assertNotEqual(overwrite.returncode, 0)
            self.assertEqual(dest.read_text(), raw)

    def test_reference_uses_registered_voice_without_reextracting(self):
        ref = bench.Reference.__new__(bench.Reference)
        ref.frontend, ref.model = MagicMock(), MagicMock()
        ref.frontend.frontend_zero_shot.return_value = {"text": 1}
        ref.frontend.frontend_cross_lingual.return_value = {"text": 2}
        row = dict(text="test", seed=91, stream=True, speed=1., voice="v")
        torch = MagicMock()
        with patch.dict(sys.modules, {"torch": torch}):
            ref.inference(dict(row, mode="zero_shot"))
            torch.manual_seed.assert_called_once_with(91)
            ref.frontend.frontend_zero_shot.assert_called_once_with("test", "", None, bench.RATE, "v")
            ref.model.tts.assert_called_once_with(text=1, stream=True, speed=1.)
            ref.inference(dict(row, mode="cross_lingual"))
            ref.frontend.frontend_cross_lingual.assert_called_once_with("test", None, bench.RATE, "v")
            ref.model.tts.assert_called_with(text=2, stream=True, speed=1.)

    def test_candidate_passes_text_verbatim(self):
        target = bench.Candidate.__new__(bench.Candidate)
        target.sdk = MagicMock()
        row = dict(text="test", seed=91, stream=False, speed=1.25, voice="v")
        opts = dict(seed=91, stream=False, speed=1.25, text_frontend=False)
        target.inference(dict(row, mode="zero_shot"))
        target.sdk.inference_zero_shot.assert_called_once_with("test", "", None, "v", **opts)
        target.inference(dict(row, mode="cross_lingual"))
        target.sdk.inference_cross_lingual.assert_called_once_with("test", None, "v", **opts)

    def test_hop_policy(self):
        ref = bench.Reference.__new__(bench.Reference)
        ref.model, ref.initial, ref.reset = NS(token_hop_len=100), 25, False
        self.assertEqual(ref.hop(), 100)
        ref.reset = True
        self.assertEqual(ref.hop(), 25)
        self.assertEqual(ref.model.token_hop_len, 25)


if __name__ == "__main__":
    unittest.main()
