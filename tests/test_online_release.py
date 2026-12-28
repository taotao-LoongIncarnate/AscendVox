"""CPU-only contracts for the release kit. No real owner or device is started."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    pos = sys.argv.index("--stage")
    ROOT = Path(sys.argv[pos+1]).resolve(strict=True)
    del sys.argv[pos:pos+2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "app"), str(ROOT)]
import check_online_release as release

KEY = "wsp-" + "a"*64


def make_manifest(root, sizes):
    manifest = root / "order.jsonl"
    with manifest.open("x") as stream:
        for i, n in enumerate(sizes):
            path = root / f"test{i}.wav"
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 2, 16000, n, "NONE", ""))
                output.writeframes(bytes([i+1, 0])*n)
            print(json.dumps(dict(request_id=f"fixture{i}", path=path.name, language="en")), file=stream)
    return manifest


class Plan(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.kit = self.root / "kit"
        paths = ("app/SHA256SUMS", "tools/accept_whisper.py", "tools/whisper_bench.py",
                 "tools/whisper_eval/paired_quality.py")
        for name in paths:
            p = self.kit / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("inventory fixture")
        (self.kit / "SHA256SUMS").write_text("".join(f"{release.digest(self.kit / f)}  {f}\n" for f in paths))
        self.enterContext(patch.object(release, "ROOT", self.kit))
        audio = self.root / "audio"
        audio.mkdir()
        self.manifest = make_manifest(audio, (16000, 18000, 19000))
        self.labels = audio / "labels.jsonl"
        self.labels.write_text("".join(json.dumps(dict(request_id=f"fixture{i}", reference="private example"))+"\n"
                                       for i in range(3)))
        self.args = SimpleNamespace(session=self.root, manifest=self.manifest, labels=self.labels)

    def prepare(self):
        p = release.plan(self.args, KEY, [2, 4], 60, 17, "wer")
        path = self.root / release.PLAN
        release.emit(path, p)
        self.args.plan_sha256 = release.digest(path)
        return p

    def test_plan_and_commands_bind_settings_without_private_inputs(self):
        p = self.prepare()
        self.assertEqual(release.frozen(self.args), p)
        self.assertEqual(p["minimum_seconds"], 30)
        self.assertEqual(p["recordings"], 3)
        self.assertNotIn("private example", json.dumps(p))
        self.assertNotIn("fixture0", json.dumps(p))
        self.assertNotIn(str(self.root), json.dumps(p))
        a = release.schedule_args(self.args, p, self.root / "measurements")
        for t, c in zip(a.trial, p["cells"], strict=True):
            self.assertEqual(c["arrival_pattern"], "independent")
            self.assertEqual(c["planned"], sum(c["listener_requests"]))
            self.assertLessEqual(c["tail"], c["clients"])
            doctor, offline, live, client = release.commands(a, self.root / KEY, t, c)
            self.assertIn("--npu", doctor)
            for cmd in (offline, live):
                self.assertEqual(cmd[cmd.index("--device")+1], "910B3")
                self.assertEqual(cmd[cmd.index("--batch-size")+1], "1")
                self.assertNotIn(self.labels, cmd)
                self.assertNotIn("--diagnose-batches", cmd)
            self.assertNotIn("--decoder-mode", offline)
            self.assertNotIn("--encoder-attention", offline)
            self.assertIn("--warmup", live)
            for k, v in (("--encoder-attention", "fused-nd"), ("--decoder-mode", "prefill-graph"),
                         ("--eos-interval", "4"), ("--queue-capacity", "48"), ("--batch-wait-ms", "0")):
                self.assertEqual(live[live.index(k)+1], v)
            self.assertIn("--stop", client)
            self.assertIn(self.labels, client)
            self.assertEqual(client[client.index("--deadline-ms")+1], "200")
            self.assertEqual(client[client.index("--clients")+1], str(c["clients"]))
            self.assertEqual(client[client.index("--arrival-pattern")+1], "independent")
        self.assertEqual([t.name for t in a.trial], ["c2", "c4"])

    def test_plan_rejects_wider_deadline_even_if_rehashed(self):
        p = deepcopy(self.prepare())
        self.args.plan_sha256 = "0"*64
        with self.assertRaises(ValueError):
            release.frozen(self.args)
        path = self.root / release.PLAN
        p["policy"]["deadline_ms"] = 201
        path.write_text(json.dumps(p))
        self.args.plan_sha256 = release.digest(path)
        with self.assertRaises(ValueError):
            release.frozen(self.args)

    def test_kit_labels_and_audio_changed(self):
        self.prepare()
        for path in (self.kit / "tools/accept_whisper.py", self.labels, self.manifest.parent / "test0.wav"):
            raw = path.read_bytes()
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                path.write_bytes(raw[:-1]+b"\x0f")
                release.frozen(self.args)
            path.write_bytes(raw)

    def test_bad_clock_or_incomplete_input_fails_before_execution(self):
        for clients, seconds in (([3], 60), ([2, 2], 60), ([4, 2], 60), ([4], 59)):
            with self.assertRaises(ValueError):
                release.plan(self.args, KEY, clients, seconds, 17, "wer")
        audio = self.root / "long"
        audio.mkdir()
        self.args.manifest = make_manifest(audio, (480000, 470001, 460002, 450003))
        with self.assertRaisesRegex(ValueError, "coverage"):
            release.plan(self.args, KEY, [2], 30, 17, "wer")

    def test_cpu_and_unrelated_owner_never_qualify(self):
        with patch.object(release.platform, "machine", return_value="x86_64"), self.assertRaises(ValueError):
            release.environment()
        with self.assertRaises(ValueError):
            release.check_route(dict(runtime={}, execution_plan={}), {}, online=True)
        a = release.schedule_args(self.args, self.prepare(), self.root / "measurements")
        a.trial[0].mkdir(parents=True)
        (a.trial[0].parent / "c8").mkdir()
        with self.assertRaisesRegex(ValueError, "inventory"):
            release.receipt(a.trial[0].parent, a, {})

    def test_session_drain_on_mismatched_pid_and_replay_error(self):
        for other_owner in (True, False):
            trial = self.root / ("c8" if other_owner else "c16")
            session = object.__new__(release.Session)
            session.root, session.env, session.steps = self.root, {}, {}
            session.a, session.p = SimpleNamespace(expect_id=KEY), {}
            owner = Mock(pid=1)
            owner.poll.return_value = None
            owner.wait.return_value = 0

            def start(*args, **kwargs):
                (trial / "live").mkdir()
                release.emit(trial / "live/ready.json", dict(pid=2 if other_owner else 1))
                release.emit(trial / "live/metadata.json", {})
                return owner

            with patch.object(subprocess, "Popen", side_effect=start), patch.object(release, "check_route"), \
                    patch.object(session, "step", side_effect=ValueError("replay")) as client, \
                    self.assertRaisesRegex(ValueError, "unrelated" if other_owner else "replay"):
                session.trial(trial, dict(seconds=30), [], [])
            self.assertEqual(client.call_count, int(not other_owner))
            self.assertTrue((trial / "live/STOP").is_file())
            owner.wait.assert_called_once()
            owner.terminate.assert_not_called()


class CrossCheck(unittest.TestCase):
    def setUp(self):
        # Test the join of three summaries without simulating device discovery or raw measurements.
        shared = dict(trace_sha256="a"*64, input_set_sha256="b"*64)
        self.plan = dict(metric="wer", labels_sha256="c"*64)
        clock = dict(arrival_seed=17, arrival_pattern="independent", arrival_sha256="d"*64,
                     arrival_version=release.replay.INDEPENDENT_VERSION, clients=2)
        self.cell = dict(**clock, seconds=30, planned=22, listener_requests=[10, 12], tail=2)
        self.tail = dict(**shared, **clock, status="met_recorded_targets", requested_seconds=30, tail_requests=2,
                         configured_width=1, physical_widths={"1": 22}, serial_steps_checked=True, issues=[],
                         queue_capacity=48, batch_wait_ms=0, window_seconds=30, eos_interval=4,
                         passed_windows=1, total_windows=1, diagnostics=dict(
                             listeners=[dict(planned=10), dict(planned=12)],
                             total=dict(planned=22, missed=0, max_delivered_ms=105)))
        counts = dict(complete=True, request_exposure=dict(wer=dict(full_percent=0., full_delta_pp=0.)),
                      recording_average=dict(wer=dict(full_percent=0., full_delta_pp=0.)))
        self.quality = dict(**shared, strict_status=self.tail["status"], labels_sha256=self.plan["labels_sha256"],
                            labels_bound_at_capture=True, reply_evidence="per_reply", scheduled=22,
                            strict_recorded_pass=True, status="met_protocol", quality_status="met_quality_limits",
                            independently_recomputed=counts, client_counts=deepcopy(counts), retention_limited=0,
                            verified_matches=dict(serial=22), evidence_gaps=[], signature_changes=0,
                            delivered=22, late_delivery=0)
        self.stability = dict(**shared, strict_status=self.tail["status"], quality=deepcopy(self.quality),
                              status="met_recorded_targets")

    def summary(self, code=0):
        return release.summarize_cell(self.plan, self.cell, self.tail, self.quality, self.stability, code)

    def test_ok_requires_every_audit_and_every_reply(self):
        self.assertEqual(self.summary()["status"], "met_recorded_targets")
        with self.assertRaises(ValueError):
            self.summary(2)
        for table, k, value in ((self.cell, "arrival_seed", 18), (self.cell, "tail", 1),
                                (self.cell, "listener_requests", [12, 10]), (self.quality, "signature_changes", 1),
                                (self.quality, "retention_limited", 1), (self.tail, "trace_sha256", "e"*64),
                                (self.tail, "serial_steps_checked", False), (self.tail, "queue_capacity", 20),
                                (self.tail, "physical_widths", {"2": 11}), (self.tail, "passed_windows", 0)):
            with self.subTest(key=k), patch.dict(table, {k: value}), self.assertRaises(ValueError):
                self.summary()

    def test_quality_does_not_override_strict_failure(self):
        self.tail.update(status="failed", passed_windows=0)
        self.tail["diagnostics"]["total"]["missed"] = 1
        self.quality.update(strict_status="failed", strict_recorded_pass=False, status="failed", late_delivery=1)
        self.stability.update(strict_status="failed", quality=deepcopy(self.quality), status="failed")
        result = self.summary(2)
        self.assertEqual((result["status"], result["quality_status"], result["missed"]), ("failed", "met_quality_limits", 1))

    def test_high_exposure_or_recording_error_is_not_a_pass(self):
        for mode, key, value in (("request_exposure", "full_percent", 12.1), ("recording_average", "full_delta_pp", .51)):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.quality["independently_recomputed"][mode]["wer"][key] = value
                self.quality["client_counts"] = deepcopy(self.quality["independently_recomputed"])
                self.stability["quality"] = deepcopy(self.quality)
                self.summary()
            self.quality["independently_recomputed"][mode]["wer"][key] = 0.


if __name__ == "__main__":
    unittest.main()
