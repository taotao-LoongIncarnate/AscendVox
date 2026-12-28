"""Live loopback matrix and negative tests. No model or device is needed."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_online_replay_general as fixture
from online_owner_fixture import make_manifest, make_owner
from test_online_selection import edit
from test_online_tail import loopback_misses
import audit_online_capacity as cap

client = fixture.client


class Matrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = cls.case = fixture.Replay()
        case.setUp()
        cls.addClassCleanup(case.doCleanups)
        audio = case.root / "recordings"
        audio.mkdir()
        case.manifest = make_manifest(audio, (5201, 5200, 5300))
        ctx, one, _ = make_owner(case.root / "baseline", "offline", 1)
        with redirect_stdout(io.StringIO()):
            assert fixture.offline(ctx, one, [case.manifest], time.monotonic_ns()) == 0
        cls.labels = audio / "labels.jsonl"
        with cls.labels.open("w") as stream:
            for row in cap.records(ctx.run / "outputs/000.jsonl"):
                print(json.dumps(dict(request_id=row["request_id"], reference=row["text"])), file=stream)
        cls.base = [sys.executable, "-IBS", fixture.ROOT / "tools/audit_online_capacity.py"]
        cls.common = ["--manifest", case.manifest, "--reference", ctx.run, "--labels", cls.labels]
        cls.freeze = [*cls.base, "freeze", *cls.common, "--expect-id", case.ctx.key, "--clients", "4", "6",
                      "--seconds", "1", "--window-seconds", "1", "--deadline-ms", "1000",
                      "--batch-size", "4", "--queue-capacity", "48", "--batch-wait-ms", "3", "--frontend", "full",
                      "--max-error-percent", "0", "--max-clip-percent", "0"]
        cls.plan = case.root / "plan/capacity-plan.json"
        command = subprocess.run([*cls.freeze, "--output", cls.plan.parent], capture_output=True)
        assert command.returncode == 0, command.stderr
        cls.pin = json.loads(command.stdout)["plan_sha256"]
        assert cls.pin == client.digest(cls.plan)
        cls.paths = []
        cls.late = []
        for clients in (4, 6):
            for seed in (None, 17, 29):
                path = case.root / f"trial-{clients}-{seed}"
                case.ctx, case.one, case.sim = make_owner(path, "online", 4, run="live", capacity=48, wait_ms=3)
                with case.live():
                    result = case.replay(owner=case.ctx.run, manifest=case.manifest, output=path / "replay",
                                         clients=clients, reference=ctx.run, audio_seconds=1, window_seconds=1,
                                         deadline_ms=1000, arrival_pattern="shuffled" if seed else "cyclic",
                                         arrival_seed=seed)
                case.output = path / "replay"
                cls.late.append(bool(loopback_misses(result, case.events(), 1000)))
                cls.paths.append(path)

    def launch(self, name, code, paths=None, *, plan=None, pin=None, broken=False):
        out = self.case.root / name
        cmd = [*self.base, "audit", *self.common, "--plan", plan or self.plan, "--plan-sha256", pin or self.pin,
               "--output", out]
        for path in paths or self.paths:
            cmd += ["--trial", path]
        process = subprocess.run(cmd, capture_output=True)
        self.assertEqual(process.returncode, code, process.stderr)
        if broken:
            self.assertFalse(out.exists())
            return
        summary = json.loads(process.stdout)
        self.assertEqual(summary, client.load(out / "capacity.json"))
        self.assertEqual(summary["exit_code"], code)
        self.assertFalse(summary["production_approved"] or summary["stable_capacity_verified"])
        for private in ("fixture0", "fixture1", str(self.case.root), '"ports"', '"owner_pid"', '"start_ns"'):
            self.assertNotIn(private, process.stdout.decode())
        return summary

    def test_coverage_without_labels_or_reference(self):
        path = self.case.root / "coverage"
        result = subprocess.run([*self.base, "coverage", "--manifest", self.case.manifest,
                                 "--clients", "4", "6", "--window-seconds", "1", "--output", path], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        table = client.load(path / "coverage.json")
        self.assertFalse(table["inference_performed"])
        self.assertEqual(table["combined_seconds_including_cycle"], 1)
        self.assertEqual([item["first_full_window_seconds"] for item in table["first"]], [1]*6)
        self.assertEqual([r["arrival_sha256"] for r in table["combined_conditions"]],
                         [r["arrival_sha256"] for r in client.load(self.plan)["cells"]])

    def test_all_shapes_required_and_no_capacity_claim(self):
        result = self.launch("complete", 2 if any(self.late) else 0)
        self.assertEqual(result["status"], cap.FAIL if any(self.late) else cap.PASS)
        self.assertEqual(result["reference_unique"]["errors"], 0)
        self.assertEqual(sum(r["planned"] for r in result["trials"]), 120)
        self.assertEqual(sum(r["tail"] for r in result["trials"]), 30)
        self.assertTrue(all(r["batch_wait_ms"] == 3 and r["fill_ns"] >= 0 for r in result["trials"]))
        self.assertTrue(all(c["matched_quality_pass"] for c in result["cells"]))
        combined = result["horizons"][0]["all_patterns_and_shorter_horizons"]
        first = 4 if any(self.late[:3]) else 6 if any(self.late[3:]) else None
        self.assertEqual(combined["highest_consistent_tested_clients"], {4: None, 6: 4, None: 6}[first])
        self.assertEqual(combined["first_unconfirmed_clients"], first)

    def test_hole_before_a_passing_load_holds_back_joint_result(self):
        result = self.launch("gap", 2 if any(self.late[1:]) else 3, self.paths[1:])
        self.assertEqual(result["status"], cap.FAIL if any(self.late[1:]) else cap.GAP)
        band = result["horizons"][0]
        best = None if any(self.late[1:3]) else 4 if any(self.late[4:]) else 6
        self.assertEqual(band["observed_by_pattern"]["shuffled"]["highest_consistent_tested_clients"], best)
        self.assertEqual(band["all_patterns_timing"]["passes_above_gap"], [] if any(self.late[3:]) else [6])
        self.assertIsNone(band["all_patterns_and_shorter_horizons"]["highest_consistent_tested_clients"])

    def test_duplicate_owners_or_traces_and_wrong_configuration_invalidate_frontier(self):
        duplicate = self.launch("duplicate", 2, self.paths + self.paths[:1])
        self.assertEqual(duplicate["horizons"], [])
        self.assertEqual(duplicate["invalid_reasons"], ["duplicate_trace", "overlapping_owners"])
        for key, flag, value in (("interval", "--eos-interval", "4"), ("wait", "--batch-wait-ms", "2"),
                                 ("owner", "--owner-sha256", "f"*64)):
            folder = self.case.root / ("plan-" + key)
            process = subprocess.run([*self.freeze, flag, value, "--output", folder], capture_output=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            path = folder / "capacity-plan.json"
            invalid = self.launch("reject-" + key, 2, self.paths[:1], plan=path, pin=client.digest(path))
            self.assertEqual(invalid["invalid_reasons"], ["cohort"])
            self.assertEqual(invalid["horizons"], [])

    def test_rehash_cannot_hide_dropped_seed_edited_labels_or_bad_trace(self):
        self.launch("wrong-pin", 2, pin="0"*64, broken=True)
        with edit(self.plan, lambda r: r["cells"].pop()):
            self.launch("dropped", 2, pin=client.digest(self.plan), broken=True)
        original = self.labels.read_bytes()
        try:
            self.labels.write_bytes(original + b"\n")
            self.launch("changed-labels", 2, broken=True)
        finally:
            self.labels.write_bytes(original)
        with edit(self.paths[0] / "replay/summary.json", lambda r: r.update(trace_sha256="a"*64)):
            invalid = self.launch("changed-trace", 2)
            self.assertEqual(invalid["invalid_reasons"], ["frozen_plan"])
            self.assertEqual(invalid["horizons"], [])

    def test_unsupported_freeze_conditions_fail_before_trial(self):
        for extra in (["--clients", "4"], ["--clients", "3", "4"], ["--seconds", "2", "1"],
                      ["--arrival-seeds", "1", "1"], ["--arrival-seeds", "5"], ["--arrival-seeds", "-1", "0"],
                      ["--batch-wait-ms", "21"], ["--max-error-percent", "nan"], ["--window-seconds", "2"]):
            with self.subTest(extra=extra):
                target = self.case.root / "invalid"
                process = subprocess.run([*self.freeze, *extra, "--output", target], capture_output=True)
                self.assertEqual(process.returncode, 2)
                self.assertFalse(target.exists())


class Outcomes(unittest.TestCase):
    def test_lower_success_survives_higher_failure_but_shorter_failure_cannot_be_erased(self):
        options = dict(seconds=[60, 300], clients=[4, 8], arrival_seeds=[17, 29], min_repeats=1, max_error_percent=12)
        frozen = dict(options=options, reference_unique={"passed": True}, source={}, cells=[])
        trials = []
        for seconds in options["seconds"]:
            for n in options["clients"]:
                for seed in (None, 17, 29):
                    row = dict(clients=n, seconds=seconds, arrival_pattern="cyclic" if seed is None else "shuffled",
                               arrival_seed=seed, planned=10)
                    frozen["cells"].append(dict(**row, reference_exposure={"passed": True}))
                    trials.append(dict(**row, status="met_recorded_targets", missed=0,
                                       outcomes={"paced": 10}, reply_check="matched_delivered"))
        trials.append(dict(trials[5], status=cap.FAIL, missed=1, outcomes={"paced": 9, "late": 1}))
        report = cap.summarize(frozen, trials, [])
        self.assertEqual(report["status"], cap.FAIL)
        self.assertEqual(report["cells"][5]["attempts"], 2)
        self.assertEqual(report["cells"][5]["missed"], 1)
        short, longer = report["horizons"]
        self.assertEqual(short["all_patterns_timing"]["highest_consistent_tested_clients"], 4)
        self.assertEqual(longer["all_patterns_timing"]["highest_consistent_tested_clients"], 8)
        self.assertEqual(longer["all_patterns_and_shorter_horizons"]["highest_consistent_tested_clients"], 4)
        self.assertFalse(cap.summarize(frozen, trials, ["mixed_owner_policies"])["horizons"])

    def test_legacy_undelivered_and_unlabeled_runs_cannot_claim_quality(self):
        frozen = dict(options=dict(min_repeats=1, arrival_seeds=[17, 29], max_error_percent=12),
                      reference_unique={"passed": True})
        row = dict(status="met_recorded_targets", planned=4, missed=0, outcomes={"paced": 4},
                   reply_check="matched_delivered")
        cell = dict(reference_exposure={"passed": True})
        self.assertEqual(cap.assess(cell, [row], frozen)["status"], cap.PASS)
        legacy = dict(row, reply_check="legacy_flags_only", status=cap.GAP)
        observed = cap.assess(cell, [legacy], frozen)
        self.assertIsNone(observed["matched_quality_pass"])
        self.assertEqual(observed["observed_timing"], cap.PASS)
        self.assertEqual(observed["status"], cap.GAP)
        with patch.dict(frozen["options"], min_repeats=2):
            self.assertEqual(cap.assess(cell, [row], frozen)["status"], cap.GAP)
        with patch.dict(frozen["options"], max_error_percent=None):
            self.assertEqual(cap.assess(cell, [row], frozen)["status"], cap.GAP)
        with patch.dict(frozen["options"], arrival_seeds=[]):
            self.assertEqual(cap.assess(cell, [row], frozen)["status"], cap.GAP)
        for quality in (cell["reference_exposure"], frozen["reference_unique"]):
            with patch.dict(quality, passed=False):
                self.assertEqual(cap.assess(cell, [row], frozen)["status"], cap.FAIL)

    def test_exposure_is_weighted_by_sent_recordings_including_tail(self):
        values = [(0, 10), (2, 10)]
        limits = dict(max_error_percent=12, max_clip_percent=15)
        first = cap.quality(values, {0: 1, 1: 1}, limits)
        repeated = cap.quality(values, {0: 1, 1: 9}, limits)
        self.assertTrue(first["passed"])
        self.assertFalse(repeated["passed"])
        self.assertEqual(repeated["percent"], 18)
        self.assertEqual(repeated["qualified_clips"], 1)

    def test_fill_counters_and_actual_serial_useful_steps(self):
        owner = dict(batch_wait_ms=2, batch_size=4, execution_plan=dict(eos_interval=4),
                     counts=dict(fill_attempts=1, fill_waits=2, fill_ns=123, accepted=3),
                     ready_ns=10, exit_ns=500, calls=3,
                     decoder_work=dict(interval=4, rows=3, valid_row_steps=7))
        events = [dict(index=i, error=None) for i in (0, 1, 0)]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "outputs").mkdir()
            (root / "outputs/000.jsonl").write_text('{"tokens":[7]}\n{"tokens":[5,6]}\n')
            info = cap.tail.service_work(owner, events, root, "matched_delivered")
            self.assertEqual(info["fill_ns"], 123)
            self.assertTrue(info["serial_steps_checked"])
            for bad in (dict(fill_waits=0), dict(fill_ns=0), dict(fill_ns=999), dict(fill_attempts=True)):
                with patch.dict(owner["counts"], **bad), self.assertRaises(ValueError):
                    cap.tail.service_work(owner, events, root, "matched_delivered")
            with patch.dict(owner["decoder_work"], valid_row_steps=6), self.assertRaises(ValueError):
                cap.tail.service_work(owner, events, root, "matched_delivered")


if __name__ == "__main__":
    unittest.main(verbosity=2)
