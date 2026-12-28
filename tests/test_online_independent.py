"""Each active client finishes its own recording. Real local TCP, synthetic transcripts, no model or device."""
from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_online_replay_general as fixture
from online_owner_fixture import make_manifest, make_owner
from test_online_selection import edit
from test_online_tail import loopback_misses
from test_online_windows import complete, signed
import test_online_quality as transcripts
import audit_online_tail as tail
import compare_online_frontends as front

client = fixture.client
SCOPE = "independent_whole_recordings"
SIZES = (3201, 3705, 14999, 12601, 15601)


class Independent(unittest.TestCase):
    def test_fixed_vectors_full_tail_and_unchanged_clocks_across_loads(self):
        rows = signed(*SIZES)
        for seed, sides, pin in [(0, [63, 73], "4a71ff41994d0d6e89a2ef5bbe51d2e5a78cc5c40cc0b5722073ba7f80590093"),
                                 (17, [65, 66], "b94ceb36e748ecadbe7aaa2034b697ffaefe2ac93f631a4893af852f09b01ade")]:
            args = SimpleNamespace(clients=8, audio_seconds=10, window_seconds=1, arrival_pattern="independent",
                                   arrival_seed=seed, batch_size=4, deadline_ms=200)
            events = client.audio_schedule(rows, 8, 10, 1, "independent", seed)
            self.assertEqual(front.schedule(args, rows), events)
            binding = client.arrival_binding(events, "independent", seed)
            self.assertEqual(binding["arrival_version"], "independent_recordings_v1")
            self.assertEqual(binding["arrival_sha256"], pin)
            self.assertEqual(Counter(r["side"] for r in events), dict(enumerate(sides)))
            self.assertEqual(events, sorted(events, key=lambda r: (r["due_ms"], r["lane"])))
            wider = client.audio_schedule(rows, 12, 10, 1, "independent", seed)
            self.assertEqual(events, [r for r in wider if r["lane"] < 8])
            for lane in range(8):
                prior, samples = None, 0
                for i, row in enumerate(r for r in events if r["lane"] == lane):
                    self.assertEqual((row["ordinal"], row["side"], row["pair"]), (i, lane % 2, None))
                    if prior:
                        self.assertEqual(prior["next_due_ms"], row["due_ms"])
                    prior = row
                    self.assertLess(samples, 160000)
                    samples += SIZES[row["index"]]
                    self.assertEqual(samples, row["due_ms"] * 16)
                self.assertGreater(samples, 160000)
            report = client.audio_windows(complete(events), 8, 10, 1, 200)
            self.assertTrue(report["passed"])
            self.assertEqual(report["tail"]["planned"], 8)
            for group in [*report["windows"], report["tail"]]:
                self.assertFalse(any("pair" in name for name in group))
            events[-1]["end_ms"] = events[-1]["due_ms"] + 201
            failed = client.audio_windows(events, 8, 10, 1, 200)
            self.assertFalse(failed["passed"])
            self.assertEqual(failed["passed_windows"], 10)
            self.assertEqual(failed["tail"]["kept_pace"], 7)

    def test_exact_limit_and_coincident_draws(self):
        events = client.audio_schedule(signed(16000), 2, 1, 1, "independent", (1 << 63)-1)
        self.assertEqual([(e["ordinal"], e["side"], e["due_ms"]) for e in events], [(0, 0, 1000), (0, 1, 1000)])
        report = client.audio_windows(complete(events), 2, 1, 1, 20)
        self.assertEqual(report["tail"]["planned"], 0)
        self.assertTrue(report["passed"])
        self.assertEqual(client.recording_scope(["independent", "cyclic"]), "mixed_whole_recordings")
        self.assertEqual(client.recording_scope([]), "unverified")

    def test_protocol_substitution_incomplete_coverage_and_invalid_seeds(self):
        rows = signed(*SIZES)
        for seed in (None, False, -1, 1 << 63, 2.0, "17"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                client.audio_schedule(rows, 8, 10, 1, "independent", seed)
        with self.assertRaisesRegex(ValueError, "audio-seconds"):
            client.arrival_args(SimpleNamespace(arrival_pattern="independent", arrival_seed=17))
        with self.assertRaisesRegex(ValueError, "entire manifest"):
            client.audio_schedule(rows, 8, 1, 1, "independent", 17)
        events = client.audio_schedule(rows, 8, 2, 1, "independent", 17)
        bound = client.arrival_binding(events, "independent", 17)
        plan = dict(bound, clients=8, audio_seconds=2, window_seconds=1)
        build = {"arrivals": True, "independent": True}
        self.assertEqual(tail.arrivals(rows, plan, bound, build), (events, bound))
        with self.assertRaises(ValueError):
            tail.arrivals(rows, plan, bound, dict(arrivals=True))
        with self.assertRaises(ValueError):
            tail.arrivals(rows, dict(plan, arrival_seed=29), bound, build)
        events[-1]["pair"] = 0
        with self.assertRaises(ValueError):
            client.arrival_binding(events, "independent", 17)
        with self.assertRaises(ValueError):
            client.audio_windows(complete(events), 8, 2, 1, 200)


class Loopback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        case = cls.case = fixture.Replay()
        case.setUp()
        cls.addClassCleanup(case.doCleanups)
        cls.tools = fixture.ROOT / "tools"
        audio = case.root / "audio"
        audio.mkdir()
        case.manifest = make_manifest(audio, (5201, 6900, 9300))
        cls.labels = audio / "labels.jsonl"
        with cls.labels.open("w") as stream:
            for i, text in enumerate(transcripts.SERIAL):
                print(json.dumps(dict(request_id=f"fixture{i}", reference=text)), file=stream)
        ctx, one, sim = make_owner(case.root / "reference", "offline", 1)
        sim.transform = transcripts.transform(False)
        with redirect_stdout(io.StringIO()):
            assert fixture.offline(ctx, one, [case.manifest], time.monotonic_ns()) == 0
        cls.reference = ctx.run
        cls.order = ["--manifest", case.manifest, "--reference", ctx.run]
        cls.cap = [sys.executable, "-IBS", cls.tools / "audit_online_capacity.py"]
        cls.freeze = [*cls.cap, "freeze", *cls.order, "--labels", cls.labels, "--expect-id", case.ctx.key,
                      "--clients", "4", "6", "--seconds", "1", "--window-seconds", "1", "--deadline-ms", "1000",
                      "--arrival-pattern", "independent", "--arrival-seeds", "17", "29", "--batch-size", "4",
                      "--queue-capacity", "48", "--batch-wait-ms", "3", "--eos-interval", "1", "--frontend", "full",
                      "--max-error-percent", "0", "--max-clip-percent", "0"]
        cls.plan = case.root / "plan/capacity-plan.json"
        command = subprocess.run([*cls.freeze, "--output", cls.plan.parent], capture_output=True)
        assert command.returncode == 0, command.stderr
        cls.pin = json.loads(command.stdout)["plan_sha256"]
        assert cls.pin == client.digest(cls.plan)
        cls.trials, cls.late = [], []
        for c, seed in ((4, 17), (4, 29), (6, 17), (6, 29)):
            path = case.root / f"trial-{c}-{seed}"
            case.ctx, case.one, case.sim = make_owner(path, "online", 4, run="live", capacity=48, wait_ms=3)
            case.sim.transform = transcripts.transform(False)
            case.output = path / "replay"
            cmd = [sys.executable, "-IBS", cls.tools / "replay_online.py", "--owner", case.ctx.run,
                   "--expect-id", case.ctx.key, "--device", "cpu", "--engine", "eager", *cls.order,
                   "--clients", str(c), "--audio-seconds", "1", "--window-seconds", "1", "--deadline-ms", "1000",
                   "--arrival-pattern", "independent", "--arrival-seed", str(seed), "--stop",
                   "--quality-labels", cls.labels, "--output", case.output]
            with case.live():
                proc = subprocess.run(cmd, capture_output=True, timeout=30)
            assert proc.returncode in (0, 2), proc.stderr
            summary = client.load(case.output / "summary.json")
            misses = loopback_misses(summary, case.events(), 1000)
            assert proc.returncode == (2 if misses else 0)
            cls.late.append(bool(misses))
            cls.trials.append(path)

    def test_coverage_without_owner_and_frozen_matrix(self):
        preflight = self.case.root / "preflight"
        proc = subprocess.run([*self.cap, "coverage", "--manifest", self.case.manifest, "--clients", "4",
                               "--window-seconds", "1", "--arrival-pattern", "independent", "--arrival-seed", "17",
                               "--output", preflight], capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        table = client.load(preflight / "coverage.json")
        self.assertFalse(table["inference_performed"])
        self.assertEqual(table["combined_seconds"], 1)
        self.assertEqual(len(table["first"]), 1)
        first = table["first"][0]
        self.assertEqual((first["first_full_window_seconds"], first["planned"], first["tail"]), (1, 11, 4))
        self.assertEqual(first["arrival_sha256"], "5885c3ecc90e0931cebeb0fa1d6a9a155668af2443b0fe712e467e61663f1dea")
        self.assertEqual(first["listener_requests"], [5, 6])
        out = self.case.root / "matrix"
        cmd = [*self.cap, "audit", *self.order, "--labels", self.labels, "--plan", self.plan,
               "--plan-sha256", self.pin, "--output", out]
        for path in self.trials:
            cmd += ["--trial", path]
        proc = subprocess.run(cmd, capture_output=True)
        self.assertEqual(proc.returncode, 2 if any(self.late) else 0, proc.stderr)
        report = client.load(out / "capacity.json")
        self.assertEqual(report["scope"], SCOPE)
        self.assertFalse(report["stable_capacity_verified"] or report["production_approved"])
        cells = report["cells"]
        self.assertEqual([r["planned"] for r in cells], [11, 12, 17, 16])
        self.assertEqual([r["listener_requests"] for r in cells], [[5, 6], [6, 6], [8, 9], [8, 8]])
        self.assertTrue(all(r["arrival_pattern"] == "independent" and r["matched_quality_pass"] for r in cells))
        self.assertEqual(cells[0]["arrival_sha256"], first["arrival_sha256"])
        one_seed = self.freeze.copy()
        one_seed.remove("29")
        rejected = self.case.root / "insufficient"
        proc = subprocess.run([*one_seed, "--output", rejected], capture_output=True)
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(rejected.exists())

    def review(self, module, filename, *extra):
        out = self.case.root / module
        cmd = [sys.executable, "-IBS", self.tools / f"audit_online_{module}.py", *self.order,
               "--expect-id", self.case.ctx.key, "--trial", self.trials[0], "--deadline-ms", "1000",
               "--output", out, *extra]
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 2 if self.late[0] else 0, proc.stderr)
        report = client.load(out / filename)
        self.assertEqual(report["scope"], SCOPE)
        self.assertFalse(report["stable_capacity_verified"] or report["production_approved"])
        for text in transcripts.SERIAL + ["fixture0", '"tokens"', '"text"', str(self.case.root)]:
            self.assertNotIn(text, json.dumps(report))
        row = report["trials"][0]
        self.assertEqual((row["arrival_pattern"], row["arrival_seed"]), ("independent", 17))
        return row

    def test_tail_quality_and_stability_without_paired_assumptions(self):
        row = self.review("tail", "online-audit.json")
        self.assertEqual(row["planned"], 11)
        self.assertEqual(client.load(self.case.root / "tail/trial-001.json")["tail_requests"], 4)
        limits = ["--labels", self.labels, "--max-error-percent", "0", "--max-delta-pp", "0"]
        scored = self.review("quality", "online-quality.json", *limits, "--require-client-counts", "--batch-attribution")
        self.assertEqual(scored["quality_status"], "met_quality_limits")
        self.assertEqual(scored["scheduled"], 11)
        self.assertEqual(scored["client_counts"], scored["independently_recomputed"])
        self.assertNotIn("split_pairs", scored["batch_attribution"])
        self.assertNotIn("same_batch_pairs_changed", scored["batch_attribution"])
        evidence = self.review("stability", "stability.json", *limits)["diagnostic"]
        self.assertEqual(evidence["counts"]["planned"], 11)
        self.assertIsNone(evidence["pairs"])
        self.assertIsNone(evidence["slower_listener_of_pair_ms"])

    def test_reverse_drop_duplicate_or_disguise_single_requests_even_when_resealed(self):
        trial = self.trials[0]
        args = SimpleNamespace(reference=self.reference, manifest=self.case.manifest, expect_id=self.case.ctx.key,
                               recorded_stage=fixture.ROOT, deadline_ms=1000, min_seconds=0, require_reply_proof=True)
        build = tail.recorded(fixture.ROOT)
        path = trial / "replay/events.jsonl"
        data = path.read_bytes()
        tail.trial(args, trial, build, ["init"])
        for i, change in enumerate((lambda rows: rows.reverse(), lambda rows: rows.pop(), lambda rows: rows.append(rows[0]),
                                    lambda rows: rows[0].update(side=1-rows[0]["side"]),
                                    lambda rows: rows[0].update(lane=rows[0]["lane"] ^ 2),
                                    lambda rows: rows[0].update(pair=0), lambda rows: rows[0].pop("ordinal"),
                                    lambda rows: rows[-1].update(ordinal=False), lambda rows: rows[0].update(ordinal=False),
                                    lambda rows: rows[0].update(next_due_ms=rows[0]["next_due_ms"]+0.0625))):
            rows = [json.loads(line) for line in data.splitlines()]
            change(rows)
            path.write_bytes(b"".join(client.canonical(row) + b"\n" for row in rows))
            try:
                with edit(path.parent / "summary.json", lambda r: r.update(trace_sha256=client.digest(path))):
                    with self.subTest(i=i), self.assertRaises(tail.BAD_INPUT):
                        tail.trial(args, trial, build, ["init"])
            finally:
                path.write_bytes(data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
