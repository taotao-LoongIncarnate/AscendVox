"""Stability diagnostics on synthetic deadlines, then actual paired CPU loopback receipts."""
from pathlib import Path
import hashlib
import json
import math
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_online_quality as fixture
import audit_online_stability as stability


def event(pair, side, *, elapsed=100, changed=False, missing=False, blocked=False, samples=48000):
    due = 30_000 + pair * 10
    ok = not (missing or changed or blocked or elapsed > 200)
    value = dict(side=side, pair=pair, samples=samples, kept_pace=ok, tail=pair > 0,
                 window_index=None if pair else 0, due_ms=due, next_due_ms=due+(50 if blocked else 10_000),
                 sent_ms=due+1, end_ms=due+elapsed, on_time=ok or blocked, changed=changed, error=None,
                 timing_ms=dict(queue=2, backend=30, server=34))
    if missing:
        value.update(error="not_sent", sent_ms=None, end_ms=None)
        del value["changed"], value["timing_ms"]
    return value


def diagnose(rows):
    all_bad = sum(not v["kept_pace"] for v in rows)
    report = dict(clients=2, deadline_ms=200, reply_check="matched_delivered",
                  diagnostics=dict(total=dict(missed=all_bad, outcomes={})), total_windows=1,
                  passed_windows=int(all(r["kept_pace"] for r in rows if not r["tail"])))
    with patch.object(stability.quality, "attribution", return_value=dict(status="unknown")):
        return stability.diagnostics(dict(events=rows), None, report)


class Synthetic(unittest.TestCase):
    def test_one_cause_can_hide_another_and_incomplete_slots_still_rank(self):
        rows = [event(0, 0), event(0, 1), event(1, 0, elapsed=210, changed=True), event(1, 1, missing=True),
                event(2, 0, blocked=True), event(2, 1, changed=True)]
        report = diagnose(rows)
        count = report["counts"]
        self.assertEqual(count, dict(planned=6, undelivered=1, late=1, behind_next=1, changed=2,
                                     changed_and_late=1, changed_only=1, operational_misses=3, strict_misses=4))
        self.assertEqual(report["tail"]["strict_misses"], 4)
        self.assertEqual(report["windows"]["main"], dict(windows=1, strict=0, operational=0))
        self.assertEqual(report["waves"], dict(total=3, operational=2, strict=2))
        self.assertTrue(all(type(v) is int for v in report["windows"]["main"].values()))
        self.assertIsNone(report["all_slots_ms"]["p95"])
        self.assertIsNone(report["slower_listener_of_pair_ms"]["p99"])
        self.assertEqual(report["missed_waves"][0]["misses"][0]["arrival_ms"], 210)
        self.assertIsNone(report["missed_waves"][0]["misses"][1]["arrival_ms"])
        self.assertTrue(all(r["inferred_width"] is None for r in report["associations"]))
        self.assertEqual(sum(r["counts"]["planned"] for r in report["associations"]), len(rows))

    def test_p95_and_p99_cannot_override_a_tail_failure(self):
        rows = [event(i, side) for i in range(50) for side in (0, 1)]
        rows[-1] = event(49, 1, missing=True)
        report = diagnose(rows)
        for q in report["quantile_only"].values():
            self.assertTrue(q["within_deadline"] and q["hides_operational_miss"] and q["hides_strict_miss"])
        self.assertIsNone(report["slower_listener_of_pair_ms"]["p99"])
        self.assertEqual(stability.quantiles([100]*95+[None]*5)["p95"], 100)
        self.assertIsNone(stability.quantiles([100]*94+[None]*6)["p95"])
        self.assertIsNone(stability.quantiles([])["p95"])
        self.assertEqual(report["pairs"], dict(total=50, strict=1, operational=1))

    def test_only_examples_are_bounded_never_the_failure_counts(self):
        rows = [event(i, side, elapsed=200+i, samples=320001) for i in range(50) for side in (0, 1)]
        r = diagnose(rows)
        self.assertEqual(r["counts"]["strict_misses"], 98)
        self.assertEqual(r["missed_waves_omitted"]+len(r["missed_waves"]), 49)
        self.assertEqual(r["missed_waves"][0]["due_ms"], 30490)
        self.assertEqual(r["associations"][0]["duration"], "over_20s")
        self.assertEqual(stability.duration_band(320000), "gt_10s_le_20s")
        rows[-1]["kept_pace"] = True
        with self.assertRaises(ValueError):
            diagnose(rows)

    def test_ambiguous_or_impossible_batch_is_not_assigned(self):
        events = [event(0, 0), event(0, 1)]
        context = dict(events=events, final=dict(counts=dict(batches=1), physical_widths={"2": 1}))
        def infer():
            result = stability.quality.batch_rows(events, context["final"])
            with patch.object(stability.quality, "attribution", return_value=result):
                return stability.physical(context, None, "per_reply")
        self.assertEqual(infer(), ("ambiguous_queue_order", {}))
        events[1]["timing_ms"]["queue"] = 3
        self.assertEqual(infer(), ("inferred", {30: 2}))
        events[1].update(sent_ms=31_000, end_ms=31_200)
        self.assertEqual(infer(), ("no_shared_assignment_clock", {}))
        events[1]["timing_ms"]["backend"] = 31
        self.assertEqual(infer(), ("ambiguous_batch_durations", {}))
        events[1]["error"] = "http_422"
        self.assertEqual(infer(), ("incomplete_delivery", {}))

    def test_conditional_zero_failure_bound_and_never_pool_distinct_conditions(self):
        for target, n in ((10,29), (5,59), (1,299), (.1,2995), (.01,29956)):
            self.assertEqual(stability.minimum_runs(target), n)
            self.assertLessEqual(stability.zero_upper_percent(n), target)
            self.assertGreater(stability.zero_upper_percent(n-1), target)
            self.assertAlmostEqual(math.exp(n*math.log1p(-stability.zero_upper_percent(n)/100)), .05)
        for bad in [0, -1, 100, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                stability.minimum_runs(bad)
        rows = [dict(trial=i, condition_sha256=pin, status=state)
                for i, (pin, state) in enumerate([("a", stability.PASS), ("b", stability.PASS),
                                                 ("a", stability.PASS), ("b", stability.FAIL), ("c", stability.GAP)])]
        a, b, c = stability.summarize_conditions(rows, 2)
        self.assertEqual(a["attempts"], 2)
        self.assertAlmostEqual(a["if_iid_zero_failure_upper95_percent"], stability.zero_upper_percent(2))
        self.assertIsNone(b["if_iid_zero_failure_upper95_percent"])
        self.assertIsNone(c["if_iid_zero_failure_upper95_percent"])
        self.assertTrue(c["too_few_runs"])


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture.Live
        cls.addClassCleanup(cls.data.doClassCleanups)
        cls.data.setUpClass()

    def review(self, name, trial, expected, *options, labels=True):
        d, case = self.data, self.data.case
        output = case.root / name
        command = [sys.executable, "-IBS", fixture.fixture.ROOT / "tools/audit_online_stability.py",
                   "--reference", d.reference, "--manifest", case.manifest, "--expect-id", case.ctx.key,
                   "--trial", trial, "--deadline-ms", "1000", "--output", output]
        if labels:
            command += ["--labels", d.labels, "--max-error-percent", "100", "--max-delta-pp", "100"]
        run = subprocess.run(command+list(options), capture_output=True, timeout=30)
        self.assertEqual(run.returncode, expected, run.stderr)
        payload = (output / "stability.json").read_bytes()
        short, data = json.loads(run.stdout), json.loads(payload)
        self.assertEqual(short["report_sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(short["exit_code"], data["exit_code"])
        self.assertEqual(data["exit_code"], expected)
        self.assertEqual(payload[-1:], b"\n")
        for flag in ("hardware_exclusivity_verified", "production_approved", "stable_capacity_verified",
                     "independence_verified", "archive_completeness_verified"):
            self.assertFalse(data[flag])
        self.assertFalse((output / "stability.json").stat().st_mode & 0o077)
        for secret in fixture.SERIAL + fixture.CHANGED + ["fixture0", '"tokens"', '"text"', str(case.root), '"owner_pid"']:
            self.assertNotIn(secret.casefold(), (payload+run.stdout).decode().casefold())
        return data

    def test_one_replay_cannot_satisfy_a_repetition_target_by_itself(self):
        d = self.data
        result = self.review("one", d.exact, 2 if d.misses else 0)
        row = result["trials"][0]
        self.assertEqual(row["quality_status"], "met_quality_limits")
        self.assertEqual(row["diagnostic"]["counts"]["strict_misses"], len(d.misses))
        result = self.review("target", d.exact, 2 if d.misses else 3, "--risk-target-percent", "5")
        self.assertEqual(result["required_zero_failure_runs"], 59)
        cell = result["conditions"][0]
        self.assertTrue(cell["too_few_runs"])
        if not d.misses:
            self.assertAlmostEqual(cell["if_iid_zero_failure_upper95_percent"], 95)
        bare = self.review("bare", d.exact, 2 if d.misses else 3, labels=False)
        self.assertIn("no_quality_assessment", bare["trials"][0]["evidence_gaps"])
        self.assertIsNone(bare["conditions"][0]["if_iid_zero_failure_upper95_percent"])

    def test_quality_alternatives_never_override_strict_misses(self):
        data = self.data
        first = self.review("mismatch", data.variant, 2)["trials"][0]
        self.assertEqual(first["strict_status"], "failed")
        self.assertEqual(first["quality_status"], "insufficient_evidence")
        matched = self.review("matched", data.variant, 2, "--alternative", data.repeats)["trials"][0]
        self.assertEqual(matched["diagnostic"]["counts"]["changed"], 16)
        self.assertEqual(matched["quality_status"], "met_quality_limits")
        self.assertFalse(matched["strict_recorded_pass"])

    def test_incomplete_delivery_and_reuse_are_visible(self):
        d = self.data
        loss = self.review("loss", d.incomplete, 2)["trials"][0]
        self.assertGreater(loss["diagnostic"]["counts"]["undelivered"], 0)
        self.assertIsNone(loss["diagnostic"]["all_slots_ms"]["p95"])
        report = self.review("repeated", d.exact, 2, "--trial", d.exact)
        self.assertEqual(report["status"], "invalid_evidence")
        self.assertEqual(report["trials"][1]["phase"], "duplicate_trace")
        self.assertEqual(report["conditions"], [])

    def test_overlapping_owners_stop_all_inference_even_on_different_conditions(self):
        d = self.data
        args = SimpleNamespace(expect_id=d.case.ctx.key, min_seconds=0, deadline_ms=1000, labels=None,
                               risk_target_percent=5, max_error_percent=None, max_delta_pp=None,
                               metric="wer", reference=d.reference, trial=[d.exact, d.variant], alternative=[],
                               output=d.case.root / "overlap", recorded_stage=fixture.fixture.ROOT)
        rows = [(dict(status=stability.PASS, trace_sha256="a", condition_sha256="x"), (1, 100)),
                (dict(status=stability.PASS, trace_sha256="b", condition_sha256="y"), (99, 150))]
        with patch.object(stability, "measure", side_effect=rows):
            status = stability.audit(args)
        self.assertTrue(status["overlapping_owners"])
        self.assertEqual(status["exit_code"], 2)
        self.assertEqual(status["conditions"], [])

    def test_altered_measurement_and_sidecar_are_rejected(self):
        d = self.data
        with fixture.edit(d.exact / "replay/summary.json", lambda v: v.update(changed=97)):
            item = self.review("tampered", d.exact, 2)["trials"][0]
        self.assertEqual(item["status"], "invalid_evidence")
        side = d.exact / "replay/reply-counts.jsonl"
        original = side.read_bytes()
        try:
            side.write_bytes(original.split(b"\n", 1)[1])
            item = self.review("side", d.exact, 2)["trials"][0]
        finally:
            side.write_bytes(original)
        self.assertEqual(item["status"], "invalid_evidence")
        self.assertEqual(item["phase"], "ordered_replies")


if __name__ == "__main__":
    unittest.main()
