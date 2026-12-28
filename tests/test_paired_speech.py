"""Speech recognition and translation comparisons need matched, complete schedules."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.compare_speech import SCHEMA, compare


def schedule():
    cases = [dict(id=str(i), audio="repeat" if i < 2 else "second", source="en", metric="wer",
                  task="transcribe", sample_rate=16000, samples=16000, reference="private labels")
             for i in range(3)]
    baseline = dict(family="fixture", model_id="local", device="cpu", precision="fp32",
                    environment="A", protocol="rows", phase="steady", mode="windowed", engine="control",
                    results=[dict(id=r["id"], status="ok", text="Private labels.", start_ns=0,
                                  dispatch_ns=1000, input_end_ns=900_000_000, end_ns=1_000_000_000)
                             for r in cases])
    candidate = deepcopy(baseline)
    candidate["engine"] = "new"
    candidate["results"].reverse()
    return dict(schema=SCHEMA, cases=cases, baseline=baseline, candidate=candidate)


class Comparison(unittest.TestCase):
    def test_pair_by_key_and_count_only_scheduled_first_attempts(self):
        doc = schedule()
        doc["candidate"]["results"][2]["text"] = "other"
        report = compare(doc)
        self.assertEqual(report["differing_conditions"], [])
        self.assertEqual(report["scheduled"], 3)
        self.assertEqual(report["distinct_recordings"], 2)
        self.assertEqual(report["candidate"]["completed_input_s_per_s"], 3)
        group, = report["groups"]
        first = group["candidate"]["quality_first_attempts"]
        self.assertEqual(first, dict(exact=0, attempts=2, edits=2, reference_units=4, score=50))
        self.assertAlmostEqual(group["candidate"]["quality_all_pairs"]["score"], 100 / 3)
        self.assertEqual(group["baseline"]["quality_first_attempts"]["score"], 0)
        encoded = json.dumps(report).lower()
        for phrase in ("private", "other", "repeat"):
            self.assertNotIn(phrase, encoded)

    def test_missing_first_is_not_replaced_by_a_successful_replay(self):
        doc = schedule()
        doc["candidate"]["results"][-1] = dict(id="0", status="timeout", start_ns=0, end_ns=2_000_000_000)
        doc["baseline"]["results"][-1] = dict(id="2", status="cancelled", start_ns=5, end_ns=800)
        report = compare(doc)
        self.assertEqual(report["candidate"]["attempts"]["timeout"], 1)
        self.assertEqual(report["baseline"]["attempts"]["cancelled"], 1)
        self.assertEqual(report["candidate"]["completed_input_s_per_s"], 1)
        group, = report["groups"]
        self.assertEqual(group["paired"], 1)
        self.assertEqual(group["paired_first_attempts"], 0)
        self.assertIsNone(group["candidate"]["quality_first_attempts"])
        self.assertEqual(group["baseline"]["quality_all_pairs"]["attempts"], 1)

    def test_stream_clocks_and_phase_changes_do_not_create_a_speed_claim(self):
        doc = schedule()
        doc["candidate"].update(phase="cold", mode="native", device="accelerator")
        doc["candidate"]["results"][0].update(first_output_ns=20_000_000, first_commit_ns=950_000_000)
        report = compare(doc)
        self.assertEqual(report["differing_conditions"], ["device", "phase", "mode"])
        clocks = report["groups"][0]["candidate"]["latency_ms"]
        self.assertEqual(clocks["queue"]["p99"], .001)
        self.assertEqual(clocks["response"]["p95"], 1000)
        self.assertEqual(clocks["first_output"]["p50"], 20)
        self.assertEqual(clocks["first_commit"]["count"], 1)
        self.assertEqual(clocks["tail"]["p50"], 100)
        self.assertIsNone(report["groups"][0]["baseline"]["latency_ms"]["first_commit"]["p99"])
        self.assertNotIn("speedup", json.dumps(report))

    def test_language_and_metric_groups_split(self):
        doc = schedule()
        doc["cases"][2].update(source="zh-CN", reference="天 气。", metric="cer")
        doc["candidate"]["results"][0]["text"] = "天气！"
        a, b = compare(doc)["groups"]
        self.assertEqual((a["source"], b["source"]), ("en", "zh-cn"))
        self.assertEqual(b["metric"], "cer")
        self.assertEqual(b["candidate"]["quality_first_attempts"]["score"], 0)

    def test_zero_denominator_retains_insertions(self):
        doc = schedule()
        for r in doc["cases"]:
            r["reference"] = ""
        score = compare(doc)["groups"][0]["candidate"]["quality_first_attempts"]
        self.assertEqual(score["edits"], 4)
        self.assertIsNone(score["score"])

    def test_all_failures_and_untimed_data(self):
        doc = schedule()
        for name in ("baseline", "candidate"):
            doc[name]["results"] = [dict(id=r["id"], status="error") for r in doc["cases"]]
        report = compare(doc)
        self.assertEqual(report["groups"][0]["paired"], 0)
        self.assertNotIn("wall_s", report["baseline"])
        self.assertIsNone(report["groups"][0]["candidate"]["latency_ms"])

    def test_malformed_schedule_or_clock_fails_closed(self):
        for bad in (dict(start_ns=-1), dict(end_ns=1), dict(dispatch_ns=True), dict(first_commit_ns=90),
                    dict(first_output_ns=2000, first_commit_ns=1500), dict(input_end_ns=1.5),
                    dict(id="unknown"), dict(id="1"), dict(status="error"), dict(text=False),
                    dict(status="unreported"), dict(first_output_ns=0), dict(timestamp=32)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                doc = schedule()
                doc["candidate"]["results"][0].update(bad)
                compare(doc)
        for bad in (dict(id="1"), dict(id=""), dict(sample_rate=False), dict(samples=0),
                    dict(samples=15555), dict(source="other"), dict(reference="conflict"), dict(metric="cer"),
                    dict(target="en"), dict(task="translate"), dict(task="translate", metric="chrf"),
                    dict(task="translate", metric="cer", target="de")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                doc = schedule()
                doc["cases"][0].update(bad)
                compare(doc)
        doc = schedule()
        doc["baseline"]["results"].pop()
        with self.assertRaisesRegex(ValueError, "every scheduled"):
            compare(doc)

    def test_offline_and_partial_clocks_cannot_be_mixed(self):
        doc = schedule()
        doc["candidate"]["mode"] = "batch"
        row = doc["candidate"]["results"][0]
        row.update(first_output_ns=2345)
        with self.assertRaises(ValueError):
            compare(doc)
        del row["first_output_ns"], row["dispatch_ns"]
        with self.assertRaises(ValueError):
            compare(doc)

    def test_translation_does_not_fall_back_to_transcription(self):
        doc = schedule()
        for r in doc["cases"]:
            r.update(task="translate", target="de", metric="chrf")
        with patch.dict(sys.modules, {"sacrebleu.metrics": None}):
            with self.assertRaisesRegex(ValueError, "sacrebleu"):
                compare(doc)

    def test_retracted_preview_rejected_commit_and_one_untimed_side(self):
        doc = schedule()
        row = doc["candidate"]["results"][0]
        row.update(first_output_ns=2322, text="")
        doc["baseline"]["results"] = [dict(id=r["id"], status="ok", text="") for r in doc["cases"]]
        self.assertEqual(compare(doc)["differing_conditions"], ["timed"])
        row["first_commit_ns"] = 3234
        with self.assertRaisesRegex(ValueError, "inconsistent visible"):
            compare(doc)

    def test_translation_directions_are_distinct_even_without_usable_pairs(self):
        doc = schedule()
        for i, row in enumerate(doc["cases"]):
            row.update(task="translate", metric="chrf", target="fr" if i else "de")
        doc["candidate"]["results"] = [dict(id=r["id"], status="timeout") for r in doc["cases"]]
        report = compare(doc)
        self.assertEqual([(g["target"], g["scheduled"]) for g in report["groups"]], [("de", 1), ("fr", 2)])
        self.assertIsNone(report["groups"][0]["candidate"]["quality_all_pairs"])

    def test_cli_exits_and_never_echoes_text(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "local.json"
            def run(code, contents):
                path.write_text(contents, encoding="utf-8")
                result = subprocess.run([sys.executable, "-B", "-S", ROOT/"tools/compare_speech.py", path],
                                        text=True, capture_output=True, cwd=td)
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertNotIn("private", (result.stdout + result.stderr).lower())
                return result
            doc = schedule()
            self.assertEqual(json.loads(run(0, json.dumps(doc)).stdout)["scheduled"], 3)
            doc["candidate"]["results"][1] = dict(id="1", status="error", start_ns=0, end_ns=1000)
            self.assertEqual(json.loads(run(1, json.dumps(doc)).stdout)["groups"][0]["paired"], 2)
            run(2, '{"private":3,"private":4}')
            run(2, '{"private": "bad json')


if __name__ == "__main__":
    unittest.main(verbosity=2)
