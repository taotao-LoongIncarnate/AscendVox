"""Local PCM and annotated input checks, without models, dependencies or real recordings."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import audit_whisper_stream as audit
from compare_whisper_streams import collect, compare
from measure_whisper_stream import audit as publish, materialize
from models.whisper.shape import emit, identity
from test_whisper_stream_metrics import CFG, REF, capture, segment
from whisper_eval.sdk_stream import plan_for, replay, review

MODEL = "wsp-" + "a" * 64


class FinalOnly:
    preview_rounds = preview_exhaustions = pending_samples = 0
    pending_limit_samples = 32000

    def __init__(self, texts):
        self.texts = texts

    def feed(self, pcm, *, start_sample, allow_preview):
        self.pending_samples += len(pcm)//2
        return SimpleNamespace(samples=self.pending_samples, preview=[], committed=[], final=False)

    def flush(self, *, end_sample):
        self.pending_samples = 0
        a, b = self.texts
        rows = [segment(1, 0, 12800, a), segment(2, 16000, end_sample, b)]
        return SimpleNamespace(samples=end_sample, preview=[], committed=rows, final=True)


class StreamAudit(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(prefix="private-recordings-")
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name)
        self.manifest = self.path / "private-order"
        self.refs = self.path / "private-refs"
        order = []
        self.labels = []
        for i, words in enumerate(REF):
            name = f"private-{i}.wav"
            with wave.open(str(self.path / name), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "NONE"))
                stream.writeframes(bytes([i, 0]) * 12800)
            rid = f"private-{i}"
            order.append(dict(request_id=rid, path=name, language="en"))
            self.labels.append(dict(request_id=rid, reference=" ".join(words), cluster=rid))
        self.manifest.write_text("".join(json.dumps(item)+"\n" for item in order))
        self.save_labels()

    def save_labels(self):
        self.refs.write_text("".join(json.dumps(item)+"\n" for item in self.labels))

    def receipt(self, cfg=CFG, code=None, texts=None, **kwargs):
        folder = self.path / str(len(list(self.path.iterdir())))
        folder.mkdir()
        pcm, clips, lang, labels, pin = materialize(self.manifest, self.refs, cfg)
        plan = plan_for(cfg, clips, lang, MODEL, sha256(pcm).hexdigest(), pin)
        if texts:
            events, scores = replay(cfg, clips, FinalOnly(texts), pcm, labels, lambda: None)
        else:
            events, scores, _ = capture(cfg, **kwargs)
        bound = dict(device="cpu", dtype="float32", model_id=MODEL, cache_key="b"*64, probe_sha256="c"*64,
                     tool_sha256=code or audit.measurement_digest(ROOT), vad=None)
        emit(folder / "plan.json", plan)
        emit(folder / "trace.json", dict(plan_sha256=identity(plan), binding=bound, events=events, scores=scores))
        publish(folder, publish=True)
        return folder

    def run_cli(self, expected, folder, *options):
        cmd = [sys.executable, "-IBS", ROOT / "tools/audit_whisper_stream.py", "--manifest", self.manifest,
               "--references", self.refs, "--expect-id", MODEL, "--clock", "projected",
               "--device", "cpu", "--output", folder, *options]
        result = subprocess.run(cmd, text=True, capture_output=True, timeout=15)
        for item in ("private", "red box", "blue", "bleu", str(self.path)):
            self.assertNotIn(item, result.stdout+result.stderr)
        self.assertEqual(result.returncode, expected, result.stderr)
        self.assertEqual(result.stdout if expected == 2 else result.stderr, "")
        return json.loads(result.stderr if expected == 2 else result.stdout)

    def test_source_binding_timing_edit_coverage_and_explicit_interval_details(self):
        folder = self.receipt()
        result = self.run_cli(0, folder)
        self.assertNotIn("intervals", result["trial"])
        self.assertEqual(result["clusters"], 2)
        current = self.run_cli(0, folder, "--include-clips", "--queue-budget-ms", "10")["trial"]
        self.assertEqual(current["over_budget_calls"], 0)
        a, b = current["intervals"]
        self.assertEqual((a["ordinal"], b["ordinal"], a["span_samples"], b["span_samples"]), (1, 2, 12800, 12800))
        self.assertEqual((a["words"]["errors"], b["words"]["insertions"]), (0, 1))
        self.assertEqual(current["interval_counts"]["words"]["exact"], 1)
        self.assertEqual((a["first_visible"], a["stable_word"], a["first_commit"]), (210., 810., 1010.))
        strict = self.run_cli(1, folder, "--queue-budget-ms", "9")["trial"]
        self.assertEqual((strict["over_budget_calls"], strict["first_over_budget_sample"]), (1, 28800))
        self.assertTrue(strict["within_limits"])
        self.assertFalse(strict["passed"])
        self.run_cli(0, folder, "--max-clip-error-percent", "100")
        limit = self.run_cli(1, folder, "--max-clip-error-percent", "99")
        self.assertEqual(limit["trial"]["over_limit_intervals"], 1)

    def test_new_input_audio_reference_and_group_must_match(self):
        folder = self.receipt()
        original = self.refs.read_bytes()
        self.labels[0]["cluster"] = "private-change"
        self.save_labels()
        self.run_cli(2, folder)
        self.refs.write_bytes(original.replace(b"red", b"bed"))
        self.run_cli(2, folder)
        self.refs.write_bytes(original)
        recording = self.path / "private-1.wav"
        raw = recording.read_bytes()
        recording.write_bytes(raw[:-1]+b"\x02")
        self.run_cli(2, folder)
        recording.write_bytes(raw)
        self.manifest.write_bytes(b"".join(self.manifest.read_bytes().splitlines(keepends=True)[::-1]))
        self.run_cli(2, folder)

    def test_measurement_root_is_data_not_a_source_of_imports(self):
        folder = self.receipt()
        root = self.path / "snapshot"
        for name in ("tools/measure_whisper_stream.py", "tools/whisper_eval/sdk_stream.py",
                     "app/SHA256SUMS", "audio/vad.py", "models/whisper/streaming.py"):
            src = ROOT / name
            if not src.is_file():
                src = ROOT / "app" / name
            dst = root / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        marker = self.path / "executed"
        self.run_cli(0, folder, "--measured-at", root)
        cli = root / "tools/measure_whisper_stream.py"
        cli.write_text(f"open({str(marker)!r},'w').close()")
        self.run_cli(2, folder, "--measured-at", root)
        self.assertFalse(marker.exists())
        cli.unlink()
        cli.symlink_to(ROOT / "tools/measure_whisper_stream.py")
        self.run_cli(2, folder, "--measured-at", root)

    def test_model_clock_policy_and_corrupt_untrusted_data(self):
        folder = self.receipt()
        for args in (("--expect-id", "wsp-"+"d"*64), ("--clock", "realtime"), ("--device", "910B3"),
                     ("--compare-tails",), ("--queue-budget-ms", "-1"), ("--private-option",),
                     ("--max-clip-error-percent", "NaN"), ("--max-additional-deletions", "0")):
            with self.subTest(args=args):
                self.run_cli(2, folder, *args)
        self.run_cli(2, self.receipt(code="0"*64))
        (folder / "trace.json").write_text('{"private-key": "private"}')
        self.run_cli(2, folder)

    def test_no_quality_on_failure_and_missing_turns_remain_failures(self):
        bad = self.receipt(failure="eos")
        small = self.run_cli(1, bad, "--include-clips")["trial"]
        self.assertEqual(small["error"], "token_limit")
        self.assertNotIn("intervals", small)
        self.assertNotIn("quality", small)
        lost = self.receipt(failure="lost")
        result = self.run_cli(1, lost, "--include-clips")["trial"]
        self.assertEqual((result["missing"], result["missing_with_segment"]), (1, 0))
        self.assertEqual(result["intervals"][1]["words"]["deletions"], 1)
        self.assertIsNone(result["intervals"][1]["stable_char"])
        pair = self.run_cli(1, bad, "--baseline", lost)
        self.assertNotIn("paired", pair)

    def test_paired_common_coverage_and_exact_policy_reuse(self):
        before = self.receipt(failure="lost", cost=20)
        after = self.receipt(replace(CFG, pause_lookback_ms=500))
        self.run_cli(2, after, "--baseline", before)
        result = self.run_cli(1, after, "--baseline", before, "--compare-pauses")
        paired = result["paired"]
        self.assertEqual((paired["common"], paired["recovered"], paired["lost"]), (1, 1, 0))
        self.assertEqual(paired["common_delivery_delta_ms"]["stable_char"]["p95"], -10.)
        diff = paired["edits"]["words"]
        self.assertEqual((diff["additional_insertions"], diff["more_insertions"]), (1, 1))
        expected = compare(before, after, compare_pauses=True)
        for name, value in result["comparison"].items():
            self.assertEqual(expected[name], value)

    def test_positive_increases_do_not_cancel_even_when_pooled_errors_improve(self):
        for metric, original, changed in (
                ("deletions", ("red cup", "green"), ("red", "blue")),
                ("insertions", ("red box item", "blue"), ("red box", "blue item"))):
            before = self.receipt(texts=original)
            after = self.receipt(replace(CFG, pause_lookback_ms=500), texts=changed)
            flags = ("--baseline", before, "--compare-pauses", "--max-additional-"+metric)
            self.run_cli(0, after, *flags, "1")
            result = self.run_cli(1, after, *flags, "0")
            self.assertTrue(result["comparison"]["passed"])
            self.assertEqual(result["paired"]["edits"]["words"]["additional_"+metric], 1)

    def test_group_sensitivity_uses_reference_weight_and_no_group_names(self):
        before = self.receipt(failure="boundary")
        after = self.receipt(replace(CFG, pause_lookback_ms=500))
        paired = self.run_cli(1, after, "--baseline", before, "--compare-pauses")["paired"]
        diff = paired["edits"]["words"]
        self.assertEqual(diff["sensitivity"], dict(groups=2, better_groups=1, worse_groups=0, delta_pp=-100/3,
                         leave_one_group_out_min_pp=-50., leave_one_group_out_max_pp=0.))
        self.labels[1]["cluster"] = self.labels[0]["cluster"]
        self.save_labels()
        before, after = self.receipt(), self.receipt()
        single = self.run_cli(0, after, "--baseline", before)["paired"]["edits"]["words"]["sensitivity"]
        self.assertEqual(single["groups"], 1)
        self.assertIsNone(single["leave_one_group_out_min_pp"])
        for item in self.labels:
            del item["cluster"]
        self.save_labels()
        before, after = self.receipt(), self.receipt()
        result = self.run_cli(0, after, "--baseline", before)
        self.assertIsNone(result["clusters"])
        self.assertNotIn("sensitivity", result["paired"]["edits"]["words"])

    def test_returned_span_does_not_imply_a_lexical_commit(self):
        plan, trace, _ = collect(self.receipt(failure="lost"))
        # A provisional word and later punctuation-only segment in the second interval.
        trace["events"][5]["views"] = [[1, [1, 0, 1], [4, 0, 4]]]
        trace["events"][-1]["commits"] = [[2, 16000, 28800, [0, 0], []]]
        trace["events"][-1]["views"] = [[1, [0, 0, 0], [0, 0, 0]]]
        report = review(plan, trace["events"], trace["scores"])
        rows = audit.intervals(plan, trace, report)
        self.assertEqual(rows[1]["span_samples"], 12800)
        self.assertIsNotNone(rows[1]["first_visible"])
        self.assertIsNone(rows[1]["first_commit"])
        report["per_clip_ms"]["first_commit"][1] = 9.
        with self.assertRaises(ValueError):
            audit.intervals(plan, trace, report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
