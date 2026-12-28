"""Standard-library validation of opt-in word time calibration and rollback."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    root = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i+2]
    sys.path.insert(0, str(root / "app"))
    from evaluation.word_calibration import Rejected, apply, calibrate, digest, main, shift_boundaries
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from calibrate_word_timestamps import Rejected, apply, calibrate, digest, main, shift_boundaries

ID = "wsp-" + "a"*64


def put(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")


def sample(label, lag=.08):
    text = ["first", "second", "third", label]

    def row(offset):
        cuts = [0.] + [round(i / 2 + offset, 6) for i in range(1, 4)] + [2.]
        return [dict(word=" " + word, start=cuts[i], end=cuts[i+1], probability=.8)
                for i, word in enumerate(text)]

    truth = dict(duration=2., words=row(0.), request_id="private-" + label,
                 transcript=label + "/transcript.json")
    opts = dict(task="transcribe", word_timestamps=True, language="en", timestamp_mode="window",
                feature_padding="faster_whisper", initial_prompt="private_prompt")
    info = dict(duration=2., language="en", transcription_options=opts, vad_options=None)
    segment = dict(id=1, words=row(lag), start=0., end=2., tokens=[100, 200], language="en",
                   text="".join(x["word"] for x in row(lag)))
    document = dict(model_id=ID, info=info, segments=[segment])
    receipt = dict(model_id=ID, cache_key="b"*64, probe_sha256="c"*64, device="cpu", dtype="float32",
                   encoder_layers=4, decoder_layers=4, parameters_checked=168, probes=5, projection=51865)
    return truth, document, receipt


class Calibration(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.dev, self.test = root / "dev.jsonl", root / "test.jsonl"
        self.profile = root / "calibration.json"
        self.result = root / "adjusted.json"
        for name, target in (("development", self.dev), ("holdout", self.test), ("new", None)):
            label, doc, receipt = sample(name)
            (root/name).mkdir()
            put(root/name/"transcript.json", doc)
            put(root/name/"loaded.json", receipt)
            if target:
                put(target, label)
        self.inp = root / "new/transcript.json"
        self.fit = ["fit", "--development", str(self.dev), "--holdout", str(self.test),
                    "--reference-source", "synthetic", "--tolerance-ms", "20", "--min-coverage", ".95",
                    "--profile", str(self.profile), "--expect-id", ID]
        self.apply = ["apply", "--profile", str(self.profile), "--transcript", str(self.inp),
                      "--output", str(self.result)]

    def call(self, args, expected=0):
        buf = StringIO()
        with redirect_stdout(buf):
            code = main(args)
        self.assertEqual(code, expected, buf.getvalue())
        message = json.loads(buf.getvalue())
        self.assertNotIn("private", buf.getvalue())
        self.assertNotIn("second", buf.getvalue())
        return message

    def test_verified_profile_never_changes_original_and_can_be_removed(self):
        report = self.call(self.fit)
        metrics = report["calibration"]
        self.assertEqual(metrics["lag_frames"], 4)
        self.assertEqual(metrics["interior_observations"], 6)
        self.assertEqual(metrics["holdout_before"]["coverage"], 0.)
        self.assertEqual(metrics["holdout_after"]["coverage"], 1.)
        self.assertEqual(metrics["paired_recordings"], dict(improved=1, worse=0, unchanged=0))
        self.assertTrue(metrics["approved"])
        self.assertEqual(self.profile.stat().st_mode & 0o077, 0)
        original = self.inp.read_bytes()
        self.call(self.apply + ["--expect-fingerprint", "f"*64], 2)
        self.assertFalse(self.result.exists())
        self.call(self.apply + ["--expect-fingerprint", report["fingerprint"]])
        updated = json.loads(self.result.read_text())
        expected = json.loads(original)
        self.assertEqual(updated.pop("word_timing")["original_sha256"], digest(expected))
        expected["segments"][0]["words"] = sample("new")[0]["words"]
        self.assertEqual(updated, expected)
        self.assertEqual(self.inp.read_bytes(), original)
        for command in (self.fit, self.apply):
            self.assertIn("exists", self.call(command, 2)["error"])

    def test_accuracy_gate_blocks_transfer(self):
        _, doc, _ = sample("holdout", lag=0.)
        put(self.root/"holdout/transcript.json", doc)
        result = self.call(self.fit, 1)["calibration"]
        self.assertFalse(result["approved"])
        self.assertEqual(result["paired_recordings"]["worse"], 1)
        self.assertIn("holdout_threshold_failed", result["rejection_reasons"])
        self.assertIn("onset_absolute_ms_p95_not_verified", result["rejection_reasons"])
        self.assertFalse(self.profile.exists())

    def test_negative_lag_and_mismatched_enrollment(self):
        for tag in ("development", "holdout"):
            put(self.root/tag/"transcript.json", sample(tag, -.06)[1])
        report = self.call(self.fit)
        self.assertEqual(report["calibration"]["lag_frames"], -3)
        report["calibration"]["lag_frames"] = -10
        put(self.profile, report)
        self.assertIn("fingerprint", self.call(self.apply, 2)["error"])
        self.assertFalse(self.result.exists())

    def test_all_runtime_context_checked(self):
        profile = self.call(self.fit)
        _, original, loaded = sample("new")
        for key, other in (("device", "npu"), ("cache_key", "f"*64), ("probe_sha256", "f"*64),
                           ("dtype", "float16"), ("model_id", "wsp-"+"d"*64), ("probes", 0),
                           ("encoder_layers", 8)):
            with self.subTest(key=key), self.assertRaises(Rejected):
                apply(profile, original, dict(loaded, **{key: other}))
        for key, other in (("feature_padding", "waveform"), ("language", "de"), ("task", "translate"),
                           ("timestamp_mode", "tokens"), ("initial_prompt", "other"), ("word_timestamps", False)):
            doc = deepcopy(original)
            doc["info"]["transcription_options"][key] = other
            with self.subTest(key=key), self.assertRaises(Rejected):
                apply(profile, doc, loaded)
        changed = apply(profile, original, loaded)
        with self.assertRaises(Rejected):
            apply(profile, changed, loaded)
        original["segments"][0]["words"][1]["start"] = 0.
        with self.assertRaises(Rejected):
            apply(profile, original, loaded)

    def test_duplicate_reference_or_alias_rejected(self):
        dev, _, _ = sample("development")
        test, _, _ = sample("holdout")
        for conflict in (dict(request_id=dev["request_id"]), dict(words=dev["words"]),
                         dict(transcript=dev["transcript"])):
            put(self.test, dict(test, **conflict))
            self.assertIn("overlap", self.call(self.fit, 2)["error"])
        put(self.dev, dict(dev, audio_sha256="c"*64))
        put(self.test, dict(test, audio_sha256="c"*64))
        self.assertIn("overlap", self.call(self.fit, 2)["error"])

    def test_no_baseline_no_approval_and_missing_receipt(self):
        path = self.root / "development/loaded.json"
        path.rename(path.with_name("renamed.json"))
        self.assertIn("missing", self.call(self.fit, 2)["error"])
        path.symlink_to("renamed.json")
        self.call(self.fit, 2)
        self.assertFalse(self.profile.exists())

    def test_repeated_ambiguous_words_do_not_supply_calibration(self):
        ref, doc, _ = sample("development")
        for word in ref["words"]:
            word["word"] = " echo"
        ref["words"].pop()
        for word in doc["segments"][0]["words"]:
            word["word"] = " echo"
        doc["segments"][0]["text"] = " echo" * 4
        put(self.dev, ref)
        put(self.root/"development/transcript.json", doc)
        result = calibrate(self.dev, self.test, "synthetic", 20, .95)
        self.assertFalse(result["approved"])
        self.assertEqual(result["interior_observations"], 0)

    def test_large_time_origin_and_subframe_edges(self):
        row = sample("new")[1]["segments"][0]["words"]
        for word in row:
            for key in ("start", "end"):
                word[key] += 100000
        for frames in (-20, 4, 15):
            out = shift_boundaries(row, frames)
            self.assertEqual(out[0]["start"], row[0]["start"])
            self.assertEqual(out[-1]["end"], row[-1]["end"])
            self.assertTrue(all(x["end"] == y["start"] for x, y in zip(out, out[1:])))
            self.assertTrue(all(w["start"] < w["end"] for w in out))

    def test_multisegment_long_origin_keeps_gaps_and_never_overlaps(self):
        profile = self.call(self.fit)
        _, doc, loaded = sample("new")
        segments = []
        for i, offset in enumerate((0., 2., 100000., 100002.0000625)):
            row = deepcopy(doc["segments"][0])
            row.update(id=i+1, start=offset, end=offset+2)
            for word in row["words"]:
                word["start"] += offset
                word["end"] += offset
            segments.append(row)
        doc["segments"] = segments
        doc["info"]["duration"] = segments[-1]["end"]
        fixed = apply(profile, doc, loaded)
        for old, new in zip(segments, fixed["segments"]):
            self.assertEqual((old["start"], old["end"]), (new["start"], new["end"]))
            self.assertEqual(old["words"][0]["start"], new["words"][0]["start"])
            self.assertEqual(old["words"][-1]["end"], new["words"][-1]["end"])
            self.assertTrue(all(a["end"] == b["start"] for a, b in zip(new["words"], new["words"][1:])))
        doc["segments"][1]["start"] -= 1.e-8
        with self.assertRaisesRegex(Rejected, "segment clock"):
            apply(profile, doc, loaded)

    def test_unverified_algorithm_even_with_updated_digest(self):
        profile = self.call(self.fit)
        _, document, loaded = sample("new")
        for key, value in (("algorithm", "v0"), ("sample_rate", 48000), ("approved", False),
                           ("rejection_reasons", ["no_pass"]), ("lag_frames", 1)):
            settings = dict(profile["calibration"], **{key: value})
            with self.subTest(key=key), self.assertRaises(Rejected):
                apply(dict(fingerprint=digest(settings), calibration=settings), document, loaded)


if __name__ == "__main__":
    unittest.main()
