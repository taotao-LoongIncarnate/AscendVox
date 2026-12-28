"""Minimal synthetic checks for the pinned TextGrid diagnostic."""
from collections import Counter
from io import BytesIO
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_mf_timing import REVISION, SOURCE, corpus, inspect_clip, lag_frames, shift_boundaries, tiers


def fixture(edges=(0., .03, .05), transcript="um dois", word_count=2, empty=False):
    buf = BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, 16000, 800, "NONE", "NONE"))
        f.writeframes(bytes(1600))
    content = []
    for i, (name, labels, n) in enumerate([
        ("phones", [(0, .03, "a"), (.03, .05, "b")], 2),
        ("words", [(edges[0], edges[1], "um"), (edges[1], edges[2], "" if empty else "dois")], word_count),
        ("ortho", [(0, .05, "um dois")], 1)
    ], 1):
        content.append(f'\n item [{i}]:\n name = "{name}"\n intervals: size = {n}')
        for j, (a, b, label) in enumerate(labels, 1):
            content.append(f'\n intervals [{j}]:\n xmin = {a}\n xmax = {b}\n text = "{label}"')
    return {"wav": buf.getvalue(), "TextGrid": "".join(content).encode(), "txt": transcript.encode()}


class TextGrid(unittest.TestCase):
    def test_numeric_lexical_reference(self):
        counts = Counter()
        ref, pcm = inspect_clip(fixture(), counts)
        self.assertEqual([x["word"] for x in ref["words"]], ["um", "dois"])
        self.assertEqual([x["end"] for x in ref["words"]], [.03, .05])
        self.assertEqual(counts["eligible_clips"], 1)
        self.assertEqual((counts["word_tier_intervals"], counts["exact_phone_ends"]), (2, 2))
        self.assertEqual(len(pcm), 1600)

    def test_malformed_or_misaligned_labels_excluded(self):
        for reason, args in [
            ("invalid_tier", dict(word_count=3)), ("invalid_clock", dict(edges=(0, .03, .1))),
            ("empty_label", dict(empty=True)), ("different_phone_edge", dict(edges=(0, .031, .05))),
            ("inconsistent_text", dict(transcript="um tres")),
        ]:
            counts = Counter()
            with self.subTest(reason=reason):
                self.assertIsNone(inspect_clip(fixture(**args), counts))
                self.assertEqual(counts[reason], 1)
                self.assertEqual(counts["eligible_clips"], 0)
        self.assertIsNone(tiers(fixture(word_count=1)["TextGrid"].decode()))

    def test_unknown_input_rejected_before_tar_parsing(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp)/"female.tar.gz").write_bytes(b"unknown")
            with self.assertRaisesRegex(ValueError, "archive differs"):
                corpus(Path(tmp), "development", 1)

    def test_freeze_only_from_complete_matching_development_results(self):
        measures = dict(reported_reference_source=SOURCE, interior_boundaries=dict(total=2),
                        counts=dict(valid_timed_matches=2), median_signed_ms=dict(interior=76.))
        dev = dict(dataset="falabrasil/mf", revision=REVISION, device="cpu", compute_type="float32",
                   split="development", reference_words=2, model_id="known", results=dict(subtitle=measures))
        self.assertEqual(lag_frames(dev, "known"), 4)
        for changed in (dict(split="holdout"), dict(model_id="other"), dict(revision="older"),
                        dict(reference_words=3), dict(device="npu"), dict(compute_type="float16")):
            with self.assertRaises(ValueError):
                lag_frames(dict(dev, **changed), "known")

    def test_quantized_correction_retains_endpoints_and_order(self):
        rng = Random(850)
        for _ in range(80):
            edges = sorted(rng.sample(range(1, 480000), rng.randint(3, 40)))
            row = [dict(start=a/16000, end=b/16000, word=str(i))
                   for i, (a, b) in enumerate(zip(edges, edges[1:]))]
            for k in (-2000, -5, 0, 3, 2000):
                out = shift_boundaries(row, k)
                self.assertEqual(out[0]["start"], row[0]["start"])
                self.assertEqual(out[-1]["end"], row[-1]["end"])
                self.assertEqual([w["word"] for w in out], [w["word"] for w in row])
                self.assertTrue(all(w["end"] > w["start"] for w in out))
                self.assertTrue(all(a["end"] == b["start"] for a, b in zip(out, out[1:])))
                self.assertTrue(all((new["start"] - old["start"]) * k <= 0
                                    for old, new in zip(row, out)))
        for edge in (0., 1., 1.25):
            row = [dict(start=0., end=edge), dict(start=.75, end=1.)]
            self.assertIs(shift_boundaries(row, 4), row)


if __name__ == "__main__":
    unittest.main()
