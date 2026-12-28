"""Synthetic timing controls and an exhaustive oracle for ambiguous edit paths."""
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
if "--stage" in sys.argv:
    i = sys.argv.index("--stage")
    root = Path(sys.argv[i + 1]).resolve(strict=True)
    del sys.argv[i:i+2]
    sys.path.insert(0, str(root / "app"))
    from evaluation.word_timestamps import align, evaluate, main, Measurement, reference
else:
    sys.path.insert(0, str(ROOT / "tools"))
    from check_word_timestamps import align, evaluate, main, Measurement, reference
from evaluation.wer import distance


def oracle(a, b):
    """Enumerate minimum-cost match sets. Feasible only for tiny examples."""
    @lru_cache(None)
    def paths(i, j):
        if i == len(a) and j == len(b):
            return [(0, frozenset())]
        outcomes = []
        if i < len(a) and j < len(b):
            same = a[i] == b[j]
            pairs = {(i, j)} if same else set()
            outcomes.extend((cost + (not same), edges | pairs) for cost, edges in paths(i+1, j+1))
        if i < len(a):
            outcomes.extend((cost+1, edges) for cost, edges in paths(i+1, j))
        if j < len(b):
            outcomes.extend((cost+1, edges) for cost, edges in paths(i, j+1))
        return outcomes

    possible = paths(0, 0)
    optimum = min(x[0] for x in possible)
    choices = [x[1] for x in possible if x[0] == optimum]
    common = frozenset.intersection(*choices)
    optional = frozenset.union(*choices) - common
    return sorted(common), len({i for i, j in optional})


def word(value, start, end):
    return dict(word=value, start=start, end=end)


def clip(*tokens, key="private-id", dest="out/transcript.json"):
    return dict(request_id=key, transcript=dest, words=list(tokens), duration=2.)


def transcript(*tokens):
    return dict(info=dict(duration=2.), segments=[
        dict(text="".join(t["word"] for t in tokens), start=0., end=2., words=list(tokens))
    ] if tokens else [])


def measure(record, doc, threshold=50., coverage=1.):
    run = Measurement(threshold, coverage, 8000000)
    run.add(record, doc)
    return run.summary("synthetic")


class Paths(unittest.TestCase):
    def test_every_optimal_path_agrees(self):
        cases = [seq for n in range(4) for seq in product("ab", repeat=n)]
        for ref, hyp in product(cases, repeat=2):
            mandatory, ambiguous, counts = align(ref, hyp)
            self.assertEqual((mandatory, ambiguous), oracle(ref, hyp), (ref, hyp))
            edits = sum(counts[k] for k in ("substitutions", "deletions", "insertions"))
            self.assertEqual(edits, distance(ref, hyp))
            self.assertEqual(len(ref), counts["correct"] + counts["deletions"] + counts["substitutions"])
            self.assertEqual(len(hyp), counts["correct"] + counts["insertions"] + counts["substitutions"])

    def test_no_clock_based_choice_for_repeated_words(self):
        r = clip(word("x", 0., .2), word("x", .3, .5), word("ok", .6, .8))
        for start, end in ((0., .2), (.3, .5)):
            result = measure(r, transcript(word("x", start, end), word("ok", .6, .8)))
            c = result["counts"]
            self.assertEqual((c["mandatory_matches"], c["ambiguous_reference_words"], c["deletions"]),
                             (1, 2, 1))
            self.assertAlmostEqual(result["coverage"], 1 / 3)
            self.assertFalse(result["metric_pass"])

    def test_matrix_size_guard(self):
        with self.assertRaisesRegex(ValueError, "matrix limit"):
            align(("a", "b"), ("c", "d"), max_cells=8)


class Scores(unittest.TestCase):
    def test_units_normalization_and_both_boundaries(self):
        r = clip(word("Été", 0., .4), word("今天", .6, .9))
        doc = transcript(word(" e\u0301te\u0301,", .05, .4), word("今天！", .61, .999))
        result = measure(r, doc, coverage=.5)
        self.assertTrue(result["metric_pass"])
        self.assertEqual(result["counts"]["correct"], 2)
        self.assertEqual(result["coverage"], .5)
        self.assertEqual(result["above_tolerance_fraction"], .5)
        self.assertEqual(result["onset_absolute_ms"], dict(p50=10., p95=50., maximum=50.))
        self.assertEqual(result["offset_absolute_ms"], dict(p50=0., p95=99., maximum=99.))
        self.assertFalse(measure(r, doc, coverage=.50001)["metric_pass"])

    def test_unmatched_and_extra_words_reduce_coverage(self):
        r = clip(word("one", 0., .2), word("two", .4, .6))
        doc = transcript(word("one", 0., .2), word(" extra", .2, .3), word(" wrong", .4, .6))
        result = measure(r, doc, coverage=.45)
        self.assertEqual(result["within_reference_fraction"], .5)
        self.assertEqual(result["within_prediction_fraction"], 1 / 3)
        self.assertEqual(result["annotated_unit_error_rate"], 1.)
        self.assertEqual(result["counts"]["substitutions"], 1)
        self.assertEqual(result["counts"]["insertions"], 1)
        self.assertFalse(result["metric_pass"])

    def test_invalid_clocks_cannot_pass(self):
        ref = clip(word("x", 0., .1), word("y", .3, .5))
        for bad, reason in ((word("y", .1, .1), "zero_length_words"),
                            (word("y", .2, .1), "reversed_words"),
                            (word("y", .05, .5), "overlapping_words"),
                            (word("y", .2, 3.), "outside_segment"),
                            (dict(word="y"), "missing_word_times")):
            result = measure(ref, transcript(ref["words"][0], bad), coverage=0.)
            self.assertEqual(result["counts"][reason], 1)
            self.assertEqual(result["counts"]["valid_timed_matches"], 1)
            self.assertFalse(result["metric_pass"])
        for field, value, reason in (("start", -1., "invalid_segments"), ("end", .4, "outside_segment"),
                                     ("text", "wrong", "segment_text_mismatches"),
                                     ("words", None, "missing_word_lists")):
            doc = transcript(*ref["words"])
            doc["segments"][0][field] = value
            result = measure(ref, doc, coverage=0.)
            self.assertGreater(result["counts"][reason], 0)
            self.assertFalse(result["metric_pass"])

    def test_empty_missing_and_shifted_recordings(self):
        r = clip(word("word", 0., .2))
        changed = transcript(*r["words"])
        changed["info"]["duration"] = 2.1
        for doc, reason in ((None, "missing_transcripts"), (transcript(), "empty_transcripts"),
                            (changed, "duration_mismatches")):
            result = measure(r, doc, coverage=0.)
            self.assertEqual(result["counts"][reason], 1)
            self.assertIsNone(result["onset_absolute_ms"])
            self.assertFalse(result["metric_pass"])
        silent = measure(clip(), transcript(word("extra", .3, .6)), coverage=0.)
        self.assertEqual(silent["counts"]["insertions"], 1)
        self.assertIsNone(silent["within_reference_fraction"])
        self.assertFalse(silent["metric_pass"])
        with self.assertRaises(ValueError):
            reference(clip(word("x", .5, .6), word("y", .1, .2)))


class Inputs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="time-probe-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "references"
        self.data.mkdir()
        self.table = self.data / "labels.jsonl"
        self.record = clip(word("PrivateSpelling", .1, .3))
        self.target = self.data / self.record["transcript"]
        self.target.parent.mkdir()
        self.target.write_text(json.dumps(transcript(*self.record["words"])))
        self.table.write_text(json.dumps(self.record) + "\n")

    def run_cli(self, expected):
        out = StringIO()
        with redirect_stdout(out):
            status = main(["--references", str(self.table), "--reference-source", "synthetic",
                           "--tolerance-ms", "50", "--min-coverage", ".99"])
        self.assertEqual(status, expected)
        self.assertNotIn("private-id", out.getvalue())
        self.assertNotIn("PrivateSpelling", out.getvalue())
        self.assertNotIn(str(self.root), out.getvalue())
        return json.loads(out.getvalue())

    def test_recording_coverage_and_exit_codes(self):
        self.assertTrue(self.run_cli(0)["metric_pass"])
        other = clip(word("other", .2, .3), key="2", dest="missing/transcript.json")
        with self.table.open("a") as fp:
            fp.write(json.dumps(other) + "\n")
        rejected = self.run_cli(1)
        self.assertEqual(rejected["counts"]["missing_transcripts"], 1)
        self.assertEqual(rejected["coverage"], .5)
        with self.table.open("a") as fp:
            fp.write(json.dumps(other) + "\n")
        self.assertIn("line 3", self.run_cli(2)["error"])

    def test_model_identity_and_reference_kind(self):
        run = evaluate(self.table, "automatic", 50., .9, expect_id="a")
        self.assertEqual(run["counts"]["model_mismatches"], 1)
        self.assertFalse(run["metric_pass"])
        self.assertEqual(run["reported_reference_source"], "automatic")
        doc = json.loads(self.target.read_bytes())
        doc["model_id"] = "a"
        self.target.write_text(json.dumps(doc))
        good = evaluate(self.table, "synthetic", 50., .9, expect_id="a")
        self.assertTrue(good["model_id_required"])
        self.assertTrue(good["metric_pass"])
        with self.assertRaises(ValueError):
            evaluate(self.table, "inferred", 50., .9)

    def test_no_paths_outside_the_manifest_or_links(self):
        destination = self.root / "transcript.json"
        destination.write_bytes(self.target.read_bytes())
        (self.data / "link").symlink_to(self.root, target_is_directory=True)
        (self.data / "transcript.json").symlink_to(destination)
        for path in ("../transcript.json", str(destination), "link/transcript.json", "transcript.json",
                     "out//transcript.json", "https://invalid.local/transcript.json", "out/other.json"):
            self.table.write_text(json.dumps(dict(self.record, transcript=path)) + "\n")
            self.assertIn("line 1", self.run_cli(2)["error"])

    def test_malformed_json_and_duplicate_keys(self):
        for data in ('{"request_id":1,"request_id":2}', "null", '{"duration":NaN}', "not json"):
            self.table.write_text(data)
            self.run_cli(2)
        with self.assertRaises(ValueError):
            evaluate(self.table, "synthetic", -.01, .9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
