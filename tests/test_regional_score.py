"""Offline checks for exact coverage of manually labelled phrases."""
from itertools import product
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "tools/regional_score.py"
scorer = runpy.run_path(str(SCRIPT))
score, edits = scorer["score"], scorer["edits"]


def dump(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class RegionalScore(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.refs = Path(d.name) / "references.jsonl"
        self.output = Path(d.name) / "predictions.jsonl"

    def one(self, reference, slots, text):
        dump(self.refs, [dict(request_id="private", group="GH", reference=reference, critical_phrases=slots)])
        dump(self.output, [dict(request_id="private", text=text)])
        return score(self.refs, self.output)["groups"]["GH"]

    def cli(self, code):
        p = subprocess.run([sys.executable, "-IBS", str(SCRIPT), "--references", str(self.refs),
                            "--output", str(self.output)], text=True, capture_output=True)
        self.assertEqual(p.returncode, code, p.stderr)
        self.assertNotIn("private", p.stdout + p.stderr)
        return p

    def test_edits_match_full_matrix_for_strings_and_words(self):
        def reference(a, b):
            table = [[i + j for j in range(len(b) + 1)] for i in range(len(a) + 1)]
            for i, left in enumerate(a, 1):
                for j, right in enumerate(b, 1):
                    table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1,
                                      table[i - 1][j - 1] + (left != right))
            return table[-1][-1]

        samples = ["".join(row) for i in range(6) for row in product("ẹ言", repeat=i)]
        for left, right in product(samples, repeat=2):
            wanted = reference(left, right)
            self.assertEqual(edits(left, right), wanted)
            self.assertEqual(edits(list(left), list(right)), wanted)
        prefix, suffix = ["hello"] * 1000, ["there"] * 1000
        self.assertEqual(edits(prefix + ["all"] + suffix, prefix + suffix), 1)

    def test_unchanged_unlabelled(self):
        dump(self.refs, [dict(request_id="private", group="GH", reference="Ɛ, ẹ̀")])
        dump(self.output, [dict(request_id="private", text="ɛ E\u0323\u0300")])
        expected = dict(clips=1, failed=0, missing=0, empty=0, words=2, word_errors=0,
                        chars=3, character_errors=0, verified_audio=0, wer_percent=0, cer_percent=0)
        self.assertEqual(json.loads(self.cli(0).stdout), dict(records=1, missing=0, groups={"GH": expected}))

    def test_money_date_and_manual_alternatives(self):
        reference = "Pay ₦1,250.50 on 13/06/2026."
        slots = [["₦1,250.50", "1250.50 naira"], "13/06/2026"]
        stat = self.one(reference, slots, "Pay 1250.50  NAIRA on 13/06/2026?")
        self.assertEqual((stat["critical_all_matched"], stat["critical_matched"]), (1, 2))
        self.assertNotIn("1250", self.cli(0).stdout)
        stat = self.one(reference, slots, "Pay ₦1.250,50 on 13/06/2026.")
        self.assertEqual((stat["word_errors"], stat["character_errors"]), (0, 0))
        self.assertEqual((stat["critical_matched"], stat["critical_missed"]), (1, 1))
        self.assertEqual(json.loads(self.cli(1).stdout)["groups"]["GH"]["critical_recall_percent"], 50)

    def test_number_boundaries(self):
        for phrase, invalid in [
            ("+233 00 000 0000", ["+233 00 000 0001", "+233 00 000 0000 1", "1233 00 000 0000"]),
            ("08001234", ["0800 1234", "0800-1234", "108001234", "+08001234", "08001234-12"]),
            ("50", [".50", "0.50", "1,50", "- 50", "50.00", "50%", "₦50", "₦(50)", "50₵", "50x"]),
            ("GH₵ 17.20", ["GH₵ 17.200", "GH₵ 17.21", "GH₵ 17,20", "-GH₵ 17.20", "17.20"]),
            ("13/06/2026", ["13/06/20260", "1/13/06/2026", "13/06/2026/7", "31/06/2026"]),
        ]:
            for text in invalid:
                with self.subTest(phrase=phrase, text=text):
                    self.assertEqual(self.one(phrase, [phrase], text)["critical_missed"], 1)
            for suffix in (".", "?", ", please.", "!"):
                self.assertEqual(self.one(phrase, [phrase], phrase + suffix)["critical_matched"], 1)

    def test_maximum_ordered_non_overlapping_coverage(self):
        self.assertEqual(self.one("a b c", ["a", "b", "c"], "b c a")["critical_matched"], 2)
        self.assertEqual(self.one("go go", ["go", "go"], "go")["critical_matched"], 1)
        self.assertEqual(self.one("a b", [["a", "a b"], "b"], "a b")["critical_matched"], 2)
        self.assertEqual(self.one("a b", [["a", "a b"], "b"], "a")["critical_matched"], 1)
        self.assertEqual(self.one("ẹ̀", ["ẹ̀"], "E\u0323\u0300")["critical_matched"], 1)
        self.assertEqual(self.one("ẹ̀", ["ẹ̀"], "ẹ")["critical_missed"], 1)
        self.assertEqual(self.one("pay", ["pay"], "repay")["critical_missed"], 1)
        self.assertEqual(self.one("can", ["can"], "can't")["critical_missed"], 1)

    def test_group_denominators_and_missing_failed_empty(self):
        marked = dict(group="NG", reference="Pay ₦30", critical_phrases=["pay", "₦30"])
        dump(self.refs, [dict(request_id=n, **marked) for n in "abcde"] + [
            dict(request_id="f", group="NG", reference="fine"),
            dict(request_id="g", group="GH", reference="alright")])
        dump(self.output, [dict(request_id="d", text=""), dict(request_id="c", text="Pay ₦30", eos=False),
                           dict(request_id="b", text="Pay ₦31"), dict(request_id="a", text="Pay ₦30"),
                           dict(request_id="f", text="fine"), dict(request_id="g", text="alright")])
        groups = score(self.refs, self.output)["groups"]
        self.assertFalse(any(k.startswith("critical") for k in groups["GH"]))
        actual = {k: v for k, v in groups["NG"].items() if k.startswith("critical")}
        self.assertEqual(actual, dict(critical_clips=5, critical_all_matched=1, critical_phrases=10,
                                      critical_matched=3, critical_missed=7, critical_recall_percent=30,
                                      critical_all_matched_percent=20))

    def test_invalid_annotation_rejected_without_echoing_text(self):
        for value in (None, [], "pay", [[]], [23], [" "], ["?"], [["pay", ""]], ["50"], ["private"],
                      ["20.50", "pay"], ["pay", "pay"]):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "critical_phrases.*line 1"):
                self.one("pay 20.50", value, "")
        self.assertIn("reference line 1", self.cli(2).stderr)


if __name__ == "__main__":
    unittest.main()
