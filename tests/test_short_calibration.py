"""Exercise real prepared partitions, registered role selection and the RC3 calibration reader on CPU."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import runpy
import struct
import subprocess
import sys
import tempfile
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"app"))
import calibration_data as native

SCRIPT = ROOT/"tools/short_calibration.py"
tool = runpy.run_path(str(SCRIPT))
inputs = runpy.run_path(str(ROOT/"tools/auto_inputs.py"))
S = 16000


def rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def pcm(path):
    with wave.open(str(path), "rb") as src:
        return src.readframes(src.getnframes())


class ShortCalibration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="short fit ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src, self.out = self.root/"inputs", self.root/"derived"

    def make(self, spec, *, test=None):
        table = self.root/"clips.csv"
        with table.open("w") as f:
            print("path,language,role,reference", file=f)
            for i, (language, n) in enumerate(spec + [("en", 2*S)]):
                fit = i < len(spec)
                path = self.root/f"{i}.wav"
                data = (struct.pack("<hh", i+1, -i)*(n//2+1))[:2*n] if n else b"\0\0"*(3*S)
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, S, 0, "NONE", "NONE"))
                    out.writeframes(data if fit or test is None else test)
                print(f"{path.name},{language},"+("fit," if fit else "test,private transcript"), file=f)
        inputs["prepare"](table, self.src, workload="auto", language=None, prefer_native=True)
        self.fit = rows(self.src/"calibration.jsonl")
        self.test = rows(self.src/"order.jsonl")[0]

    def verify(self, count):
        manifest = self.out/"calibration.jsonl"
        logs = rows(self.out/"sources.jsonl")
        originals = {r["request_id"]:r for r in self.fit}
        langs = tuple(sorted({r["language"] for r in logs}))
        groups = native.groups([manifest], langs)
        self.assertEqual(len(groups), 44)
        self.assertEqual([(role, pin, lang, n, p.name) for role, pin, lang, n, p in groups],
                         [(r["role"], r["pcm_sha256"], r["language"], r["samples"], r["path"])
                          for r in logs[16:24]+logs[:16]+logs[24:]])
        used = set()
        for row, log in zip(rows(manifest), logs, strict=True):
            self.assertEqual({k:log[k] for k in row}, row)
            data = pcm(self.out/row["path"])
            self.assertEqual(sha256(data).hexdigest(), row["pcm_sha256"])
            pos = 0
            for part in log["sources"]:
                src = originals[part["request_id"]]
                self.assertNotIn(src["request_id"], used)
                used.add(src["request_id"])
                self.assertEqual(src["language"], row["language"])
                self.assertEqual(src["pcm_sha256"], part["pcm_sha256"])
                self.assertEqual(part["start_sample"], pos)
                end = part["end_sample"]
                self.assertEqual(data[2*pos:2*end], pcm(self.src/src["path"]))
                pos = end
            self.assertEqual(len(data), 2*pos)
            self.assertEqual(log["method"], "original" if len(log["sources"]) == 1 else "derived_concat")
        self.assertEqual(len(used), count)
        return logs

    def test_single_file_cli_keeps_24_originals_no_test_audio_or_labels(self):
        self.make([("en", 3*S)]*64)
        for name in ("labels.jsonl", self.test["path"]):
            (self.src/name).unlink()
            (self.src/name).mkdir()
        cmd = [sys.executable, "-IBS", SCRIPT, self.src, "--out", self.out]
        result = json.loads(subprocess.check_output(cmd))
        self.assertEqual(result["derived_fc1"], 20)
        self.assertEqual(result["fit_sources"], 64)
        self.assertEqual(result["short144_splice_indices"], [3, 7, 11, 15, 19])
        log = self.verify(64)
        self.assertEqual([r["pcm_sha256"] for r in log[:24]], [r["pcm_sha256"] for r in self.fit[:24]])
        repeat = tool["prepare"](self.src, self.root/"second")
        self.assertEqual(repeat, json.loads((self.out/"summary.json").read_bytes()))

    def test_existing_long_and_pairs_through_real_prepare_calibration(self):
        spec = [("en", 2*S)]*24
        for i, lang in enumerate(native.LANGS):
            spec += [(lang, 30*S if i == 0 else 4*S+1)] + [(lang, 2*S), (lang, 2*S+1)]*3
        self.make(spec)
        self.assertEqual(tool["prepare"](self.src, self.out)["derived_fc1"], 15)
        logs = self.verify(59)
        self.assertEqual([r["samples"] for r in logs if r["method"] == "derived_concat"], [4*S+1]*15)
        dest = self.root/"startup"
        mask = os.umask(0o077)
        try:
            with redirect_stdout(io.StringIO()):
                native.main(["--manifest", str(self.out/"calibration.jsonl"), "--run", str(dest)])
        finally:
            os.umask(mask)
        loaded = native.load(dest/"manifest.jsonl", tuple(sorted(native.LANGS)))
        self.assertEqual((len(loaded.warm), len(loaded.parity), len(loaded.fc1)), (16, 8, 20))

    def test_exact_two_second_clips_need_three_per_group(self):
        self.make([("en", 2*S)]*84)
        report = tool["prepare"](self.src, self.out)
        self.assertEqual(report["fit_sources"], 84)
        self.assertTrue(all(r["samples"] == 6*S for r in self.verify(84)[24:]))

    def test_four_second_leaders_cover_all_longest_prefixes(self):
        self.make([("en", 3*S)]*24 + [("en", 4*S)]*5 + [("en", 3*S)]*35)
        result = tool["prepare"](self.src, self.out)
        self.assertEqual(result["short144_splice_indices"], [])
        logs = self.verify(64)[24:]
        for i, r in enumerate(logs):
            self.assertGreaterEqual(r["sources"][0]["end_sample"], (1+i%4)*S)

    def test_rebalances_reserved_controls_for_odd_language_counts(self):
        self.make([("en", 4*S)]*23 + [("yo", 3*S)] + [("en", 3*S)]*39 + [("yo", 2*S)])
        tool["prepare"](self.src, self.out)
        self.assertEqual({r["language"] for r in self.verify(64)[24:]}, {"en", "yo"})

    def test_sorted_language_folders_do_not_consume_first_language_in_controls(self):
        self.make([(lang, 3*S) for i, lang in enumerate(sorted(native.LANGS)) for _ in range(18-(i>=3))])
        tool["prepare"](self.src, self.out)
        logs = self.verify(64)
        for role in ("warm", "parity", "fc1"):
            self.assertEqual({r["language"] for r in logs if r["role"] == role}, set(native.LANGS))
        self.assertEqual(len(native.groups([self.out/"calibration.jsonl"])), 44)

    def test_no_splicing_when_originals_are_available(self):
        self.make([("en", 2*S)]*24 + [("en", 4*S+1)]*20)
        self.assertEqual(tool["prepare"](self.src, self.out)["derived_fc1"], 0)
        logs = self.verify(44)
        self.assertEqual([r["pcm_sha256"] for r in logs], [r["pcm_sha256"] for r in self.fit])

    def test_no_padding_recycling_or_cross_language_rescue(self):
        self.make([("en", 2*S)]*82 + [("ha", 3*S), ("en", 0), ("en", S)])
        with self.assertRaisesRegex(ValueError, "more independent"):
            tool["prepare"](self.src, self.out)
        self.assertFalse(self.out.exists())

    def test_changed_fit_or_test_overlap_and_nonfresh_outputs_rejected(self):
        self.make([("en", 3*S)]*64)
        for dest in (self.src/"new", self.root):
            with self.assertRaisesRegex(ValueError, "fresh"):
                tool["prepare"](self.src, dest)
        fit = self.src/"calibration.jsonl"
        original = fit.read_bytes()
        for key in ("path", "request_id", "pcm_sha256"):
            row = dict(self.fit[-1], **{key:self.test[key]})
            fit.write_text("".join(json.dumps(r)+"\n" for r in self.fit[:-1]+[row]))
            with self.assertRaisesRegex(ValueError, "overlapping"):
                tool["prepare"](self.src, self.out)
        fit.write_bytes(original)
        target = self.src/self.fit[24]["path"]
        target.write_bytes(target.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, "changed"):
            tool["prepare"](self.src, self.out)
        self.assertFalse(self.out.exists())

    def test_derived_recording_and_consumed_prefix_cannot_match_test(self):
        for code, test in [("joined PCM", struct.pack("<hh", 64, -63)*(3*S//2) +
                             struct.pack("<hh", 25, -24)*(3*S//2)),
                           ("prefix", struct.pack("<hh", 64, -63)*(S//2))]:
            with self.subTest(code=code):
                self.src = self.root/code
                self.make([("en", 3*S)]*64, test=test)
                with self.assertRaisesRegex(ValueError, code):
                    tool["prepare"](self.src, self.out)
                self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
