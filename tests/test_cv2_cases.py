"""Generated inputs and synthetic, non-speech PCM only. No models, sockets or credentials."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
import stat
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import tts as benchmark
from models.cosyvoice2.text import normalize
from offline import tts as offline
from tools import cv2_accept as audit, cv2_cases as suite, cv2_listen as listen, cv2_tune

VOICES = ["test-voice-1", "test-voice-2"]
# A change to orders, references, routing or scoring needs an explicit suite revision.
V1 = {"quick": "820ee0c7d107964ac31d54332bd1d1245ec07f31f4b1c2d8ad50ebbcfa671cd9",
      "full": "ee1f27c036b6aa40cc6076e06e6bcc6beda0457b9128c98cc2ad819a1f2da86c"}


def invoke(*args):
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = suite.main(list(map(str, args)))
        except SystemExit as exc:
            rc = exc.code
    return rc, out.getvalue(), err.getvalue()


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class Noise:
    sample_rate = 24000

    def __init__(self, side, *, broken=None, single=False):
        self.side = side
        self.single = single
        self.broken = broken
        self.seen = []
        self.closed = 0

    def list_available_spks(self):
        return VOICES

    def synthesize(self, **row):
        self.seen.append(row)
        try:
            pcm = random.Random(row["seed"] + 1024*(self.side == "candidate")).randbytes(24000)
            if self.broken and len(self.seen) == 1:
                yield pcm[:100]
                if self.broken == "odd":
                    yield b"x"
                if self.broken == "limit":
                    raise suite.SpeechTokenLimit("private token error")
                raise RuntimeError("private backend detail")
            if self.single or not row["stream"]:
                yield pcm
            elif self.side == "baseline":
                yield pcm[:6400]
                yield pcm[6400:]
            else:
                yield pcm[:4202]
                yield pcm[4202:18000]
                yield pcm[18000:]
        finally:
            self.closed += 1


class Cases(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.root = self.work / "private-study"

    def prepare(self, profile="quick"):
        self.sha = suite.generate(self.root, VOICES, profile=profile)["index_sha256"]
        for i in (1, 2):
            with wave.open(str(self.root / f"prompts/v{i:03d}.wav"), "wb") as wav:
                wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                wav.writeframes(random.Random(i).randbytes(24000))

    def policy(self, batch, orders=False):
        rows = read(self.root / (batch+".pairs.jsonl"))
        defaults = {k: lo for k, (lo, _) in audit.REQUIRED.items()}
        languages = Counter(r["language"] for r in rows)
        policy = dict(orders=orders, capacity=None,
                      languages={lang: dict(defaults, pairs=n) for lang, n in languages.items()})
        path = self.work / "test-policy"
        path.write_text(json.dumps(policy))
        return path

    def test_fixed_versions_and_coverage(self):
        shared = {}
        for profile, expected in V1.items():
            folder = self.work / profile
            result = suite.generate(folder, VOICES, profile=profile)
            self.assertEqual(result["index_sha256"], expected)
            self.assertEqual(result, suite.verify(folder, sha256=expected))
            self.assertEqual(result["schema"], "cv2-cases-v1")
            self.assertFalse(result["quality_approved"])
            rows = read(folder / "cases.jsonl")
            self.assertEqual(result["rows"], len(rows))
            self.assertEqual(len({r["id"] for r in rows}), len(rows))
            self.assertEqual(len({r["seed"] for r in rows}), len(rows))
            self.assertEqual({r["voice"] for r in rows}, {"v001", "v002"})
            self.assertEqual({r["mode"] for r in rows}, {"zero_shot", "cross_lingual", "instruct2"})
            self.assertTrue({"zh", "en", "ja", "ko", "yue", "mul"} <= {r["language"] for r in rows})
            self.assertEqual(Counter(r["scoring"] for r in rows), result["scoring"])
            for row in rows:
                self.assertTrue(row["check"] and row["focus"] and row["human_review_required"])
                self.assertEqual(row["batch"] in suite.ASR, row["scoring"] == "asr")
                self.assertEqual(len(row["variants"]) >= 2, row["scoring"] == "variants")
                self.assertEqual(row, shared.setdefault(row["id"], row))
            self.assertEqual(len(rows), 13 if profile == "quick" else 33)
        focus = {k for row in shared.values() for k in row["focus"]}
        self.assertTrue({"minus", "decimal", "date", "unit", "money", "time", "percent", "counter",
                         "dialect", "drift", "unpunctuated", "leading_zero", "code_switch", "tag",
                         "instruction", "polyphone", "emotion", "seam"} <= focus)
        self.assertEqual({r["dialect"] for r in shared.values() if r["dialect"]},
                         {"cantonese", "shanghai", "sichuan", "northeast"})

    def test_name_pairs_preserve_the_spoken_target_and_seed(self):
        from tools import cv2_names
        info = cv2_names.prepare(self.root, VOICES[0])
        self.assertEqual((info["pairs"], info["orders"]), (48, 96))
        pairs = read(self.root / "pairs.jsonl")
        orders = read(self.root / "offline.jsonl")
        for i, pair in enumerate(pairs):
            self.assertEqual(pair["reference"], orders[i]["text"])
            self.assertNotEqual(orders[i]["text"], orders[i+48]["text"])
            self.assertEqual(dict(orders[i], text=orders[i+48]["text"]), orders[i+48])
            self.assertEqual(pair["candidate"]["wav"], f"audio/{i+48:06d}.wav")
        replay = cv2_names.prepare(self.work / "copy", VOICES[0], lexicon=self.root / "hints.json")
        self.assertEqual(info["files"], replay["files"])
        private = self.work / "selected.json"
        private.write_text('{"Tema":"Teh-mah","Kano":"Kah-noh"}')
        report = cv2_names.prepare(self.work / "custom", VOICES[0], market="gh", lexicon=private)
        self.assertEqual(report["pairs"], 2)

    def test_west_africa_english_regions_and_scoring(self):
        self.prepare("west-africa")
        self.assertEqual(self.sha, "ca3d534d24b557ddbeab7b1fc595ec02f767894839ff6306f667acefb66c84ae")
        result = suite.verify(self.root, sha256=self.sha)
        self.assertEqual(result["scoring"], {"asr": 10, "manual": 6, "variants": 2})
        self.assertFalse(result["quality_approved"])
        for batch, count in (("content", 4), ("joins", 1)):
            pairs = self.root / (batch+".pairs.jsonl")
            rows = read(pairs)
            self.assertEqual(Counter(r["id"][:3] for r in rows), {"ng-": count, "gh-": count})
            self.assertEqual(len(audit.asr._jobs(pairs)), count*2)
            self.assertEqual(len(audit.Study(pairs, self.policy(batch)).groups["en"]), count*2)
            for row in rows:
                self.assertEqual((row["language"], row["unit"]), ("en", "word"))
                self.assertEqual(row["listen"]["dialect"], "en-"+row["id"][:2].upper())
                if batch == "joins":
                    self.assertEqual(row["listen"]["length"], "long")
                    self.assertIn("?", row["reference"])

    def test_west_africa_currency_and_native_review(self):
        rc, out, err = invoke("generate", "--voice", VOICES[0], "--profile", "west-africa", "--output", self.root)
        self.assertEqual((rc, err, json.loads(out)["rows"]), (0, "", 18))
        metadata = {r["id"]: r for r in read(self.root / "cases.jsonl")}
        money = read(self.root / "readings.offline.jsonl")
        for pair, request, glyph in zip(read(self.root / "readings.pairs.jsonl"), money,
                                        ("₦2,350.50", "GH₵85.25"), strict=True):
            self.assertIn(glyph, request["text"])
            self.assertEqual(pair["reference"], request["text"])
            self.assertEqual(metadata[pair["id"]]["scoring"], "variants")
        local = read(self.root / "style.pairs.jsonl")
        self.assertEqual({r["id"] for r in local},
                         {"ng-pidgin", "ng-yoruba", "ng-igbo", "ng-hausa", "gh-twi-akan", "gh-ewe"})
        for row in local:
            case = metadata[row["id"]]
            self.assertEqual((row["language"], case["scoring"]), ("mul", "manual"))
            self.assertTrue(case["human_review_required"])
            self.assertIn("native review", row["listen"]["instruction"])
        self.assertRaises(ValueError, audit.asr._jobs, self.root / "style.pairs.jsonl")

    def test_orders_stream_and_tuning_consumers_agree(self):
        self.prepare("full")
        lookup = {r["id"]: r for r in read(self.root / "cases.jsonl")}
        for batch in suite.BATCHES:
            orders = self.root / (batch+".offline.jsonl")
            stream = self.root / (batch+".stream.jsonl")
            pairs = self.root / (batch+".pairs.jsonl")
            live = self.root / (batch+".stream-pairs.jsonl")
            n = len(read(pairs))
            self.assertEqual(len(offline._read(orders, VOICES)[1]), n)
            self.assertFalse(offline._read(stream, VOICES)[1])
            for path, mode in ((orders, False), (stream, True)):
                bodies, flag = benchmark.corpus(path)
                self.assertIs(flag, mode)
                self.assertEqual([json.loads(b) for b in bodies], read(path))
                self.assertEqual(len(cv2_tune._requests(path)), n)
            if batch in suite.ASR:
                self.assertEqual(len(audit.asr._jobs(pairs)), n)
                self.assertEqual(len(audit.Study(pairs, self.policy(batch, orders=True)).rows), n)
            else:
                self.assertRaises(ValueError, audit.asr._jobs, pairs)
            for i, (a, b, p, q) in enumerate(zip(*map(read, (orders, stream, pairs, live)), strict=True)):
                record = lookup[p["id"]]
                self.assertEqual((record["batch"], record["index"]), (batch, i))
                self.assertEqual(record["voice"], p["listen"]["voice"])
                self.assertEqual(a["voice"], VOICES[int(record["voice"][1:])-1])
                self.assertEqual(dict(a, stream=True), b)
                self.assertEqual(p["reference"], q["reference"])
                for side in listen.SIDES:
                    self.assertEqual(p[side], dict(wav=f"{batch}-offline-{side}/{i:06d}.wav"))
                    self.assertEqual(q[side], dict(wav=f"{batch}-stream-{side}/{i:06d}.wav"))
                if batch == "joins":
                    self.assertEqual(p["listen"]["length"], "long")
                if batch == "readings" and record["reading_example"]:
                    self.assertEqual(normalize(a["text"]), record["reading_example"])
                if record["variants"]:
                    self.assertEqual(p["reference"], a["text"])
                    self.assertIn(record["variants"][0], p["listen"]["instruction"])
                if "tag" in record["focus"]:
                    self.assertTrue(p["listen"]["instruction"])
                    self.assertNotIn("<strong>", p["reference"])
                    self.assertNotIn("[breath]", p["reference"])
                if a["mode"] == "instruct2":
                    self.assertEqual(a["instruct_text"], p["listen"]["instruction"])

    def test_private_cli_and_non_overwrite(self):
        voice_list = self.work / "private-names"
        voice_list.write_text(json.dumps(VOICES))
        args = ["generate", "--voice-list", voice_list, "--output", self.root]
        rc, out, err = invoke(*args)
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(json.loads(out)["index_sha256"], V1["quick"])
        self.assertEqual(invoke("verify", self.root, "--sha256", V1["quick"])[0], 0)
        self.assertEqual(invoke(*args)[0], 2)
        self.assertEqual(stat.S_IMODE(self.root.stat().st_mode), 0o700)
        for path in self.root.iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600)
            if path.is_file() and not path.name.endswith((".offline.jsonl", ".stream.jsonl")):
                self.assertNotIn(VOICES[0], path.read_text())
        for command in (args, ["generate", "--voice", VOICES[0], "--voice-list", voice_list, "--output", self.root],
                        ["generate", "--voice", VOICES[0], "--seed", "-1", "--output", self.root]):
            status, stdout, stderr = invoke(*command)
            self.assertEqual(status, 2)
            for secret in (*VOICES, str(self.work)):
                self.assertNotIn(secret, out+err+stdout+stderr)

    def test_explicit_slot_order_and_wrapped_seed(self):
        rc, stdout, _ = invoke("generate", "--voice", VOICES[1], "--voice", VOICES[0],
                               "--output", self.root, "--seed", 2**63-1)
        self.assertEqual(rc, 0)
        self.assertNotEqual(json.loads(stdout)["index_sha256"], V1["quick"])
        rows = read(self.root / "content.offline.jsonl")
        self.assertEqual([r["voice"] for r in rows], VOICES[::-1]*2)
        self.assertEqual([r["seed"] for r in rows], [2**63-1, 3, 7, 11])
        self.assertEqual(suite.verify(self.root, sha256=json.loads(stdout)["index_sha256"]), json.loads(stdout))

    def test_invalid_names_paths_and_atomic_failure(self):
        for names in ([], "x", [""], ["a", "a"], ["X\nY"], ["\u00e9", "e\u0301"],
                      ["a"*257], [None], [str(i) for i in range(14)]):
            self.assertRaises(ValueError, suite.generate, self.root, names)
        for seed in (True, -1, 2**63, .5):
            self.assertRaises(ValueError, suite.generate, self.root, VOICES, seed=seed)
        self.assertRaises(ValueError, suite.generate, ROOT / "never-create", VOICES)
        alias = self.work / "alias"
        alias.symlink_to(self.work)
        self.assertRaises(OSError, suite.generate, alias / "bad", VOICES)
        with patch.object(listen, "write", side_effect=OSError("private path")):
            self.assertRaises(OSError, suite.generate, self.root, VOICES)
        self.assertEqual(list(self.work.iterdir()), [alias])

    def test_mismatched_or_reduced_bundle_detected_before_any_synthesis(self):
        self.prepare()
        model = Noise("baseline")
        self.assertRaises(ValueError, suite.verify, self.root, sha256="0"*64)
        for name in ("cases", "content.offline", "style.pairs", "joins.stream", "readings.stream-pairs"):
            file = self.root / (name+".jsonl")
            old = file.read_bytes()
            file.write_bytes(old.splitlines(keepends=True)[0])
            self.assertRaises(ValueError, suite.capture, model, self.root, "joins", "baseline", sha256=self.sha)
            file.write_bytes(old)
        self.assertEqual(model.seen, [])
        self.assertFalse((self.root / "joins-stream-baseline").exists())
        (self.root / "extra").hardlink_to(self.root / "cases.jsonl")
        self.assertRaises(ValueError, suite.verify, self.root, sha256=self.sha)

    def test_offline_content_pairs_link_original_order_and_keep_missing_evidence(self):
        self.prepare()
        pairs = self.root / "content.pairs.jsonl"
        policy = self.policy("content", orders=True)
        plan = audit.Study(pairs, policy).plan
        files = {}
        for side in listen.SIDES:
            result = offline.run_orders(Noise(side), self.root / "content.offline.jsonl", self.root / ("content-offline-"+side))
            self.assertEqual(result["completed"], 4)
            path = self.root / (side+".json")
            path.write_bytes(listen.pack(result))
            files[side] = path, listen.digest(path.read_bytes())
        study = audit.Study(pairs, policy, plan).inspect()
        result = audit.review(study, orders=files)
        self.assertEqual(result["status"], "incomplete")
        self.assertFalse(result["quality_approved"])
        self.assertEqual(len(listen.inputs(pairs, 2)[1]), 4)

    def record(self, *, single=False, broken=None, batch="joins"):
        hashes = dict(sha256=self.sha)
        for side in listen.SIDES:
            model = Noise(side, single=single, broken=broken if side == "candidate" else None)
            report = suite.capture(model, self.root, batch, side, sha256=self.sha)
            self.assertEqual(model.closed, report["scheduled"])
            self.assertTrue(all(row["stream"] for row in model.seen))
            self.assertEqual(report["failed"], int(bool(broken) and side == "candidate"))
            hashes[side+"_sha256"] = report["packets_sha256"]
        return hashes

    def test_packet_offsets_and_freeze_invariant(self):
        self.prepare()
        plan_path = self.root / "joins.stream-pairs.jsonl"
        policy = self.policy("joins")
        plan = audit.Study(plan_path, policy).plan
        hashes = self.record()
        command = ["attach", self.root, "--batch", "joins", "--sha256", self.sha,
                   "--baseline-sha256", hashes["baseline_sha256"], "--candidate-sha256", hashes["candidate_sha256"]]
        rc, out, err = invoke(*command)
        self.assertEqual((rc, err), (0, ""))
        path = self.root / "joins.measured.jsonl"
        summary = json.loads(out)
        self.assertEqual(summary["single_packet"], {"baseline": 0, "candidate": 0})
        self.assertEqual(summary["manifest_sha256"], listen.digest(path.read_bytes()))
        for pair in read(path):
            self.assertEqual(pair["baseline"]["seams"], [3200])
            self.assertEqual(pair["candidate"]["seams"], [2101, 9000])
        self.assertTrue(audit.Study(path, policy, plan).inspect().snapshot)
        self.assertEqual(len(listen.inputs(path, 2)[1]), 2)
        self.assertEqual(invoke(*command)[0], 2)
        model = Noise("baseline")
        self.assertRaises(ValueError, suite.capture, model, self.root, "joins", "baseline", sha256=self.sha)
        self.assertFalse(model.seen)

    def test_real_prosody_can_consume_measured_manifest_if_installed(self):
        from tools import cv2_prosody
        if cv2_prosody.np is None:
            self.skipTest("NumPy only needed by the independent prosody tool")
        self.prepare()
        suite.attach(self.root, "joins", **self.record())
        result = cv2_prosody.evaluate(self.root / "joins.measured.jsonl")
        self.assertEqual(result["clips"], 2)
        self.assertFalse(result["quality_approved"])
        for group in result["groups"]:
            self.assertEqual(group["baseline"]["seams"], 1)
            self.assertEqual(group["candidate"]["seams"], 2)

    def test_no_fabricated_single_packet_seams_or_missing_rows(self):
        self.prepare()
        result = suite.attach(self.root, "joins", **self.record(single=True))
        self.assertEqual(result["single_packet"], {"baseline": 2, "candidate": 2})
        self.assertTrue(all(p[s]["seams"] == [] for p in read(self.root / "joins.measured.jsonl") for s in listen.SIDES))
        for error, expected, batch in (("odd", "invalid_pcm", "content"), ("limit", "speech_token_limit", "style"),
                                       ("other", "synthesis_failed", "readings")):
            hashes = self.record(broken=error, batch=batch)
            folder = self.root / (batch+"-stream-candidate")
            data = (folder / "packets.json").read_text()
            self.assertNotIn("private", data)
            self.assertEqual(json.loads(data)["rows"][0]["error"], expected)
            self.assertFalse((folder / "000000.wav").exists())
            self.assertTrue((folder / "000001.wav").exists())
            self.assertRaises(ValueError, suite.attach, self.root, batch, **hashes)
            self.assertFalse((self.root / (batch+".measured.jsonl")).exists())

    def test_capture_rejects_unsupported_rate_bad_packets_and_unknown_voice(self):
        self.prepare()
        model = Noise("baseline")
        model.sample_rate = 16000
        self.assertRaises(ValueError, suite.capture, model, self.root, "joins", "baseline", sha256=self.sha)
        model.sample_rate = 24000
        with patch.object(model, "list_available_spks", return_value=VOICES[:1]):
            self.assertRaises(ValueError, suite.capture, model, self.root, "joins", "baseline", sha256=self.sha)
        self.assertEqual(model.seen, [])
        for packets in ((), (b"",), (b"\x01"*24000,), (random.Random(3).randbytes(23998),),
                        (b"\x01\x02\x03\x04"*2,)*4098):
            with patch.object(model, "synthesize", return_value=(p for p in packets)):
                self.assertRaises(suite._InvalidPCM, suite._render, model, {})

    def test_packet_binding_detects_side_swaps_counts_and_wav_drift(self):
        self.prepare()
        hashes = self.record()
        folder = self.root / "joins-stream-baseline"
        path = folder / "packets.json"
        old = path.read_bytes()
        self.assertRaises(ValueError, suite.attach, self.root, "joins",
                          **dict(hashes, baseline_sha256=hashes["candidate_sha256"]))
        for change in (dict(failed=False), dict(quality_approved=0), dict(rows=[]), dict(side="candidate")):
            document = json.loads(old)
            document.update(change)
            path.write_bytes(listen.pack(document))
            self.assertRaises(ValueError, suite.attach, self.root, "joins",
                              **dict(hashes, baseline_sha256=listen.digest(path.read_bytes())))
        for change in (dict(index=1), dict(id="other"), dict(packet_frames=[]), dict(packet_frames=[12001]),
                       dict(packet_frames=[True, 11999]), dict(packet_frames=[0, 12000])):
            document = json.loads(old)
            document["rows"][0].update(change)
            path.write_bytes(listen.pack(document))
            self.assertRaises(ValueError, suite.attach, self.root, "joins",
                              **dict(hashes, baseline_sha256=listen.digest(path.read_bytes())))
        path.write_bytes(old)
        (folder / "000000.wav").write_bytes((folder / "000001.wav").read_bytes())
        self.assertRaises(ValueError, suite.attach, self.root, "joins", **hashes)
        self.assertFalse((self.root / "joins.measured.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
