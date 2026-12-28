"""Offline listening tooling. Only synthetic noise and simulated ballot fixtures."""
from array import array
import base64
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import stat
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import cv2_listen as listen


def fixture(index=0, *, rate=24000, kind=1, frames=12000, amplitude=9000, invalid=False):
    """Deterministic broadband noise with a silent onset and an odd-length metadata chunk."""
    width = 2 if kind == 1 else 4
    rng = random.Random(index)
    x = [0] * 400 + [rng.randint(-amplitude, amplitude) for _ in range(frames - 400)]
    if kind == 3:
        x = [v / 32768 for v in x]
        if invalid:
            x[1] = math.nan
    buf = array("h" if kind == 1 else "f", x)
    if sys.byteorder != "little":
        buf.byteswap()
    fmt = struct.pack("<HHIIHH", kind, 1, rate, width * rate, width, width * 8)
    body = (b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"LIST\x0d\0\0\0hidden-record\0"
            + b"data" + struct.pack("<I", frames * width) + buf.tobytes())
    return b"RIFF" + struct.pack("<I", len(body)) + body


def deck(html):
    return json.loads(html.split('<script type="application/json" id="deck">')[1].split("</script>")[0])


def fake_ballot(key, i, votes):
    """Test deblinding using synthetic fixtures only, ordered by manifest line."""
    form = key["forms"][i]
    rows = []
    for t in form["trials"]:
        a = t["candidate"]
        b = "B" if a == "A" else "A"
        item = key["items"][t["item"]]
        metrics = [k for k in listen.METRICS if k != "voice" or "prompt" in item["assets"]]
        vote = votes[t["item"]]
        if vote == "skip":
            rows.append({"ticket": t["ticket"], "skip": True})
            continue
        rows.append({"ticket": t["ticket"], "preference": {"win": a, "lose": b, "tie": "tie"}[vote],
                     a: {"ratings": dict.fromkeys(metrics, 4), "issues": ["join", "misread"]},
                     b: {"ratings": dict.fromkeys(metrics, 3), "issues": ["omission"]}})
    return {"format": listen.BALLOT, "study": key["study"], "form": form["id"], "rows": rows[::-1]}


class TestListening(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.input = self.root / "inputs"
        self.input.mkdir()
        self.manifest = self.input / "pairs.jsonl"
        self.output = self.root / "panel"
        self.key = self.output / "keeper" / "key.json"
        self.result = self.root / "report.json"
        self.rows = []
        for i, ref in enumerate(("今天天晴。", "今 天，天 晴", "Walk home.")):
            left = self.input / f"system-red-{i}.wav"
            right = self.input / f"system-blue-{i}.wav"
            left.write_bytes(fixture(2*i, amplitude=18000))
            right.write_bytes(fixture(2*i+1, amplitude=2000))
            self.rows.append({"id": f"confidential-id-{i}", "language": "en" if i == 2 else "zh",
                              "reference": ref, "candidate": {"wav": str(left), "hypothesis": "private-asr"},
                              "baseline": {"wav": right.name, "seams": [123]}})
        (self.input / "prompt.wav").write_bytes(fixture(88, kind=3))
        self.rows[0].update(prompt_wav="prompt.wav",
                            listen=dict(voice="v-secret", dialect="d1", mode="zero_shot",
                                        instruction="轻声 </script><img src=x> &"))
        self.save()

    def test_phone_menu_matches_levels_without_editing_sources_or_inheriting_metadata(self):
        from tools import cv2_levels

        folder = self.root / "menu"
        folder.mkdir()
        originals = {"01 a&b.wav": fixture(1, frames=12001, amplitude=17000),
                     "02.wav": fixture(2, frames=12001, amplitude=1200)}
        for name, raw in originals.items():
            (folder / name).write_bytes(raw)
        result = cv2_levels.export(folder, self.output)
        self.assertEqual(json.loads((self.output / "levels.json").read_bytes()), result)
        self.assertIn("01%20a%26b.wav", (self.output / "index.html").read_text())
        for row in result["rows"]:
            name = row["name"]
            self.assertEqual((folder / name).read_bytes(), originals[name])
            raw = (self.output / row["outputs"]["wav"]["file"]).read_bytes()
            self.assertNotIn(b"hidden-record", raw)
            rate, samples = listen.decode_wave(raw, False)
            self.assertEqual((rate, len(samples)), (24000, 12001))
            self.assertAlmostEqual(listen.level(samples, rate), result["target_db"], places=2)
            for fmt, size in (("mulaw", 4001), ("alaw", 4001), ("pcm_s16le", 8002)):
                info = row["outputs"][fmt]
                data = (self.output / info["file"]).read_bytes()
                self.assertEqual((len(data), listen.digest(data)), (size, info["sha256"]))
        with self.assertRaises(FileExistsError):
            cv2_levels.export(folder, self.output)

    def save(self):
        self.manifest.write_bytes(b"".join(listen.pack(row) + b"\n" for row in self.rows))

    def command(self, *args, status=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(listen.main(list(map(str, args))), status)
        for forbidden in (str(self.root), "confidential-id", "private-asr", "system-red"):
            self.assertNotIn(forbidden, out.getvalue() + err.getvalue())
        if status == 2:
            self.assertTrue(err.getvalue())
            self.assertEqual(out.getvalue(), "")
            self.assertEqual(list(self.root.glob(".listen-*")), [])
            return
        return json.loads(out.getvalue())

    def prepare(self, raters, *options):
        self.meta = self.command("prepare", self.manifest, "--raters", raters, "--output", self.output, *options)
        self.expected = self.meta["key_sha256"]
        self.study = json.loads(self.key.read_bytes())
        self.paths = []

    def add_vote(self, i, votes):
        path = self.root / f"fixture-{i}.json"
        path.write_bytes(listen.pack(fake_ballot(self.study, i, votes)))
        self.paths.append(path)
        return path

    def report(self, status=0):
        self.command("report", "--key", self.key, "--expect", self.expected,
                     "--output", self.result, *self.paths, status=status)
        if status != 2:
            return json.loads(self.result.read_bytes())

    def test_private_blind_forms_and_loudness(self):
        self.prepare(3)
        self.assertNotIn("ui_language", self.study)
        self.assertFalse(self.meta["quality_approved"])
        self.assertEqual(self.expected, hashlib.sha256(self.key.read_bytes()).hexdigest())
        for p in [self.output, *self.output.rglob("*")]:
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o700 if p.is_dir() else 0o600)
        for form in self.study["forms"]:
            raw = (self.output / "forms" / (form["id"] + ".html")).read_bytes()
            self.assertEqual(listen.digest(raw), form["sha256"])
            html = raw.decode()
            for value in ("candidate", "baseline", "system-red", "system-blue", "v-secret",
                          "private-asr", "confidential-id", str(self.root), "zero_shot", "<img",
                          "fetch(", "XMLHttpRequest", "localStorage", "innerHTML"):
                self.assertNotIn(value, html)
            self.assertIn("connect-src 'none'", html)
            for tag in ("style", "script"):
                body = html.split("<" + tag + ">")[1].split("</" + tag + ">")[0]
                pin = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
                self.assertIn("'sha256-" + pin + "'", html)
            view = deck(html)
            self.assertIn('<html lang="zh-CN">', html)
            self.assertEqual(view["issues"], listen.ISSUES)
            self.assertEqual(view["metrics"], listen.METRICS)
            for t, trial in zip(form["trials"], view["trials"], strict=True):
                self.assertEqual(list(trial)[:2], ["A", "B"])
                self.assertEqual(t["ticket"], trial["ticket"])
                item = self.study["items"][t["item"]]
                if t["item"] == 0:
                    self.assertEqual(trial["instruction"], self.rows[0]["listen"]["instruction"])
                for side, info in item["assets"].items():
                    slot = {"candidate": t["candidate"], "baseline": "B" if t["candidate"] == "A" else "A",
                            "prompt": "prompt"}[side]
                    data = base64.b64decode(trial[slot].split(",", 1)[1], validate=True)
                    self.assertNotIn(b"hidden-record", data)
                    self.assertEqual(listen.digest(data), info["output_sha256"])
                    rate, samples = listen.decode_wave(data, False)
                    self.assertAlmostEqual(listen.level(samples, rate), item["target_db"], places=2)
                    self.assertLessEqual(max(map(abs, samples)), round(32768*10**(-1/20)))
                    self.assertLessEqual(info["gain_db"], 12.000001)

    def test_english_interface_and_local_misread_tags(self):
        for row, text in zip(self.rows, ("Chidi, is this Yaba?", "Ama, are we in Accra?", "The fare is ₦650."), strict=True):
            row.update(language="en", reference=text)
        self.rows[0]["listen"]["instruction"] = "Check the place name & the greeting."
        self.save()
        self.prepare(1, "--ui-language", "en", "--review-page")
        review = (self.output / "keeper" / "Review.html").read_text()
        self.assertIn("Ama, are we in Accra?", review)
        self.assertIn(self.study["study"], review)
        self.assertNotIn("audio/wav", review)
        self.assertNotIn("@DECK@", review)
        form = self.study["forms"][0]
        html = (self.output / "forms" / (form["id"]+".html")).read_text()
        view = deck(html)
        self.assertEqual(view["version"], listen.BALLOT)
        self.assertEqual(set(view["metrics"]), set(listen.METRICS))
        self.assertEqual(set(view["issues"]), set(listen.ISSUES) | set(listen.MISREAD_TYPES))
        self.assertEqual(view["labels"]["choices"]["tie"], "No preference")
        for label in ('<html lang="en">', "Reference voice", "Restore draft", "Download ballot", "connect-src 'none'"):
            self.assertIn(label, html)
        self.assertNotRegex(html, r"@[a-z_]+@|[\u4e00-\u9fff]")
        self.assertNotRegex(json.dumps(view, ensure_ascii=False), r"[\u4e00-\u9fff]|system-red|v-secret")
        for tag in ("style", "script"):
            body = html.split(f"<{tag}>")[1].split(f"</{tag}>")[0]
            self.assertIn(base64.b64encode(hashlib.sha256(body.encode()).digest()).decode(), html)
        path = self.add_vote(0, ["win"]*3)
        ballot = json.loads(path.read_bytes())
        for row, issues in zip(ballot["rows"], (["misread_name", "misread_place", "misread"],
                                                ["misread_amount", "misread_place"], ["join"]), strict=True):
            row[row["preference"]]["issues"] = issues
        path.write_bytes(listen.pack(ballot))
        result = self.report()
        self.assertTrue(result["complete"])
        flags = result["overall"]["issues"]
        self.assertEqual(flags["candidate"]["misread"], 2)
        self.assertEqual(flags["candidate"]["misread_name"], 1)
        self.assertEqual(flags["candidate"]["misread_place"], 2)
        self.assertEqual(flags["candidate"]["misread_amount"], 1)
        self.assertEqual(flags["baseline"]["misread"], 0)
        self.assertEqual(flags["baseline"]["omission"], 3)

    def test_balance_for_odd_and_even_panels(self):
        items = [{"strata": {"language": lang}} for lang in "aaaabbbcccd"]
        for n in (1, 2, 3, 6, 31, 32):
            forms = listen.design(items, n)
            ticket_set = set()
            counts = [0] * len(items)
            for form in forms:
                by_lang = dict.fromkeys("abcd", 0)
                self.assertEqual({t["item"] for t in form["trials"]}, set(range(len(items))))
                for trial in form["trials"]:
                    ticket_set.add(trial["ticket"])
                    d = 1 if trial["candidate"] == "A" else -1
                    counts[trial["item"]] += d
                    by_lang[items[trial["item"]]["strata"]["language"]] += d
                self.assertLessEqual(max(map(abs, by_lang.values())), 1)
                self.assertLessEqual(abs(sum(by_lang.values())), 1)
            self.assertEqual(len(ticket_set), n * len(items))
            self.assertLessEqual(max(map(abs, counts)), 1)

    def test_statistics_pairing_and_missingness(self):
        self.prepare(3)
        self.add_vote(0, ["win", "win", "lose"])
        self.add_vote(1, ["lose", "tie", "skip"])
        report = self.report(status=1)
        self.assertFalse(report["complete"])
        self.assertFalse(report["quality_approved"])
        x = report["overall"]
        self.assertEqual([x[k] for k in ("assigned", "rated", "skipped", "missing")], [9, 5, 1, 3])
        self.assertEqual(x["votes"], dict(candidate=2, baseline=2, tie=1))
        self.assertEqual(x["disagreement"], dict(rater_pairs=2, unequal=2, fraction=1))
        self.assertEqual(x["preference"]["texts"], 2)
        self.assertEqual(x["preference"]["candidate_share"], (.5 + .75)/4)
        self.assertEqual(x["metrics"]["content"]["delta"], 1)
        self.assertEqual(x["metrics"]["voice"]["pairs"], 2)
        self.assertIsNone(x["metrics"]["voice"]["ci95"])
        self.assertEqual(x["eligible_voice"], 3)
        self.assertEqual(x["issues"]["baseline"]["omission"], 5)
        self.assertEqual(x["issues"]["candidate"]["join"], 5)
        self.assertEqual(set(report["groups"]), {*listen.STRATA, "rater", "line"})
        self.assertEqual(sorted(g["rated"] for g in report["groups"]["rater"]), [0, 2, 3])
        self.assertEqual({g["group"] for g in report["groups"]["voice"]}, {"v-secret", None})
        self.assertEqual({g["group"] for g in report["groups"]["language"]}, {"zh", "en"})
        self.assertEqual(stat.S_IMODE(self.result.stat().st_mode), 0o600)
        for s in (self.rows[0]["reference"], "confidential-id", "system-red", "private-asr", "data:audio"):
            self.assertNotIn(s, json.dumps(report, ensure_ascii=False))
        self.report(status=2)  # never overwrite results
        self.assertEqual(listen.interval(.5, 2, 0, 1), [0, 1])
        self.assertAlmostEqual(listen.interval(.5, 100, 0, 1)[1], .5+math.sqrt(math.log(40)/200))

    def test_complete_and_all_skipped(self):
        self.prepare(2)
        self.add_vote(0, ["win"]*3)
        self.add_vote(1, ["win"]*3)
        report = self.report()
        self.assertTrue(report["complete"])
        self.assertFalse(report["quality_approved"])
        self.assertEqual(report["overall"]["position_votes"], {"A":3, "B":3, "tie":0})
        self.result = self.root / "none.json"
        self.paths.clear()
        self.add_vote(0, ["skip"]*3)
        self.add_vote(1, ["skip"]*3)
        x = self.report(1)["overall"]
        self.assertEqual(x["rated"], 0)
        self.assertNotIn("candidate_share", x["preference"])
        self.assertIsNone(x["disagreement"]["fraction"])

    def test_raters_can_agree_on_preference_but_diverge_on_scores(self):
        self.prepare(2)
        self.add_vote(0, ["win"]*3)
        path = self.add_vote(1, ["win"]*3)
        obj = json.loads(path.read_bytes())
        for row in obj["rows"]:
            row[row["preference"]]["ratings"]["voice" if "voice" in row["A"]["ratings"] else "joins"] = 1
        path.write_bytes(listen.pack(obj))
        x = self.report()["overall"]
        self.assertEqual(x["disagreement"]["fraction"], 0)
        self.assertEqual(x["metrics"]["voice"]["mean_abs_gap"], {"candidate": 3, "baseline": 0})
        self.assertEqual(x["metrics"]["voice"]["rater_pairs"], 1)
        self.assertEqual(x["metrics"]["joins"]["mean_abs_gap"]["candidate"], 2)

    def test_reject_malformed_duplicate_or_foreign_ballots(self):
        self.prepare(2)
        p = self.add_vote(0, ["win"]*3)
        valid = json.loads(p.read_bytes())
        self.paths.append(p)
        self.report(2)
        self.paths.pop()
        expected, self.expected = self.expected, "0"*64
        self.report(2)
        self.expected = expected
        for mutate in (
            lambda b: b.update(format=listen.BALLOT+"-draft"),
            lambda b: b.update(study="foreign"),
            lambda b: b.update(form="unknown"),
            lambda b: b.update(metadata="leak"),
            lambda b: b["rows"].pop(),
            lambda b: b["rows"].__setitem__(1, b["rows"][0]),
            lambda b: b["rows"][0].update(skip=True),
            lambda b: b["rows"][0].update(preference="other"),
            lambda b: b["rows"][0]["A"]["ratings"].pop("natural"),
            lambda b: b["rows"][0]["A"]["ratings"].update(natural=True),
            lambda b: b["rows"][0]["A"]["ratings"].update(natural=0),
            lambda b: b["rows"][0]["A"]["ratings"].update(natural=6),
            lambda b: b["rows"][0]["A"].update(issues=["join","join"]),
            lambda b: b["rows"][0]["B"].update(issues=["unknown"]),
        ):
            bad = deepcopy(valid)
            mutate(bad)
            p.write_bytes(listen.pack(bad))
            self.report(2)
            self.assertFalse(self.result.exists())
        p.write_bytes(b'{"form":0,' + listen.pack(valid)[1:])
        self.report(2)
        p.write_bytes(listen.pack(valid))
        self.study["forms"][0]["trials"][0]["candidate"] = "other"
        self.key.write_bytes(listen.pack(self.study))
        self.expected = listen.digest(self.key.read_bytes())
        self.report(2)

    def test_wav_format_and_gates(self):
        self.assertEqual(listen.decode_wave(fixture(rate=22050), True)[0], 22050)
        for raw in (fixture(rate=22050), fixture(kind=3), fixture()[:-1], fixture(frames=1000),
                    fixture(amplitude=0), b"bad"):
            with self.assertRaises(ValueError):
                listen.decode_wave(raw, False)
        with self.assertRaises(ValueError):
            listen.decode_wave(fixture(kind=3, invalid=True), True)
        with self.assertRaises(ValueError):
            listen.level(array("h", [0]*24000), 24000)
        rate, x = listen.decode_wave(fixture(frames=2400), False)
        self.assertTrue(math.isfinite(listen.level(x, rate)))

    def test_quiet_and_transient_limits(self):
        source = self.input / "system-red-0.wav"
        source.write_bytes(fixture(amplitude=25))
        with self.assertRaises(ValueError):
            listen.pair(self.input, self.rows[0])
        source.write_bytes(fixture(amplitude=200))
        meta, _, _ = listen.pair(self.input, self.rows[0])
        self.assertAlmostEqual(meta["assets"]["candidate"]["gain_db"], 12)
        spike = bytearray(fixture(amplitude=200))
        struct.pack_into("<h", spike, len(spike)-200, -32768)
        source.write_bytes(spike)
        meta, blind, _ = listen.pair(self.input, self.rows[0])
        self.assertAlmostEqual(meta["assets"]["candidate"]["gain_db"], -1)
        raw = base64.b64decode(blind["candidate"].split(",")[1])
        _, samples = listen.decode_wave(raw, False)
        self.assertEqual(-min(samples), round(32768*10**(-1/20)))

    def test_late_output_collision(self):
        with self.assertRaises(listen.Failure):
            with listen.publish(self.result) as stage:
                listen.write(stage, "result", b"temporary")
                self.result.write_bytes(b"preserved")
        self.assertEqual(self.result.read_bytes(), b"preserved")
        self.assertFalse(list(self.root.glob(".listen-*")))
        with self.assertRaises(ValueError):
            listen.external(listen.ROOT / "study")

    def test_reject_unsafe_paths_and_bad_manifests(self):
        source = self.input / "system-red-0.wav"
        outside = self.root / "outside.wav"
        outside.write_bytes(fixture())
        (self.input / "redirect.wav").symlink_to(outside)
        (self.input / "folder").symlink_to(self.root, target_is_directory=True)
        os.mkfifo(self.input / "fifo.wav")
        os.link(outside, self.input / "link.wav")
        for name in ("../outside.wav", str(outside), "folder/outside.wav", "redirect.wav", "link.wav",
                     "fifo.wav", "https://invalid/clip.wav", str(listen.ROOT / "clip.wav")):
            self.rows[0]["candidate"]["wav"] = name
            self.save()
            self.command("prepare", self.manifest, "--raters", 2, "--output", self.output, status=2)
            self.assertFalse(self.output.exists())
        self.rows[0]["candidate"]["wav"] = str(source)
        raw = listen.pack(self.rows[0])
        for bad in (b"", b"{}", b'{"id":"d",' + raw[1:], raw + b"\n" + raw,
                    raw + b"\n" + listen.pack(dict(self.rows[0], id="other")),
                    raw.replace(b'"zh"', b'NaN'), raw.replace(b'"zh"', b'"bad/label"')):
            self.manifest.write_bytes(bad)
            self.command("prepare", self.manifest, "--raters", 2, "--output", self.output, status=2)
        self.save()
        self.command("prepare", self.manifest, "--raters", 0, "--output", self.output, status=2)
        self.command("prepare", self.manifest, "--raters", 1, "--output", self.input/"folder"/"x", status=2)
        self.assertFalse((self.root / "x").exists())
        with patch.object(listen, "write", side_effect=OSError()):
            self.command("prepare", self.manifest, "--raters", 2, "--output", self.output, status=2)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        self.command("prepare", self.manifest, "--raters", 2, "--output", self.output, status=2)
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
